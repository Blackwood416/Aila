#pragma once

#include "MoeExpertOps.hpp"
#include <sycl/sycl.hpp>
#include <cstddef>

namespace ops::moe_detail {

inline constexpr float kDefaultNf4QuantMap[16] = {
    -1.0f, -0.6961928009986877f, -0.5250730514526367f, -0.39491748809814453f,
    -0.28444138169288635f, -0.18477343022823334f, -0.09105003625154495f, 0.0f,
    0.07958029955625534f, 0.16093020141124725f, 0.24611230194568634f, 0.33791524171829224f,
    0.4407079219818115f, 0.5626170039176941f, 0.7229568362236023f, 1.0f
};

template <bool UseNested, bool FixedNested256 = false>
inline float load_expert_absmax(const float* absmax_f32,
                                const MoeNestedScaleDev& nested,
                                size_t index) {
    if constexpr (UseNested) {
        // Q4E validates nested blocksize 256 at load, so the fixed-geometry
        // instantiation replaces the runtime 64-bit division with an exact
        // shift; unsigned x/256 == x>>8 for every index.
        size_t nested_block;
        if constexpr (FixedNested256) nested_block = index >> 8;
        else nested_block = index / static_cast<size_t>(nested.blocksize);
        // Match the host fill's two f32 rounding steps. A single contracted
        // FMA changes some reconstructed absmax values by 1 ULP, which can
        // change greedy routing after the 48-layer recurrence.
        const float product = sycl::fma(
            nested.nested_quant_map[nested.codes[index]],
            nested.nested_absmax[nested_block], 0.0f);
        return sycl::fma(product, 1.0f, nested.offset);
    } else {
        return absmax_f32[index];
    }
}

} // namespace ops::moe_detail
