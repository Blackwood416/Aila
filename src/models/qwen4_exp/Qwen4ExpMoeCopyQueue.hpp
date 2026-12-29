#pragma once

// AILA_Q4E_MOE_COPY_VIA_COPYQ (read once, default on): route the per-layer
// CPU-complement host copies (activation x D2H, CPU result H2D, router-weight
// H2D) through an in-order copy queue instead of the compute queue.
// Thin wrapper delegating queue synchronization primitives to aila::memory::moe_cache.

#include "base/EnvUtils.hpp"
#include "memory/moe_cache/MoeCopyQueue.hpp"

#include <cstddef>
#include <vector>

namespace aila {
namespace q4e {

inline bool moe_copy_via_copyq() {
    static const bool enabled =
        aila::env::read_flag("AILA_Q4E_MOE_COPY_VIA_COPYQ", true);
    return enabled;
}

inline sycl::event submit_host_copy(Context& ctx, sycl::queue* copy_q, void* dst,
                                    const void* src, size_t bytes,
                                    const sycl::event* order_fence = nullptr) {
    return aila::memory::moe_cache::SubmitHostCopy(ctx, copy_q, dst, src, bytes, order_fence);
}

inline sycl::event host_copy_fence(Context& ctx, sycl::queue* copy_q) {
    return aila::memory::moe_cache::HostCopyFence(ctx, copy_q);
}

inline sycl::event join_dependencies(Context& ctx,
                                     const std::vector<sycl::event>& deps) {
    return aila::memory::moe_cache::JoinDependencies(ctx, deps);
}

} // namespace q4e
} // namespace aila
