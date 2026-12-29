#pragma once

#include "core/Context.hpp"
#include "base/EnvUtils.hpp"

#include <cstddef>
#include <memory>
#include <vector>

namespace aila::memory::moe_cache {

inline std::unique_ptr<sycl::queue> CreateInOrderCopyQueue(Context& ctx) {
    return std::make_unique<sycl::queue>(
        ctx.queue().get_context(),
        ctx.queue().get_device(),
        sycl::property_list{sycl::property::queue::in_order{}});
}

// Submits one host-pointer copy on an optional dedicated in-order copy queue
// while preserving strict device-side ordering against the compute queue via
// ext_oneapi_submit_barrier (avoiding closing the L0 dynamic batch).
inline sycl::event SubmitHostCopy(Context& ctx, sycl::queue* copy_q, void* dst,
                                  const void* src, size_t bytes,
                                  const sycl::event* order_fence = nullptr) {
    if (!copy_q) return ctx.queue().memcpy(dst, src, bytes);
    if (order_fence) {
        return copy_q->memcpy(dst, src, bytes, std::vector<sycl::event>{*order_fence});
    }
    return copy_q->memcpy(
        dst, src, bytes,
        std::vector<sycl::event>{ctx.queue().ext_oneapi_submit_barrier()});
}

inline sycl::event HostCopyFence(Context& ctx, sycl::queue* copy_q) {
    if (!copy_q) return {};
    return ctx.queue().ext_oneapi_submit_barrier();
}

inline sycl::event JoinDependencies(Context& ctx, const std::vector<sycl::event>& deps) {
    if (deps.empty()) return {};
    if (deps.size() == 1) return deps.front();
    return ctx.queue().ext_oneapi_submit_barrier(deps);
}

} // namespace aila::memory::moe_cache
