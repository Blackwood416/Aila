#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

class Context;

namespace aila::multigpu {

struct TransferMeta {
    int rows = 0;
    int start_pos = 0;
    size_t hidden_bytes = 0;
    size_t aux_bytes = 0;
    uint64_t sequence_id = 0;
};

// Abstract boundary transport between adjacent pipeline stages (stage s -> stage s+1).
// Each boundary owns kNumSlots double-buffered slots so stage s can stage micro-batch k+1
// while stage s+1 consumes and computes micro-batch k.
class InterGpuTransport {
public:
    static constexpr uint32_t kNumSlots = 2;

    virtual ~InterGpuTransport() = default;

    virtual void Send(int boundary_idx, uint32_t slot_id,
                      Context& src_ctx,
                      const void* src_hidden_dev, size_t hidden_bytes,
                      const void* src_aux_dev, size_t aux_bytes,
                      const TransferMeta& meta) = 0;

    virtual TransferMeta Recv(int boundary_idx, uint32_t slot_id,
                              Context& dst_ctx,
                              void* dst_hidden_dev, size_t dst_hidden_cap,
                              void* dst_aux_dev, size_t dst_aux_cap) = 0;

    virtual void CopyDeviceToDevice(Context& src_ctx, const void* src_dev,
                                    Context& dst_ctx, void* dst_dev,
                                    size_t bytes) = 0;

    virtual void EnsureSlotCapacity(int boundary_idx, size_t min_bytes) = 0;

    // Release a Ready (or leave Empty) boundary slot that was speculatively sent
    // but will not be consumed by Recv. Safe to call when already Empty.
    virtual void DiscardSlot(int boundary_idx, uint32_t slot_id) noexcept {
        (void)boundary_idx;
        (void)slot_id;
    }

    virtual void Abort(const std::string& reason) noexcept = 0;
    virtual void ResetAbort() noexcept = 0;

    virtual const char* Name() const noexcept = 0;
    virtual bool UsesSharedContext(int boundary_idx) const noexcept = 0;
    virtual int BoundaryCount() const noexcept = 0;
};

// Host-pinned double-buffered transport (first-class baseline for Windows WDDM and Linux).
// When adjacent stages share a sycl::context (same Level Zero driver / virtual PP), uses a
// single zeMemAllocHost / sycl::malloc_host buffer per slot with zero extra CPU memcpy.
// Automatically falls back to a CPU memcpy bridge if stages belong to different platforms.
std::unique_ptr<InterGpuTransport> CreateHostPinnedTransport(
    const std::vector<Context*>& stage_contexts,
    size_t initial_slot_bytes = 256ull * 1024ull);

} // namespace aila::multigpu
