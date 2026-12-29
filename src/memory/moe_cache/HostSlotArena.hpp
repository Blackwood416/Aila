#pragma once

#include "core/Context.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>
#include <sycl/sycl.hpp>

namespace aila::memory::moe_cache {

enum class HostAllocPolicy : uint8_t {
    // Windows 2 MiB MEM_LARGE_PAGES (+ L0 USM registration when Context* is given);
    // fails closed with RAM diagnostics instead of silently falling back.
    LargePagesStrict = 0,
    // Prefer 2 MiB MEM_LARGE_PAGES; on failure log once and gracefully fall back
    // to 64-byte aligned host allocations.
    LargePagesWithAlignedFallback = 1,
    // Standard SYCL pinned host USM (ctx->alloc_host / sycl::malloc_host).
    PinnedHostUsm = 2,
    // Always use 64-byte aligned pageable host RAM (e.g. use_large_pages=false).
    AlignedHostOnly = 3,
};

// Opaque fixed-size byte-slot Host RAM arena for MoE expert storage.
// Supports both full allocation (empty gpu_resident_mask, e.g., ML5 W2_col)
// and complementary allocation (gpu_resident_mask[flat] == 0, e.g., Q4E & ML5 W1).
class HostSlotArena {
public:
    struct Config {
        int num_layers = 0;
        int num_experts_per_layer = 0;
        int layer_begin = 0;
        int layer_end = -1; // -1 => num_layers
        size_t slot_bytes = 0;
        size_t max_chunk_bytes = 256ULL * 1024ULL * 1024ULL;
        int max_slots_per_chunk = 0; // 0 => derived from max_chunk_bytes
        HostAllocPolicy alloc_policy = HostAllocPolicy::LargePagesStrict;
        bool allocate_load_staging = false; // 1-slot pinned host staging for DmaTransferToGpu
        const char* log_tag = "MoeHostArena";

        int EffLayerBegin() const noexcept {
            return std::clamp(layer_begin, 0, num_layers);
        }
        int EffLayerEnd() const noexcept {
            const int b = EffLayerBegin();
            return layer_end < 0 ? num_layers : std::clamp(layer_end, b, num_layers);
        }
    };

    HostSlotArena() = default;
    ~HostSlotArena();
    HostSlotArena(HostSlotArena&& other) noexcept;
    HostSlotArena& operator=(HostSlotArena&& other) noexcept;
    HostSlotArena(const HostSlotArena&) = delete;
    HostSlotArena& operator=(const HostSlotArena&) = delete;

    // Allocate via Context (production path: tracks host memory & L0 USM registration).
    bool Allocate(Context& ctx, const Config& cfg,
                  const std::vector<uint8_t>& gpu_resident_mask = {},
                  std::string* error_message = nullptr);

    // Allocate via standalone sycl::queue (unit tests without full Context).
    bool Allocate(sycl::queue& q, const Config& cfg,
                  const std::vector<uint8_t>& gpu_resident_mask = {},
                  std::string* error_message = nullptr);

    void Release() noexcept;

    bool IsAllocated() const noexcept { return !slot_ptrs_.empty() && cfg_.slot_bytes > 0; }
    bool UsingLargePages() const noexcept { return using_large_pages_; }
    bool IsRegisteredUsm() const noexcept { return registered_usm_; }
    size_t SlotBytes() const noexcept { return cfg_.slot_bytes; }
    size_t TotalExperts() const noexcept { return slot_ptrs_.size(); }
    size_t ResidentSlots() const noexcept { return resident_slots_; }
    size_t AllocatedBytes() const noexcept { return allocated_bytes_; }
    size_t ChunkCount() const noexcept { return chunks_.size(); }
    size_t LargePageChunkCount() const noexcept { return large_page_chunks_; }
    size_t PageableChunkCount() const noexcept { return pageable_chunks_; }

    inline uint8_t* GetSlotPtr(int layer, int expert) const noexcept {
        if (layer < 0 || layer >= cfg_.num_layers ||
            expert < 0 || expert >= cfg_.num_experts_per_layer) {
            return nullptr;
        }
        return slot_ptrs_[static_cast<size_t>(layer) * static_cast<size_t>(cfg_.num_experts_per_layer) +
                          static_cast<size_t>(expert)];
    }

    // Swaps host-slot ownership from incoming_expert (currently in RAM) to outgoing_expert
    // (evicted from GPU). Throws std::logic_error on invariant violation.
    void ExchangeOwner(int layer, int incoming_expert, int outgoing_expert);

    // Asynchronously copies one slot from HostSlotArena to device pointer via the
    // internal 1-slot pinned staging buffer (requires allocate_load_staging = true).
    // Serializes staging buffer reuse against any prior DmaTransferToGpu event.
    sycl::event DmaTransferToGpu(sycl::queue& q, void* dst_dev, int layer, int expert) const;

    void WaitPendingDma() const;
    uint8_t* LoadStagingPtr() const noexcept { return load_staging_; }

private:
    enum class ChunkKind : uint8_t {
        LargeContext = 0,
        LargeStandalone = 1,
        PinnedContext = 2,
        PinnedQueue = 3,
        AlignedHost = 4,
    };

    struct Chunk {
        uint8_t* ptr = nullptr;
        size_t bytes = 0;
        ChunkKind kind = ChunkKind::AlignedHost;
    };

    bool AllocateImpl(Context* ctx, sycl::queue* standalone_q, const Config& cfg,
                      const std::vector<uint8_t>& gpu_resident_mask,
                      std::string* error_message);

    Config cfg_{};
    Context* ctx_ = nullptr;
    std::unique_ptr<sycl::queue> standalone_q_;
    std::vector<Chunk> chunks_;
    std::vector<uint8_t*> slot_ptrs_;
    uint8_t* load_staging_ = nullptr;
    mutable sycl::event load_copy_event_{};
    mutable bool load_copy_pending_ = false;
    size_t resident_slots_ = 0;
    size_t allocated_bytes_ = 0;
    size_t large_page_chunks_ = 0;
    size_t pageable_chunks_ = 0;
    bool using_large_pages_ = false;
    bool registered_usm_ = false;
};

} // namespace aila::memory::moe_cache
