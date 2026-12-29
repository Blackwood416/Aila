#pragma once

#include "MoeCacheTypes.hpp"
#include "core/Context.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>
#include <sycl/sycl.hpp>

namespace aila::memory::moe_cache {

// Chunked GPU VRAM slot pool + device-resident flat slot_table_dev_.
// Hot-path GetSlotPtr(slot_id) is an inline O(1) vector lookup.
class DeviceSlotPool {
public:
    struct Config {
        int num_slots = 0;
        size_t slot_bytes = 0;
        size_t total_experts = 0; // slot_table_dev_ element count
        size_t max_chunk_bytes = 1024ULL * 1024ULL * 1024ULL;
        int max_slots_per_chunk = 0; // 0 => derived from max_chunk_bytes
    };

    DeviceSlotPool() = default;
    ~DeviceSlotPool();
    DeviceSlotPool(DeviceSlotPool&& other) noexcept;
    DeviceSlotPool& operator=(DeviceSlotPool&& other) noexcept;
    DeviceSlotPool(const DeviceSlotPool&) = delete;
    DeviceSlotPool& operator=(const DeviceSlotPool&) = delete;

    bool Allocate(Context& ctx, const Config& cfg, std::string* error_message = nullptr);
    bool Allocate(sycl::queue& q, const Config& cfg, std::string* error_message = nullptr);
    void Release() noexcept;

    bool IsAllocated() const noexcept { return slot_table_dev_ != nullptr && (!slot_ptrs_.empty() || cfg_.num_slots == 0); }
    int NumSlots() const noexcept { return static_cast<int>(slot_ptrs_.size()); }
    size_t SlotBytes() const noexcept { return cfg_.slot_bytes; }
    size_t TotalSlotBytes() const noexcept { return total_slot_bytes_; }
    size_t TotalExperts() const noexcept { return cfg_.total_experts; }
    size_t ChunkCount() const noexcept { return chunks_.size(); }

    inline uint8_t* GetSlotPtr(int slot_id) const noexcept {
        if (slot_id < 0 || slot_id >= static_cast<int>(slot_ptrs_.size())) return nullptr;
        return slot_ptrs_[static_cast<size_t>(slot_id)];
    }

    int32_t* DeviceSlotTable() const noexcept { return slot_table_dev_; }

    sycl::event SyncSlotTableAsync(sycl::queue& q, const int32_t* host_table, size_t count) const;
    void SyncSlotTableBlocking(Context& ctx, const int32_t* host_table, size_t count) const;

private:
    bool AllocateImpl(Context* ctx, sycl::queue* standalone_q, const Config& cfg,
                      std::string* error_message);

    Config cfg_{};
    Context* ctx_ = nullptr;
    std::unique_ptr<sycl::queue> standalone_q_;
    std::vector<uint8_t*> chunks_;
    std::vector<uint8_t*> slot_ptrs_;
    int32_t* slot_table_dev_ = nullptr;
    size_t total_slot_bytes_ = 0;
};

} // namespace aila::memory::moe_cache
