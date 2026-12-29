#include "DeviceSlotPool.hpp"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace aila::memory::moe_cache {

DeviceSlotPool::~DeviceSlotPool() {
    Release();
}

DeviceSlotPool::DeviceSlotPool(DeviceSlotPool&& other) noexcept {
    *this = std::move(other);
}

DeviceSlotPool& DeviceSlotPool::operator=(DeviceSlotPool&& other) noexcept {
    if (this == &other) return *this;
    Release();
    cfg_ = other.cfg_;
    ctx_ = std::exchange(other.ctx_, nullptr);
    standalone_q_ = std::move(other.standalone_q_);
    chunks_ = std::move(other.chunks_);
    slot_ptrs_ = std::move(other.slot_ptrs_);
    slot_table_dev_ = std::exchange(other.slot_table_dev_, nullptr);
    total_slot_bytes_ = std::exchange(other.total_slot_bytes_, 0);
    other.cfg_ = Config{};
    return *this;
}

void DeviceSlotPool::Release() noexcept {
    auto free_dev = [&](void* ptr) {
        if (!ptr) return;
        if (ctx_) ctx_->free_device(ptr);
        else if (standalone_q_) sycl::free(ptr, *standalone_q_);
    };
    for (uint8_t* chunk : chunks_) {
        free_dev(chunk);
    }
    free_dev(slot_table_dev_);
    chunks_.clear();
    slot_ptrs_.clear();
    slot_table_dev_ = nullptr;
    ctx_ = nullptr;
    standalone_q_.reset();
    total_slot_bytes_ = 0;
    cfg_ = Config{};
}

bool DeviceSlotPool::Allocate(Context& ctx, const Config& cfg, std::string* error_message) {
    return AllocateImpl(&ctx, nullptr, cfg, error_message);
}

bool DeviceSlotPool::Allocate(sycl::queue& q, const Config& cfg, std::string* error_message) {
    return AllocateImpl(nullptr, &q, cfg, error_message);
}

bool DeviceSlotPool::AllocateImpl(Context* ctx, sycl::queue* standalone_q,
                                  const Config& cfg, std::string* error_message) {
    Release();
    if (cfg.num_slots < 0 || (cfg.num_slots > 0 && cfg.slot_bytes == 0) || cfg.total_experts == 0) {
        if (error_message) *error_message = "DeviceSlotPool: invalid slot count, slot_bytes, or total_experts";
        return false;
    }

    cfg_ = cfg;
    ctx_ = ctx;
    if (!ctx_ && standalone_q) {
        standalone_q_ = std::make_unique<sycl::queue>(*standalone_q);
    }

    auto alloc_dev = [&](size_t bytes) -> void* {
        if (ctx_) return ctx_->alloc_device(bytes);
        if (standalone_q_) return sycl::malloc_device<uint8_t>(bytes, *standalone_q_);
        return nullptr;
    };

    try {
        if (cfg_.num_slots > 0) {
            size_t per_chunk = 1;
            if (cfg_.max_slots_per_chunk > 0) {
                per_chunk = static_cast<size_t>(cfg_.max_slots_per_chunk);
            } else {
                const size_t max_bytes = std::max(cfg_.max_chunk_bytes, cfg_.slot_bytes);
                per_chunk = std::max<size_t>(1, max_bytes / cfg_.slot_bytes);
            }
            slot_ptrs_.reserve(static_cast<size_t>(cfg_.num_slots));
            int remaining = cfg_.num_slots;
            while (remaining > 0) {
                const int take = static_cast<int>(std::min<size_t>(static_cast<size_t>(remaining), per_chunk));
                const size_t bytes = static_cast<size_t>(take) * cfg_.slot_bytes;
                auto* chunk = static_cast<uint8_t*>(alloc_dev(bytes));
                if (!chunk) {
                    Release();
                    if (error_message) *error_message = "DeviceSlotPool: device chunk allocation returned null";
                    return false;
                }
                chunks_.push_back(chunk);
                total_slot_bytes_ += bytes;
                for (int i = 0; i < take; ++i) {
                    slot_ptrs_.push_back(chunk + static_cast<size_t>(i) * cfg_.slot_bytes);
                }
                remaining -= take;
            }
        }

        slot_table_dev_ = static_cast<int32_t*>(alloc_dev(cfg_.total_experts * sizeof(int32_t)));
        if (!slot_table_dev_) {
            Release();
            if (error_message) *error_message = "DeviceSlotPool: slot_table_dev allocation returned null";
            return false;
        }
        sycl::queue& q = ctx_ ? ctx_->queue() : *standalone_q_;
        q.fill(slot_table_dev_, kNotResident, cfg_.total_experts).wait_and_throw();
        return true;
    } catch (const std::exception& e) {
        Release();
        if (error_message) *error_message = std::string("DeviceSlotPool: allocation failed: ") + e.what();
        return false;
    }
}

sycl::event DeviceSlotPool::SyncSlotTableAsync(sycl::queue& q, const int32_t* host_table,
                                               size_t count) const {
    if (!slot_table_dev_ || !host_table || count == 0) return {};
    if (count > cfg_.total_experts) {
        throw std::out_of_range("DeviceSlotPool::SyncSlotTableAsync: count exceeds total_experts");
    }
    return q.memcpy(slot_table_dev_, host_table, count * sizeof(int32_t));
}

void DeviceSlotPool::SyncSlotTableBlocking(Context& ctx, const int32_t* host_table,
                                           size_t count) const {
    if (!slot_table_dev_ || !host_table || count == 0) return;
    if (count > cfg_.total_experts) {
        throw std::out_of_range("DeviceSlotPool::SyncSlotTableBlocking: count exceeds total_experts");
    }
    ctx.memcpy_h2d(slot_table_dev_, host_table, count * sizeof(int32_t));
}

} // namespace aila::memory::moe_cache
