#include "HostSlotArena.hpp"
#include "HostMemoryOps.hpp"
#include "base/LargePages.hpp"
#include "base/Profiling.hpp"

#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <utility>

namespace aila::memory::moe_cache {

HostSlotArena::~HostSlotArena() {
    Release();
}

HostSlotArena::HostSlotArena(HostSlotArena&& other) noexcept {
    *this = std::move(other);
}

HostSlotArena& HostSlotArena::operator=(HostSlotArena&& other) noexcept {
    if (this == &other) return *this;
    Release();
    cfg_ = other.cfg_;
    ctx_ = std::exchange(other.ctx_, nullptr);
    standalone_q_ = std::move(other.standalone_q_);
    chunks_ = std::move(other.chunks_);
    slot_ptrs_ = std::move(other.slot_ptrs_);
    load_staging_ = std::exchange(other.load_staging_, nullptr);
    load_copy_event_ = other.load_copy_event_;
    load_copy_pending_ = std::exchange(other.load_copy_pending_, false);
    resident_slots_ = std::exchange(other.resident_slots_, 0);
    allocated_bytes_ = std::exchange(other.allocated_bytes_, 0);
    large_page_chunks_ = std::exchange(other.large_page_chunks_, 0);
    pageable_chunks_ = std::exchange(other.pageable_chunks_, 0);
    using_large_pages_ = std::exchange(other.using_large_pages_, false);
    registered_usm_ = std::exchange(other.registered_usm_, false);
    other.cfg_ = Config{};
    return *this;
}

void HostSlotArena::WaitPendingDma() const {
    if (load_copy_pending_) {
        load_copy_event_.wait_and_throw();
        load_copy_pending_ = false;
    }
}

void HostSlotArena::Release() noexcept {
    if (load_copy_pending_) {
        try { load_copy_event_.wait_and_throw(); } catch (...) {}
        load_copy_pending_ = false;
        load_copy_event_ = sycl::event{};
    }
    if (load_staging_) {
        try {
            if (ctx_) ctx_->free_host(load_staging_);
            else if (standalone_q_) sycl::free(load_staging_, *standalone_q_);
        } catch (...) {}
        load_staging_ = nullptr;
    }
    for (const auto& c : chunks_) {
        if (!c.ptr) continue;
        try {
            switch (c.kind) {
                case ChunkKind::LargeContext:
                    if (ctx_) ctx_->free_host(c.ptr);
                    break;
                case ChunkKind::LargeStandalone:
                    aila::memory::FreeLargePages(c.ptr, c.bytes);
                    break;
                case ChunkKind::PinnedContext:
                    if (ctx_) ctx_->free_host(c.ptr);
                    break;
                case ChunkKind::PinnedQueue:
                    if (standalone_q_) sycl::free(c.ptr, *standalone_q_);
                    break;
                case ChunkKind::AlignedHost:
                    PlatformAlignedFree(c.ptr);
                    break;
            }
        } catch (...) {}
    }
    chunks_.clear();
    slot_ptrs_.clear();
    ctx_ = nullptr;
    standalone_q_.reset();
    resident_slots_ = 0;
    allocated_bytes_ = 0;
    large_page_chunks_ = 0;
    pageable_chunks_ = 0;
    using_large_pages_ = false;
    registered_usm_ = false;
    cfg_ = Config{};
}

bool HostSlotArena::Allocate(Context& ctx, const Config& cfg,
                             const std::vector<uint8_t>& gpu_resident_mask,
                             std::string* error_message) {
    return AllocateImpl(&ctx, nullptr, cfg, gpu_resident_mask, error_message);
}

bool HostSlotArena::Allocate(sycl::queue& q, const Config& cfg,
                             const std::vector<uint8_t>& gpu_resident_mask,
                             std::string* error_message) {
    return AllocateImpl(nullptr, &q, cfg, gpu_resident_mask, error_message);
}

bool HostSlotArena::AllocateImpl(Context* ctx, sycl::queue* standalone_q, const Config& cfg,
                                 const std::vector<uint8_t>& gpu_resident_mask,
                                 std::string* error_message) {
    Release();
    if (cfg.num_layers <= 0 || cfg.num_experts_per_layer <= 0 || cfg.slot_bytes == 0) {
        if (error_message) *error_message = "HostSlotArena: invalid layers/experts/slot_bytes";
        return false;
    }
    const size_t total = static_cast<size_t>(cfg.num_layers) *
                         static_cast<size_t>(cfg.num_experts_per_layer);
    if (!gpu_resident_mask.empty() && gpu_resident_mask.size() != total) {
        if (error_message) *error_message = "HostSlotArena: gpu_resident_mask size mismatch";
        return false;
    }

    cfg_ = cfg;
    ctx_ = ctx;
    if (!ctx_ && standalone_q) {
        standalone_q_ = std::make_unique<sycl::queue>(*standalone_q);
    }

    slot_ptrs_.assign(total, nullptr);

    const int l_begin = cfg_.EffLayerBegin();
    const int l_end = cfg_.EffLayerEnd();
    const int E = cfg_.num_experts_per_layer;
    std::vector<size_t> to_alloc;
    to_alloc.reserve(total);
    for (int l = l_begin; l < l_end; ++l) {
        const size_t base = static_cast<size_t>(l) * static_cast<size_t>(E);
        for (int e = 0; e < E; ++e) {
            const size_t flat = base + static_cast<size_t>(e);
            if (gpu_resident_mask.empty() || gpu_resident_mask[flat] == 0) {
                to_alloc.push_back(flat);
            }
        }
    }

    resident_slots_ = to_alloc.size();
    const char* tag = cfg_.log_tag ? cfg_.log_tag : "MoeHostArena";

    if (cfg_.allocate_load_staging) {
        try {
            load_staging_ = ctx_
                ? static_cast<uint8_t*>(ctx_->alloc_host(cfg_.slot_bytes))
                : (standalone_q_ ? sycl::malloc_host<uint8_t>(cfg_.slot_bytes, *standalone_q_) : nullptr);
        } catch (const std::exception& e) {
            Release();
            if (error_message) *error_message = std::string(tag) + ": failed to allocate load staging: " + e.what();
            return false;
        }
        if (!load_staging_) {
            Release();
            if (error_message) *error_message = std::string(tag) + ": failed to allocate load staging";
            return false;
        }
    }

    if (to_alloc.empty()) {
        using_large_pages_ = (cfg_.alloc_policy == HostAllocPolicy::LargePagesStrict ||
                              cfg_.alloc_policy == HostAllocPolicy::LargePagesWithAlignedFallback);
        registered_usm_ = (ctx_ != nullptr);
        return true;
    }

    size_t per_chunk = 1;
    if (cfg_.max_slots_per_chunk > 0) {
        per_chunk = static_cast<size_t>(cfg_.max_slots_per_chunk);
    } else {
        const size_t max_bytes = std::max(cfg_.max_chunk_bytes, cfg_.slot_bytes);
        per_chunk = std::max<size_t>(1, max_bytes / cfg_.slot_bytes);
    }

    bool all_large = true;
    bool all_usm = true;
    bool warned_fallback = false;
    bool lp_disabled = (cfg_.alloc_policy == HostAllocPolicy::AlignedHostOnly);

    for (size_t off = 0; off < to_alloc.size(); off += per_chunk) {
        const size_t count = std::min(per_chunk, to_alloc.size() - off);
        const size_t raw_bytes = count * cfg_.slot_bytes;
        uint8_t* ptr = nullptr;
        size_t alloc_bytes = raw_bytes;
        ChunkKind kind = ChunkKind::AlignedHost;

        if (cfg_.alloc_policy == HostAllocPolicy::PinnedHostUsm) {
            all_large = false;
            try {
                if (ctx_) {
                    ptr = static_cast<uint8_t*>(ctx_->alloc_host(raw_bytes));
                    kind = ChunkKind::PinnedContext;
                } else if (standalone_q_) {
                    ptr = sycl::malloc_host<uint8_t>(raw_bytes, *standalone_q_);
                    kind = ChunkKind::PinnedQueue;
                }
            } catch (const std::exception& e) {
                Release();
                if (error_message) *error_message = std::string(tag) + ": pinned host alloc failed: " + e.what();
                return false;
            }
            if (!ptr) {
                Release();
                if (error_message) *error_message = std::string(tag) + ": pinned host alloc returned null";
                return false;
            }
            ++pageable_chunks_;
        } else if (cfg_.alloc_policy == HostAllocPolicy::LargePagesStrict) {
            alloc_bytes = aila::memory::LargePageAllocationSize(raw_bytes);
            try {
                if (ctx_) {
                    ptr = static_cast<uint8_t*>(ctx_->alloc_large_host(alloc_bytes));
                    kind = ChunkKind::LargeContext;
                    if (ptr) all_usm &= ctx_->is_large_host_registered(ptr);
                } else {
                    ptr = static_cast<uint8_t*>(aila::memory::AllocateLargePages(alloc_bytes));
                    kind = ChunkKind::LargeStandalone;
                    all_usm = false;
                }
            } catch (const std::exception& e) {
                unsigned long long avail_mb = 0, total_mb = 0;
#ifdef _WIN32
                MEMORYSTATUSEX status{};
                status.dwLength = sizeof(status);
                if (GlobalMemoryStatusEx(&status)) {
                    avail_mb = status.ullAvailPhys >> 20;
                    total_mb = status.ullTotalPhys >> 20;
                }
#endif
                char detail[512];
                std::snprintf(detail, sizeof(detail),
                    "%s: large-page alloc failed (chunks=%zu allocated=%.1f MiB per_chunk=%zu "
                    "count=%zu bytes=%.1f MiB resident_slots=%zu host_avail=%.0f MiB host_total=%.0f MiB err=%s)",
                    tag, chunks_.size(), static_cast<double>(allocated_bytes_) / 1048576.0,
                    per_chunk, count, static_cast<double>(alloc_bytes) / 1048576.0,
                    resident_slots_, static_cast<double>(avail_mb), static_cast<double>(total_mb), e.what());
                std::fprintf(stderr, "[%s] allocation failed: %s\n", tag, detail);
                std::fflush(stderr);
                Release();
                if (error_message) *error_message = detail;
                return false;
            }
            ++large_page_chunks_;
        } else {
            // LargePagesWithAlignedFallback or AlignedHostOnly
            if (!lp_disabled) {
                const size_t lp_bytes = aila::memory::LargePageAllocationSize(raw_bytes);
                try {
                    if (ctx_) {
                        ptr = static_cast<uint8_t*>(ctx_->alloc_large_host(lp_bytes));
                        if (ptr) {
                            alloc_bytes = lp_bytes;
                            kind = ChunkKind::LargeContext;
                            all_usm &= ctx_->is_large_host_registered(ptr);
                            ++large_page_chunks_;
                        }
                    } else {
                        ptr = static_cast<uint8_t*>(aila::memory::AllocateLargePages(lp_bytes));
                        if (ptr) {
                            alloc_bytes = lp_bytes;
                            kind = ChunkKind::LargeStandalone;
                            all_usm = false;
                            ++large_page_chunks_;
                        }
                    }
                } catch (const std::exception& e) {
                    ptr = nullptr;
                    lp_disabled = true;
                    if (!warned_fallback) {
                        warned_fallback = true;
                        AILA_LOG_WARN("[%s] Large-page allocation unavailable (%s); falling back to 64B-aligned RAM",
                                      tag, e.what());
                    }
                }
            }
            if (!ptr) {
                all_large = false;
                all_usm = false;
                alloc_bytes = raw_bytes;
                ptr = static_cast<uint8_t*>(PlatformAlignedAlloc(64, alloc_bytes));
                kind = ChunkKind::AlignedHost;
                if (!ptr) {
                    Release();
                    if (error_message) *error_message = std::string(tag) + ": aligned host alloc failed";
                    return false;
                }
                ++pageable_chunks_;
            }
        }

        chunks_.push_back(Chunk{ptr, alloc_bytes, kind});
        allocated_bytes_ += alloc_bytes;
        for (size_t i = 0; i < count; ++i) {
            slot_ptrs_[to_alloc[off + i]] = ptr + i * cfg_.slot_bytes;
        }
    }

    using_large_pages_ = all_large && !chunks_.empty();
    registered_usm_ = all_usm && !chunks_.empty();
    return true;
}

void HostSlotArena::ExchangeOwner(int layer, int incoming_expert, int outgoing_expert) {
    uint8_t* ptr = GetSlotPtr(layer, incoming_expert);
    if (!ptr || GetSlotPtr(layer, outgoing_expert) != nullptr ||
        outgoing_expert < 0 || outgoing_expert >= cfg_.num_experts_per_layer) {
        throw std::logic_error("HostSlotArena::ExchangeOwner: invalid RAM/GPU ownership exchange");
    }
    const size_t base = static_cast<size_t>(layer) * static_cast<size_t>(cfg_.num_experts_per_layer);
    slot_ptrs_[base + static_cast<size_t>(outgoing_expert)] = ptr;
    slot_ptrs_[base + static_cast<size_t>(incoming_expert)] = nullptr;
}

sycl::event HostSlotArena::DmaTransferToGpu(sycl::queue& q, void* dst_dev,
                                            int layer, int expert) const {
    const uint8_t* src = GetSlotPtr(layer, expert);
    if (!src || !dst_dev || !load_staging_) {
        throw std::logic_error("HostSlotArena::DmaTransferToGpu: requires RAM owner, GPU destination, and load staging");
    }
    if (load_copy_pending_) {
        load_copy_event_.wait_and_throw();
        load_copy_pending_ = false;
    }
    std::memcpy(load_staging_, src, cfg_.slot_bytes);
    load_copy_event_ = q.memcpy(dst_dev, load_staging_, cfg_.slot_bytes);
    load_copy_pending_ = true;
    return load_copy_event_;
}

} // namespace aila::memory::moe_cache
