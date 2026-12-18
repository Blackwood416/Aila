#pragma once

#include <sycl/sycl.hpp>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <new>
#include <stdexcept>
#include <unordered_map>
#include <memory>
#include <typeindex>
#include "memory/AllocationBudget.hpp"
#include "memory/LargePages.hpp"
#include "core/AsyncErrorState.hpp"
#include "core/ExecutionTrace.hpp"
#include "core/UncachedHostAllocation.hpp"
#ifdef __linux__
#include "utils/DxgiMemory.hpp"
#endif
#include "utils/EnvUtils.hpp"

// ============================================================
// SYCL + Aurex 运行时上下文
// ============================================================
namespace aurex {
class Context;
}

class Context {
    using Trace = aila::diagnostics::ExecutionTrace;
    using TraceScope = aila::diagnostics::ExecutionScope;
    using TraceStage = aila::diagnostics::ExecutionStage;
public:
    Context() : Context(nullptr) {}
    explicit Context(Trace* trace, bool enableProfiling = false)
        : trace_(trace), async_errors_(std::make_shared<aila::AsyncErrorState>()),
          q_(select_default_device(),
             [errors = async_errors_](sycl::exception_list exceptions) noexcept {
                 for (const auto& error : exceptions) errors->Record(error);
             },
             enableProfiling
                 ? sycl::property_list{sycl::property::queue::in_order(),
                                       sycl::property::queue::enable_profiling()}
                 : sycl::property_list{sycl::property::queue::in_order()}) {
        TraceScope stage(trace_, TraceStage::ContextInitialize);
        stage.Complete();
        CheckTrace();
    }

    Context(const Context&) = delete;
    Context& operator=(const Context&) = delete;

    ~Context() {
        // This marks body cleanup only. Queue/stream destruction follows the
        // body; the owning DeviceState keeps the writer alive beyond that.
        TraceScope stage(trace_, TraceStage::ContextRelease);
        // Execution-domain owners record failures before teardown. Legacy
        // Context users still need the queue drained before cached USM dies.
        try { synchronize(); } catch (...) {}
        release_execution_resources();
        stage.Complete();
    }

    sycl::queue& queue() { async_errors_->Rethrow(); CheckTrace(); return q_; }
    aurex::Context& aurex();
    std::shared_ptr<aurex::Context> aurex_shared();
    bool has_aurex() const noexcept { return static_cast<bool>(aurex_ctx_); }

    // USM Device memory allocation
    void* alloc_device(size_t bytes) {
        return allocate(bytes, false);
    }

    void* alloc_host(size_t bytes) {
        return allocate(bytes, true);
    }

    // Level Zero host USM with the uncached bias, required for device code that
    // polls host-published doorbells. Counted against the pinned-host budget.
    void* alloc_host_uncached(size_t bytes) {
        async_errors_->Rethrow();
        CheckTrace();
        if (!bytes) {
            throw std::invalid_argument(
                "Uncached host allocation must have positive size");
        }
        host_budget_.Check(bytes, "Uncached host");
        const auto allocation =
            aila::memory::AllocateUncachedHost(q_.get_context(), bytes);
        bool recorded = false;
        try {
            const auto inserted = alloc_bytes_.emplace(
                allocation.ptr,
                Allocation{bytes, AllocationKind::UncachedHost,
                           allocation.native_context});
            if (!inserted.second) {
                throw std::runtime_error(
                    "Uncached host allocation returned a duplicate pointer");
            }
            recorded = true;
            host_budget_.Acquire(bytes, "Uncached host");
            return allocation.ptr;
        } catch (...) {
            if (recorded) {
                alloc_bytes_.erase(allocation.ptr);
            }
            aila::memory::FreeUncachedHost(
                allocation.native_context, allocation.ptr);
            throw;
        }
    }

    // Explicitly resident CPU storage. When supported by the active SYCL
    // backend (e.g. oneAPI 2026.2 + Level Zero v2) and enabled, registers the
    // native 2 MB large-page allocation with Level Zero for zero-copy DMA/access
    // without replacing the underlying Windows large-page allocator.
    void* alloc_large_host(size_t bytes) {
        async_errors_->Rethrow();
        CheckTrace();
        bytes = aila::memory::LargePageAllocationSize(bytes);
        host_budget_.Check(bytes, "Large-page host");
        void* ptr = aila::memory::AllocateLargePages(bytes);
        bool registered = false;
#if __has_include(<sycl/ext/oneapi/experimental/register_host_memory.hpp>)
        if (should_register_large_host_memory() &&
            q_.get_device().has(sycl::aspect::ext_oneapi_register_host_memory)) {
            try {
                sycl::ext::oneapi::experimental::register_host_memory(
                    ptr, bytes, q_.get_context());
                registered = true;
            } catch (...) {
                registered = false;
            }
        }
#endif
        try {
            alloc_bytes_.emplace(
                ptr, Allocation{bytes, AllocationKind::LargePageHost,
                                nullptr, registered});
            host_budget_.Acquire(bytes, "Large-page host");
            return ptr;
        } catch (...) {
            alloc_bytes_.erase(ptr);
#if __has_include(<sycl/ext/oneapi/experimental/register_host_memory.hpp>)
            if (registered) {
                try {
                    sycl::ext::oneapi::experimental::unregister_host_memory(
                        ptr, q_.get_context());
                } catch (...) {}
            }
#endif
            aila::memory::FreeLargePages(ptr, bytes);
            throw;
        }
    }

    bool is_large_host_registered(const void* ptr) const {
        if (!ptr) return false;
        const auto addr = reinterpret_cast<std::uintptr_t>(ptr);
        for (const auto& entry : alloc_bytes_) {
            if (entry.second.kind == AllocationKind::LargePageHost &&
                entry.second.host_registered) {
                const auto start = reinterpret_cast<std::uintptr_t>(entry.first);
                if (addr >= start && addr < start + entry.second.bytes) {
                    return true;
                }
            }
        }
        return false;
    }

    void free_device(void* ptr) {
        if (!ptr) return;
        if (precomputed_argmax_.valid && precomputed_argmax_.logits_ptr == ptr) {
            precomputed_argmax_.valid = false;
        }
        // Any device free could release a backing buffer containing cached_device_token_.dev_ptr.
        cached_device_token_.valid = false;
        auto it = alloc_bytes_.find(ptr);
        aila::diagnostics::ExecutionFields fields;
        AllocationKind kind = AllocationKind::Device;
        void* native_context = nullptr;
        bool host_registered = false;
        if (it != alloc_bytes_.end()) {
            fields.bytes = it->second.bytes;
            fields.memory = it->second.IsHost()
                                ? aila::diagnostics::TraceMemory::PinnedHost
                                : aila::diagnostics::TraceMemory::Device;
            kind = it->second.kind;
            native_context = it->second.native_context;
            host_registered = it->second.host_registered;
        }
        TraceScope stage(trace_, TraceStage::UsmFree, fields);
        if (it != alloc_bytes_.end()) {
            auto& budget = it->second.IsHost() ? host_budget_ : device_budget_;
            budget.Release(it->second.bytes);
            alloc_bytes_.erase(it);
        }
        switch (kind) {
        case AllocationKind::LargePageHost:
#if __has_include(<sycl/ext/oneapi/experimental/register_host_memory.hpp>)
            if (host_registered) {
                try {
                    sycl::ext::oneapi::experimental::unregister_host_memory(
                        ptr, q_.get_context());
                } catch (...) {}
            }
#endif
            aila::memory::FreeLargePages(ptr, fields.bytes);
            break;
        case AllocationKind::UncachedHost:
            aila::memory::FreeUncachedHost(native_context, ptr);
            break;
        case AllocationKind::Device:
        case AllocationKind::PinnedHost:
            sycl::free(ptr, q_);
            break;
        }
        stage.Complete(); // Never throw a trace error from a resource free.
    }

    void free_host(void* ptr) { free_device(ptr); }

    void set_allocation_limits(size_t deviceBytes, size_t pinnedHostBytes) {
        if ((deviceBytes && device_budget_.Current() > deviceBytes) ||
            (pinnedHostBytes && host_budget_.Current() > pinnedHostBytes)) {
            throw aila::memory::AllocationLimitExceeded("Existing");
        }
        device_budget_.SetLimit(deviceBytes);
        host_budget_.SetLimit(pinnedHostBytes);
    }

    void check_device_allocation(size_t bytes) const {
        device_budget_.Check(bytes, "Device");
    }

    // Track external device USM owned by auxiliary runtimes (e.g. Aurex DeviceArena / GraphControl)
    // in the same device budget ledger so admission tests and memory ceilings remain exact.
    void track_external_device_bytes(size_t bytes) {
        if (bytes == 0) return;
        device_budget_.Acquire(bytes, "Device");
    }

    void release_external_device_bytes(size_t bytes) noexcept {
        if (bytes == 0) return;
        device_budget_.Release(bytes);
    }

    // One instance per Context, never per process/thread. All accesses use the
    // same external execution lock as queue submission and mutable bindings.
    template <typename T>
    T& workspace() {
        const std::type_index key(typeid(T));
        auto it = workspaces_.find(key);
        if (it == workspaces_.end()) {
            it = workspaces_.emplace(key, std::make_shared<T>(*this)).first;
        }
        return *static_cast<T*>(it->second.get());
    }

    // Shared device scratch buffer owned by Context and released on teardown.
    void* scratchpad_bytes(size_t bytes) {
        if (!bytes) return nullptr;
        if (bytes > scratchpad_capacity_) {
            synchronize();
            void* replacement = alloc_device(bytes);
            free_device(scratchpad_);
            scratchpad_ = replacement;
            scratchpad_capacity_ = bytes;
        }
        return scratchpad_;
    }

    // Requires a drained queue. This also drops primitive caches owned by a
    // workspace; surviving models rebind shared scratch before their next use.
    void release_execution_resources() {
        TraceScope stage(trace_, TraceStage::WorkspaceRelease);
        clear_precomputed_argmax();
        clear_cached_device_token();
        workspaces_.clear();
        aurex_ctx_.reset();
        free_device(scratchpad_);
        scratchpad_ = nullptr;
        scratchpad_capacity_ = 0;
        stage.Complete();
    }

    // Zero-allocation 1-shot handoff between native L0 Decode Graph in-graph argmax
    // and downstream ops::argmax / next-step forward. Pure host scalars (0 bytes USM).
    void set_precomputed_argmax(const void* logits_ptr, int vocab_size, int token_id) noexcept {
        precomputed_argmax_ = {logits_ptr, vocab_size, token_id, logits_ptr != nullptr && vocab_size > 0};
    }

    bool consume_precomputed_argmax(const void* logits_ptr, int vocab_size, int* out_token_id) noexcept {
        if (!precomputed_argmax_.valid ||
            precomputed_argmax_.logits_ptr != logits_ptr ||
            precomputed_argmax_.vocab_size != vocab_size) {
            return false;
        }
        precomputed_argmax_.valid = false;
        if (out_token_id) {
            *out_token_id = precomputed_argmax_.token_id;
        }
        return true;
    }

    void clear_precomputed_argmax() noexcept {
        precomputed_argmax_.valid = false;
    }

    void set_cached_device_token(const void* dev_ptr, int token_id) noexcept {
        cached_device_token_ = {dev_ptr, token_id, dev_ptr != nullptr};
    }

    bool consume_cached_device_token(const void* dev_ptr, int* out_token_id) noexcept {
        if (!cached_device_token_.valid || cached_device_token_.dev_ptr != dev_ptr) {
            return false;
        }
        cached_device_token_.valid = false;
        if (out_token_id) {
            *out_token_id = cached_device_token_.token_id;
        }
        return true;
    }

    void clear_cached_device_token() noexcept {
        cached_device_token_.valid = false;
    }

    // Decode has a dedicated primitive. Bound additional shape specializations
    // so varying prompt lengths cannot accumulate one primitive per request.
    template <typename Cache>
    void make_primitive_cache_room(Cache& cache) {
        constexpr size_t maxEntries = 16;
        if (cache.size() >= maxEntries) {
            synchronize();
            cache.erase(cache.begin());
        }
    }

    // Host -> Device copy (blocking, for synchronous operations)
    void memcpy_h2d(void* dst, const void* src, size_t bytes) {
        clear_cached_device_token();
        TraceScope stage(trace_, TraceStage::CopyH2DWait);
#ifdef __linux__
        // Linux Intel Level Zero (both V1 and V2 for >4 MiB) silently shifts
        // unaligned host->device copies from read-only mmap ranges. Stage any
        // unaligned source through a 64-byte-aligned bounce buffer.
        if (bytes > 0 && src && (reinterpret_cast<std::uintptr_t>(src) & 63u) != 0) {
            auto& q = queue();
            constexpr size_t kStackChunk = 4096;
            if (bytes <= kStackChunk) {
                alignas(64) std::uint8_t stack_bounce[kStackChunk];
                std::memcpy(stack_bounce, src, bytes);
                q.memcpy(dst, stack_bounce, bytes).wait_and_throw();
            } else {
                constexpr size_t kHeapChunk = 4u << 20;
                const size_t buf_size = std::min(bytes, kHeapChunk);
                struct AlignedDeleter {
                    void operator()(void* p) const noexcept {
                        ::operator delete(p, std::align_val_t{64});
                    }
                };
                std::unique_ptr<void, AlignedDeleter> bounce(
                    ::operator new(buf_size, std::align_val_t{64}));
                const auto* src_bytes = static_cast<const std::uint8_t*>(src);
                auto* dst_bytes = static_cast<std::uint8_t*>(dst);
                for (size_t off = 0; off < bytes; off += buf_size) {
                    const size_t n = std::min(buf_size, bytes - off);
                    std::memcpy(bounce.get(), src_bytes + off, n);
                    q.memcpy(dst_bytes + off, bounce.get(), n).wait_and_throw();
                }
            }
        } else
#endif
        {
            queue().memcpy(dst, src, bytes).wait_and_throw();
        }
        async_errors_->Rethrow();
        if (bytes == sizeof(int) && dst && src) {
            set_cached_device_token(dst, *static_cast<const int*>(src));
        }
        stage.Complete();
        CheckTrace();
    }

    // Device -> Host copy (blocking, for synchronous operations)
    void memcpy_d2h(void* dst, const void* src, size_t bytes) {
        TraceScope stage(trace_, TraceStage::CopyD2HWait);
        queue().memcpy(dst, src, bytes).wait_and_throw();
        async_errors_->Rethrow();
        stage.Complete();
        CheckTrace();
    }

    // Async Host -> Device copy (non-blocking, for pipeline)
    sycl::event memcpy_h2d_async(void* dst, const void* src, size_t bytes) {
        clear_cached_device_token();
        return queue().memcpy(dst, src, bytes);  // No wait!
    }

    // Async Device -> Host copy (non-blocking, for pipeline)
    sycl::event memcpy_d2h_async(void* dst, const void* src, size_t bytes) {
        return queue().memcpy(dst, src, bytes);  // No wait!
    }

    void synchronize() {
        // Always attempt to drain, including after a recorded fault. A custom
        // async handler records rather than terminates; explicitly rethrow so
        // DeviceRuntime can fault the domain and stop the remaining requests.
        TraceScope stage(trace_, TraceStage::QueueWait);
        async_errors_->DrainAndRethrow([&] { q_.wait_and_throw(); });
        stage.Complete();
        CheckTrace(); // Check only after drain, preserving any device first cause.
    }

    bool drain_noexcept() noexcept {
        try {
            synchronize();
            return true;
        } catch (...) {
            return false;
        }
    }

    size_t current_allocated_bytes() const { return device_budget_.Current(); }
    size_t peak_allocated_bytes() const { return device_budget_.Peak(); }
    size_t current_pinned_host_bytes() const { return host_budget_.Current(); }
    size_t peak_pinned_host_bytes() const { return host_budget_.Peak(); }
    size_t device_allocation_count() const { return device_budget_.Count(); }
    size_t pinned_host_allocation_count() const { return host_budget_.Count(); }
    size_t device_allocation_limit() const { return device_budget_.Limit(); }
    size_t pinned_host_allocation_limit() const { return host_budget_.Limit(); }

private:
    static inline sycl::device select_default_device() {
        aila::env::ensure_sycl_runtime_initialized();
#ifdef __linux__
        aila::EnsureLocalVramMonitorInitialized();
#endif
        return sycl::device(sycl::default_selector_v);
    }

    // Borrowed from DeviceState, whose writer is destroyed after this Context.
    Trace* trace_ = nullptr;
    void CheckTrace() const { if (trace_) trace_->Check(); }
    // Declared before q_: it also remains alive in the handler's shared capture.
    std::shared_ptr<aila::AsyncErrorState> async_errors_;
    sycl::queue q_;
    enum class AllocationKind : unsigned char {
        Device,
        PinnedHost,
        UncachedHost,
        LargePageHost,
    };
    struct Allocation {
        size_t bytes;
        AllocationKind kind;
        void* native_context = nullptr;
        bool host_registered = false;

        bool IsHost() const noexcept { return kind != AllocationKind::Device; }
    };

    static bool should_register_large_host_memory() noexcept {
        static const bool enabled = []() {
#ifdef _WIN32
            char* v = nullptr;
            size_t len = 0;
            if (_dupenv_s(&v, &len, "AILA_REGISTER_LARGE_HOST_MEMORY") != 0 || !v) {
                return true;
            }
            const bool ok = !(*v == '0' && v[1] == '\0');
            free(v);
            return ok;
#else
            const char* v = std::getenv("AILA_REGISTER_LARGE_HOST_MEMORY");
            if (!v || !*v) return true;
            return !(v[0] == '0' && v[1] == '\0');
#endif
        }();
        return enabled;
    }
    std::unordered_map<void*, Allocation> alloc_bytes_;
    aila::memory::AllocationBudget device_budget_, host_budget_;
    std::unordered_map<std::type_index, std::shared_ptr<void>> workspaces_;
    std::shared_ptr<aurex::Context> aurex_ctx_;
    void* scratchpad_ = nullptr;
    size_t scratchpad_capacity_ = 0;
    struct PrecomputedArgmax {
        const void* logits_ptr = nullptr;
        int vocab_size = 0;
        int token_id = 0;
        bool valid = false;
    };
    struct CachedDeviceToken {
        const void* dev_ptr = nullptr;
        int token_id = 0;
        bool valid = false;
    };
    PrecomputedArgmax precomputed_argmax_{};
    CachedDeviceToken cached_device_token_{};

    void* allocate(size_t bytes, bool host) {
        async_errors_->Rethrow();
        CheckTrace();
        if (!bytes) throw std::invalid_argument("USM allocation must have positive size");
        auto& budget = host ? host_budget_ : device_budget_;
        const char* kind = host ? "Pinned host" : "Device";
        budget.Check(bytes, kind);
        void* ptr = nullptr;
        try {
            ptr = host ? sycl::malloc_host(bytes, q_) : sycl::malloc_device(bytes, q_);
            if (!ptr) throw std::runtime_error("USM allocation failed: " + std::to_string(bytes) + " bytes");
            alloc_bytes_.emplace(
                ptr, Allocation{bytes, host ? AllocationKind::PinnedHost
                                            : AllocationKind::Device});
            budget.Acquire(bytes, kind);
            return ptr;
        } catch (...) {
            if (ptr) sycl::free(ptr, q_);
            throw;
        }
    }
};
