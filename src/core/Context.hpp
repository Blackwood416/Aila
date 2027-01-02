#pragma once

#include <sycl/sycl.hpp>
#include <algorithm>
#include <array>
#include <chrono>
#include <utility>
#include <vector>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <mutex>
#include <new>
#include <stdexcept>
#include <unordered_map>
#include <memory>
#include <typeindex>
#include "base/AllocationBudget.hpp"
#include "base/LargePages.hpp"
#include "core/AsyncErrorState.hpp"
#include "base/GpuTopologyGuard.hpp"
#include "base/PipelineConfig.hpp"
#include "core/ExecutionTrace.hpp"
#include "core/UncachedHostAllocation.hpp"
#ifdef __linux__
#include "base/DxgiMemory.hpp"
#endif
#include "base/EnvUtils.hpp"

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

    // Multi-GPU / pipeline stage constructor sharing an explicit sycl::context
    // across devices on the same Level Zero driver (or virtual stages on 1 GPU).
    Context(const sycl::context& shared_ctx, const sycl::device& dev,
            Trace* trace = nullptr, bool enableProfiling = false)
        : trace_(trace), async_errors_(std::make_shared<aila::AsyncErrorState>()),
          q_(shared_ctx, dev,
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

    struct GpuDeviceInfo {
        int index = -1;
        sycl::device device;
        std::string name;
        uint32_t vendor_id = 0;
        uint32_t device_id = 0;
        uint64_t global_mem_bytes = 0;
        bool integrated = false;
        int driver_index = -1;
        aila::multigpu::GpuArch arch = aila::multigpu::GpuArch::Unknown;
        bool has_luid = false;
        std::array<uint8_t, 8> luid{};

        aila::multigpu::GpuDeviceProfile to_profile() const {
            aila::multigpu::GpuDeviceProfile p{};
            p.l0_index = index;
            p.vendor_id = vendor_id;
            p.device_id = device_id;
            p.vram_bytes = global_mem_bytes;
            p.integrated = integrated;
            p.driver_index = driver_index;
            p.name = name;
            p.arch = arch;
            return p;
        }
    };

    static void query_device_pci_ids(const sycl::device& dev, uint32_t& out_vendor, uint32_t& out_device) noexcept {
        out_vendor = 0;
        out_device = 0;
#if defined(AILA_HAS_LEVEL_ZERO)
        try {
            if (dev.get_backend() == sycl::backend::ext_oneapi_level_zero) {
                const ze_device_handle_t ze_dev =
                    sycl::get_native<sycl::backend::ext_oneapi_level_zero>(dev);
                if (ze_dev) {
                    ze_device_properties_t props{};
                    props.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES;
                    if (zeDeviceGetProperties(ze_dev, &props) == ZE_RESULT_SUCCESS) {
                        out_vendor = props.vendorId;
                        out_device = props.deviceId;
                        return;
                    }
                }
            }
        } catch (...) {}
#endif
        try { out_vendor = dev.get_info<sycl::info::device::vendor_id>(); } catch (...) {}
    }

    static bool query_device_luid(const sycl::device& dev, std::array<uint8_t, 8>& out_luid) noexcept {
        out_luid.fill(0);
#if defined(AILA_HAS_LEVEL_ZERO)
        try {
            if (dev.get_backend() != sycl::backend::ext_oneapi_level_zero) return false;
            const ze_device_handle_t ze_dev =
                sycl::get_native<sycl::backend::ext_oneapi_level_zero>(dev);
            if (!ze_dev) return false;
            ze_device_luid_ext_properties_t luid_props{};
            luid_props.stype = ZE_STRUCTURE_TYPE_DEVICE_LUID_EXT_PROPERTIES;
            ze_device_properties_t props{};
            props.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES;
            props.pNext = &luid_props;
            if (zeDeviceGetProperties(ze_dev, &props) == ZE_RESULT_SUCCESS &&
                luid_props.nodeMask != 0) {
                std::memcpy(out_luid.data(), luid_props.luid.id, out_luid.size());
                return true;
            }
        } catch (...) {}
#else
        (void)dev;
#endif
        return false;
    }

    bool query_device_luid(std::array<uint8_t, 8>& out_luid) const noexcept {
        return query_device_luid(q_.get_device(), out_luid);
    }

    // Format an 8-byte Windows LUID (LowPart @ [0..3], HighPart @ [4..7]) to
    // match DXGI / PDH / SystemTelemetry luidText: "luid_0xHHHHHHHH_0xLLLLLLLL".
    static std::string format_luid_text(const std::array<uint8_t, 8>& luid) {
        uint32_t low = 0;
        uint32_t high = 0;
        std::memcpy(&low, luid.data(), 4);
        std::memcpy(&high, luid.data() + 4, 4);
        char buf[40];
        std::snprintf(buf, sizeof(buf), "luid_0x%08lX_0x%08lX",
                      static_cast<unsigned long>(high),
                      static_cast<unsigned long>(low));
        return std::string(buf);
    }

    static bool is_integrated_gpu(const sycl::device& dev) noexcept {
#if defined(AILA_HAS_LEVEL_ZERO)
        try {
            if (dev.get_backend() == sycl::backend::ext_oneapi_level_zero) {
                const ze_device_handle_t ze_dev =
                    sycl::get_native<sycl::backend::ext_oneapi_level_zero>(dev);
                if (ze_dev) {
                    ze_device_properties_t props{};
                    props.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES;
                    if (zeDeviceGetProperties(ze_dev, &props) == ZE_RESULT_SUCCESS) {
                        return (props.flags & ZE_DEVICE_PROPERTY_FLAG_INTEGRATED) != 0;
                    }
                }
            }
        } catch (...) {}
#endif
        return false;
    }

    // Enumerates Level Zero GPU devices (or all SYCL GPUs if Level Zero unavailable).
    // Indices always follow the raw Level Zero enumeration order (matching sycl-ls,
    // ONEAPI_DEVICE_SELECTOR=level_zero:<idx>, and AilaMultiGpuProbe).
    static std::vector<GpuDeviceInfo> enumerate_gpu_devices(bool discrete_only = false) {
        aila::env::ensure_sycl_runtime_initialized();
#ifdef __linux__
        aila::EnsureLocalVramMonitorInitialized();
#endif
        std::vector<GpuDeviceInfo> l0_gpus;
        std::vector<GpuDeviceInfo> fallback_gpus;
        int l0_driver_idx = 0;
        int fb_driver_idx = 0;
        for (const auto& plat : sycl::platform::get_platforms()) {
            const bool is_l0 = (plat.get_backend() == sycl::backend::ext_oneapi_level_zero);
            const auto devs = plat.get_devices(sycl::info::device_type::gpu);
            if (devs.empty()) continue;
            const int drv_idx = is_l0 ? l0_driver_idx++ : fb_driver_idx++;
            for (const auto& dev : devs) {
                GpuDeviceInfo info{};
                info.device = dev;
                info.driver_index = drv_idx;
                try { info.name = dev.get_info<sycl::info::device::name>(); } catch (...) {}
                try { info.global_mem_bytes = dev.get_info<sycl::info::device::global_mem_size>(); } catch (...) {}
                query_device_pci_ids(dev, info.vendor_id, info.device_id);
                info.integrated = is_integrated_gpu(dev);
                info.arch = aila::multigpu::ClassifyGpuArch(info.vendor_id, info.device_id, info.integrated);
                info.has_luid = query_device_luid(dev, info.luid);
                if (is_l0) l0_gpus.push_back(std::move(info));
                else fallback_gpus.push_back(std::move(info));
            }
        }
        auto& pool = !l0_gpus.empty() ? l0_gpus : fallback_gpus;
        for (size_t i = 0; i < pool.size(); ++i) {
            pool[i].index = static_cast<int>(i);
        }
        if (!discrete_only) return pool;
        std::vector<GpuDeviceInfo> result;
        for (const auto& g : pool) {
            if (!g.integrated) result.push_back(g);
        }
        return result.empty() ? pool : result;
    }

    static std::vector<aila::multigpu::GpuDeviceProfile> to_profiles(
        const std::vector<GpuDeviceInfo>& gpus) {
        std::vector<aila::multigpu::GpuDeviceProfile> profiles;
        profiles.reserve(gpus.size());
        for (const auto& g : gpus) profiles.push_back(g.to_profile());
        return profiles;
    }

    aila::multigpu::GpuDeviceProfile device_profile() const {
        const sycl::device dev = q_.get_device();
        aila::multigpu::GpuDeviceProfile p{};
        p.l0_index = 0;
        try { p.name = dev.get_info<sycl::info::device::name>(); } catch (...) {}
        try { p.vram_bytes = dev.get_info<sycl::info::device::global_mem_size>(); } catch (...) {}
        query_device_pci_ids(dev, p.vendor_id, p.device_id);
        p.integrated = is_integrated_gpu(dev);
        p.arch = aila::multigpu::ClassifyGpuArch(p.vendor_id, p.device_id, p.integrated);
        const auto gpus = enumerate_gpu_devices(/*discrete_only=*/false);
        for (const auto& g : gpus) {
            if (g.device == dev) {
                p.l0_index = g.index;
                p.driver_index = g.driver_index;
                break;
            }
        }
        return p;
    }

    // Lightweight H2D/D2H host-pinned copy bandwidth probe (default 16 MiB).
    // Never throws; returns {0.0, 0.0} on failure so startup is never blocked.
    std::pair<double, double> measure_host_bandwidth_gbps(size_t probe_bytes = 16ull << 20) noexcept {
        if (probe_bytes == 0) return {0.0, 0.0};
        void* d_buf = nullptr;
        void* h_buf = nullptr;
        try {
            q_.wait_and_throw();
            d_buf = sycl::malloc_device(probe_bytes, q_);
            h_buf = sycl::malloc_host(probe_bytes, q_);
            if (!d_buf || !h_buf) {
                if (d_buf) sycl::free(d_buf, q_);
                if (h_buf) sycl::free(h_buf, q_);
                return {0.0, 0.0};
            }
            std::memset(h_buf, 0x5A, (std::min)(probe_bytes, size_t(1ull << 20)));
            const size_t warm_bytes = (std::min)(probe_bytes, size_t(1ull << 20));
            q_.memcpy(d_buf, h_buf, warm_bytes).wait_and_throw();
            q_.memcpy(h_buf, d_buf, warm_bytes).wait_and_throw();
            const auto t0 = std::chrono::steady_clock::now();
            q_.memcpy(d_buf, h_buf, probe_bytes).wait_and_throw();
            const auto t1 = std::chrono::steady_clock::now();
            q_.memcpy(h_buf, d_buf, probe_bytes).wait_and_throw();
            const auto t2 = std::chrono::steady_clock::now();
            sycl::free(d_buf, q_);
            sycl::free(h_buf, q_);
            const double h2d_s = std::chrono::duration<double>(t1 - t0).count();
            const double d2h_s = std::chrono::duration<double>(t2 - t1).count();
            const double gb = static_cast<double>(probe_bytes) / 1.0e9;
            return {(h2d_s > 0.0) ? (gb / h2d_s) : 0.0, (d2h_s > 0.0) ? (gb / d2h_s) : 0.0};
        } catch (...) {
            try { if (d_buf) sycl::free(d_buf, q_); } catch (...) {}
            try { if (h_buf) sycl::free(h_buf, q_); } catch (...) {}
            return {0.0, 0.0};
        }
    }

    // Builds one shared sycl::context per unique platform across the requested stage
    // devices (deduplicating identical physical devices so virtual PP on 1 GPU shares
    // one sycl::context), returning a context aligned 1:1 with stage_devices.
    static std::vector<sycl::context> build_stage_sycl_contexts(
        const std::vector<sycl::device>& stage_devices) {
        std::vector<sycl::platform> unique_platforms;
        std::vector<std::vector<sycl::device>> platform_devices;
        std::vector<size_t> stage_platform_idx(stage_devices.size(), 0);

        for (size_t i = 0; i < stage_devices.size(); ++i) {
            const auto plat = stage_devices[i].get_platform();
            size_t pidx = unique_platforms.size();
            for (size_t p = 0; p < unique_platforms.size(); ++p) {
                if (unique_platforms[p] == plat) { pidx = p; break; }
            }
            if (pidx == unique_platforms.size()) {
                unique_platforms.push_back(plat);
                platform_devices.emplace_back();
            }
            stage_platform_idx[i] = pidx;
            auto& pdevs = platform_devices[pidx];
            if (std::find(pdevs.begin(), pdevs.end(), stage_devices[i]) == pdevs.end()) {
                pdevs.push_back(stage_devices[i]);
            }
        }

        std::vector<sycl::context> plat_ctxs;
        plat_ctxs.reserve(unique_platforms.size());
        for (size_t p = 0; p < unique_platforms.size(); ++p) {
            plat_ctxs.emplace_back(platform_devices[p]);
        }

        std::vector<sycl::context> out;
        out.reserve(stage_devices.size());
        for (size_t i = 0; i < stage_devices.size(); ++i) {
            out.push_back(plat_ctxs[stage_platform_idx[i]]);
        }
        return out;
    }

    // Parses AILA_PP_DEVICES (comma/space-separated GPU indices, e.g. "0,1").
    // Returns empty when unset or single-stage (< 2 devices).
    static std::vector<int> parse_pp_device_indices() {
        const std::string raw = aila::env::read_string("AILA_PP_DEVICES", "");
        if (raw.empty()) return {};
        auto out = aila::pipeline::PipelineConfig::ParseDeviceListLenient(raw);
        if (out.size() < 2) return {};
        return out;
    }

    // Creates the primary Stage 0 Context. When AILA_PP_DEVICES specifies >=2
    // stages, binds Stage 0 into a shared sycl::context spanning all same-platform
    // PP devices so HostPinnedTransport uses its zero-CPU-copy shared-context path.
    static std::vector<sycl::device> resolve_validated_pp_devices(const std::vector<int>& pp_devs) {
        const auto gpus = enumerate_gpu_devices(/*discrete_only=*/false);
        const auto profiles = to_profiles(gpus);
        const auto check = aila::multigpu::ValidatePpTopology(
            pp_devs,
            profiles,
            aila::env::read_flag("AILA_ALLOW_UNSUPPORTED_GPU", false),
            aila::env::read_flag("AILA_ALLOW_IGPU", false),
            aila::env::read_flag("AILA_ALLOW_VIRTUAL_PP", false));
        if (!check.ok) {
            throw std::invalid_argument(check.error);
        }
        std::vector<sycl::device> stage_devs;
        stage_devs.reserve(pp_devs.size());
        for (int dev_idx : pp_devs) {
            stage_devs.push_back(gpus[static_cast<size_t>(dev_idx)].device);
        }
        return stage_devs;
    }

    static Context create_primary_context(Trace* trace = nullptr, bool enableProfiling = false) {
        const auto pp_devs = parse_pp_device_indices();
        if (pp_devs.size() >= 2) {
            const auto stage_devs = resolve_validated_pp_devices(pp_devs);
            const auto stage_ctxs = build_stage_sycl_contexts(stage_devs);
            return Context(stage_ctxs[0], stage_devs[0], trace, enableProfiling);
        }
        return Context(trace, enableProfiling);
    }

    static std::unique_ptr<Context> make_primary_context(Trace* trace = nullptr, bool enableProfiling = false) {
        const auto pp_devs = parse_pp_device_indices();
        if (pp_devs.size() >= 2) {
            const auto stage_devs = resolve_validated_pp_devices(pp_devs);
            const auto stage_ctxs = build_stage_sycl_contexts(stage_devs);
            return std::make_unique<Context>(stage_ctxs[0], stage_devs[0], trace, enableProfiling);
        }
        return std::make_unique<Context>(trace, enableProfiling);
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
    bool has_aurex() const noexcept {
        std::lock_guard<std::mutex> lock(aurex_mu_);
        return static_cast<bool>(aurex_ctx_);
    }
    size_t trim_aurex_scratch() noexcept;
    void detach_aurex_context() noexcept;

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
        detach_aurex_context();
        free_device(scratchpad_);
        scratchpad_ = nullptr;
        scratchpad_capacity_ = 0;
        stage.Complete();
    }

    // Level 1 VRAM Yield trim: releases scratch buffers and trims Aurex scratch
    // while keeping compiled Aurex L0 pipelines and model weights hot for fast resume.
    // Caller must destroy all active/cached sessions before invoking.
    void trim_execution_resources() {
        clear_precomputed_argmax();
        clear_cached_device_token();
        (void)trim_aurex_scratch();
        free_device(scratchpad_);
        scratchpad_ = nullptr;
        scratchpad_capacity_ = 0;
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

    // Chunk large synchronous H2D/D2H transfers to avoid Windows WDDM urEventWait
    // hangs on multi-GB copies (>= 2.5 GB). Zero overhead when bytes <= 256 MiB.
    static void memcpy_chunked_sync(sycl::queue& q, void* dst, const void* src, size_t bytes) {
        constexpr size_t kMaxChunkBytes = 256u << 20;
        if (bytes <= kMaxChunkBytes) {
            q.memcpy(dst, src, bytes).wait_and_throw();
            return;
        }
        auto* dst_bytes = static_cast<std::uint8_t*>(dst);
        const auto* src_bytes = static_cast<const std::uint8_t*>(src);
        for (size_t off = 0; off < bytes; off += kMaxChunkBytes) {
            const size_t n = (std::min)(kMaxChunkBytes, bytes - off);
            q.memcpy(dst_bytes + off, src_bytes + off, n).wait_and_throw();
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
                const size_t buf_size = (std::min)(bytes, kHeapChunk);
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
                    const size_t n = (std::min)(buf_size, bytes - off);
                    std::memcpy(bounce.get(), src_bytes + off, n);
                    q.memcpy(dst_bytes + off, bounce.get(), n).wait_and_throw();
                }
            }
        } else
#endif
        {
            memcpy_chunked_sync(queue(), dst, src, bytes);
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
        memcpy_chunked_sync(queue(), dst, src, bytes);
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
        const bool allow_unsupported = aila::env::read_flag("AILA_ALLOW_UNSUPPORTED_GPU", false);
        const bool allow_igpu = aila::env::read_flag("AILA_ALLOW_IGPU", false);
        const std::string selector = aila::env::read_string("ONEAPI_DEVICE_SELECTOR", "");
        const auto gpus = enumerate_gpu_devices(/*discrete_only=*/false);
        const auto profiles = to_profiles(gpus);
        if (!gpus.empty()) {
            size_t chosen = 0;
            if (selector.empty() && gpus.size() > 1) {
                // Auto-select the first supported DG2 discrete GPU so mixed iGPU/Xe2 hosts
                // default to a supported card instead of failing on index 0.
                for (size_t i = 0; i < gpus.size(); ++i) {
                    if (!gpus[i].integrated && gpus[i].arch == aila::multigpu::GpuArch::Dg2) {
                        chosen = i;
                        break;
                    }
                }
            } else if (!selector.empty()) {
                const sycl::device default_dev(sycl::default_selector_v);
                bool matched = false;
                for (size_t i = 0; i < gpus.size(); ++i) {
                    if (gpus[i].device == default_dev) {
                        chosen = i;
                        matched = true;
                        break;
                    }
                }
                if (!matched) return default_dev;
            }
            const auto check = aila::multigpu::ValidateSingleDevice(
                profiles[chosen], profiles, allow_unsupported, allow_igpu);
            if (!check.ok) {
                throw std::invalid_argument(check.error);
            }
            for (const auto& w : check.warnings) {
                std::cerr << "[WARN] [GpuTopology] " << w << std::endl;
            }
            return gpus[chosen].device;
        }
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
    mutable std::mutex aurex_mu_;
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
