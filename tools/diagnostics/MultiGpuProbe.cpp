// AilaMultiGpuProbe: Standalone Level Zero multi-GPU topology, P2P, IPC,
// bandwidth, small-packet latency, and PCIe contention diagnostic probe.
//
// Primary target: Intel Arc A-series (DG2) multi-GPU environments on both
// (Generic Level Zero probe: also runnable on other Intel dGPUs for topology data only.)
// Windows (WDDM) and Linux (i915 / xe). Zero SYCL / Aurex dependencies.

#include <level_zero/ze_api.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <psapi.h>
#else
#include <sys/utsname.h>
#include <unistd.h>
#endif

namespace {

using Clock = std::chrono::steady_clock;

double elapsed_us(Clock::time_point t0, Clock::time_point t1) {
    return std::chrono::duration<double, std::micro>(t1 - t0).count();
}

const char* ze_result_name(ze_result_t r) {
    switch (r) {
        case ZE_RESULT_SUCCESS: return "SUCCESS";
        case ZE_RESULT_NOT_READY: return "NOT_READY";
        case ZE_RESULT_ERROR_DEVICE_LOST: return "ERROR_DEVICE_LOST";
        case ZE_RESULT_ERROR_OUT_OF_HOST_MEMORY: return "ERROR_OUT_OF_HOST_MEMORY";
        case ZE_RESULT_ERROR_OUT_OF_DEVICE_MEMORY: return "ERROR_OUT_OF_DEVICE_MEMORY";
        case ZE_RESULT_ERROR_MODULE_BUILD_FAILURE: return "ERROR_MODULE_BUILD_FAILURE";
        case ZE_RESULT_ERROR_UNINITIALIZED: return "ERROR_UNINITIALIZED";
        case ZE_RESULT_ERROR_DEVICE_REQUIRES_RESET: return "ERROR_DEVICE_REQUIRES_RESET";
        case ZE_RESULT_ERROR_DEVICE_IN_LOW_POWER_STATE: return "ERROR_DEVICE_IN_LOW_POWER_STATE";
        case ZE_RESULT_ERROR_INSUFFICIENT_PERMISSIONS: return "ERROR_INSUFFICIENT_PERMISSIONS";
        case ZE_RESULT_ERROR_NOT_AVAILABLE: return "ERROR_NOT_AVAILABLE";
        case ZE_RESULT_ERROR_DEPENDENCY_UNAVAILABLE: return "ERROR_DEPENDENCY_UNAVAILABLE";
        case ZE_RESULT_ERROR_UNSUPPORTED_VERSION: return "ERROR_UNSUPPORTED_VERSION";
        case ZE_RESULT_ERROR_UNSUPPORTED_FEATURE: return "ERROR_UNSUPPORTED_FEATURE";
        case ZE_RESULT_ERROR_INVALID_NULL_HANDLE: return "ERROR_INVALID_NULL_HANDLE";
        case ZE_RESULT_ERROR_HANDLE_OBJECT_IN_USE: return "ERROR_HANDLE_OBJECT_IN_USE";
        case ZE_RESULT_ERROR_INVALID_NULL_POINTER: return "ERROR_INVALID_NULL_POINTER";
        case ZE_RESULT_ERROR_INVALID_SIZE: return "ERROR_INVALID_SIZE";
        case ZE_RESULT_ERROR_UNSUPPORTED_SIZE: return "ERROR_UNSUPPORTED_SIZE";
        case ZE_RESULT_ERROR_UNSUPPORTED_ALIGNMENT: return "ERROR_UNSUPPORTED_ALIGNMENT";
        case ZE_RESULT_ERROR_INVALID_SYNCHRONIZATION_OBJECT: return "ERROR_INVALID_SYNCHRONIZATION_OBJECT";
        case ZE_RESULT_ERROR_INVALID_ENUMERATION: return "ERROR_INVALID_ENUMERATION";
        case ZE_RESULT_ERROR_UNSUPPORTED_ENUMERATION: return "ERROR_UNSUPPORTED_ENUMERATION";
        case ZE_RESULT_ERROR_UNSUPPORTED_IMAGE_FORMAT: return "ERROR_UNSUPPORTED_IMAGE_FORMAT";
        case ZE_RESULT_ERROR_INVALID_NATIVE_BINARY: return "ERROR_INVALID_NATIVE_BINARY";
        case ZE_RESULT_ERROR_INVALID_GLOBAL_NAME: return "ERROR_INVALID_GLOBAL_NAME";
        case ZE_RESULT_ERROR_INVALID_KERNEL_NAME: return "ERROR_INVALID_KERNEL_NAME";
        case ZE_RESULT_ERROR_INVALID_FUNCTION_NAME: return "ERROR_INVALID_FUNCTION_NAME";
        case ZE_RESULT_ERROR_INVALID_GROUP_SIZE_DIMENSION: return "ERROR_INVALID_GROUP_SIZE_DIMENSION";
        case ZE_RESULT_ERROR_INVALID_GLOBAL_WIDTH_DIMENSION: return "ERROR_INVALID_GLOBAL_WIDTH_DIMENSION";
        case ZE_RESULT_ERROR_INVALID_KERNEL_ARGUMENT_INDEX: return "ERROR_INVALID_KERNEL_ARGUMENT_INDEX";
        case ZE_RESULT_ERROR_INVALID_KERNEL_ARGUMENT_SIZE: return "ERROR_INVALID_KERNEL_ARGUMENT_SIZE";
        case ZE_RESULT_ERROR_INVALID_KERNEL_ATTRIBUTE_VALUE: return "ERROR_INVALID_KERNEL_ATTRIBUTE_VALUE";
        case ZE_RESULT_ERROR_INVALID_MODULE_UNLINKED: return "ERROR_INVALID_MODULE_UNLINKED";
        case ZE_RESULT_ERROR_INVALID_COMMAND_LIST_TYPE: return "ERROR_INVALID_COMMAND_LIST_TYPE";
        case ZE_RESULT_ERROR_OVERLAPPING_REGIONS: return "ERROR_OVERLAPPING_REGIONS";
        case ZE_RESULT_ERROR_INVALID_ARGUMENT: return "ERROR_INVALID_ARGUMENT";
        case ZE_RESULT_ERROR_UNKNOWN: return "ERROR_UNKNOWN";
        default: return "OTHER";
    }
}

std::string ze_result_str(ze_result_t r) {
    char buf[96];
    std::snprintf(buf, sizeof(buf), "%s (0x%08x)", ze_result_name(r), static_cast<unsigned>(r));
    return std::string(buf);
}

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (static_cast<unsigned char>(c) < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned char>(c));
                    out += buf;
                } else {
                    out += c;
                }
                break;
        }
    }
    return out;
}

std::string get_os_info() {
#if defined(_WIN32)
    return "Windows (WDDM)";
#else
    struct utsname u{};
    if (uname(&u) == 0) {
        return std::string(u.sysname) + " " + u.release + " (" + u.machine + ")";
    }
    return "Linux";
#endif
}

uint64_t get_process_rss_bytes() {
#if defined(_WIN32)
    PROCESS_MEMORY_COUNTERS_EX pmc{};
    pmc.cb = sizeof(pmc);
    if (GetProcessMemoryInfo(GetCurrentProcess(),
                             reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&pmc),
                             sizeof(pmc))) {
        return static_cast<uint64_t>(pmc.WorkingSetSize);
    }
    return 0;
#else
    std::ifstream f("/proc/self/status");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("VmRSS:", 0) == 0) {
            std::istringstream iss(line.substr(6));
            uint64_t kb = 0;
            iss >> kb;
            return kb * 1024ull;
        }
    }
    return 0;
#endif
}

class TeeStreamBuf : public std::streambuf {
public:
    TeeStreamBuf(std::streambuf* a, std::streambuf* b) : a_(a), b_(b) {}
protected:
    int overflow(int c) override {
        if (c == EOF) return !EOF;
        const int r1 = a_ ? a_->sputc(static_cast<char>(c)) : c;
        const int r2 = b_ ? b_->sputc(static_cast<char>(c)) : c;
        return (r1 == EOF || r2 == EOF) ? EOF : c;
    }
    int sync() override {
        const int r1 = a_ ? a_->pubsync() : 0;
        const int r2 = b_ ? b_->pubsync() : 0;
        return (r1 == 0 && r2 == 0) ? 0 : -1;
    }
private:
    std::streambuf* a_ = nullptr;
    std::streambuf* b_ = nullptr;
};

#if !defined(_WIN32)
std::string read_sysfs_trimmed(const std::string& path) {
    std::ifstream f(path);
    if (!f) return "";
    std::string line;
    if (!std::getline(f, line)) return "";
    while (!line.empty() && (line.back() == '\n' || line.back() == '\r' || line.back() == ' ')) {
        line.pop_back();
    }
    return line;
}

std::string read_linux_pci_driver(const std::string& bdf) {
    std::string link_path = "/sys/bus/pci/devices/" + bdf + "/driver";
    char buf[512];
    ssize_t n = readlink(link_path.c_str(), buf, sizeof(buf) - 1);
    if (n <= 0) return "";
    buf[n] = '\0';
    std::string target(buf);
    auto pos = target.find_last_of('/');
    return (pos == std::string::npos) ? target : target.substr(pos + 1);
}
#endif

std::string fmt_gbps(double v) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2) << v << " GB/s";
    return oss.str();
}

double percentile_sorted(const std::vector<double>& sorted, double p) {
    if (sorted.empty()) return 0.0;
    double idx = (p / 100.0) * static_cast<double>(sorted.size() - 1);
    size_t lo = static_cast<size_t>(idx);
    size_t hi = (static_cast<double>(lo) < idx && lo + 1 < sorted.size()) ? (lo + 1) : lo;
    if (lo == hi) return sorted[lo];
    double frac = idx - static_cast<double>(lo);
    return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
}

using PfnZeDevicePciGetPropertiesExt = ze_result_t (ZE_APICALL*)(
    ze_device_handle_t, ze_pci_ext_properties_t*);

struct DeviceInfo {
    int probe_idx = -1;
    int driver_idx = -1;
    ze_driver_handle_t driver = nullptr;
    ze_device_handle_t handle = nullptr;
    std::string name;
    uint32_t vendor_id = 0;
    uint32_t device_id = 0;
    bool integrated = false;
    uint32_t slices = 0;
    uint32_t subslices_per_slice = 0;
    uint32_t eus_per_subslice = 0;
    uint64_t total_vram_bytes = 0;
    uint32_t driver_version = 0;
    uint32_t api_version = 0;

    bool has_pci = false;
    uint32_t pci_domain = 0;
    uint32_t pci_bus = 0;
    uint32_t pci_device = 0;
    uint32_t pci_function = 0;
    int32_t pci_gen = -1;
    int32_t pci_width = -1;
    int64_t pci_max_bw_bps = -1;
    std::string kernel_driver;       // Linux: i915 / xe
    std::string pci_cur_link_speed;  // Linux sysfs current_link_speed
    std::string pci_cur_link_width;  // Linux sysfs current_link_width

    int compute_ordinal = -1;
    uint32_t compute_queues = 0;
    int copy_ordinal = -1;
    uint32_t copy_queues = 0;
    bool copy_is_dedicated = false;

    // Single-device baseline results
    double h2d_gbps_max = 0.0;
    double d2h_gbps_max = 0.0;
    double copy_h2d_gbps_max = 0.0;
    double copy_d2h_gbps_max = 0.0;
    double self_d2d_gbps_max = 0.0;
    ze_result_t ipc_get_result = ZE_RESULT_ERROR_UNKNOWN;
    ze_result_t ipc_open_self_result = ZE_RESULT_ERROR_UNKNOWN;
};

struct PeerCaps {
    int src = -1;
    int dst = -1;
    bool same_driver = false;
    bool can_access_peer = false;
    ze_result_t can_access_rc = ZE_RESULT_ERROR_UNKNOWN;
    ze_device_p2p_property_flags_t flags = 0;
    ze_result_t props_rc = ZE_RESULT_ERROR_UNKNOWN;
    uint32_t logical_bw = 0;
    uint32_t physical_bw = 0;
    uint32_t logical_lat = 0;
    uint32_t physical_lat = 0;
    ze_result_t ipc_cross_open_rc = ZE_RESULT_ERROR_UNKNOWN;
};

struct BandwidthSample {
    size_t bytes = 0;
    bool d2d_attempted = false;
    bool d2d_ok = false;
    bool d2d_verified = false;
    ze_result_t d2d_rc = ZE_RESULT_ERROR_UNKNOWN;
    double d2d_gbps = 0.0;
    int64_t d2d_rss_delta_mb = 0;

    bool staged_ok = false;
    bool staged_verified = false;
    double staged_gbps = 0.0;

    bool pipelined_ok = false;
    double pipelined_gbps = 0.0;
};

struct LatencyStats {
    size_t bytes = 0;
    bool ok = false;
    double p50_us = 0.0;
    double p99_us = 0.0;
    double min_us = 0.0;
};

struct PairBenchResult {
    int src = -1;
    int dst = -1;
    std::vector<BandwidthSample> uni_samples;
    bool bidir_d2d_ok = false;
    double bidir_d2d_agg_gbps = 0.0;
    bool bidir_staged_ok = false;
    double bidir_staged_agg_gbps = 0.0;

    LatencyStats pingpong_d2d_20k;
    LatencyStats pingpong_staged_20k;
    LatencyStats pingpong_d2d_80k;
    LatencyStats pingpong_staged_80k;
    LatencyStats allreduce_sim_20k_d2d;
    LatencyStats allreduce_sim_20k_staged;
};

struct ContentionResult {
    size_t bytes_per_gpu = 0;
    std::vector<double> single_h2d_gbps;
    std::vector<double> concurrent_h2d_gbps;
    double aggregate_h2d_gbps = 0.0;
    std::vector<double> single_d2h_gbps;
    std::vector<double> concurrent_d2h_gbps;
    double aggregate_d2h_gbps = 0.0;
};

struct ProbeOptions {
    std::string json_path;
    std::string report_path;
    bool include_igpu = false;
    bool force_try_d2d = false;
    bool self_test = false;
    size_t max_mb = 128;
    int bw_iters = 24;
    int lat_iters = 200;
};

struct DeviceRuntime {
    ze_context_handle_t ctx = nullptr;
    ze_command_list_handle_t compute_imm = nullptr;
    ze_command_list_handle_t copy_imm = nullptr;
    ze_event_pool_handle_t ev_pool = nullptr;
    std::vector<ze_event_handle_t> events;
    bool owns_ctx = false;

    ze_command_list_handle_t best_copy_list() const {
        return copy_imm ? copy_imm : compute_imm;
    }

    void destroy() {
        for (auto ev : events) {
            if (ev) zeEventDestroy(ev);
        }
        events.clear();
        if (ev_pool) { zeEventPoolDestroy(ev_pool); ev_pool = nullptr; }
        if (copy_imm) { zeCommandListDestroy(copy_imm); copy_imm = nullptr; }
        if (compute_imm) { zeCommandListDestroy(compute_imm); compute_imm = nullptr; }
        if (owns_ctx && ctx) { zeContextDestroy(ctx); ctx = nullptr; }
    }
};

bool init_device_runtime(const DeviceInfo& info, ze_context_handle_t shared_ctx, DeviceRuntime& rt) {
    rt.ctx = shared_ctx;
    rt.owns_ctx = false;
    if (!rt.ctx) {
        ze_context_desc_t cdesc{ZE_STRUCTURE_TYPE_CONTEXT_DESC, nullptr, 0};
        if (zeContextCreate(info.driver, &cdesc, &rt.ctx) != ZE_RESULT_SUCCESS) return false;
        rt.owns_ctx = true;
    }

    auto make_imm = [&](int ordinal) -> ze_command_list_handle_t {
        if (ordinal < 0) return nullptr;
        ze_command_queue_desc_t qdesc{};
        qdesc.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC;
        qdesc.ordinal = static_cast<uint32_t>(ordinal);
        qdesc.index = 0;
        qdesc.mode = ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS;
        qdesc.priority = ZE_COMMAND_QUEUE_PRIORITY_NORMAL;
        ze_command_list_handle_t cl = nullptr;
        if (zeCommandListCreateImmediate(rt.ctx, info.handle, &qdesc, &cl) != ZE_RESULT_SUCCESS) {
            return nullptr;
        }
        return cl;
    };

    rt.compute_imm = make_imm(info.compute_ordinal);
    if (info.copy_ordinal >= 0 && info.copy_ordinal != info.compute_ordinal) {
        rt.copy_imm = make_imm(info.copy_ordinal);
    }
    if (!rt.compute_imm && !rt.copy_imm) {
        rt.destroy();
        return false;
    }

    ze_event_pool_desc_t epdesc{};
    epdesc.stype = ZE_STRUCTURE_TYPE_EVENT_POOL_DESC;
    epdesc.flags = ZE_EVENT_POOL_FLAG_HOST_VISIBLE;
    epdesc.count = 8;
    if (zeEventPoolCreate(rt.ctx, &epdesc, 0, nullptr, &rt.ev_pool) != ZE_RESULT_SUCCESS) {
        rt.destroy();
        return false;
    }
    rt.events.resize(8, nullptr);
    for (uint32_t i = 0; i < 8; ++i) {
        ze_event_desc_t edesc{};
        edesc.stype = ZE_STRUCTURE_TYPE_EVENT_DESC;
        edesc.index = i;
        edesc.signal = ZE_EVENT_SCOPE_FLAG_HOST;
        edesc.wait = ZE_EVENT_SCOPE_FLAG_HOST;
        if (zeEventCreate(rt.ev_pool, &edesc, &rt.events[i]) != ZE_RESULT_SUCCESS) {
            rt.destroy();
            return false;
        }
    }
    return true;
}

ze_result_t sync_copy(ze_command_list_handle_t cl, void* dst, const void* src, size_t bytes, ze_event_handle_t ev) {
    zeEventHostReset(ev);
    ze_result_t rc = zeCommandListAppendMemoryCopy(cl, dst, src, bytes, ev, 0, nullptr);
    if (rc != ZE_RESULT_SUCCESS) return rc;
    return zeEventHostSynchronize(ev, UINT64_MAX);
}

void fill_pattern(void* ptr, size_t bytes, uint8_t seed) {
    auto* p = static_cast<uint8_t*>(ptr);
    if (bytes == 0) return;
    // Touch start, middle, end, and stride pages for fast verification without burning CPU time on 128 MB
    constexpr size_t kStride = 4096;
    for (size_t off = 0; off < bytes; off += kStride) {
        p[off] = static_cast<uint8_t>((seed + (off >> 12)) & 0xFF);
    }
    p[bytes - 1] = static_cast<uint8_t>(seed ^ 0xA5);
}

bool verify_pattern(const void* ptr, size_t bytes, uint8_t seed) {
    const auto* p = static_cast<const uint8_t*>(ptr);
    if (bytes == 0) return true;
    constexpr size_t kStride = 4096;
    for (size_t off = 0; off < bytes; off += kStride) {
        uint8_t expected = static_cast<uint8_t>((seed + (off >> 12)) & 0xFF);
        if (p[off] != expected) return false;
    }
    return p[bytes - 1] == static_cast<uint8_t>(seed ^ 0xA5);
}

double bench_single_copy(ze_command_list_handle_t cl, void* dst, const void* src,
                         size_t bytes, ze_event_handle_t ev, int iters, ze_result_t* out_rc) {
    // Warmup
    for (int i = 0; i < 3; ++i) {
        ze_result_t rc = sync_copy(cl, dst, src, bytes, ev);
        if (rc != ZE_RESULT_SUCCESS) {
            if (out_rc) *out_rc = rc;
            return 0.0;
        }
    }
    auto t0 = Clock::now();
    for (int i = 0; i < iters; ++i) {
        ze_result_t rc = sync_copy(cl, dst, src, bytes, ev);
        if (rc != ZE_RESULT_SUCCESS) {
            if (out_rc) *out_rc = rc;
            return 0.0;
        }
    }
    auto t1 = Clock::now();
    if (out_rc) *out_rc = ZE_RESULT_SUCCESS;
    double sec = elapsed_us(t0, t1) * 1e-6;
    if (sec <= 0.0) return 0.0;
    return (static_cast<double>(bytes) * static_cast<double>(iters)) / sec / 1e9;
}

void run_single_device_baseline(DeviceInfo& dev, DeviceRuntime& rt, const ProbeOptions& opt) {
    size_t max_bytes = opt.max_mb * 1024ull * 1024ull;
    if (dev.total_vram_bytes > 0 && max_bytes > dev.total_vram_bytes / 16) {
        max_bytes = std::max<size_t>(16ull << 20, (dev.total_vram_bytes / 16) & ~((1ull << 20) - 1));
    }

    ze_device_mem_alloc_desc_t ddesc{ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC, nullptr, 0, 0};
    ze_host_mem_alloc_desc_t hdesc{ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC, nullptr, 0};

    void* dev_a = nullptr;
    void* dev_b = nullptr;
    void* host_buf = nullptr;
    if (zeMemAllocDevice(rt.ctx, &ddesc, max_bytes, 64, dev.handle, &dev_a) != ZE_RESULT_SUCCESS ||
        zeMemAllocDevice(rt.ctx, &ddesc, max_bytes, 64, dev.handle, &dev_b) != ZE_RESULT_SUCCESS ||
        zeMemAllocHost(rt.ctx, &hdesc, max_bytes, 64, &host_buf) != ZE_RESULT_SUCCESS) {
        if (dev_a) zeMemFree(rt.ctx, dev_a);
        if (dev_b) zeMemFree(rt.ctx, dev_b);
        if (host_buf) zeMemFree(rt.ctx, host_buf);
        return;
    }

    fill_pattern(host_buf, max_bytes, 0x37);
    int iters = std::max(6, opt.bw_iters / 2);

    if (rt.compute_imm) {
        dev.h2d_gbps_max = bench_single_copy(rt.compute_imm, dev_a, host_buf, max_bytes, rt.events[0], iters, nullptr);
        dev.d2h_gbps_max = bench_single_copy(rt.compute_imm, host_buf, dev_a, max_bytes, rt.events[0], iters, nullptr);
        dev.self_d2d_gbps_max = bench_single_copy(rt.compute_imm, dev_b, dev_a, max_bytes, rt.events[0], iters, nullptr);
    }
    if (rt.copy_imm) {
        dev.copy_h2d_gbps_max = bench_single_copy(rt.copy_imm, dev_a, host_buf, max_bytes, rt.events[1], iters, nullptr);
        dev.copy_d2h_gbps_max = bench_single_copy(rt.copy_imm, host_buf, dev_a, max_bytes, rt.events[1], iters, nullptr);
    }

    // IPC handle export check
    ze_ipc_mem_handle_t ipc_handle{};
    dev.ipc_get_result = zeMemGetIpcHandle(rt.ctx, dev_a, &ipc_handle);
    if (dev.ipc_get_result == ZE_RESULT_SUCCESS) {
        void* opened_ptr = nullptr;
        dev.ipc_open_self_result = zeMemOpenIpcHandle(rt.ctx, dev.handle, ipc_handle, 0, &opened_ptr);
        if (dev.ipc_open_self_result == ZE_RESULT_SUCCESS && opened_ptr) {
            zeMemCloseIpcHandle(rt.ctx, opened_ptr);
        }
    }

    zeMemFree(rt.ctx, host_buf);
    zeMemFree(rt.ctx, dev_b);
    zeMemFree(rt.ctx, dev_a);
}

PairBenchResult bench_device_pair(
    const DeviceInfo& src_dev, DeviceRuntime& src_rt,
    const DeviceInfo& dst_dev, DeviceRuntime& dst_rt,
    const PeerCaps& caps, ze_context_handle_t host_ctx,
    const ProbeOptions& opt) {

    PairBenchResult res{};
    res.src = src_dev.probe_idx;
    res.dst = dst_dev.probe_idx;

    size_t max_bytes = opt.max_mb * 1024ull * 1024ull;
    uint64_t min_vram = std::min(src_dev.total_vram_bytes, dst_dev.total_vram_bytes);
    if (min_vram > 0 && max_bytes > min_vram / 16) {
        max_bytes = std::max<size_t>(16ull << 20, (min_vram / 16) & ~((1ull << 20) - 1));
    }

    ze_device_mem_alloc_desc_t ddesc{ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC, nullptr, 0, 0};
    ze_host_mem_alloc_desc_t hdesc{ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC, nullptr, 0};

    void* src_buf = nullptr;
    void* dst_buf = nullptr;
    void* src_buf2 = nullptr;
    void* dst_buf2 = nullptr;
    void* host_stage0 = nullptr;
    void* host_stage1 = nullptr;
    void* host_verify = nullptr;

    auto cleanup = [&]() {
        if (host_verify) zeMemFree(host_ctx, host_verify);
        if (host_stage1) zeMemFree(host_ctx, host_stage1);
        if (host_stage0) zeMemFree(host_ctx, host_stage0);
        if (dst_buf2) zeMemFree(dst_rt.ctx, dst_buf2);
        if (src_buf2) zeMemFree(src_rt.ctx, src_buf2);
        if (dst_buf) zeMemFree(dst_rt.ctx, dst_buf);
        if (src_buf) zeMemFree(src_rt.ctx, src_buf);
    };

    if (zeMemAllocDevice(src_rt.ctx, &ddesc, max_bytes, 64, src_dev.handle, &src_buf) != ZE_RESULT_SUCCESS ||
        zeMemAllocDevice(dst_rt.ctx, &ddesc, max_bytes, 64, dst_dev.handle, &dst_buf) != ZE_RESULT_SUCCESS ||
        zeMemAllocDevice(src_rt.ctx, &ddesc, max_bytes, 64, src_dev.handle, &src_buf2) != ZE_RESULT_SUCCESS ||
        zeMemAllocDevice(dst_rt.ctx, &ddesc, max_bytes, 64, dst_dev.handle, &dst_buf2) != ZE_RESULT_SUCCESS ||
        zeMemAllocHost(host_ctx, &hdesc, max_bytes, 64, &host_stage0) != ZE_RESULT_SUCCESS ||
        zeMemAllocHost(host_ctx, &hdesc, max_bytes, 64, &host_stage1) != ZE_RESULT_SUCCESS ||
        zeMemAllocHost(host_ctx, &hdesc, max_bytes, 64, &host_verify) != ZE_RESULT_SUCCESS) {
        cleanup();
        return res;
    }

    auto src_cl = src_rt.best_copy_list();
    auto dst_cl = dst_rt.best_copy_list();
    const bool try_d2d = caps.same_driver && (caps.can_access_peer || opt.force_try_d2d);

    std::vector<size_t> sizes = {
        4ull << 10,       // 4 KB
        20ull << 10,      // 20 KB: Qwen4Exp hidden4 1-token (10240 * bf16)
        80ull << 10,      // 80 KB: Qwen4Exp hidden4 batch=4
        1ull << 20,       // 1 MB
        16ull << 20,      // 16 MB: ~1K prefill micro-chunk
        max_bytes         // PD KV/GDN transfer scale
    };
    sizes.erase(std::remove_if(sizes.begin(), sizes.end(),
                               [&](size_t s) { return s > max_bytes; }),
                sizes.end());
    std::sort(sizes.begin(), sizes.end());
    sizes.erase(std::unique(sizes.begin(), sizes.end()), sizes.end());

    // 1. Unidirectional bandwidth sweep
    for (size_t sz : sizes) {
        BandwidthSample sample{};
        sample.bytes = sz;
        int iters = (sz <= (1ull << 20)) ? std::max(30, opt.bw_iters * 2) : std::max(8, opt.bw_iters / 2);

        // Seed src_buf
        uint8_t seed = static_cast<uint8_t>(0x51 + (sz & 0x1F));
        fill_pattern(host_verify, sz, seed);
        sync_copy(src_cl, src_buf, host_verify, sz, src_rt.events[0]);

        // Path A: Direct L0 D2D
        if (try_d2d) {
            sample.d2d_attempted = true;
            std::memset(host_verify, 0, std::min<size_t>(sz, 4096));
            uint64_t rss_before = get_process_rss_bytes();
            ze_result_t rc = ZE_RESULT_SUCCESS;
            double gbps = bench_single_copy(dst_cl, dst_buf, src_buf, sz, dst_rt.events[0], iters, &rc);
            uint64_t rss_after = get_process_rss_bytes();
            sample.d2d_rc = rc;
            sample.d2d_rss_delta_mb = static_cast<int64_t>(
                (static_cast<double>(rss_after) - static_cast<double>(rss_before)) / (1024.0 * 1024.0));
            if (rc == ZE_RESULT_SUCCESS) {
                sample.d2d_ok = true;
                sample.d2d_gbps = gbps;
                sync_copy(dst_cl, host_verify, dst_buf, sz, dst_rt.events[0]);
                sample.d2d_verified = verify_pattern(host_verify, sz, seed);
            }
        }

        // Path B: Host Pinned Staging (single-buffer: GPU_src -> Host -> GPU_dst)
        {
            uint8_t seed_s = static_cast<uint8_t>(seed ^ 0x33);
            fill_pattern(host_verify, sz, seed_s);
            sync_copy(src_cl, src_buf, host_verify, sz, src_rt.events[0]);

            auto run_once = [&]() -> ze_result_t {
                ze_result_t rc = sync_copy(src_cl, host_stage0, src_buf, sz, src_rt.events[0]);
                if (rc != ZE_RESULT_SUCCESS) return rc;
                return sync_copy(dst_cl, dst_buf, host_stage0, sz, dst_rt.events[0]);
            };
            bool ok = true;
            for (int w = 0; w < 3; ++w) {
                if (run_once() != ZE_RESULT_SUCCESS) { ok = false; break; }
            }
            if (ok) {
                auto t0 = Clock::now();
                for (int i = 0; i < iters; ++i) {
                    if (run_once() != ZE_RESULT_SUCCESS) { ok = false; break; }
                }
                auto t1 = Clock::now();
                if (ok) {
                    double sec = elapsed_us(t0, t1) * 1e-6;
                    sample.staged_ok = true;
                    sample.staged_gbps = (static_cast<double>(sz) * iters) / sec / 1e9;
                    sync_copy(dst_cl, host_verify, dst_buf, sz, dst_rt.events[0]);
                    sample.staged_verified = verify_pattern(host_verify, sz, seed_s);
                }
            }
        }

        // Path C: Pipelined 2-slot Host Pinned Staging (chunks of 1-4 MB for >= 4 MB)
        if (sz >= (4ull << 20)) {
            constexpr size_t kChunk = 2ull << 20;
            size_t n_chunks = (sz + kChunk - 1) / kChunk;
            void* stages[2] = {host_stage0, host_stage1};

            auto run_pipelined = [&]() -> bool {
                for (size_t c = 0; c < n_chunks; ++c) {
                    int cur = static_cast<int>(c & 1);
                    size_t off = c * kChunk;
                    size_t len = std::min(kChunk, sz - off);

                    // Wait for previous dst H2D using slot `cur` to finish before overwriting slot `cur`
                    if (c >= 2) {
                        if (zeEventHostSynchronize(dst_rt.events[cur], UINT64_MAX) != ZE_RESULT_SUCCESS) return false;
                    }
                    zeEventHostReset(src_rt.events[cur]);
                    if (zeCommandListAppendMemoryCopy(src_cl, stages[cur],
                            static_cast<const uint8_t*>(src_buf) + off, len,
                            src_rt.events[cur], 0, nullptr) != ZE_RESULT_SUCCESS) return false;

                    // Overlap: while src copies chunk `c` into slot `cur`, launch dst H2D for chunk `c-1` from slot `prev`
                    if (c >= 1) {
                        int prev = static_cast<int>((c - 1) & 1);
                        size_t poff = (c - 1) * kChunk;
                        size_t plen = std::min(kChunk, sz - poff);
                        if (zeEventHostSynchronize(src_rt.events[prev], UINT64_MAX) != ZE_RESULT_SUCCESS) return false;
                        zeEventHostReset(dst_rt.events[prev]);
                        if (zeCommandListAppendMemoryCopy(dst_cl,
                                static_cast<uint8_t*>(dst_buf) + poff, stages[prev], plen,
                                dst_rt.events[prev], 0, nullptr) != ZE_RESULT_SUCCESS) return false;
                    }
                }
                // Drain final chunk
                size_t last = n_chunks - 1;
                int lslot = static_cast<int>(last & 1);
                size_t loff = last * kChunk;
                size_t llen = std::min(kChunk, sz - loff);
                if (zeEventHostSynchronize(src_rt.events[lslot], UINT64_MAX) != ZE_RESULT_SUCCESS) return false;
                zeEventHostReset(dst_rt.events[lslot]);
                if (zeCommandListAppendMemoryCopy(dst_cl,
                        static_cast<uint8_t*>(dst_buf) + loff, stages[lslot], llen,
                        dst_rt.events[lslot], 0, nullptr) != ZE_RESULT_SUCCESS) return false;
                if (zeEventHostSynchronize(dst_rt.events[lslot], UINT64_MAX) != ZE_RESULT_SUCCESS) return false;
                if (n_chunks >= 2) {
                    int pslot = static_cast<int>((n_chunks - 2) & 1);
                    if (zeEventHostSynchronize(dst_rt.events[pslot], UINT64_MAX) != ZE_RESULT_SUCCESS) return false;
                }
                return true;
            };

            bool ok = run_pipelined();
            if (ok) {
                auto t0 = Clock::now();
                for (int i = 0; i < iters; ++i) {
                    if (!run_pipelined()) { ok = false; break; }
                }
                auto t1 = Clock::now();
                if (ok) {
                    double sec = elapsed_us(t0, t1) * 1e-6;
                    sample.pipelined_ok = true;
                    sample.pipelined_gbps = (static_cast<double>(sz) * iters) / sec / 1e9;
                }
            }
        }

        res.uni_samples.push_back(sample);
    }

    // 2. Bidirectional bandwidth at max_bytes (simultaneous src->dst and dst->src)
    {
        int iters = std::max(8, opt.bw_iters / 2);
        if (try_d2d && !res.uni_samples.empty() && res.uni_samples.back().d2d_ok) {
            auto run_bidir = [&]() -> bool {
                zeEventHostReset(dst_rt.events[0]);
                zeEventHostReset(src_rt.events[0]);
                if (zeCommandListAppendMemoryCopy(dst_cl, dst_buf, src_buf, max_bytes, dst_rt.events[0], 0, nullptr) != ZE_RESULT_SUCCESS) return false;
                if (zeCommandListAppendMemoryCopy(src_cl, src_buf2, dst_buf2, max_bytes, src_rt.events[0], 0, nullptr) != ZE_RESULT_SUCCESS) return false;
                if (zeEventHostSynchronize(dst_rt.events[0], UINT64_MAX) != ZE_RESULT_SUCCESS) return false;
                if (zeEventHostSynchronize(src_rt.events[0], UINT64_MAX) != ZE_RESULT_SUCCESS) return false;
                return true;
            };
            if (run_bidir()) {
                auto t0 = Clock::now();
                bool ok = true;
                for (int i = 0; i < iters; ++i) {
                    if (!run_bidir()) { ok = false; break; }
                }
                auto t1 = Clock::now();
                if (ok) {
                    double sec = elapsed_us(t0, t1) * 1e-6;
                    res.bidir_d2d_ok = true;
                    res.bidir_d2d_agg_gbps = (2.0 * static_cast<double>(max_bytes) * iters) / sec / 1e9;
                }
            }
        }

        // Bidirectional host-staged
        {
            auto run_bidir_staged = [&]() -> bool {
                // Phase 1: Both GPUs D2H simultaneously
                zeEventHostReset(src_rt.events[0]);
                zeEventHostReset(dst_rt.events[0]);
                if (zeCommandListAppendMemoryCopy(src_cl, host_stage0, src_buf, max_bytes, src_rt.events[0], 0, nullptr) != ZE_RESULT_SUCCESS) return false;
                if (zeCommandListAppendMemoryCopy(dst_cl, host_stage1, dst_buf2, max_bytes, dst_rt.events[0], 0, nullptr) != ZE_RESULT_SUCCESS) return false;
                if (zeEventHostSynchronize(src_rt.events[0], UINT64_MAX) != ZE_RESULT_SUCCESS) return false;
                if (zeEventHostSynchronize(dst_rt.events[0], UINT64_MAX) != ZE_RESULT_SUCCESS) return false;
                // Phase 2: Both GPUs H2D simultaneously
                zeEventHostReset(dst_rt.events[1]);
                zeEventHostReset(src_rt.events[1]);
                if (zeCommandListAppendMemoryCopy(dst_cl, dst_buf, host_stage0, max_bytes, dst_rt.events[1], 0, nullptr) != ZE_RESULT_SUCCESS) return false;
                if (zeCommandListAppendMemoryCopy(src_cl, src_buf2, host_stage1, max_bytes, src_rt.events[1], 0, nullptr) != ZE_RESULT_SUCCESS) return false;
                if (zeEventHostSynchronize(dst_rt.events[1], UINT64_MAX) != ZE_RESULT_SUCCESS) return false;
                if (zeEventHostSynchronize(src_rt.events[1], UINT64_MAX) != ZE_RESULT_SUCCESS) return false;
                return true;
            };
            if (run_bidir_staged()) {
                auto t0 = Clock::now();
                bool ok = true;
                for (int i = 0; i < iters; ++i) {
                    if (!run_bidir_staged()) { ok = false; break; }
                }
                auto t1 = Clock::now();
                if (ok) {
                    double sec = elapsed_us(t0, t1) * 1e-6;
                    res.bidir_staged_ok = true;
                    res.bidir_staged_agg_gbps = (2.0 * static_cast<double>(max_bytes) * iters) / sec / 1e9;
                }
            }
        }
    }

    // 3. Small-packet Ping-Pong & Simulated 2-card TP AllReduce latency (20 KB & 80 KB)
    auto measure_pingpong = [&](size_t sz, bool use_d2d) -> LatencyStats {
        LatencyStats st{};
        st.bytes = sz;
        if (use_d2d && (!try_d2d || res.uni_samples.empty() || !res.uni_samples.front().d2d_ok)) {
            return st;
        }
        auto step = [&]() -> bool {
            if (use_d2d) {
                if (sync_copy(dst_cl, dst_buf, src_buf, sz, dst_rt.events[0]) != ZE_RESULT_SUCCESS) return false;
                if (sync_copy(src_cl, src_buf2, dst_buf, sz, src_rt.events[0]) != ZE_RESULT_SUCCESS) return false;
            } else {
                if (sync_copy(src_cl, host_stage0, src_buf, sz, src_rt.events[0]) != ZE_RESULT_SUCCESS) return false;
                if (sync_copy(dst_cl, dst_buf, host_stage0, sz, dst_rt.events[0]) != ZE_RESULT_SUCCESS) return false;
                if (sync_copy(dst_cl, host_stage1, dst_buf, sz, dst_rt.events[1]) != ZE_RESULT_SUCCESS) return false;
                if (sync_copy(src_cl, src_buf2, host_stage1, sz, src_rt.events[1]) != ZE_RESULT_SUCCESS) return false;
            }
            return true;
        };
        for (int w = 0; w < 10; ++w) {
            if (!step()) return st;
        }
        std::vector<double> samples;
        samples.reserve(static_cast<size_t>(opt.lat_iters));
        for (int i = 0; i < opt.lat_iters; ++i) {
            auto t0 = Clock::now();
            if (!step()) return st;
            auto t1 = Clock::now();
            samples.push_back(elapsed_us(t0, t1));
        }
        std::sort(samples.begin(), samples.end());
        st.ok = true;
        st.min_us = samples.front();
        st.p50_us = percentile_sorted(samples, 50.0);
        st.p99_us = percentile_sorted(samples, 99.0);
        return st;
    };

    auto measure_sim_allreduce = [&](size_t sz, bool use_d2d) -> LatencyStats {
        LatencyStats st{};
        st.bytes = sz;
        if (use_d2d && (!try_d2d || res.uni_samples.empty() || !res.uni_samples.front().d2d_ok)) {
            return st;
        }
        auto step = [&]() -> bool {
            if (use_d2d) {
                // Concurrent cross-copy + host barrier (lower bound of 2-GPU AllReduce without kernel launch)
                zeEventHostReset(dst_rt.events[0]);
                zeEventHostReset(src_rt.events[0]);
                if (zeCommandListAppendMemoryCopy(dst_cl, dst_buf, src_buf, sz, dst_rt.events[0], 0, nullptr) != ZE_RESULT_SUCCESS) return false;
                if (zeCommandListAppendMemoryCopy(src_cl, src_buf2, dst_buf2, sz, src_rt.events[0], 0, nullptr) != ZE_RESULT_SUCCESS) return false;
                if (zeEventHostSynchronize(dst_rt.events[0], UINT64_MAX) != ZE_RESULT_SUCCESS) return false;
                if (zeEventHostSynchronize(src_rt.events[0], UINT64_MAX) != ZE_RESULT_SUCCESS) return false;
            } else {
                // Both GPUs D2H -> CPU FP16/BF16-equivalent add -> Both GPUs H2D
                zeEventHostReset(src_rt.events[0]);
                zeEventHostReset(dst_rt.events[0]);
                if (zeCommandListAppendMemoryCopy(src_cl, host_stage0, src_buf, sz, src_rt.events[0], 0, nullptr) != ZE_RESULT_SUCCESS) return false;
                if (zeCommandListAppendMemoryCopy(dst_cl, host_stage1, dst_buf2, sz, dst_rt.events[0], 0, nullptr) != ZE_RESULT_SUCCESS) return false;
                if (zeEventHostSynchronize(src_rt.events[0], UINT64_MAX) != ZE_RESULT_SUCCESS) return false;
                if (zeEventHostSynchronize(dst_rt.events[0], UINT64_MAX) != ZE_RESULT_SUCCESS) return false;
                // Lightweight host reduction touch (uint32 word add proxy for BF16/FP32 vector reduce)
                auto* a = static_cast<uint32_t*>(host_stage0);
                const auto* b = static_cast<const uint32_t*>(host_stage1);
                size_t words = sz / sizeof(uint32_t);
                for (size_t w = 0; w < words; ++w) a[w] += b[w];
                zeEventHostReset(src_rt.events[1]);
                zeEventHostReset(dst_rt.events[1]);
                if (zeCommandListAppendMemoryCopy(src_cl, src_buf2, host_stage0, sz, src_rt.events[1], 0, nullptr) != ZE_RESULT_SUCCESS) return false;
                if (zeCommandListAppendMemoryCopy(dst_cl, dst_buf, host_stage0, sz, dst_rt.events[1], 0, nullptr) != ZE_RESULT_SUCCESS) return false;
                if (zeEventHostSynchronize(src_rt.events[1], UINT64_MAX) != ZE_RESULT_SUCCESS) return false;
                if (zeEventHostSynchronize(dst_rt.events[1], UINT64_MAX) != ZE_RESULT_SUCCESS) return false;
            }
            return true;
        };
        for (int w = 0; w < 10; ++w) {
            if (!step()) return st;
        }
        std::vector<double> samples;
        samples.reserve(static_cast<size_t>(opt.lat_iters));
        for (int i = 0; i < opt.lat_iters; ++i) {
            auto t0 = Clock::now();
            if (!step()) return st;
            auto t1 = Clock::now();
            samples.push_back(elapsed_us(t0, t1));
        }
        std::sort(samples.begin(), samples.end());
        st.ok = true;
        st.min_us = samples.front();
        st.p50_us = percentile_sorted(samples, 50.0);
        st.p99_us = percentile_sorted(samples, 99.0);
        return st;
    };

    res.pingpong_d2d_20k = measure_pingpong(20ull << 10, true);
    res.pingpong_staged_20k = measure_pingpong(20ull << 10, false);
    res.pingpong_d2d_80k = measure_pingpong(80ull << 10, true);
    res.pingpong_staged_80k = measure_pingpong(80ull << 10, false);
    res.allreduce_sim_20k_d2d = measure_sim_allreduce(20ull << 10, true);
    res.allreduce_sim_20k_staged = measure_sim_allreduce(20ull << 10, false);

    cleanup();
    return res;
}

ContentionResult bench_pcie_contention(
    const std::vector<DeviceInfo>& devs,
    std::vector<DeviceRuntime>& rts,
    const ProbeOptions& opt) {

    ContentionResult out{};
    const size_t n = devs.size();
    if (n < 2) return out;

    size_t sz = opt.max_mb * 1024ull * 1024ull;
    for (const auto& d : devs) {
        if (d.total_vram_bytes > 0 && sz > d.total_vram_bytes / 16) {
            sz = std::max<size_t>(16ull << 20, (d.total_vram_bytes / 16) & ~((1ull << 20) - 1));
        }
    }
    out.bytes_per_gpu = sz;
    out.single_h2d_gbps.assign(n, 0.0);
    out.concurrent_h2d_gbps.assign(n, 0.0);
    out.single_d2h_gbps.assign(n, 0.0);
    out.concurrent_d2h_gbps.assign(n, 0.0);

    ze_device_mem_alloc_desc_t ddesc{ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC, nullptr, 0, 0};
    ze_host_mem_alloc_desc_t hdesc{ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC, nullptr, 0};

    std::vector<void*> dev_bufs(n, nullptr);
    std::vector<void*> host_bufs(n, nullptr);
    bool alloc_ok = true;
    for (size_t i = 0; i < n; ++i) {
        if (zeMemAllocDevice(rts[i].ctx, &ddesc, sz, 64, devs[i].handle, &dev_bufs[i]) != ZE_RESULT_SUCCESS ||
            zeMemAllocHost(rts[i].ctx, &hdesc, sz, 64, &host_bufs[i]) != ZE_RESULT_SUCCESS) {
            alloc_ok = false;
            break;
        }
        fill_pattern(host_bufs[i], sz, static_cast<uint8_t>(0x10 + i));
    }

    int iters = std::max(8, opt.bw_iters / 2);
    if (alloc_ok) {
        for (size_t i = 0; i < n; ++i) {
            auto cl = rts[i].best_copy_list();
            out.single_h2d_gbps[i] = bench_single_copy(cl, dev_bufs[i], host_bufs[i], sz, rts[i].events[0], iters, nullptr);
            out.single_d2h_gbps[i] = bench_single_copy(cl, host_bufs[i], dev_bufs[i], sz, rts[i].events[0], iters, nullptr);
        }

        auto run_parallel = [&](bool is_h2d, std::vector<double>& per_gpu, double& agg_gbps) {
            std::atomic<size_t> ready{0};
            std::atomic<bool> go{false};
            std::vector<std::thread> threads;
            threads.reserve(n);
            for (size_t i = 0; i < n; ++i) {
                threads.emplace_back([&, i]() {
                    auto cl = rts[i].best_copy_list();
                    void* dst = is_h2d ? dev_bufs[i] : host_bufs[i];
                    const void* src = is_h2d ? host_bufs[i] : dev_bufs[i];
                    for (int w = 0; w < 2; ++w) sync_copy(cl, dst, src, sz, rts[i].events[0]);
                    ready.fetch_add(1, std::memory_order_release);
                    while (!go.load(std::memory_order_acquire)) {}
                    auto t0 = Clock::now();
                    for (int k = 0; k < iters; ++k) {
                        sync_copy(cl, dst, src, sz, rts[i].events[0]);
                    }
                    auto t1 = Clock::now();
                    double sec = elapsed_us(t0, t1) * 1e-6;
                    per_gpu[i] = (sec > 0.0) ? (static_cast<double>(sz) * iters) / sec / 1e9 : 0.0;
                });
            }
            while (ready.load(std::memory_order_acquire) < n) {
                std::this_thread::yield();
            }
            auto t0 = Clock::now();
            go.store(true, std::memory_order_release);
            for (auto& t : threads) t.join();
            auto t1 = Clock::now();
            double wall_sec = elapsed_us(t0, t1) * 1e-6;
            agg_gbps = (wall_sec > 0.0) ? (static_cast<double>(n) * static_cast<double>(sz) * iters) / wall_sec / 1e9 : 0.0;
        };

        run_parallel(true, out.concurrent_h2d_gbps, out.aggregate_h2d_gbps);
        run_parallel(false, out.concurrent_d2h_gbps, out.aggregate_d2h_gbps);
    }

    for (size_t i = 0; i < n; ++i) {
        if (host_bufs[i]) zeMemFree(rts[i].ctx, host_bufs[i]);
        if (dev_bufs[i]) zeMemFree(rts[i].ctx, dev_bufs[i]);
    }
    return out;
}

void print_usage(const char* argv0) {
    std::cout
        << "Usage: " << argv0 << " [options]\n"
        << "  --report <path>    Also save full console report to <path> (UTF-8 text)\n"
        << "  --json <path>      Write full structured JSON report to <path>\n"
        << "  --include-igpu     Include integrated GPUs in multi-GPU peer tests\n"
        << "  --force-try-d2d    Attempt direct D2D copy even when zeDeviceCanAccessPeer=false\n"
        << "  --self-test        On single-GPU hosts, run loopback pair benchmark on GPU0<->GPU0\n"
        << "  --max-mb <N>       Max transfer size in MB for bandwidth sweeps (default: 128)\n"
        << "  --iters <N>        Bandwidth sweep iterations (default: 24)\n"
        << "  --lat-iters <N>    Small-packet latency iterations (default: 200)\n"
        << "  -h, --help         Show this help message\n";
}

} // namespace

int main(int argc, char** argv) {
    ProbeOptions opt{};
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "-h" || a == "--help") {
            print_usage(argv[0]);
            return 0;
        } else if (a == "--report" && i + 1 < argc) {
            opt.report_path = argv[++i];
        } else if (a == "--json" && i + 1 < argc) {
            opt.json_path = argv[++i];
        } else if (a == "--include-igpu") {
            opt.include_igpu = true;
        } else if (a == "--force-try-d2d") {
            opt.force_try_d2d = true;
        } else if (a == "--self-test") {
            opt.self_test = true;
        } else if (a == "--max-mb" && i + 1 < argc) {
            opt.max_mb = std::max<size_t>(4, static_cast<size_t>(std::strtoull(argv[++i], nullptr, 10)));
        } else if (a == "--iters" && i + 1 < argc) {
            opt.bw_iters = std::max(4, std::atoi(argv[++i]));
        } else if (a == "--lat-iters" && i + 1 < argc) {
            opt.lat_iters = std::max(20, std::atoi(argv[++i]));
        } else {
            std::cerr << "Unknown argument: " << a << "\n";
            print_usage(argv[0]);
            return 2;
        }
    }

    std::ofstream report_file;
    std::unique_ptr<TeeStreamBuf> tee_buf;
    std::streambuf* orig_cout_buf = std::cout.rdbuf();
    struct CoutRestorer {
        std::streambuf* orig = nullptr;
        ~CoutRestorer() { if (orig) std::cout.rdbuf(orig); }
    } cout_restorer{orig_cout_buf};
    if (!opt.report_path.empty()) {
        report_file.open(opt.report_path, std::ios::binary);
        if (report_file) {
            tee_buf = std::make_unique<TeeStreamBuf>(orig_cout_buf, report_file.rdbuf());
            std::cout.rdbuf(tee_buf.get());
        } else {
            std::cerr << "WARNING: Failed to open report output path: " << opt.report_path << "\n";
        }
    }

    const std::string os_info = get_os_info();
    std::cout << "====================================================================\n";
    std::cout << "  AilaMultiGpuProbe (Level Zero Topology / P2P / IPC / PCIe Probe)\n";
    std::cout << "====================================================================\n";
    std::cout << "OS / Platform : " << os_info << "\n";

    ze_result_t rc = zeInit(ZE_INIT_FLAG_GPU_ONLY);
    if (rc != ZE_RESULT_SUCCESS) {
        std::cerr << "ERROR: zeInit(ZE_INIT_FLAG_GPU_ONLY) failed: " << ze_result_str(rc) << "\n";
        return 1;
    }

    uint32_t driver_count = 0;
    rc = zeDriverGet(&driver_count, nullptr);
    if (rc != ZE_RESULT_SUCCESS || driver_count == 0) {
        std::cerr << "ERROR: No Level Zero GPU drivers found (" << ze_result_str(rc) << ")\n";
        return 1;
    }
    std::vector<ze_driver_handle_t> drivers(driver_count);
    zeDriverGet(&driver_count, drivers.data());

    std::vector<DeviceInfo> all_gpus;
    for (uint32_t d = 0; d < driver_count; ++d) {
        ze_driver_properties_t drv_props{ZE_STRUCTURE_TYPE_DRIVER_PROPERTIES, nullptr, {}, 0};
        zeDriverGetProperties(drivers[d], &drv_props);
        ze_api_version_t api_ver = ZE_API_VERSION_1_0;
        zeDriverGetApiVersion(drivers[d], &api_ver);

        PfnZeDevicePciGetPropertiesExt pfn_pci = nullptr;
        zeDriverGetExtensionFunctionAddress(
            drivers[d], "zeDevicePciGetPropertiesExt", reinterpret_cast<void**>(&pfn_pci));

        uint32_t dev_count = 0;
        if (zeDeviceGet(drivers[d], &dev_count, nullptr) != ZE_RESULT_SUCCESS || dev_count == 0) continue;
        std::vector<ze_device_handle_t> devs(dev_count);
        zeDeviceGet(drivers[d], &dev_count, devs.data());

        for (uint32_t i = 0; i < dev_count; ++i) {
            ze_device_properties_t props{};
            props.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES;
            if (zeDeviceGetProperties(devs[i], &props) != ZE_RESULT_SUCCESS) continue;
            if (props.type != ZE_DEVICE_TYPE_GPU) continue;

            DeviceInfo info{};
            info.driver_idx = static_cast<int>(d);
            info.driver = drivers[d];
            info.handle = devs[i];
            info.name = props.name;
            info.vendor_id = props.vendorId;
            info.device_id = props.deviceId;
            info.integrated = (props.flags & ZE_DEVICE_PROPERTY_FLAG_INTEGRATED) != 0;
            info.slices = props.numSlices;
            info.subslices_per_slice = props.numSubslicesPerSlice;
            info.eus_per_subslice = props.numEUsPerSubslice;
            info.driver_version = drv_props.driverVersion;
            info.api_version = static_cast<uint32_t>(api_ver);

            // VRAM size
            uint32_t mem_cnt = 0;
            if (zeDeviceGetMemoryProperties(devs[i], &mem_cnt, nullptr) == ZE_RESULT_SUCCESS && mem_cnt > 0) {
                std::vector<ze_device_memory_properties_t> mprops(mem_cnt);
                for (auto& mp : mprops) mp.stype = ZE_STRUCTURE_TYPE_DEVICE_MEMORY_PROPERTIES;
                if (zeDeviceGetMemoryProperties(devs[i], &mem_cnt, mprops.data()) == ZE_RESULT_SUCCESS) {
                    for (const auto& mp : mprops) info.total_vram_bytes += mp.totalSize;
                }
            }

            // Queue groups (compute vs dedicated copy engine)
            uint32_t qg_cnt = 0;
            if (zeDeviceGetCommandQueueGroupProperties(devs[i], &qg_cnt, nullptr) == ZE_RESULT_SUCCESS && qg_cnt > 0) {
                std::vector<ze_command_queue_group_properties_t> qg(qg_cnt);
                for (auto& g : qg) g.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES;
                if (zeDeviceGetCommandQueueGroupProperties(devs[i], &qg_cnt, qg.data()) == ZE_RESULT_SUCCESS) {
                    for (uint32_t q = 0; q < qg_cnt; ++q) {
                        bool is_compute = (qg[q].flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE) != 0;
                        bool is_copy = (qg[q].flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COPY) != 0;
                        if (is_compute && info.compute_ordinal < 0) {
                            info.compute_ordinal = static_cast<int>(q);
                            info.compute_queues = qg[q].numQueues;
                        }
                        if (is_copy && !is_compute && !info.copy_is_dedicated) {
                            info.copy_ordinal = static_cast<int>(q);
                            info.copy_queues = qg[q].numQueues;
                            info.copy_is_dedicated = true;
                        }
                    }
                    if (info.copy_ordinal < 0) {
                        for (uint32_t q = 0; q < qg_cnt; ++q) {
                            if ((qg[q].flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COPY) != 0) {
                                info.copy_ordinal = static_cast<int>(q);
                                info.copy_queues = qg[q].numQueues;
                                break;
                            }
                        }
                    }
                }
            }

            // PCI topology
            if (pfn_pci) {
                ze_pci_ext_properties_t pci{};
                pci.stype = ZE_STRUCTURE_TYPE_PCI_EXT_PROPERTIES;
                if (pfn_pci(devs[i], &pci) == ZE_RESULT_SUCCESS) {
                    info.has_pci = true;
                    info.pci_domain = pci.address.domain;
                    info.pci_bus = pci.address.bus;
                    info.pci_device = pci.address.device;
                    info.pci_function = pci.address.function;
                    info.pci_gen = pci.maxSpeed.genVersion;
                    info.pci_width = pci.maxSpeed.width;
                    info.pci_max_bw_bps = pci.maxSpeed.maxBandwidth;
#if !defined(_WIN32)
                    char bdf_buf[32];
                    std::snprintf(bdf_buf, sizeof(bdf_buf), "%04x:%02x:%02x.%x",
                                  info.pci_domain, info.pci_bus, info.pci_device, info.pci_function);
                    std::string bdf_s(bdf_buf);
                    info.kernel_driver = read_linux_pci_driver(bdf_s);
                    info.pci_cur_link_speed = read_sysfs_trimmed("/sys/bus/pci/devices/" + bdf_s + "/current_link_speed");
                    info.pci_cur_link_width = read_sysfs_trimmed("/sys/bus/pci/devices/" + bdf_s + "/current_link_width");
#endif
                }
            }

            all_gpus.push_back(std::move(info));
        }
    }

    std::cout << "Total Level Zero GPUs detected: " << all_gpus.size() << "\n\n";
    std::cout << "[1] Device & PCIe Topology\n";
    std::vector<DeviceInfo> active_gpus;
    for (size_t i = 0; i < all_gpus.size(); ++i) {
        const auto& g = all_gpus[i];
        bool selected = opt.include_igpu || !g.integrated;
        std::cout << "  GPU #" << i << (selected ? " [ACTIVE]" : " [SKIP iGPU]")
                  << "  " << g.name << "\n"
                  << "    Vendor/Device : 0x" << std::hex << g.vendor_id << " / 0x" << g.device_id << std::dec
                  << " | Type: " << (g.integrated ? "iGPU" : "dGPU")
                  << " | VRAM: " << std::fixed << std::setprecision(2)
                  << (static_cast<double>(g.total_vram_bytes) / (1024.0 * 1024.0 * 1024.0)) << " GiB\n"
                  << "    Driver        : #" << g.driver_idx
                  << " (ver=0x" << std::hex << g.driver_version
                  << ", api=" << ZE_MAJOR_VERSION(g.api_version) << "." << ZE_MINOR_VERSION(g.api_version) << std::dec << ")"
                  << " | ComputeOrd=" << g.compute_ordinal << "(" << g.compute_queues << ")"
                  << " CopyOrd=" << g.copy_ordinal << "(" << g.copy_queues << (g.copy_is_dedicated ? ", dedicated" : ", shared") << ")\n";
        if (g.has_pci) {
            char bdf[32];
            std::snprintf(bdf, sizeof(bdf), "%04x:%02x:%02x.%x",
                          g.pci_domain, g.pci_bus, g.pci_device, g.pci_function);
            std::cout << "    PCIe          : BDF=" << bdf
                      << " | MaxGen=" << g.pci_gen << " x" << g.pci_width;
            if (g.pci_max_bw_bps > 0) {
                std::cout << " (" << std::fixed << std::setprecision(2)
                          << (static_cast<double>(g.pci_max_bw_bps) / 1e9) << " GB/s)";
            }
            if (!g.pci_cur_link_speed.empty() || !g.pci_cur_link_width.empty()) {
                std::cout << " | CurrentLink=" << g.pci_cur_link_speed << " x" << g.pci_cur_link_width;
            }
            if (!g.kernel_driver.empty()) {
                std::cout << " | KernelDrv=" << g.kernel_driver;
            }
            std::cout << "\n";
        } else {
            std::cout << "    PCIe          : unavailable (zeDevicePciGetPropertiesExt not supported)\n";
        }

        if (selected) {
            DeviceInfo copy = g;
            copy.probe_idx = static_cast<int>(active_gpus.size());
            active_gpus.push_back(std::move(copy));
        }
    }

    if (active_gpus.empty()) {
        std::cerr << "\nNo active GPUs selected. Pass --include-igpu to probe integrated GPUs.\n";
        return 1;
    }

    // Create one shared context per unique driver so cross-device P2P works in-context
    std::vector<ze_context_handle_t> driver_contexts(driver_count, nullptr);
    for (const auto& g : active_gpus) {
        if (!driver_contexts[g.driver_idx]) {
            ze_context_desc_t cdesc{ZE_STRUCTURE_TYPE_CONTEXT_DESC, nullptr, 0};
            zeContextCreate(g.driver, &cdesc, &driver_contexts[g.driver_idx]);
        }
    }

    std::vector<DeviceRuntime> runtimes(active_gpus.size());
    for (size_t i = 0; i < active_gpus.size(); ++i) {
        if (!init_device_runtime(active_gpus[i], driver_contexts[active_gpus[i].driver_idx], runtimes[i])) {
            std::cerr << "ERROR: Failed to initialize runtime for active GPU " << i << "\n";
            return 1;
        }
    }

    // [2] Per-device baseline + IPC export check
    std::cout << "\n[2] Per-Device Baseline (H2D / D2H / Self-D2D / IPC Handle Export)\n";
    for (size_t i = 0; i < active_gpus.size(); ++i) {
        run_single_device_baseline(active_gpus[i], runtimes[i], opt);
        const auto& g = active_gpus[i];
        std::cout << "  ActiveGPU #" << i << " (" << g.name << "):\n"
                  << "    ComputeQ : H2D=" << std::fixed << std::setprecision(2) << g.h2d_gbps_max
                  << " GB/s | D2H=" << g.d2h_gbps_max
                  << " GB/s | Self-D2D=" << g.self_d2d_gbps_max << " GB/s\n";
        if (g.copy_is_dedicated) {
            std::cout << "    CopyEngQ : H2D=" << g.copy_h2d_gbps_max
                      << " GB/s | D2H=" << g.copy_d2h_gbps_max << " GB/s\n";
        }
        std::cout << "    IPC      : zeMemGetIpcHandle=" << ze_result_str(g.ipc_get_result);
        if (g.ipc_get_result == ZE_RESULT_SUCCESS) {
            std::cout << " | self zeMemOpenIpcHandle=" << ze_result_str(g.ipc_open_self_result);
        }
        std::cout << "\n";
    }

    // [3] Peer capability matrix
    std::vector<PeerCaps> peer_matrix;
    std::vector<PairBenchResult> pair_results;
    ContentionResult contention{};
    bool loopback_mode = false;

    if (active_gpus.size() >= 2) {
        std::cout << "\n[3] Peer-to-Peer Capability Matrix (zeDeviceCanAccessPeer / zeDeviceGetP2PProperties)\n";
        for (size_t i = 0; i < active_gpus.size(); ++i) {
            for (size_t j = 0; j < active_gpus.size(); ++j) {
                if (i == j) continue;
                PeerCaps pc{};
                pc.src = static_cast<int>(i);
                pc.dst = static_cast<int>(j);
                pc.same_driver = (active_gpus[i].driver == active_gpus[j].driver);

                ze_bool_t can = 0;
                pc.can_access_rc = zeDeviceCanAccessPeer(active_gpus[j].handle, active_gpus[i].handle, &can);
                pc.can_access_peer = (pc.can_access_rc == ZE_RESULT_SUCCESS && can != 0);

                ze_device_p2p_bandwidth_exp_properties_t bw_exp{};
                bw_exp.stype = ZE_STRUCTURE_TYPE_DEVICE_P2P_BANDWIDTH_EXP_PROPERTIES;
                ze_device_p2p_properties_t p2p{};
                p2p.stype = ZE_STRUCTURE_TYPE_DEVICE_P2P_PROPERTIES;
                p2p.pNext = &bw_exp;
                pc.props_rc = zeDeviceGetP2PProperties(active_gpus[j].handle, active_gpus[i].handle, &p2p);
                if (pc.props_rc == ZE_RESULT_SUCCESS) {
                    pc.flags = p2p.flags;
                    pc.logical_bw = bw_exp.logicalBandwidth;
                    pc.physical_bw = bw_exp.physicalBandwidth;
                    pc.logical_lat = bw_exp.logicalLatency;
                    pc.physical_lat = bw_exp.physicalLatency;
                }

                // Cross-device IPC open check (same process, cross-device handle)
                if (active_gpus[i].ipc_get_result == ZE_RESULT_SUCCESS) {
                    ze_device_mem_alloc_desc_t ddesc{ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC, nullptr, 0, 0};
                    void* tmp = nullptr;
                    if (zeMemAllocDevice(runtimes[i].ctx, &ddesc, 4096, 64, active_gpus[i].handle, &tmp) == ZE_RESULT_SUCCESS) {
                        ze_ipc_mem_handle_t h{};
                        if (zeMemGetIpcHandle(runtimes[i].ctx, tmp, &h) == ZE_RESULT_SUCCESS) {
                            void* opened = nullptr;
                            pc.ipc_cross_open_rc = zeMemOpenIpcHandle(runtimes[j].ctx, active_gpus[j].handle, h, 0, &opened);
                            if (pc.ipc_cross_open_rc == ZE_RESULT_SUCCESS && opened) {
                                zeMemCloseIpcHandle(runtimes[j].ctx, opened);
                            }
                        }
                        zeMemFree(runtimes[i].ctx, tmp);
                    }
                }

                std::cout << "  GPU" << i << " -> GPU" << j
                          << " | sameDrv=" << (pc.same_driver ? "yes" : "no")
                          << " | canAccessPeer=" << (pc.can_access_peer ? "TRUE" : "FALSE")
                          << " (rc=" << ze_result_name(pc.can_access_rc) << ")"
                          << " | flags=[ACCESS:" << ((pc.flags & ZE_DEVICE_P2P_PROPERTY_FLAG_ACCESS) ? 1 : 0)
                          << ", ATOMICS:" << ((pc.flags & ZE_DEVICE_P2P_PROPERTY_FLAG_ATOMICS) ? 1 : 0) << "]"
                          << " | crossIPC=" << ze_result_name(pc.ipc_cross_open_rc) << "\n";
                peer_matrix.push_back(pc);
            }
        }

        // [4] & [5] Pairwise Bandwidth & Small-Packet Latency
        std::cout << "\n[4] Cross-GPU Transfer Bandwidth & Small-Packet Sync Latency\n";
        for (size_t i = 0; i < active_gpus.size(); ++i) {
            for (size_t j = i + 1; j < active_gpus.size(); ++j) {
                PeerCaps pc{};
                for (const auto& m : peer_matrix) {
                    if (m.src == static_cast<int>(i) && m.dst == static_cast<int>(j)) { pc = m; break; }
                }
                auto pr = bench_device_pair(
                    active_gpus[i], runtimes[i],
                    active_gpus[j], runtimes[j],
                    pc, driver_contexts[active_gpus[i].driver_idx], opt);
                pair_results.push_back(pr);
            }
        }

        // [6] Concurrent Multi-GPU PCIe Bus Contention
        std::cout << "\n[5] Concurrent Multi-GPU PCIe Contention (" << active_gpus.size() << " GPUs simultaneous)\n";
        contention = bench_pcie_contention(active_gpus, runtimes, opt);
        std::cout << "  Transfer size per GPU : " << (contention.bytes_per_gpu >> 20) << " MiB\n";
        for (size_t i = 0; i < active_gpus.size(); ++i) {
            double h2d_ratio = (contention.single_h2d_gbps[i] > 0.0)
                ? (contention.concurrent_h2d_gbps[i] / contention.single_h2d_gbps[i] * 100.0) : 0.0;
            double d2h_ratio = (contention.single_d2h_gbps[i] > 0.0)
                ? (contention.concurrent_d2h_gbps[i] / contention.single_d2h_gbps[i] * 100.0) : 0.0;
            std::cout << "  GPU" << i
                      << " | H2D: " << std::fixed << std::setprecision(2) << contention.single_h2d_gbps[i]
                      << " -> " << contention.concurrent_h2d_gbps[i] << " GB/s (" << std::setprecision(0) << h2d_ratio << "%)"
                      << " | D2H: " << std::setprecision(2) << contention.single_d2h_gbps[i]
                      << " -> " << contention.concurrent_d2h_gbps[i] << " GB/s (" << std::setprecision(0) << d2h_ratio << "%)\n";
        }
        std::cout << "  Aggregate Concurrent  : H2D=" << std::fixed << std::setprecision(2)
                  << contention.aggregate_h2d_gbps << " GB/s | D2H=" << contention.aggregate_d2h_gbps << " GB/s\n";
    } else if (opt.self_test) {
        loopback_mode = true;
        std::cout << "\n[3] Single-GPU Self-Test Mode (--self-test: GPU0 <-> GPU0 Loopback Validation)\n";
        PeerCaps self_pc{};
        self_pc.src = 0;
        self_pc.dst = 0;
        self_pc.same_driver = true;
        ze_bool_t can = 0;
        self_pc.can_access_rc = zeDeviceCanAccessPeer(active_gpus[0].handle, active_gpus[0].handle, &can);
        self_pc.can_access_peer = (self_pc.can_access_rc == ZE_RESULT_SUCCESS && can != 0);
        peer_matrix.push_back(self_pc);

        // Second runtime on GPU0 to exercise distinct command lists & event handoff
        DeviceRuntime rt_loop{};
        if (init_device_runtime(active_gpus[0], driver_contexts[active_gpus[0].driver_idx], rt_loop)) {
            auto pr = bench_device_pair(
                active_gpus[0], runtimes[0],
                active_gpus[0], rt_loop,
                self_pc, driver_contexts[active_gpus[0].driver_idx], opt);
            pair_results.push_back(pr);
            rt_loop.destroy();
        }
    } else {
        std::cout << "\n[3] Multi-GPU Peer Tests Skipped\n"
                  << "  Only 1 active discrete GPU detected. Run this binary on a >=2 GPU rig to measure\n"
                  << "  P2P matrix, cross-GPU bandwidth, TP AllReduce latency, and PCIe contention.\n"
                  << "  (Tip: pass --self-test on a single-GPU machine to validate probe paths via GPU0 loopback.)\n";
    }

    // Print pairwise benchmark details
    for (const auto& pr : pair_results) {
        std::cout << "\n  --- Pair GPU" << pr.src << " <-> GPU" << pr.dst
                  << (loopback_mode ? " (SELF-TEST LOOPBACK)" : "") << " ---\n";
        std::cout << "    Size       | Direct D2D (GB/s / ok / RSS_dMB) | HostStaged (GB/s / ok) | Pipelined (GB/s)\n";
        for (const auto& s : pr.uni_samples) {
            std::ostringstream szs;
            if (s.bytes >= (1ull << 20)) szs << (s.bytes >> 20) << " MiB";
            else szs << (s.bytes >> 10) << " KiB";

            std::cout << "    " << std::left << std::setw(10) << szs.str() << " | ";
            if (!s.d2d_attempted) {
                std::cout << std::setw(34) << "skipped (canAccessPeer=false)";
            } else if (!s.d2d_ok) {
                std::cout << std::setw(34) << ("FAIL: " + std::string(ze_result_name(s.d2d_rc)));
            } else {
                std::ostringstream ds;
                ds << std::fixed << std::setprecision(2) << s.d2d_gbps << " GB/s ("
                   << (s.d2d_verified ? "OK" : "BAD!") << ", " << s.d2d_rss_delta_mb << "MB)";
                std::cout << std::setw(34) << ds.str();
            }
            std::cout << " | ";
            if (s.staged_ok) {
                std::ostringstream ss;
                ss << std::fixed << std::setprecision(2) << s.staged_gbps << " GB/s ("
                   << (s.staged_verified ? "OK" : "BAD!") << ")";
                std::cout << std::setw(22) << ss.str();
            } else {
                std::cout << std::setw(22) << "FAIL";
            }
            std::cout << " | ";
            if (s.pipelined_ok) {
                std::cout << std::fixed << std::setprecision(2) << s.pipelined_gbps << " GB/s";
            } else {
                std::cout << "-";
            }
            std::cout << std::right << "\n";
        }
        std::cout << "    Bidirectional Aggregate (" << (opt.max_mb) << " MiB target): "
                  << "D2D=" << (pr.bidir_d2d_ok ? fmt_gbps(pr.bidir_d2d_agg_gbps) : std::string("N/A"))
                  << " | HostStaged=" << (pr.bidir_staged_ok ? fmt_gbps(pr.bidir_staged_agg_gbps) : std::string("N/A"))
                  << "\n";

        auto print_lat = [](const char* label, const LatencyStats& st) {
            std::cout << "    " << std::left << std::setw(26) << label << ": ";
            if (!st.ok) {
                std::cout << "N/A\n";
            } else {
                std::cout << std::fixed << std::setprecision(1)
                          << "min=" << st.min_us << " us | p50=" << st.p50_us
                          << " us | p99=" << st.p99_us << " us\n";
            }
        };
        print_lat("PingPong 20KB (D2D)", pr.pingpong_d2d_20k);
        print_lat("PingPong 20KB (Staged)", pr.pingpong_staged_20k);
        print_lat("PingPong 80KB (D2D)", pr.pingpong_d2d_80k);
        print_lat("PingPong 80KB (Staged)", pr.pingpong_staged_80k);
        print_lat("SimAllReduce 20KB (D2D)", pr.allreduce_sim_20k_d2d);
        print_lat("SimAllReduce 20KB (Staged)", pr.allreduce_sim_20k_staged);
    }

    // [6] Automated Aila Architecture Verdict
    std::string tp_verdict = "INSUFFICIENT_GPUS";
    std::string pp_transport = "HostPinnedTransport";
    double best_ar_p50_us = -1.0;
    double best_large_gbps = 0.0;

    if (!pair_results.empty() && !loopback_mode) {
        const auto& pr = pair_results.front();
        bool has_true_d2d = false;
        for (const auto& s : pr.uni_samples) {
            if (s.d2d_ok && s.d2d_verified && s.d2d_rss_delta_mb < 32) {
                has_true_d2d = true;
                best_large_gbps = std::max(best_large_gbps, s.d2d_gbps);
            }
            if (s.pipelined_ok) best_large_gbps = std::max(best_large_gbps, s.pipelined_gbps);
            if (s.staged_ok) best_large_gbps = std::max(best_large_gbps, s.staged_gbps);
        }
        if (has_true_d2d && pr.allreduce_sim_20k_d2d.ok) {
            best_ar_p50_us = pr.allreduce_sim_20k_d2d.p50_us;
            if (pr.pingpong_d2d_20k.ok && pr.pingpong_staged_20k.ok &&
                pr.pingpong_d2d_20k.p50_us < pr.pingpong_staged_20k.p50_us) {
                pp_transport = "L0PeerDirectTransport";
            }
        } else if (pr.allreduce_sim_20k_staged.ok) {
            best_ar_p50_us = pr.allreduce_sim_20k_staged.p50_us;
        }

        if (best_ar_p50_us > 0.0 && best_ar_p50_us < 25.0) {
            tp_verdict = "TP_VIABLE (<25 us/sync)";
        } else if (best_ar_p50_us > 0.0 && best_ar_p50_us <= 80.0) {
            tp_verdict = "TP_PREFILL_OR_LARGE_BATCH_ONLY (25-80 us/sync)";
        } else {
            tp_verdict = "PP_DP_PD_RECOMMENDED (>80 us/sync or no direct P2P)";
        }

        double est_pp_20k_us = (pr.pingpong_d2d_20k.ok && pp_transport == "L0PeerDirectTransport")
            ? (pr.pingpong_d2d_20k.p50_us * 0.5)
            : (pr.pingpong_staged_20k.ok ? (pr.pingpong_staged_20k.p50_us * 0.5) : 0.0);
        double est_pd_400mb_ms = (best_large_gbps > 0.0) ? (400.0 / (best_large_gbps * 1000.0) * 1000.0) : 0.0;

        std::cout << "\n[6] Aila Multi-GPU Architecture Verdict\n"
                  << "  Recommended PP Transport : " << pp_transport << "\n"
                  << "  Est. PP 1-tok Hop (20KB) : " << std::fixed << std::setprecision(1) << est_pp_20k_us
                  << " us (" << std::setprecision(2) << (est_pp_20k_us / 12500.0 * 100.0) << "% of 80 tok/s step)\n"
                  << "  Est. PD 32K State (400MB): " << std::setprecision(1) << est_pd_400mb_ms << " ms\n"
                  << "  Est. TP 80-sync Overhead : " << std::setprecision(2) << (best_ar_p50_us * 80.0 / 1000.0) << " ms/token\n"
                  << "  TP Feasibility Verdict   : " << tp_verdict << "\n";
    }

    // Optional JSON output
    if (!opt.json_path.empty()) {
        std::ofstream jf(opt.json_path, std::ios::binary);
        if (!jf) {
            std::cerr << "WARNING: Failed to open JSON output path: " << opt.json_path << "\n";
        } else {
            jf << std::fixed << std::setprecision(3);
            jf << "{\n";
            jf << "  \"os\": \"" << json_escape(os_info) << "\",\n";
            jf << "  \"loopback_self_test\": " << (loopback_mode ? "true" : "false") << ",\n";
            jf << "  \"verdict\": {\n";
            jf << "    \"pp_transport\": \"" << pp_transport << "\",\n";
            jf << "    \"tp_verdict\": \"" << tp_verdict << "\",\n";
            jf << "    \"best_allreduce_20k_p50_us\": " << best_ar_p50_us << ",\n";
            jf << "    \"best_large_bw_gbps\": " << best_large_gbps << "\n";
            jf << "  },\n";
            jf << "  \"devices\": [\n";
            for (size_t i = 0; i < active_gpus.size(); ++i) {
                const auto& g = active_gpus[i];
                jf << "    {\n"
                   << "      \"index\": " << g.probe_idx << ",\n"
                   << "      \"name\": \"" << json_escape(g.name) << "\",\n"
                   << "      \"vendor_id\": " << g.vendor_id << ",\n"
                   << "      \"device_id\": " << g.device_id << ",\n"
                   << "      \"integrated\": " << (g.integrated ? "true" : "false") << ",\n"
                   << "      \"vram_bytes\": " << g.total_vram_bytes << ",\n"
                   << "      \"pci_available\": " << (g.has_pci ? "true" : "false") << ",\n"
                   << "      \"pci_gen\": " << g.pci_gen << ",\n"
                   << "      \"pci_width\": " << g.pci_width << ",\n"
                   << "      \"kernel_driver\": \"" << json_escape(g.kernel_driver) << "\",\n"
                   << "      \"pci_current_link_speed\": \"" << json_escape(g.pci_cur_link_speed) << "\",\n"
                   << "      \"pci_current_link_width\": \"" << json_escape(g.pci_cur_link_width) << "\",\n"
                   << "      \"dedicated_copy_engine\": " << (g.copy_is_dedicated ? "true" : "false") << ",\n"
                   << "      \"h2d_gbps\": " << g.h2d_gbps_max << ",\n"
                   << "      \"d2h_gbps\": " << g.d2h_gbps_max << ",\n"
                   << "      \"copy_h2d_gbps\": " << g.copy_h2d_gbps_max << ",\n"
                   << "      \"copy_d2h_gbps\": " << g.copy_d2h_gbps_max << ",\n"
                   << "      \"self_d2d_gbps\": " << g.self_d2d_gbps_max << ",\n"
                   << "      \"ipc_get\": \"" << ze_result_name(g.ipc_get_result) << "\",\n"
                   << "      \"ipc_open_self\": \"" << ze_result_name(g.ipc_open_self_result) << "\"\n"
                   << "    }" << (i + 1 < active_gpus.size() ? "," : "") << "\n";
            }
            jf << "  ],\n";
            jf << "  \"peer_matrix\": [\n";
            for (size_t i = 0; i < peer_matrix.size(); ++i) {
                const auto& p = peer_matrix[i];
                jf << "    {\"src\": " << p.src << ", \"dst\": " << p.dst
                   << ", \"same_driver\": " << (p.same_driver ? "true" : "false")
                   << ", \"can_access_peer\": " << (p.can_access_peer ? "true" : "false")
                   << ", \"flags\": " << p.flags
                   << ", \"cross_ipc\": \"" << ze_result_name(p.ipc_cross_open_rc) << "\"}"
                   << (i + 1 < peer_matrix.size() ? "," : "") << "\n";
            }
            jf << "  ],\n";
            jf << "  \"pair_benchmarks\": [\n";
            for (size_t i = 0; i < pair_results.size(); ++i) {
                const auto& pr = pair_results[i];
                jf << "    {\n"
                   << "      \"src\": " << pr.src << ", \"dst\": " << pr.dst << ",\n"
                   << "      \"bidir_d2d_gbps\": " << pr.bidir_d2d_agg_gbps << ",\n"
                   << "      \"bidir_staged_gbps\": " << pr.bidir_staged_agg_gbps << ",\n"
                   << "      \"pingpong_20k_d2d_p50_us\": " << pr.pingpong_d2d_20k.p50_us << ",\n"
                   << "      \"pingpong_20k_staged_p50_us\": " << pr.pingpong_staged_20k.p50_us << ",\n"
                   << "      \"allreduce_20k_d2d_p50_us\": " << pr.allreduce_sim_20k_d2d.p50_us << ",\n"
                   << "      \"allreduce_20k_staged_p50_us\": " << pr.allreduce_sim_20k_staged.p50_us << ",\n"
                   << "      \"samples\": [\n";
                for (size_t j = 0; j < pr.uni_samples.size(); ++j) {
                    const auto& s = pr.uni_samples[j];
                    jf << "        {\"bytes\": " << s.bytes
                       << ", \"d2d_ok\": " << (s.d2d_ok ? "true" : "false")
                       << ", \"d2d_gbps\": " << s.d2d_gbps
                       << ", \"d2d_rss_delta_mb\": " << s.d2d_rss_delta_mb
                       << ", \"staged_gbps\": " << s.staged_gbps
                       << ", \"pipelined_gbps\": " << s.pipelined_gbps << "}"
                       << (j + 1 < pr.uni_samples.size() ? "," : "") << "\n";
                }
                jf << "      ]\n"
                   << "    }" << (i + 1 < pair_results.size() ? "," : "") << "\n";
            }
            jf << "  ]\n";
            jf << "}\n";
            std::cout << "\nJSON report written to: " << opt.json_path << "\n";
        }
    }

    for (auto& rt : runtimes) rt.destroy();
    for (auto ctx : driver_contexts) {
        if (ctx) zeContextDestroy(ctx);
    }
    return 0;
}
