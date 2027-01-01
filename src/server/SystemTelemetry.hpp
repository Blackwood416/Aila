#pragma once

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#ifdef __linux__
#include <sys/stat.h>
#include <sys/sysmacros.h>
#endif

namespace aila::server {

#ifdef __linux__
inline bool IsTelemetryDrmDevice(const struct stat& st) noexcept {
    constexpr unsigned kDrmMajor = 226;
    return S_ISCHR(st.st_mode) && major(st.st_rdev) == kDrmMajor;
}
#endif

struct DrmEngineCounters {
    uint64_t cycles = 0;
    uint64_t totalCycles = 0;
    bool hasCycles = false;
    bool hasTotalCycles = false;

    uint64_t busyNs = 0;
    bool hasNs = false;
    uint64_t capacity = 1;
};

struct DrmFdinfoSample {
    bool isDrm = false;
    std::string pdev;
    std::string clientId;
    std::map<std::string, DrmEngineCounters> counters;
};

// Parse one line from Linux /proc/<pid>/fdinfo/<fd> according to
// Documentation/gpu/drm-usage-stats.rst (supporting both xe cycle counters
// and i915/generic drm-engine-<class> nanosecond counters + capacity).
inline void ParseDrmFdinfoLine(std::string_view line, DrmFdinfoSample& out) {
    while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) {
        line.remove_suffix(1);
    }
    const auto colon = line.find(':');
    if (colon == std::string_view::npos) return;
    const std::string_view key = line.substr(0, colon);
    size_t start = line.find_first_not_of(" \t", colon + 1);
    const std::string_view value = start == std::string_view::npos ? std::string_view{} : line.substr(start);

    auto parseUintAndSuffix = [](std::string_view v, uint64_t& num, std::string_view& suffix) -> bool {
        if (v.empty() || v.front() < '0' || v.front() > '9') return false;
        std::string buf(v);
        char* end = nullptr;
        num = std::strtoull(buf.c_str(), &end, 10);
        if (end == buf.c_str()) return false;
        size_t consumed = static_cast<size_t>(end - buf.c_str());
        size_t s = v.find_first_not_of(" \t", consumed);
        if (s == std::string_view::npos) {
            suffix = {};
        } else {
            size_t e = v.find_last_not_of(" \t");
            suffix = v.substr(s, e - s + 1);
        }
        return true;
    };

    if (key == "drm-driver") {
        out.isDrm = true;
    } else if (key == "drm-pdev") {
        size_t e = value.find_last_not_of(" \t");
        out.pdev = e == std::string_view::npos ? std::string{} : std::string(value.substr(0, e + 1));
    } else if (key == "drm-client-id") {
        size_t e = value.find_last_not_of(" \t");
        out.clientId = e == std::string_view::npos ? std::string{} : std::string(value.substr(0, e + 1));
    } else if (key.rfind("drm-total-cycles-", 0) == 0) {
        uint64_t num = 0;
        std::string_view suffix;
        if (parseUintAndSuffix(value, num, suffix)) {
            auto& entry = out.counters[std::string(key.substr(17))];
            entry.totalCycles = num;
            entry.hasTotalCycles = true;
        }
    } else if (key.rfind("drm-cycles-", 0) == 0) {
        uint64_t num = 0;
        std::string_view suffix;
        if (parseUintAndSuffix(value, num, suffix)) {
            auto& entry = out.counters[std::string(key.substr(11))];
            entry.cycles = num;
            entry.hasCycles = true;
        }
    } else if (key.rfind("drm-engine-capacity-", 0) == 0) {
        uint64_t cap = 0;
        std::string_view suffix;
        if (parseUintAndSuffix(value, cap, suffix) && cap > 0) {
            out.counters[std::string(key.substr(20))].capacity = cap;
        }
    } else if (key.rfind("drm-engine-", 0) == 0) {
        uint64_t num = 0;
        std::string_view suffix;
        if (!parseUintAndSuffix(value, num, suffix)) return;
        uint64_t mult = 0;
        if (suffix.empty() || suffix == "ns") mult = 1ULL;
        else if (suffix == "us") mult = 1000ULL;
        else if (suffix == "ms") mult = 1000000ULL;
        else return;
        auto& entry = out.counters[std::string(key.substr(11))];
        entry.busyNs = num * mult;
        entry.hasNs = true;
    }
}

using DrmClientEngineMap = std::map<std::string, std::map<std::string, DrmEngineCounters>>;

// Compute GPU load percentage [0, 100] from two snapshots of DRM fdinfo
// engine counters. Supports both cycle-ratio counters (xe) and elapsed
// nanosecond counters (i915 and other DRM drivers).
inline double ComputeDrmEngineLoadPct(const DrmClientEngineMap& prev,
                                      const DrmClientEngineMap& curr,
                                      uint64_t elapsedNs) noexcept {
    constexpr uint64_t kMinElapsedNs = 50ULL * 1000ULL * 1000ULL; // 50 ms
    std::map<std::string, std::pair<uint64_t, uint64_t>> perClassCycles;
    struct NsAgg {
        uint64_t busyNs = 0;
        uint64_t capacity = 1;
    };
    std::map<std::string, NsAgg> perClassNs;

    for (const auto& [client, counters] : curr) {
        const auto previous = prev.find(client);
        if (previous == prev.end()) continue;
        for (const auto& [engine, now] : counters) {
            const auto before = previous->second.find(engine);
            if (before == previous->second.end()) continue;
            if (now.hasCycles && before->second.hasCycles &&
                now.hasTotalCycles && before->second.hasTotalCycles &&
                now.cycles >= before->second.cycles &&
                now.totalCycles > before->second.totalCycles) {
                auto& slot = perClassCycles[engine];
                slot.first += now.cycles - before->second.cycles;
                slot.second = std::max(slot.second, now.totalCycles - before->second.totalCycles);
            } else if (now.hasNs && before->second.hasNs &&
                       now.busyNs >= before->second.busyNs &&
                       elapsedNs >= kMinElapsedNs) {
                auto& slot = perClassNs[engine];
                slot.busyNs += now.busyNs - before->second.busyNs;
                slot.capacity = std::max(slot.capacity, std::max<uint64_t>(1ULL, now.capacity));
            }
        }
    }

    double load = 0.0;
    for (const auto& [engine, value] : perClassCycles) {
        if (value.second == 0) continue;
        load = std::max(load, 100.0 * static_cast<double>(value.first) / static_cast<double>(value.second));
    }
    if (elapsedNs >= kMinElapsedNs) {
        for (const auto& [engine, value] : perClassNs) {
            const double denom = static_cast<double>(elapsedNs) * static_cast<double>(std::max<uint64_t>(1ULL, value.capacity));
            if (denom <= 0.0) continue;
            load = std::max(load, 100.0 * static_cast<double>(value.busyNs) / denom);
        }
    }
    return std::clamp(load, 0.0, 100.0);
}

#ifdef __linux__
struct DrmFdTarget {
    std::string pid;
    std::string fd;

    bool operator==(const DrmFdTarget& other) const noexcept {
        return pid == other.pid && fd == other.fd;
    }
};

struct DrmFdProbeOps {
    using EnumerateCallback = std::function<void(std::string_view pid, std::string_view fd, const struct stat& st)>;
    std::function<bool(const EnumerateCallback&)> enumerateProcFds;
    std::function<bool(std::string_view pid, std::string_view fd, struct stat& st)> statFd;
    std::function<bool(std::string_view pid, std::string_view fd, DrmFdinfoSample& sample)> readFdinfo;
};

// Caches discovered Linux DRM (pid, fd) targets for a single GPU PCI address so
// active 1 Hz sampling reads /proc/<pid>/fdinfo/<fd> directly instead of walking
// every PID and FD in /proc on every tick. Each cached entry is validated via
// stat() + IsTelemetryDrmDevice() before reading fdinfo so reused non-DRM FDs
// (such as fanotify) are evicted without ever opening their fdinfo.
class DrmFdinfoCache final {
public:
    using Clock = std::chrono::steady_clock;
    static constexpr std::chrono::milliseconds kDefaultRescanInterval{20000};

    explicit DrmFdinfoCache(
        DrmFdProbeOps ops,
        std::chrono::milliseconds rescanInterval = kDefaultRescanInterval)
        : ops_(std::move(ops)), rescanInterval_(rescanInterval) {}

    bool Sample(const std::string& gpuPci, Clock::time_point now, DrmClientEngineMap& engines) {
        engines.clear();
        if (gpuPci.empty() || !ops_.enumerateProcFds || !ops_.statFd || !ops_.readFdinfo) {
            return false;
        }

        const bool rescanDue = !hasDiscovered_ ||
            (now >= lastFullDiscovery_ && (now - lastFullDiscovery_) >= rescanInterval_);
        if (rescanDue) {
            return RunFullDiscovery(gpuPci, now, engines);
        }

        if (cachedTargets_.empty()) {
            // Steady-state empty cache (no GPU clients open): wait until next periodic rescan.
            return true;
        }

        std::vector<DrmFdTarget> retained;
        retained.reserve(cachedTargets_.size());
        for (const auto& target : cachedTargets_) {
            struct stat st{};
            if (!ops_.statFd(target.pid, target.fd, st) || !IsTelemetryDrmDevice(st)) {
                continue;
            }
            ++directReadCount_;
            DrmFdinfoSample sample;
            if (!ops_.readFdinfo(target.pid, target.fd, sample) ||
                !sample.isDrm || sample.pdev != gpuPci || sample.counters.empty()) {
                continue;
            }
            engines[sample.clientId.empty() ? (target.pid + ":" + target.fd) : sample.clientId] =
                std::move(sample.counters);
            retained.push_back(target);
        }
        cachedTargets_ = std::move(retained);

        if (cachedTargets_.empty()) {
            // Cache became empty after evictions: rediscover immediately.
            return RunFullDiscovery(gpuPci, now, engines);
        }
        return true;
    }

    size_t CachedTargetCount() const noexcept { return cachedTargets_.size(); }
    uint64_t FullDiscoveryCount() const noexcept { return fullDiscoveryCount_; }
    uint64_t DirectReadCount() const noexcept { return directReadCount_; }

private:
    bool RunFullDiscovery(const std::string& gpuPci, Clock::time_point now, DrmClientEngineMap& engines) {
        engines.clear();
        std::vector<DrmFdTarget> discovered;
        const bool ok = ops_.enumerateProcFds(
            [&](std::string_view pid, std::string_view fd, const struct stat& st) {
                if (!IsTelemetryDrmDevice(st)) return;
                DrmFdinfoSample sample;
                if (!ops_.readFdinfo(pid, fd, sample)) return;
                if (!sample.isDrm || sample.pdev != gpuPci || sample.counters.empty()) return;
                discovered.push_back(DrmFdTarget{std::string(pid), std::string(fd)});
                engines[sample.clientId.empty()
                            ? (std::string(pid) + ":" + std::string(fd))
                            : sample.clientId] = std::move(sample.counters);
            });
        if (!ok) {
            engines.clear();
            return false;
        }
        cachedTargets_ = std::move(discovered);
        lastFullDiscovery_ = now;
        hasDiscovered_ = true;
        ++fullDiscoveryCount_;
        return true;
    }

    DrmFdProbeOps ops_;
    std::chrono::milliseconds rescanInterval_{kDefaultRescanInterval};
    std::vector<DrmFdTarget> cachedTargets_;
    Clock::time_point lastFullDiscovery_{};
    bool hasDiscovered_ = false;
    uint64_t fullDiscoveryCount_ = 0;
    uint64_t directReadCount_ = 0;
};
#endif

struct TelemetryGpuCandidate {
    uint32_t vendorId = 0;
    uint64_t dedicatedVramBytes = 0;
    bool isSoftware = false;
    std::string name;
    std::string luidText; // e.g. "luid_0x00000000_0x00012345"
};

inline std::string LowerAsciiCopy(std::string_view text) {
    std::string out;
    out.reserve(text.size());
    for (const unsigned char ch : text) {
        out.push_back(static_cast<char>(std::tolower(ch)));
    }
    return out;
}

inline int TelemetryGpuVendorTier(const TelemetryGpuCandidate& cand) noexcept {
    constexpr uint32_t kIntelVendorId = 0x8086u;
    constexpr uint64_t kDiscreteVramThresholdBytes = 2ULL * 1024ULL * 1024ULL * 1024ULL;
    if (cand.vendorId == kIntelVendorId) {
        return cand.dedicatedVramBytes > kDiscreteVramThresholdBytes ? 2 : 1;
    }
    return 0;
}

inline std::optional<size_t> SelectPreferredTelemetryGpuIndex(
    const std::vector<TelemetryGpuCandidate>& candidates,
    std::string_view luidOverride = {},
    std::string_view nameOverride = {}) {
    auto betterThan = [&](size_t lhs, size_t rhs) {
        const int lhsTier = TelemetryGpuVendorTier(candidates[lhs]);
        const int rhsTier = TelemetryGpuVendorTier(candidates[rhs]);
        if (lhsTier != rhsTier) return lhsTier > rhsTier;
        return candidates[lhs].dedicatedVramBytes > candidates[rhs].dedicatedVramBytes;
    };

    if (!luidOverride.empty()) {
        const std::string needle = LowerAsciiCopy(luidOverride);
        std::optional<size_t> matched;
        for (size_t i = 0; i < candidates.size(); ++i) {
            if (candidates[i].isSoftware) continue;
            const std::string hay = LowerAsciiCopy(candidates[i].luidText);
            if (!hay.empty() && (hay == needle || hay.find(needle) != std::string::npos)) {
                if (!matched || candidates[i].dedicatedVramBytes > candidates[*matched].dedicatedVramBytes) {
                    matched = i;
                }
            }
        }
        if (matched) return matched;
    }

    if (!nameOverride.empty()) {
        const std::string needle = LowerAsciiCopy(nameOverride);
        std::optional<size_t> matched;
        for (size_t i = 0; i < candidates.size(); ++i) {
            if (candidates[i].isSoftware) continue;
            const std::string hay = LowerAsciiCopy(candidates[i].name);
            if (!hay.empty() && hay.find(needle) != std::string::npos) {
                if (!matched || betterThan(i, *matched)) {
                    matched = i;
                }
            }
        }
        if (matched) return matched;
    }

    std::optional<size_t> best;
    for (size_t i = 0; i < candidates.size(); ++i) {
        if (candidates[i].isSoftware) continue;
        if (!best || betterThan(i, *best)) {
            best = i;
        }
    }
    return best;
}

inline std::vector<size_t> SelectMonitoredTelemetryGpuIndices(
    const std::vector<TelemetryGpuCandidate>& candidates,
    std::string_view luidOverride = {},
    std::string_view nameOverride = {}) {
    if (!luidOverride.empty() || !nameOverride.empty()) {
        if (const auto idx = SelectPreferredTelemetryGpuIndex(candidates, luidOverride, nameOverride)) {
            return {*idx};
        }
        return {};
    }
    int bestTier = -1;
    for (const auto& cand : candidates) {
        if (cand.isSoftware) continue;
        bestTier = std::max(bestTier, TelemetryGpuVendorTier(cand));
    }
    std::vector<size_t> out;
    if (bestTier > 0) {
        for (size_t i = 0; i < candidates.size(); ++i) {
            if (candidates[i].isSoftware) continue;
            if (TelemetryGpuVendorTier(candidates[i]) == bestTier) {
                out.push_back(i);
            }
        }
        return out;
    }
    if (bestTier == 0) {
        constexpr uint64_t kDiscreteThreshold = 2ULL * 1024ULL * 1024ULL * 1024ULL;
        for (size_t i = 0; i < candidates.size(); ++i) {
            if (candidates[i].isSoftware) continue;
            if (candidates[i].dedicatedVramBytes >= kDiscreteThreshold) {
                out.push_back(i);
            }
        }
        if (!out.empty()) return out;
        if (const auto idx = SelectPreferredTelemetryGpuIndex(candidates)) {
            return {*idx};
        }
    }
    return out;
}

struct GpuDeviceSnapshot {
    uint32_t index = 0;
    std::string name;
    std::string luidText;
    std::optional<double> loadPct;
    uint64_t vramUsedBytes = 0;
    uint64_t vramBudgetBytes = 0;
    uint64_t vramTotalBytes = 0;
};

struct HardwareSnapshot {
    std::string gpuName;
    std::optional<double> gpuLoadPct;
    uint64_t vramUsedBytes = 0;
    uint64_t vramBudgetBytes = 0;
    uint64_t vramTotalBytes = 0;

    double cpuPct = 0.0;
    int cpuPhysicalCores = 0;
    int cpuLogicalCores = 0;

    uint64_t ramUsedBytes = 0;
    uint64_t ramTotalBytes = 0;
    uint64_t ramAvailBytes = 0;

    std::optional<double> diskReadMbS;
    std::optional<double> diskWriteMbS;

    std::vector<GpuDeviceSnapshot> gpus;
};

// Lightweight host-only Windows telemetry sampler (pure Win32/DXGI/PDH).
// Never submits GPU work or links SYCL/Level Zero; safe to poll at 1 Hz.
class SystemTelemetrySampler final {
public:
    SystemTelemetrySampler();
    ~SystemTelemetrySampler();

    SystemTelemetrySampler(const SystemTelemetrySampler&) = delete;
    SystemTelemetrySampler& operator=(const SystemTelemetrySampler&) = delete;

    HardwareSnapshot Sample();
    void ResetBaselines();

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

// Filter DXGI/hardware GPUs to adapters matching known Level Zero device LUIDs
// (dropping virtual display / ghost adapters) and order them in Level Zero order,
// recomputing aggregate scalar fields consistently. Fails open if no LUID matches
// or if the user explicitly configured a telemetry GPU override.
inline HardwareSnapshot FilterAndOrderHardwareGpus(
    const HardwareSnapshot& raw,
    const std::vector<std::string>& knownL0LuidsInOrder,
    bool hasUserGpuOverride = false) {
    if (hasUserGpuOverride || knownL0LuidsInOrder.empty() || raw.gpus.empty()) {
        return raw;
    }
    std::vector<GpuDeviceSnapshot> filtered;
    filtered.reserve(std::min(raw.gpus.size(), knownL0LuidsInOrder.size()));
    std::vector<bool> used(raw.gpus.size(), false);

    for (const auto& targetLuid : knownL0LuidsInOrder) {
        if (targetLuid.empty()) continue;
        const std::string targetLower = LowerAsciiCopy(targetLuid);
        for (size_t i = 0; i < raw.gpus.size(); ++i) {
            if (used[i] || raw.gpus[i].luidText.empty()) continue;
            if (LowerAsciiCopy(raw.gpus[i].luidText) == targetLower) {
                GpuDeviceSnapshot g = raw.gpus[i];
                g.index = static_cast<uint32_t>(filtered.size());
                filtered.push_back(std::move(g));
                used[i] = true;
                break;
            }
        }
    }
    if (filtered.empty()) {
        return raw;
    }

    HardwareSnapshot out = raw;
    out.gpus = std::move(filtered);
    out.gpuName.clear();
    out.gpuLoadPct.reset();
    out.vramUsedBytes = 0;
    out.vramBudgetBytes = 0;
    out.vramTotalBytes = 0;
    if (out.gpus.size() == 1) {
        const auto& g = out.gpus[0];
        out.gpuName = g.name;
        out.gpuLoadPct = g.loadPct;
        out.vramUsedBytes = g.vramUsedBytes;
        out.vramBudgetBytes = g.vramBudgetBytes;
        out.vramTotalBytes = g.vramTotalBytes;
    } else {
        bool allSame = true;
        double loadSum = 0.0;
        size_t loadCount = 0;
        for (const auto& g : out.gpus) {
            if (g.name != out.gpus[0].name) allSame = false;
            out.vramUsedBytes += g.vramUsedBytes;
            out.vramBudgetBytes += g.vramBudgetBytes;
            out.vramTotalBytes += g.vramTotalBytes;
            if (g.loadPct) {
                loadSum += *g.loadPct;
                ++loadCount;
            }
        }
        out.gpuName = allSame
            ? (std::to_string(out.gpus.size()) + "x " + out.gpus[0].name)
            : (out.gpus[0].name + " (+" + std::to_string(out.gpus.size() - 1) + ")");
        if (loadCount > 0) {
            out.gpuLoadPct = std::clamp(loadSum / static_cast<double>(loadCount), 0.0, 100.0);
        }
    }
    return out;
}

// Host physical core count (Windows RelationProcessorCore / Linux sysfs topology).
int QueryHostPhysicalCoreCount();

// Prewarm process-global telemetry backends while the process is single-threaded.
// On Linux, some intel-compute-runtime builds double-close a transient DRM render
// descriptor inside zesInit(0)'s one-time initialization; running it before I/O
// and worker threads start prevents that second close from closing another
// thread's newly allocated epoll, socket, or file descriptor.
void PrewarmSystemTelemetry() noexcept;

} // namespace aila::server
