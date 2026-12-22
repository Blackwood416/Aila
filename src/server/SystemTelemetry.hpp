#pragma once

#include <algorithm>
#include <cctype>
#include <cstdint>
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

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

// Host physical core count (Windows RelationProcessorCore / Linux sysfs topology).
int QueryHostPhysicalCoreCount();

} // namespace aila::server
