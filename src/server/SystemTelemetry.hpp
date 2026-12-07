#pragma once

#include <cstdint>
#include <optional>
#include <string>

namespace aila::server {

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

} // namespace aila::server
