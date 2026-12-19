#pragma once

#include <cctype>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <Windows.h>
#include <dxgi1_4.h>
#elif defined(__linux__)
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#endif

namespace aila {

namespace detail {

struct SysmanVramCandidate {
    std::string pciAddress;
    uint64_t totalDeviceBytes = 0;
    bool hasDeviceMemory = false;
};

inline bool ParseNonNegDecimal(const char* s, size_t len, int& out) noexcept {
    if (!s || len == 0) return false;
    int val = 0;
    for (size_t i = 0; i < len; ++i) {
        const unsigned char ch = static_cast<unsigned char>(s[i]);
        if (!std::isdigit(ch)) return false;
        if (val > 100000) return false;
        val = val * 10 + (ch - '0');
    }
    out = val;
    return true;
}

inline int ParseLevelZeroDeviceIndex(const char* selector) noexcept {
    if (!selector || selector[0] == '\0') return -1;
    const char* p = selector;
    while (*p != '\0') {
        const char* comma = p;
        while (*comma != '\0' && *comma != ',') ++comma;
        const char* tok_start = p;
        const char* tok_end = comma;
        while (tok_start < tok_end && std::isspace(static_cast<unsigned char>(*tok_start))) ++tok_start;
        while (tok_end > tok_start && std::isspace(static_cast<unsigned char>(tok_end[-1]))) --tok_end;

        constexpr const char kPrefix[] = "level_zero:";
        constexpr size_t kPrefixLen = sizeof(kPrefix) - 1;
        const size_t tok_len = static_cast<size_t>(tok_end - tok_start);
        if (tok_len > kPrefixLen) {
            bool match = true;
            for (size_t i = 0; i < kPrefixLen; ++i) {
                if (std::tolower(static_cast<unsigned char>(tok_start[i])) != kPrefix[i]) {
                    match = false;
                    break;
                }
            }
            if (match) {
                const char* rem = tok_start + kPrefixLen;
                size_t rem_len = tok_len - kPrefixLen;
                constexpr const char kGpuPrefix[] = "gpu:";
                constexpr size_t kGpuPrefixLen = sizeof(kGpuPrefix) - 1;
                if (rem_len > kGpuPrefixLen) {
                    bool gpu_match = true;
                    for (size_t i = 0; i < kGpuPrefixLen; ++i) {
                        if (std::tolower(static_cast<unsigned char>(rem[i])) != kGpuPrefix[i]) {
                            gpu_match = false;
                            break;
                        }
                    }
                    if (gpu_match) {
                        rem += kGpuPrefixLen;
                        rem_len -= kGpuPrefixLen;
                    }
                }
                int idx = -1;
                if (ParseNonNegDecimal(rem, rem_len, idx)) return idx;
                return -1;
            }
        }
        p = (*comma == ',') ? (comma + 1) : comma;
    }
    return -1;
}

inline int SelectSysmanCandidateIndex(const std::vector<SysmanVramCandidate>& candidates,
                                      const char* pciOverride,
                                      const char* deviceSelector,
                                      const char* aurexIndex) noexcept {
    if (candidates.empty()) return -1;

    if (pciOverride && pciOverride[0] != '\0') {
        for (size_t i = 0; i < candidates.size(); ++i) {
            if (candidates[i].pciAddress == pciOverride) {
                return candidates[i].hasDeviceMemory ? static_cast<int>(i) : -1;
            }
        }
        return -1;
    }

    const int selectorIdx = ParseLevelZeroDeviceIndex(deviceSelector);
    if (selectorIdx >= 0) {
        if (static_cast<size_t>(selectorIdx) < candidates.size() &&
            candidates[static_cast<size_t>(selectorIdx)].hasDeviceMemory) {
            return selectorIdx;
        }
        return -1;
    }

    if (aurexIndex && aurexIndex[0] != '\0') {
        int idx = -1;
        size_t len = 0;
        while (aurexIndex[len] != '\0') ++len;
        if (ParseNonNegDecimal(aurexIndex, len, idx)) {
            if (idx >= 0 && static_cast<size_t>(idx) < candidates.size() &&
                candidates[static_cast<size_t>(idx)].hasDeviceMemory) {
                return idx;
            }
            return -1;
        }
    }

    int best = -1;
    for (size_t i = 0; i < candidates.size(); ++i) {
        if (!candidates[i].hasDeviceMemory) continue;
        if (best < 0 || candidates[i].totalDeviceBytes > candidates[static_cast<size_t>(best)].totalDeviceBytes) {
            best = static_cast<int>(i);
        }
    }
    return best;
}

} // namespace detail

struct DxgiLocalVramInfo {
    bool valid = false;
    uint64_t dedicatedVideoMemoryBytes = 0;
    uint64_t budgetBytes = 0;
    uint64_t currentUsageBytes = 0;
    uint64_t availableBytes = 0;
};

#ifdef __linux__
namespace detail {

struct LinuxSysmanVramState {
    using ZeResult = uint32_t;
    using ZesHandle = void*;
    static constexpr uint32_t kZesStructurePciProperties = 0x2;
    static constexpr uint32_t kZesStructureMemProperties = 0xb;
    static constexpr uint32_t kZesStructureMemState = 0x1e;
    static constexpr uint32_t kZesMemLocationDevice = 1;

    struct ZesPciProperties {
        uint32_t stype;
        void* pNext;
        uint32_t domain, bus, device, function;
        int32_t gen, width;
        int64_t maxBandwidth;
        uint8_t haveBandwidthCounters, havePacketCounters, haveReplayCounters;
    };
    struct ZesMemProperties {
        uint32_t stype;
        void* pNext;
        uint32_t type;
        uint8_t onSubdevice;
        uint32_t subdeviceId;
        uint32_t location;
        uint64_t physicalSize;
        int32_t busWidth;
        int32_t numChannels;
    };
    struct ZesMemState {
        uint32_t stype;
        void* pNext;
        uint32_t health;
        uint64_t free;
        uint64_t size;
    };

    using FnZesInit = ZeResult (*)(uint32_t);
    using FnZesDriverGet = ZeResult (*)(uint32_t*, ZesHandle*);
    using FnZesDeviceGet = ZeResult (*)(ZesHandle, uint32_t*, ZesHandle*);
    using FnZesDevicePciGetProperties = ZeResult (*)(ZesHandle, ZesPciProperties*);
    using FnZesDeviceEnumMemoryModules = ZeResult (*)(ZesHandle, uint32_t*, ZesHandle*);
    using FnZesMemoryGetProperties = ZeResult (*)(ZesHandle, ZesMemProperties*);
    using FnZesMemoryGetState = ZeResult (*)(ZesHandle, ZesMemState*);

    void* zeModule = nullptr;
    FnZesMemoryGetState memoryGetState = nullptr;
    std::vector<ZesHandle> deviceModules;
    uint64_t dedicatedBytes = 0;
    bool ready = false;

    LinuxSysmanVramState() noexcept {
        // Keep libze_loader resident; unloading Sysman drivers on exit is unsafe.
        // Note: zesInit(0) must run before SYCL UR calls zeInitDrivers(), otherwise
        // libze_loader leaves Sysman uninitialized (ZE_RESULT_ERROR_UNINITIALIZED).
        zeModule = dlopen("libze_loader.so.1", RTLD_NOW | RTLD_LOCAL);
        if (!zeModule) return;
        const auto init = reinterpret_cast<FnZesInit>(dlsym(zeModule, "zesInit"));
        const auto driverGet = reinterpret_cast<FnZesDriverGet>(dlsym(zeModule, "zesDriverGet"));
        const auto deviceGet = reinterpret_cast<FnZesDeviceGet>(dlsym(zeModule, "zesDeviceGet"));
        const auto pciGet = reinterpret_cast<FnZesDevicePciGetProperties>(
            dlsym(zeModule, "zesDevicePciGetProperties"));
        const auto memoryEnum = reinterpret_cast<FnZesDeviceEnumMemoryModules>(
            dlsym(zeModule, "zesDeviceEnumMemoryModules"));
        const auto memoryProps = reinterpret_cast<FnZesMemoryGetProperties>(
            dlsym(zeModule, "zesMemoryGetProperties"));
        memoryGetState = reinterpret_cast<FnZesMemoryGetState>(
            dlsym(zeModule, "zesMemoryGetState"));
        if (!init || !driverGet || !deviceGet || !pciGet || !memoryEnum || !memoryProps || !memoryGetState) {
            return;
        }
        if (init(0) != 0) return;

        uint32_t driverCount = 0;
        if (driverGet(&driverCount, nullptr) != 0 || driverCount == 0) return;
        std::vector<ZesHandle> drivers(driverCount);
        if (driverGet(&driverCount, drivers.data()) != 0) return;

        std::vector<SysmanVramCandidate> candidates;
        std::vector<std::vector<ZesHandle>> candidateModules;
        for (const auto driver : drivers) {
            uint32_t deviceCount = 0;
            if (deviceGet(driver, &deviceCount, nullptr) != 0 || deviceCount == 0) continue;
            std::vector<ZesHandle> devices(deviceCount);
            if (deviceGet(driver, &deviceCount, devices.data()) != 0) continue;
            for (const auto device : devices) {
                SysmanVramCandidate cand;
                std::vector<ZesHandle> mods;
                ZesPciProperties pci{};
                pci.stype = kZesStructurePciProperties;
                if (pciGet(device, &pci) == 0) {
                    char address[32];
                    std::snprintf(address, sizeof(address), "%04x:%02x:%02x.%x",
                                  pci.domain, pci.bus, pci.device, pci.function);
                    cand.pciAddress = address;
                }
                uint32_t moduleCount = 0;
                if (memoryEnum(device, &moduleCount, nullptr) == 0 && moduleCount > 0) {
                    std::vector<ZesHandle> modules(moduleCount);
                    if (memoryEnum(device, &moduleCount, modules.data()) == 0) {
                        for (const auto mod : modules) {
                            ZesMemProperties props{};
                            props.stype = kZesStructureMemProperties;
                            if (memoryProps(mod, &props) != 0 ||
                                props.location != kZesMemLocationDevice) {
                                continue;
                            }
                            ZesMemState state{};
                            state.stype = kZesStructureMemState;
                            if (memoryGetState(mod, &state) != 0 || state.size == 0) {
                                continue;
                            }
                            mods.push_back(mod);
                            cand.totalDeviceBytes += (props.physicalSize > 0 ? props.physicalSize : state.size);
                            cand.hasDeviceMemory = true;
                        }
                    }
                }
                candidates.push_back(std::move(cand));
                candidateModules.push_back(std::move(mods));
            }
        }

        const int selected = SelectSysmanCandidateIndex(
            candidates,
            std::getenv("AILA_TELEMETRY_GPU_PCI"),
            std::getenv("ONEAPI_DEVICE_SELECTOR"),
            std::getenv("AUREX_DEVICE_INDEX"));
        if (selected < 0 || static_cast<size_t>(selected) >= candidateModules.size()) return;
        deviceModules = std::move(candidateModules[static_cast<size_t>(selected)]);
        dedicatedBytes = candidates[static_cast<size_t>(selected)].totalDeviceBytes;
        ready = !deviceModules.empty();
    }
};

inline const LinuxSysmanVramState& GetLinuxSysmanVramState() noexcept {
    static const LinuxSysmanVramState state;
    return state;
}

} // namespace detail
#endif // __linux__

// Initializes platform VRAM monitoring before SYCL/Level Zero UR initializes
// core-only drivers (needed on Linux so zesInit(0) succeeds alongside UR).
inline void EnsureLocalVramMonitorInitialized() noexcept {
#ifdef __linux__
    (void)detail::GetLinuxSysmanVramState();
#endif
}

// Queries live local VRAM budget & usage for the primary Intel/discrete GPU
// adapter without adding a static dxgi.lib or libze_loader dependency:
//   - Windows: DXGI IDXGIAdapter3::QueryVideoMemoryInfo
//   - Linux:   Level Zero Sysman (zesMemoryGetState) via libze_loader.so.1
// Returns {false, ...} if unavailable or the selected device has no device VRAM.
inline DxgiLocalVramInfo QueryDxgiLocalVramImpl(const uint8_t* targetLuid) noexcept {
    DxgiLocalVramInfo result;
#ifdef _WIN32
    using CreateDXGIFactory1Fn = HRESULT(WINAPI*)(REFIID, void**);
    HMODULE dxgiMod = LoadLibraryA("dxgi.dll");
    if (!dxgiMod) return result;

    auto createFactory = reinterpret_cast<CreateDXGIFactory1Fn>(
        GetProcAddress(dxgiMod, "CreateDXGIFactory1"));
    if (!createFactory) {
        FreeLibrary(dxgiMod);
        return result;
    }

    IDXGIFactory4* factory = nullptr;
    if (FAILED(createFactory(__uuidof(IDXGIFactory4), reinterpret_cast<void**>(&factory))) || !factory) {
        FreeLibrary(dxgiMod);
        return result;
    }

    IDXGIAdapter3* bestAdapter = nullptr;
    SIZE_T bestDedicated = 0;
    bool bestIsIntel = false;

    for (UINT idx = 0;; ++idx) {
        IDXGIAdapter1* adapter1 = nullptr;
        if (factory->EnumAdapters1(idx, &adapter1) == DXGI_ERROR_NOT_FOUND) break;
        if (!adapter1) continue;

        DXGI_ADAPTER_DESC1 desc{};
        if (SUCCEEDED(adapter1->GetDesc1(&desc)) &&
            (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) == 0 &&
            desc.DedicatedVideoMemory > 0) {
            IDXGIAdapter3* adapter3 = nullptr;
            if (SUCCEEDED(adapter1->QueryInterface(__uuidof(IDXGIAdapter3), reinterpret_cast<void**>(&adapter3))) &&
                adapter3) {
                bool exactLuid = false;
                if (targetLuid != nullptr) {
                    static_assert(sizeof(desc.AdapterLuid) == 8, "Expected 8-byte Windows LUID");
                    exactLuid = (std::memcmp(&desc.AdapterLuid, targetLuid, 8) == 0);
                    if (!exactLuid) {
                        adapter3->Release();
                        adapter1->Release();
                        continue;
                    }
                }
                const bool isIntel = (desc.VendorId == 0x8086);
                const bool better =
                    exactLuid ||
                    !bestAdapter ||
                    (isIntel && !bestIsIntel) ||
                    (isIntel == bestIsIntel && desc.DedicatedVideoMemory > bestDedicated);
                if (better) {
                    if (bestAdapter) bestAdapter->Release();
                    bestAdapter = adapter3;
                    bestDedicated = desc.DedicatedVideoMemory;
                    bestIsIntel = isIntel;
                } else {
                    adapter3->Release();
                }
            }
        }
        adapter1->Release();
    }

    if (bestAdapter) {
        DXGI_QUERY_VIDEO_MEMORY_INFO localInfo{};
        if (SUCCEEDED(bestAdapter->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &localInfo))) {
            result.valid = true;
            result.dedicatedVideoMemoryBytes = static_cast<uint64_t>(bestDedicated);
            result.budgetBytes = static_cast<uint64_t>(localInfo.Budget);
            result.currentUsageBytes = static_cast<uint64_t>(localInfo.CurrentUsage);
            result.availableBytes = result.budgetBytes > result.currentUsageBytes
                ? (result.budgetBytes - result.currentUsageBytes)
                : 0;
        }
        bestAdapter->Release();
    }

    factory->Release();
    FreeLibrary(dxgiMod);
#elif defined(__linux__)
    (void)targetLuid;
    const auto& state = detail::GetLinuxSysmanVramState();
    if (!state.ready || !state.memoryGetState) return result;

    uint64_t totalSize = 0;
    uint64_t totalFree = 0;
    bool any = false;
    for (const auto mod : state.deviceModules) {
        detail::LinuxSysmanVramState::ZesMemState memState{};
        memState.stype = detail::LinuxSysmanVramState::kZesStructureMemState;
        if (state.memoryGetState(mod, &memState) != 0 || memState.size == 0) continue;
        totalSize += memState.size;
        totalFree += memState.free <= memState.size ? memState.free : memState.size;
        any = true;
    }
    if (any && totalSize > 0 && totalFree < totalSize) {
        // On Linux i915 without CAP_PERFMON/CAP_SYS_ADMIN, zesMemoryGetState reports
        // free == size (0 bytes used) even after GPU allocations because the kernel
        // hides unallocated_size from unprivileged callers. Fail closed rather than
        // reporting 100% free VRAM to admission / decode-trim callers.
        result.valid = true;
        result.dedicatedVideoMemoryBytes = state.dedicatedBytes > 0 ? state.dedicatedBytes : totalSize;
        result.budgetBytes = totalSize;
        result.currentUsageBytes = totalSize - totalFree;
        result.availableBytes = totalFree;
    }
#endif
    return result;
}

inline DxgiLocalVramInfo QueryDxgiLocalVram() noexcept {
    return QueryDxgiLocalVramImpl(nullptr);
}

inline DxgiLocalVramInfo QueryDxgiLocalVramByLuid(const uint8_t luid[8]) noexcept {
    if (!luid) return QueryDxgiLocalVramImpl(nullptr);
    DxgiLocalVramInfo exact = QueryDxgiLocalVramImpl(luid);
    if (exact.valid) return exact;
    return QueryDxgiLocalVramImpl(nullptr);
}

} // namespace aila
