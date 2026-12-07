#include "server/SystemTelemetry.hpp"

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <Windows.h>
#include <dxgi1_4.h>
#include <pdh.h>
#include <pdhmsg.h>

#include <algorithm>
#include <cmath>
#include <cwchar>
#include <thread>
#include <vector>

namespace aila::server {
namespace {

uint64_t FileTimeToU64(const FILETIME& ft) noexcept {
    return (static_cast<uint64_t>(ft.dwHighDateTime) << 32) | static_cast<uint64_t>(ft.dwLowDateTime);
}

std::string WideToUtf8(const wchar_t* wide) {
    if (!wide || !*wide) return {};
    const int needed = WideCharToMultiByte(CP_UTF8, 0, wide, -1, nullptr, 0, nullptr, nullptr);
    if (needed <= 1) return {};
    std::string out(static_cast<size_t>(needed - 1), '\0');
    WideCharToMultiByte(CP_UTF8, 0, wide, -1, out.data(), needed, nullptr, nullptr);
    return out;
}

int QueryPhysicalCoreCount() {
    DWORD length = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &length);
    if (length == 0) return static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
    std::vector<char> buffer(length);
    if (!GetLogicalProcessorInformationEx(
            RelationProcessorCore,
            reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buffer.data()),
            &length)) {
        return static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
    }
    int count = 0;
    for (DWORD offset = 0; offset < length;) {
        const auto* entry = reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(
            buffer.data() + offset);
        if (entry->Size == 0) break;
        if (entry->Relationship == RelationProcessorCore) ++count;
        offset += entry->Size;
    }
    return count > 0 ? count : static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
}

using FnCreateDXGIFactory1 = HRESULT(WINAPI*)(REFIID, void**);
using FnPdhOpenQueryW = PDH_STATUS(WINAPI*)(LPCWSTR, DWORD_PTR, PDH_HQUERY*);
using FnPdhCloseQuery = PDH_STATUS(WINAPI*)(PDH_HQUERY);
using FnPdhAddEnglishCounterW = PDH_STATUS(WINAPI*)(PDH_HQUERY, LPCWSTR, DWORD_PTR, PDH_HCOUNTER*);
using FnPdhCollectQueryData = PDH_STATUS(WINAPI*)(PDH_HQUERY);
using FnPdhGetFormattedCounterValue = PDH_STATUS(WINAPI*)(PDH_HCOUNTER, DWORD, LPDWORD, PPDH_FMT_COUNTERVALUE);
using FnPdhGetFormattedCounterArrayW = PDH_STATUS(WINAPI*)(PDH_HCOUNTER, DWORD, LPDWORD, LPDWORD, PPDH_FMT_COUNTERVALUE_ITEM_W);

bool IsComputeOr3DEngine(const wchar_t* name) noexcept {
    if (!name) return false;
    return wcsstr(name, L"engtype_3D") != nullptr ||
           wcsstr(name, L"engtype_Compute") != nullptr ||
           wcsstr(name, L"engtype_Copy") != nullptr;
}

} // namespace

struct SystemTelemetrySampler::Impl {
    // CPU baseline
    uint64_t prevIdle = 0;
    uint64_t prevKernel = 0;
    uint64_t prevUser = 0;
    bool hasCpuPrev = false;
    int physicalCores = 0;
    int logicalCores = 0;

    // DXGI (dynamically loaded)
    HMODULE dxgiMod = nullptr;
    IDXGIFactory4* factory = nullptr;
    IDXGIAdapter3* adapter = nullptr;
    std::string gpuName;
    uint64_t vramTotalBytes = 0;
    LUID adapterLuid{};
    bool hasAdapterLuid = false;
    std::wstring luidFilter;

    // PDH (dynamically loaded)
    HMODULE pdhMod = nullptr;
    FnPdhOpenQueryW pOpenQuery = nullptr;
    FnPdhCloseQuery pCloseQuery = nullptr;
    FnPdhAddEnglishCounterW pAddCounter = nullptr;
    FnPdhCollectQueryData pCollect = nullptr;
    FnPdhGetFormattedCounterValue pGetVal = nullptr;
    FnPdhGetFormattedCounterArrayW pGetArr = nullptr;
    PDH_HQUERY pdhQuery = nullptr;
    PDH_HCOUNTER hGpuEngine = nullptr;
    PDH_HCOUNTER hGpuDedicatedMem = nullptr;
    PDH_HCOUNTER hDiskRead = nullptr;
    PDH_HCOUNTER hDiskWrite = nullptr;
    bool pdhPrimed = false;
    std::vector<uint8_t> pdhScratch;

    Impl() {
        physicalCores = QueryPhysicalCoreCount();
        logicalCores = static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));

        FILETIME idle{}, kernel{}, user{};
        if (GetSystemTimes(&idle, &kernel, &user)) {
            prevIdle = FileTimeToU64(idle);
            prevKernel = FileTimeToU64(kernel);
            prevUser = FileTimeToU64(user);
            hasCpuPrev = true;
        }

        InitDxgi();
        InitPdh();
    }

    ~Impl() {
        if (pdhQuery && pCloseQuery) {
            pCloseQuery(pdhQuery);
            pdhQuery = nullptr;
        }
        if (pdhMod) {
            FreeLibrary(pdhMod);
            pdhMod = nullptr;
        }
        if (adapter) {
            adapter->Release();
            adapter = nullptr;
        }
        if (factory) {
            factory->Release();
            factory = nullptr;
        }
        if (dxgiMod) {
            FreeLibrary(dxgiMod);
            dxgiMod = nullptr;
        }
    }

    void InitDxgi() {
        dxgiMod = LoadLibraryW(L"dxgi.dll");
        if (!dxgiMod) return;
        const auto createFactory = reinterpret_cast<FnCreateDXGIFactory1>(
            GetProcAddress(dxgiMod, "CreateDXGIFactory1"));
        if (!createFactory) return;
        if (FAILED(createFactory(__uuidof(IDXGIFactory4), reinterpret_cast<void**>(&factory))) || !factory) {
            return;
        }

        IDXGIAdapter1* bestAdapter = nullptr;
        DXGI_ADAPTER_DESC1 bestDesc{};
        bool found = false;
        for (UINT idx = 0;; ++idx) {
            IDXGIAdapter1* cand = nullptr;
            if (factory->EnumAdapters1(idx, &cand) == DXGI_ERROR_NOT_FOUND) break;
            if (!cand) continue;
            DXGI_ADAPTER_DESC1 desc{};
            if (SUCCEEDED(cand->GetDesc1(&desc))) {
                const bool isSoftware = (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) != 0;
                if (!isSoftware) {
                    // Prefer Intel discrete (0x8086 with >2 GiB VRAM) or highest dedicated VRAM.
                    const bool better = !found ||
                        (desc.DedicatedVideoMemory > bestDesc.DedicatedVideoMemory);
                    if (better) {
                        if (bestAdapter) bestAdapter->Release();
                        bestAdapter = cand;
                        bestDesc = desc;
                        found = true;
                        cand = nullptr;
                    }
                }
            }
            if (cand) cand->Release();
        }
        if (bestAdapter) {
            if (SUCCEEDED(bestAdapter->QueryInterface(__uuidof(IDXGIAdapter3), reinterpret_cast<void**>(&adapter)))) {
                gpuName = WideToUtf8(bestDesc.Description);
                vramTotalBytes = static_cast<uint64_t>(bestDesc.DedicatedVideoMemory);
                adapterLuid = bestDesc.AdapterLuid;
                hasAdapterLuid = true;
                wchar_t buf[64];
                std::swprintf(buf, sizeof(buf) / sizeof(buf[0]), L"luid_0x%08lX_0x%08lX",
                              static_cast<unsigned long>(adapterLuid.HighPart),
                              static_cast<unsigned long>(adapterLuid.LowPart));
                luidFilter = buf;
            }
            bestAdapter->Release();
        }
    }

    void InitPdh() {
        pdhMod = LoadLibraryW(L"pdh.dll");
        if (!pdhMod) return;
        pOpenQuery = reinterpret_cast<FnPdhOpenQueryW>(GetProcAddress(pdhMod, "PdhOpenQueryW"));
        pCloseQuery = reinterpret_cast<FnPdhCloseQuery>(GetProcAddress(pdhMod, "PdhCloseQuery"));
        pAddCounter = reinterpret_cast<FnPdhAddEnglishCounterW>(GetProcAddress(pdhMod, "PdhAddEnglishCounterW"));
        pCollect = reinterpret_cast<FnPdhCollectQueryData>(GetProcAddress(pdhMod, "PdhCollectQueryData"));
        pGetVal = reinterpret_cast<FnPdhGetFormattedCounterValue>(GetProcAddress(pdhMod, "PdhGetFormattedCounterValue"));
        pGetArr = reinterpret_cast<FnPdhGetFormattedCounterArrayW>(GetProcAddress(pdhMod, "PdhGetFormattedCounterArrayW"));
        if (!pOpenQuery || !pCloseQuery || !pAddCounter || !pCollect || !pGetVal || !pGetArr) return;
        if (pOpenQuery(nullptr, 0, &pdhQuery) != ERROR_SUCCESS) {
            pdhQuery = nullptr;
            return;
        }
        if (pAddCounter(pdhQuery, L"\\GPU Engine(*)\\Utilization Percentage", 0, &hGpuEngine) != ERROR_SUCCESS) {
            hGpuEngine = nullptr;
        }
        if (pAddCounter(pdhQuery, L"\\GPU Adapter Memory(*)\\Dedicated Usage", 0, &hGpuDedicatedMem) != ERROR_SUCCESS) {
            hGpuDedicatedMem = nullptr;
        }
        if (pAddCounter(pdhQuery, L"\\PhysicalDisk(_Total)\\Disk Read Bytes/sec", 0, &hDiskRead) != ERROR_SUCCESS) {
            hDiskRead = nullptr;
        }
        if (pAddCounter(pdhQuery, L"\\PhysicalDisk(_Total)\\Disk Write Bytes/sec", 0, &hDiskWrite) != ERROR_SUCCESS) {
            hDiskWrite = nullptr;
        }
        if (hGpuEngine || hGpuDedicatedMem || hDiskRead || hDiskWrite) {
            pCollect(pdhQuery);
            pdhPrimed = true;
        }
    }

    HardwareSnapshot Sample() {
        HardwareSnapshot snap;
        snap.gpuName = gpuName;
        snap.vramTotalBytes = vramTotalBytes;
        snap.cpuPhysicalCores = physicalCores;
        snap.cpuLogicalCores = logicalCores;

        // 1. CPU %
        FILETIME idle{}, kernel{}, user{};
        if (GetSystemTimes(&idle, &kernel, &user)) {
            const uint64_t curIdle = FileTimeToU64(idle);
            const uint64_t curKernel = FileTimeToU64(kernel);
            const uint64_t curUser = FileTimeToU64(user);
            if (hasCpuPrev) {
                const uint64_t dIdle = curIdle >= prevIdle ? (curIdle - prevIdle) : 0;
                const uint64_t dKernel = curKernel >= prevKernel ? (curKernel - prevKernel) : 0;
                const uint64_t dUser = curUser >= prevUser ? (curUser - prevUser) : 0;
                const uint64_t dTotal = dKernel + dUser;
                if (dTotal > 0 && dTotal >= dIdle) {
                    snap.cpuPct = std::clamp(
                        100.0 * static_cast<double>(dTotal - dIdle) / static_cast<double>(dTotal),
                        0.0, 100.0);
                }
            }
            prevIdle = curIdle;
            prevKernel = curKernel;
            prevUser = curUser;
            hasCpuPrev = true;
        }

        // 2. RAM
        MEMORYSTATUSEX mem{};
        mem.dwLength = sizeof(mem);
        if (GlobalMemoryStatusEx(&mem)) {
            snap.ramTotalBytes = static_cast<uint64_t>(mem.ullTotalPhys);
            snap.ramAvailBytes = static_cast<uint64_t>(mem.ullAvailPhys);
            snap.ramUsedBytes = snap.ramTotalBytes >= snap.ramAvailBytes
                ? (snap.ramTotalBytes - snap.ramAvailBytes) : 0;
        }

        // 3. DXGI VRAM
        if (adapter) {
            DXGI_QUERY_VIDEO_MEMORY_INFO info{};
            if (SUCCEEDED(adapter->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &info))) {
                snap.vramUsedBytes = static_cast<uint64_t>(info.CurrentUsage);
                snap.vramBudgetBytes = static_cast<uint64_t>(info.Budget);
                if (snap.vramTotalBytes == 0) snap.vramTotalBytes = snap.vramBudgetBytes;
            }
        }

        // 4. PDH GPU Engine + Disk I/O
        if (pdhQuery && pdhPrimed && pCollect(pdhQuery) == ERROR_SUCCESS) {
            if (hGpuEngine) {
                DWORD bufSize = 0;
                DWORD itemCount = 0;
                const PDH_STATUS st = pGetArr(hGpuEngine, PDH_FMT_DOUBLE, &bufSize, &itemCount, nullptr);
                if (st == static_cast<PDH_STATUS>(PDH_MORE_DATA) && bufSize > 0 && bufSize < (4u << 20)) {
                    if (pdhScratch.size() < bufSize) pdhScratch.resize(bufSize);
                    auto* items = reinterpret_cast<PDH_FMT_COUNTERVALUE_ITEM_W*>(pdhScratch.data());
                    if (pGetArr(hGpuEngine, PDH_FMT_DOUBLE, &bufSize, &itemCount, items) == ERROR_SUCCESS) {
                        double max3d = 0.0;
                        double maxCompute = 0.0;
                        double maxCopy = 0.0;
                        bool anyMatched = false;
                        for (DWORD i = 0; i < itemCount; ++i) {
                            const wchar_t* name = items[i].szName;
                            if (!name || items[i].FmtValue.CStatus != ERROR_SUCCESS) continue;
                            if (hasAdapterLuid && !luidFilter.empty()) {
                                // Match adapter LUID case-insensitively (PDH uses lowercase hex)
                                bool luidOk = false;
                                if (const wchar_t* p = wcsstr(name, L"luid_")) {
                                    luidOk = (_wcsnicmp(p, luidFilter.c_str(), luidFilter.size()) == 0);
                                }
                                if (!luidOk) continue;
                            }
                            if (!IsComputeOr3DEngine(name)) continue;
                            const double v = items[i].FmtValue.doubleValue;
                            if (!std::isfinite(v) || v < 0.0) continue;
                            anyMatched = true;
                            if (wcsstr(name, L"engtype_Compute") != nullptr) maxCompute += v;
                            else if (wcsstr(name, L"engtype_3D") != nullptr) max3d += v;
                            else if (wcsstr(name, L"engtype_Copy") != nullptr) maxCopy += v;
                        }
                        if (anyMatched) {
                            snap.gpuLoadPct = std::clamp(std::max({max3d, maxCompute, maxCopy}), 0.0, 100.0);
                        } else {
                            snap.gpuLoadPct = 0.0;
                        }
                    }
                }
            }
            if (hGpuDedicatedMem) {
                DWORD bufSize = 0;
                DWORD itemCount = 0;
                const PDH_STATUS st = pGetArr(hGpuDedicatedMem, PDH_FMT_LARGE, &bufSize, &itemCount, nullptr);
                if (st == static_cast<PDH_STATUS>(PDH_MORE_DATA) && bufSize > 0 && bufSize < (4u << 20)) {
                    if (pdhScratch.size() < bufSize) pdhScratch.resize(bufSize);
                    auto* items = reinterpret_cast<PDH_FMT_COUNTERVALUE_ITEM_W*>(pdhScratch.data());
                    if (pGetArr(hGpuDedicatedMem, PDH_FMT_LARGE, &bufSize, &itemCount, items) == ERROR_SUCCESS) {
                        uint64_t adapterDedicated = 0;
                        bool matched = false;
                        for (DWORD i = 0; i < itemCount; ++i) {
                            const wchar_t* name = items[i].szName;
                            if (!name || items[i].FmtValue.CStatus != ERROR_SUCCESS) continue;
                            if (hasAdapterLuid && !luidFilter.empty()) {
                                const wchar_t* p = wcsstr(name, L"luid_");
                                if (!p || _wcsnicmp(p, luidFilter.c_str(), luidFilter.size()) != 0) continue;
                            }
                            if (items[i].FmtValue.largeValue >= 0) {
                                adapterDedicated += static_cast<uint64_t>(items[i].FmtValue.largeValue);
                                matched = true;
                            }
                        }
                        if (matched && adapterDedicated > snap.vramUsedBytes) {
                            snap.vramUsedBytes = adapterDedicated;
                        }
                    }
                }
            }
            if (hDiskRead) {
                PDH_FMT_COUNTERVALUE val{};
                if (pGetVal(hDiskRead, PDH_FMT_DOUBLE, nullptr, &val) == ERROR_SUCCESS &&
                    val.CStatus == ERROR_SUCCESS && std::isfinite(val.doubleValue)) {
                    snap.diskReadMbS = std::max(0.0, val.doubleValue / (1024.0 * 1024.0));
                }
            }
            if (hDiskWrite) {
                PDH_FMT_COUNTERVALUE val{};
                if (pGetVal(hDiskWrite, PDH_FMT_DOUBLE, nullptr, &val) == ERROR_SUCCESS &&
                    val.CStatus == ERROR_SUCCESS && std::isfinite(val.doubleValue)) {
                    snap.diskWriteMbS = std::max(0.0, val.doubleValue / (1024.0 * 1024.0));
                }
            }
        }

        return snap;
    }
};

SystemTelemetrySampler::SystemTelemetrySampler() : impl_(new Impl()) {}
SystemTelemetrySampler::~SystemTelemetrySampler() { delete impl_; }

HardwareSnapshot SystemTelemetrySampler::Sample() {
    return impl_ ? impl_->Sample() : HardwareSnapshot{};
}

} // namespace aila::server
