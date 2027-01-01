#include "server/SystemTelemetry.hpp"

#ifdef _WIN32
#include "utils/Win32Utf8.hpp"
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
    return aila::win32::wide_to_utf8(wide, false);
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
    struct MonitoredAdapter {
        IDXGIAdapter3* adapter = nullptr;
        std::string name;
        uint64_t vramTotalBytes = 0;
        std::wstring luidWide;
        std::string luidText;
    };
    std::vector<MonitoredAdapter> monitored;
    std::vector<std::optional<double>> lastGpuLoadPct;
    int consecutiveEngineMisses = 0;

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
    bool pdhSkipNextRateDelta = false;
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
        for (auto& m : monitored) {
            if (m.adapter) {
                m.adapter->Release();
                m.adapter = nullptr;
            }
        }
        monitored.clear();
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

        struct EnumeratedAdapter {
            IDXGIAdapter1* ptr = nullptr;
            DXGI_ADAPTER_DESC1 desc{};
            std::wstring luidWide;
        };
        std::vector<EnumeratedAdapter> adapters;
        std::vector<TelemetryGpuCandidate> candidates;
        for (UINT idx = 0;; ++idx) {
            IDXGIAdapter1* cand = nullptr;
            if (factory->EnumAdapters1(idx, &cand) == DXGI_ERROR_NOT_FOUND) break;
            if (!cand) continue;
            DXGI_ADAPTER_DESC1 desc{};
            if (SUCCEEDED(cand->GetDesc1(&desc))) {
                wchar_t luidBuf[64];
                std::swprintf(luidBuf, sizeof(luidBuf) / sizeof(luidBuf[0]), L"luid_0x%08lX_0x%08lX",
                              static_cast<unsigned long>(desc.AdapterLuid.HighPart),
                              static_cast<unsigned long>(desc.AdapterLuid.LowPart));
                TelemetryGpuCandidate tc;
                tc.vendorId = static_cast<uint32_t>(desc.VendorId);
                tc.dedicatedVramBytes = static_cast<uint64_t>(desc.DedicatedVideoMemory);
                tc.isSoftware = (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) != 0;
                tc.name = WideToUtf8(desc.Description);
                tc.luidText = WideToUtf8(luidBuf);
                const std::string luidKey = LowerAsciiCopy(tc.luidText);
                const bool dupLuid = std::any_of(candidates.begin(), candidates.end(),
                    [&](const TelemetryGpuCandidate& prev) {
                        return !luidKey.empty() && LowerAsciiCopy(prev.luidText) == luidKey;
                    });
                if (!dupLuid) {
                    adapters.push_back(EnumeratedAdapter{cand, desc, luidBuf});
                    candidates.push_back(std::move(tc));
                    cand = nullptr;
                }
            }
            if (cand) cand->Release();
        }

        auto readEnvUtf8 = [](const wchar_t* name) -> std::string {
            const DWORD needed = GetEnvironmentVariableW(name, nullptr, 0);
            if (needed <= 1) return {};
            std::wstring buf(static_cast<size_t>(needed), L'\0');
            const DWORD written = GetEnvironmentVariableW(name, buf.data(), needed);
            if (written == 0 || written >= needed) return {};
            buf.resize(static_cast<size_t>(written));
            return WideToUtf8(buf.c_str());
        };
        const std::string luidOverride = readEnvUtf8(L"AILA_TELEMETRY_GPU_LUID");
        const std::string nameOverride = readEnvUtf8(L"AILA_TELEMETRY_GPU_NAME");
        const auto selectedIndices = SelectMonitoredTelemetryGpuIndices(candidates, luidOverride, nameOverride);
        for (const size_t sel : selectedIndices) {
            if (sel >= adapters.size()) continue;
            const auto& chosen = adapters[sel];
            IDXGIAdapter3* a3 = nullptr;
            if (SUCCEEDED(chosen.ptr->QueryInterface(__uuidof(IDXGIAdapter3), reinterpret_cast<void**>(&a3))) && a3) {
                MonitoredAdapter m;
                m.adapter = a3;
                m.name = candidates[sel].name;
                m.vramTotalBytes = static_cast<uint64_t>(chosen.desc.DedicatedVideoMemory);
                m.luidWide = chosen.luidWide;
                m.luidText = candidates[sel].luidText;
                monitored.push_back(std::move(m));
            }
        }
        lastGpuLoadPct.assign(monitored.size(), std::nullopt);
        for (auto& entry : adapters) {
            if (entry.ptr) entry.ptr->Release();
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

    void ResetBaselines() {
        hasCpuPrev = false;
        prevIdle = 0;
        prevKernel = 0;
        prevUser = 0;
        consecutiveEngineMisses = 0;
        for (auto& prev : lastGpuLoadPct) prev.reset();
        if (pdhQuery && pdhPrimed) {
            pdhSkipNextRateDelta = true;
        }
    }

    HardwareSnapshot Sample() {
        HardwareSnapshot snap;
        snap.gpus.clear();
        snap.gpus.reserve(monitored.size());
        for (size_t k = 0; k < monitored.size(); ++k) {
            GpuDeviceSnapshot g;
            g.index = static_cast<uint32_t>(k);
            g.name = monitored[k].name;
            g.luidText = monitored[k].luidText;
            g.vramTotalBytes = monitored[k].vramTotalBytes;
            snap.gpus.push_back(std::move(g));
        }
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

        // 3. DXGI VRAM (per monitored adapter)
        for (size_t k = 0; k < monitored.size(); ++k) {
            if (!monitored[k].adapter) continue;
            DXGI_QUERY_VIDEO_MEMORY_INFO info{};
            if (SUCCEEDED(monitored[k].adapter->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &info))) {
                snap.gpus[k].vramUsedBytes = static_cast<uint64_t>(info.CurrentUsage);
                snap.gpus[k].vramBudgetBytes = static_cast<uint64_t>(info.Budget);
                if (snap.gpus[k].vramTotalBytes == 0) snap.gpus[k].vramTotalBytes = snap.gpus[k].vramBudgetBytes;
            }
        }

        // 4. PDH GPU Engine + Disk I/O
        if (pdhQuery && pdhPrimed && pCollect(pdhQuery) == ERROR_SUCCESS) {
            const bool emitRateCounters = !pdhSkipNextRateDelta;
            pdhSkipNextRateDelta = false;
            auto readPdhArray = [&](PDH_HCOUNTER counter, DWORD format, DWORD& itemCountOut) -> PDH_FMT_COUNTERVALUE_ITEM_W* {
                constexpr size_t kMaxScratch = 4u << 20;
                constexpr size_t kHeadroom = 16384u;
                DWORD bufSize = 0;
                DWORD itemCount = 0;
                PDH_STATUS st = pGetArr(counter, format, &bufSize, &itemCount, nullptr);
                for (int attempt = 0; attempt < 2 && st == static_cast<PDH_STATUS>(PDH_MORE_DATA) && bufSize > 0 && bufSize < kMaxScratch; ++attempt) {
                    const size_t allocSize = std::min<size_t>(kMaxScratch, static_cast<size_t>(bufSize) + kHeadroom);
                    if (pdhScratch.size() < allocSize) pdhScratch.resize(allocSize);
                    bufSize = static_cast<DWORD>(pdhScratch.size());
                    auto* items = reinterpret_cast<PDH_FMT_COUNTERVALUE_ITEM_W*>(pdhScratch.data());
                    st = pGetArr(counter, format, &bufSize, &itemCount, items);
                    if (st == ERROR_SUCCESS) {
                        itemCountOut = itemCount;
                        return items;
                    }
                }
                return nullptr;
            };
            if (emitRateCounters && hGpuEngine && !monitored.empty()) {
                bool engineSampled = false;
                DWORD itemCount = 0;
                if (auto* items = readPdhArray(hGpuEngine, PDH_FMT_DOUBLE, itemCount)) {
                    const size_t n = monitored.size();
                    std::vector<double> max3d(n, 0.0);
                    std::vector<double> maxCompute(n, 0.0);
                    std::vector<double> maxCopy(n, 0.0);
                    std::vector<bool> anyMatched(n, false);
                    for (DWORD i = 0; i < itemCount; ++i) {
                        const wchar_t* name = items[i].szName;
                        if (!name || items[i].FmtValue.CStatus != ERROR_SUCCESS) continue;
                        if (!IsComputeOr3DEngine(name)) continue;
                        const wchar_t* p = wcsstr(name, L"luid_");
                        if (!p) continue;
                        const double v = items[i].FmtValue.doubleValue;
                        if (!std::isfinite(v) || v < 0.0) continue;
                        for (size_t k = 0; k < n; ++k) {
                            if (!monitored[k].luidWide.empty() &&
                                _wcsnicmp(p, monitored[k].luidWide.c_str(), monitored[k].luidWide.size()) == 0) {
                                anyMatched[k] = true;
                                if (wcsstr(name, L"engtype_Compute") != nullptr) maxCompute[k] += v;
                                else if (wcsstr(name, L"engtype_3D") != nullptr) max3d[k] += v;
                                else if (wcsstr(name, L"engtype_Copy") != nullptr) maxCopy[k] += v;
                                break;
                            }
                        }
                    }
                    for (size_t k = 0; k < n; ++k) {
                        snap.gpus[k].loadPct = anyMatched[k]
                            ? std::clamp(std::max({max3d[k], maxCompute[k], maxCopy[k]}), 0.0, 100.0)
                            : 0.0;
                        if (k < lastGpuLoadPct.size()) lastGpuLoadPct[k] = snap.gpus[k].loadPct;
                    }
                    engineSampled = true;
                }
                if (engineSampled) {
                    consecutiveEngineMisses = 0;
                } else {
                    ++consecutiveEngineMisses;
                    if (consecutiveEngineMisses <= 3) {
                        for (size_t k = 0; k < monitored.size() && k < lastGpuLoadPct.size(); ++k) {
                            snap.gpus[k].loadPct = lastGpuLoadPct[k];
                        }
                    } else {
                        for (auto& prev : lastGpuLoadPct) prev.reset();
                    }
                }
            }
            if (hGpuDedicatedMem && !monitored.empty()) {
                DWORD itemCount = 0;
                if (auto* items = readPdhArray(hGpuDedicatedMem, PDH_FMT_LARGE, itemCount)) {
                    const size_t n = monitored.size();
                    std::vector<uint64_t> adapterDedicated(n, 0);
                    std::vector<bool> matched(n, false);
                    for (DWORD i = 0; i < itemCount; ++i) {
                        const wchar_t* name = items[i].szName;
                        if (!name || items[i].FmtValue.CStatus != ERROR_SUCCESS) continue;
                        const wchar_t* p = wcsstr(name, L"luid_");
                        if (!p || items[i].FmtValue.largeValue < 0) continue;
                        for (size_t k = 0; k < n; ++k) {
                            if (!monitored[k].luidWide.empty() &&
                                _wcsnicmp(p, monitored[k].luidWide.c_str(), monitored[k].luidWide.size()) == 0) {
                                adapterDedicated[k] += static_cast<uint64_t>(items[i].FmtValue.largeValue);
                                matched[k] = true;
                                break;
                            }
                        }
                    }
                    for (size_t k = 0; k < n; ++k) {
                        if (matched[k] && adapterDedicated[k] > snap.gpus[k].vramUsedBytes) {
                            snap.gpus[k].vramUsedBytes = adapterDedicated[k];
                        }
                    }
                }
            }
            if (emitRateCounters && hDiskRead) {
                PDH_FMT_COUNTERVALUE val{};
                if (pGetVal(hDiskRead, PDH_FMT_DOUBLE, nullptr, &val) == ERROR_SUCCESS &&
                    val.CStatus == ERROR_SUCCESS && std::isfinite(val.doubleValue)) {
                    snap.diskReadMbS = std::max(0.0, val.doubleValue / (1024.0 * 1024.0));
                }
            }
            if (emitRateCounters && hDiskWrite) {
                PDH_FMT_COUNTERVALUE val{};
                if (pGetVal(hDiskWrite, PDH_FMT_DOUBLE, nullptr, &val) == ERROR_SUCCESS &&
                    val.CStatus == ERROR_SUCCESS && std::isfinite(val.doubleValue)) {
                    snap.diskWriteMbS = std::max(0.0, val.doubleValue / (1024.0 * 1024.0));
                }
            }
        }

        // Aggregate scalar fields from monitored GPUs (exact parity for 1 GPU)
        if (snap.gpus.size() == 1) {
            const auto& g = snap.gpus[0];
            snap.gpuName = g.name;
            snap.gpuLoadPct = g.loadPct;
            snap.vramUsedBytes = g.vramUsedBytes;
            snap.vramBudgetBytes = g.vramBudgetBytes;
            snap.vramTotalBytes = g.vramTotalBytes;
        } else if (snap.gpus.size() > 1) {
            bool allSame = true;
            double loadSum = 0.0;
            size_t loadCount = 0;
            for (const auto& g : snap.gpus) {
                if (g.name != snap.gpus[0].name) allSame = false;
                snap.vramUsedBytes += g.vramUsedBytes;
                snap.vramBudgetBytes += g.vramBudgetBytes;
                snap.vramTotalBytes += g.vramTotalBytes;
                if (g.loadPct) {
                    loadSum += *g.loadPct;
                    ++loadCount;
                }
            }
            snap.gpuName = allSame
                ? (std::to_string(snap.gpus.size()) + "x " + snap.gpus[0].name)
                : (snap.gpus[0].name + " (+" + std::to_string(snap.gpus.size() - 1) + ")");
            if (loadCount > 0) {
                snap.gpuLoadPct = std::clamp(loadSum / static_cast<double>(loadCount), 0.0, 100.0);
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

void SystemTelemetrySampler::ResetBaselines() {
    if (impl_) impl_->ResetBaselines();
}

int QueryHostPhysicalCoreCount() { return QueryPhysicalCoreCount(); }

void PrewarmSystemTelemetry() noexcept {}

} // namespace aila::server
#else // Linux

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <thread>
#include <utility>
#include <vector>

#include <dirent.h>
#include <dlfcn.h>
#include <sys/stat.h>

namespace aila::server {
namespace {

namespace fs = std::filesystem;
using SteadyClock = std::chrono::steady_clock;

std::string ReadFirstLine(const fs::path& path) {
    std::ifstream in(path);
    std::string line;
    std::getline(in, line);
    return line;
}

int QueryPhysicalCoreCount() {
    std::set<std::pair<std::string, std::string>> cores;
    std::error_code error;
    for (const auto& entry : fs::directory_iterator("/sys/devices/system/cpu", error)) {
        const std::string name = entry.path().filename().string();
        if (name.size() < 4 || name.compare(0, 3, "cpu") != 0 ||
            name.find_first_not_of("0123456789", 3) != std::string::npos) continue;
        const auto topology = entry.path() / "topology";
        const std::string package = ReadFirstLine(topology / "physical_package_id");
        const std::string core = ReadFirstLine(topology / "core_id");
        if (!core.empty()) cores.emplace(package, core);
    }
    if (!cores.empty()) return static_cast<int>(cores.size());
    return static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
}

// ---- Level Zero sysman (VRAM), dynamically loaded so the server links no GPU runtime.
using ZeResult = uint32_t;
using ZesHandle = void*;
constexpr uint32_t kZesStructurePciProperties = 0x2;
constexpr uint32_t kZesStructureMemProperties = 0xb;
constexpr uint32_t kZesStructureMemState = 0x1e;
constexpr uint32_t kZesMemLocationDevice = 1;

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

// Load libze_loader.so.1 and run zesInit(0) once per process.
// Keep the loader resident: unloading a Sysman driver at exit is not reliably
// supported, and running zesInit(0) once via PrewarmSystemTelemetry() while
// single-threaded avoids a known intel-compute-runtime double-close race on
// transient DRM render descriptors during concurrent server startup.
void* AcquireLinuxLevelZeroSysman() noexcept {
    static void* const module = []() -> void* {
        void* handle = dlopen("libze_loader.so.1", RTLD_NOW | RTLD_LOCAL);
        if (!handle) return nullptr;
        const auto init = reinterpret_cast<FnZesInit>(dlsym(handle, "zesInit"));
        if (!init || init(0) != 0) return nullptr;
        return handle;
    }();
    return module;
}

struct GpuCandidate {
    std::string pciAddress; // dddd:bb:dd.f
    std::vector<ZesHandle> deviceMemory;
    uint64_t totalBytes = 0;
};

std::string LookupPciName(const std::string& pciAddress) {
    const fs::path device = fs::path("/sys/bus/pci/devices") / pciAddress;
    std::string vendor = ReadFirstLine(device / "vendor");
    std::string product = ReadFirstLine(device / "device");
    if (vendor.rfind("0x", 0) == 0) vendor.erase(0, 2);
    if (product.rfind("0x", 0) == 0) product.erase(0, 2);
    std::string vendorName;
    for (const char* database : {"/usr/share/hwdata/pci.ids", "/usr/share/misc/pci.ids", "/usr/share/pci.ids"}) {
        std::ifstream in(database);
        if (!in) continue;
        std::string line;
        bool inVendor = false;
        while (std::getline(in, line)) {
            if (line.empty() || line[0] == '#') continue;
            if (line[0] != '\t') {
                if (inVendor) break;
                if (line.compare(0, vendor.size(), vendor) == 0 && line.size() > vendor.size() + 2) {
                    inVendor = true;
                    vendorName = line.substr(vendor.size() + 2);
                }
                continue;
            }
            if (inVendor && line.size() > 1 && line[1] != '\t' &&
                line.compare(1, product.size(), product) == 0 && line.size() > product.size() + 3) {
                std::string name = line.substr(product.size() + 3);
                if (vendorName.rfind("Intel", 0) == 0) return "Intel " + name;
                return vendorName.empty() ? name : vendorName + " " + name;
            }
        }
        break;
    }
    return vendor.empty() ? std::string{} : "PCI " + vendor + ":" + product;
}

DrmFdProbeOps MakeProcDrmFdProbeOps() {
    DrmFdProbeOps ops;
    ops.enumerateProcFds = [](const DrmFdProbeOps::EnumerateCallback& cb) -> bool {
        DIR* proc = opendir("/proc");
        if (!proc) return false;
        while (const dirent* process = readdir(proc)) {
            const char* pid = process->d_name;
            if (*pid < '0' || *pid > '9') continue;
            const std::string fdDir = std::string("/proc/") + pid + "/fd";
            DIR* fds = opendir(fdDir.c_str());
            if (!fds) continue;
            while (const dirent* fd = readdir(fds)) {
                if (fd->d_name[0] < '0' || fd->d_name[0] > '9') continue;
                // Non-DRM fdinfo (notably fanotify) can expand to many MiB per
                // sample. Follow the proc link without opening the device.
                struct stat st{};
                if (fstatat(dirfd(fds), fd->d_name, &st, 0) != 0) continue;
                cb(pid, fd->d_name, st);
            }
            closedir(fds);
        }
        closedir(proc);
        return true;
    };
    ops.statFd = [](std::string_view pid, std::string_view fd, struct stat& st) -> bool {
        std::string path;
        path.reserve(10 + pid.size() + fd.size());
        path.append("/proc/");
        path.append(pid);
        path.append("/fd/");
        path.append(fd);
        return ::stat(path.c_str(), &st) == 0;
    };
    ops.readFdinfo = [](std::string_view pid, std::string_view fd, DrmFdinfoSample& sample) -> bool {
        std::string path;
        path.reserve(14 + pid.size() + fd.size());
        path.append("/proc/");
        path.append(pid);
        path.append("/fdinfo/");
        path.append(fd);
        std::ifstream in(path);
        if (!in) return false;
        std::string line;
        while (std::getline(in, line)) {
            ParseDrmFdinfoLine(line, sample);
        }
        return true;
    };
    return ops;
}

} // namespace

struct SystemTelemetrySampler::Impl {
    // CPU
    uint64_t prevBusy = 0;
    uint64_t prevTotal = 0;
    bool hasCpuPrev = false;
    int physicalCores = 0;
    int logicalCores = 0;

    // Disk
    uint64_t prevSectorsRead = 0;
    uint64_t prevSectorsWritten = 0;
    SteadyClock::time_point prevDiskTime{};
    bool hasDiskPrev = false;

    // GPU
    void* zeModule = nullptr;
    FnZesMemoryGetState memoryGetState = nullptr;
    std::vector<ZesHandle> gpuMemory;
    std::string gpuPci;
    std::string gpuName;
    uint64_t vramTotalBytes = 0;
    // Per DRM client (client-id or pid:fd) and engine class: last fdinfo counters.
    DrmClientEngineMap prevEngines;
    SteadyClock::time_point prevEngineTime{};
    bool hasEnginePrev = false;
    DrmFdinfoCache drmCache_{MakeProcDrmFdProbeOps()};

    Impl() {
        physicalCores = QueryPhysicalCoreCount();
        logicalCores = static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
        uint64_t busy = 0, total = 0;
        if (ReadCpu(busy, total)) {
            prevBusy = busy;
            prevTotal = total;
            hasCpuPrev = true;
        }
        if (ReadDisk(prevSectorsRead, prevSectorsWritten)) {
            prevDiskTime = SteadyClock::now();
            hasDiskPrev = true;
        }
        InitGpu();
        DrmClientEngineMap engines;
        if (!gpuPci.empty() && ReadEngines(engines)) {
            prevEngines = std::move(engines);
            prevEngineTime = SteadyClock::now();
            hasEnginePrev = true;
        }
    }

    ~Impl() {
        // Keep the Level Zero loader resident: unloading a sysman driver at
        // exit is not reliably supported, and the process is ending anyway.
    }

    static bool ReadCpu(uint64_t& busy, uint64_t& total) {
        std::ifstream in("/proc/stat");
        std::string label;
        if (!(in >> label) || label != "cpu") return false;
        uint64_t values[8] = {};
        for (auto& value : values) {
            if (!(in >> value)) return false;
        }
        // user nice system idle iowait irq softirq steal
        total = 0;
        for (const auto value : values) total += value;
        const uint64_t idle = values[3] + values[4];
        busy = total >= idle ? total - idle : 0;
        return true;
    }

    static bool ReadDisk(uint64_t& sectorsRead, uint64_t& sectorsWritten) {
        // Whole block devices only (partitions would double count); skip
        // virtual and stacked devices whose I/O is already counted below them.
        std::set<std::string> disks;
        std::error_code error;
        for (const auto& entry : fs::directory_iterator("/sys/block", error)) {
            const std::string name = entry.path().filename().string();
            if (name.rfind("loop", 0) == 0 || name.rfind("ram", 0) == 0 || name.rfind("zram", 0) == 0 ||
                name.rfind("dm-", 0) == 0 || name.rfind("md", 0) == 0 || name.rfind("sr", 0) == 0) continue;
            disks.insert(name);
        }
        std::ifstream in("/proc/diskstats");
        if (!in || disks.empty()) return false;
        sectorsRead = sectorsWritten = 0;
        std::string line;
        while (std::getline(in, line)) {
            std::istringstream fields(line);
            unsigned major = 0, minor = 0;
            std::string name;
            uint64_t readsDone = 0, readsMerged = 0, readSectors = 0, readMs = 0;
            uint64_t writesDone = 0, writesMerged = 0, writeSectors = 0;
            if (!(fields >> major >> minor >> name >> readsDone >> readsMerged >> readSectors >> readMs >>
                  writesDone >> writesMerged >> writeSectors)) continue;
            if (disks.count(name) == 0) continue;
            sectorsRead += readSectors;
            sectorsWritten += writeSectors;
        }
        return true;
    }

    void InitGpu() {
        zeModule = AcquireLinuxLevelZeroSysman();
        if (!zeModule) return;
        const auto driverGet = reinterpret_cast<FnZesDriverGet>(dlsym(zeModule, "zesDriverGet"));
        const auto deviceGet = reinterpret_cast<FnZesDeviceGet>(dlsym(zeModule, "zesDeviceGet"));
        const auto pciGet = reinterpret_cast<FnZesDevicePciGetProperties>(dlsym(zeModule, "zesDevicePciGetProperties"));
        const auto memoryEnum = reinterpret_cast<FnZesDeviceEnumMemoryModules>(dlsym(zeModule, "zesDeviceEnumMemoryModules"));
        const auto memoryProperties = reinterpret_cast<FnZesMemoryGetProperties>(dlsym(zeModule, "zesMemoryGetProperties"));
        memoryGetState = reinterpret_cast<FnZesMemoryGetState>(dlsym(zeModule, "zesMemoryGetState"));
        if (!driverGet || !deviceGet || !pciGet || !memoryEnum || !memoryProperties || !memoryGetState) return;

        uint32_t driverCount = 0;
        if (driverGet(&driverCount, nullptr) != 0 || driverCount == 0) return;
        std::vector<ZesHandle> drivers(driverCount);
        if (driverGet(&driverCount, drivers.data()) != 0) return;

        // Sysman enumerates devices in the same order as Level Zero core,
        // so ONEAPI_DEVICE_SELECTOR=level_zero:N names candidate N.
        std::vector<GpuCandidate> candidates;
        for (const auto driver : drivers) {
            uint32_t deviceCount = 0;
            if (deviceGet(driver, &deviceCount, nullptr) != 0 || deviceCount == 0) continue;
            std::vector<ZesHandle> devices(deviceCount);
            if (deviceGet(driver, &deviceCount, devices.data()) != 0) continue;
            for (const auto device : devices) {
                GpuCandidate candidate;
                ZesPciProperties pci{};
                pci.stype = kZesStructurePciProperties;
                if (pciGet(device, &pci) == 0) {
                    char address[32];
                    std::snprintf(address, sizeof(address), "%04x:%02x:%02x.%x",
                                  pci.domain, pci.bus, pci.device, pci.function);
                    candidate.pciAddress = address;
                }
                uint32_t moduleCount = 0;
                if (memoryEnum(device, &moduleCount, nullptr) == 0 && moduleCount > 0) {
                    std::vector<ZesHandle> modules(moduleCount);
                    if (memoryEnum(device, &moduleCount, modules.data()) == 0) {
                        for (const auto module : modules) {
                            ZesMemProperties properties{};
                            properties.stype = kZesStructureMemProperties;
                            if (memoryProperties(module, &properties) == 0 &&
                                properties.location != kZesMemLocationDevice) continue;
                            ZesMemState state{};
                            state.stype = kZesStructureMemState;
                            if (memoryGetState(module, &state) != 0) continue;
                            candidate.deviceMemory.push_back(module);
                            candidate.totalBytes += state.size;
                        }
                    }
                }
                candidates.push_back(std::move(candidate));
            }
        }
        if (candidates.empty()) return;

        const GpuCandidate* selected = nullptr;
        if (const char* pci = std::getenv("AILA_TELEMETRY_GPU_PCI")) {
            for (const auto& candidate : candidates)
                if (candidate.pciAddress == pci) selected = &candidate;
        }
        if (!selected) {
            if (const char* selector = std::getenv("ONEAPI_DEVICE_SELECTOR")) {
                const std::string value(selector);
                const std::string prefix = "level_zero:";
                if (value.rfind(prefix, 0) == 0 &&
                    value.find_first_not_of("0123456789", prefix.size()) == std::string::npos &&
                    value.size() > prefix.size()) {
                    const size_t index = std::strtoul(value.c_str() + prefix.size(), nullptr, 10);
                    if (index < candidates.size()) selected = &candidates[index];
                }
            }
        }
        if (!selected) {
            for (const auto& candidate : candidates)
                if (!selected || candidate.totalBytes > selected->totalBytes) selected = &candidate;
        }
        gpuPci = selected->pciAddress;
        gpuMemory = selected->deviceMemory;
        vramTotalBytes = selected->totalBytes;
        gpuName = LookupPciName(gpuPci);
        if (gpuName.empty()) gpuName = "GPU " + gpuPci;
    }

    // Sum DRM fdinfo engine counters for every readable client of the
    // selected GPU. Processes of other users are not visible without
    // privileges, so the load covers this user's GPU clients.
    bool ReadEngines(DrmClientEngineMap& engines) {
        return drmCache_.Sample(gpuPci, SteadyClock::now(), engines);
    }

    void ResetBaselines() {
        hasCpuPrev = false;
        prevBusy = 0;
        prevTotal = 0;
        hasDiskPrev = false;
        prevSectorsRead = 0;
        prevSectorsWritten = 0;
        prevDiskTime = {};
        hasEnginePrev = false;
        prevEngines.clear();
        prevEngineTime = {};
    }

    HardwareSnapshot Sample() {
        HardwareSnapshot snap;
        snap.gpuName = gpuName;
        snap.vramTotalBytes = vramTotalBytes;
        snap.cpuPhysicalCores = physicalCores;
        snap.cpuLogicalCores = logicalCores;

        uint64_t busy = 0, total = 0;
        if (ReadCpu(busy, total)) {
            if (hasCpuPrev && total > prevTotal) {
                const uint64_t dTotal = total - prevTotal;
                const uint64_t dBusy = busy >= prevBusy ? busy - prevBusy : 0;
                snap.cpuPct = std::clamp(100.0 * static_cast<double>(dBusy) / static_cast<double>(dTotal), 0.0, 100.0);
            }
            prevBusy = busy;
            prevTotal = total;
            hasCpuPrev = true;
        }

        {
            std::ifstream in("/proc/meminfo");
            std::string key, unit;
            uint64_t value = 0;
            uint64_t memTotal = 0, memAvailable = 0;
            while (in >> key >> value) {
                std::getline(in, unit);
                if (key == "MemTotal:") memTotal = value * 1024;
                else if (key == "MemAvailable:") memAvailable = value * 1024;
            }
            snap.ramTotalBytes = memTotal;
            snap.ramAvailBytes = memAvailable;
            snap.ramUsedBytes = memTotal >= memAvailable ? memTotal - memAvailable : 0;
        }

        if (memoryGetState && !gpuMemory.empty()) {
            uint64_t freeBytes = 0, sizeBytes = 0;
            bool any = false;
            for (const auto module : gpuMemory) {
                ZesMemState state{};
                state.stype = kZesStructureMemState;
                if (memoryGetState(module, &state) != 0) continue;
                freeBytes += state.free;
                sizeBytes += state.size;
                any = true;
            }
            if (any) {
                snap.vramUsedBytes = sizeBytes >= freeBytes ? sizeBytes - freeBytes : 0;
                snap.vramBudgetBytes = sizeBytes;
                if (snap.vramTotalBytes == 0) snap.vramTotalBytes = sizeBytes;
            }
        }

        if (!gpuPci.empty()) {
            DrmClientEngineMap engines;
            if (ReadEngines(engines)) {
                const auto now = SteadyClock::now();
                if (hasEnginePrev) {
                    const auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(now - prevEngineTime).count();
                    const uint64_t elapsedNs = elapsed > 0 ? static_cast<uint64_t>(elapsed) : 0ULL;
                    snap.gpuLoadPct = ComputeDrmEngineLoadPct(prevEngines, engines, elapsedNs);
                }
                prevEngines = std::move(engines);
                prevEngineTime = now;
                hasEnginePrev = true;
            }
        }

        uint64_t sectorsRead = 0, sectorsWritten = 0;
        if (ReadDisk(sectorsRead, sectorsWritten)) {
            const auto now = SteadyClock::now();
            if (hasDiskPrev) {
                const double seconds = std::chrono::duration<double>(now - prevDiskTime).count();
                if (seconds > 0.05) {
                    constexpr double kSectorBytes = 512.0;
                    const double mib = 1024.0 * 1024.0;
                    snap.diskReadMbS = std::max(0.0, static_cast<double>(sectorsRead - std::min(sectorsRead, prevSectorsRead)) * kSectorBytes / mib / seconds);
                    snap.diskWriteMbS = std::max(0.0, static_cast<double>(sectorsWritten - std::min(sectorsWritten, prevSectorsWritten)) * kSectorBytes / mib / seconds);
                }
            }
            prevSectorsRead = sectorsRead;
            prevSectorsWritten = sectorsWritten;
            prevDiskTime = now;
            hasDiskPrev = true;
        }
        if (!snap.gpuName.empty() || snap.vramTotalBytes > 0) {
            GpuDeviceSnapshot g;
            g.index = 0;
            g.name = snap.gpuName;
            g.luidText = gpuPci;
            g.loadPct = snap.gpuLoadPct;
            g.vramUsedBytes = snap.vramUsedBytes;
            g.vramBudgetBytes = snap.vramBudgetBytes;
            g.vramTotalBytes = snap.vramTotalBytes;
            snap.gpus.push_back(std::move(g));
        }
        return snap;
    }
};

SystemTelemetrySampler::SystemTelemetrySampler() : impl_(new Impl()) {}
SystemTelemetrySampler::~SystemTelemetrySampler() { delete impl_; }

HardwareSnapshot SystemTelemetrySampler::Sample() {
    return impl_ ? impl_->Sample() : HardwareSnapshot{};
}

void SystemTelemetrySampler::ResetBaselines() {
    if (impl_) impl_->ResetBaselines();
}

int QueryHostPhysicalCoreCount() { return QueryPhysicalCoreCount(); }

void PrewarmSystemTelemetry() noexcept {
    (void)AcquireLinuxLevelZeroSysman();
}

} // namespace aila::server

#endif // _WIN32
