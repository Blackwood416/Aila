#pragma once

#include "utils/EnvUtils.hpp"
#include "profile/Profiling.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>
#include <immintrin.h>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif defined(__linux__)
#include <filesystem>
#include <fstream>
#include <pthread.h>
#include <sched.h>
#include <system_error>
#include <unordered_set>
#endif

namespace ops::cpu {

namespace detail {

struct CpuTopologyEntry {
    int logical_cpu = 0;
    int package_id = 0;
    int core_id = 0;
    int core_tier = 1; // 2 = P-core, 1 = E-core / default, 0 = LPE-core
    uint64_t capacity = 0;
    uint64_t max_freq_khz = 0;
    int die_id = 0;
    int core_group_id = -1; // >=0: lowest logical CPU from core_cpus_list / thread_siblings_list
};

struct PhysicalCoreLayout {
    std::vector<int> core_ids;
    int performance_core_count = 0;
};

inline std::vector<int> ParseCpuList(const std::string& text) {
    std::vector<int> cpus;
    auto parse_nonneg = [](const std::string& s, int& out) -> bool {
        if (s.empty()) return false;
        int val = 0;
        for (unsigned char c : s) {
            if (!std::isdigit(c)) return false;
            if (val > 1000000) return false;
            val = val * 10 + (c - '0');
        }
        out = val;
        return true;
    };
    size_t pos = 0;
    while (pos <= text.size()) {
        const size_t comma = text.find(',', pos);
        const size_t end_pos = (comma == std::string::npos) ? text.size() : comma;
        size_t first = pos;
        while (first < end_pos && std::isspace(static_cast<unsigned char>(text[first]))) ++first;
        size_t last = end_pos;
        while (last > first && std::isspace(static_cast<unsigned char>(text[last - 1]))) --last;
        if (first < last) {
            const std::string token = text.substr(first, last - first);
            const auto dash = token.find('-');
            if (dash == std::string::npos) {
                int cpu = 0;
                if (parse_nonneg(token, cpu)) cpus.push_back(cpu);
            } else {
                int start = 0;
                int end = 0;
                if (parse_nonneg(token.substr(0, dash), start) &&
                    parse_nonneg(token.substr(dash + 1), end) &&
                    start <= end && (end - start) <= 65536) {
                    for (int cpu = start; cpu <= end; ++cpu) {
                        cpus.push_back(cpu);
                    }
                }
            }
        }
        if (comma == std::string::npos) break;
        pos = comma + 1;
    }
    return cpus;
}

inline PhysicalCoreLayout BuildPhysicalCoreOrder(const std::vector<CpuTopologyEntry>& entries) {
    PhysicalCoreLayout layout;
    if (entries.empty()) return layout;

    struct AggregatedCore {
        int logical_cpu = 0;
        int core_tier = 1;
        uint64_t capacity = 0;
        uint64_t max_freq_khz = 0;
    };

    std::map<std::tuple<int, int, int, int>, AggregatedCore> unique_cores;
    for (const auto& entry : entries) {
        const auto key = (entry.core_group_id >= 0)
            ? std::make_tuple(0, 0, 0, entry.core_group_id)
            : std::make_tuple(1, entry.package_id, entry.die_id, entry.core_id);
        auto it = unique_cores.find(key);
        if (it == unique_cores.end()) {
            unique_cores.emplace(key, AggregatedCore{
                entry.logical_cpu, entry.core_tier, entry.capacity, entry.max_freq_khz});
        } else {
            it->second.logical_cpu = (std::min)(it->second.logical_cpu, entry.logical_cpu);
            it->second.core_tier = (std::max)(it->second.core_tier, entry.core_tier);
            it->second.capacity = (std::max)(it->second.capacity, entry.capacity);
            it->second.max_freq_khz = (std::max)(it->second.max_freq_khz, entry.max_freq_khz);
        }
    }

    std::vector<AggregatedCore> sorted;
    sorted.reserve(unique_cores.size());
    int min_tier = unique_cores.begin()->second.core_tier;
    int max_tier = min_tier;
    uint64_t min_cap = unique_cores.begin()->second.capacity;
    uint64_t max_cap = min_cap;
    uint64_t min_freq = unique_cores.begin()->second.max_freq_khz;
    uint64_t max_freq = min_freq;
    bool all_have_freq = true;
    for (const auto& kv : unique_cores) {
        const auto& c = kv.second;
        sorted.push_back(c);
        min_tier = (std::min)(min_tier, c.core_tier);
        max_tier = (std::max)(max_tier, c.core_tier);
        min_cap = (std::min)(min_cap, c.capacity);
        max_cap = (std::max)(max_cap, c.capacity);
        if (c.max_freq_khz == 0) {
            all_have_freq = false;
        } else {
            min_freq = (min_freq == 0) ? c.max_freq_khz : (std::min)(min_freq, c.max_freq_khz);
            max_freq = (std::max)(max_freq, c.max_freq_khz);
        }
    }

    std::sort(sorted.begin(), sorted.end(), [](const AggregatedCore& a, const AggregatedCore& b) {
        if (a.core_tier != b.core_tier) return a.core_tier > b.core_tier;
        if (a.capacity != b.capacity) return a.capacity > b.capacity;
        if (a.max_freq_khz != b.max_freq_khz) return a.max_freq_khz > b.max_freq_khz;
        return a.logical_cpu < b.logical_cpu;
    });

    layout.core_ids.reserve(sorted.size());
    for (const auto& c : sorted) {
        layout.core_ids.push_back(c.logical_cpu);
    }

    if (max_tier > min_tier) {
        int p_count = 0;
        for (const auto& c : sorted) {
            if (c.core_tier == max_tier) ++p_count;
        }
        layout.performance_core_count = p_count;
    } else if (max_cap > min_cap) {
        int p_count = 0;
        for (const auto& c : sorted) {
            if (c.capacity == max_cap) ++p_count;
        }
        layout.performance_core_count = p_count;
    } else if (all_have_freq && min_freq > 0 && max_freq * 100ULL >= min_freq * 115ULL) {
        int p_count = 0;
        for (const auto& c : sorted) {
            if (c.max_freq_khz * 100ULL >= max_freq * 90ULL) ++p_count;
        }
        layout.performance_core_count = p_count;
    } else {
        layout.performance_core_count = static_cast<int>(sorted.size());
    }
    return layout;
}

} // namespace detail

inline const detail::PhysicalCoreLayout& PhysicalCoreLayoutInfo() {
    static const detail::PhysicalCoreLayout layout = [] {
        detail::PhysicalCoreLayout result;
#ifdef _WIN32
        DWORD length = 0;
        GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &length);
        if (length != 0) {
            std::vector<char> buffer(length);
            if (GetLogicalProcessorInformationEx(RelationProcessorCore,
                    reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buffer.data()), &length)) {
                for (DWORD offset = 0; offset < length;) {
                    const auto* entry = reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(
                        buffer.data() + offset);
                    if (entry->Size == 0) break;
                    if (entry->Relationship == RelationProcessorCore && entry->Processor.GroupCount > 0) {
                        const GROUP_AFFINITY& group = entry->Processor.GroupMask[0];
                        for (int bit = 0; bit < 64; ++bit)
                            if (group.Mask & (KAFFINITY(1) << bit)) {
                                result.core_ids.push_back(int(group.Group) * 64 + bit);
                                break;
                            }
                    }
                    offset += entry->Size;
                }
            }
        }
        if (result.core_ids.empty())
            for (WORD group = 0; group < GetActiveProcessorGroupCount(); ++group) {
                const DWORD count = GetActiveProcessorCount(group);
                for (DWORD index = 0; index < count && index < 64; ++index)
                    result.core_ids.push_back(int(group) * 64 + int(index));
            }
        result.performance_core_count = static_cast<int>(result.core_ids.size());
#elif defined(__linux__)
        auto read_sysfs_string = [](const std::string& path, std::string& out) -> bool {
            std::ifstream in(path);
            if (!in) return false;
            std::getline(in, out);
            return !out.empty();
        };
        auto read_sysfs_u64 = [&](const std::string& path, uint64_t fallback) -> uint64_t {
            std::string line;
            if (!read_sysfs_string(path, line)) return fallback;
            try {
                size_t idx = 0;
                const unsigned long long val = std::stoull(line, &idx, 10);
                return idx > 0 ? static_cast<uint64_t>(val) : fallback;
            } catch (...) {
                return fallback;
            }
        };
        auto read_sysfs_int = [&](const std::string& path, int fallback) -> int {
            std::string line;
            if (!read_sysfs_string(path, line)) return fallback;
            try {
                size_t idx = 0;
                const int val = std::stoi(line, &idx, 10);
                return idx > 0 ? val : fallback;
            } catch (...) {
                return fallback;
            }
        };
        auto read_cpu_set = [&](const char* path) -> std::unordered_set<int> {
            std::unordered_set<int> cpus;
            std::string line;
            if (read_sysfs_string(path, line)) {
                for (int cpu : detail::ParseCpuList(line)) cpus.insert(cpu);
            }
            return cpus;
        };

        cpu_set_t allowed{};
        CPU_ZERO(&allowed);
        const bool has_allowed = (sched_getaffinity(0, sizeof(allowed), &allowed) == 0);

        const auto p_set = read_cpu_set("/sys/devices/cpu_core/cpus");
        const auto e_set = read_cpu_set("/sys/devices/cpu_atom/cpus");
        const auto lpe_set = read_cpu_set("/sys/devices/cpu_lowpower/cpus");
        const bool has_hybrid_pmu = !p_set.empty() && (!e_set.empty() || !lpe_set.empty());

        std::vector<detail::CpuTopologyEntry> entries;
        std::error_code dir_ec;
        for (const auto& dir_entry : std::filesystem::directory_iterator("/sys/devices/system/cpu", dir_ec)) {
            const std::string name_str = dir_entry.path().filename().string();
            const char* name = name_str.c_str();
            if (name_str.size() < 4 || name[0] != 'c' || name[1] != 'p' || name[2] != 'u') {
                continue;
            }
            bool all_digits = true;
            for (size_t idx = 3; idx < name_str.size(); ++idx) {
                if (!std::isdigit(static_cast<unsigned char>(name_str[idx]))) {
                    all_digits = false;
                    break;
                }
            }
            if (!all_digits) continue;
            const int cpu = std::atoi(name + 3);
            if (cpu < 0) continue;
            if (has_allowed && cpu < CPU_SETSIZE && !CPU_ISSET(cpu, &allowed)) continue;

            const std::string cpu_dir = "/sys/devices/system/cpu/" + name_str;
            if (read_sysfs_int(cpu_dir + "/online", 1) == 0) continue;

            detail::CpuTopologyEntry e;
            e.logical_cpu = cpu;
            e.package_id = read_sysfs_int(cpu_dir + "/topology/physical_package_id", 0);
            e.core_id = read_sysfs_int(cpu_dir + "/topology/core_id", cpu);
            e.die_id = read_sysfs_int(cpu_dir + "/topology/die_id", 0);
            {
                std::string sib_line;
                if (read_sysfs_string(cpu_dir + "/topology/core_cpus_list", sib_line) ||
                    read_sysfs_string(cpu_dir + "/topology/thread_siblings_list", sib_line)) {
                    const auto sibs = detail::ParseCpuList(sib_line);
                    if (!sibs.empty()) {
                        e.core_group_id = *std::min_element(sibs.begin(), sibs.end());
                    }
                }
            }
            e.capacity = read_sysfs_u64(cpu_dir + "/cpu_capacity", 0);
            e.max_freq_khz = read_sysfs_u64(cpu_dir + "/cpufreq/cpuinfo_max_freq", 0);
            if (has_hybrid_pmu) {
                if (p_set.count(cpu)) e.core_tier = 2;
                else if (e_set.count(cpu)) e.core_tier = 1;
                else e.core_tier = 0;
            } else {
                e.core_tier = 1;
            }
            entries.push_back(e);
        }

        result = detail::BuildPhysicalCoreOrder(entries);
        if (result.core_ids.empty()) {
            const unsigned n = std::max(1u, std::thread::hardware_concurrency());
            for (unsigned index = 0; index < n; ++index) {
                const int cpu = static_cast<int>(index);
                if (!has_allowed || (cpu < CPU_SETSIZE && CPU_ISSET(cpu, &allowed))) {
                    result.core_ids.push_back(cpu);
                }
            }
            result.performance_core_count = static_cast<int>(result.core_ids.size());
        }
#else
        for (unsigned index = 0; index < std::thread::hardware_concurrency(); ++index)
            result.core_ids.push_back(int(index));
        result.performance_core_count = static_cast<int>(result.core_ids.size());
#endif
        return result;
    }();
    return layout;
}

inline const std::vector<int>& PhysicalCoreIds() {
    return PhysicalCoreLayoutInfo().core_ids;
}

inline int PhysicalCoreCount() { return int(PhysicalCoreIds().size()); }

inline int PerformanceCoreCount() { return PhysicalCoreLayoutInfo().performance_core_count; }

struct CpuCorePartition {
    int base = 0;
    int count = 0;
    int end = 0;
    int total = 0;
    bool partitioned = false;
    int reserved_coordinator_cores = 0;
};

namespace detail {

inline CpuCorePartition ResolveCpuCorePartition(int total, int requested_base, int requested_count) {
    CpuCorePartition plan;
    plan.total = std::max(0, total);
    if (plan.total <= 0) return plan;
    const int req_base = std::max(0, requested_base);
    const int req_count = std::max(0, requested_count);
    if (req_base == 0 && req_count == 0) return plan;
    const int base = std::min(req_base, plan.total);
    int count = req_count > 0 ? req_count : (plan.total - base);
    count = std::min(count, plan.total - base);
    if (base >= plan.total || count < 4) return plan;
    plan.base = base;
    plan.count = count;
    plan.end = base + count;
    plan.partitioned = true;
    return plan;
}

inline int ReservedCoordinatorCoresForPlan(const CpuCorePartition& plan) {
    if (!plan.partitioned) return 0;
    return (plan.reserved_coordinator_cores > 0)
        ? std::min(plan.reserved_coordinator_cores, std::max(1, plan.count - 1))
        : (plan.count >= 6 ? 2 : 1);
}

inline int CpuWorkerCoreForPlan(const CpuCorePartition& plan, int total) {
    if (plan.partitioned) return plan.base + ReservedCoordinatorCoresForPlan(plan);
    return total >= 4 ? 2 : -1;
}

inline int TilePoolWorkerCoreForPlan(const CpuCorePartition& plan, int worker_index,
                                     int first_core, int total) {
    if (worker_index < 0) return -1;
    if (plan.partitioned) {
        const int begin = CpuWorkerCoreForPlan(plan, total) + 1;
        const int span = plan.end - begin;
        if (span <= 0) return -1;
        return begin + (worker_index % span);
    }
    if (total < 6) return -1;
    const int begin = std::clamp(first_core, 2, total - 1);
    return begin + (worker_index % (total - begin));
}

inline int DefaultTilePoolThreadsForPlan(const CpuCorePartition& plan, int total) {
    if (plan.partitioned) {
        return std::clamp(plan.count - ReservedCoordinatorCoresForPlan(plan), 1, 8);
    }
    return std::clamp(total / 2, 1, 8);
}

inline CpuCorePartition ResolvePpStageCorePartitionRange(
    int stage_id, int stage_count, int avail_base, int avail_end, int total) {
    CpuCorePartition plan;
    if (stage_count <= 1 || stage_id < 0 || stage_id >= stage_count) return plan;
    const int safe_total = std::max(0, total);
    const int begin = std::clamp(avail_base, 0, safe_total);
    const int end = std::clamp(avail_end, begin, safe_total);
    const int avail_count = end - begin;
    if (avail_count < stage_count * 4) return plan;
    const int slice = avail_count / stage_count;
    plan.total = safe_total;
    plan.base = begin + stage_id * slice;
    plan.count = (stage_id + 1 == stage_count) ? (end - plan.base) : slice;
    plan.end = plan.base + plan.count;
    plan.partitioned = true;
    plan.reserved_coordinator_cores = 1;
    return plan;
}

} // namespace detail

inline CpuCorePartition CpuCorePartitionInfo() {
    static const CpuCorePartition plan = [] {
        const int total = PhysicalCoreCount();
        return detail::ResolveCpuCorePartition(
            total,
            aila::env::read_int_raw("AILA_Q4E_CPU_CORE_BASE", 0),
            aila::env::read_int_raw("AILA_Q4E_CPU_CORE_COUNT", 0));
    }();
    return plan;
}

inline CpuCorePartition ResolvePpStageCorePartition(int stage_id, int stage_count) {
    static const bool enabled = aila::env::read_flag("AILA_PP_CPU_PARTITION", true);
    const auto process = CpuCorePartitionInfo();
    if (!enabled || stage_count <= 1 || stage_id < 0 || stage_id >= stage_count) return process;
    const int total = PhysicalCoreCount();
    const int avail_base = process.partitioned ? process.base : 0;
    const int avail_end = process.partitioned ? process.end : total;
    const auto plan = detail::ResolvePpStageCorePartitionRange(
        stage_id, stage_count, avail_base, avail_end, total);
    return plan.partitioned ? plan : process;
}

inline int CpuWorkerCore() {
    return detail::CpuWorkerCoreForPlan(CpuCorePartitionInfo(), PhysicalCoreCount());
}

inline void PinCurrentThreadToCoreForPlan(int core_index, const CpuCorePartition& plan) {
    if (core_index < 0) return;
    if (plan.partitioned) {
        core_index = std::clamp(core_index, plan.base, plan.end - 1);
    }
#if defined(_WIN32)
    const auto& ids = PhysicalCoreIds();
    const int logical_cpu = (core_index < int(ids.size())) ? ids[size_t(core_index)] : core_index;
    GROUP_AFFINITY target{};
    target.Group = WORD(unsigned(logical_cpu) / 64u);
    target.Mask = KAFFINITY(1) << (unsigned(logical_cpu) & 63u);
    if (SetThreadGroupAffinity(GetCurrentThread(), &target, nullptr)) {
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
    }
#elif defined(__linux__)
    const auto& ids = PhysicalCoreIds();
    const int logical_cpu = (core_index < int(ids.size())) ? ids[size_t(core_index)] : core_index;
    if (logical_cpu >= 0 && logical_cpu < CPU_SETSIZE) {
        cpu_set_t mask;
        CPU_ZERO(&mask);
        CPU_SET(logical_cpu, &mask);
        (void)pthread_setaffinity_np(pthread_self(), sizeof(mask), &mask);
    }
#else
    (void)core_index;
    (void)plan;
#endif
}

inline void PinCurrentThreadToCore(int core_index) {
    PinCurrentThreadToCoreForPlan(core_index, CpuCorePartitionInfo());
}

inline int TilePoolWorkerCore(int worker_index, int first_core) {
    return detail::TilePoolWorkerCoreForPlan(
        CpuCorePartitionInfo(), worker_index, first_core, PhysicalCoreCount());
}

inline int DefaultTilePoolThreads() {
    return detail::DefaultTilePoolThreadsForPlan(CpuCorePartitionInfo(), PhysicalCoreCount());
}

// Single source for the worker count: the pool, the executor job width, and the
// coordinator's non-worker pinning must all agree on how many cores the pool
// owns, otherwise the host thread can be pinned onto a pool worker's core.
inline int ConfiguredTilePoolThreadsForPlan(const CpuCorePartition& plan) {
    static const int env_threads = aila::env::read_int_raw("AILA_Q4E_CPU_THREADS", 0);
    const int default_threads = detail::DefaultTilePoolThreadsForPlan(plan, PhysicalCoreCount());
    return std::clamp(env_threads > 0 ? env_threads : default_threads, 1, 18);
}

inline int ConfiguredTilePoolThreads() {
    return ConfiguredTilePoolThreadsForPlan(CpuCorePartitionInfo());
}

inline void PinCurrentThreadToNonWorkerCoresForPlan(
    const CpuCorePartition& partition, int reserved_begin = 2, int reserved_count = -1) {
#if defined(_WIN32)
    const auto& ids = PhysicalCoreIds();
    const int total = int(ids.size());
    if (partition.partitioned) {
        const int non_worker_end = detail::CpuWorkerCoreForPlan(partition, total);
        if (non_worker_end <= partition.base) return;
        GROUP_AFFINITY target{};
        target.Group = WORD(unsigned(ids[size_t(partition.base)]) / 64u);
        for (int i = partition.base; i < non_worker_end; ++i) {
            const int logical_cpu = ids[size_t(i)];
            if (WORD(unsigned(logical_cpu) / 64u) == target.Group) {
                target.Mask |= (KAFFINITY(1) << (unsigned(logical_cpu) & 63u));
            }
        }
        if (target.Mask != 0 && SetThreadGroupAffinity(GetCurrentThread(), &target, nullptr)) {
            SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
        }
        return;
    }
    if (total < 6) return;
    const int workers = reserved_count > 0 ? reserved_count : ConfiguredTilePoolThreadsForPlan(partition);
    const int end = std::clamp(reserved_begin + workers, reserved_begin, total);
    GROUP_AFFINITY target{};
    target.Group = WORD(unsigned(ids[0]) / 64u);
    for (int i = 0; i < total; ++i) {
        if (i >= reserved_begin && i < end) continue;
        const int logical_cpu = ids[size_t(i)];
        if (WORD(unsigned(logical_cpu) / 64u) == target.Group) {
            target.Mask |= (KAFFINITY(1) << (unsigned(logical_cpu) & 63u));
        }
    }
    if (target.Mask != 0 && SetThreadGroupAffinity(GetCurrentThread(), &target, nullptr)) {
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
    }
#elif defined(__linux__)
    const auto& ids = PhysicalCoreIds();
    const int total = int(ids.size());
    if (partition.partitioned) {
        const int non_worker_end = detail::CpuWorkerCoreForPlan(partition, total);
        if (non_worker_end <= partition.base) return;
        cpu_set_t mask;
        CPU_ZERO(&mask);
        int count = 0;
        for (int i = partition.base; i < non_worker_end; ++i) {
            const int logical_cpu = ids[size_t(i)];
            if (logical_cpu >= 0 && logical_cpu < CPU_SETSIZE) {
                CPU_SET(logical_cpu, &mask);
                ++count;
            }
        }
        if (count > 0) {
            (void)pthread_setaffinity_np(pthread_self(), sizeof(mask), &mask);
        }
        return;
    }
    if (total < 6) return;
    const int workers = reserved_count > 0 ? reserved_count : ConfiguredTilePoolThreadsForPlan(partition);
    const int end = std::clamp(reserved_begin + workers, reserved_begin, total);
    const int p_cores = PerformanceCoreCount();
    const bool hybrid = (p_cores > 0 && p_cores < total);
    int non_worker_p_cores = 0;
    if (hybrid) {
        for (int i = 0; i < p_cores; ++i) {
            if (i < reserved_begin || i >= end) ++non_worker_p_cores;
        }
    }
    const bool restrict_to_p_cores = hybrid && non_worker_p_cores >= 2;
    const int limit = restrict_to_p_cores ? p_cores : total;
    cpu_set_t mask;
    CPU_ZERO(&mask);
    int count = 0;
    for (int i = 0; i < limit; ++i) {
        if (i >= reserved_begin && i < end) continue;
        const int logical_cpu = ids[size_t(i)];
        if (logical_cpu >= 0 && logical_cpu < CPU_SETSIZE) {
            CPU_SET(logical_cpu, &mask);
            ++count;
        }
    }
    if (count > 0) {
        (void)pthread_setaffinity_np(pthread_self(), sizeof(mask), &mask);
    }
#else
    (void)partition;
    (void)reserved_begin;
    (void)reserved_count;
#endif
}

inline void PinCurrentThreadToNonWorkerCores(int reserved_begin = 2, int reserved_count = -1) {
    PinCurrentThreadToNonWorkerCoresForPlan(CpuCorePartitionInfo(), reserved_begin, reserved_count);
}

inline bool TilePoolPinningEnabled() {
    static const bool enabled = aila::env::read_flag("AILA_Q4E_CPU_POOL_PIN", true);
    return enabled;
}

inline void LogCpuCorePartitionOnce() {
    static std::once_flag once;
    std::call_once(once, [] {
        const auto plan = CpuCorePartitionInfo();
        const int total = PhysicalCoreCount();
        const int base = plan.partitioned ? plan.base : 0;
        const int end = plan.partitioned ? plan.end : total;
        AILA_LOG_INFO("[Q4E CpuPool] partition=[%d,%d)/%d worker_core=%d tile_threads=%d pin=%d",
                      base, end, total, CpuWorkerCore(), ConfiguredTilePoolThreads(),
                      TilePoolPinningEnabled() ? 1 : 0);
    });
}

inline int TilePoolSpinMicroseconds() {
    static const int spin_us = std::clamp(
        aila::env::read_int_raw("AILA_Q4E_CPU_POOL_SPIN_US", 500), 0, 100000);
    return spin_us;
}

// Session-owned synchronous tile executor. All workers are created before
// inference; the caller also claims work. A published callback and its stack
// scratch remain borrowed until every worker acknowledges the generation.
class CpuTilePool {
public:
    explicit CpuTilePool(int threads, int first_core = 3,
                         const CpuCorePartition* partition = nullptr) {
        if (threads < 1 || threads > 18) throw std::invalid_argument(
            "CPU tile pool requires 1..18 threads");
        const CpuCorePartition plan = partition ? *partition : CpuCorePartitionInfo();
        if (!(plan.partitioned && plan.reserved_coordinator_cores > 0)) {
            LogCpuCorePartitionOnce();
        }
        const int total = PhysicalCoreCount();
        const bool pin = TilePoolPinningEnabled();
        try {
            workers_.reserve(threads - 1);
            for (int i = 1; i < threads; ++i) {
                const int core = pin
                    ? detail::TilePoolWorkerCoreForPlan(plan, i - 1, first_core, total)
                    : -1;
                workers_.emplace_back([this, core, plan] {
                    PinCurrentThreadToCoreForPlan(core, plan);
                    Worker();
                });
            }
        } catch (...) { Stop(); throw; }
    }
    ~CpuTilePool() { Stop(); }
    CpuTilePool(const CpuTilePool&) = delete;
    CpuTilePool& operator=(const CpuTilePool&) = delete;

    template<class Body> void ParallelFor(int tiles, const Body& body) {
        if (tiles <= 0) return;
        // Recursive use must be rejected before changing the active job.
        if (active_.exchange(true, std::memory_order_acq_rel))
            throw std::logic_error("CPU tile pool already executing a batch");
        tileCount_ = tiles;
        callbackState_ = &body;
        callback_ = [](const void* state, int first, int last) {
            (*static_cast<const Body*>(state))(first, last);
        };
        error_ = {};
        failed_.store(false, std::memory_order_relaxed);
        next_.store(0, std::memory_order_relaxed);
        remaining_.store(static_cast<int>(workers_.size()) + 1,
            std::memory_order_relaxed);
        generation_.fetch_add(1, std::memory_order_seq_cst);
        if (sleepers_.load(std::memory_order_seq_cst) != 0) {
            std::lock_guard<std::mutex> lock(waitMutex_);
            workCv_.notify_all();
        }
        Consume();
        Complete();
        const int spin_us = TilePoolSpinMicroseconds();
        auto deadline = std::chrono::steady_clock::now() +
            std::chrono::microseconds(std::max(150, spin_us));
        unsigned wait_iter = 0;
        while (remaining_.load(std::memory_order_acquire)) {
            _mm_pause();
            if ((++wait_iter & 1023u) == 0 &&
                std::chrono::steady_clock::now() >= deadline) break;
        }
        if (remaining_.load(std::memory_order_acquire)) {
            std::unique_lock<std::mutex> lock(waitMutex_);
            doneWaiters_.fetch_add(1, std::memory_order_seq_cst);
            doneCv_.wait(lock, [&] {
                return remaining_.load(std::memory_order_acquire) == 0;
            });
            doneWaiters_.fetch_sub(1, std::memory_order_relaxed);
        }
        callbackState_ = nullptr;
        callback_ = nullptr;
        active_.store(false, std::memory_order_release);
        if (error_) std::rethrow_exception(error_);
    }
private:
    void Consume() noexcept {
        static const int s_claim_tiles = std::clamp(
            aila::env::read_int_raw("AILA_Q4E_CPU_POOL_CLAIM", 1), 1, 16);
        while (!failed_.load(std::memory_order_acquire)) {
            const int first = next_.fetch_add(s_claim_tiles, std::memory_order_relaxed);
            if (first >= tileCount_) return;
            try { callback_(callbackState_, first, std::min(first + s_claim_tiles, tileCount_)); }
            catch (...) {
                std::lock_guard<std::mutex> lock(errorMutex_);
                if (!error_) error_ = std::current_exception();
                failed_.store(true, std::memory_order_release);
                return;
            }
        }
    }
    void Complete() noexcept {
        if (remaining_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            if (doneWaiters_.load(std::memory_order_seq_cst) != 0) {
                std::lock_guard<std::mutex> lock(waitMutex_);
                doneCv_.notify_one();
            }
        }
    }
    void Worker() noexcept {
        const int spin_us = TilePoolSpinMicroseconds();
        uint64_t seen = 0;
        while (true) {
            uint64_t generation = generation_.load(std::memory_order_acquire);
            if (generation == seen && spin_us > 0 &&
                !stopping_.load(std::memory_order_acquire)) {
                const auto deadline = std::chrono::steady_clock::now() +
                    std::chrono::microseconds(spin_us);
                unsigned iteration = 0;
                while ((generation = generation_.load(std::memory_order_acquire)) == seen &&
                       !stopping_.load(std::memory_order_acquire)) {
                    _mm_pause();
                    if ((++iteration & 1023u) == 0 &&
                        std::chrono::steady_clock::now() >= deadline) break;
                }
            }
            if (generation == seen && !stopping_.load(std::memory_order_acquire)) {
                std::unique_lock<std::mutex> lock(waitMutex_);
                sleepers_.fetch_add(1, std::memory_order_seq_cst);
                workCv_.wait(lock, [&] {
                    return stopping_.load(std::memory_order_acquire) ||
                        generation_.load(std::memory_order_seq_cst) != seen;
                });
                sleepers_.fetch_sub(1, std::memory_order_relaxed);
                generation = generation_.load(std::memory_order_acquire);
            }
            if (stopping_.load(std::memory_order_acquire)) return;
            seen = generation;
            Consume();
            Complete();
        }
    }
    void Stop() noexcept {
        {
            std::lock_guard<std::mutex> lock(waitMutex_);
            stopping_.store(true, std::memory_order_seq_cst);
            generation_.fetch_add(1, std::memory_order_seq_cst);
            workCv_.notify_all();
        }
        for (auto& worker : workers_) if (worker.joinable()) worker.join();
    }
    std::vector<std::thread> workers_;
    std::mutex waitMutex_, errorMutex_;
    std::condition_variable workCv_, doneCv_;
    alignas(64) std::atomic<uint64_t> generation_{0};
    alignas(64) std::atomic<int> next_{0};
    alignas(64) std::atomic<int> remaining_{0};
    alignas(64) std::atomic<int> sleepers_{0};
    alignas(64) std::atomic<int> doneWaiters_{0};
    std::atomic<bool> stopping_{false}, active_{false}, failed_{false};
    int tileCount_ = 0;
    const void* callbackState_ = nullptr;
    void (*callback_)(const void*, int, int) = nullptr;
    std::exception_ptr error_;
};

// The synchronous coordinator lends its own session pool only to this call.
// Shadows explicitly clear the scope, and concurrent sessions have different
// pools. No worker accesses this thread-local pointer.
inline thread_local CpuTilePool* currentTilePool = nullptr;
class CpuTilePoolScope {
public:
    explicit CpuTilePoolScope(CpuTilePool* pool) : previous_(currentTilePool) {
        currentTilePool = pool;
    }
    ~CpuTilePoolScope() { currentTilePool = previous_; }
private:
    CpuTilePool* previous_;
};
}
