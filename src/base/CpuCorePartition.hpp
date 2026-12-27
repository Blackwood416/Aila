#pragma once

#include "base/EnvUtils.hpp"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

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

} // namespace ops::cpu
