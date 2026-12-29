#pragma once

#include "ConfigTier.hpp"
#include "EnvUtils.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_set>

// ============================================================
// Global Resource Configuration & Legacy Alias Resolution (P1)
//
// Single source of truth for cross-backend resource controls:
//   - VRAM reserve          (AILA_VRAM_RESERVE_MB)
//   - Host RAM budget       (AILA_HOST_RAM_BUDGET_MB)
//   - CPU threads & cores   (AILA_CPU_THREADS / AILA_CPU_CORE_* / AILA_CPU_POOL_*)
//   - Arena fill threads    (AILA_ARENA_FILL_THREADS)
//   - Prefill chunk size    (AILA_PREFILL_CHUNK)
//   - GPU layer offload     (AILA_GPU_LAYERS)
//   - Vision skip offload   (AILA_SKIP_VISION)
//   - Host arena largepages (AILA_HOST_ARENA_LARGE_PAGES)
//
// Resolution order:
//   1. Canonical global env var (if explicitly set and non-empty)
//   2. Legacy backend-specific alias(es), emitting a one-time deprecation note
//   3. Caller-supplied backend/hardware default
// ============================================================

namespace aila {
namespace config {

namespace detail {

inline std::mutex& DeprecationMutex() {
    static std::mutex mu;
    return mu;
}

inline std::unordered_set<std::string>& LoggedDeprecations() {
    static std::unordered_set<std::string> logged;
    return logged;
}

inline std::atomic<bool>& DeprecationLoggingEnabled() {
    static std::atomic<bool> enabled{true};
    return enabled;
}

inline std::optional<std::string> ReadRawNonEmpty(const char* name) {
    if (!name || name[0] == '\0') return std::nullopt;
#ifdef _WIN32
    char* value = nullptr;
    size_t len = 0;
    if (_dupenv_s(&value, &len, name) == 0 && value) {
        std::string s(value);
        free(value);
        if (!s.empty()) return s;
        return std::nullopt;
    }
    if (value) free(value);
    return std::nullopt;
#else
    const char* value = std::getenv(name);
    if (!value || value[0] == '\0') return std::nullopt;
    return std::string(value);
#endif
}

inline std::optional<int> ParseStrictInt(const std::string& raw) {
    const char* s = raw.c_str();
    while (*s == ' ' || *s == '\t' || *s == '\r' || *s == '\n') ++s;
    if (*s == '\0') return std::nullopt;
    char* end = nullptr;
    errno = 0;
    const long v = std::strtol(s, &end, 10);
    if (end == s || errno == ERANGE) return std::nullopt;
    while (*end == ' ' || *end == '\t' || *end == '\r' || *end == '\n') ++end;
    if (*end != '\0') return std::nullopt;
    if (v < std::numeric_limits<int>::min() || v > std::numeric_limits<int>::max()) {
        return std::nullopt;
    }
    return static_cast<int>(v);
}

inline std::optional<bool> ParseLooseBool(const std::string& raw) {
    const char* s = raw.c_str();
    while (*s == ' ' || *s == '\t' || *s == '\r' || *s == '\n') ++s;
    if (*s == '\0') return std::nullopt;
    if (std::strcmp(s, "true") == 0 || std::strcmp(s, "TRUE") == 0 ||
        std::strcmp(s, "on") == 0 || std::strcmp(s, "ON") == 0) {
        return true;
    }
    if (std::strcmp(s, "false") == 0 || std::strcmp(s, "FALSE") == 0 ||
        std::strcmp(s, "off") == 0 || std::strcmp(s, "OFF") == 0) {
        return false;
    }
    return std::atoi(s) != 0;
}

} // namespace detail

inline void SetDeprecationLoggingEnabledForTests(bool enabled) noexcept {
    detail::DeprecationLoggingEnabled().store(enabled, std::memory_order_relaxed);
}

inline void ResetDeprecatedEnvLogForTests() {
    std::lock_guard<std::mutex> lock(detail::DeprecationMutex());
    detail::LoggedDeprecations().clear();
}

inline size_t DeprecatedEnvLogCountForTests() {
    std::lock_guard<std::mutex> lock(detail::DeprecationMutex());
    return detail::LoggedDeprecations().size();
}

inline void LogDeprecatedEnvOnce(const char* legacy_key, const char* canonical_key) {
    if (!legacy_key || legacy_key[0] == '\0' || !canonical_key || canonical_key[0] == '\0') {
        return;
    }
    if (std::strcmp(legacy_key, canonical_key) == 0) return;
    bool should_log = false;
    {
        std::lock_guard<std::mutex> lock(detail::DeprecationMutex());
        auto [it, inserted] = detail::LoggedDeprecations().emplace(legacy_key);
        should_log = inserted;
    }
    if (should_log && detail::DeprecationLoggingEnabled().load(std::memory_order_relaxed)) {
        std::fprintf(stderr,
                     "[Config] Deprecated env '%s' is active; prefer global '%s'\n",
                     legacy_key, canonical_key);
    }
}

inline std::optional<int> ResolveOptionalInt(
    const char* canonical,
    std::initializer_list<const char*> legacy_aliases = {}) {
    if (auto raw = detail::ReadRawNonEmpty(canonical)) {
        if (auto parsed = detail::ParseStrictInt(*raw)) {
            return parsed;
        }
    }
    for (const char* alias : legacy_aliases) {
        if (!alias || alias[0] == '\0') continue;
        if (auto raw = detail::ReadRawNonEmpty(alias)) {
            if (auto parsed = detail::ParseStrictInt(*raw)) {
                LogDeprecatedEnvOnce(alias, canonical);
                return parsed;
            }
        }
    }
    return std::nullopt;
}

inline std::optional<bool> ResolveOptionalBool(
    const char* canonical,
    std::initializer_list<const char*> legacy_aliases = {}) {
    if (auto raw = detail::ReadRawNonEmpty(canonical)) {
        if (auto parsed = detail::ParseLooseBool(*raw)) {
            return parsed;
        }
    }
    for (const char* alias : legacy_aliases) {
        if (!alias || alias[0] == '\0') continue;
        if (auto raw = detail::ReadRawNonEmpty(alias)) {
            if (auto parsed = detail::ParseLooseBool(*raw)) {
                LogDeprecatedEnvOnce(alias, canonical);
                return parsed;
            }
        }
    }
    return std::nullopt;
}

inline std::optional<std::string> ResolveOptionalString(
    const char* canonical,
    std::initializer_list<const char*> legacy_aliases = {}) {
    if (auto raw = detail::ReadRawNonEmpty(canonical)) {
        return raw;
    }
    for (const char* alias : legacy_aliases) {
        if (!alias || alias[0] == '\0') continue;
        if (auto raw = detail::ReadRawNonEmpty(alias)) {
            LogDeprecatedEnvOnce(alias, canonical);
            return raw;
        }
    }
    return std::nullopt;
}

// ---- 1. VRAM Reserve (MiB) ----

inline std::optional<int> ResolveOptionalVramReserveMb(const char* legacy_backend_key = nullptr) {
    auto v = ResolveOptionalInt("AILA_VRAM_RESERVE_MB", {legacy_backend_key});
    if (v && *v < 0) return std::nullopt;
    return v;
}

inline bool HasExplicitVramReserveMb(const char* legacy_backend_key = nullptr) {
    return ResolveOptionalVramReserveMb(legacy_backend_key).has_value();
}

inline int ResolveVramReserveMb(int backend_default_mb, const char* legacy_backend_key = nullptr) {
    if (auto v = ResolveOptionalVramReserveMb(legacy_backend_key)) {
        return std::max(0, *v);
    }
    return std::max(0, backend_default_mb);
}

// ---- 2. Host RAM Budget (MiB, 0 = auto/unbounded) ----

inline int ResolveHostRamBudgetMb() {
    if (auto v = ResolveOptionalInt("AILA_HOST_RAM_BUDGET_MB")) {
        return std::max(0, *v);
    }
    return 0;
}

inline size_t ApplyHostRamBudgetBytes(size_t detected_avail_bytes) {
    const int budget_mb = ResolveHostRamBudgetMb();
    if (budget_mb <= 0) return detected_avail_bytes;
    const size_t budget_bytes = static_cast<size_t>(budget_mb) << 20;
    if (detected_avail_bytes == 0) return budget_bytes;
    return std::min(detected_avail_bytes, budget_bytes);
}

// ---- 3. CPU Threads & Core Partitioning ----

inline std::optional<int> ResolveOptionalCpuThreads(const char* legacy_backend_key = nullptr) {
    auto v = ResolveOptionalInt("AILA_CPU_THREADS", {legacy_backend_key});
    if (v && *v > 0) return v;
    return std::nullopt;
}

inline int ResolveCpuThreads(int backend_default_threads, const char* legacy_backend_key = nullptr) {
    if (auto v = ResolveOptionalCpuThreads(legacy_backend_key)) {
        return *v;
    }
    return backend_default_threads;
}

inline int ResolveCpuCoreBase() {
    if (auto v = ResolveOptionalInt("AILA_CPU_CORE_BASE", {"AILA_Q4E_CPU_CORE_BASE"})) {
        return std::max(0, *v);
    }
    return 0;
}

inline int ResolveCpuCoreCount() {
    if (auto v = ResolveOptionalInt("AILA_CPU_CORE_COUNT", {"AILA_Q4E_CPU_CORE_COUNT"})) {
        return std::max(0, *v);
    }
    return 0;
}

inline bool ResolveCpuPoolPin() {
    if (auto v = ResolveOptionalBool("AILA_CPU_POOL_PIN", {"AILA_Q4E_CPU_POOL_PIN"})) {
        return *v;
    }
    return true;
}

inline int ResolveCpuPoolSpinUs() {
    if (auto v = ResolveOptionalInt("AILA_CPU_POOL_SPIN_US", {"AILA_Q4E_CPU_POOL_SPIN_US"})) {
        return std::clamp(*v, 0, 100000);
    }
    return 500;
}

inline int ResolveArenaFillThreads(int default_threads = 4, const char* legacy_backend_key = nullptr) {
    if (auto v = ResolveOptionalInt("AILA_ARENA_FILL_THREADS", {legacy_backend_key})) {
        if (*v > 0) return std::clamp(*v, 1, 16);
    }
    return std::clamp(default_threads, 1, 16);
}

// ---- 4. Prefill Chunk Size ----

inline std::optional<int> ResolveOptionalPrefillChunkSize(const char* legacy_backend_key = nullptr) {
    if (legacy_backend_key && std::strcmp(legacy_backend_key, "AILA_Q35_PREFILL_CHUNK") != 0) {
        if (auto v = ResolveOptionalInt("AILA_PREFILL_CHUNK", {legacy_backend_key, "AILA_Q35_PREFILL_CHUNK"})) {
            if (*v > 0) return v;
        }
    } else {
        if (auto v = ResolveOptionalInt("AILA_PREFILL_CHUNK", {"AILA_Q35_PREFILL_CHUNK"})) {
            if (*v > 0) return v;
        }
    }
    return std::nullopt;
}

inline int ResolvePrefillChunkSize(int backend_default_chunk, const char* legacy_backend_key = nullptr) {
    if (auto v = ResolveOptionalPrefillChunkSize(legacy_backend_key)) {
        return *v;
    }
    return backend_default_chunk;
}

// ---- 5. GPU Layers, Skip Vision, Host Arena Large Pages ----

inline std::optional<int> ResolveOptionalGpuLayers(const char* legacy_backend_key = nullptr) {
    auto v = ResolveOptionalInt("AILA_GPU_LAYERS", {legacy_backend_key});
    if (v && *v >= 0) return v;
    return std::nullopt;
}

inline int ResolveGpuLayers(int default_layers = -1, const char* legacy_backend_key = nullptr) {
    if (auto v = ResolveOptionalGpuLayers(legacy_backend_key)) {
        return *v;
    }
    return default_layers;
}

inline bool ResolveSkipVision(const char* legacy_backend_key = nullptr) {
    if (auto v = ResolveOptionalBool("AILA_SKIP_VISION", {legacy_backend_key})) {
        return *v;
    }
    return false;
}

inline bool ResolveHostArenaLargePages(bool default_val = true, const char* legacy_backend_key = nullptr) {
    if (auto v = ResolveOptionalBool("AILA_HOST_ARENA_LARGE_PAGES", {legacy_backend_key})) {
        return *v;
    }
    return default_val;
}

} // namespace config
} // namespace aila
