#pragma once

#include <cerrno>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>

// ============================================================
// Cross-platform environment variable utilities
// Consolidates duplicated read_env_* functions from multiple files.
// ============================================================

namespace aila {
namespace env {

extern int g_q35_prefill_step_override;
extern bool g_kv_quant_override;

inline bool read_flag(const char* name, bool default_value) {
    if (std::strcmp(name, "AILA_KV_QUANT") == 0 && g_kv_quant_override) {
        return true;
    }
#ifdef _WIN32
    char* value = nullptr;
    size_t len = 0;
    if (_dupenv_s(&value, &len, name) == 0 && value) {
        bool enabled = (std::atoi(value) != 0);
        free(value);
        return enabled;
    }
    if (value) free(value);
    return default_value;
#else
    const char* value = std::getenv(name);
    if (!value) return default_value;
    return (std::atoi(value) != 0);
#endif
}

inline bool read_flag_if_present(const char* name, bool* out_value) {
#ifdef _WIN32
    char* value = nullptr;
    size_t len = 0;
    if (_dupenv_s(&value, &len, name) == 0 && value) {
        if (out_value) {
            *out_value = (std::atoi(value) != 0);
        }
        free(value);
        return true;
    }
    if (value) free(value);
    return false;
#else
    const char* value = std::getenv(name);
    if (!value) return false;
    if (out_value) {
        *out_value = (std::atoi(value) != 0);
    }
    return true;
#endif
}

inline bool read_scoped_kv_quant(const char* scoped_name) {
    bool scoped_value = false;
    if (scoped_name &&
        scoped_name[0] != '\0' &&
        read_flag_if_present(scoped_name, &scoped_value)) {
        return scoped_value;
    }
    return read_flag("AILA_KV_QUANT", false);
}

inline int read_int(const char* name, int default_value) {
#ifdef _WIN32
    char* value = nullptr;
    size_t len = 0;
    if (_dupenv_s(&value, &len, name) == 0 && value) {
        int parsed = std::atoi(value);
        free(value);
        return parsed > 0 ? parsed : default_value;
    }
    if (value) free(value);
    return default_value;
#else
    const char* value = std::getenv(name);
    if (!value) return default_value;
    int parsed = std::atoi(value);
    return parsed > 0 ? parsed : default_value;
#endif
}

inline std::string read_string(const char* name, const std::string& default_value = "") {
#ifdef _WIN32
    char* value = nullptr;
    size_t len = 0;
    if (_dupenv_s(&value, &len, name) == 0 && value) {
        std::string result(value);
        free(value);
        return result;
    }
    if (value) free(value);
    return default_value;
#else
    const char* value = std::getenv(name);
    return value ? std::string(value) : default_value;
#endif
}

// AILA_KV_QUANT_FORMAT selects the 1-byte KV storage when AILA_KV_QUANT is on:
// "int8" opts into the symmetric INT8 prototype, anything else (including
// unset) keeps the legacy fp8 E4M3 cache. This deliberately does not widen
// AILA_KV_QUANT itself into an enum: its `atoi != 0` reading must stay intact.
inline bool kv_quant_format_is_int8() {
    const std::string value = read_string("AILA_KV_QUANT_FORMAT");
    return value == "int8" || value == "INT8" || value == "Int8";
}

inline float read_float(const char* name, float default_value = 0.0f) {
#ifdef _WIN32
    char* value = nullptr;
    size_t len = 0;
    if (_dupenv_s(&value, &len, name) == 0 && value) {
        float parsed = std::strtof(value, nullptr);
        free(value);
        return parsed;
    }
    if (value) free(value);
    return default_value;
#else
    const char* value = std::getenv(name);
    return value ? std::strtof(value, nullptr) : default_value;
#endif
}

// Variant returning raw int (allows 0 or negative values; ignores empty/non-numeric strings)
inline int read_int_raw(const char* name, int default_value) {
    auto parse_strict = [default_value](const char* value) -> int {
        if (!value || value[0] == '\0') return default_value;
        char* end = nullptr;
        errno = 0;
        const long parsed = std::strtol(value, &end, 10);
        if (end == value || errno == ERANGE || parsed < INT_MIN || parsed > INT_MAX) {
            return default_value;
        }
        while (*end == ' ' || *end == '\t') ++end;
        if (*end != '\0') return default_value;
        return static_cast<int>(parsed);
    };
#ifdef _WIN32
    char* value = nullptr;
    size_t len = 0;
    if (_dupenv_s(&value, &len, name) == 0 && value) {
        const int parsed = parse_strict(value);
        free(value);
        return parsed;
    }
    if (value) free(value);
    return default_value;
#else
    return parse_strict(std::getenv(name));
#endif
}

// SYCL_CACHE_PERSISTENT=1 (recommended by llama.cpp-SYCL / torch XPU guides and
// set by some launchers) crashes the bundled DPC++ runtime (sycl9.dll in oneAPI
// 2026.2 raises 0xC0000005 ACCESS_VIOLATION even after removing oneDNN, issue #4).
// Aila-owned processes force it off before the first SYCL call; use DG2 AOT
// compilation (-DAILA_SYCL_AOT_DG2=ON) to eliminate cold JIT latency instead.
// AILA_KEEP_SYCL_CACHE_PERSISTENT=1 keeps the inherited value (for testing
// future runtimes that fix the bug). Returns true when the value was
// overridden. On Windows _putenv_s also updates the Win32 block via the shared
// UCRT, which is where sycl9.dll reads the variable.
inline bool disable_persistent_sycl_cache() {
    if (read_flag("AILA_KEEP_SYCL_CACHE_PERSISTENT", false)) {
        return false;
    }
    const std::string value = read_string("SYCL_CACHE_PERSISTENT");
    if (value.empty() || value == "0") {
        return false;
    }
#ifdef _WIN32
    return _putenv_s("SYCL_CACHE_PERSISTENT", "0") == 0;
#else
    return setenv("SYCL_CACHE_PERSISTENT", "0", 1) == 0;
#endif
}

// Configure Intel Level Zero / Unified Runtime defaults before the first SYCL
// platform/device/queue initialization. Explicit user environment overrides are
// preserved. Must execute before the Level Zero adapter initializes.
inline void configure_sycl_runtime_defaults() {
    auto set_if_unset = [](const char* name, const char* value) {
#ifdef _WIN32
        char* existing = nullptr;
        size_t len = 0;
        if (_dupenv_s(&existing, &len, name) == 0 && existing) {
            const bool has_value = existing[0] != '\0';
            free(existing);
            if (has_value) return;
        }
        _putenv_s(name, value);
#else
        const char* existing = std::getenv(name);
        if (!existing || existing[0] == '\0') {
            setenv(name, value, 1);
        }
#endif
    };
    set_if_unset("UR_L0_USE_COPY_ENGINE", "1");
    set_if_unset("SYCL_PI_LEVEL_ZERO_USE_COPY_ENGINE", "1");
    set_if_unset("UR_L0_USE_IMMEDIATE_COMMANDLISTS", "0");
    set_if_unset("SYCL_PI_LEVEL_ZERO_USE_IMMEDIATE_COMMANDLISTS", "0");
    set_if_unset("UR_L0_BATCH_SIZE", "64");
    set_if_unset("SYCL_PI_LEVEL_ZERO_BATCH_SIZE", "64");
    set_if_unset("SYCL_UR_USE_LEVEL_ZERO_V2", "0");
    set_if_unset("UR_LOADER_USE_LEVEL_ZERO_V2", "0");
}

inline void enable_l0_copy_engine() {
    configure_sycl_runtime_defaults();
}

inline void ensure_sycl_runtime_initialized() {
    static std::once_flag once;
    std::call_once(once, [] {
        configure_sycl_runtime_defaults();
        (void)disable_persistent_sycl_cache();
    });
}

} // namespace env
} // namespace aila
