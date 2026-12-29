#pragma once

#include "base/EnvUtils.hpp"
#include "base/ResourceConfig.hpp"

#include <algorithm>
#include <cstdlib>
#include <optional>
#include <string>

namespace aila {

// Optional programmatic overrides (CLI / Server flags / caller config).
// Resolution strictly obeys:
//   Explicit Environment Variable > ExecutionPolicyOverrides > Code Default.
struct ExecutionPolicyOverrides {
    std::optional<bool> bf16_gemv;
    std::optional<bool> kv_quant;
    std::optional<bool> kv_quant_int8;

    std::optional<int> bnb4_fused_prefill_mode;
    std::optional<bool> bnb4_gemm_xmx;
    std::optional<int> bnb4_onednn_min_m;

    std::optional<bool> q3_decode_graph;
    std::optional<bool> q3_profile_decode;
    std::optional<bool> q3_profile_prefill;
    std::optional<int> q3_profile_decode_every;
    std::optional<int> q3_profile_prefill_every;
    std::optional<bool> q3_profile_host_only;

    std::optional<bool> q35_decode_graph;
    std::optional<bool> q35_linear_delta;
    std::optional<bool> q35_allow_unsupported_legacy_linear;
    std::optional<bool> q35_direct_tied_lm_head;
    std::optional<bool> q35_experimental_gqa_fastpath;
    std::optional<bool> q35_experimental_grouped_linear_gpu;
    std::optional<bool> q35_force_host_grouped_linear;
    std::optional<bool> q35_prefill_xmx;
    std::optional<int> q35_prefill_step;

    std::optional<bool> q35_profile_decode;
    std::optional<bool> q35_profile_prefill;
    std::optional<int> q35_profile_decode_every;
    std::optional<int> q35_profile_prefill_every;
    std::optional<bool> q35_profile_host_only;

    std::optional<bool> q35_debug_layer_stats;
    std::optional<int> q35_debug_layer_detail;
    std::optional<bool> q35_debug_linear_compare;
    std::optional<int> q35_debug_linear_compare_layer;

    // Global cross-backend resource overrides (P1 ResourcePolicy).
    std::optional<int> vram_reserve_mb;
    std::optional<int> host_ram_budget_mb;
    std::optional<int> cpu_threads;
    std::optional<int> cpu_core_base;
    std::optional<int> cpu_core_count;
    std::optional<bool> cpu_pool_pin;
    std::optional<int> cpu_pool_spin_us;
    std::optional<int> arena_fill_threads;
    std::optional<int> prefill_chunk_size;
    std::optional<int> gpu_layers;
    std::optional<bool> skip_vision;
    std::optional<bool> host_arena_large_pages;
};

// Unified model-scoped global resource controls resolved from
// canonical AILA_* keys (with backward-compatible legacy aliases).
struct ResourcePolicy {
    std::optional<int> vram_reserve_mb;       // empty = backend default
    int host_ram_budget_mb = 0;               // 0 = auto / unbounded
    std::optional<int> cpu_threads;           // empty = backend/hardware default
    int cpu_core_base = 0;                    // 0 = full physical core range
    int cpu_core_count = 0;                   // 0 = full physical core range
    bool cpu_pool_pin = true;
    int cpu_pool_spin_us = 500;
    std::optional<int> arena_fill_threads;    // empty = backend default (4)
    std::optional<int> prefill_chunk_size;    // empty = backend default
    std::optional<int> gpu_layers;            // empty = backend auto (-1)
    bool skip_vision = false;
    std::optional<bool> host_arena_large_pages;
};

// Model-scoped immutable execution policy resolved once at load time
// (or injected directly by tests) to replace process-global `static const`
// environment caches.
struct ExecutionPolicy {
    // Unified global resource policy (P1)
    ResourcePolicy resources{};

    // General / Linear / KV
    bool bf16_gemv = true;
    bool kv_quant = false;
    bool kv_quant_int8 = false;

    // Bnb4BitLinear
    int bnb4_fused_prefill_mode = -1;
    std::optional<bool> bnb4_gemm_xmx;
    int bnb4_onednn_min_m = 128;

    // Qwen3
    bool q3_decode_graph = true;
    bool q3_profile_decode = false;
    bool q3_profile_prefill = false;
    int q3_profile_decode_every = 32;
    int q3_profile_prefill_every = 1;
    bool q3_profile_host_only = false;

    // Qwen3.5 Hybrid
    bool q35_decode_graph = true;
    bool q35_linear_delta = true;
    bool q35_allow_unsupported_legacy_linear = false;
    bool q35_direct_tied_lm_head = false;
    bool q35_experimental_gqa_fastpath = false;
    bool q35_experimental_grouped_linear_gpu = false;
    bool q35_force_host_grouped_linear = false;
    std::optional<bool> q35_prefill_xmx;
    int q35_prefill_step = 64;

    bool q35_profile_decode = false;
    bool q35_profile_prefill = false;
    int q35_profile_decode_every = 32;
    int q35_profile_prefill_every = 1;
    bool q35_profile_host_only = false;

    bool q35_debug_layer_stats = false;
    int q35_debug_layer_detail = -1;
    bool q35_debug_linear_compare = false;
    int q35_debug_linear_compare_layer = -1;

    static ExecutionPolicy Resolve(const ExecutionPolicyOverrides& overrides = {},
                                   const char* kv_quant_scope_env = nullptr) {
        auto read_int_if_present = [](const char* name, int* out_value) -> bool {
#ifdef _WIN32
            char* value = nullptr;
            size_t len = 0;
            if (_dupenv_s(&value, &len, name) == 0 && value) {
                const bool non_empty = value[0] != '\0';
                if (non_empty && out_value) {
                    *out_value = std::atoi(value);
                }
                free(value);
                return non_empty;
            }
            if (value) free(value);
            return false;
#else
            const char* value = std::getenv(name);
            if (!value || value[0] == '\0') return false;
            if (out_value) *out_value = std::atoi(value);
            return true;
#endif
        };

        auto resolve_flag = [](const char* name,
                               const std::optional<bool>& override_val,
                               bool default_val) -> bool {
            bool env_val = false;
            if (env::read_flag_if_present(name, &env_val)) {
                return env_val;
            }
            if (override_val.has_value()) {
                return *override_val;
            }
            return default_val;
        };

        auto resolve_opt_flag = [](const char* name,
                                   const std::optional<bool>& override_val) -> std::optional<bool> {
            bool env_val = false;
            if (env::read_flag_if_present(name, &env_val)) {
                return env_val;
            }
            return override_val;
        };

        auto resolve_int_raw = [&](const char* name,
                                   const std::optional<int>& override_val,
                                   int default_val) -> int {
            int env_val = 0;
            if (read_int_if_present(name, &env_val)) {
                return env_val;
            }
            if (override_val.has_value()) {
                return *override_val;
            }
            return default_val;
        };

        ExecutionPolicy p{};
        p.bf16_gemv = resolve_flag("AILA_BF16_GEMV", overrides.bf16_gemv, true);

        // KV quant precedence:
        // Scoped env (e.g. AILA_VLM_KV_QUANT) > AILA_KV_QUANT > legacy g_kv_quant_override > CLI override > false
        {
            bool scoped_val = false;
            bool global_val = false;
            if (kv_quant_scope_env && kv_quant_scope_env[0] != '\0' &&
                env::read_flag_if_present(kv_quant_scope_env, &scoped_val)) {
                p.kv_quant = scoped_val;
            } else if (env::read_flag_if_present("AILA_KV_QUANT", &global_val)) {
                p.kv_quant = global_val;
            } else if (env::g_kv_quant_override) {
                p.kv_quant = true;
            } else if (overrides.kv_quant.has_value()) {
                p.kv_quant = *overrides.kv_quant;
            } else {
                p.kv_quant = false;
            }
        }
        {
            const std::string fmt = env::read_string("AILA_KV_QUANT_FORMAT", "");
            if (!fmt.empty()) {
                p.kv_quant_int8 = (fmt == "int8" || fmt == "INT8" || fmt == "Int8");
            } else if (overrides.kv_quant_int8.has_value()) {
                p.kv_quant_int8 = *overrides.kv_quant_int8;
            } else {
                p.kv_quant_int8 = false;
            }
        }

        // Bnb4BitLinear
        p.bnb4_fused_prefill_mode = resolve_int_raw("AILA_BNB4_FUSED_PREFILL", overrides.bnb4_fused_prefill_mode, -1);
        p.bnb4_gemm_xmx = resolve_opt_flag("AILA_BNB4_GEMM_XMX", overrides.bnb4_gemm_xmx);
        p.bnb4_onednn_min_m = resolve_int_raw("AILA_BNB4_ONEDNN_MIN_M", overrides.bnb4_onednn_min_m, 128);

        // Qwen3
        p.q3_decode_graph = resolve_flag("AILA_Q3_DECODE_GRAPH", overrides.q3_decode_graph, true);
        p.q3_profile_decode = resolve_flag("AILA_PROFILE_Q3_DECODE", overrides.q3_profile_decode, false);
        p.q3_profile_prefill = resolve_flag("AILA_PROFILE_Q3_PREFILL", overrides.q3_profile_prefill, false);
        p.q3_profile_decode_every = std::max(1, resolve_int_raw("AILA_PROFILE_Q3_DECODE_EVERY", overrides.q3_profile_decode_every, 32));
        p.q3_profile_prefill_every = std::max(1, resolve_int_raw("AILA_PROFILE_Q3_PREFILL_EVERY", overrides.q3_profile_prefill_every, 1));
        p.q3_profile_host_only = resolve_flag("AILA_PROFILE_Q3_HOST_ONLY", overrides.q3_profile_host_only, false);

        // Qwen3.5 Hybrid
        p.q35_decode_graph = resolve_flag("AILA_Q35_DECODE_GRAPH", overrides.q35_decode_graph, true);
        p.q35_linear_delta = resolve_flag("AILA_Q35_LINEAR_DELTA", overrides.q35_linear_delta, true);
        p.q35_allow_unsupported_legacy_linear = resolve_flag(
            "AILA_Q35_ALLOW_UNSUPPORTED_LEGACY_LINEAR", overrides.q35_allow_unsupported_legacy_linear, false);
        p.q35_direct_tied_lm_head = resolve_flag("AILA_Q35_DIRECT_TIED_LM_HEAD", overrides.q35_direct_tied_lm_head, false);
        p.q35_experimental_gqa_fastpath = resolve_flag(
            "AILA_Q35_EXPERIMENTAL_GQA_FASTPATH", overrides.q35_experimental_gqa_fastpath, false);
        p.q35_experimental_grouped_linear_gpu = resolve_flag(
            "AILA_Q35_EXPERIMENTAL_GROUPED_LINEAR_GPU", overrides.q35_experimental_grouped_linear_gpu, false);
        p.q35_force_host_grouped_linear = resolve_flag(
            "AILA_Q35_FORCE_HOST_GROUPED_LINEAR", overrides.q35_force_host_grouped_linear, false);
        p.q35_prefill_xmx = resolve_opt_flag("AILA_Q35_PREFILL_XMX", overrides.q35_prefill_xmx);

        // AILA_Q35_PREFILL_STEP (positive ints only):
        // Explicit Env > CLI override > legacy g_q35_prefill_step_override > 64
        {
            int env_step = 0;
            if (read_int_if_present("AILA_Q35_PREFILL_STEP", &env_step) && env_step > 0) {
                p.q35_prefill_step = env_step;
            } else if (overrides.q35_prefill_step.has_value() && *overrides.q35_prefill_step > 0) {
                p.q35_prefill_step = *overrides.q35_prefill_step;
            } else if (env::g_q35_prefill_step_override > 0) {
                p.q35_prefill_step = env::g_q35_prefill_step_override;
            } else {
                p.q35_prefill_step = 64;
            }
        }

        p.q35_profile_decode = resolve_flag("AILA_PROFILE_Q35_DECODE", overrides.q35_profile_decode, false);
        p.q35_profile_prefill = resolve_flag("AILA_PROFILE_Q35_PREFILL", overrides.q35_profile_prefill, false);
        p.q35_profile_decode_every = std::max(1, resolve_int_raw("AILA_PROFILE_Q35_DECODE_EVERY", overrides.q35_profile_decode_every, 32));
        p.q35_profile_prefill_every = std::max(1, resolve_int_raw("AILA_PROFILE_Q35_PREFILL_EVERY", overrides.q35_profile_prefill_every, 1));
        p.q35_profile_host_only = resolve_flag("AILA_PROFILE_Q35_HOST_ONLY", overrides.q35_profile_host_only, false);

        p.q35_debug_layer_stats = resolve_flag("AILA_DEBUG_Q35_LAYER_STATS", overrides.q35_debug_layer_stats, false);
        p.q35_debug_layer_detail = resolve_int_raw("AILA_DEBUG_Q35_LAYER_DETAIL", overrides.q35_debug_layer_detail, -1);
        p.q35_debug_linear_compare = resolve_flag("AILA_DEBUG_Q35_LINEAR_COMPARE", overrides.q35_debug_linear_compare, false);
        p.q35_debug_linear_compare_layer = resolve_int_raw(
            "AILA_DEBUG_Q35_LINEAR_COMPARE_LAYER", overrides.q35_debug_linear_compare_layer, -1);

        // Global cross-backend ResourcePolicy (canonical AILA_* > legacy alias > overrides > defaults)
        if (auto v = config::ResolveOptionalVramReserveMb()) {
            p.resources.vram_reserve_mb = *v;
        } else if (overrides.vram_reserve_mb.has_value() && *overrides.vram_reserve_mb >= 0) {
            p.resources.vram_reserve_mb = *overrides.vram_reserve_mb;
        }
        if (auto v = config::ResolveOptionalInt("AILA_HOST_RAM_BUDGET_MB")) {
            p.resources.host_ram_budget_mb = std::max(0, *v);
        } else if (overrides.host_ram_budget_mb.has_value()) {
            p.resources.host_ram_budget_mb = std::max(0, *overrides.host_ram_budget_mb);
        }
        if (auto v = config::ResolveOptionalCpuThreads()) {
            p.resources.cpu_threads = *v;
        } else if (overrides.cpu_threads.has_value() && *overrides.cpu_threads > 0) {
            p.resources.cpu_threads = *overrides.cpu_threads;
        }
        if (auto v = config::ResolveOptionalInt("AILA_CPU_CORE_BASE", {"AILA_Q4E_CPU_CORE_BASE"})) {
            p.resources.cpu_core_base = std::max(0, *v);
        } else if (overrides.cpu_core_base.has_value()) {
            p.resources.cpu_core_base = std::max(0, *overrides.cpu_core_base);
        }
        if (auto v = config::ResolveOptionalInt("AILA_CPU_CORE_COUNT", {"AILA_Q4E_CPU_CORE_COUNT"})) {
            p.resources.cpu_core_count = std::max(0, *v);
        } else if (overrides.cpu_core_count.has_value()) {
            p.resources.cpu_core_count = std::max(0, *overrides.cpu_core_count);
        }
        if (auto v = config::ResolveOptionalBool("AILA_CPU_POOL_PIN", {"AILA_Q4E_CPU_POOL_PIN"})) {
            p.resources.cpu_pool_pin = *v;
        } else if (overrides.cpu_pool_pin.has_value()) {
            p.resources.cpu_pool_pin = *overrides.cpu_pool_pin;
        }
        if (auto v = config::ResolveOptionalInt("AILA_CPU_POOL_SPIN_US", {"AILA_Q4E_CPU_POOL_SPIN_US"})) {
            p.resources.cpu_pool_spin_us = std::clamp(*v, 0, 100000);
        } else if (overrides.cpu_pool_spin_us.has_value()) {
            p.resources.cpu_pool_spin_us = std::clamp(*overrides.cpu_pool_spin_us, 0, 100000);
        }
        if (auto v = config::ResolveOptionalInt("AILA_ARENA_FILL_THREADS")) {
            if (*v > 0) p.resources.arena_fill_threads = std::clamp(*v, 1, 16);
        } else if (overrides.arena_fill_threads.has_value() && *overrides.arena_fill_threads > 0) {
            p.resources.arena_fill_threads = std::clamp(*overrides.arena_fill_threads, 1, 16);
        }
        if (auto v = config::ResolveOptionalPrefillChunkSize()) {
            p.resources.prefill_chunk_size = *v;
        } else if (overrides.prefill_chunk_size.has_value() && *overrides.prefill_chunk_size > 0) {
            p.resources.prefill_chunk_size = *overrides.prefill_chunk_size;
        }
        if (auto v = config::ResolveOptionalGpuLayers("AILA_MG_GPU_LAYERS")) {
            p.resources.gpu_layers = *v;
        } else if (overrides.gpu_layers.has_value() && *overrides.gpu_layers >= 0) {
            p.resources.gpu_layers = *overrides.gpu_layers;
        }
        if (auto v = config::ResolveOptionalBool("AILA_SKIP_VISION", {"AILA_Q35_SKIP_VISION", "AILA_Q4E_SKIP_VISION"})) {
            p.resources.skip_vision = *v;
        } else if (overrides.skip_vision.has_value()) {
            p.resources.skip_vision = *overrides.skip_vision;
        }
        if (auto v = config::ResolveOptionalBool("AILA_HOST_ARENA_LARGE_PAGES")) {
            p.resources.host_arena_large_pages = *v;
        } else if (overrides.host_arena_large_pages.has_value()) {
            p.resources.host_arena_large_pages = *overrides.host_arena_large_pages;
        }

        return p;
    }
};

} // namespace aila
