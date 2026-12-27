#pragma once

#include "base/EnvUtils.hpp"
#include "core/ExecutionPolicy.hpp"
#include "types/Types.hpp"

#include <cstddef>
#include <string>

namespace aila::lifecycle {

// Snapshot of KV-quantization-related process environment variables.
// Reading into an explicit value struct lets callers resolve KV policy
// without mutating process-global environment variables via setenv/_putenv_s.
struct KvQuantEnvSnapshot {
    bool kv_quant_override = false;
    bool kv_quant_set = false;
    bool kv_quant_flag = false;
    bool vlm_kv_quant_set = false;
    bool vlm_kv_quant_flag = false;
    std::string kv_quant_format;

    static KvQuantEnvSnapshot ReadFromEnv() {
        KvQuantEnvSnapshot snap;
        snap.kv_quant_override = aila::env::g_kv_quant_override;
        if (!aila::env::read_string("AILA_KV_QUANT", "").empty()) {
            snap.kv_quant_set = aila::env::read_flag_if_present("AILA_KV_QUANT", &snap.kv_quant_flag);
        }
        snap.vlm_kv_quant_set = aila::env::read_flag_if_present("AILA_VLM_KV_QUANT", &snap.vlm_kv_quant_flag);
        snap.kv_quant_format = aila::env::read_string("AILA_KV_QUANT_FORMAT", "");
        return snap;
    }
};

struct KvQuantPolicyConfig {
    ModelFamily family = ModelFamily::Qwen3Dense;
    int max_sequence_length = 0;
    // True for LoadedModel shared-session loader, false for standalone InferenceEngine.
    bool shared_session_mode = false;
    // Maps to LoadedModelOptions::allowQuantizedKv when shared_session_mode is true.
    bool allow_quantized_kv = false;
};

struct KvQuantPolicyDecision {
    bool ok = true;
    std::string error_message;
    bool quantized_cache = false;
    bool use_int8_kv = false;
    bool auto_selected_int8_for_long_context = false;

    size_t kv_element_bytes() const noexcept {
        return use_int8_kv ? size_t{1} : size_t{2};
    }
};

inline bool IsInt8KvQuantFormat(const std::string& format) noexcept {
    return format == "int8" || format == "INT8" || format == "Int8";
}

inline KvQuantPolicyDecision ResolveKvQuantPolicy(
    const KvQuantPolicyConfig& cfg,
    const KvQuantEnvSnapshot& env) {
    KvQuantPolicyDecision decision;
    const bool qwen4exp = (cfg.family == ModelFamily::Qwen4Exp);
    const bool hybrid = (cfg.family == ModelFamily::Qwen35Hybrid);

    const bool base_kv_quant = env.kv_quant_override || (env.kv_quant_set && env.kv_quant_flag);
    const bool scoped_hybrid_kv_quant = env.vlm_kv_quant_set ? env.vlm_kv_quant_flag : base_kv_quant;

    if (cfg.shared_session_mode) {
        if (qwen4exp && cfg.allow_quantized_kv) {
            // Strict precedence: Explicit Environment Variable > CLI / Server Flag > Code Default.
            if (env.kv_quant_set && !env.kv_quant_flag) {
                decision.quantized_cache = false;
                decision.use_int8_kv = false;
                return decision;
            }
            decision.quantized_cache = true;
            decision.use_int8_kv = env.kv_quant_format.empty() ||
                                   IsInt8KvQuantFormat(env.kv_quant_format);
            return decision;
        }
        const bool quantized_cache = hybrid ? scoped_hybrid_kv_quant : base_kv_quant;
        if (quantized_cache) {
            decision.ok = false;
            decision.quantized_cache = true;
            decision.error_message = hybrid
                ? "Qwen3.5 shared sessions require BF16 KV; set AILA_VLM_KV_QUANT=0"
                : qwen4exp
                    ? "Qwen4Exp shared sessions require BF16 KV; set AILA_KV_QUANT=0"
                    : "Qwen3 shared sessions require BF16 KV; set AILA_KV_QUANT=0";
            return decision;
        }
        return decision;
    }

    if (qwen4exp) {
        if (cfg.max_sequence_length > 65536 &&
            !env.kv_quant_override &&
            !env.kv_quant_set) {
            decision.quantized_cache = true;
            decision.use_int8_kv = env.kv_quant_format.empty() ||
                                   IsInt8KvQuantFormat(env.kv_quant_format);
            decision.auto_selected_int8_for_long_context = decision.use_int8_kv;
            return decision;
        }
        decision.quantized_cache = base_kv_quant;
        decision.use_int8_kv = base_kv_quant && IsInt8KvQuantFormat(env.kv_quant_format);
        return decision;
    }

    if (hybrid) {
        decision.quantized_cache = scoped_hybrid_kv_quant;
        decision.use_int8_kv = scoped_hybrid_kv_quant && IsInt8KvQuantFormat(env.kv_quant_format);
        return decision;
    }

    decision.quantized_cache = base_kv_quant;
    decision.use_int8_kv = base_kv_quant && IsInt8KvQuantFormat(env.kv_quant_format);
    return decision;
}

// Translates model-level KV quantization intent into ExecutionPolicyOverrides
// so ExecutionPolicy::Resolve enforces Explicit Env > Flag > Default without
// mutating process environment variables.
inline aila::ExecutionPolicyOverrides BuildExecutionPolicyOverrides(
    const KvQuantPolicyConfig& cfg) {
    aila::ExecutionPolicyOverrides overrides{};
    if (cfg.family == ModelFamily::Qwen4Exp) {
        const bool request_int8 =
            (cfg.shared_session_mode && cfg.allow_quantized_kv) ||
            (!cfg.shared_session_mode && cfg.max_sequence_length > 65536);
        if (request_int8) {
            overrides.kv_quant = true;
            overrides.kv_quant_int8 = true;
        }
    }
    return overrides;
}

inline const char* KvQuantScopeEnvForFamily(ModelFamily family) noexcept {
    return family == ModelFamily::Qwen35Hybrid ? "AILA_VLM_KV_QUANT" : nullptr;
}

}  // namespace aila::lifecycle
