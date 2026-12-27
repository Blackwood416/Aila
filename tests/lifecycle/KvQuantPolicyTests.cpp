#include "lifecycle/KvQuantPolicy.hpp"

#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>

// Provide storage for EnvUtils extern globals in standalone test binary.
namespace aila::env {
int g_q35_prefill_step_override = 0;
bool g_kv_quant_override = false;
}  // namespace aila::env

namespace {

using aila::lifecycle::KvQuantEnvSnapshot;
using aila::lifecycle::KvQuantPolicyConfig;
using aila::lifecycle::ResolveKvQuantPolicy;

void expect(bool cond, const char* msg) {
    if (!cond) {
        throw std::runtime_error(std::string("KvQuantPolicyTests FAILED: ") + msg);
    }
}

void test_engine_mode_qwen4exp() {
    KvQuantEnvSnapshot empty_env;

    // <= 65536 stays BF16
    {
        KvQuantPolicyConfig cfg;
        cfg.family = ModelFamily::Qwen4Exp;
        cfg.max_sequence_length = 65536;
        cfg.shared_session_mode = false;
        const auto d = ResolveKvQuantPolicy(cfg, empty_env);
        expect(d.ok && !d.quantized_cache && !d.use_int8_kv && !d.auto_selected_int8_for_long_context,
               "Qwen4Exp <=65536 must stay BF16");
        expect(d.kv_element_bytes() == 2, "BF16 element bytes == 2");
    }

    // > 65536 auto-selects INT8 when env is unset
    {
        KvQuantPolicyConfig cfg;
        cfg.family = ModelFamily::Qwen4Exp;
        cfg.max_sequence_length = 131072;
        cfg.shared_session_mode = false;
        const auto d = ResolveKvQuantPolicy(cfg, empty_env);
        expect(d.ok && d.quantized_cache && d.use_int8_kv && d.auto_selected_int8_for_long_context,
               "Qwen4Exp >65536 unset env must auto-select INT8");
        expect(d.kv_element_bytes() == 1, "INT8 element bytes == 1");
    }

    // > 65536 respects explicit AILA_KV_QUANT=0 opt-out
    {
        KvQuantEnvSnapshot opt_out;
        opt_out.kv_quant_set = true;
        opt_out.kv_quant_flag = false;
        KvQuantPolicyConfig cfg;
        cfg.family = ModelFamily::Qwen4Exp;
        cfg.max_sequence_length = 131072;
        cfg.shared_session_mode = false;
        const auto d = ResolveKvQuantPolicy(cfg, opt_out);
        expect(d.ok && !d.quantized_cache && !d.use_int8_kv && !d.auto_selected_int8_for_long_context,
               "explicit AILA_KV_QUANT=0 must prevent auto-selection");
    }

    // > 65536 with explicit non-int8 format keeps quantized_cache=true, use_int8_kv=false
    {
        KvQuantEnvSnapshot fp8_env;
        fp8_env.kv_quant_format = "fp8";
        KvQuantPolicyConfig cfg;
        cfg.family = ModelFamily::Qwen4Exp;
        cfg.max_sequence_length = 131072;
        cfg.shared_session_mode = false;
        const auto d = ResolveKvQuantPolicy(cfg, fp8_env);
        expect(d.ok && d.quantized_cache && !d.use_int8_kv && !d.auto_selected_int8_for_long_context,
               "explicit fp8 format must not force int8");
    }
}

void test_shared_session_mode() {
    // Qwen4Exp with allow_quantized_kv=true enables INT8 without touching env
    {
        KvQuantEnvSnapshot empty_env;
        KvQuantPolicyConfig cfg;
        cfg.family = ModelFamily::Qwen4Exp;
        cfg.max_sequence_length = 32768;
        cfg.shared_session_mode = true;
        cfg.allow_quantized_kv = true;
        const auto d = ResolveKvQuantPolicy(cfg, empty_env);
        expect(d.ok && d.quantized_cache && d.use_int8_kv && d.kv_element_bytes() == 1,
               "shared Qwen4Exp allow_quantized_kv=true enables INT8");
    }

    // Qwen4Exp with allow_quantized_kv=true still respects explicit AILA_KV_QUANT=0
    {
        KvQuantEnvSnapshot opt_out_env;
        opt_out_env.kv_quant_set = true;
        opt_out_env.kv_quant_flag = false;
        KvQuantPolicyConfig cfg;
        cfg.family = ModelFamily::Qwen4Exp;
        cfg.max_sequence_length = 32768;
        cfg.shared_session_mode = true;
        cfg.allow_quantized_kv = true;
        const auto d = ResolveKvQuantPolicy(cfg, opt_out_env);
        expect(d.ok && !d.quantized_cache && !d.use_int8_kv && d.kv_element_bytes() == 2,
               "explicit AILA_KV_QUANT=0 must override allow_quantized_kv=true");
    }

    // Qwen4Exp with allow_quantized_kv=false rejects AILA_KV_QUANT=1
    {
        KvQuantEnvSnapshot quant_env;
        quant_env.kv_quant_set = true;
        quant_env.kv_quant_flag = true;
        KvQuantPolicyConfig cfg;
        cfg.family = ModelFamily::Qwen4Exp;
        cfg.max_sequence_length = 32768;
        cfg.shared_session_mode = true;
        cfg.allow_quantized_kv = false;
        const auto d = ResolveKvQuantPolicy(cfg, quant_env);
        expect(!d.ok && d.error_message.find("Qwen4Exp shared sessions require BF16 KV") != std::string::npos,
               "shared Qwen4Exp disallowing quant must reject AILA_KV_QUANT=1");
    }

    // Qwen35Hybrid honors AILA_VLM_KV_QUANT=0 over AILA_KV_QUANT=1
    {
        KvQuantEnvSnapshot scoped_env;
        scoped_env.kv_quant_set = true;
        scoped_env.kv_quant_flag = true;
        scoped_env.vlm_kv_quant_set = true;
        scoped_env.vlm_kv_quant_flag = false;
        KvQuantPolicyConfig cfg;
        cfg.family = ModelFamily::Qwen35Hybrid;
        cfg.max_sequence_length = 32768;
        cfg.shared_session_mode = true;
        const auto d = ResolveKvQuantPolicy(cfg, scoped_env);
        expect(d.ok && !d.quantized_cache && !d.use_int8_kv,
               "AILA_VLM_KV_QUANT=0 must override AILA_KV_QUANT=1 for Qwen35Hybrid");
    }

    // Qwen35Hybrid rejects AILA_VLM_KV_QUANT=1
    {
        KvQuantEnvSnapshot scoped_env;
        scoped_env.vlm_kv_quant_set = true;
        scoped_env.vlm_kv_quant_flag = true;
        KvQuantPolicyConfig cfg;
        cfg.family = ModelFamily::Qwen35Hybrid;
        cfg.max_sequence_length = 32768;
        cfg.shared_session_mode = true;
        const auto d = ResolveKvQuantPolicy(cfg, scoped_env);
        expect(!d.ok && d.error_message.find("AILA_VLM_KV_QUANT=0") != std::string::npos,
               "shared Qwen35Hybrid must reject AILA_VLM_KV_QUANT=1");
    }

    // Qwen3Dense rejects AILA_KV_QUANT=1
    {
        KvQuantEnvSnapshot quant_env;
        quant_env.kv_quant_set = true;
        quant_env.kv_quant_flag = true;
        KvQuantPolicyConfig cfg;
        cfg.family = ModelFamily::Qwen3Dense;
        cfg.max_sequence_length = 32768;
        cfg.shared_session_mode = true;
        const auto d = ResolveKvQuantPolicy(cfg, quant_env);
        expect(!d.ok && d.error_message.find("Qwen3 shared sessions require BF16 KV") != std::string::npos,
               "shared Qwen3Dense must reject AILA_KV_QUANT=1");
    }
}

void clear_env(const char* name) {
#ifdef _WIN32
    _putenv_s(name, "");
#else
    unsetenv(name);
#endif
}

bool env_is_unset(const char* name) {
    return aila::env::read_string(name, "").empty();
}

void test_no_process_env_mutation() {
    clear_env("AILA_KV_QUANT");
    clear_env("AILA_KV_QUANT_FORMAT");

    KvQuantPolicyConfig cfg;
    cfg.family = ModelFamily::Qwen4Exp;
    cfg.max_sequence_length = 131072;
    cfg.shared_session_mode = false;
    const auto d1 = ResolveKvQuantPolicy(cfg, KvQuantEnvSnapshot::ReadFromEnv());
    expect(d1.ok && d1.use_int8_kv, "long-context Qwen4Exp selects INT8");
    expect(env_is_unset("AILA_KV_QUANT"), "AILA_KV_QUANT must remain unset");
    expect(env_is_unset("AILA_KV_QUANT_FORMAT"), "AILA_KV_QUANT_FORMAT must remain unset");

    cfg.shared_session_mode = true;
    cfg.allow_quantized_kv = true;
    const auto d2 = ResolveKvQuantPolicy(cfg, KvQuantEnvSnapshot::ReadFromEnv());
    expect(d2.ok && d2.use_int8_kv, "shared Qwen4Exp allow_quantized_kv selects INT8");
    expect(env_is_unset("AILA_KV_QUANT"), "AILA_KV_QUANT must still remain unset");
    expect(env_is_unset("AILA_KV_QUANT_FORMAT"), "AILA_KV_QUANT_FORMAT must still remain unset");
}

void set_env_var(const char* name, const char* value) {
#ifdef _WIN32
    _putenv_s(name, value ? value : "");
#else
    if (value && value[0] != '\0') {
        setenv(name, value, 1);
    } else {
        unsetenv(name);
    }
#endif
}

void test_build_execution_policy_overrides() {
    clear_env("AILA_KV_QUANT");
    clear_env("AILA_VLM_KV_QUANT");
    clear_env("AILA_KV_QUANT_FORMAT");

    expect(std::string(aila::lifecycle::KvQuantScopeEnvForFamily(ModelFamily::Qwen35Hybrid)) ==
               "AILA_VLM_KV_QUANT",
           "Qwen35Hybrid scope env must be AILA_VLM_KV_QUANT");
    expect(aila::lifecycle::KvQuantScopeEnvForFamily(ModelFamily::Qwen4Exp) == nullptr,
           "Qwen4Exp scope env must be nullptr");

    KvQuantPolicyConfig cfg;
    cfg.family = ModelFamily::Qwen4Exp;
    cfg.max_sequence_length = 32768;
    cfg.shared_session_mode = true;
    cfg.allow_quantized_kv = true;

    const auto ov = aila::lifecycle::BuildExecutionPolicyOverrides(cfg);
    expect(ov.kv_quant.has_value() && *ov.kv_quant == true,
           "BuildExecutionPolicyOverrides must request kv_quant for shared Qwen4Exp allow_quantized_kv=true");
    expect(ov.kv_quant_int8.has_value() && *ov.kv_quant_int8 == true,
           "BuildExecutionPolicyOverrides must request kv_quant_int8 for shared Qwen4Exp allow_quantized_kv=true");

    const auto p_flag = aila::ExecutionPolicy::Resolve(
        ov, aila::lifecycle::KvQuantScopeEnvForFamily(cfg.family));
    expect(p_flag.kv_quant && p_flag.kv_quant_int8,
           "ExecutionPolicy::Resolve must honor flag overrides when env is unset");
    expect(env_is_unset("AILA_KV_QUANT"), "Resolve must not mutate AILA_KV_QUANT");

    // Explicit env AILA_KV_QUANT=0 must override allow_quantized_kv=true
    set_env_var("AILA_KV_QUANT", "0");
    const auto p_env = aila::ExecutionPolicy::Resolve(
        ov, aila::lifecycle::KvQuantScopeEnvForFamily(cfg.family));
    expect(!p_env.kv_quant,
           "Explicit AILA_KV_QUANT=0 must override BuildExecutionPolicyOverrides");
    clear_env("AILA_KV_QUANT");
}

}  // namespace

int main() {
    test_engine_mode_qwen4exp();
    test_shared_session_mode();
    test_no_process_env_mutation();
    test_build_execution_policy_overrides();
    std::cout << "KvQuantPolicyTests PASS\n";
    return 0;
}
