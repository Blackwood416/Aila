#include "core/ExecutionPolicy.hpp"

#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace aila::env {
int g_q35_prefill_step_override = -1;
bool g_kv_quant_override = false;
} // namespace aila::env

namespace {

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

struct EnvGuard {
    std::vector<std::string> names;
    explicit EnvGuard(std::initializer_list<const char*> vars) {
        for (const char* v : vars) {
            names.emplace_back(v);
            set_env_var(v, "");
        }
        aila::env::g_q35_prefill_step_override = -1;
        aila::env::g_kv_quant_override = false;
    }
    ~EnvGuard() {
        for (const auto& v : names) {
            set_env_var(v.c_str(), "");
        }
        aila::env::g_q35_prefill_step_override = -1;
        aila::env::g_kv_quant_override = false;
    }
};

void expect(bool cond, const std::string& msg) {
    if (!cond) throw std::runtime_error("ExecutionPolicyTests FAILED: " + msg);
}

void test_defaults() {
    EnvGuard guard{
        "AILA_BF16_GEMV", "AILA_KV_QUANT", "AILA_VLM_KV_QUANT", "AILA_KV_QUANT_FORMAT",
        "AILA_BNB4_FUSED_PREFILL", "AILA_BNB4_GEMM_XMX", "AILA_BNB4_ONEDNN_MIN_M",
        "AILA_PROFILE_Q3_DECODE", "AILA_PROFILE_Q35_DECODE",
        "AILA_Q35_LINEAR_DELTA", "AILA_Q35_FORCE_HOST_GROUPED_LINEAR",
        "AILA_Q35_PREFILL_XMX", "AILA_Q35_PREFILL_STEP", "AILA_DEBUG_Q35_LAYER_DETAIL"
    };

    const auto p = aila::ExecutionPolicy::Resolve({}, "AILA_VLM_KV_QUANT");
    expect(p.bf16_gemv == true, "default bf16_gemv should be true");
    expect(p.kv_quant == false, "default kv_quant should be false");
    expect(p.kv_quant_int8 == false, "default kv_quant_int8 should be false");
    expect(p.bnb4_fused_prefill_mode == -1, "default bnb4_fused_prefill_mode should be -1");
    expect(!p.bnb4_gemm_xmx.has_value(), "default bnb4_gemm_xmx should be unset");
    expect(p.bnb4_onednn_min_m == 128, "default bnb4_onednn_min_m should be 128");
    expect(p.q3_profile_decode == false, "default q3_profile_decode should be false");
    expect(p.q3_profile_decode_every == 32, "default q3_profile_decode_every should be 32");
    expect(p.q35_linear_delta == true, "default q35_linear_delta should be true");
    expect(p.q35_force_host_grouped_linear == false, "default q35_force_host_grouped_linear should be false");
    expect(!p.q35_prefill_xmx.has_value(), "default q35_prefill_xmx should be unset");
    expect(p.q35_prefill_step == 64, "default q35_prefill_step should be 64");
    expect(p.q35_debug_layer_detail == -1, "default q35_debug_layer_detail should be -1");
}

void test_precedence_env_over_override_over_default() {
    EnvGuard guard{
        "AILA_BF16_GEMV", "AILA_KV_QUANT", "AILA_VLM_KV_QUANT", "AILA_KV_QUANT_FORMAT",
        "AILA_BNB4_FUSED_PREFILL", "AILA_BNB4_GEMM_XMX", "AILA_BNB4_ONEDNN_MIN_M",
        "AILA_Q35_FORCE_HOST_GROUPED_LINEAR", "AILA_Q35_PREFILL_XMX", "AILA_Q35_PREFILL_STEP",
        "AILA_PROFILE_Q35_DECODE_EVERY"
    };

    // 1. CLI overrides beat code defaults when env is unset
    aila::ExecutionPolicyOverrides ov{};
    ov.bf16_gemv = false;
    ov.kv_quant = true;
    ov.kv_quant_int8 = true;
    ov.bnb4_fused_prefill_mode = 1;
    ov.bnb4_gemm_xmx = true;
    ov.bnb4_onednn_min_m = 256;
    ov.q35_force_host_grouped_linear = true;
    ov.q35_prefill_xmx = false;
    ov.q35_prefill_step = 32;
    ov.q35_profile_decode_every = 8;

    const auto p_ov = aila::ExecutionPolicy::Resolve(ov, "AILA_VLM_KV_QUANT");
    expect(p_ov.bf16_gemv == false, "override bf16_gemv failed");
    expect(p_ov.kv_quant == true, "override kv_quant failed");
    expect(p_ov.kv_quant_int8 == true, "override kv_quant_int8 failed");
    expect(p_ov.bnb4_fused_prefill_mode == 1, "override bnb4_fused_prefill_mode failed");
    expect(p_ov.bnb4_gemm_xmx.has_value() && *p_ov.bnb4_gemm_xmx == true, "override bnb4_gemm_xmx failed");
    expect(p_ov.bnb4_onednn_min_m == 256, "override bnb4_onednn_min_m failed");
    expect(p_ov.q35_force_host_grouped_linear == true, "override q35_force_host_grouped_linear failed");
    expect(p_ov.q35_prefill_xmx.has_value() && *p_ov.q35_prefill_xmx == false, "override q35_prefill_xmx failed");
    expect(p_ov.q35_prefill_step == 32, "override q35_prefill_step failed");
    expect(p_ov.q35_profile_decode_every == 8, "override q35_profile_decode_every failed");

    // 2. Explicit env beats CLI overrides
    set_env_var("AILA_BF16_GEMV", "1");
    set_env_var("AILA_KV_QUANT", "0");
    set_env_var("AILA_KV_QUANT_FORMAT", "fp8");
    set_env_var("AILA_BNB4_FUSED_PREFILL", "0");
    set_env_var("AILA_BNB4_GEMM_XMX", "0");
    set_env_var("AILA_BNB4_ONEDNN_MIN_M", "64");
    set_env_var("AILA_Q35_FORCE_HOST_GROUPED_LINEAR", "0");
    set_env_var("AILA_Q35_PREFILL_XMX", "1");
    set_env_var("AILA_Q35_PREFILL_STEP", "128");
    set_env_var("AILA_PROFILE_Q35_DECODE_EVERY", "0"); // clamped to >= 1

    const auto p_env = aila::ExecutionPolicy::Resolve(ov, "AILA_VLM_KV_QUANT");
    expect(p_env.bf16_gemv == true, "env must override CLI bf16_gemv");
    expect(p_env.kv_quant == false, "env AILA_KV_QUANT=0 must override CLI kv_quant");
    expect(p_env.kv_quant_int8 == false, "env AILA_KV_QUANT_FORMAT=fp8 must override CLI kv_quant_int8");
    expect(p_env.bnb4_fused_prefill_mode == 0, "env must override CLI bnb4_fused_prefill_mode");
    expect(p_env.bnb4_gemm_xmx.has_value() && *p_env.bnb4_gemm_xmx == false, "env must override CLI bnb4_gemm_xmx");
    expect(p_env.bnb4_onednn_min_m == 64, "env must override CLI bnb4_onednn_min_m");
    expect(p_env.q35_force_host_grouped_linear == false, "env must override CLI q35_force_host_grouped_linear");
    expect(p_env.q35_prefill_xmx.has_value() && *p_env.q35_prefill_xmx == true, "env must override CLI q35_prefill_xmx");
    expect(p_env.q35_prefill_step == 128, "env must override CLI q35_prefill_step");
    expect(p_env.q35_profile_decode_every == 1, "decode_every must clamp to >= 1");

    // 3. Scoped KV quant env beats global AILA_KV_QUANT
    set_env_var("AILA_VLM_KV_QUANT", "1");
    const auto p_scoped = aila::ExecutionPolicy::Resolve(ov, "AILA_VLM_KV_QUANT");
    expect(p_scoped.kv_quant == true, "scoped AILA_VLM_KV_QUANT=1 must beat AILA_KV_QUANT=0");
}

void test_legacy_global_overrides_fallback() {
    EnvGuard guard{"AILA_KV_QUANT", "AILA_VLM_KV_QUANT", "AILA_Q35_PREFILL_STEP"};
    aila::env::g_kv_quant_override = true;
    aila::env::g_q35_prefill_step_override = 48;

    const auto p = aila::ExecutionPolicy::Resolve({}, "AILA_VLM_KV_QUANT");
    expect(p.kv_quant == true, "legacy g_kv_quant_override should apply when env is unset");
    expect(p.q35_prefill_step == 48, "legacy g_q35_prefill_step_override should apply when env/CLI unset");

    // Explicit env still beats legacy globals in ExecutionPolicy::Resolve
    set_env_var("AILA_KV_QUANT", "0");
    set_env_var("AILA_Q35_PREFILL_STEP", "96");
    const auto p2 = aila::ExecutionPolicy::Resolve({}, "AILA_VLM_KV_QUANT");
    expect(p2.kv_quant == false, "explicit env AILA_KV_QUANT=0 must beat legacy g_kv_quant_override");
    expect(p2.q35_prefill_step == 96, "explicit env AILA_Q35_PREFILL_STEP must beat legacy override");
}

} // namespace

int main() {
    try {
        test_defaults();
        test_precedence_env_over_override_over_default();
        test_legacy_global_overrides_fallback();
        std::cout << "AilaExecutionPolicyTests: passed\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << ex.what() << "\n";
        return 1;
    }
}
