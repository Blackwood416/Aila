#include "utils/EnvUtils.hpp"
#include "utils/DxgiMemory.hpp"
#include "memory/KVCache.hpp"

#include <cstdlib>
#include <iostream>

namespace aila::env {
int g_q35_prefill_step_override = -1;
bool g_kv_quant_override = false;
}

namespace {

struct TestResults {
    int passed = 0;
    int failed = 0;
};

void expect_true(
    TestResults& results,
    bool value,
    const char* expression,
    const char* file,
    int line) {
    if (value) {
        ++results.passed;
        return;
    }
    ++results.failed;
    std::cerr << file << ':' << line << ": expected " << expression << '\n';
}

#define AILA_EXPECT_TRUE(results, expression) \
    expect_true((results), (expression), #expression, __FILE__, __LINE__)

void set_env_var(const char* name, const char* value) {
#ifdef _WIN32
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}

void unset_env_var(const char* name) {
#ifdef _WIN32
    _putenv_s(name, "");
#else
    unsetenv(name);
#endif
}

void clear_kv_env() {
    unset_env_var("AILA_KV_QUANT");
    unset_env_var("AILA_ASR_KV_QUANT");
    unset_env_var("AILA_TTS_KV_QUANT");
    unset_env_var("AILA_VLM_KV_QUANT");
    aila::env::g_kv_quant_override = false;
}

void scoped_kv_quant_defaults_to_global_off(TestResults& results) {
    clear_kv_env();
    AILA_EXPECT_TRUE(
        results,
        !aila::env::read_scoped_kv_quant("AILA_VLM_KV_QUANT"));
}

void scoped_kv_quant_inherits_global_on(TestResults& results) {
    clear_kv_env();
    set_env_var("AILA_KV_QUANT", "1");
    AILA_EXPECT_TRUE(
        results,
        aila::env::read_scoped_kv_quant("AILA_VLM_KV_QUANT"));
}

void scoped_kv_quant_can_disable_global_on(TestResults& results) {
    clear_kv_env();
    set_env_var("AILA_KV_QUANT", "1");
    set_env_var("AILA_VLM_KV_QUANT", "0");
    AILA_EXPECT_TRUE(
        results,
        !aila::env::read_scoped_kv_quant("AILA_VLM_KV_QUANT"));
}

void scoped_kv_quant_can_enable_global_off(TestResults& results) {
    clear_kv_env();
    set_env_var("AILA_KV_QUANT", "0");
    set_env_var("AILA_VLM_KV_QUANT", "1");
    AILA_EXPECT_TRUE(
        results,
        aila::env::read_scoped_kv_quant("AILA_VLM_KV_QUANT"));
}

void scoped_kv_quant_can_disable_cli_global_override(TestResults& results) {
    clear_kv_env();
    aila::env::g_kv_quant_override = true;
    set_env_var("AILA_ASR_KV_QUANT", "0");
    AILA_EXPECT_TRUE(
        results,
        !aila::env::read_scoped_kv_quant("AILA_ASR_KV_QUANT"));
}

void default_kv_cache_honors_cli_global_override(TestResults& results) {
    clear_kv_env();
    set_env_var("AILA_KV_QUANT", "0");
    aila::env::g_kv_quant_override = true;

    Qwen3Config config;
    config.num_hidden_layers = 0;
    config.num_key_value_heads = 1;
    config.head_dim = 1;

    Context ctx;
    KVCache cache;
    cache.init(ctx, config, 1);
    AILA_EXPECT_TRUE(results, cache.quantized());
}

void local_vram_selector_unit_tests(TestResults& results) {
    using aila::detail::ParseLevelZeroDeviceIndex;
    using aila::detail::SelectSysmanCandidateIndex;
    using aila::detail::SysmanVramCandidate;

    AILA_EXPECT_TRUE(results, ParseLevelZeroDeviceIndex("level_zero:0") == 0);
    AILA_EXPECT_TRUE(results, ParseLevelZeroDeviceIndex("level_zero:1") == 1);
    AILA_EXPECT_TRUE(results, ParseLevelZeroDeviceIndex("level_zero:gpu:2") == 2);
    AILA_EXPECT_TRUE(results, ParseLevelZeroDeviceIndex("opencl:cpu, level_zero:1") == 1);
    AILA_EXPECT_TRUE(results, ParseLevelZeroDeviceIndex("level_zero:gpu") == -1);
    AILA_EXPECT_TRUE(results, ParseLevelZeroDeviceIndex(nullptr) == -1);
    AILA_EXPECT_TRUE(results, ParseLevelZeroDeviceIndex("opencl:0") == -1);

    const std::vector<SysmanVramCandidate> candidates = {
        {"0000:03:00.0", 16ULL << 30, true},
        {"0000:00:02.0", 0ULL, false},
    };
    AILA_EXPECT_TRUE(results, SelectSysmanCandidateIndex(candidates, "0000:03:00.0", nullptr, nullptr) == 0);
    AILA_EXPECT_TRUE(results, SelectSysmanCandidateIndex(candidates, "0000:00:02.0", nullptr, nullptr) == -1);
    AILA_EXPECT_TRUE(results, SelectSysmanCandidateIndex(candidates, nullptr, "level_zero:0", nullptr) == 0);
    AILA_EXPECT_TRUE(results, SelectSysmanCandidateIndex(candidates, nullptr, "level_zero:1", nullptr) == -1);
    AILA_EXPECT_TRUE(results, SelectSysmanCandidateIndex(candidates, nullptr, nullptr, "0") == 0);
    AILA_EXPECT_TRUE(results, SelectSysmanCandidateIndex(candidates, nullptr, nullptr, nullptr) == 0);
}

void local_vram_live_query_test(TestResults& results) {
#ifdef __linux__
    Context ctx;
    if (!ctx.queue().get_device().is_gpu()) return;
    const auto before = aila::QueryDxgiLocalVram();
    constexpr size_t kProbeBytes = 256ULL << 20;
    void* ptr = ctx.alloc_device(kProbeBytes);
    const auto after = aila::QueryDxgiLocalVram();
    ctx.free_device(ptr);
    if (!before.valid && !after.valid) {
        std::cout << "Live Sysman VRAM: unavailable (e.g. unprivileged i915 hides unallocated_size or non-discrete GPU); fail-closed verified.\n";
        return;
    }
    AILA_EXPECT_TRUE(results, before.valid);
    AILA_EXPECT_TRUE(results, before.dedicatedVideoMemoryBytes > 0);
    AILA_EXPECT_TRUE(results, before.budgetBytes > 0);
    AILA_EXPECT_TRUE(results, before.currentUsageBytes + before.availableBytes == before.budgetBytes);
    AILA_EXPECT_TRUE(results, after.valid);
    AILA_EXPECT_TRUE(results, after.currentUsageBytes >= before.currentUsageBytes + (200ULL << 20));
    AILA_EXPECT_TRUE(results, after.availableBytes + (200ULL << 20) <= before.availableBytes);
    std::cout << "Live Sysman VRAM: dedicated="
              << (before.dedicatedVideoMemoryBytes / (1024.0 * 1024.0))
              << " MB, used_before=" << (before.currentUsageBytes / (1024.0 * 1024.0))
              << " MB, used_after_256M=" << (after.currentUsageBytes / (1024.0 * 1024.0))
              << " MB\n";
#else
    (void)results;
#endif
}

}  // namespace

int main() {
    TestResults results;
    scoped_kv_quant_defaults_to_global_off(results);
    scoped_kv_quant_inherits_global_on(results);
    scoped_kv_quant_can_disable_global_on(results);
    scoped_kv_quant_can_enable_global_off(results);
    scoped_kv_quant_can_disable_cli_global_override(results);
    default_kv_cache_honors_cli_global_override(results);
    local_vram_selector_unit_tests(results);
    local_vram_live_query_test(results);
    clear_kv_env();

    std::cout << "AilaEnvUtilsTests: " << results.passed
              << " passed, " << results.failed << " failed\n";
    return results.failed == 0 ? 0 : 1;
}
