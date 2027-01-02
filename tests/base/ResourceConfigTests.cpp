#include "../TestCommon.hpp"
#include "base/ConfigTier.hpp"
#include "base/EnvUtils.hpp"
#include "base/ResourceConfig.hpp"

#include <iostream>
#include <optional>
#include <string>

namespace {

using aila::ConfigTier;
using aila::ConfigTierToString;
using aila::ParseConfigTier;
using aila::test::ScopedEnv;
using aila::test::require;

void TestConfigTierRoundTrip() {
    require(ConfigTierToString(ConfigTier::Standard) == "standard", "Standard tier name");
    require(ConfigTierToString(ConfigTier::Experimental) == "experimental", "Experimental tier name");
    require(ConfigTierToString(ConfigTier::Test) == "test", "Test tier name");

    ConfigTier parsed = ConfigTier::Experimental;
    require(ParseConfigTier("standard", &parsed) && parsed == ConfigTier::Standard, "parse standard");
    require(ParseConfigTier("experimental", &parsed) && parsed == ConfigTier::Experimental, "parse experimental");
    require(ParseConfigTier("test", &parsed) && parsed == ConfigTier::Test, "parse test");
    require(!ParseConfigTier("unknown", &parsed), "reject invalid tier");
    require(!ParseConfigTier("standard", nullptr), "reject null out pointer");
}

void TestVramReservePrecedenceAndDeprecation() {
    aila::config::SetDeprecationLoggingEnabledForTests(false);
    aila::config::ResetDeprecatedEnvLogForTests();

    ScopedEnv g("AILA_VRAM_RESERVE_MB", std::nullopt);
    ScopedEnv l("AILA_ML5_VRAM_RESERVE_MB", std::nullopt);

    require(!aila::config::HasExplicitVramReserveMb("AILA_ML5_VRAM_RESERVE_MB"),
            "no explicit vram reserve when unset");
    require(aila::config::ResolveVramReserveMb(950, "AILA_ML5_VRAM_RESERVE_MB") == 950,
            "default vram reserve fallback");
    require(aila::config::DeprecatedEnvLogCountForTests() == 0, "no deprecation log on default");

    {
        ScopedEnv legacyOnly("AILA_ML5_VRAM_RESERVE_MB", std::string("1200"));
        require(aila::config::HasExplicitVramReserveMb("AILA_ML5_VRAM_RESERVE_MB"),
                "legacy alias counts as explicit");
        require(aila::config::ResolveVramReserveMb(950, "AILA_ML5_VRAM_RESERVE_MB") == 1200,
                "legacy alias resolves when canonical unset");
        require(aila::config::DeprecatedEnvLogCountForTests() == 1,
                "legacy alias records one deprecation entry");
        // Calling again must deduplicate.
        require(aila::config::ResolveVramReserveMb(950, "AILA_ML5_VRAM_RESERVE_MB") == 1200,
                "legacy alias repeat call");
        require(aila::config::DeprecatedEnvLogCountForTests() == 1,
                "deprecation log deduplicates repeated legacy reads");

        // Canonical overrides legacy alias.
        ScopedEnv canonical("AILA_VRAM_RESERVE_MB", std::string("1800"));
        require(aila::config::ResolveVramReserveMb(950, "AILA_ML5_VRAM_RESERVE_MB") == 1800,
                "canonical global key must win over legacy alias");
    }

    {
        ScopedEnv zeroVal("AILA_VRAM_RESERVE_MB", std::string("0"));
        require(aila::config::ResolveVramReserveMb(1400, "AILA_Q35_VRAM_RESERVE_MB") == 0,
                "explicit 0 MiB reserve must be honored");
    }
}

void TestCpuThreadsAndCorePartitionPrecedence() {
    aila::config::SetDeprecationLoggingEnabledForTests(false);
    aila::config::ResetDeprecatedEnvLogForTests();

    ScopedEnv g("AILA_CPU_THREADS", std::nullopt);
    ScopedEnv mg("AILA_MG_CPU_THREADS", std::nullopt);
    ScopedEnv cb("AILA_CPU_CORE_BASE", std::nullopt);
    ScopedEnv cc("AILA_CPU_CORE_COUNT", std::nullopt);
    ScopedEnv qcb("AILA_Q4E_CPU_CORE_BASE", std::nullopt);
    ScopedEnv qcc("AILA_Q4E_CPU_CORE_COUNT", std::nullopt);
    ScopedEnv cpin("AILA_CPU_POOL_PIN", std::nullopt);
    ScopedEnv qpin("AILA_Q4E_CPU_POOL_PIN", std::nullopt);
    ScopedEnv cspin("AILA_CPU_POOL_SPIN_US", std::nullopt);
    ScopedEnv qspin("AILA_Q4E_CPU_POOL_SPIN_US", std::nullopt);

    require(aila::config::ResolveCpuThreads(8, "AILA_MG_CPU_THREADS") == 8, "default cpu threads");
    require(aila::config::ResolveCpuCoreBase() == 0 && aila::config::ResolveCpuCoreCount() == 0,
            "default core partition");
    require(aila::config::ResolveCpuPoolPin(), "default pool pin is true");
    require(aila::config::ResolveCpuPoolSpinUs() == 500, "default pool spin is 500us");

    {
        ScopedEnv legacyThreads("AILA_MG_CPU_THREADS", std::string("12"));
        ScopedEnv legacyBase("AILA_Q4E_CPU_CORE_BASE", std::string("4"));
        ScopedEnv legacyCount("AILA_Q4E_CPU_CORE_COUNT", std::string("8"));
        ScopedEnv legacyPin("AILA_Q4E_CPU_POOL_PIN", std::string("0"));
        ScopedEnv legacySpin("AILA_Q4E_CPU_POOL_SPIN_US", std::string("1200"));
        require(aila::config::ResolveCpuThreads(8, "AILA_MG_CPU_THREADS") == 12, "legacy cpu threads");
        require(aila::config::ResolveCpuCoreBase() == 4, "legacy core base");
        require(aila::config::ResolveCpuCoreCount() == 8, "legacy core count");
        require(!aila::config::ResolveCpuPoolPin(), "legacy pool pin off");
        require(aila::config::ResolveCpuPoolSpinUs() == 1200, "legacy pool spin");

        ScopedEnv globalThreads("AILA_CPU_THREADS", std::string("6"));
        ScopedEnv globalBase("AILA_CPU_CORE_BASE", std::string("2"));
        ScopedEnv globalCount("AILA_CPU_CORE_COUNT", std::string("6"));
        ScopedEnv globalPin("AILA_CPU_POOL_PIN", std::string("1"));
        ScopedEnv globalSpin("AILA_CPU_POOL_SPIN_US", std::string("250"));
        require(aila::config::ResolveCpuThreads(8, "AILA_MG_CPU_THREADS") == 6, "global cpu threads wins");
        require(aila::config::ResolveCpuCoreBase() == 2, "global core base wins");
        require(aila::config::ResolveCpuCoreCount() == 6, "global core count wins");
        require(aila::config::ResolveCpuPoolPin(), "global pool pin wins");
        require(aila::config::ResolveCpuPoolSpinUs() == 250, "global pool spin wins");
    }
}

void TestPrefillChunkAndHostRamAndOffload() {
    aila::config::SetDeprecationLoggingEnabledForTests(false);
    aila::config::ResetDeprecatedEnvLogForTests();

    ScopedEnv gChunk("AILA_PREFILL_CHUNK", std::nullopt);
    ScopedEnv ml5Chunk("AILA_ML5_PREFILL_CHUNK", std::nullopt);
    ScopedEnv q35Chunk("AILA_Q35_PREFILL_CHUNK", std::nullopt);
    ScopedEnv ram("AILA_HOST_RAM_BUDGET_MB", std::nullopt);
    ScopedEnv gl("AILA_GPU_LAYERS", std::nullopt);
    ScopedEnv mgl("AILA_MG_GPU_LAYERS", std::nullopt);
    ScopedEnv sv("AILA_SKIP_VISION", std::nullopt);
    ScopedEnv qsv("AILA_Q4E_SKIP_VISION", std::nullopt);
    ScopedEnv lp("AILA_HOST_ARENA_LARGE_PAGES", std::nullopt);
    ScopedEnv mlp("AILA_ML5_HOST_ARENA_LARGE_PAGES", std::nullopt);

    require(aila::config::ResolvePrefillChunkSize(128, "AILA_ML5_PREFILL_CHUNK") == 128,
            "default prefill chunk");
    {
        ScopedEnv q35Only("AILA_Q35_PREFILL_CHUNK", std::string("384"));
        require(aila::config::ResolvePrefillChunkSize(128, "AILA_ML5_PREFILL_CHUNK") == 384,
                "historical AILA_Q35_PREFILL_CHUNK still acts as fallback");
        ScopedEnv ml5Specific("AILA_ML5_PREFILL_CHUNK", std::string("1024"));
        require(aila::config::ResolvePrefillChunkSize(128, "AILA_ML5_PREFILL_CHUNK") == 1024,
                "backend-specific legacy prefill chunk beats Q35 fallback");
        ScopedEnv globalChunk("AILA_PREFILL_CHUNK", std::string("2048"));
        require(aila::config::ResolvePrefillChunkSize(128, "AILA_ML5_PREFILL_CHUNK") == 2048,
                "global AILA_PREFILL_CHUNK beats all legacy chunk keys");
    }

    require(aila::config::ResolveHostRamBudgetMb() == 0, "default host ram budget is 0 (auto)");
    require(aila::config::ApplyHostRamBudgetBytes(16ULL << 30) == (16ULL << 30), "unbounded budget");
    {
        ScopedEnv ramCap("AILA_HOST_RAM_BUDGET_MB", std::string("8192"));
        require(aila::config::ResolveHostRamBudgetMb() == 8192, "explicit host ram budget");
        require(aila::config::ApplyHostRamBudgetBytes(16ULL << 30) == (8192ULL << 20),
                "host ram budget clamps larger detected RAM");
        require(aila::config::ApplyHostRamBudgetBytes(4096ULL << 20) == (4096ULL << 20),
                "host ram budget preserves smaller detected RAM");
    }

    require(aila::config::ResolveGpuLayers(-1, "AILA_MG_GPU_LAYERS") == -1, "default gpu layers");
    {
        ScopedEnv legacyGl("AILA_MG_GPU_LAYERS", std::string("12"));
        require(aila::config::ResolveGpuLayers(-1, "AILA_MG_GPU_LAYERS") == 12, "legacy gpu layers");
        ScopedEnv globalGl("AILA_GPU_LAYERS", std::string("0"));
        require(aila::config::ResolveGpuLayers(-1, "AILA_MG_GPU_LAYERS") == 0, "global gpu layers 0 honored");
    }

    require(!aila::config::ResolveSkipVision("AILA_Q4E_SKIP_VISION"), "default skip vision false");
    {
        ScopedEnv legacySv("AILA_Q4E_SKIP_VISION", std::string("1"));
        require(aila::config::ResolveSkipVision("AILA_Q4E_SKIP_VISION"), "legacy skip vision");
        ScopedEnv globalSv("AILA_SKIP_VISION", std::string("0"));
        require(!aila::config::ResolveSkipVision("AILA_Q4E_SKIP_VISION"), "global skip vision overrides");
    }

    require(aila::config::ResolveHostArenaLargePages(true, "AILA_ML5_HOST_ARENA_LARGE_PAGES"),
            "default large pages true");
    {
        ScopedEnv legacyLp("AILA_ML5_HOST_ARENA_LARGE_PAGES", std::string("0"));
        require(!aila::config::ResolveHostArenaLargePages(true, "AILA_ML5_HOST_ARENA_LARGE_PAGES"),
                "legacy large pages false");
        ScopedEnv globalLp("AILA_HOST_ARENA_LARGE_PAGES", std::string("1"));
        require(aila::config::ResolveHostArenaLargePages(false, "AILA_ML5_HOST_ARENA_LARGE_PAGES"),
                "global large pages overrides");
    }
}

void TestReadIntRawStrict() {
    ScopedEnv unset("AILA_TEST_INT_RAW", std::nullopt);
    require(aila::env::read_int_raw("AILA_TEST_INT_RAW", 42) == 42, "unset returns default");

    {
        ScopedEnv empty("AILA_TEST_INT_RAW", std::string(""));
        require(aila::env::read_int_raw("AILA_TEST_INT_RAW", 42) == 42, "empty returns default");
    }
    {
        ScopedEnv bad("AILA_TEST_INT_RAW", std::string("abc"));
        require(aila::env::read_int_raw("AILA_TEST_INT_RAW", 42) == 42, "non-numeric returns default");
    }
    {
        ScopedEnv trailing("AILA_TEST_INT_RAW", std::string("12ms"));
        require(aila::env::read_int_raw("AILA_TEST_INT_RAW", 42) == 42, "trailing garbage returns default");
    }
    {
        ScopedEnv zero("AILA_TEST_INT_RAW", std::string("0"));
        require(aila::env::read_int_raw("AILA_TEST_INT_RAW", 42) == 0, "zero honored");
    }
    {
        ScopedEnv neg("AILA_TEST_INT_RAW", std::string("-7"));
        require(aila::env::read_int_raw("AILA_TEST_INT_RAW", 42) == -7, "negative honored");
    }
    {
        ScopedEnv padded("AILA_TEST_INT_RAW", std::string("  19 \t"));
        require(aila::env::read_int_raw("AILA_TEST_INT_RAW", 42) == 19, "surrounding whitespace honored");
    }
    {
        ScopedEnv overflow("AILA_TEST_INT_RAW", std::string("99999999999999999999"));
        require(aila::env::read_int_raw("AILA_TEST_INT_RAW", 42) == 42, "overflow returns default");
    }
}

} // namespace

int main() {
    TestConfigTierRoundTrip();
    TestVramReservePrecedenceAndDeprecation();
    TestCpuThreadsAndCorePartitionPrecedence();
    TestPrefillChunkAndHostRamAndOffload();
    TestReadIntRawStrict();
    std::cout << "AilaResourceConfigTests PASSED\n";
    return 0;
}
