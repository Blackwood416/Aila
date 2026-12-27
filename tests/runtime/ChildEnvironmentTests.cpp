#include "runtime/ChildEnvironment.hpp"

#include <cstdlib>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using aila::runtime::EnvironmentDelta;
using aila::runtime::build_isolated_posix_environment;
using aila::runtime::is_scrubbed_runtime_variable;

void expect(bool cond, const char* msg) {
    if (!cond) {
        throw std::runtime_error(std::string("ChildEnvironmentTests FAILED: ") + msg);
    }
}

std::map<std::string, std::string> parse_env_entries(const std::vector<std::string>& entries) {
    std::map<std::string, std::string> out;
    for (const auto& entry : entries) {
        const size_t eq = entry.find('=');
        expect(eq != std::string::npos && eq > 0, "env entry must have KEY=VALUE format");
        out[entry.substr(0, eq)] = entry.substr(eq + 1);
    }
    return out;
}

class ScopedEnvVar {
public:
    ScopedEnvVar(std::string name, const char* value) : name_(std::move(name)) {
#ifdef _WIN32
        char* cur = nullptr;
        size_t len = 0;
        if (_dupenv_s(&cur, &len, name_.c_str()) == 0 && cur != nullptr) {
            had_original_ = true;
            original_ = cur;
            free(cur);
        } else if (cur != nullptr) {
            free(cur);
        }
        _putenv_s(name_.c_str(), value != nullptr ? value : "");
#else
        if (const char* cur = std::getenv(name_.c_str())) {
            had_original_ = true;
            original_ = cur;
        }
        if (value != nullptr) {
            setenv(name_.c_str(), value, 1);
        } else {
            unsetenv(name_.c_str());
        }
#endif
    }
    ~ScopedEnvVar() {
#ifdef _WIN32
        _putenv_s(name_.c_str(), had_original_ ? original_.c_str() : "");
#else
        if (had_original_) {
            setenv(name_.c_str(), original_.c_str(), 1);
        } else {
            unsetenv(name_.c_str());
        }
#endif
    }
private:
    std::string name_;
    bool had_original_ = false;
    std::string original_;
};

void test_scrubbed_prefixes() {
    expect(is_scrubbed_runtime_variable("LD_PRELOAD"), "LD_ should be scrubbed");
    expect(is_scrubbed_runtime_variable("DYLD_INSERT_LIBRARIES"), "DYLD_ should be scrubbed");
    expect(is_scrubbed_runtime_variable("XPTI_FRAMEWORK_DISPATCHER"), "XPTI_ should be scrubbed");
    expect(is_scrubbed_runtime_variable("xpti_trace_enable"), "case-insensitive XPTI_ should be scrubbed");
    expect(is_scrubbed_runtime_variable("UR_ENABLE_LAYERS"), "UR_ should be scrubbed");
    expect(is_scrubbed_runtime_variable("ZES_ENABLE_SYSMAN"), "ZES_ should be scrubbed");
    expect(is_scrubbed_runtime_variable("ZET_ENABLE_METRICS"), "ZET_ should be scrubbed");
    expect(is_scrubbed_runtime_variable("SYCL_CACHE_PERSISTENT"), "SYCL_CACHE_ should be scrubbed");
    expect(is_scrubbed_runtime_variable("OCL_ICD_FILENAMES"), "OCL_ICD_ should be scrubbed");
    expect(is_scrubbed_runtime_variable("ZE_ENABLE_VALIDATION_LAYER"), "ZE_ENABLE_ should be scrubbed");
    expect(is_scrubbed_runtime_variable("ZE_ENABLE_API_TRACING_EXP"), "ZE_ENABLE_ should be scrubbed");
    expect(is_scrubbed_runtime_variable("__KMP_REGISTERED_LIB_1"), "__KMP_REGISTERED_LIB_ should be scrubbed");

    expect(!is_scrubbed_runtime_variable("PATH"), "PATH must not be scrubbed");
    expect(!is_scrubbed_runtime_variable("HOME"), "HOME must not be scrubbed");
    expect(!is_scrubbed_runtime_variable("USER"), "USER must not be scrubbed");
    expect(!is_scrubbed_runtime_variable("CUSTOM_APP_VAR"), "unrelated var must not be scrubbed");
}

void test_explicit_inherited_and_passthrough_delimiters() {
    // Test both ';' and ':' delimiters and case-insensitive matching.
    const std::vector<std::string> inherited = {
        "PATH=/usr/bin:/bin",
        "HOME=/home/test",
        "XPTI_TRACE_ENABLE=1",
        "UR_ENABLE_LAYERS=UR_LAYER_FULL_VALIDATION",
        "ZES_ENABLE_SYSMAN=1",
        "SYCL_CACHE_PERSISTENT=1",
        "AILA_WORKER_ENV_PASSTHROUGH=xpti_trace_enable;ZES_ENABLE_SYSMAN:SYCL_CACHE_PERSISTENT",
        "REMOVE_ME=old",
    };

    const std::vector<EnvironmentDelta> deltas = {
        EnvironmentDelta::Set("ONEAPI_DEVICE_SELECTOR", "level_zero:0"),
        EnvironmentDelta::Set("AILA_INIT_WARMUP", "0"),
        EnvironmentDelta::Set("AILA_INIT_WARMUP", "1"),  // later delta wins
        EnvironmentDelta::Unset("REMOVE_ME"),
        EnvironmentDelta::Unset("ZES_ENABLE_SYSMAN"),  // explicit unset beats passthrough
    };

    const auto isolated = build_isolated_posix_environment(inherited, deltas);
    const auto env_map = parse_env_entries(isolated.entries);

    expect(isolated.path == "/usr/bin:/bin", "PATH captured in PosixIsolatedEnvironment::path");
    expect(env_map.count("UR_ENABLE_LAYERS") == 0, "unlisted scrubbed var must be stripped");
    expect(env_map.count("XPTI_TRACE_ENABLE") == 1 && env_map.at("XPTI_TRACE_ENABLE") == "1",
           "semicolon-delimited case-insensitive passthrough var must be preserved");
    expect(env_map.count("SYCL_CACHE_PERSISTENT") == 1 && env_map.at("SYCL_CACHE_PERSISTENT") == "1",
           "colon-delimited passthrough var must be preserved");
    expect(env_map.count("ZES_ENABLE_SYSMAN") == 0,
           "explicit Unset delta must remove passthrough var");
    expect(env_map.count("REMOVE_ME") == 0, "Unset delta must remove inherited var");
    expect(env_map.count("HOME") == 1 && env_map.at("HOME") == "/home/test",
           "unrelated inherited var preserved");
    expect(env_map.count("ONEAPI_DEVICE_SELECTOR") == 1 &&
               env_map.at("ONEAPI_DEVICE_SELECTOR") == "level_zero:0",
           "Set delta injected into child");
    expect(env_map.count("AILA_INIT_WARMUP") == 1 &&
               env_map.at("AILA_INIT_WARMUP") == "1",
           "later Set delta overrides earlier delta");
}

void test_ambient_posix_env_not_mutated() {
#ifndef _WIN32
    ScopedEnvVar guard_xpti("XPTI_TRACE_ENABLE", "1");
    ScopedEnvVar guard_user("MY_APP_NORMAL_VAR", "inherited_val");
    ScopedEnvVar guard_unset("MY_APP_UNSET_TARGET", "will_be_removed");
    ScopedEnvVar guard_sel("ONEAPI_DEVICE_SELECTOR", nullptr);

    const std::vector<EnvironmentDelta> deltas = {
        EnvironmentDelta::Set("ONEAPI_DEVICE_SELECTOR", "level_zero:0"),
        EnvironmentDelta::Unset("MY_APP_UNSET_TARGET"),
    };

    const auto isolated = build_isolated_posix_environment(deltas);
    const auto env_map = parse_env_entries(isolated.entries);

    expect(env_map.count("XPTI_TRACE_ENABLE") == 0, "scrubbed ambient var stripped");
    expect(env_map.count("MY_APP_NORMAL_VAR") == 1 &&
               env_map.at("MY_APP_NORMAL_VAR") == "inherited_val",
           "normal ambient var preserved");
    expect(env_map.count("MY_APP_UNSET_TARGET") == 0, "unset delta removed var from child");
    expect(env_map.count("ONEAPI_DEVICE_SELECTOR") == 1 &&
               env_map.at("ONEAPI_DEVICE_SELECTOR") == "level_zero:0",
           "set delta added var to child");

    // Verify parent process environment was NOT mutated.
    expect(std::getenv("ONEAPI_DEVICE_SELECTOR") == nullptr,
           "parent ONEAPI_DEVICE_SELECTOR must not be mutated");
    expect(std::getenv("MY_APP_UNSET_TARGET") != nullptr &&
               std::string(std::getenv("MY_APP_UNSET_TARGET")) == "will_be_removed",
           "parent MY_APP_UNSET_TARGET must not be mutated");
    expect(std::getenv("XPTI_TRACE_ENABLE") != nullptr &&
               std::string(std::getenv("XPTI_TRACE_ENABLE")) == "1",
           "parent XPTI_TRACE_ENABLE must not be mutated");
#endif
}

}  // namespace

int main() {
    test_scrubbed_prefixes();
    test_explicit_inherited_and_passthrough_delimiters();
    test_ambient_posix_env_not_mutated();
    std::cout << "ChildEnvironmentTests PASS\n";
    return 0;
}
