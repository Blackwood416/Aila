#pragma once

#include <filesystem>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace aila::runtime {

struct CaseInsensitiveLess {
    bool operator()(const std::wstring& left, const std::wstring& right) const noexcept;
};

using EnvironmentMap = std::map<std::wstring, std::wstring, CaseInsensitiveLess>;

// Explicit per-child environment update applied when launching a worker.
// When `value` is engaged, sets `name=*value`; when `std::nullopt`, unsets `name`.
struct EnvironmentDelta {
    std::string name;
    std::optional<std::string> value;

    static EnvironmentDelta Set(std::string var_name, std::string var_value) {
        return EnvironmentDelta{std::move(var_name), std::move(var_value)};
    }

    static EnvironmentDelta Unset(std::string var_name) {
        return EnvironmentDelta{std::move(var_name), std::nullopt};
    }
};

struct PosixIsolatedEnvironment {
    std::vector<std::string> entries;
    std::string path;
};

EnvironmentMap parse_environment_block(const std::vector<wchar_t>& block);

EnvironmentMap current_environment();

// True when `name` belongs to a GPU-runtime instrumentation family that the
// isolated worker must not inherit from its host process (XPTI/UR tracing
// layers, Level Zero sysman/metrics toggles, OpenCL ICD overrides). Hosts that
// need one of these forwarded can list it in AILA_WORKER_ENV_PASSTHROUGH.
bool is_scrubbed_runtime_variable(const std::wstring& name) noexcept;
bool is_scrubbed_runtime_variable(std::string_view name) noexcept;

std::filesystem::path system_root_directory();

std::vector<wchar_t> build_isolated_environment(
    const EnvironmentMap& inherited,
    const std::filesystem::path& runtime_directory,
    const std::filesystem::path& system_root,
    const std::vector<EnvironmentDelta>& deltas = {});

// Builds an isolated POSIX `envp`-compatible environment sharing
// `kScrubbedRuntimePrefixes` and the canonical `AILA_WORKER_ENV_PASSTHROUGH`
// tokenizer (`;` and `:` delimiters) with the Windows builder.
PosixIsolatedEnvironment build_isolated_posix_environment(
    const std::vector<std::string>& inherited_entries,
    const std::vector<EnvironmentDelta>& deltas = {});

PosixIsolatedEnvironment build_isolated_posix_environment(
    const std::vector<EnvironmentDelta>& deltas = {});

} // namespace aila::runtime
