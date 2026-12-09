#pragma once

#ifdef _WIN32
#include <windows.h>
#endif

#include <filesystem>
#include <optional>
#include <string>

namespace aila::runtime {

#ifdef _WIN32
std::filesystem::path proxy_module_path(HMODULE module);
#endif

std::optional<std::wstring> runtime_directory_override();

std::filesystem::path resolve_runtime_directory(
    const std::filesystem::path& proxy_module,
    const std::optional<std::wstring>& configured_value);

std::filesystem::path require_worker_executable(
    const std::filesystem::path& runtime_directory);

} // namespace aila::runtime
