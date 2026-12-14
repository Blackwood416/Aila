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

// CreateProcessW only inherits IDLE/BELOW_NORMAL without a priority flag and
// resets ABOVE_NORMAL/HIGH back to NORMAL; mirror the parent's class onto a
// suspended child process before resuming it.
void propagate_parent_priority(HANDLE child_process) noexcept;
#endif

std::optional<std::wstring> runtime_directory_override();

std::filesystem::path resolve_runtime_directory(
    const std::filesystem::path& proxy_module,
    const std::optional<std::wstring>& configured_value);

std::filesystem::path require_worker_executable(
    const std::filesystem::path& runtime_directory);

} // namespace aila::runtime
