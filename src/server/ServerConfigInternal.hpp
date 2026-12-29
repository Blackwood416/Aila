#pragma once

#include "server/ServerConfig.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace aila::server::config_detail {

inline constexpr size_t kMaxConfigBytes = 256 * 1024;
inline constexpr size_t kMinBodyBytes = 64 * 1024;
inline constexpr size_t kMaxBodyBytes = 32 * 1024 * 1024;
inline constexpr size_t kDefaultAutoMinBodyBytes = 2 * 1024 * 1024;
inline constexpr size_t kMinOutputBytes = 4096;
inline constexpr size_t kMaxOutputBytes = 256 * 1024 * 1024;
inline constexpr size_t kDefaultAutoMinOutputBytes = 256 * 1024;
inline constexpr uint32_t kMaxConfiguredMaxNewTokens = aila::ipc::v2::kExtendedMaxGeneratedTokensV2;
inline constexpr uint64_t kMinRequestTimeoutMs = 1000;
inline constexpr uint64_t kMaxRequestTimeoutMs = 86400000;
inline constexpr uint64_t kMinStreamStallMs = 100;
inline constexpr uint64_t kMaxStreamStallMs = 300000;
inline constexpr uint64_t kMinStreamBufferBytes = 32768;
inline constexpr uint64_t kMaxStreamBufferBytes = 16 * 1024 * 1024;

inline bool IsValidRequestTimeoutMs(uint64_t value) noexcept {
    return value == 0 || (value >= kMinRequestTimeoutMs && value <= kMaxRequestTimeoutMs);
}

[[noreturn]] void InvalidParam(const std::string& param, const std::string& message);
bool HasNonWhitespace(std::string_view text) noexcept;
bool IsReservedRestartEnvKey(std::string_view key) noexcept;
bool IsValidDeviceSelector(std::string_view value) noexcept;
std::vector<std::string> ParsePdDeviceSelectors(std::string_view value, std::string_view flagName);
bool IsValidPdDevicesSpec(std::string_view value, std::string_view flagName) noexcept;

} // namespace aila::server::config_detail
