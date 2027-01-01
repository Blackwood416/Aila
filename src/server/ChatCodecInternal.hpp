#pragma once

#include "server/ChatCodec.hpp"
#include "server/ServerJson.hpp"

#include <json/json.h>

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <string>
#include <string_view>

namespace aila::server::chat_detail {

// Absolute protocol-floor ceiling for a request body and its rendered prompt.
// The per-request limit is ChatSettings::maxBodyBytes, which defaults to an
// auto context-scaled budget (2 MiB..32 MiB) and may be overridden explicitly
// in [64 KiB, 32 MiB].
inline constexpr size_t kProtocolMaxBodyBytes = 32 * 1024 * 1024;
inline constexpr size_t kMaxVisionBodyBytes = 64 * 1024 * 1024;
inline constexpr size_t kMaxSingleImageBytes = 16 * 1024 * 1024;
inline constexpr size_t kMinimumBodyBytes = 64 * 1024;
inline constexpr size_t kMaxMessages = 16384;
inline constexpr size_t kMaxTools = 512;
inline constexpr size_t kMaxToolDescriptionBytes = 131072;
inline constexpr size_t kMaxContentParts = 2048;
inline constexpr size_t kMaxIdentifierBytes = 128;
inline constexpr size_t kMaxToolCallIdBytes = 256;
inline constexpr size_t kMaxStopSequences = 4;
inline constexpr size_t kMaxStopSequenceBytes = 256;
inline constexpr size_t kMaxToolArgumentBytes = 4 * 1024 * 1024;
inline constexpr size_t kToolArgumentDeltaBytes = 4096;
inline constexpr size_t kMaxTextDeltaBytes = 8 * 1024;
inline constexpr size_t kErrorReserveBytes = 2048;
inline constexpr size_t kMinimumOutputBytes = 4096;
inline constexpr const char* kDoneFrame = "data: [DONE]\n\n";

[[noreturn]] void Invalid(const std::string& param, const std::string& message);
std::string SafeDiagnostic(std::string_view value, size_t maximum);
Json::Value ParseBody(std::string_view body, size_t maxBytes = kProtocolMaxBodyBytes);
void Fields(const Json::Value& object, std::initializer_list<std::string_view> allowed,
            const std::string& prefix = {});
std::string_view StringView(const Json::Value& value, const std::string& param, bool empty = true,
                            size_t maxBytes = kProtocolMaxBodyBytes);
std::string String(const Json::Value& value, const std::string& param, bool empty = true,
                   size_t maxBytes = kProtocolMaxBodyBytes);
std::string Identifier(const Json::Value& value, const std::string& param,
                       size_t maximum = kMaxIdentifierBytes);
std::string ToolCallId(const Json::Value& value, const std::string& param,
                       size_t maximum = kMaxToolCallIdBytes);
std::string ToolArguments(const Json::Value& value, const std::string& param);
std::string Trim(std::string_view text);
size_t LongestSuffixMatchingPrefix(std::string_view value, std::string_view marker);

} // namespace aila::server::chat_detail
