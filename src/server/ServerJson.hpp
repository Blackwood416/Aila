#pragma once

#include <cstddef>
#include <string>
#include <string_view>

namespace Json {
class Value;
}

namespace aila::server {

// Returns a UTF-8 scalar's byte length, 0 for a valid incomplete trailing sequence,
// or -1 for an invalid sequence (rejecting surrogates, overlong encodings, and > U+10FFFF).
int ScalarLength(std::string_view value, size_t offset) noexcept;

// Returns true iff every byte in `value` forms valid UTF-8 scalar values.
bool ValidUtf8(std::string_view value) noexcept;

// Recursively verifies that all string values and object member names are valid UTF-8
// and that all real numbers are finite; throws ApiError(400, "invalid_json", ...) on failure.
void ValidateJsonScalars(const Json::Value& value);

struct StrictJsonParseOptions {
    size_t maxBytes = 0;
    int stackLimit = 64;
    std::string_view tooLargeMessage = "Request body exceeds maximum allowed size";
    std::string_view invalidUtf8Message = "Request body must be a UTF-8 JSON object";
    std::string_view syntaxErrorMessage = "Request body must contain valid JSON strings, numbers and structure";
    std::string_view structureLimitMessage = "Request body exceeds the JSON structure limits";
    std::string_view invalidObjectMessage = "Request body must be one strict JSON object without duplicate keys";
};

// Two-pass strict JSON object parser:
//   1. Byte ceiling (413) + UTF-8 validation (400) + simdjson full RFC-8259 grammar check (400).
//   2. JsonCpp strict object parse rejecting comments, trailing commas, single quotes,
//      numeric keys, duplicate keys after unescaping, special floats, BOM, and exceeding stackLimit.
//   3. Recursive scalar UTF-8 and finite-float validation.
Json::Value ParseStrictJsonObject(std::string_view body, const StrictJsonParseOptions& options);

// Compact UTF-8 JSON serializer with comments disabled and special floats disallowed.
std::string JsonText(const Json::Value& value);

} // namespace aila::server
