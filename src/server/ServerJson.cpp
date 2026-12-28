#include "server/ServerJson.hpp"

#include "server/ChatCodec.hpp"

#include <json/json.h>
#include <simdjson.h>

#include <cmath>
#include <memory>

namespace aila::server {

int ScalarLength(std::string_view value, size_t offset) noexcept {
    const auto first = static_cast<unsigned char>(value[offset]);
    if (first < 0x80) return 1;
    const int length = first >= 0xc2 && first <= 0xdf ? 2
        : first >= 0xe0 && first <= 0xef ? 3
        : first >= 0xf0 && first <= 0xf4 ? 4
        : -1;
    if (length < 0) return -1;
    for (int index = 1; index < length; ++index) {
        if (offset + static_cast<size_t>(index) >= value.size()) return 0;
        const auto byte = static_cast<unsigned char>(value[offset + static_cast<size_t>(index)]);
        if (byte < 0x80 || byte > 0xbf) return -1;
        if (index == 1 && ((first == 0xe0 && byte < 0xa0) || (first == 0xed && byte > 0x9f) ||
                           (first == 0xf0 && byte < 0x90) || (first == 0xf4 && byte > 0x8f))) {
            return -1;
        }
    }
    return length;
}

bool ValidUtf8(std::string_view value) noexcept {
    for (size_t offset = 0; offset < value.size();) {
        const int length = ScalarLength(value, offset);
        if (length <= 0) return false;
        offset += static_cast<size_t>(length);
    }
    return true;
}

void ValidateJsonScalars(const Json::Value& value) {
    if (value.isString()) {
        if (!ValidUtf8(value.asString())) {
            throw ApiError(400, "invalid_json", "JSON strings must contain valid Unicode");
        }
    } else if (value.type() == Json::realValue) {
        if (!std::isfinite(value.asDouble())) {
            throw ApiError(400, "invalid_json", "JSON numbers must be finite");
        }
    } else if (value.isArray()) {
        for (const auto& child : value) {
            ValidateJsonScalars(child);
        }
    } else if (value.isObject()) {
        for (const auto& name : value.getMemberNames()) {
            if (!ValidUtf8(name)) {
                throw ApiError(400, "invalid_json", "JSON member names must contain valid Unicode");
            }
            ValidateJsonScalars(value[name]);
        }
    }
}

Json::Value ParseStrictJsonObject(std::string_view body, const StrictJsonParseOptions& options) {
    if (options.maxBytes > 0 && body.size() > options.maxBytes) {
        throw ApiError(413, "request_too_large", std::string(options.tooLargeMessage));
    }
    if (body.empty() || !ValidUtf8(body)) {
        throw ApiError(400, "invalid_json", std::string(options.invalidUtf8Message));
    }
    // JsonCpp's strict settings still accept some non-JSON lexical forms,
    // including unescaped controls in strings and leading-zero numbers.
    // The engine's existing simdjson dependency validates the entire grammar;
    // JsonCpp below additionally rejects duplicate keys after unescaping.
    simdjson::dom::parser syntaxParser;
    simdjson::dom::element syntaxRoot;
    if (syntaxParser.parse(body.data(), body.size()).get(syntaxRoot) != simdjson::SUCCESS) {
        throw ApiError(400, "invalid_json", std::string(options.syntaxErrorMessage));
    }
    Json::CharReaderBuilder builder;
    builder["collectComments"] = false;
    builder["allowComments"] = false;
    builder["allowTrailingCommas"] = false;
    builder["strictRoot"] = true;
    builder["allowDroppedNullPlaceholders"] = false;
    builder["allowNumericKeys"] = false;
    builder["allowSingleQuotes"] = false;
    builder["stackLimit"] = options.stackLimit;
    builder["failIfExtra"] = true;
    builder["rejectDupKeys"] = true;
    builder["allowSpecialFloats"] = false;
    builder["skipBom"] = false;
    const std::unique_ptr<Json::CharReader> reader(builder.newCharReader());
    Json::Value root;
    std::string errors;
    bool parsed = false;
    try {
        parsed = reader->parse(body.data(), body.data() + body.size(), &root, &errors);
    } catch (const Json::Exception&) {
        throw ApiError(400, "invalid_json", std::string(options.structureLimitMessage));
    }
    if (!parsed || !root.isObject()) {
        throw ApiError(400, "invalid_json", std::string(options.invalidObjectMessage));
    }
    ValidateJsonScalars(root);
    return root;
}

std::string JsonText(const Json::Value& value) {
    Json::StreamWriterBuilder builder;
    builder["indentation"] = "";
    builder["commentStyle"] = "None";
    builder["emitUTF8"] = true;
    builder["useSpecialFloats"] = false;
    return Json::writeString(builder, value);
}

} // namespace aila::server
