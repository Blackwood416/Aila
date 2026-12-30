#include "server/ServerJson.hpp"

#include "server/ChatCodec.hpp"

#include <json/json.h>
#include <simdjson.h>

#include <charconv>
#include <cmath>
#include <cstdio>
#include <memory>
#include <sstream>
#include <string>
#include <unordered_set>

namespace aila::server {
namespace {

constexpr size_t kMaxRetainedParserBytes = 1024 * 1024;

simdjson::dom::parser& ThreadLocalSimdParser() {
    thread_local simdjson::dom::parser parser;
    return parser;
}

struct ParserCapacityGuard {
    simdjson::dom::parser& parser;
    size_t bodyBytes;
    ~ParserCapacityGuard() {
        if (bodyBytes > kMaxRetainedParserBytes) {
            parser = simdjson::dom::parser();
        }
    }
};

simdjson::dom::element ParseStrictSimdRoot(std::string_view body,
                                           const StrictJsonParseOptions& options,
                                           simdjson::dom::parser& parser) {
    if (options.maxBytes > 0 && body.size() > options.maxBytes) {
        throw ApiError(413, "request_too_large", std::string(options.tooLargeMessage));
    }
    if (body.empty()) {
        throw ApiError(400, "invalid_json", std::string(options.invalidUtf8Message));
    }
    // Reject UTF-8 BOM explicitly (JsonCpp skipBom=false parity).
    if (body.size() >= 3 &&
        static_cast<unsigned char>(body[0]) == 0xEF &&
        static_cast<unsigned char>(body[1]) == 0xBB &&
        static_cast<unsigned char>(body[2]) == 0xBF) {
        throw ApiError(400, "invalid_json", std::string(options.syntaxErrorMessage));
    }

    simdjson::dom::element root;
    const auto err = parser.parse(body.data(), body.size()).get(root);
    if (err != simdjson::SUCCESS) {
        if (err == simdjson::UTF8_ERROR || !simdjson::validate_utf8(body.data(), body.size())) {
            throw ApiError(400, "invalid_json", std::string(options.invalidUtf8Message));
        }
        if (err == simdjson::DEPTH_ERROR) {
            throw ApiError(400, "invalid_json", std::string(options.structureLimitMessage));
        }
        throw ApiError(400, "invalid_json", std::string(options.syntaxErrorMessage));
    }
    if (!root.is_object()) {
        throw ApiError(400, "invalid_json", std::string(options.invalidObjectMessage));
    }
    return root;
}

Json::Value ConvertSimdElement(const simdjson::dom::element& elem,
                               int depth,
                               const StrictJsonParseOptions& options) {
    switch (elem.type()) {
    case simdjson::dom::element_type::OBJECT: {
        if (depth >= options.stackLimit) {
            throw ApiError(400, "invalid_json", std::string(options.structureLimitMessage));
        }
        Json::Value out(Json::objectValue);
        simdjson::dom::object obj;
        if (elem.get_object().get(obj) != simdjson::SUCCESS) {
            throw ApiError(400, "invalid_json", std::string(options.syntaxErrorMessage));
        }
        for (const auto field : obj) {
            const char* keyBegin = field.key.data();
            const char* keyEnd = keyBegin + field.key.size();
            if (out.isMember(keyBegin, keyEnd)) {
                throw ApiError(400, "invalid_json", std::string(options.invalidObjectMessage));
            }
            const std::string key(keyBegin, field.key.size());
            out[key] = ConvertSimdElement(field.value, depth + 1, options);
        }
        return out;
    }
    case simdjson::dom::element_type::ARRAY: {
        if (depth >= options.stackLimit) {
            throw ApiError(400, "invalid_json", std::string(options.structureLimitMessage));
        }
        Json::Value out(Json::arrayValue);
        simdjson::dom::array arr;
        if (elem.get_array().get(arr) != simdjson::SUCCESS) {
            throw ApiError(400, "invalid_json", std::string(options.syntaxErrorMessage));
        }
        if (arr.size() > 0) {
            out.resize(static_cast<Json::ArrayIndex>(arr.size()));
            Json::ArrayIndex idx = 0;
            for (const auto item : arr) {
                out[idx++] = ConvertSimdElement(item, depth + 1, options);
            }
        }
        return out;
    }
    case simdjson::dom::element_type::STRING: {
        std::string_view sv;
        if (elem.get_string().get(sv) != simdjson::SUCCESS) {
            throw ApiError(400, "invalid_json", std::string(options.syntaxErrorMessage));
        }
        return Json::Value(sv.data(), sv.data() + sv.size());
    }
    case simdjson::dom::element_type::INT64: {
        int64_t v = 0;
        if (elem.get_int64().get(v) != simdjson::SUCCESS) {
            throw ApiError(400, "invalid_json", std::string(options.syntaxErrorMessage));
        }
        return Json::Value(static_cast<Json::Int64>(v));
    }
    case simdjson::dom::element_type::UINT64: {
        uint64_t v = 0;
        if (elem.get_uint64().get(v) != simdjson::SUCCESS) {
            throw ApiError(400, "invalid_json", std::string(options.syntaxErrorMessage));
        }
        return Json::Value(static_cast<Json::UInt64>(v));
    }
    case simdjson::dom::element_type::DOUBLE: {
        double v = 0.0;
        if (elem.get_double().get(v) != simdjson::SUCCESS || !std::isfinite(v)) {
            throw ApiError(400, "invalid_json", "JSON numbers must be finite");
        }
        return Json::Value(v);
    }
    case simdjson::dom::element_type::BOOL: {
        bool v = false;
        if (elem.get_bool().get(v) != simdjson::SUCCESS) {
            throw ApiError(400, "invalid_json", std::string(options.syntaxErrorMessage));
        }
        return Json::Value(v);
    }
    case simdjson::dom::element_type::NULL_VALUE:
        return Json::Value(Json::nullValue);
    case simdjson::dom::element_type::BIGINT:
        throw ApiError(400, "invalid_json", "JSON numbers must be finite");
    }
    throw ApiError(400, "invalid_json", std::string(options.syntaxErrorMessage));
}

void ValidateSimdElement(const simdjson::dom::element& elem,
                         int depth,
                         const StrictJsonParseOptions& options) {
    switch (elem.type()) {
    case simdjson::dom::element_type::OBJECT: {
        if (depth >= options.stackLimit) {
            throw ApiError(400, "invalid_json", std::string(options.structureLimitMessage));
        }
        simdjson::dom::object obj;
        if (elem.get_object().get(obj) != simdjson::SUCCESS) {
            throw ApiError(400, "invalid_json", std::string(options.syntaxErrorMessage));
        }
        const size_t n = obj.size();
        if (n <= 8) {
            std::string_view seen[8];
            size_t count = 0;
            for (const auto field : obj) {
                for (size_t i = 0; i < count; ++i) {
                    if (seen[i] == field.key) {
                        throw ApiError(400, "invalid_json", std::string(options.invalidObjectMessage));
                    }
                }
                seen[count++] = field.key;
                ValidateSimdElement(field.value, depth + 1, options);
            }
        } else {
            std::unordered_set<std::string_view> seen;
            seen.reserve(n);
            for (const auto field : obj) {
                if (!seen.insert(field.key).second) {
                    throw ApiError(400, "invalid_json", std::string(options.invalidObjectMessage));
                }
                ValidateSimdElement(field.value, depth + 1, options);
            }
        }
        return;
    }
    case simdjson::dom::element_type::ARRAY: {
        if (depth >= options.stackLimit) {
            throw ApiError(400, "invalid_json", std::string(options.structureLimitMessage));
        }
        simdjson::dom::array arr;
        if (elem.get_array().get(arr) != simdjson::SUCCESS) {
            throw ApiError(400, "invalid_json", std::string(options.syntaxErrorMessage));
        }
        for (const auto item : arr) {
            ValidateSimdElement(item, depth + 1, options);
        }
        return;
    }
    case simdjson::dom::element_type::DOUBLE: {
        double v = 0.0;
        if (elem.get_double().get(v) != simdjson::SUCCESS || !std::isfinite(v)) {
            throw ApiError(400, "invalid_json", "JSON numbers must be finite");
        }
        return;
    }
    case simdjson::dom::element_type::STRING:
    case simdjson::dom::element_type::INT64:
    case simdjson::dom::element_type::UINT64:
    case simdjson::dom::element_type::BOOL:
    case simdjson::dom::element_type::NULL_VALUE:
        return;
    case simdjson::dom::element_type::BIGINT:
        throw ApiError(400, "invalid_json", "JSON numbers must be finite");
    }
    throw ApiError(400, "invalid_json", std::string(options.syntaxErrorMessage));
}

size_t EscapedJsonStringBytes(const char* begin, const char* end) noexcept {
    size_t total = 2; // quotes
    for (const char* p = begin; p < end; ++p) {
        const auto c = static_cast<unsigned char>(*p);
        if (c == '"' || c == '\\' || c == '\b' || c == '\f' || c == '\n' || c == '\r' || c == '\t') {
            total += 2;
        } else if (c < 0x20) {
            total += 6; // \u00XX
        } else {
            total += 1;
        }
    }
    return total;
}

void AccumulateCompactJsonBytes(const Json::Value& value, size_t stopAfterBytes, size_t& total) {
    if (total > stopAfterBytes) return;
    switch (value.type()) {
    case Json::nullValue:
        total += 4;
        return;
    case Json::booleanValue:
        total += value.asBool() ? 4 : 5;
        return;
    case Json::intValue: {
        char buf[32];
        const auto res = std::to_chars(buf, buf + sizeof(buf), value.asInt64());
        total += static_cast<size_t>(res.ptr - buf);
        return;
    }
    case Json::uintValue: {
        char buf[32];
        const auto res = std::to_chars(buf, buf + sizeof(buf), value.asUInt64());
        total += static_cast<size_t>(res.ptr - buf);
        return;
    }
    case Json::realValue: {
        const std::string s = Json::valueToString(value.asDouble());
        total += s.size();
        return;
    }
    case Json::stringValue: {
        const char* begin = nullptr;
        const char* end = nullptr;
        if (value.getString(&begin, &end)) {
            total += EscapedJsonStringBytes(begin, end);
        } else {
            total += 2;
        }
        return;
    }
    case Json::arrayValue: {
        total += 2; // []
        const Json::ArrayIndex n = value.size();
        if (n > 1) total += static_cast<size_t>(n - 1); // commas
        for (Json::ArrayIndex i = 0; i < n && total <= stopAfterBytes; ++i) {
            AccumulateCompactJsonBytes(value[i], stopAfterBytes, total);
        }
        return;
    }
    case Json::objectValue: {
        total += 2; // {}
        bool first = true;
        for (auto it = value.begin(); it != value.end() && total <= stopAfterBytes; ++it) {
            if (!first) total += 1; // comma
            first = false;
            const auto key = it.name();
            total += EscapedJsonStringBytes(key.data(), key.data() + key.size()) + 1; // key + ':'
            AccumulateCompactJsonBytes(*it, stopAfterBytes, total);
        }
        return;
    }
    }
}

const Json::StreamWriterBuilder& CompactWriterBuilder() {
    static const Json::StreamWriterBuilder builder = [] {
        Json::StreamWriterBuilder b;
        b["indentation"] = "";
        b["commentStyle"] = "None";
        b["emitUTF8"] = true;
        b["useSpecialFloats"] = false;
        return b;
    }();
    return builder;
}

} // namespace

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
    return simdjson::validate_utf8(value.data(), value.size());
}

void ValidateJsonScalars(const Json::Value& value) {
    if (value.isString()) {
        const char* begin = nullptr;
        const char* end = nullptr;
        if (value.getString(&begin, &end) &&
            !simdjson::validate_utf8(begin, static_cast<size_t>(end - begin))) {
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
        for (auto it = value.begin(); it != value.end(); ++it) {
            const auto name = it.name();
            if (!simdjson::validate_utf8(name.data(), name.size())) {
                throw ApiError(400, "invalid_json", "JSON member names must contain valid Unicode");
            }
            ValidateJsonScalars(*it);
        }
    }
}

Json::Value ParseStrictJsonObject(std::string_view body, const StrictJsonParseOptions& options) {
    auto& parser = ThreadLocalSimdParser();
    ParserCapacityGuard guard{parser, body.size()};
    const auto root = ParseStrictSimdRoot(body, options, parser);
    return ConvertSimdElement(root, 0, options);
}

void ValidateStrictJsonObject(std::string_view body, const StrictJsonParseOptions& options) {
    auto& parser = ThreadLocalSimdParser();
    ParserCapacityGuard guard{parser, body.size()};
    const auto root = ParseStrictSimdRoot(body, options, parser);
    ValidateSimdElement(root, 0, options);
}

void AppendJsonEscapedString(std::string& out, std::string_view value) {
    out.push_back('"');
    const char* data = value.data();
    const size_t size = value.size();
    size_t chunkStart = 0;
    for (size_t i = 0; i < size; ++i) {
        const auto c = static_cast<unsigned char>(data[i]);
        if (c >= 0x20 && c != '"' && c != '\\') continue;
        if (i > chunkStart) {
            out.append(data + chunkStart, i - chunkStart);
        }
        switch (c) {
        case '"': out.append("\\\"", 2); break;
        case '\\': out.append("\\\\", 2); break;
        case '\b': out.append("\\b", 2); break;
        case '\f': out.append("\\f", 2); break;
        case '\n': out.append("\\n", 2); break;
        case '\r': out.append("\\r", 2); break;
        case '\t': out.append("\\t", 2); break;
        default: {
            static constexpr char kHex[] = "0123456789abcdef";
            char esc[6] = {'\\', 'u', '0', '0', kHex[(c >> 4) & 0xf], kHex[c & 0xf]};
            out.append(esc, 6);
            break;
        }
        }
        chunkStart = i + 1;
    }
    if (chunkStart < size) {
        out.append(data + chunkStart, size - chunkStart);
    }
    out.push_back('"');
}

size_t EstimateCompactJsonBytes(const Json::Value& value, size_t stopAfterBytes) {
    size_t total = 0;
    AccumulateCompactJsonBytes(value, stopAfterBytes, total);
    return total;
}

std::string JsonText(const Json::Value& value) {
    thread_local std::unique_ptr<Json::StreamWriter> writer(CompactWriterBuilder().newStreamWriter());
    thread_local std::ostringstream stream;
    stream.str(std::string());
    stream.clear();
    writer->write(value, &stream);
    std::string out = stream.str();
    if (out.size() > 64 * 1024) {
        stream.str(std::string());
    }
    return out;
}

} // namespace aila::server
