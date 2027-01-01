#include "ipc/IpcProtocol.hpp"

#include "simdjson.h"

#include <cstring>
#include <exception>
#include <limits>
#include <string_view>
#include <utility>

namespace aila::ipc {
namespace {

constexpr size_t kFramePrefixBytes = 8;
// {"protocol":,"abi":,"requestId":,"kind":,"method":,"payload":}
constexpr size_t kHeaderEnvelopeFixedBytes = 62;

simdjson::dom::parser& thread_local_parser() {
    thread_local simdjson::dom::parser parser(kMaxHeaderBytes);
    return parser;
}

bool valid_utf8(std::string_view value) noexcept {
    return value.empty() || simdjson::validate_utf8(value.data(), value.size());
}

size_t decimal_digits(uint64_t value) noexcept {
    size_t digits = 1;
    while (value >= 10) {
        value /= 10;
        ++digits;
    }
    return digits;
}

bool add_bounded(size_t& total, size_t delta, size_t max_bytes) noexcept {
    if (delta > max_bytes - total) {
        return false;
    }
    total += delta;
    return true;
}

bool escaped_json_string_size(std::string_view value, size_t max_bytes, size_t& out_size) noexcept {
    if (!valid_utf8(value)) {
        return false;
    }
    size_t size = 0;
    if (!add_bounded(size, 2, max_bytes)) {
        return false;
    }
    for (const unsigned char character : value) {
        size_t delta = 1;
        switch (character) {
            case '\"':
            case '\\':
            case '\b':
            case '\f':
            case '\n':
            case '\r':
            case '\t':
                delta = 2;
                break;
            default:
                if (character < 0x20) {
                    delta = 6;
                }
                break;
        }
        if (!add_bounded(size, delta, max_bytes)) {
            return false;
        }
    }
    out_size = size;
    return true;
}

bool escaped_json_string_size_unchecked_utf8(std::string_view value, size_t max_bytes, size_t& out_size) noexcept {
    size_t size = 0;
    if (!add_bounded(size, 2, max_bytes)) {
        return false;
    }
    for (const unsigned char character : value) {
        size_t delta = 1;
        switch (character) {
            case '\"':
            case '\\':
            case '\b':
            case '\f':
            case '\n':
            case '\r':
            case '\t':
                delta = 2;
                break;
            default:
                if (character < 0x20) {
                    delta = 6;
                }
                break;
        }
        if (!add_bounded(size, delta, max_bytes)) {
            return false;
        }
    }
    out_size = size;
    return true;
}

bool minified_element_size(simdjson::dom::element element, size_t max_bytes, size_t& out_size) {
    switch (element.type()) {
        case simdjson::dom::element_type::NULL_VALUE:
            out_size = 4;
            return out_size <= max_bytes;
        case simdjson::dom::element_type::BOOL: {
            bool value = false;
            if (element.get_bool().get(value) != simdjson::SUCCESS) return false;
            out_size = value ? 4 : 5;
            return out_size <= max_bytes;
        }
        case simdjson::dom::element_type::UINT64: {
            uint64_t value = 0;
            if (element.get_uint64().get(value) != simdjson::SUCCESS) return false;
            out_size = decimal_digits(value);
            return out_size <= max_bytes;
        }
        case simdjson::dom::element_type::INT64: {
            int64_t value = 0;
            if (element.get_int64().get(value) != simdjson::SUCCESS) return false;
            if (value < 0) {
                const uint64_t magnitude = uint64_t{0} - static_cast<uint64_t>(value);
                out_size = 1 + decimal_digits(magnitude);
            } else {
                out_size = decimal_digits(static_cast<uint64_t>(value));
            }
            return out_size <= max_bytes;
        }
        case simdjson::dom::element_type::DOUBLE:
        default: {
            const std::string formatted = simdjson::minify(element);
            out_size = formatted.size();
            return out_size <= max_bytes;
        }
        case simdjson::dom::element_type::STRING: {
            std::string_view value;
            if (element.get_string().get(value) != simdjson::SUCCESS) return false;
            return escaped_json_string_size_unchecked_utf8(value, max_bytes, out_size);
        }
        case simdjson::dom::element_type::ARRAY: {
            simdjson::dom::array array;
            if (element.get_array().get(array) != simdjson::SUCCESS) return false;
            size_t total = 0;
            if (!add_bounded(total, 2, max_bytes)) return false;
            bool first = true;
            for (const auto item : array) {
                if (!first && !add_bounded(total, 1, max_bytes)) return false;
                first = false;
                size_t child_size = 0;
                if (!minified_element_size(item, max_bytes - total, child_size)) return false;
                total += child_size;
            }
            out_size = total;
            return true;
        }
        case simdjson::dom::element_type::OBJECT: {
            simdjson::dom::object object;
            if (element.get_object().get(object) != simdjson::SUCCESS) return false;
            size_t total = 0;
            if (!add_bounded(total, 2, max_bytes)) return false;
            bool first = true;
            for (const auto field : object) {
                if (!first && !add_bounded(total, 1, max_bytes)) return false;
                first = false;
                size_t key_size = 0;
                if (!escaped_json_string_size_unchecked_utf8(field.key, max_bytes - total, key_size)) return false;
                total += key_size;
                if (!add_bounded(total, 1, max_bytes)) return false;
                size_t value_size = 0;
                if (!minified_element_size(field.value, max_bytes - total, value_size)) return false;
                total += value_size;
            }
            out_size = total;
            return true;
        }
    }
    return false;
}

bool append_bounded(std::string& output, std::string_view value) {
    if (value.size() > kMaxHeaderBytes - output.size()) {
        return false;
    }
    output.append(value);
    return true;
}

bool append_json_string(std::string& output, std::string_view value) {
    if (!append_bounded(output, "\"")) {
        return false;
    }

    constexpr char hex[] = "0123456789abcdef";
    for (const unsigned char character : value) {
        switch (character) {
            case '\"':
                if (!append_bounded(output, "\\\"")) return false;
                break;
            case '\\':
                if (!append_bounded(output, "\\\\")) return false;
                break;
            case '\b':
                if (!append_bounded(output, "\\b")) return false;
                break;
            case '\f':
                if (!append_bounded(output, "\\f")) return false;
                break;
            case '\n':
                if (!append_bounded(output, "\\n")) return false;
                break;
            case '\r':
                if (!append_bounded(output, "\\r")) return false;
                break;
            case '\t':
                if (!append_bounded(output, "\\t")) return false;
                break;
            default:
                if (character < 0x20) {
                    char escaped[] = {'\\', 'u', '0', '0', hex[character >> 4], hex[character & 0x0f]};
                    if (!append_bounded(output, std::string_view(escaped, sizeof(escaped)))) return false;
                } else {
                    const char byte = static_cast<char>(character);
                    if (!append_bounded(output, std::string_view(&byte, 1))) return false;
                }
                break;
        }
    }

    return append_bounded(output, "\"");
}

bool read_uint64_field(
    simdjson::dom::object object,
    const char* name,
    uint64_t& output,
    std::string& error) {
    simdjson::dom::element element;
    if (object.at_key(name).get(element) != simdjson::SUCCESS ||
        element.get_uint64().get(output) != simdjson::SUCCESS) {
        error = std::string("header field '") + name + "' must be an unsigned integer";
        return false;
    }
    return true;
}

bool read_string_field(
    simdjson::dom::object object,
    const char* name,
    std::string& output,
    std::string& error) {
    simdjson::dom::element element;
    std::string_view value;
    if (object.at_key(name).get(element) != simdjson::SUCCESS ||
        element.get_string().get(value) != simdjson::SUCCESS) {
        error = std::string("header field '") + name + "' must be a string";
        return false;
    }
    output.assign(value);
    return true;
}

bool serialize_header_json(const FrameHeader& header, std::string& header_json) {
    header_json.clear();
    if (header.payload_json.size() > kMaxHeaderBytes ||
        header.kind.size() > kMaxHeaderBytes ||
        header.method.size() > kMaxHeaderBytes) {
        return false;
    }
    if (!valid_utf8(header.kind) || !valid_utf8(header.method)) {
        return false;
    }

    simdjson::dom::parser& payload_parser = thread_local_parser();
    simdjson::dom::element payload;
    if (payload_parser.parse(header.payload_json).get(payload) != simdjson::SUCCESS) {
        return false;
    }
    const std::string normalized_payload = simdjson::minify(payload);

    size_t estimated_size = kHeaderEnvelopeFixedBytes +
        decimal_digits(header.protocol) +
        decimal_digits(header.abi) +
        decimal_digits(header.request_id) +
        header.kind.size() + 2 +
        header.method.size() + 2 +
        normalized_payload.size();
    if (estimated_size <= kMaxHeaderBytes) {
        header_json.reserve(estimated_size);
    }

    return append_bounded(header_json, "{\"protocol\":") &&
        append_bounded(header_json, std::to_string(header.protocol)) &&
        append_bounded(header_json, ",\"abi\":") &&
        append_bounded(header_json, std::to_string(header.abi)) &&
        append_bounded(header_json, ",\"requestId\":") &&
        append_bounded(header_json, std::to_string(header.request_id)) &&
        append_bounded(header_json, ",\"kind\":") &&
        append_json_string(header_json, header.kind) &&
        append_bounded(header_json, ",\"method\":") &&
        append_json_string(header_json, header.method) &&
        append_bounded(header_json, ",\"payload\":") &&
        append_bounded(header_json, normalized_payload) &&
        append_bounded(header_json, "}");
}

} // namespace

void write_u32_le(std::byte* destination, uint32_t value) {
    destination[0] = static_cast<std::byte>(value & 0xffu);
    destination[1] = static_cast<std::byte>((value >> 8) & 0xffu);
    destination[2] = static_cast<std::byte>((value >> 16) & 0xffu);
    destination[3] = static_cast<std::byte>((value >> 24) & 0xffu);
}

uint32_t read_u32_le(const std::byte* source) {
    return static_cast<uint32_t>(source[0]) |
        (static_cast<uint32_t>(source[1]) << 8) |
        (static_cast<uint32_t>(source[2]) << 16) |
        (static_cast<uint32_t>(source[3]) << 24);
}

bool encoded_header_size(const FrameHeader& header, size_t& size) {
    size = 0;
    try {
        if (header.payload_json.size() > kMaxHeaderBytes ||
            header.kind.size() > kMaxHeaderBytes ||
            header.method.size() > kMaxHeaderBytes) {
            return false;
        }

        size_t total = 0;
        if (!add_bounded(total, kHeaderEnvelopeFixedBytes, kMaxHeaderBytes) ||
            !add_bounded(total, decimal_digits(header.protocol), kMaxHeaderBytes) ||
            !add_bounded(total, decimal_digits(header.abi), kMaxHeaderBytes) ||
            !add_bounded(total, decimal_digits(header.request_id), kMaxHeaderBytes)) {
            return false;
        }

        size_t kind_size = 0;
        if (!escaped_json_string_size(header.kind, kMaxHeaderBytes - total, kind_size)) {
            return false;
        }
        total += kind_size;

        size_t method_size = 0;
        if (!escaped_json_string_size(header.method, kMaxHeaderBytes - total, method_size)) {
            return false;
        }
        total += method_size;

        simdjson::dom::parser& parser = thread_local_parser();
        simdjson::dom::element payload;
        if (parser.parse(header.payload_json).get(payload) != simdjson::SUCCESS) {
            return false;
        }

        size_t payload_size = 0;
        if (!minified_element_size(payload, kMaxHeaderBytes - total, payload_size)) {
            return false;
        }
        total += payload_size;
        size = total;
        return true;
    } catch (...) {
        size = 0;
        return false;
    }
}

std::vector<std::byte> encode_frame(const Frame& frame) {
    try {
        if (frame.attachment.size() > kMaxAttachmentBytes) {
            return {};
        }

        std::string header_json;
        if (!serialize_header_json(frame.header, header_json)) {
            return {};
        }

        if (header_json.size() > std::numeric_limits<uint32_t>::max() ||
            frame.attachment.size() > std::numeric_limits<uint32_t>::max()) {
            return {};
        }
        if (header_json.size() > std::numeric_limits<size_t>::max() - kFramePrefixBytes ||
            frame.attachment.size() >
                std::numeric_limits<size_t>::max() - kFramePrefixBytes - header_json.size()) {
            return {};
        }

        std::vector<std::byte> encoded(
            kFramePrefixBytes + header_json.size() + frame.attachment.size());
        write_u32_le(encoded.data(), static_cast<uint32_t>(header_json.size()));
        write_u32_le(encoded.data() + 4, static_cast<uint32_t>(frame.attachment.size()));

        if (!header_json.empty()) {
            std::memcpy(
                encoded.data() + kFramePrefixBytes,
                header_json.data(),
                header_json.size());
        }
        if (!frame.attachment.empty()) {
            std::memcpy(
                encoded.data() + kFramePrefixBytes + header_json.size(),
                frame.attachment.data(),
                frame.attachment.size());
        }
        return encoded;
    } catch (...) {
        return {};
    }
}

bool decode_frame(const std::vector<std::byte>& bytes, Frame& frame, std::string& error) {
    try {
        error.clear();
        if (bytes.size() < kFramePrefixBytes) {
            error = "frame is shorter than the 8-byte length prefix";
            return false;
        }

        const uint32_t header_bytes = read_u32_le(bytes.data());
        const uint32_t attachment_bytes = read_u32_le(bytes.data() + 4);
        if (header_bytes > kMaxHeaderBytes) {
            error = "declared header length exceeds kMaxHeaderBytes";
            return false;
        }
        if (attachment_bytes > kMaxAttachmentBytes) {
            error = "declared attachment length exceeds kMaxAttachmentBytes";
            return false;
        }

        size_t expected_size = kFramePrefixBytes;
        if (header_bytes > std::numeric_limits<size_t>::max() - expected_size) {
            error = "declared frame length overflows addressable size";
            return false;
        }
        expected_size += header_bytes;
        if (attachment_bytes > std::numeric_limits<size_t>::max() - expected_size) {
            error = "declared frame length overflows addressable size";
            return false;
        }
        expected_size += attachment_bytes;
        if (bytes.size() != expected_size) {
            error = bytes.size() < expected_size
                ? "frame is truncated relative to its declared lengths"
                : "frame contains trailing bytes beyond its declared lengths";
            return false;
        }

        const char* header_data = reinterpret_cast<const char*>(bytes.data() + kFramePrefixBytes);
        simdjson::dom::parser& parser = thread_local_parser();
        simdjson::dom::element root;
        const simdjson::error_code parse_error = parser.parse(header_data, header_bytes).get(root);
        if (parse_error != simdjson::SUCCESS) {
            error = std::string("invalid header JSON: ") + simdjson::error_message(parse_error);
            return false;
        }

        simdjson::dom::object object;
        if (root.get_object().get(object) != simdjson::SUCCESS) {
            error = "header JSON must be an object";
            return false;
        }

        Frame decoded;
        uint64_t protocol = 0;
        uint64_t abi = 0;
        if (!read_uint64_field(object, "protocol", protocol, error) ||
            protocol > std::numeric_limits<uint32_t>::max()) {
            if (error.empty()) error = "header field 'protocol' is out of range";
            return false;
        }
        if (!read_uint64_field(object, "abi", abi, error) ||
            abi > std::numeric_limits<uint32_t>::max()) {
            if (error.empty()) error = "header field 'abi' is out of range";
            return false;
        }
        decoded.header.protocol = static_cast<uint32_t>(protocol);
        decoded.header.abi = static_cast<uint32_t>(abi);
        if (!read_uint64_field(object, "requestId", decoded.header.request_id, error) ||
            !read_string_field(object, "kind", decoded.header.kind, error) ||
            !read_string_field(object, "method", decoded.header.method, error)) {
            return false;
        }

        simdjson::dom::element payload;
        if (object.at_key("payload").get(payload) != simdjson::SUCCESS) {
            error = "header field 'payload' is required";
            return false;
        }
        bool fastSliced = false;
        const std::string_view raw_header(header_data, header_bytes);
        static constexpr std::string_view kPayloadMarker = ",\"payload\":{";
        const size_t marker_pos = raw_header.find(kPayloadMarker);
        if (marker_pos != std::string_view::npos && raw_header.back() == '}') {
            int depth = 0;
            bool in_str = false;
            bool esc = false;
            for (size_t i = 0; i < marker_pos; ++i) {
                const char ch = raw_header[i];
                if (in_str) {
                    if (esc) esc = false;
                    else if (ch == '\\') esc = true;
                    else if (ch == '"') in_str = false;
                } else {
                    if (ch == '"') in_str = true;
                    else if (ch == '{' || ch == '[') ++depth;
                    else if (ch == '}' || ch == ']') --depth;
                }
            }
            if (!in_str && depth == 1) {
                const std::string_view cand = raw_header.substr(
                    marker_pos + kPayloadMarker.size() - 1,
                    raw_header.size() - (marker_pos + kPayloadMarker.size()));
                if (cand.size() >= 2 && cand.front() == '{' && cand.back() == '}') {
                    int pdepth = 0;
                    bool pstr = false;
                    bool pesc = false;
                    bool ok = true;
                    for (size_t i = 0; i < cand.size(); ++i) {
                        const char ch = cand[i];
                        if (pstr) {
                            if (pesc) {
                                if (ch == 'u' || ch == '/') { ok = false; break; }
                                pesc = false;
                            } else if (ch == '\\') pesc = true;
                            else if (ch == '"') pstr = false;
                        } else {
                            if (ch == '"') pstr = true;
                            else if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n' ||
                                     ch == '.' || ch == 'e' || ch == 'E') { ok = false; break; }
                            else if (ch == '{') ++pdepth;
                            else if (ch == '}') {
                                --pdepth;
                                if (pdepth == 0 && i + 1 != cand.size()) { ok = false; break; }
                            }
                        }
                    }
                    if (ok && !pstr && pdepth == 0) {
                        decoded.header.payload_json.assign(cand.data(), cand.size());
                        fastSliced = true;
                    }
                }
            }
        }
        if (!fastSliced) {
            decoded.header.payload_json = simdjson::minify(payload);
        }

        const auto attachment_begin = bytes.begin() +
            static_cast<std::vector<std::byte>::difference_type>(kFramePrefixBytes + header_bytes);
        decoded.attachment.assign(attachment_begin, bytes.end());
        frame = std::move(decoded);
        return true;
    } catch (const std::exception& exception) {
        error = std::string("failed to decode frame: ") + exception.what();
        return false;
    } catch (...) {
        error = "failed to decode frame: unknown error";
        return false;
    }
}

} // namespace aila::ipc
