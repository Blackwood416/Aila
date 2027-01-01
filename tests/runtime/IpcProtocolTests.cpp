#include "ipc/IpcProtocol.hpp"

#ifdef _WIN32
#include "ipc/Win32Pipe.hpp"
#endif

#ifdef _WIN32
#include <algorithm>
#include <array>
#endif
#include <iostream>
#include <stdexcept>
#include <string>
#ifdef _WIN32
#include <thread>
#include <utility>
#endif
#include <vector>

namespace {

using aila::ipc::Frame;

[[noreturn]] void fail(const char* test_name, const std::string& message) {
    throw std::runtime_error(std::string("FAILED: ") + test_name + ": " + message);
}

void expect(bool condition, const char* test_name, const std::string& message) {
    if (!condition) {
        fail(test_name, message);
    }
}

#ifdef _WIN32
class UniqueHandle {
public:
    UniqueHandle() = default;
    explicit UniqueHandle(HANDLE handle) : handle_(handle) {}

    UniqueHandle(const UniqueHandle&) = delete;
    UniqueHandle& operator=(const UniqueHandle&) = delete;

    UniqueHandle(UniqueHandle&& other) noexcept : handle_(other.handle_) {
        other.handle_ = nullptr;
    }

    UniqueHandle& operator=(UniqueHandle&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = other.handle_;
            other.handle_ = nullptr;
        }
        return *this;
    }

    ~UniqueHandle() { reset(); }

    HANDLE get() const { return handle_; }

private:
    void reset() {
        if (handle_ != nullptr && handle_ != INVALID_HANDLE_VALUE) {
            CloseHandle(handle_);
        }
        handle_ = nullptr;
    }

    HANDLE handle_ = nullptr;
};

class JoiningThread {
public:
    explicit JoiningThread(std::thread thread) noexcept : thread_(std::move(thread)) {}
    JoiningThread(const JoiningThread&) = delete;
    JoiningThread& operator=(const JoiningThread&) = delete;
    ~JoiningThread() {
        if (thread_.joinable()) {
            thread_.join();
        }
    }

    void join() {
        if (thread_.joinable()) {
            thread_.join();
        }
    }

private:
    std::thread thread_;
};

std::pair<UniqueHandle, UniqueHandle> create_pipe(const char* test_name) {
    HANDLE read_handle = nullptr;
    HANDLE write_handle = nullptr;
    const BOOL created = CreatePipe(&read_handle, &write_handle, nullptr, 0);
    UniqueHandle reader(read_handle);
    UniqueHandle writer(write_handle);
    expect(created != FALSE, test_name, "CreatePipe failed");
    return {std::move(reader), std::move(writer)};
}

Frame make_pipe_frame(
    uint64_t request_id,
    std::string method,
    std::string payload_json,
    std::vector<std::byte> attachment) {
    Frame frame;
    frame.header.request_id = request_id;
    frame.header.kind = "request";
    frame.header.method = std::move(method);
    frame.header.payload_json = std::move(payload_json);
    frame.attachment = std::move(attachment);
    return frame;
}

struct WriterResult {
    bool success = false;
    std::string error;
};

bool write_fragmented(
    HANDLE handle,
    const std::vector<std::byte>& bytes,
    std::string& error) {
    constexpr std::array<size_t, 3> fragment_sizes{1, 3, 7};
    size_t offset = 0;
    size_t fragment_index = 0;
    while (offset < bytes.size()) {
        const size_t bytes_to_write =
            (std::min)(fragment_sizes[fragment_index % fragment_sizes.size()], bytes.size() - offset);
        if (!aila::ipc::write_all(handle, bytes.data() + offset, bytes_to_write, error)) {
            return false;
        }
        offset += bytes_to_write;
        ++fragment_index;
    }
    return true;
}
#endif

std::vector<std::byte> make_raw_frame(
    const std::string& header_json,
    uint32_t declared_attachment_bytes = 0) {
    std::vector<std::byte> bytes(8 + header_json.size());
    aila::ipc::write_u32_le(bytes.data(), static_cast<uint32_t>(header_json.size()));
    aila::ipc::write_u32_le(bytes.data() + 4, declared_attachment_bytes);
    for (size_t index = 0; index < header_json.size(); ++index) {
        bytes[8 + index] = static_cast<std::byte>(header_json[index]);
    }
    return bytes;
}

void test_little_endian_helpers() {
    constexpr const char* name = "little-endian helpers";
    std::byte bytes[4]{};
    aila::ipc::write_u32_le(bytes, 0x78563412u);

    expect(bytes[0] == std::byte{0x12}, name, "least-significant byte was not written first");
    expect(bytes[3] == std::byte{0x78}, name, "most-significant byte was not written last");
    expect(aila::ipc::read_u32_le(bytes) == 0x78563412u, name, "read did not invert write");
}

void test_round_trip() {
    constexpr const char* name = "frame round trip";
    Frame input;
    input.header.protocol = aila::ipc::kProtocolVersion;
    input.header.abi = aila::ipc::kPublicAbiVersion;
    input.header.request_id = 42;
    input.header.kind = "request";
    input.header.method = "engine.init";
    input.header.payload_json = R"({"model":"C:\\models\\qwen"})";
    input.attachment = {std::byte{1}, std::byte{2}, std::byte{3}};

    const std::vector<std::byte> encoded = aila::ipc::encode_frame(input);
    expect(!encoded.empty(), name, "encoding returned an empty frame");

    Frame output;
    std::string error;
    expect(aila::ipc::decode_frame(encoded, output, error), name, error);
    expect(output.header.request_id == 42, name, "request id changed");
    expect(output.header.method == "engine.init", name, "method changed");
    expect(output.header.payload_json == input.header.payload_json, name, "payload JSON changed");
    expect(output.attachment == input.attachment, name, "attachment changed");
}

void test_header_preflight_exactly_matches_encoder_boundary() {
    constexpr const char* name = "header preflight matches encoder boundary";
    Frame frame;
    frame.header.request_id = 987654321;
    frame.header.kind = "result";
    frame.header.method = "align";

    auto set_payload_size = [&](size_t text_bytes) {
        frame.header.payload_json = "\"" + std::string(text_bytes, 'x') + "\"";
    };
    size_t low = 0;
    size_t high = aila::ipc::kMaxHeaderBytes;
    while (low < high) {
        const size_t middle = low + (high - low + 1) / 2;
        set_payload_size(middle);
        size_t encoded_header_bytes = 0;
        if (aila::ipc::encoded_header_size(frame.header, encoded_header_bytes)) low = middle;
        else high = middle - 1;
    }

    set_payload_size(low);
    size_t preflight_bytes = 0;
    expect(aila::ipc::encoded_header_size(frame.header, preflight_bytes),
           name, "largest fitting header failed preflight");
    const std::vector<std::byte> encoded = aila::ipc::encode_frame(frame);
    expect(!encoded.empty() && aila::ipc::read_u32_le(encoded.data()) == preflight_bytes,
           name, "preflight size differed from encoded prefix");
    expect(preflight_bytes == aila::ipc::kMaxHeaderBytes,
           name, "boundary fixture did not exactly fill the header limit");

    set_payload_size(low + 1);
    preflight_bytes = 123;
    expect(!aila::ipc::encoded_header_size(frame.header, preflight_bytes) &&
               preflight_bytes == 0 && aila::ipc::encode_frame(frame).empty(),
           name, "one-byte oversized header disagreed with encoder");
}

void test_truncated_frame_is_rejected() {
    constexpr const char* name = "truncated frame";
    Frame input;
    input.header.kind = "request";
    input.header.method = "engine.init";
    input.attachment = {std::byte{1}, std::byte{2}, std::byte{3}};
    std::vector<std::byte> encoded = aila::ipc::encode_frame(input);
    expect(!encoded.empty(), name, "fixture encoding failed");
    encoded.pop_back();

    Frame output;
    std::string error;
    expect(!aila::ipc::decode_frame(encoded, output, error), name, "truncated bytes were accepted");
    expect(!error.empty(), name, "rejection did not explain the error");
}

void test_oversized_header_is_rejected_from_prefix() {
    constexpr const char* name = "oversized header prefix";
    std::vector<std::byte> bytes(8);
    aila::ipc::write_u32_le(bytes.data(), aila::ipc::kMaxHeaderBytes + 1);
    aila::ipc::write_u32_le(bytes.data() + 4, 0);

    Frame output;
    std::string error;
    expect(!aila::ipc::decode_frame(bytes, output, error), name, "oversized header was accepted");
    expect(error.find("header") != std::string::npos, name, "error did not identify the header bound");
}

void test_malformed_json_is_rejected() {
    constexpr const char* name = "malformed JSON";
    const std::vector<std::byte> bytes = make_raw_frame("{]");

    Frame output;
    std::string error;
    expect(!aila::ipc::decode_frame(bytes, output, error), name, "malformed JSON was accepted");
    expect(error.find("JSON") != std::string::npos, name, "error did not identify malformed JSON");
}

void test_oversized_attachment_is_rejected_from_prefix() {
    constexpr const char* name = "oversized attachment prefix";
    const std::vector<std::byte> bytes =
        make_raw_frame("{}", aila::ipc::kMaxAttachmentBytes + 1);

    Frame output;
    std::string error;
    expect(!aila::ipc::decode_frame(bytes, output, error), name, "oversized attachment was accepted");
    expect(error.find("attachment") != std::string::npos, name, "error did not identify attachment bound");
}

#ifdef _WIN32
void test_pipe_reads_consecutive_fragmented_frames() {
    constexpr const char* name = "consecutive fragmented pipe frames";
    auto [reader, writer] = create_pipe(name);

    const Frame first = make_pipe_frame(
        101,
        "engine.init",
        R"({"model":"qwen","device":0})",
        {std::byte{0x01}, std::byte{0x02}, std::byte{0x03}});
    const Frame second = make_pipe_frame(
        102,
        "engine.generate",
        R"({"prompt":"hello","tokens":4})",
        {std::byte{0xf0}, std::byte{0x0d}});
    const std::vector<std::byte> first_encoded = aila::ipc::encode_frame(first);
    const std::vector<std::byte> second_encoded = aila::ipc::encode_frame(second);
    expect(!first_encoded.empty() && !second_encoded.empty(), name, "fixture encoding failed");

    WriterResult writer_result;
    JoiningThread writer_thread(std::thread(
        [writer = std::move(writer), &first_encoded, &second_encoded, &writer_result]() {
            writer_result.success =
                write_fragmented(writer.get(), first_encoded, writer_result.error) &&
                write_fragmented(writer.get(), second_encoded, writer_result.error);
        }));

    Frame first_output;
    Frame second_output;
    std::string first_error;
    std::string second_error;
    const bool first_read = aila::ipc::read_frame(reader.get(), first_output, first_error);
    const bool second_read = aila::ipc::read_frame(reader.get(), second_output, second_error);
    writer_thread.join();

    expect(writer_result.success, name, "writer failed: " + writer_result.error);
    expect(first_read, name, "first read failed: " + first_error);
    expect(second_read, name, "second read failed: " + second_error);
    expect(first_output.header.request_id == first.header.request_id, name, "first request id changed");
    expect(first_output.header.method == first.header.method, name, "first method changed");
    expect(first_output.header.payload_json == first.header.payload_json, name, "first payload changed");
    expect(first_output.attachment == first.attachment, name, "first attachment changed");
    expect(second_output.header.request_id == second.header.request_id, name, "second request id changed");
    expect(second_output.header.method == second.header.method, name, "second method changed");
    expect(second_output.header.payload_json == second.header.payload_json, name, "second payload changed");
    expect(second_output.attachment == second.attachment, name, "second attachment changed");
}

void test_pipe_write_frame_round_trip() {
    constexpr const char* name = "pipe write_frame round trip";
    auto [reader, writer] = create_pipe(name);
    const Frame input = make_pipe_frame(
        103,
        "engine.shutdown",
        R"({"reason":"test"})",
        {std::byte{0xaa}, std::byte{0x55}});

    WriterResult writer_result;
    JoiningThread writer_thread(std::thread(
        [writer = std::move(writer), &input, &writer_result]() {
            writer_result.success =
                aila::ipc::write_frame(writer.get(), input, writer_result.error);
        }));

    Frame output;
    std::string read_error;
    const bool read_success = aila::ipc::read_frame(reader.get(), output, read_error);
    writer_thread.join();

    expect(writer_result.success, name, "writer failed: " + writer_result.error);
    expect(read_success, name, "reader failed: " + read_error);
    expect(output.header.request_id == input.header.request_id, name, "request id changed");
    expect(output.header.method == input.header.method, name, "method changed");
    expect(output.header.payload_json == input.header.payload_json, name, "payload changed");
    expect(output.attachment == input.attachment, name, "attachment changed");
}

void test_pipe_rejects_truncated_frame_at_eof() {
    constexpr const char* name = "truncated pipe frame";
    auto [reader, writer] = create_pipe(name);
    const Frame input = make_pipe_frame(
        104,
        "engine.generate",
        R"({"prompt":"partial"})",
        {std::byte{0x10}, std::byte{0x20}, std::byte{0x30}, std::byte{0x40}});
    const std::vector<std::byte> encoded = aila::ipc::encode_frame(input);
    expect(!encoded.empty(), name, "fixture encoding failed");

    std::string write_error;
    const bool write_success =
        aila::ipc::write_all(writer.get(), encoded.data(), encoded.size() / 2, write_error);
    writer = UniqueHandle{};

    Frame sentinel = make_pipe_frame(999, "unchanged", R"({"sentinel":true})", {std::byte{0xee}});
    const Frame original_sentinel = sentinel;
    std::string read_error;
    const bool read_success = aila::ipc::read_frame(reader.get(), sentinel, read_error);

    expect(write_success, name, "partial fixture write failed: " + write_error);
    expect(!read_success, name, "truncated frame was accepted");
    expect(
        read_error.find("unexpected end of pipe") != std::string::npos,
        name,
        "EOF error was not reported: " + read_error);
    expect(sentinel.header.request_id == original_sentinel.header.request_id, name, "failed read changed frame");
    expect(sentinel.header.method == original_sentinel.header.method, name, "failed read changed method");
    expect(sentinel.attachment == original_sentinel.attachment, name, "failed read changed attachment");
}
#endif

void test_encoded_header_size_escaping_and_minification_parity() {
    constexpr const char* name = "encoded header size escaping and minification parity";
    const std::string control_chars = std::string("a\b\f\n\r\t\"\\") + std::string("\0\x01\x1f", 3) + "z";
    const std::vector<Frame> fixtures = [&] {
        std::vector<Frame> items;

        Frame f1;
        f1.header.protocol = 2;
        f1.header.abi = 1;
        f1.header.request_id = 0;
        f1.header.kind = "event";
        f1.header.method = "request.event";
        f1.header.payload_json = R"( { "a" : [ 1 , -42 , -9223372036854775808 , 18446744073709551615 , true , false , null , 0.625 ] , "s" : "hi\n\"\\\u0000\u001f" } )";
        items.push_back(f1);

        Frame f2;
        f2.header.protocol = 1;
        f2.header.abi = 1;
        f2.header.request_id = 18446744073709551615ULL;
        f2.header.kind = control_chars;
        f2.header.method = control_chars;
        f2.header.payload_json = R"({"nested":{"empty_arr":[],"empty_obj":{},"utf8":"こんにちは"}})";
        items.push_back(f2);

        return items;
    }();

    for (const auto& frame : fixtures) {
        size_t computed_size = 0;
        expect(aila::ipc::encoded_header_size(frame.header, computed_size),
               name, "encoded_header_size rejected valid fixture");
        const std::vector<std::byte> encoded = aila::ipc::encode_frame(frame);
        expect(!encoded.empty(), name, "encode_frame rejected valid fixture");
        const uint32_t actual_size = aila::ipc::read_u32_le(encoded.data());
        expect(computed_size == actual_size,
               name,
               "computed size " + std::to_string(computed_size) +
                   " disagreed with encoded size " + std::to_string(actual_size));
    }

    Frame bad_utf8;
    bad_utf8.header.kind = std::string("\xc0\xaf", 2);
    bad_utf8.header.method = "test";
    bad_utf8.header.payload_json = "{}";
    size_t bad_size = 99;
    expect(!aila::ipc::encoded_header_size(bad_utf8.header, bad_size) && bad_size == 0,
           name, "invalid UTF-8 kind was accepted by encoded_header_size");
    expect(aila::ipc::encode_frame(bad_utf8).empty(),
           name, "invalid UTF-8 kind was accepted by encode_frame");

    Frame bad_json;
    bad_json.header.kind = "request";
    bad_json.header.method = "test";
    bad_json.header.payload_json = "{invalid";
    bad_size = 99;
    expect(!aila::ipc::encoded_header_size(bad_json.header, bad_size) && bad_size == 0,
           name, "invalid payload JSON was accepted by encoded_header_size");
    expect(aila::ipc::encode_frame(bad_json).empty(),
           name, "invalid payload JSON was accepted by encode_frame");
}

void test_encode_frame_wire_bytes_exact() {
    constexpr const char* name = "encode_frame exact wire bytes";
    const std::string expected_header =
        R"({"protocol":1,"abi":1,"requestId":77,"kind":"request","method":"asr.stream.feed","payload":{"chunk":3,"final":false}})";

    auto verify_wire_bytes = [&](const std::vector<std::byte>& attachment) {
        Frame input;
        input.header.protocol = aila::ipc::kProtocolVersion;
        input.header.abi = aila::ipc::kPublicAbiVersion;
        input.header.request_id = 77;
        input.header.kind = "request";
        input.header.method = "asr.stream.feed";
        input.header.payload_json = R"({"chunk": 3, "final": false})";
        input.attachment = attachment;

        const std::vector<std::byte> encoded = aila::ipc::encode_frame(input);
        std::vector<std::byte> expected(8 + expected_header.size() + attachment.size());
        aila::ipc::write_u32_le(expected.data(), static_cast<uint32_t>(expected_header.size()));
        aila::ipc::write_u32_le(expected.data() + 4, static_cast<uint32_t>(attachment.size()));
        for (size_t i = 0; i < expected_header.size(); ++i) {
            expected[8 + i] = static_cast<std::byte>(expected_header[i]);
        }
        for (size_t i = 0; i < attachment.size(); ++i) {
            expected[8 + expected_header.size() + i] = attachment[i];
        }
        expect(encoded == expected, name, "encoded frame bytes differed from byte-wise reference");

        Frame decoded;
        std::string error;
        expect(aila::ipc::decode_frame(encoded, decoded, error), name, error);
        expect(decoded.header.request_id == input.header.request_id, name, "request_id changed");
        expect(decoded.header.method == input.header.method, name, "method changed");
        expect(decoded.header.payload_json == R"({"chunk":3,"final":false})", name, "payload_json changed");
        expect(decoded.attachment == attachment, name, "attachment bytes changed");
    };

    verify_wire_bytes({});

    std::vector<std::byte> pattern(257);
    for (size_t i = 0; i < pattern.size(); ++i) {
        pattern[i] = static_cast<std::byte>((i * 37u + 13u) & 0xffu);
    }
    verify_wire_bytes(pattern);
}

} // namespace

int main() {
    try {
        test_little_endian_helpers();
        test_round_trip();
        test_encode_frame_wire_bytes_exact();
        test_header_preflight_exactly_matches_encoder_boundary();
        test_encoded_header_size_escaping_and_minification_parity();
        test_truncated_frame_is_rejected();
        test_oversized_header_is_rejected_from_prefix();
        test_malformed_json_is_rejected();
        test_oversized_attachment_is_rejected_from_prefix();
#ifdef _WIN32
        test_pipe_reads_consecutive_fragmented_frames();
        test_pipe_write_frame_round_trip();
        test_pipe_rejects_truncated_frame_at_eof();
#endif
        std::cout << "AilaIpcProtocolTests passed\n";
        return 0;
    } catch (const std::exception& exception) {
        std::cerr << exception.what() << '\n';
        return 1;
    }
}
