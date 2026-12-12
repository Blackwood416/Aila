#include "vision/ImageDecode.hpp"

#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

// The single translation unit that compiles stb_image.
//
// STBIDEF static keeps the ~30 stbi_* entry points out of the dynamic symbol
// table of libAilaShared.so (where they could collide with a host process or a
// plugin linking its own stb_image), and STBI_NO_STDIO drops the stdio-based
// entry points because callers read the file themselves and bound its size
// before handing the buffer over.
//
// No STBI_ONLY_* allowlist is defined on purpose: the default build supports
// PNG, JPEG, BMP, TGA, PSD, GIF, HDR, PIC and PNM. stb_image has no WebP
// decoder, so WebP input is rejected below with a dedicated message instead of
// a generic "unknown image type".
#define STB_IMAGE_IMPLEMENTATION
#define STBIDEF static
#define STBI_NO_STDIO
#include "stb_image.h"

namespace aila {
namespace vision {

namespace {

// Bounds applied to untrusted input before stb_image allocates pixel memory.
constexpr int kMaxImageDimension = 32768;     // pixels per axis
constexpr int64_t kMaxImagePixels = 1ll << 26; // ~64 Mi px, ~192 MiB as RGB
constexpr uintmax_t kMaxImageFileBytes = 32ull * 1024ull * 1024ull;

void set_error(std::string* err, const std::string& msg) {
    if (err) *err = msg;
}

// stb_image has no WebP decoder; detect the RIFF/WEBP container so the caller
// gets a precise error instead of "unknown image type".
bool has_webp_signature(const uint8_t* data, size_t size) {
    return size >= 12 && std::memcmp(data, "RIFF", 4) == 0 && std::memcmp(data + 8, "WEBP", 4) == 0;
}

std::string stbi_failure_suffix() {
    const char* reason = stbi_failure_reason();
    return reason ? std::string(": ") + reason : std::string();
}

} // namespace

std::string percent_decode(const std::string& in) {
    std::string out;
    out.reserve(in.size());
    for (size_t i = 0; i < in.size(); ++i) {
        char c = in[i];
        if (c == '%' && i + 2 < in.size()) {
            auto hex = [](char x) -> int {
                if (x >= '0' && x <= '9') return x - '0';
                if (x >= 'a' && x <= 'f') return x - 'a' + 10;
                if (x >= 'A' && x <= 'F') return x - 'A' + 10;
                return -1;
            };
            int hi = hex(in[i + 1]);
            int lo = hex(in[i + 2]);
            if (hi >= 0 && lo >= 0) {
                out.push_back(static_cast<char>((hi << 4) | lo));
                i += 2;
                continue;
            }
        }
        out.push_back(c);
    }
    return out;
}

std::string uri_to_local_path(const std::string& uri) {
    const std::string file_uri_root = "file:///"; // file:///abs/path
    const std::string file_uri = "file://";       // file://localhost/abs/path
    const std::string localhost = "localhost";

    std::string p = uri;
    if (p.rfind(file_uri_root, 0) == 0) {
        // Decode first: "file:///C%3A/a.png" only looks like an absolute
        // Windows path once the drive-letter colon is restored.
        p = percent_decode(p.substr(file_uri_root.size()));
        if (!(p.size() >= 2 && p[1] == ':')) {
            p = "/" + p;
        }
    } else if (p.rfind(file_uri, 0) == 0) {
        p = p.substr(file_uri.size());
        // "file://localhost/a.png" is the same file as "file:///a.png"; any
        // other authority is left as a plain path (no remote fetch support).
        if (p.rfind(localhost + "/", 0) == 0) {
            p = percent_decode(p.substr(localhost.size() + 1));
            if (!(p.size() >= 2 && p[1] == ':')) {
                p = "/" + p;
            }
        } else {
            p = percent_decode(p);
        }
    } else {
        p = percent_decode(p);
    }
    return p;
}

bool read_image_rgb(const std::string& uri,
                    int& width,
                    int& height,
                    std::vector<uint8_t>& rgb,
                    std::string* error_message) {
    if (uri.rfind("http://", 0) == 0 || uri.rfind("https://", 0) == 0) {
        set_error(error_message,
                  "HTTP/HTTPS image URL is not supported; use a local file path or a file:// URI");
        return false;
    }

    std::error_code ec;
    std::filesystem::path fp(uri_to_local_path(uri));
    if (fp.is_relative()) {
        fp = std::filesystem::absolute(fp, ec);
        if (ec) {
            set_error(error_message, "Cannot resolve image path '" + fp.string() + "': " + ec.message());
            return false;
        }
    }
    if (!std::filesystem::is_regular_file(fp, ec)) {
        set_error(error_message, "Image file does not exist or is not a regular file: " + fp.string());
        return false;
    }

    const uintmax_t file_size = std::filesystem::file_size(fp, ec);
    if (ec) {
        set_error(error_message, "Cannot stat image file '" + fp.string() + "': " + ec.message());
        return false;
    }
    if (file_size == 0) {
        set_error(error_message, "Image file is empty: " + fp.string());
        return false;
    }
    if (file_size > kMaxImageFileBytes) {
        set_error(error_message,
                  "Image file is too large: " + std::to_string(file_size) + " bytes (limit " +
                      std::to_string(kMaxImageFileBytes) + "): " + fp.string());
        return false;
    }

    std::ifstream in(fp, std::ios::binary);
    if (!in) {
        set_error(error_message, "Cannot open image file: " + fp.string());
        return false;
    }

    // Size is known, so read exactly that many bytes instead of growing the
    // buffer byte by byte through istreambuf_iterator.
    std::vector<uint8_t> bytes(static_cast<size_t>(file_size));
    in.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    if (in.gcount() != static_cast<std::streamsize>(bytes.size())) {
        set_error(error_message, "Failed to read image file: " + fp.string());
        return false;
    }
    return read_image_rgb_from_memory(bytes.data(), bytes.size(), width, height, rgb, error_message);
}

bool read_image_rgb_from_memory(const uint8_t* data,
                                size_t size,
                                int& width,
                                int& height,
                                std::vector<uint8_t>& rgb,
                                std::string* error_message) {
    if (!data || size == 0) {
        set_error(error_message, "Image memory buffer is empty");
        return false;
    }
    if (size > static_cast<size_t>(std::numeric_limits<int>::max())) {
        set_error(error_message,
                  "Image data is too large to decode: " + std::to_string(size) + " bytes");
        return false;
    }
    if (has_webp_signature(data, size)) {
        set_error(error_message,
                  "WebP images are not supported; use PNG, JPEG, BMP, GIF, TGA, PSD, HDR or PNM");
        return false;
    }

    const int encoded_size = static_cast<int>(size);

    // Inspect the header first so a crafted image cannot make stb_image
    // allocate a huge pixel buffer (decompression bomb).
    int info_width = 0;
    int info_height = 0;
    int info_channels = 0;
    if (!stbi_info_from_memory(data, encoded_size, &info_width, &info_height, &info_channels)) {
        set_error(error_message, "Unrecognized or corrupt image data" + stbi_failure_suffix());
        return false;
    }
    if (info_width <= 0 || info_height <= 0) {
        set_error(error_message, "Image header reports invalid dimensions: " +
                                     std::to_string(info_width) + "x" + std::to_string(info_height));
        return false;
    }
    if (info_width > kMaxImageDimension || info_height > kMaxImageDimension) {
        set_error(error_message, "Image dimensions are too large: " + std::to_string(info_width) +
                                     "x" + std::to_string(info_height) + " (limit " +
                                     std::to_string(kMaxImageDimension) + " per side)");
        return false;
    }
    const int64_t pixel_count = static_cast<int64_t>(info_width) * static_cast<int64_t>(info_height);
    if (pixel_count > kMaxImagePixels) {
        set_error(error_message, "Image has too many pixels: " + std::to_string(pixel_count) +
                                     " (limit " + std::to_string(kMaxImagePixels) + ")");
        return false;
    }

    int decoded_width = 0;
    int decoded_height = 0;
    int decoded_channels = 0;
    stbi_uc* pixels = stbi_load_from_memory(data, encoded_size, &decoded_width, &decoded_height,
                                            &decoded_channels, 3);
    if (!pixels) {
        set_error(error_message, "Image decode failed" + stbi_failure_suffix());
        return false;
    }
    if (decoded_width <= 0 || decoded_height <= 0) {
        stbi_image_free(pixels);
        set_error(error_message, "Image decode produced an invalid size: " +
                                     std::to_string(decoded_width) + "x" +
                                     std::to_string(decoded_height));
        return false;
    }

    width = decoded_width;
    height = decoded_height;
    const size_t pixel_total = static_cast<size_t>(decoded_width) * static_cast<size_t>(decoded_height);
    rgb.assign(pixels, pixels + pixel_total * 3u);
    stbi_image_free(pixels);
    return true;
}

} // namespace vision
} // namespace aila
