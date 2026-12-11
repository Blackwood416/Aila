#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace aila {
namespace vision {

// Image decoding helpers shared by the vision encoders.
//
// This is plain host code (compiled without SYCL into AilaCore). On Windows the
// encoders keep decoding through WIC; on every other platform they go through
// stb_image, which is vendored under third_party/stb.
//
// Supported containers are the ones the vendored stb_image release implements:
// PNG, JPEG, BMP, TGA, PSD, GIF, HDR, PIC and PNM. WebP is NOT supported (stb
// does not ship a WebP decoder) and is rejected with an explicit error.

// Decodes %XX escapes. Escapes that do not form a valid hex pair are kept
// verbatim.
std::string percent_decode(const std::string& in);

// Converts a local path or a file:// URI into a filesystem path.
//
// Accepted forms: "file:///absolute/path", "file://localhost/absolute/path"
// and, on Windows, "file:///C%3A/path" (the drive letter is recognised after
// percent decoding). Non-local authorities are not resolved.
std::string uri_to_local_path(const std::string& uri);

// Reads an image file and decodes it into a packed 8-bit RGB buffer.
// HTTP(S) URLs are rejected: there is no network fetch here.
bool read_image_rgb(const std::string& uri,
                    int& width,
                    int& height,
                    std::vector<uint8_t>& rgb,
                    std::string* error_message);

// Decodes an in-memory encoded image (PNG/JPEG/BMP/...) into a packed 8-bit
// RGB buffer. Dimensions and total pixel count are bounded before decoding.
bool read_image_rgb_from_memory(const uint8_t* data,
                                size_t size,
                                int& width,
                                int& height,
                                std::vector<uint8_t>& rgb,
                                std::string* error_message);

} // namespace vision
} // namespace aila
