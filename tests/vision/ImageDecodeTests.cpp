// CPU-only tests for the shared image decoder (src/vision/ImageDecode.{hpp,cpp}).
//
// The fixtures are embedded as base64 so the test needs no external assets and
// no image encoder at build time. Only the properties the vision encoders rely
// on are asserted: packed 8-bit RGB output, geometry, and the rejection of
// inputs that must not be decoded.

#include "../TestCommon.hpp"
#include "vision/ImageDecode.hpp"

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

namespace {

using aila::vision::percent_decode;
using aila::vision::read_image_rgb;
using aila::vision::read_image_rgb_from_memory;
using aila::vision::uri_to_local_path;

// 8-bit RGB PNG, 4x4, pixel(x, y) = (17x + 10, 17y + 20, 40).
constexpr char kSyntheticRgbPng[] =
    "iVBORw0KGgoAAAANSUhEUgAAAAQAAAAECAIAAAAmkwkpAAAAGElEQVR4nGPkEtEQZGCAIBYGQQY4wM0BABztALoL0MYQAAAA"
    "AElFTkSuQmCC";

// Same RGB pixels plus alpha 123 (RGBA PNG, 4x4).
constexpr char kSyntheticRgbaPng[] =
    "iVBORw0KGgoAAAANSUhEUgAAAAQAAAAECAYAAACp8Z5+AAAAGklEQVR4nGPkEtGoFmRgYIBhFgZBBhRAWAAARO8BNQihI9wA"
    "AAAASUVORK5CYII=";

// Same RGB pixels as 16-bit-per-channel PNG (hand-built, filter 0).
constexpr char kSyntheticRgb16Png[] =
    "iVBORw0KGgoAAAANSUhEUgAAAAQAAAAEEAIAAAB2A9VqAAAAOUlEQVR42hXJIRIAIAwDwepoHLoziOi6aP7/IzizZkta65y9"
    "0cYES+om0MYEf8wQaGOCP+4l0MYEH6FKDyHDt5yhAAAAAElFTkSuQmCC";

// 8x8 JPEG filled with a flat colour (30, 200, 90).
constexpr char kSyntheticJpeg[] =
    "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAIBAQEBAQIBAQECAgICAgQDAgICAgUEBAMEBgUGBgYFBgYGBwkIBgcJBwYGCAsI"
    "CQoKCgoKBggLDAsKDAkKCgr/2wBDAQICAgICAgUDAwUKBwYHCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoK"
    "CgoKCgoKCgoKCgoKCgr/wAARCAAIAAgDASIAAhEBAxEB/8QAHwAAAQUBAQEBAQEAAAAAAAAAAAECAwQFBgcICQoL/8QAtRAA"
    "AgEDAwIEAwUFBAQAAAF9AQIDAAQRBRIhMUEGE1FhByJxFDKBkaEII0KxwRVS0fAkM2JyggkKFhcYGRolJicoKSo0NTY3ODk6"
    "Q0RFRkdISUpTVFVWV1hZWmNkZWZnaGlqc3R1dnd4eXqDhIWGh4iJipKTlJWWl5iZmqKjpKWmp6ipqrKztLW2t7i5usLDxMXG"
    "x8jJytLT1NXW19jZ2uHi4+Tl5ufo6erx8vP09fb3+Pn6/8QAHwEAAwEBAQEBAQEBAQAAAAAAAAECAwQFBgcICQoL/8QAtREA"
    "AgECBAQDBAcFBAQAAQJ3AAECAxEEBSExBhJBUQdhcRMiMoEIFEKRobHBCSMzUvAVYnLRChYkNOEl8RcYGRomJygpKjU2Nzg5"
    "OkNERUZHSElKU1RVVldYWVpjZGVmZ2hpanN0dXZ3eHl6goOEhYaHiImKkpOUlZaXmJmaoqOkpaanqKmqsrO0tba3uLm6wsPE"
    "xcbHyMnK0tPU1dbX2Nna4uPk5ebn6Onq8vP09fb3+Pn6/9oADAMBAAIRAxEAPwDpKKKK/Fz/ADPP/9k=";

// 24-bit BMP with the same 4x4 pixel pattern as kSyntheticRgbPng.
constexpr char kSyntheticBmp[] =
    "Qk1mAAAAAAAAADYAAAAoAAAABAAAAAQAAAABABgAAAAAADAAAADEDgAAxA4AAAAAAAAAAAAAKEcKKEcbKEcsKEc9KDYKKDYb"
    "KDYsKDY9KCUKKCUbKCUsKCU9KBQKKBQbKBQsKBQ9";

// 4x4 indexed GIF; only geometry is asserted because stb expands the palette.
constexpr char kSyntheticGif[] = "R0lGODdhBAAEAIAAAAAAAAAAACwAAAAABAAEAAAIDwABBBAwYOAAAAQFHhwYEAA7";

// Lossy WebP of the same 4x4 pattern; stb_image has no WebP decoder.
constexpr char kWebpImage[] = "UklGRj4AAABXRUJQVlA4IDIAAACwAQCdASoEAAQAAUAmJYwCdAEO9qIgAP79dFtmiFd+91xtph4YnjqTs+xE1DivmAAAAA==";

// Header-only 40000x1000 PNG: width exceeds the per-side limit.
constexpr char kHugeDimensionsPng[] = "iVBORw0KGgoAAAANSUhEUgAAnEAAAAPoCAIAAAAyoQwEAAAAAElEQVQ1rwYeAAAAAElFTkSuQmCC";

// Header-only 9000x9000 PNG: each side is legal, the pixel count is not.
constexpr char kHugePixelCountPng[] = "iVBORw0KGgoAAAANSUhEUgAAIygAACMoCAIAAADit+XtAAAAAElEQVQ1rwYeAAAAAElFTkSuQmCC";

// PNG signature plus IHDR, truncated before the image data.
constexpr char kTruncatedPng[] = "iVBORw0KGgoAAAANSUhEUgAAAAQAAAAECAIAAAAmkwkpAAAAGElEQQ==";

// Valid IHDR with a non-zlib IDAT: header scan passes, decode fails.
constexpr char kBadPayloadPng[] =
    "iVBORw0KGgoAAAANSUhEUgAAAAQAAAAECAIAAAAmkwkpAAAAEElEQVR0aGlzLWlzLW5vdC16bGliKRKdvgAAAABJRU5ErkJg"
    "gg==";

// The synthetic PNG/16-bit PNG/BMP fixtures all encode this 4x4 pattern.
constexpr int kSyntheticSize = 4;
constexpr int kSyntheticJpegSize = 8;

struct TestResults {
    int passed = 0;
    int failed = 0;
};

void report_failure(TestResults& results, const std::string& message, const char* file, int line) {
    ++results.failed;
    std::cerr << file << ':' << line << ": " << message << '\n';
}

void expect_true(
    TestResults& results,
    bool value,
    const char* expression,
    const char* file,
    int line) {
    if (value) {
        ++results.passed;
        return;
    }
    report_failure(results, std::string("expected ") + expression, file, line);
}

// Fails with the decoder's own error text, which is what makes a broken
// fixture obvious instead of just "false != true".
void expect_decoded(
    TestResults& results,
    bool ok,
    const std::string& error,
    const char* expression,
    const char* file,
    int line) {
    if (ok) {
        ++results.passed;
        return;
    }
    report_failure(results, std::string("expected ") + expression + " to succeed, got: " + error,
                   file, line);
}

// Fails unless the decode failed *and* the message mentions `needle`, so the
// caller-visible reason stays accurate (e.g. WebP must not report "unknown
// image type").
void expect_decode_error(
    TestResults& results,
    bool ok,
    const std::string& error,
    const char* needle,
    const char* file,
    int line) {
    if (ok) {
        report_failure(results, std::string("expected decode to fail mentioning '") + needle + "'",
                       file, line);
        return;
    }
    if (error.find(needle) == std::string::npos) {
        report_failure(results,
                       std::string("error '") + error + "' does not mention '" + needle + "'",
                       file, line);
        return;
    }
    ++results.passed;
}

// Fails when the decode succeeded; used where the exact message is not part of
// the contract (stb_image reports header-scan failures generically).
void expect_decode_fails(
    TestResults& results,
    bool ok,
    const std::string& error,
    const char* file,
    int line) {
    if (!ok) {
        ++results.passed;
        return;
    }
    report_failure(results, "expected decode to fail, but it succeeded (stale error: " + error + ")",
                   file, line);
}

void expect_equal(
    TestResults& results,
    const std::string& actual,
    const std::string& expected,
    const char* expression,
    const char* file,
    int line) {
    if (actual == expected) {
        ++results.passed;
        return;
    }
    report_failure(results,
                   std::string(expression) + " was '" + actual + "', expected '" + expected + "'",
                   file, line);
}

#define AILA_EXPECT_TRUE(results, expression) \
    expect_true((results), (expression), #expression, __FILE__, __LINE__)
#define AILA_EXPECT_DECODED(results, ok, error) \
    expect_decoded((results), (ok), (error), #ok, __FILE__, __LINE__)
#define AILA_EXPECT_DECODE_ERROR(results, ok, error, needle) \
    expect_decode_error((results), (ok), (error), (needle), __FILE__, __LINE__)
#define AILA_EXPECT_DECODE_FAILS(results, ok, error) \
    expect_decode_fails((results), (ok), (error), __FILE__, __LINE__)
#define AILA_EXPECT_EQ(results, actual, expected) \
    expect_equal((results), (actual), (expected), #actual, __FILE__, __LINE__)

std::vector<uint8_t> decode_base64(std::string_view base64_text) {
    std::vector<uint8_t> out;
    out.reserve(base64_text.size() * 3 / 4);

    int val = 0;
    int valb = -8;
    for (char c : base64_text) {
        if (c == '=') break;

        int d = -1;
        if (c >= 'A' && c <= 'Z') d = c - 'A';
        else if (c >= 'a' && c <= 'z') d = c - 'a' + 26;
        else if (c >= '0' && c <= '9') d = c - '0' + 52;
        else if (c == '+') d = 62;
        else if (c == '/') d = 63;

        if (d != -1) {
            val = (val << 6) | d;
            valb += 6;
            if (valb >= 0) {
                out.push_back(static_cast<uint8_t>((val >> valb) & 0xFF));
                valb -= 8;
            }
        }
    }
    return out;
}

std::vector<uint8_t> fixture_bytes(const char* base64_text) {
    return decode_base64(base64_text);
}

bool has_synthetic_pixels(int width, int height, const std::vector<uint8_t>& rgb) {
    if (width != kSyntheticSize || height != kSyntheticSize) return false;
    if (rgb.size() != static_cast<size_t>(kSyntheticSize) * kSyntheticSize * 3u) return false;
    for (int y = 0; y < kSyntheticSize; ++y) {
        for (int x = 0; x < kSyntheticSize; ++x) {
            const uint8_t* px = rgb.data() + (static_cast<size_t>(y) * kSyntheticSize + x) * 3u;
            if (px[0] != 17 * x + 10 || px[1] != 17 * y + 20 || px[2] != 40) return false;
        }
    }
    return true;
}

bool is_close_to(const uint8_t* px, int r, int g, int b, int tolerance) {
    const int dr = static_cast<int>(px[0]) - r;
    const int dg = static_cast<int>(px[1]) - g;
    const int db = static_cast<int>(px[2]) - b;
    return dr >= -tolerance && dr <= tolerance && dg >= -tolerance && dg <= tolerance &&
           db >= -tolerance && db <= tolerance;
}

void decodes_png_rgb(TestResults& results) {
    const std::vector<uint8_t> data = fixture_bytes(kSyntheticRgbPng);
    int width = 0;
    int height = 0;
    std::vector<uint8_t> rgb;
    std::string error;
    const bool ok = read_image_rgb_from_memory(data.data(), data.size(), width, height, rgb, &error);
    AILA_EXPECT_DECODED(results, ok, error);
    AILA_EXPECT_TRUE(results, has_synthetic_pixels(width, height, rgb));
}

void decodes_png_rgba(TestResults& results) {
    const std::vector<uint8_t> data = fixture_bytes(kSyntheticRgbaPng);
    int width = 0;
    int height = 0;
    std::vector<uint8_t> rgb;
    std::string error;
    const bool ok = read_image_rgb_from_memory(data.data(), data.size(), width, height, rgb, &error);
    AILA_EXPECT_DECODED(results, ok, error);
    // Alpha is dropped, colour channels are unchanged.
    AILA_EXPECT_TRUE(results, has_synthetic_pixels(width, height, rgb));
}

void decodes_png_16bit(TestResults& results) {
    const std::vector<uint8_t> data = fixture_bytes(kSyntheticRgb16Png);
    int width = 0;
    int height = 0;
    std::vector<uint8_t> rgb;
    std::string error;
    const bool ok = read_image_rgb_from_memory(data.data(), data.size(), width, height, rgb, &error);
    AILA_EXPECT_DECODED(results, ok, error);
    // 16 bits per channel is narrowed to 8 bits, the encoders expect uint8 RGB.
    AILA_EXPECT_TRUE(results, has_synthetic_pixels(width, height, rgb));
}

void decodes_jpeg(TestResults& results) {
    const std::vector<uint8_t> data = fixture_bytes(kSyntheticJpeg);
    int width = 0;
    int height = 0;
    std::vector<uint8_t> rgb;
    std::string error;
    const bool ok = read_image_rgb_from_memory(data.data(), data.size(), width, height, rgb, &error);
    AILA_EXPECT_DECODED(results, ok, error);
    AILA_EXPECT_TRUE(results, width == kSyntheticJpegSize && height == kSyntheticJpegSize);
    AILA_EXPECT_TRUE(results,
                     rgb.size() == static_cast<size_t>(kSyntheticJpegSize) * kSyntheticJpegSize * 3u);
    // JPEG is lossy, so allow a tolerance around the flat source colour.
    bool flat = rgb.size() == static_cast<size_t>(kSyntheticJpegSize) * kSyntheticJpegSize * 3u;
    for (size_t i = 0; flat && i + 2 < rgb.size(); i += 3) {
        flat = is_close_to(rgb.data() + i, 30, 200, 90, 16);
    }
    AILA_EXPECT_TRUE(results, flat);
}

void decodes_bmp(TestResults& results) {
    const std::vector<uint8_t> data = fixture_bytes(kSyntheticBmp);
    int width = 0;
    int height = 0;
    std::vector<uint8_t> rgb;
    std::string error;
    const bool ok = read_image_rgb_from_memory(data.data(), data.size(), width, height, rgb, &error);
    AILA_EXPECT_DECODED(results, ok, error);
    AILA_EXPECT_TRUE(results, has_synthetic_pixels(width, height, rgb));
}

void decodes_gif(TestResults& results) {
    // No STBI_ONLY_* allowlist is defined, so GIF decoding (default in
    // stb_image) must keep working. The palette is not asserted, only geometry.
    const std::vector<uint8_t> data = fixture_bytes(kSyntheticGif);
    int width = 0;
    int height = 0;
    std::vector<uint8_t> rgb;
    std::string error;
    const bool ok = read_image_rgb_from_memory(data.data(), data.size(), width, height, rgb, &error);
    AILA_EXPECT_DECODED(results, ok, error);
    AILA_EXPECT_TRUE(results, width == kSyntheticSize && height == kSyntheticSize);
    AILA_EXPECT_TRUE(results,
                     rgb.size() == static_cast<size_t>(kSyntheticSize) * kSyntheticSize * 3u);
}

void rejects_webp(TestResults& results) {
    // stb_image has no WebP decoder; the error must say so instead of claiming
    // the data is corrupt.
    const std::vector<uint8_t> data = fixture_bytes(kWebpImage);
    int width = 0;
    int height = 0;
    std::vector<uint8_t> rgb;
    std::string error;
    const bool ok = read_image_rgb_from_memory(data.data(), data.size(), width, height, rgb, &error);
    AILA_EXPECT_DECODE_ERROR(results, ok, error, "WebP");
}

void rejects_corrupt_and_empty_input(TestResults& results) {
    {
        const std::vector<uint8_t> data = fixture_bytes(kTruncatedPng);
        int width = 0;
        int height = 0;
        std::vector<uint8_t> rgb;
        std::string error;
        const bool ok = read_image_rgb_from_memory(data.data(), data.size(), width, height, rgb, &error);
        AILA_EXPECT_DECODE_FAILS(results, ok, error);
    }
    {
        // Header is decodable, the compressed payload is not.
        const std::vector<uint8_t> data = fixture_bytes(kBadPayloadPng);
        int width = 0;
        int height = 0;
        std::vector<uint8_t> rgb;
        std::string error;
        const bool ok = read_image_rgb_from_memory(data.data(), data.size(), width, height, rgb, &error);
        AILA_EXPECT_DECODE_ERROR(results, ok, error, "Image decode failed");
    }
    {
        const std::vector<uint8_t> garbage = {0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77,
                                              0x88, 0x99, 0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0xff};
        int width = 0;
        int height = 0;
        std::vector<uint8_t> rgb;
        std::string error;
        const bool ok =
            read_image_rgb_from_memory(garbage.data(), garbage.size(), width, height, rgb, &error);
        AILA_EXPECT_DECODE_ERROR(results, ok, error, "Unrecognized or corrupt image data");
    }
    {
        int width = 0;
        int height = 0;
        std::vector<uint8_t> rgb;
        std::string error;
        const bool ok = read_image_rgb_from_memory(nullptr, 0, width, height, rgb, &error);
        AILA_EXPECT_DECODE_ERROR(results, ok, error, "empty");
    }
    {
        // Rejected from `size` alone; the buffer is never read.
        const uint8_t dummy = 0;
        int width = 0;
        int height = 0;
        std::vector<uint8_t> rgb;
        std::string error;
        const size_t too_large = static_cast<size_t>(std::numeric_limits<int>::max()) + 1u;
        const bool ok = read_image_rgb_from_memory(&dummy, too_large, width, height, rgb, &error);
        AILA_EXPECT_DECODE_ERROR(results, ok, error, "too large");
    }
}

void rejects_oversized_images(TestResults& results) {
    {
        const std::vector<uint8_t> data = fixture_bytes(kHugeDimensionsPng);
        int width = 0;
        int height = 0;
        std::vector<uint8_t> rgb;
        std::string error;
        const bool ok = read_image_rgb_from_memory(data.data(), data.size(), width, height, rgb, &error);
        AILA_EXPECT_DECODE_ERROR(results, ok, error, "dimensions are too large");
    }
    {
        const std::vector<uint8_t> data = fixture_bytes(kHugePixelCountPng);
        int width = 0;
        int height = 0;
        std::vector<uint8_t> rgb;
        std::string error;
        const bool ok = read_image_rgb_from_memory(data.data(), data.size(), width, height, rgb, &error);
        AILA_EXPECT_DECODE_ERROR(results, ok, error, "too many pixels");
    }
}

void converts_uris_and_percent_escapes(TestResults& results) {
    AILA_EXPECT_EQ(results, uri_to_local_path("/tmp/a b.png"), "/tmp/a b.png");
    AILA_EXPECT_EQ(results, uri_to_local_path("/tmp/a%20b.png"), "/tmp/a b.png");
    AILA_EXPECT_EQ(results, uri_to_local_path("file:///tmp/a%20b.png"), "/tmp/a b.png");
    AILA_EXPECT_EQ(results, uri_to_local_path("file://localhost/tmp/a%20b.png"), "/tmp/a b.png");
    // The drive letter is only recognisable after percent decoding.
    AILA_EXPECT_EQ(results, uri_to_local_path("file:///C%3A/img/a.png"), "C:/img/a.png");
    AILA_EXPECT_EQ(results, uri_to_local_path("file://localhost/C%3A/img/a.png"), "C:/img/a.png");
    AILA_EXPECT_EQ(results, percent_decode("100%25 %41%4a"), "100% AJ");
    AILA_EXPECT_EQ(results, percent_decode("bad%zz%4"), "bad%zz%4");
}

void decodes_files_and_file_uris(TestResults& results) {
    aila::test::ScopedTempDir temp_dir("aila_vision_decode_tests");
    const std::filesystem::path& dir = temp_dir.path();

    // A space in the name exercises the percent-encoded URI form below.
    const std::filesystem::path file = dir / "synthetic a.png";
    const std::vector<uint8_t> data = fixture_bytes(kSyntheticRgbPng);
    {
        std::ofstream out(file, std::ios::binary);
        out.write(reinterpret_cast<const char*>(data.data()),
                  static_cast<std::streamsize>(data.size()));
        AILA_EXPECT_TRUE(results, out.good());
    }

    const std::string escaped_path = [](std::string path) {
        std::string out;
        out.reserve(path.size());
        for (char c : path) {
            if (c == ' ') {
                out += "%20";
            } else {
                out += c;
            }
        }
        return out;
    }(file.generic_string());

    const std::string uri_path =
        (!escaped_path.empty() && escaped_path.front() == '/') ? escaped_path : ("/" + escaped_path);
    const std::vector<std::string> uris = {
        file.string(),
        "file://" + uri_path,
        "file://localhost" + uri_path,
    };
    for (const std::string& uri : uris) {
        int width = 0;
        int height = 0;
        std::vector<uint8_t> rgb;
        std::string error;
        const bool ok = read_image_rgb(uri, width, height, rgb, &error);
        AILA_EXPECT_DECODED(results, ok, error);
        AILA_EXPECT_TRUE(results, has_synthetic_pixels(width, height, rgb));
    }

    {
        // A directory is not a regular file.
        int width = 0;
        int height = 0;
        std::vector<uint8_t> rgb;
        std::string error;
        const bool ok = read_image_rgb(dir.string(), width, height, rgb, &error);
        AILA_EXPECT_DECODE_ERROR(results, ok, error, "not a regular file");
    }
    {
        int width = 0;
        int height = 0;
        std::vector<uint8_t> rgb;
        std::string error;
        const bool ok = read_image_rgb((dir / "missing.png").string(), width, height, rgb, &error);
        AILA_EXPECT_DECODE_ERROR(results, ok, error, "does not exist");
    }
    {
        // No network fetch: HTTP(S) URLs are rejected before touching the disk.
        int width = 0;
        int height = 0;
        std::vector<uint8_t> rgb;
        std::string error;
        const bool ok = read_image_rgb("https://example.invalid/a.png", width, height, rgb, &error);
        AILA_EXPECT_DECODE_ERROR(results, ok, error, "HTTP/HTTPS");
    }
    {
        // Sparse file above the 32 MiB input limit.
        const std::filesystem::path big = dir / "too_big.png";
        {
            std::ofstream out(big, std::ios::binary);
            out.seekp(static_cast<std::streamoff>(32u * 1024u * 1024u));
            out.put('\0');
            AILA_EXPECT_TRUE(results, out.good());
        }
        int width = 0;
        int height = 0;
        std::vector<uint8_t> rgb;
        std::string error;
        const bool ok = read_image_rgb(big.string(), width, height, rgb, &error);
        AILA_EXPECT_DECODE_ERROR(results, ok, error, "too large");
    }
}

} // namespace

int main() {
    TestResults results;
    decodes_png_rgb(results);
    decodes_png_rgba(results);
    decodes_png_16bit(results);
    decodes_jpeg(results);
    decodes_bmp(results);
    decodes_gif(results);
    rejects_webp(results);
    rejects_corrupt_and_empty_input(results);
    rejects_oversized_images(results);
    converts_uris_and_percent_escapes(results);
    decodes_files_and_file_uris(results);

    std::cout << "AilaVisionDecodeTests: " << results.passed << " passed, " << results.failed
              << " failed\n";
    return results.failed == 0 ? 0 : 1;
}
