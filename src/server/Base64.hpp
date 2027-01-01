#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace aila::server {

enum class Base64Status {
    Ok,
    InvalidCharacter,
    InvalidPadding,
    TrailingDataAfterPadding,
    OutputTooLarge,
    EmptyOutput,
};

namespace base64_detail {

inline constexpr int8_t kInvalid = -1;
inline constexpr int8_t kWhitespace = -2;
inline constexpr int8_t kPad = -3;

constexpr std::array<int8_t, 256> MakeDecodeLut() noexcept {
    std::array<int8_t, 256> lut{};
    for (size_t i = 0; i < 256; ++i) {
        lut[i] = kInvalid;
    }
    for (size_t i = 'A'; i <= 'Z'; ++i) {
        lut[i] = static_cast<int8_t>(i - 'A');
    }
    for (size_t i = 'a'; i <= 'z'; ++i) {
        lut[i] = static_cast<int8_t>(i - 'a' + 26);
    }
    for (size_t i = '0'; i <= '9'; ++i) {
        lut[i] = static_cast<int8_t>(i - '0' + 52);
    }
    lut[static_cast<unsigned char>('+')] = 62;
    lut[static_cast<unsigned char>('/')] = 63;
    lut[static_cast<unsigned char>(' ')] = kWhitespace;
    lut[static_cast<unsigned char>('\t')] = kWhitespace;
    lut[static_cast<unsigned char>('\r')] = kWhitespace;
    lut[static_cast<unsigned char>('\n')] = kWhitespace;
    lut[static_cast<unsigned char>('=')] = kPad;
    return lut;
}

inline constexpr std::array<int8_t, 256> kDecodeLut = MakeDecodeLut();

} // namespace base64_detail

// Single-pass strict quartet base64 decoder.
// Skips ASCII whitespace (' ', '\t', '\r', '\n') without allocating an
// intermediate cleaned string. Requires non-empty output, a non-whitespace
// character count divisible by 4, valid padding only in the final quartet,
// and no non-whitespace characters after padding.
inline bool DecodeBase64StrictLut(std::string_view input, std::string& output) {
    using namespace base64_detail;
    output.clear();
    if (input.empty()) {
        return false;
    }

    const size_t maxOut = (input.size() / 4) * 3;
    if (maxOut == 0) {
        return false;
    }
    output.resize(maxOut);

    char* const outBase = output.data();
    char* out = outBase;
    const char* p = input.data();
    const char* const end = p + input.size();
    const int8_t* const lut = kDecodeLut.data();

    int8_t quartet[4] = {};
    int quartetLen = 0;
    bool seenPad = false;

    while (p < end) {
        if (quartetLen == 0 && !seenPad) {
            while ((end - p) >= 4) {
                const int8_t a = lut[static_cast<unsigned char>(p[0])];
                const int8_t b = lut[static_cast<unsigned char>(p[1])];
                const int8_t c = lut[static_cast<unsigned char>(p[2])];
                const int8_t d = lut[static_cast<unsigned char>(p[3])];
                if ((a | b | c | d) < 0) {
                    break;
                }
                const uint32_t triple = (static_cast<uint32_t>(a) << 18) |
                                        (static_cast<uint32_t>(b) << 12) |
                                        (static_cast<uint32_t>(c) << 6) |
                                        static_cast<uint32_t>(d);
                out[0] = static_cast<char>((triple >> 16) & 0xFF);
                out[1] = static_cast<char>((triple >> 8) & 0xFF);
                out[2] = static_cast<char>(triple & 0xFF);
                out += 3;
                p += 4;
            }
            if (p == end) {
                break;
            }
        }

        const int8_t v = lut[static_cast<unsigned char>(*p++)];
        if (v == kWhitespace) {
            continue;
        }
        if (v == kInvalid || seenPad) {
            output.clear();
            return false;
        }

        quartet[quartetLen++] = v;
        if (quartetLen == 4) {
            const int8_t a = quartet[0];
            const int8_t b = quartet[1];
            const int8_t c = quartet[2];
            const int8_t d = quartet[3];
            if (a < 0 || b < 0 || (c == kPad && d != kPad)) {
                output.clear();
                return false;
            }

            const uint32_t triple = (static_cast<uint32_t>(a) << 18) |
                                    (static_cast<uint32_t>(b) << 12) |
                                    (static_cast<uint32_t>(c == kPad ? 0 : c) << 6) |
                                    static_cast<uint32_t>(d == kPad ? 0 : d);
            *out++ = static_cast<char>((triple >> 16) & 0xFF);
            if (c != kPad) {
                *out++ = static_cast<char>((triple >> 8) & 0xFF);
            }
            if (d != kPad) {
                *out++ = static_cast<char>(triple & 0xFF);
            }
            if (c == kPad || d == kPad) {
                seenPad = true;
            }
            quartetLen = 0;
        }
    }

    const size_t written = static_cast<size_t>(out - outBase);
    if (quartetLen != 0 || written == 0) {
        output.clear();
        return false;
    }
    output.resize(written);
    return true;
}

// Single-pass bounded base64 decoder for image data URIs.
// Skips ASCII whitespace (' ', '\t', '\r', '\n'), accepts valid padded or
// unpadded payloads, caps allocation and decoded output at maxOutputBytes
// (when non-zero), and returns distinct error reasons.
inline Base64Status DecodeBase64Bounded(std::string_view input, std::string& output,
                                        size_t maxOutputBytes) {
    using namespace base64_detail;
    output.clear();

    const size_t rem = input.size() % 4;
    const size_t estimatedBytes = (input.size() / 4) * 3 + (rem >= 2 ? (rem - 1) : 0);
    const size_t cap =
        maxOutputBytes > 0 ? std::min(estimatedBytes, maxOutputBytes) : estimatedBytes;
    output.resize(cap);

    char* const outBase = output.data();
    char* out = outBase;
    char* const outLimit = outBase + cap;
    const char* p = input.data();
    const char* const end = p + input.size();
    const int8_t* const lut = kDecodeLut.data();

    uint32_t bitBuf = 0;
    int bitCount = 0;
    int padCount = 0;

    while (p < end) {
        if (bitCount == 0 && padCount == 0) {
            while ((end - p) >= 4 && (outLimit - out) >= 3) {
                const int8_t a = lut[static_cast<unsigned char>(p[0])];
                const int8_t b = lut[static_cast<unsigned char>(p[1])];
                const int8_t c = lut[static_cast<unsigned char>(p[2])];
                const int8_t d = lut[static_cast<unsigned char>(p[3])];
                if ((a | b | c | d) < 0) {
                    break;
                }
                const uint32_t triple = (static_cast<uint32_t>(a) << 18) |
                                        (static_cast<uint32_t>(b) << 12) |
                                        (static_cast<uint32_t>(c) << 6) |
                                        static_cast<uint32_t>(d);
                out[0] = static_cast<char>((triple >> 16) & 0xFF);
                out[1] = static_cast<char>((triple >> 8) & 0xFF);
                out[2] = static_cast<char>(triple & 0xFF);
                out += 3;
                p += 4;
            }
            if (p == end) {
                break;
            }
        }

        const int8_t v = lut[static_cast<unsigned char>(*p++)];
        if (v == kWhitespace) {
            continue;
        }
        if (v == kPad) {
            ++padCount;
            if (padCount > 2) {
                output.clear();
                return Base64Status::InvalidPadding;
            }
            continue;
        }
        if (padCount > 0) {
            output.clear();
            return Base64Status::TrailingDataAfterPadding;
        }
        if (v < 0) {
            output.clear();
            return Base64Status::InvalidCharacter;
        }

        bitBuf = (bitBuf << 6) | static_cast<uint32_t>(v);
        bitCount += 6;
        if (bitCount >= 8) {
            if (out >= outLimit) {
                output.clear();
                return Base64Status::OutputTooLarge;
            }
            bitCount -= 8;
            *out++ = static_cast<char>((bitBuf >> bitCount) & 0xFF);
        }
    }

    const size_t written = static_cast<size_t>(out - outBase);
    if (written == 0) {
        output.clear();
        return Base64Status::EmptyOutput;
    }
    output.resize(written);
    return Base64Status::Ok;
}

} // namespace aila::server
