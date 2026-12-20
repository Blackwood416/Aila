#include "server/TuiDashboard.hpp"
#include "server/TuiHttpClient.hpp"

#include <json/json.h>

#include <atomic>
#include <condition_variable>
#include <mutex>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iomanip>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <Windows.h>
#include <conio.h>
#else
#include <csignal>
#include <poll.h>
#include <sys/ioctl.h>
#include <termios.h>
#include <unistd.h>
#endif

namespace aila::server::tui {

namespace {

// ---------------------------------------------------------------------------
// Theme palette: Strict Monochrome Bipolar Luminance System (assets/banner.svg)
// Luminance contrast encodes degree/severity with zero chromatic distraction.
// ---------------------------------------------------------------------------
struct Rgb {
    uint8_t r = 0;
    uint8_t g = 0;
    uint8_t b = 0;
};

constexpr Rgb kColPureBlack{0, 0, 0};          // #000000 (Banner dark / Light peak ink)
constexpr Rgb kColObsidianBg{7, 9, 13};        // #07090d (Global dark hemisphere canvas)
constexpr Rgb kColSurface{11, 14, 19};         // #0b0e13 (Compact panel bg)
constexpr Rgb kColSurfaceAlt{18, 22, 29};      // #12161d (Inactive dark tab pill / hover)
constexpr Rgb kColBorder{30, 36, 46};          // #1e242e (Dark bar track)
constexpr Rgb kColBorderStrong{52, 60, 74};    // #343c4a (Dark hairline divider)
constexpr Rgb kColDim{74, 82, 96};             // #4a5260 (Idle / DBG dim)
constexpr Rgb kColMuted{114, 124, 140};        // #727c8c (Labels & timestamps)
constexpr Rgb kColText{226, 232, 240};         // #e2e8f0 (Primary readable silver)
constexpr Rgb kColPureWhite{255, 255, 255};    // #ffffff (Peak dark ink / Global light canvas)

// Dark-side luminance semantic aliases (high -> peak white, mid -> silver, low -> slate)
constexpr Rgb kColCobalt{146, 156, 172};       // L_Mid (cached / secondary bars)
constexpr Rgb kColEmerald{255, 255, 255};      // L_Peak (active / generating / specular)
constexpr Rgb kColSky{204, 212, 224};          // L_High (prefill / high ratio)
constexpr Rgb kColAmber{216, 222, 232};        // L_Warn (elevated / host RAM distinction)
constexpr Rgb kColRose{255, 255, 255};         // L_Crit (critical peak)
constexpr Rgb kColTealDeep{46, 52, 62};
constexpr Rgb kColTealBright{152, 162, 176};

// Light-side (#FFFFFF canvas) monochrome ink ramp (0% -> 88% luma)
constexpr Rgb kColLightBg{255, 255, 255};      // #ffffff
constexpr Rgb kColLightInk{0, 0, 0};           // #000000 (Peak / Hot / Decode)
constexpr Rgb kColLightStrong{28, 33, 40};     // #1c2128 (Strong ink)
constexpr Rgb kColLightSlate{78, 88, 102};     // #4e5866 (Prefill wave / warm tier)
constexpr Rgb kColLightMuted{118, 128, 142};   // #76808e (Secondary labels / uptime)
constexpr Rgb kColLightDivider{196, 204, 216}; // #c4ccd8 (Horizontal rule on white)
constexpr Rgb kColLightTrack{222, 228, 236};   // #dee4ec (Empty bar track on white)
constexpr Rgb kColLightCobalt{58, 66, 78};
constexpr Rgb kColLightEmerald{0, 0, 0};
constexpr Rgb kColLightAmber{78, 88, 102};
constexpr Rgb kColLightRose{0, 0, 0};

std::string Fg(const Rgb& c, bool plain) {
    if (plain) return {};
    char buf[32];
    std::snprintf(buf, sizeof(buf), "\x1b[38;2;%u;%u;%um", c.r, c.g, c.b);
    return std::string(buf);
}

std::string Bg(const Rgb& c, bool plain) {
    if (plain) return {};
    char buf[32];
    std::snprintf(buf, sizeof(buf), "\x1b[48;2;%u;%u;%um", c.r, c.g, c.b);
    return std::string(buf);
}

std::string Bold(bool plain) { return plain ? std::string() : std::string("\x1b[1m"); }
std::string Reset(bool plain) { return plain ? std::string() : std::string("\x1b[0m"); }

// ---------------------------------------------------------------------------
// UTF-8 decoding & display width utilities
// ---------------------------------------------------------------------------
uint32_t DecodeUtf8(std::string_view s, size_t& pos) noexcept {
    if (pos >= s.size()) return 0;
    const uint8_t b0 = static_cast<uint8_t>(s[pos]);
    if (b0 < 0x80) {
        ++pos;
        return b0;
    }
    if ((b0 & 0xE0) == 0xC0 && pos + 1 < s.size()) {
        const uint8_t b1 = static_cast<uint8_t>(s[pos + 1]);
        if ((b1 & 0xC0) == 0x80) {
            pos += 2;
            return ((b0 & 0x1F) << 6) | (b1 & 0x3F);
        }
    } else if ((b0 & 0xF0) == 0xE0 && pos + 2 < s.size()) {
        const uint8_t b1 = static_cast<uint8_t>(s[pos + 1]);
        const uint8_t b2 = static_cast<uint8_t>(s[pos + 2]);
        if ((b1 & 0xC0) == 0x80 && (b2 & 0xC0) == 0x80) {
            pos += 3;
            return ((b0 & 0x0F) << 12) | ((b1 & 0x3F) << 6) | (b2 & 0x3F);
        }
    } else if ((b0 & 0xF8) == 0xF0 && pos + 3 < s.size()) {
        const uint8_t b1 = static_cast<uint8_t>(s[pos + 1]);
        const uint8_t b2 = static_cast<uint8_t>(s[pos + 2]);
        const uint8_t b3 = static_cast<uint8_t>(s[pos + 3]);
        if ((b1 & 0xC0) == 0x80 && (b2 & 0xC0) == 0x80 && (b3 & 0xC0) == 0x80) {
            pos += 4;
            return ((b0 & 0x07) << 18) | ((b1 & 0x3F) << 12) | ((b2 & 0x3F) << 6) | (b3 & 0x3F);
        }
    }
    ++pos;
    return 0xFFFD;
}

bool IsZeroWidthCodepoint(uint32_t cp) noexcept {
    return cp == 0 ||
           (cp >= 0x0300 && cp <= 0x036F) ||
           (cp >= 0x1AB0 && cp <= 0x1AFF) ||
           (cp >= 0x1DC0 && cp <= 0x1DFF) ||
           (cp >= 0x200B && cp <= 0x200F) ||
           (cp >= 0x202A && cp <= 0x202E) ||
           (cp >= 0xFE00 && cp <= 0xFE0F) ||
           cp == 0xFEFF;
}

bool IsDoubleWidthCodepoint(uint32_t cp) noexcept {
    return (cp >= 0x1100 &&
            (cp <= 0x115F || cp == 0x2329 || cp == 0x232A ||
             (cp >= 0x2E80 && cp <= 0x303E) ||
             (cp >= 0x3040 && cp <= 0x33FF) ||
             (cp >= 0x3400 && cp <= 0x4DBF) ||
             (cp >= 0x4E00 && cp <= 0x9FFF) ||
             (cp >= 0xA960 && cp <= 0xA97F) ||
             (cp >= 0xAC00 && cp <= 0xD7A3) ||
             (cp >= 0xF900 && cp <= 0xFAFF) ||
             (cp >= 0xFE10 && cp <= 0xFE6F) ||
             (cp >= 0xFF00 && cp <= 0xFF60) ||
             (cp >= 0xFFE0 && cp <= 0xFFE6) ||
             (cp >= 0x1F300 && cp <= 0x1FAFF) ||
             (cp >= 0x20000 && cp <= 0x3FFFD)));
}

int CodepointWidth(uint32_t cp) noexcept {
    if (cp < 0x20 || (cp >= 0x7F && cp < 0xA0)) return 0;
    if (IsZeroWidthCodepoint(cp)) return 0;
    if (IsDoubleWidthCodepoint(cp)) return 2;
    return 1;
}

bool SkipAnsiCsi(std::string_view s, size_t& i) noexcept {
    if (i + 1 >= s.size() || s[i] != '\x1b' || s[i + 1] != '[') return false;
    size_t j = i + 2;
    while (j < s.size() && static_cast<uint8_t>(s[j]) >= 0x30 && static_cast<uint8_t>(s[j]) <= 0x3F) ++j;
    while (j < s.size() && static_cast<uint8_t>(s[j]) >= 0x20 && static_cast<uint8_t>(s[j]) <= 0x2F) ++j;
    if (j < s.size() && static_cast<uint8_t>(s[j]) >= 0x40 && static_cast<uint8_t>(s[j]) <= 0x7E) {
        i = j + 1;
        return true;
    }
    return false;
}

std::string SanitizeTuiText(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    size_t i = 0;
    while (i < s.size()) {
        if (SkipAnsiCsi(s, i)) continue;
        const size_t charStart = i;
        const uint32_t cp = DecodeUtf8(s, i);
        if (cp < 0x20u || (cp >= 0x7Fu && cp <= 0x9Fu)) {
            out.push_back(' ');
        } else {
            out.append(s.substr(charStart, i - charStart));
        }
    }
    return out;
}

// Truncates visible text (ignoring valid ANSI CSI sequences) to at most maxWidth columns.
std::string TruncatePlainWidth(std::string_view s, int maxWidth, bool ellipsis, int* outWidth = nullptr) {
    if (maxWidth <= 0) {
        if (outWidth) *outWidth = 0;
        return {};
    }
    const int total = Utf8DisplayWidth(s);
    if (total <= maxWidth) {
        if (outWidth) *outWidth = total;
        return std::string(s);
    }
    const std::string ell = ellipsis && maxWidth >= 2 ? "~" : "";
    const int ellWidth = static_cast<int>(ell.size());
    const int limit = maxWidth - ellWidth;

    std::string out;
    out.reserve(s.size());
    int cur = 0;
    size_t i = 0;
    bool sawAnsi = false;
    while (i < s.size()) {
        const size_t csiStart = i;
        if (SkipAnsiCsi(s, i)) {
            out.append(s.substr(csiStart, i - csiStart));
            sawAnsi = true;
            continue;
        }
        const size_t charStart = i;
        const uint32_t cp = DecodeUtf8(s, i);
        const int w = CodepointWidth(cp);
        if (cur + w > limit) break;
        out.append(s.substr(charStart, i - charStart));
        cur += w;
    }
    if (sawAnsi) out.append("\x1b[0m");
    if (!ell.empty()) {
        out.append(ell);
        cur += ellWidth;
    }
    if (outWidth) *outWidth = cur;
    return out;
}

// ---------------------------------------------------------------------------
// Formatting helpers
// ---------------------------------------------------------------------------
std::string FmtDouble(double v, int decimals = 1) {
    if (!std::isfinite(v)) v = 0.0;
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(decimals) << v;
    return oss.str();
}

std::string FmtBytesGiB(uint64_t bytes, int decimals = 2) {
    const double gib = static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0);
    return FmtDouble(gib, decimals);
}

std::string FmtCompactInt(uint64_t v) {
    if (v >= 1000000ULL) {
        return FmtDouble(static_cast<double>(v) / 1000000.0, v >= 10000000ULL ? 1 : 2) + "M";
    }
    if (v >= 10000ULL) {
        return FmtDouble(static_cast<double>(v) / 1000.0, 0) + "K";
    }
    if (v >= 1000ULL) {
        return FmtDouble(static_cast<double>(v) / 1000.0, 1) + "K";
    }
    return std::to_string(v);
}

std::string FmtUptime(int64_t sec) {
    if (sec < 0) sec = 0;
    const int64_t d = sec / 86400;
    const int64_t h = (sec % 86400) / 3600;
    const int64_t m = (sec % 3600) / 60;
    const int64_t s = sec % 60;
    char buf[48];
    if (d > 0) {
        std::snprintf(buf, sizeof(buf), "%lldd %02lld:%02lld:%02lld",
                      static_cast<long long>(d), static_cast<long long>(h),
                      static_cast<long long>(m), static_cast<long long>(s));
    } else {
        std::snprintf(buf, sizeof(buf), "%02lld:%02lld:%02lld",
                      static_cast<long long>(h), static_cast<long long>(m),
                      static_cast<long long>(s));
    }
    return std::string(buf);
}

std::string PadStyledRow(std::string_view styledContent, int targetWidth, const Rgb& bgCol, bool plain) {
    int visW = 0;
    std::string clipped = TruncatePlainWidth(styledContent, targetWidth, true, &visW);
    std::string out = Bg(bgCol, plain);
    out.append(clipped);
    if (visW < targetWidth) {
        out.append(Reset(plain));
        out.append(Bg(bgCol, plain));
        out.append(static_cast<size_t>(targetWidth - visW), ' ');
    }
    out.append(Reset(plain));
    return out;
}

struct BoxChars {
    const char* tl;
    const char* tr;
    const char* bl;
    const char* br;
    const char* h;
    const char* v;
    const char* full;
    const char* empty;
    const char* div;
};

BoxChars GetBoxChars(bool plain) {
    if (plain) {
        return {"+", "+", "+", "+", "-", "|", "#", ".", "|"};
    }
    return {"┌", "┐", "└", "┘", "─", "│", "█", "░", "│"};
}

std::string RepeatStr(std::string_view unit, int count) {
    if (count <= 0 || unit.empty()) return {};
    std::string out;
    out.reserve(unit.size() * static_cast<size_t>(count));
    for (int i = 0; i < count; ++i) out.append(unit);
    return out;
}

// Draws a progress bar with exact width `barW` cells.
std::string RenderProgressBar(double pct, int barW, const Rgb& fillCol, const Rgb& emptyCol,
                              const Rgb& bgCol, bool plain) {
    if (barW <= 0) return {};
    const double clamped = std::clamp(pct, 0.0, 100.0);
    const double exact = clamped * static_cast<double>(barW) / 100.0;
    const int whole = std::min(barW, static_cast<int>(std::floor(exact)));
    const int remIdx = std::clamp(static_cast<int>(std::floor((exact - whole) * 8.0)), 0, 7);
    static constexpr const char* kBlocks[8] = {" ", "▏", "▎", "▍", "▌", "▋", "▊", "▉"};

    std::string out = Bg(bgCol, plain);
    if (whole > 0) {
        out += Fg(fillCol, plain);
        for (int i = 0; i < whole; ++i) out += plain ? "#" : "█";
    }
    int used = whole;
    if (used < barW && remIdx > 0 && !plain) {
        out += Fg(fillCol, plain);
        out += kBlocks[remIdx];
        ++used;
    }
    if (used < barW) {
        out += Fg(emptyCol, plain);
        for (int i = used; i < barW; ++i) out += plain ? "." : "░";
    }
    return out;
}

// Draws a segmented bar (e.g. VRAM: Static | KV | Experts | Free).
std::string RenderSegmentedBar(int barW,
                               const std::vector<std::pair<double, Rgb>>& segments,
                               const Rgb& emptyCol,
                               const Rgb& bgCol,
                               bool plain) {
    if (barW <= 0) return {};
    double totalVal = 0.0;
    for (const auto& s : segments) totalVal += std::max(0.0, s.first);
    if (totalVal <= 0.0) {
        return RenderProgressBar(0.0, barW, emptyCol, emptyCol, bgCol, plain);
    }

    std::string out = Bg(bgCol, plain);
    int written = 0;
    double acc = 0.0;
    for (size_t idx = 0; idx < segments.size(); ++idx) {
        acc += std::max(0.0, segments[idx].first);
        const int targetCols = (idx + 1 == segments.size())
            ? barW
            : std::min(barW, static_cast<int>(std::llround(acc / totalVal * static_cast<double>(barW))));
        const int count = std::max(0, targetCols - written);
        if (count > 0) {
            out += Fg(segments[idx].second, plain);
            const char* ch = plain ? (idx == 0 ? "S" : (idx == 1 ? "K" : (idx == 2 ? "E" : "."))) : "█";
            if (idx + 1 == segments.size() && segments[idx].second.r == emptyCol.r &&
                segments[idx].second.g == emptyCol.g && segments[idx].second.b == emptyCol.b) {
                ch = plain ? "." : "░";
            }
            for (int k = 0; k < count; ++k) out += ch;
            written += count;
        }
    }
    while (written < barW) {
        out += Fg(emptyCol, plain) + (plain ? "." : "░");
        ++written;
    }
    return out;
}

// Renders a multi-row Braille high-resolution sparkline (2x4 subpixels per cell).
// Uses resampled full-width mapping and dynamic floor so decode/prefill waves remain crisp.
std::vector<std::string> RenderBrailleSparkline(const std::vector<double>& values,
                                                int width,
                                                int height,
                                                double maxScaleHint,
                                                const Rgb& lineCol,
                                                const Rgb& bgCol,
                                                bool plain,
                                                double* outPeak = nullptr) {
    if (width <= 0 || height <= 0) return {};
    double peak = maxScaleHint > 0.0 ? maxScaleHint : 1.0;
    double low = peak;
    bool anyPos = false;
    for (double v : values) {
        if (std::isfinite(v) && v > 0.0) {
            anyPos = true;
            if (v > peak) peak = v;
            if (v < low) low = v;
        }
    }
    if (!anyPos) low = 0.0;
    // Dynamic baseline when active band is narrow (e.g., 100..130 tok/s) so jitter stays visible
    double base = 0.0;
    if (anyPos && low > 0.0 && (peak - low) < peak * 0.45) {
        base = std::max(0.0, low - (peak - low) * 0.45);
    }
    const double span = std::max(1e-6, peak - base);
    if (outPeak) *outPeak = peak;

    auto sampleResampled = [&](int idx, int totalCols) -> double {
        if (values.empty()) return 0.0;
        if (values.size() == 1 || totalCols <= 1) return std::max(0.0, values.back());
        const double pos = static_cast<double>(idx) * static_cast<double>(values.size() - 1) / static_cast<double>(totalCols - 1);
        const size_t i0 = static_cast<size_t>(std::floor(pos));
        const size_t i1 = std::min(values.size() - 1, i0 + 1);
        const double frac = pos - static_cast<double>(i0);
        const double v0 = std::max(0.0, values[i0]);
        const double v1 = std::max(0.0, values[i1]);
        return v0 + (v1 - v0) * frac;
    };

    if (plain) {
        static constexpr const char* kAsciiLevels = " .:-=+*#%@";
        std::vector<std::string> rows(static_cast<size_t>(height), std::string(static_cast<size_t>(width), ' '));
        for (int x = 0; x < width; ++x) {
            const double val = sampleResampled(x, width);
            const double norm = val <= 0.0 ? 0.0 : std::clamp((val - base) / span, 0.05, 1.0);
            const double subH = norm * static_cast<double>(height);
            for (int r = 0; r < height; ++r) {
                const int rowFromBottom = height - 1 - r;
                if (subH >= rowFromBottom + 1) {
                    rows[static_cast<size_t>(r)][static_cast<size_t>(x)] = '#';
                } else if (subH > rowFromBottom) {
                    const int lvl = std::clamp(static_cast<int>((subH - rowFromBottom) * 9.0), 1, 9);
                    rows[static_cast<size_t>(r)][static_cast<size_t>(x)] = kAsciiLevels[lvl];
                }
            }
        }
        return rows;
    }

    static constexpr uint8_t kLeftBits[4] = {0x01, 0x02, 0x04, 0x40};
    static constexpr uint8_t kRightBits[4] = {0x08, 0x10, 0x20, 0x80};
    const int subCols = width * 2;
    const int subRows = height * 4;

    auto sampleAt = [&](int subX) -> int {
        const double v = sampleResampled(subX, subCols);
        if (v <= 0.0) return 0;
        const double norm = std::clamp((v - base) / span, 0.08, 1.0);
        return std::clamp(static_cast<int>(std::llround(norm * static_cast<double>(subRows))), 1, subRows);
    };

    std::vector<std::string> rows(static_cast<size_t>(height));
    for (int r = 0; r < height; ++r) {
        std::string line = Bg(bgCol, false) + Fg(lineCol, false);
        for (int c = 0; c < width; ++c) {
            const int hL = sampleAt(c * 2);
            const int hR = sampleAt(c * 2 + 1);
            uint8_t mask = 0;
            for (int subR = 0; subR < 4; ++subR) {
                const int yFromBottom = (height - 1 - r) * 4 + (3 - subR);
                if (hL > yFromBottom) mask |= kLeftBits[subR];
                if (hR > yFromBottom) mask |= kRightBits[subR];
            }
            const uint32_t cp = 0x2800u + mask;
            line.push_back(static_cast<char>(0xE0 | ((cp >> 12) & 0x0F)));
            line.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            line.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
        rows[static_cast<size_t>(r)] = std::move(line);
    }
    return rows;
}

// Draws a panel box of exact `width` x `height` cells, returning `height` styled strings.
std::vector<std::string> RenderBoxedPanel(int width,
                                          int height,
                                          const std::string& title,
                                          const std::string& rightTag,
                                          const std::vector<std::string>& bodyLines,
                                          const Rgb& borderCol,
                                          const Rgb& titleCol,
                                          const Rgb& bgCol,
                                          bool plain) {
    if (width < 4 || height < 2) return {};
    const auto bc = GetBoxChars(plain);
    std::vector<std::string> out;
    out.reserve(static_cast<size_t>(height));

    // Top border
    {
        std::string top = Bg(bgCol, plain) + Fg(borderCol, plain) + bc.tl + bc.h;
        int used = 2;
        if (!title.empty()) {
            const std::string titleSeg = std::string(plain ? " * " : " ▪ ") + title + " ";
            const int maxT = std::max(0, width - 5);
            int tw = 0;
            const std::string clippedT = TruncatePlainWidth(titleSeg, maxT, true, &tw);
            top += Bold(plain) + Fg(titleCol, plain) + clippedT + Reset(plain) + Bg(bgCol, plain);
            used += tw;
        }
        int rw = 0;
        std::string clippedR;
        if (!rightTag.empty() && width - used > 6) {
            const std::string tagSeg = " " + rightTag + " ";
            clippedR = TruncatePlainWidth(tagSeg, width - used - 3, true, &rw);
        }
        const int fill = std::max(0, width - used - rw - 1);
        top += Fg(borderCol, plain);
        for (int i = 0; i < fill; ++i) top += bc.h;
        if (rw > 0) {
            top += Fg(kColMuted, plain) + clippedR + Fg(borderCol, plain);
        }
        top += bc.tr;
        top += Reset(plain);
        out.push_back(std::move(top));
    }

    // Body rows
    const int innerW = width - 2;
    const int innerH = height - 2;
    for (int r = 0; r < innerH; ++r) {
        std::string_view rawLine = (r < static_cast<int>(bodyLines.size()))
            ? std::string_view(bodyLines[static_cast<size_t>(r)])
            : std::string_view{};
        int visW = 0;
        std::string clipped = TruncatePlainWidth(rawLine, innerW, true, &visW);
        std::string row = Bg(bgCol, plain) + Fg(borderCol, plain) + bc.v + Reset(plain) + Bg(bgCol, plain);
        row.append(clipped);
        if (visW < innerW) {
            row.append(Bg(bgCol, plain));
            row.append(static_cast<size_t>(innerW - visW), ' ');
        }
        row += Fg(borderCol, plain) + bc.v + Reset(plain);
        out.push_back(std::move(row));
    }

    // Bottom border
    {
        std::string bot = Bg(bgCol, plain) + Fg(borderCol, plain) + bc.bl;
        for (int i = 0; i < innerW; ++i) bot += bc.h;
        bot += bc.br;
        bot += Reset(plain);
        out.push_back(std::move(bot));
    }
    return out;
}

std::vector<std::string> MergeHorizontalPanels(const std::vector<std::string>& left,
                                               const std::vector<std::string>& right,
                                               int gap,
                                               const Rgb& bgCol,
                                               bool plain) {
    const size_t n = std::max(left.size(), right.size());
    std::vector<std::string> merged;
    merged.reserve(n);
    const std::string sep = Bg(bgCol, plain) + std::string(static_cast<size_t>(std::max(0, gap)), ' ') + Reset(plain);
    for (size_t i = 0; i < n; ++i) {
        std::string row;
        if (i < left.size()) row += left[i];
        row += sep;
        if (i < right.size()) row += right[i];
        merged.push_back(std::move(row));
    }
    return merged;
}

std::pair<std::string, Rgb> StatePresentation(const std::string& modelState, bool isDemo, bool connected) {
    if (isDemo) {
        if (modelState == "generating") return {"DEMO · GENERATING", kColLightEmerald};
        if (modelState == "reading") return {"DEMO · PREFILL", kColSky};
        if (modelState == "error") return {"DEMO · ALERT", kColLightRose};
        return {"DEMO · IDLE READY", kColLightCobalt};
    }
    if (!connected) return {"DISCONNECTED", kColLightRose};
    if (modelState == "generating") return {"LIVE · GENERATING", kColLightEmerald};
    if (modelState == "reading") return {"LIVE · PREFILLING", kColSky};
    if (modelState == "initializing") return {"INITIALIZING", kColLightAmber};
    if (modelState == "error") return {"ERROR", kColLightRose};
    return {"LIVE · READY", kColLightCobalt};
}

// ---------------------------------------------------------------------------
// Bipolar Prism Header & Global Diagonal Luminance Architecture
// Matches assets/logo.svg + assets/banner.svg across the entire terminal
// ---------------------------------------------------------------------------
struct BilevelCell {
    const char* glyph;
    uint8_t fg;
    uint8_t bg;
};

static constexpr BilevelCell kShieldBilevel[7][17] = {
    {{" ", 255, 0}, {" ", 255, 0}, {"╱", 230, 0}, {"─", 210, 0}, {"─", 210, 0}, {"─", 210, 0}, {"─", 210, 0}, {"─", 210, 0}, {"─", 210, 0}, {"─", 210, 0}, {"─", 210, 0}, {"─", 210, 0}, {"─", 210, 0}, {"─", 210, 0}, {"╲", 230, 0}, {" ", 255, 0}, {" ", 255, 0}},
    {{" ", 0, 0}, {"╱", 210, 0}, {" ", 255, 0}, {" ", 255, 0}, {" ", 255, 0}, {" ", 255, 0}, {" ", 255, 0}, {" ", 255, 0}, {"▘", 0, 255}, {"◣", 255, 0}, {" ", 255, 0}, {" ", 255, 0}, {" ", 255, 0}, {" ", 255, 0}, {" ", 255, 0}, {"╲", 210, 0}, {" ", 255, 0}},
    {{"│", 210, 0}, {" ", 255, 0}, {" ", 255, 0}, {" ", 255, 0}, {" ", 255, 0}, {" ", 255, 0}, {"▛", 0, 255}, {" ", 255, 255}, {"▛", 255, 0}, {" ", 255, 255}, {"◣", 255, 0}, {" ", 255, 0}, {" ", 255, 0}, {" ", 255, 0}, {" ", 255, 0}, {" ", 255, 0}, {"│", 210, 0}},
    {{"│", 210, 0}, {" ", 255, 0}, {" ", 255, 0}, {" ", 255, 0}, {" ", 255, 0}, {"▛", 0, 255}, {" ", 255, 255}, {"◢", 0, 255}, {" ", 255, 0}, {"▝", 255, 0}, {" ", 255, 255}, {"◣", 255, 0}, {" ", 255, 0}, {"▀", 0, 255}, {"▀", 0, 255}, {"▘", 0, 255}, {"│", 210, 0}},
    {{"│", 210, 0}, {" ", 255, 0}, {" ", 255, 0}, {" ", 255, 0}, {"▛", 0, 255}, {" ", 255, 255}, {"◢", 0, 255}, {" ", 255, 0}, {"▀", 255, 0}, {"▝", 0, 255}, {"◣", 255, 0}, {" ", 255, 0}, {"▖", 0, 255}, {" ", 255, 255}, {" ", 255, 255}, {" ", 255, 255}, {" ", 0, 0}},
    {{" ", 255, 0}, {"◥", 255, 0}, {"▀", 0, 255}, {"▀", 0, 255}, {"▘", 0, 255}, {" ", 255, 255}, {"▝", 0, 255}, {"▘", 0, 255}, {" ", 255, 255}, {"▀", 0, 255}, {" ", 255, 255}, {"▝", 0, 255}, {"▀", 0, 255}, {"▘", 0, 255}, {" ", 255, 255}, {"◤", 255, 0}, {" ", 0, 0}},
    {{" ", 0, 0}, {" ", 0, 0}, {"◥", 255, 0}, {" ", 255, 255}, {" ", 255, 255}, {" ", 255, 255}, {" ", 255, 255}, {" ", 255, 255}, {" ", 255, 255}, {" ", 255, 255}, {" ", 255, 255}, {" ", 255, 255}, {" ", 255, 255}, {" ", 255, 255}, {"◤", 255, 0}, {" ", 0, 0}, {" ", 0, 0}},
};

static constexpr BilevelCell kAilaBilevel[3][26] = {
    {{" ", 255, 0}, {" ", 255, 0}, {" ", 255, 0}, {"▘", 0, 255}, {"▖", 255, 0}, {" ", 255, 0}, {" ", 255, 0}, {" ", 255, 0}, {" ", 255, 0}, {"▘", 0, 255}, {"▌", 255, 0}, {" ", 255, 0}, {"▛", 0, 255}, {" ", 255, 255}, {" ", 255, 0}, {" ", 255, 0}, {" ", 255, 0}, {" ", 255, 0}, {" ", 255, 0}, {" ", 255, 0}, {" ", 255, 0}, {"▛", 0, 255}, {"▝", 0, 255}, {" ", 255, 0}, {" ", 255, 0}, {" ", 255, 0}},
    {{" ", 255, 0}, {"▛", 0, 255}, {"▘", 0, 255}, {"▀", 255, 0}, {" ", 255, 255}, {"◣", 255, 0}, {" ", 255, 0}, {" ", 255, 0}, {" ", 255, 0}, {" ", 255, 255}, {"▌", 255, 0}, {" ", 255, 0}, {"▌", 0, 255}, {" ", 255, 255}, {" ", 255, 0}, {" ", 255, 0}, {" ", 255, 0}, {" ", 255, 0}, {" ", 255, 0}, {" ", 255, 0}, {"◢", 255, 0}, {" ", 255, 255}, {"▀", 255, 0}, {" ", 255, 255}, {"▖", 255, 0}, {" ", 255, 0}},
    {{"▛", 0, 255}, {" ", 255, 255}, {"▀", 255, 0}, {"▀", 255, 0}, {"▀", 255, 0}, {"▖", 0, 255}, {"◣", 255, 0}, {" ", 255, 0}, {" ", 255, 0}, {" ", 255, 255}, {"▌", 255, 0}, {" ", 255, 0}, {"▌", 0, 255}, {" ", 255, 255}, {"▀", 0, 255}, {"▀", 0, 255}, {"▀", 0, 255}, {"▖", 255, 0}, {" ", 255, 0}, {"◢", 255, 0}, {"▛", 255, 0}, {"▀", 255, 0}, {"▀", 255, 0}, {"▀", 255, 0}, {" ", 255, 255}, {"▖", 255, 0}},
};

static constexpr BilevelCell kXeBilevel[4][8] = {
    {{"◥", 0, 255}, {" ", 0, 0}, {"◣", 0, 255}, {" ", 0, 255}, {" ", 0, 255}, {"◢", 0, 255}, {" ", 0, 0}, {"◤", 0, 255}},
    {{" ", 0, 255}, {"◥", 0, 255}, {" ", 0, 0}, {"◣", 0, 255}, {"◢", 0, 255}, {" ", 0, 0}, {"◤", 0, 255}, {" ", 0, 255}},
    {{" ", 0, 255}, {"◢", 0, 255}, {" ", 0, 0}, {"◤", 0, 255}, {"◥", 0, 255}, {" ", 0, 0}, {"◣", 0, 255}, {" ", 0, 255}},
    {{"◢", 0, 255}, {" ", 0, 0}, {"◤", 0, 255}, {" ", 0, 255}, {" ", 0, 255}, {"◥", 0, 255}, {" ", 0, 0}, {"◣", 0, 255}},
};


struct SeamGlyphs {
    const char* lowerRight; // ◢
    const char* lowerLeft;  // ◣
    const char* upperLeft;  // ◤
    const char* upperRight; // ◥
};

SeamGlyphs GetSeamGlyphs(TuiSeamMode mode, bool plain) noexcept {
    if (plain) return {"/", "\\", "/", "\\"};
    switch (mode) {
    case TuiSeamMode::Powerline:
        return {"\xee\x82\xba", "\xee\x82\xb8", "\xee\x82\xbc", "\xee\x82\xbe"}; //    
    case TuiSeamMode::Triangle:
        return {"\xe2\x97\xa2", "\xe2\x97\xa3", "\xe2\x97\xa4", "\xe2\x97\xa5"}; // ◢ ◣ ◤ ◥
    case TuiSeamMode::Block:
    default:
        return {"\xe2\x96\x9f", "\xe2\x96\x99", "\xe2\x96\x9b", "\xe2\x96\x9c"}; // ▟ ▙ ▛ ▜
    }
}

const char* MapSpriteGlyph(const char* glyph, const SeamGlyphs& sg) noexcept {
    const std::string_view sv(glyph);
    if (sv == "\xe2\x97\xa2") return sg.lowerRight;
    if (sv == "\xe2\x97\xa3") return sg.lowerLeft;
    if (sv == "\xe2\x97\xa4") return sg.upperLeft;
    if (sv == "\xe2\x97\xa5") return sg.upperRight;
    return glyph;
}

template <size_t W>
std::string RenderBilevelSpriteRow(const BilevelCell (&row)[W], TuiSeamMode seamMode, bool plain) {
    if (plain) {
        std::string out;
        out.reserve(W);
        for (size_t c = 0; c < W; ++c) {
            if (std::string_view(row[c].glyph) == " ") {
                out.push_back(row[c].bg >= 128 ? '#' : ' ');
            } else {
                out.push_back(row[c].fg >= 128 ? '+' : '#');
            }
        }
        return out;
    }
    const SeamGlyphs sg = GetSeamGlyphs(seamMode, false);
    std::string out;
    out.reserve(W * 26u);
    for (size_t c = 0; c < W; ++c) {
        const auto& cell = row[c];
        const Rgb bgCol{cell.bg, cell.bg, cell.bg};
        if (std::string_view(cell.glyph) == " ") {
            out += Bg(bgCol, false) + " ";
        } else {
            const Rgb fgCol{cell.fg, cell.fg, cell.fg};
            out += Fg(fgCol, false) + Bg(bgCol, false) + MapSpriteGlyph(cell.glyph, sg);
        }
    }
    out += Reset(false);
    return out;
}

std::string MakeSectionRuleRow(std::string_view title,
                               std::string_view rightTag,
                               int width,
                               const Rgb& titleCol,
                               const Rgb& ruleCol,
                               const Rgb& tagCol,
                               const Rgb& bgCol,
                               bool plain,
                               int leftPad = 1) {
    if (width <= 0) return {};
    const std::string lead(static_cast<size_t>(std::max(0, leftPad)), ' ');
    const std::string tSeg = std::string(plain ? "* " : "▪ ") + std::string(title) + " ";
    std::string tagStr = rightTag.empty() ? std::string{} : (" " + std::string(rightTag) + " ");
    const int tW = Utf8DisplayWidth(tSeg);
    const int tagW = Utf8DisplayWidth(tagStr);
    const int rem = width - leftPad - tW - tagW - 1;
    std::string out = Bg(bgCol, plain) + lead + Bold(plain) + Fg(titleCol, plain) + tSeg
                    + Reset(plain) + Bg(bgCol, plain);
    if (rem > 0) {
        out += Fg(ruleCol, plain) + RepeatStr(plain ? "-" : "─", rem);
    }
    if (!tagStr.empty() && width - leftPad - tW > tagW + 1) {
        out += Fg(tagCol, plain) + tagStr;
    }
    return PadStyledRow(out, width, bgCol, plain);
}

std::string BuildMonochromeNavPills(const TuiViewState& state, bool shortNames, bool hollowInactive, bool plain) {
    const SeamGlyphs seam = GetSeamGlyphs(state.seamMode, plain);
    struct TabDef { TuiTab tab; const char* key; const char* full; const char* brief; };
    static constexpr TabDef kTabs[4] = {
        {TuiTab::Overview, "1", "OVERVIEW", "OVR"},
        {TuiTab::Requests, "2", "REQUESTS", "REQ"},
        {TuiTab::Logs, "3", "LOGS", "LOG"},
        {TuiTab::Config, "4", "CONFIG", "CFG"},
    };
    std::string out;
    for (const auto& td : kTabs) {
        const bool active = (state.activeTab == td.tab);
        const char* lbl = shortNames ? td.brief : td.full;
        if (plain) {
            out += active ? (" [*" + std::string(td.key) + ":" + lbl + "*]")
                          : (" [" + std::string(td.key) + ":" + lbl + "]");
        } else if (active) {
            out += Bg(kColPureBlack, false) + Fg(kColPureWhite, false) + seam.lowerRight
                 + Bg(kColPureWhite, false) + Fg(kColPureBlack, false) + Bold(false)
                 + " " + td.key + ":" + lbl + " "
                 + Reset(false) + Bg(kColPureBlack, false) + Fg(kColPureWhite, false) + seam.upperLeft;
        } else if (hollowInactive) {
            out += Bg(kColPureBlack, false) + Fg(kColSurfaceAlt, false) + seam.lowerRight
                 + Bg(kColSurfaceAlt, false) + Fg(Rgb{188, 198, 212}, false)
                 + " " + td.key + ":" + lbl + " "
                 + Reset(false) + Bg(kColPureBlack, false) + Fg(kColSurfaceAlt, false) + seam.upperLeft;
        } else {
            out += Bg(kColSurfaceAlt, false) + Fg(Rgb{182, 192, 206}, false)
                 + " " + td.key + ":" + lbl + " "
                 + Reset(false) + Bg(kColPureBlack, false);
        }
        out += Bg(kColPureBlack, plain) + " ";
    }
    return out;
}

std::string FormatLogEntryLine(const TuiLogEntry& e, int maxWidth, const Rgb& bgCol, bool plain) {
    // Luminance-graded badge: ERR = inverted pure white, WRN = bright silver, INF = dark charcoal, DBG = dim track
    Rgb lvlBg = kColSurfaceAlt;
    Rgb lvlFg = kColText;
    Rgb msgCol = Rgb{188, 198, 212};
    std::string lvlTag = e.level;
    if (lvlTag == "error" || lvlTag == "ERR" || e.numericLevel >= 3) {
        lvlBg = kColPureWhite;
        lvlFg = kColPureBlack;
        msgCol = kColPureWhite;
        lvlTag = "ERR";
    } else if (lvlTag == "warning" || lvlTag == "warn" || lvlTag == "WARN" || e.numericLevel == 2) {
        lvlBg = Rgb{196, 204, 216};
        lvlFg = kColPureBlack;
        msgCol = Rgb{232, 238, 246};
        lvlTag = "WRN";
    } else if (lvlTag == "info" || lvlTag == "INFO" || e.numericLevel == 1) {
        lvlBg = Rgb{46, 54, 66};
        lvlFg = Rgb{228, 234, 242};
        msgCol = Rgb{188, 198, 212};
        lvlTag = "INF";
    } else {
        lvlBg = Rgb{24, 29, 38};
        lvlFg = kColMuted;
        msgCol = kColMuted;
        lvlTag = "DBG";
    }

    std::string ts = e.timestamp;
    const size_t sp = ts.find(' ');
    if (sp != std::string::npos && sp + 9 <= ts.size()) {
        ts = ts.substr(sp + 1, 8);
    }

    const int srcW = (maxWidth < 68) ? 7 : 10;
    std::string prefix = " " + Fg(kColMuted, plain) + FitDisplayWidth(ts, 8, false) + " "
                       + Bg(lvlBg, plain) + Fg(lvlFg, plain) + Bold(plain) + " " + lvlTag + " "
                       + Reset(plain) + Bg(bgCol, plain) + " "
                       + Fg(Rgb{152, 162, 178}, plain) + "[" + FitDisplayWidth(e.source, srcW, true) + "] "
                       + Fg(msgCol, plain);
    const int msgAvail = std::max(6, maxWidth - Utf8DisplayWidth(prefix) - 1);
    prefix += FitDisplayWidth(e.message, msgAvail, true);
    return prefix;
}

// ---------------------------------------------------------------------------
// Global Full-Screen Diagonal Bipolar Mode (cols >= 114, rows >= 26, !compact)
// Splits Banner, Body Panels & Footer seamlessly along `riftX(r) = topRiftX - r`.
// ---------------------------------------------------------------------------
std::string FormatTopologyBadge(const TuiSnapshot& snap) {
    if (snap.pdMode) {
        return "PD " + std::to_string(snap.prefillWorkers) + "P" + std::to_string(snap.decodeWorkers) + "D";
    }
    if (snap.ppMode && snap.ppStages > 1) {
        return "PP x" + std::to_string(snap.ppStages);
    }
    if (snap.dpSize > 1) {
        return "DP x" + std::to_string(snap.dpSize);
    }
    return "";
}

std::string UpperAscii(std::string_view text) {
    std::string out;
    out.reserve(text.size());
    for (const unsigned char ch : text) {
        out.push_back(static_cast<char>(std::toupper(ch)));
    }
    return out;
}

std::vector<std::string> BuildBannerLeftRows(const TuiSnapshot& snap,
                                             const TuiViewState& state,
                                             const std::vector<int>& lw,
                                             bool showFullWordmark) {
    const bool plain = state.plainMode;
    const std::string ctxK = (snap.contextTokens >= 1024 && snap.contextTokens % 1024 == 0)
        ? (std::to_string(snap.contextTokens / 1024) + "K")
        : std::to_string(snap.contextTokens);
    const std::string specStr = !snap.speculativeLabel.empty()
        ? snap.speculativeLabel
        : (snap.mtpEnabled ? ("MTP T=" + std::to_string(std::max(1u, snap.mtpWidth))) : "Target Decode");

    std::vector<std::string> rows(8);
    for (int r = 0; r < 8; ++r) {
        const int w = lw[static_cast<size_t>(r)];
        if (r == 0) {
            const int fill = std::max(1, w - 3);
            std::string l = Bg(kColObsidianBg, plain) + "  " + Bg(kColPureBlack, plain)
                          + Fg(Rgb{190, 200, 214}, plain) + (plain ? "/" : "╱")
                          + RepeatStr(plain ? "-" : "─", fill);
            rows[0] = PadStyledRow(l, w, kColPureBlack, plain);
            continue;
        }
        const int ir = r - 1; // 0..6
        const std::string div = Fg(kColPureWhite, plain) + (plain ? ((ir == 0 || ir == 6) ? "*" : "|") : ((ir == 0 || ir == 6) ? "▪" : "│"));
        std::string l = Bg(kColObsidianBg, plain) + " " + Bg(kColPureBlack, plain)
                      + Fg(Rgb{180, 190, 204}, plain) + (plain ? "| " : "│ ")
                      + RenderBilevelSpriteRow(kShieldBilevel[ir], state.seamMode, plain)
                      + Bg(kColPureBlack, plain) + " " + div + " ";

        if (ir == 0) {
            if (showFullWordmark) l += std::string(28, ' ');
            l += Fg(kColMuted, plain) + "AILA // GPU RUNTIME  "
               + Fg(kColPureWhite, plain) + Bold(plain) + (snap.isDemo ? "[DEMO]" : "[LIVE]");
        } else if (ir >= 1 && ir <= 3) {
            if (showFullWordmark) {
                l += RenderBilevelSpriteRow(kAilaBilevel[ir - 1], state.seamMode, plain) + Bg(kColPureBlack, plain) + "  ";
            }
            if (ir == 1) {
                const bool showBk = (w - Utf8DisplayWidth(l) - Utf8DisplayWidth(snap.modelId)) > static_cast<int>(snap.backend.size()) + 4;
                l += Fg(kColPureWhite, plain) + Bold(plain) + snap.modelId + Reset(plain) + Bg(kColPureBlack, plain);
                if (showBk) l += Fg(kColMuted, plain) + " (" + snap.backend + ")";
            } else if (ir == 2) {
                l += Fg(Rgb{204, 212, 224}, plain) + "SYCL · Aurex XMX · Level Zero"
                   + (state.paused ? (Fg(kColPureWhite, plain) + Bold(plain) + " [PAUSED]") : "");
            } else {
                const int avail = std::max(8, w - Utf8DisplayWidth(l) - 12);
                const std::string conciseSpec = (avail < static_cast<int>(specStr.size()) && specStr.find(" (") != std::string::npos)
                    ? specStr.substr(0, specStr.find(" ("))
                    : specStr;
                const std::string topo = FormatTopologyBadge(snap);
                std::string meta = conciseSpec + " · " + snap.kvType + " · " + ctxK;
                if (!topo.empty() && static_cast<int>(meta.size() + topo.size() + 3) <= std::max(avail, 48)) {
                    l += Fg(kColPureWhite, plain) + conciseSpec + Fg(kColMuted, plain) + " · " + snap.kvType + " · " + ctxK
                       + " · " + Fg(kColPureWhite, plain) + topo;
                } else {
                    l += Fg(kColPureWhite, plain) + conciseSpec + Fg(kColMuted, plain) + " · " + snap.kvType + " · " + ctxK;
                }
            }
        } else if (ir == 4) {
            l += Fg(Rgb{140, 152, 170}, plain) + "AN INFERENCE ENGINE LEVERAGING ARC GRAPHICS";
        } else if (ir == 5) {
            l += BuildMonochromeNavPills(state, w < 82, true, plain);
        } else {
            const int ruleLen = std::max(1, w - Utf8DisplayWidth(l) - 1);
            l += Fg(kColBorderStrong, plain) + RepeatStr(plain ? "-" : "─", ruleLen);
        }
        rows[static_cast<size_t>(r)] = PadStyledRow(l, w, kColPureBlack, plain);
    }
    return rows;
}

std::vector<std::string> BuildBannerRightRows(const TuiSnapshot& snap,
                                              const TuiViewState& state,
                                              const std::vector<int>& rw) {
    const bool plain = state.plainMode;
    const auto [badgeText, ignoredCol] = StatePresentation(snap.modelState, snap.isDemo, snap.connected);
    (void)ignoredCol;
    const double vramUsedG = static_cast<double>(snap.vramUsedBytes) / (1024.0 * 1024.0 * 1024.0);
    const double vramTotG = static_cast<double>(snap.vramTotalBytes > 0 ? snap.vramTotalBytes : snap.vramBudgetBytes) / (1024.0 * 1024.0 * 1024.0);
    const double activeTps = (snap.decodeTokPerS > 0.0) ? snap.decodeTokPerS : snap.lastDecodeTokPerS;
    const double hitPct = snap.lastPromptTokens > 0
        ? (100.0 * static_cast<double>(snap.lastCachedTokens) / static_cast<double>(snap.lastPromptTokens))
        : 0.0;

    // Decide X-bracket visibility once for the entire banner so the right sprite stays vertically aligned across diagonal rows.
    const bool showBrackets = (rw.size() > 1 && rw[1] >= 39);
    const int rxBlockW = showBrackets ? 13 : 10; // 12 + "│" or 9 + "│"

    std::vector<std::string> rows(8);
    for (int r = 0; r < 8; ++r) {
        const int w = rw[static_cast<size_t>(r)];
        if (r == 0) {
            std::string rs = Bg(kColPureWhite, plain) + std::string(static_cast<size_t>(std::max(0, w - 1)), ' ')
                           + Fg(kColLightMuted, plain) + (plain ? "\\" : "╲");
            rows[0] = PadStyledRow(rs, w, kColPureWhite, plain);
            continue;
        }
        const int ir = r - 1; // 0..6
        const int metricW = std::max(8, w - rxBlockW);

        std::string m;
        if (ir == 0) {
            const std::string stateIcon = plain ? " * " : (snap.modelState == "idle" ? " ○ " : (snap.modelState == "reading" ? " ◐ " : " ● "));
            const std::string shortState = (snap.modelState == "generating" ? "GEN" : (snap.modelState == "reading" ? "PRE" : (snap.modelState == "error" ? "ERR" : "IDLE")));
            const std::string shortBadge = (metricW < 33) ? ((snap.isDemo ? "DEMO · " : "LIVE · ") + shortState) : badgeText;
            m = Bg(kColPureWhite, plain) + Bold(plain) + Fg(kColPureBlack, plain) + stateIcon + shortBadge
              + Reset(plain) + Bg(kColPureWhite, plain) + Fg(kColLightMuted, plain) + (metricW <= 26 ? " UP " : "  UP ") + FmtUptime(snap.uptimeS);
        } else if (ir == 1) {
            m = " " + Fg(kColLightMuted, plain) + "DEC " + Bold(plain) + Fg(kColPureBlack, plain) + FmtDouble(activeTps, 1)
              + Reset(plain) + Bg(kColPureWhite, plain) + Fg(kColLightDivider, plain) + " │ "
              + Fg(kColLightMuted, plain) + "PRE " + Bold(plain) + Fg(kColPureBlack, plain) + FmtDouble(snap.prefillTokPerS, 0);
        } else if (ir == 2) {
            const double vPct = vramTotG > 0.0 ? std::clamp(100.0 * vramUsedG / vramTotG, 0.0, 100.0) : 0.0;
            const int barLen = std::max(4, std::min(8, metricW - 21));
            m = " " + Fg(kColLightMuted, plain) + "VRAM " + Bold(plain) + Fg(kColPureBlack, plain)
              + FmtDouble(vramUsedG, 1) + "/" + FmtDouble(vramTotG, 0) + "G "
              + RenderProgressBar(vPct, barLen, kColPureBlack, kColLightTrack, kColPureWhite, plain)
              + Bg(kColPureWhite, plain) + Fg(kColPureBlack, plain) + Bold(plain) + " " + FmtDouble(vPct, 0) + "%";
        } else if (ir == 3) {
            m = " " + Fg(kColLightMuted, plain) + "TTFT " + Bold(plain) + Fg(kColPureBlack, plain) + FmtDouble(snap.lastTtftMs, 0) + "ms"
              + Reset(plain) + Bg(kColPureWhite, plain) + Fg(kColLightDivider, plain) + " │ "
              + Fg(kColLightMuted, plain) + "HIT " + Bold(plain) + Fg(kColPureBlack, plain) + FmtDouble(hitPct, 0) + "%";
        } else if (ir == 4) {
            m = " " + Fg(kColLightMuted, plain) + "+ " + Fg(kColLightStrong, plain) + snap.endpointLabel;
        } else if (ir == 5) {
            m = " " + Fg(kColLightMuted, plain) + "ARCH " + Fg(kColPureBlack, plain) + "Xe-HPG · DG2";
        } else {
            m = " " + Fg(kColLightDivider, plain) + RepeatStr(plain ? "-" : "─", std::max(1, metricW - 1));
        }

        std::string rx = Bg(kColPureWhite, plain);
        const Rgb brk{110, 120, 136};
        if (showBrackets) {
            if (ir == 0) rx += Fg(brk, plain) + (plain ? "+-      -+" : "┌─      ─┐") + Fg(kColPureBlack, plain) + (plain ? "//" : "╱╱");
            else if (ir >= 1 && ir <= 4) {
                rx += " " + RenderBilevelSpriteRow(kXeBilevel[ir - 1], state.seamMode, plain) + Bg(kColPureWhite, plain) + "   ";
            } else if (ir == 5) {
                rx += Fg(brk, plain) + (plain ? "+-      -+  " : "└─      ─┘  ");
            } else {
                rx += Fg(kColLightDivider, plain) + RepeatStr(plain ? "-" : "─", 12);
            }
        } else {
            if (ir >= 1 && ir <= 4) {
                rx += RenderBilevelSpriteRow(kXeBilevel[ir - 1], state.seamMode, plain) + Bg(kColPureWhite, plain) + " ";
            } else if (ir == 0) {
                rx += std::string(7, ' ') + Fg(kColPureBlack, plain) + (plain ? "//" : "╱╱");
            } else if (ir == 6) {
                rx += Fg(kColLightDivider, plain) + RepeatStr(plain ? "-" : "─", 9);
            } else {
                rx += std::string(9, ' ');
            }
        }
        rx += Bg(kColPureWhite, plain) + Fg(kColLightDivider, plain) + (plain ? "|" : "│");
        rows[static_cast<size_t>(r)] = PadStyledRow(PadStyledRow(m, metricW, kColPureWhite, plain) + rx, w, kColPureWhite, plain);
    }
    return rows;
}

std::pair<std::vector<std::string>, std::vector<std::string>> BuildOverviewDiagonalBody(
    const TuiSnapshot& snap,
    const TuiViewState& state,
    const std::vector<int>& lw,
    const std::vector<int>& rw,
    int bodyH) {
    const bool plain = state.plainMode;
    std::vector<std::string> leftRows;
    std::vector<std::string> rightRows;
    leftRows.reserve(static_cast<size_t>(bodyH));
    rightRows.reserve(static_cast<size_t>(bodyH));

    // ---- LEFT DARK HEMISPHERE: Hardware Matrix + Concurrent Slots + Live Log Stream ----
    const double vramTot = static_cast<double>(snap.vramTotalBytes > 0 ? snap.vramTotalBytes : snap.vramBudgetBytes);
    const double vramUsed = static_cast<double>(snap.vramUsedBytes);
    const double vramPct = vramTot > 0.0 ? std::clamp(100.0 * vramUsed / vramTot, 0.0, 100.0) : 0.0;
    const double ramTot = static_cast<double>(snap.ramTotalBytes);
    const double ramUsed = static_cast<double>(snap.ramUsedBytes);
    const double ramPct = ramTot > 0.0 ? std::clamp(100.0 * ramUsed / ramTot, 0.0, 100.0) : 0.0;

    auto pushL = [&](std::string content) {
        const int rIdx = static_cast<int>(leftRows.size());
        if (rIdx >= bodyH) return;
        leftRows.push_back(PadStyledRow(content, lw[static_cast<size_t>(rIdx)], kColObsidianBg, plain));
    };

    // Hardware & Memory Matrix (6 rows)
    pushL(MakeSectionRuleRow("SYSTEM & HARDWARE MATRIX", "L0-USM", lw[0], kColPureWhite, kColBorderStrong, kColMuted, kColObsidianBg, plain, 1));
    if (snap.gpus.size() > 1) {
        const size_t maxShow = std::min<size_t>(snap.gpus.size(), bodyH >= 30 ? 4 : 2);
        for (size_t gi = 0; gi < maxShow; ++gi) {
            const auto& g = snap.gpus[gi];
            const size_t rIdx = std::min(leftRows.size(), lw.size() - 1);
            const int rowW = std::max(24, lw[rIdx] - 4);
            const double gPct = g.hasLoad ? std::clamp(g.loadPct, 0.0, 100.0) : 0.0;
            const Rgb fillC = (gPct >= 75.0) ? kColPureWhite : (gPct >= 40.0 ? kColSky : kColCobalt);
            const uint64_t gTot = g.vramTotalBytes > 0 ? g.vramTotalBytes : g.vramBudgetBytes;
            const std::string vramPair = FmtBytesGiB(g.vramUsedBytes, 1) + "/" + FmtBytesGiB(gTot, 1) + "G";
            const std::string pctStr = g.hasLoad ? (FmtDouble(gPct, 0) + "%") : "N/A";
            const int barW = std::clamp(rowW - 32, 6, 16);
            pushL("   " + Fg(kColMuted, plain) + FitDisplayWidth("GPU" + std::to_string(g.index), 5, false) + " "
                  + Fg(kColPureWhite, plain) + Bold(plain) + FitDisplayWidth(vramPair, 12, false)
                  + Reset(plain) + Bg(kColObsidianBg, plain) + " "
                  + RenderProgressBar(gPct, barW, fillC, kColBorder, kColObsidianBg, plain) + " "
                  + Fg(fillC, plain) + Bold(plain) + FitDisplayWidth(pctStr, 4, false));
        }
    } else {
        const int barW = std::clamp(lw[1] - 34, 8, 20);
        const double gPct = snap.hasGpuLoad ? std::clamp(snap.gpuLoadPct, 0.0, 100.0) : 0.0;
        const Rgb fillC = (gPct >= 75.0) ? kColPureWhite : (gPct >= 40.0 ? kColSky : kColCobalt);
        std::string gpuShort = snap.gpuName;
        for (std::string_view tok : {"(R)", "(TM)", " Graphics"}) {
            if (auto p = gpuShort.find(tok); p != std::string::npos) gpuShort.erase(p, tok.size());
        }
        pushL("   " + Fg(kColMuted, plain) + "GPU   " + Fg(kColPureWhite, plain) + Bold(plain) + FitDisplayWidth(gpuShort, 15, true)
              + Reset(plain) + Bg(kColObsidianBg, plain) + " " + RenderProgressBar(gPct, barW, fillC, kColBorder, kColObsidianBg, plain)
              + " " + Fg(fillC, plain) + Bold(plain) + (snap.hasGpuLoad ? (FmtDouble(gPct, 0) + "%") : "N/A"));
    }
    {
        const int barW = std::clamp(lw[std::min(leftRows.size(), lw.size() - 1)] - 34, 8, 20);
        const double staticPart = std::min(vramUsed, static_cast<double>(snap.usmDeviceBytes) * 0.25);
        const double kvPart = std::min(std::max(0.0, vramUsed - staticPart), static_cast<double>(snap.usmDeviceBytes) * 0.15);
        const double expPart = std::max(0.0, vramUsed - staticPart - kvPart);
        const double freePart = std::max(0.0, vramTot - vramUsed);
        // Luminance segmentation: Static (92% luma), KV (65% luma), Experts (40% luma), Free track
        std::string bar = RenderSegmentedBar(
            barW,
            {{staticPart, Rgb{235, 240, 248}}, {kvPart, Rgb{164, 174, 188}}, {expPart, Rgb{94, 104, 118}}, {freePart, kColBorder}},
            kColBorder, kColObsidianBg, plain);
        pushL("   " + Fg(kColMuted, plain) + "VRAM  " + Fg(kColPureWhite, plain) + Bold(plain)
              + FitDisplayWidth(FmtBytesGiB(snap.vramUsedBytes, 1) + "/" + FmtBytesGiB(static_cast<uint64_t>(vramTot), 1) + "G", 15, false)
              + Reset(plain) + Bg(kColObsidianBg, plain) + " " + bar + " " + Fg(kColText, plain) + Bold(plain) + FmtDouble(vramPct, 0) + "%");
    }
    {
        const int barW = std::clamp(lw[std::min(leftRows.size(), lw.size() - 1)] - 34, 8, 20);
        const Rgb cpuFill = (snap.cpuPct >= 75.0) ? kColPureWhite : kColCobalt;
        const std::string cpuInfo = FmtDouble(snap.cpuPct, 0) + "% ("
            + std::to_string(snap.cpuConfiguredThreads > 0 ? snap.cpuConfiguredThreads : snap.cpuLogicalCores) + "T)";
        pushL("   " + Fg(kColMuted, plain) + "CPU   " + Fg(kColText, plain) + FitDisplayWidth(cpuInfo, 15, false) + " "
              + RenderProgressBar(snap.cpuPct, barW, cpuFill, kColBorder, kColObsidianBg, plain) + " "
              + Fg(kColMuted, plain) + "RAM " + Fg(kColText, plain) + FmtDouble(ramPct, 0) + "%");
    }
    {
        std::string diskStr = (snap.hasDiskRead || snap.hasDiskWrite)
            ? ("IO R " + FmtDouble(snap.diskReadMbS, 1) + " / W " + FmtDouble(snap.diskWriteMbS, 1) + " MB/s")
            : "IO N/A";
        pushL("   " + Fg(kColMuted, plain) + "HOST  " + Fg(kColText, plain) + FmtBytesGiB(snap.ramUsedBytes, 1)
              + "/" + FmtBytesGiB(snap.ramTotalBytes, 0) + " GiB  " + Fg(kColDim, plain) + "│  " + Fg(kColText, plain) + diskStr);
    }
    {
        std::string spec = "Off";
        if (!snap.speculativeLabel.empty()) spec = snap.speculativeLabel;
        else if (snap.mtpEnabled) spec = "MTP T=" + std::to_string(snap.mtpWidth);
        pushL("   " + Fg(kColMuted, plain) + "SPEC  " + Fg(kColPureWhite, plain) + Bold(plain) + spec
              + Reset(plain) + Bg(kColObsidianBg, plain) + Fg(kColDim, plain) + " │ "
              + Fg(kColMuted, plain) + "PLE " + Fg(kColText, plain)
              + (snap.pleHostRam ? ("Host RAM " + FmtDouble(snap.pleRamGib, 1) + "G") : "mmap"));
    }

    if (static_cast<int>(leftRows.size()) + 5 < bodyH) pushL("");

    // Concurrent Slots
    {
        const int rNow = static_cast<int>(leftRows.size());
        pushL(MakeSectionRuleRow("CONCURRENT SLOTS",
                                 "ACTIVE " + std::to_string(snap.activeRequests) + "/" + std::to_string(snap.maxSessions),
                                 lw[static_cast<size_t>(rNow)], kColPureWhite, kColBorderStrong, kColMuted, kColObsidianBg, plain, 1));
        pushL("   " + Fg(kColMuted, plain) + FitDisplayWidth("SLOT", 5, false) + " "
              + FitDisplayWidth("STATE", 10, false) + " "
              + FitDisplayWidth("CONTEXT", 21, false) + " "
              + FitDisplayWidth("HIT", 5, false) + " "
              + FitDisplayWidth("RATE", 9, false));
        const int maxSlotsShow = std::min(static_cast<int>(snap.slots.size()), std::max(1, bodyH - static_cast<int>(leftRows.size()) - 4));
        for (int i = 0; i < maxSlotsShow; ++i) {
            const auto& s = snap.slots[static_cast<size_t>(i)];
            const double ctxPct = s.contextCapacity > 0
                ? std::clamp(100.0 * static_cast<double>(s.contextUsed) / static_cast<double>(s.contextCapacity), 0.0, 100.0)
                : 0.0;
            std::string ctxNum = std::to_string(s.contextUsed) + "/" + (s.contextCapacity >= 1024 ? (std::to_string(s.contextCapacity / 1024) + "K") : std::to_string(s.contextCapacity));
            const double rate = (s.state == "generating" && s.liveTokPerS > 0.0) ? s.liveTokPerS
                              : (s.state == "reading" ? s.prefillTokPerS : s.lastTokPerS);
            const std::string rateStr = rate > 0.0 ? (FmtDouble(rate, 1) + " t/s") : "-";
            const std::string hitStr = s.contextUsed > 0 ? (FmtDouble(s.cacheHitPct, 0) + "%") : "-";

            std::string stateBadge;
            Rgb numCol = kColDim;
            Rgb barFill = kColDim;
            if (s.state == "generating") {
                stateBadge = Bg(kColPureWhite, plain) + Fg(kColPureBlack, plain) + Bold(plain) + (plain ? " * GEN  " : " ● GEN  ") + Reset(plain) + Bg(kColObsidianBg, plain);
                numCol = kColPureWhite;
                barFill = kColPureWhite;
            } else if (s.state == "reading") {
                stateBadge = Bg(Rgb{196, 204, 216}, plain) + Fg(kColPureBlack, plain) + Bold(plain) + (plain ? " ~ PRE  " : " ◐ PRE  ") + Reset(plain) + Bg(kColObsidianBg, plain);
                numCol = Rgb{226, 232, 240};
                barFill = Rgb{204, 212, 224};
            } else if (s.mode == "cached") {
                stateBadge = Fg(Rgb{192, 202, 216}, plain) + (plain ? "= CACHED  " : "◐ CACHE   ");
                numCol = Rgb{176, 186, 202};
                barFill = Rgb{146, 156, 172};
            } else {
                stateBadge = Fg(kColDim, plain) + (plain ? ". IDLE    " : "○ IDLE    ");
            }

            pushL("   " + Fg(numCol, plain) + Bold(plain) + FitDisplayWidth("#" + std::to_string(s.slot), 5, false)
                  + Reset(plain) + Bg(kColObsidianBg, plain) + " "
                  + stateBadge + " "
                  + RenderProgressBar(ctxPct, 10, barFill, kColBorder, kColObsidianBg, plain) + " "
                  + Fg(numCol, plain) + FitDisplayWidth(ctxNum, 10, false) + " "
                  + Fg(s.cacheHitPct > 0.0 ? numCol : kColDim, plain) + FitDisplayWidth(hitStr, 5, false) + " "
                  + Fg(numCol, plain) + FitDisplayWidth(rateStr, 9, false));
        }
    }

    const bool showMultiGpu = snap.pdMode || (snap.ppMode && snap.ppStages > 1) || snap.dpSize > 1 || snap.workers.size() > 1;
    if (showMultiGpu && static_cast<int>(leftRows.size()) + 5 < bodyH) {
        auto curMaxW = [&]() {
            const size_t idx = std::min(leftRows.size(), lw.size() - 1);
            return std::max(8, lw[idx] - 4);
        };
        const std::string topo = FormatTopologyBadge(snap);
        pushL("");
        const int rRule = static_cast<int>(leftRows.size());
        pushL(MakeSectionRuleRow("MULTI-GPU TOPOLOGY", topo.empty() ? "MULTI-GPU" : topo,
                                 std::max(12, lw[static_cast<size_t>(rRule)] - 1), kColPureWhite, kColBorderStrong, kColMuted, kColObsidianBg, plain, 1));
        if (snap.ppMode && snap.ppStages > 1) {
            std::string chain;
            for (size_t i = 0; i < snap.ppDevices.size(); ++i) {
                if (i > 0) chain += (plain ? " -> " : " → ");
                chain += "S" + std::to_string(i) + ":" + snap.ppDevices[i];
            }
            if (chain.empty()) chain = std::to_string(snap.ppStages) + " stages";
            if (!snap.ppStageLayers.empty()) chain += " · layers " + snap.ppStageLayers;
            const int rowW = curMaxW();
            pushL("   " + Fg(kColPureWhite, plain) + "STAGES " + Fg(kColText, plain) + FitDisplayWidth(chain, std::max(8, rowW - 7), false));
        } else {
            const int maxWorkersShow = std::min(4, static_cast<int>(snap.workers.size()));
            const int availWorkerRows = std::max(0, bodyH - static_cast<int>(leftRows.size()) - (snap.pdMode ? 4 : 3));
            const int showCount = std::min(maxWorkersShow, availWorkerRows);
            for (int wi = 0; wi < showCount; ++wi) {
                const auto& w = snap.workers[static_cast<size_t>(wi)];
                const std::string roleTag = FitDisplayWidth(UpperAscii(w.role.empty() ? "unified" : w.role), 7, false);
                const std::string devTag = FitDisplayWidth(w.deviceSelector.empty() ? "-" : w.deviceSelector, 12, false);
                const std::string stTag = FitDisplayWidth(w.status.empty() ? "?" : w.status, 5, false);
                const std::string slotTag = std::to_string(w.activeRequests) + "/" + std::to_string(w.maxSessions);
                const double usmG = static_cast<double>(w.usmDeviceBytes) / (1024.0 * 1024.0 * 1024.0);
                const std::string tail = (w.liveDecodeTokPerS > 0.0)
                    ? (FmtDouble(w.liveDecodeTokPerS, 1) + "t/s")
                    : (w.usmDeviceBytes > 0 ? (FmtDouble(usmG, 1) + "G") : "-");
                std::string rowText = "W" + std::to_string(w.index) + " " + roleTag + " " + devTag + " " + stTag + " " + slotTag + " " + tail;
                const bool ready = (w.status == "ready" || w.status == "Ready");
                const int rowW = curMaxW();
                pushL("   " + Fg(ready ? kColPureWhite : kColMuted, plain) + FitDisplayWidth(rowText, rowW, false));
            }
            if (snap.pdMode && static_cast<int>(leftRows.size()) + 3 < bodyH) {
                const std::string shmStr = (snap.pdLastTransferBytes > 0 || snap.pdLastTransferMs > 0.0)
                    ? (FmtDouble(static_cast<double>(snap.pdLastTransferBytes) / (1024.0 * 1024.0), 1) + "M/" + FmtDouble(snap.pdLastTransferMs, 1) + "ms")
                    : "-";
                std::string pdLine = "PD routed " + std::to_string(snap.pdRoutedRequests)
                                   + " · bypass " + std::to_string(snap.pdBypassedRequests)
                                   + " · fb " + std::to_string(snap.pdFallbackRequests)
                                   + " · SHM " + shmStr;
                const int rowW = curMaxW();
                pushL("   " + Fg(kColMuted, plain) + FitDisplayWidth(pdLine, rowW, false));
            }
        }
    }

    if (static_cast<int>(leftRows.size()) + 3 < bodyH) pushL("");

    // Live Log Stream fills all remaining Dark Hemisphere height
    if (static_cast<int>(leftRows.size()) < bodyH) {
        const int rNow = static_cast<int>(leftRows.size());
        pushL(MakeSectionRuleRow("LIVE LOG STREAM", "[3] Fullscreen",
                                 lw[static_cast<size_t>(rNow)], kColPureWhite, kColBorderStrong, kColMuted, kColObsidianBg, plain, 1));
        std::vector<const TuiLogEntry*> filtered;
        for (const auto& entry : snap.logs) {
            if (entry.numericLevel >= state.logFilterMinLevel) filtered.push_back(&entry);
        }
        const int availLogs = std::max(0, bodyH - static_cast<int>(leftRows.size()));
        const int start = std::max(0, static_cast<int>(filtered.size()) - availLogs);
        for (int i = start; i < static_cast<int>(filtered.size()); ++i) {
            const int curR = static_cast<int>(leftRows.size());
            pushL("  " + FormatLogEntryLine(*filtered[static_cast<size_t>(i)], std::max(24, lw[static_cast<size_t>(curR)] - 3), kColObsidianBg, plain));
        }
    }
    while (static_cast<int>(leftRows.size()) < bodyH) pushL("");

    // ---- RIGHT LIGHT HEMISPHERE (#FFFFFF): Throughput Oscilloscopes + Staggered Luminance Honeycomb ----
    auto pushR = [&](std::string content) {
        const int rIdx = static_cast<int>(rightRows.size());
        if (rIdx >= bodyH) return;
        rightRows.push_back(PadStyledRow(content, rw[static_cast<size_t>(rIdx)], kColPureWhite, plain));
    };

    const double showDec = (snap.decodeTokPerS > 0.0) ? snap.decodeTokPerS : snap.lastDecodeTokPerS;
    pushR(MakeSectionRuleRow("THROUGHPUT & PREFIX CACHE", "BRAILLE 1Hz", rw[0],
                             kColPureBlack, kColLightDivider, kColLightMuted, kColPureWhite, plain, 1));
    pushR("  " + Fg(kColLightMuted, plain) + "DEC " + Bold(plain) + Fg(kColPureBlack, plain) + FmtDouble(showDec, 1) + " t/s"
          + Reset(plain) + Bg(kColPureWhite, plain) + Fg(kColLightDivider, plain) + " │ "
          + Fg(kColLightMuted, plain) + "PRE " + Bold(plain) + Fg(kColLightSlate, plain) + FmtDouble(snap.prefillTokPerS, 0) + " t/s"
          + Reset(plain) + Bg(kColPureWhite, plain) + Fg(kColLightDivider, plain) + " │ "
          + Fg(kColLightMuted, plain) + "TTFT " + Bold(plain) + Fg(kColPureBlack, plain) + FmtDouble(snap.lastTtftMs, 0) + "ms");

    {
        const int rDec = static_cast<int>(rightRows.size());
        const int decH = (bodyH >= 20) ? 2 : 1;
        const int sparkW = std::clamp(rw[static_cast<size_t>(rDec)] - 12, 10, 68);
        double decPeak = 0.0;
        auto decRows = RenderBrailleSparkline(snap.histDecodeTps, sparkW, decH, 100.0, kColPureBlack, kColPureWhite, plain, &decPeak);
        for (int i = 0; i < decH; ++i) {
            std::string lbl = (i == 0) ? ("  " + Bold(plain) + Fg(kColPureBlack, plain) + "DEC " + Reset(plain) + Bg(kColPureWhite, plain)
                                        + Fg(kColLightMuted, plain) + FitDisplayWidth(FmtDouble(decPeak, 0), 4, false) + " ")
                                       : std::string(11, ' ');
            pushR(lbl + decRows[static_cast<size_t>(i)]);
        }
    }
    if (static_cast<int>(rightRows.size()) + 5 < bodyH) {
        const int rPre = static_cast<int>(rightRows.size());
        const int preH = (bodyH >= 22) ? 2 : 1;
        const int sparkW = std::clamp(rw[static_cast<size_t>(rPre)] - 12, 10, 68);
        double prePeak = 0.0;
        auto preRows = RenderBrailleSparkline(snap.histPrefillTps, sparkW, preH, 1200.0, kColLightSlate, kColPureWhite, plain, &prePeak);
        for (int i = 0; i < preH; ++i) {
            std::string lbl = (i == 0) ? ("  " + Bold(plain) + Fg(kColLightSlate, plain) + "PRE " + Reset(plain) + Bg(kColPureWhite, plain)
                                        + Fg(kColLightMuted, plain) + FitDisplayWidth(FmtDouble(prePeak, 0), 4, false) + " ")
                                       : std::string(11, ' ');
            pushR(lbl + preRows[static_cast<size_t>(i)]);
        }
    }
    pushR("  " + Fg(kColLightMuted, plain) + "SERVED " + Bold(plain) + Fg(kColPureBlack, plain) + std::to_string(snap.totalRequestsServed) + " reqs"
          + Reset(plain) + Bg(kColPureWhite, plain) + Fg(kColLightDivider, plain) + " │ "
          + Fg(kColLightMuted, plain) + "GEN " + Fg(kColPureBlack, plain) + FmtCompactInt(snap.totalTokensGenerated)
          + Fg(kColLightDivider, plain) + " │ "
          + Fg(kColLightMuted, plain) + "PREFIX " + Bold(plain) + Fg(kColPureBlack, plain) + (snap.prefixCacheEnabled ? "ON" : "OFF")
          + Reset(plain) + Bg(kColPureWhite, plain) + Fg(kColLightMuted, plain) + " "
          + std::to_string(snap.prefixCacheHits) + "h/" + FmtCompactInt(snap.prefixCacheReusedTokens));

    if (static_cast<int>(rightRows.size()) + 4 < bodyH) pushR("");

    // Right Lower Trapezoid: MoE Expert Residency Luminance Honeycomb
    if (static_cast<int>(rightRows.size()) + 2 <= bodyH) {
        const int rHdr = static_cast<int>(rightRows.size());
        const int curW = rw[static_cast<size_t>(rHdr)];
        if (!snap.isMoe || snap.expertsTotal <= 0) {
            pushR(MakeSectionRuleRow("MODEL RESIDENCY MATRIX", "DENSE VRAM 100%", curW,
                                     kColPureBlack, kColLightDivider, kColLightMuted, kColPureWhite, plain, 1));
            pushR("  " + Fg(kColLightSlate, plain) + "Layers: " + std::to_string(snap.layers)
                  + " │ Linear: " + std::to_string(snap.linearLayers) + " │ All decoder tensors resident in VRAM");
        } else {
            pushR(MakeSectionRuleRow("MOE EXPERT RESIDENCY", std::to_string(snap.expertsTotal) + " // LUMINANCE",
                                     curW, kColPureBlack, kColLightDivider, kColLightMuted, kColPureWhite, plain, 1));
            const double vramRatio = std::clamp(static_cast<double>(snap.expertsVram) / static_cast<double>(snap.expertsTotal), 0.0, 1.0);
            const double ramRatio = 1.0 - vramRatio;
            const double hitPct = snap.hasVramHitRate ? snap.vramHitRate * 100.0 : (vramRatio * 100.0);
            const char* hexSolid = plain ? "#" : "⬢";
            const char* hexHollow = plain ? "." : "⬡";
            const int rLeg = static_cast<int>(rightRows.size());
            const bool conciseLeg = (rw[static_cast<size_t>(rLeg)] < 64);
            std::string leg = " " + Fg(Rgb{48, 55, 66}, plain) + hexSolid + " " + Bold(plain) + Fg(kColPureBlack, plain)
                            + "VRAM " + FmtDouble(vramRatio * 100.0, 1) + "%"
                            + Reset(plain) + Bg(kColPureWhite, plain)
                            + (conciseLeg ? std::string() : (" " + Fg(kColLightMuted, plain) + "(" + std::to_string(snap.expertsVram) + ")"))
                            + " " + Fg(kColLightDivider, plain) + "· " + Fg(kColPureBlack, plain) + hexSolid + " Active "
                            + Fg(kColLightDivider, plain) + "· " + Fg(Rgb{160, 170, 184}, plain) + hexHollow + " "
                            + Fg(kColLightMuted, plain) + "RAM " + FmtDouble(ramRatio * 100.0, 1) + "%"
                            + Fg(kColLightDivider, plain) + " │ " + Bold(plain) + Fg(kColPureBlack, plain)
                            + "HIT " + FmtDouble(hitPct, 1) + "%";
            pushR(std::move(leg));

            static constexpr Rgb kMonoHexTones[5] = {
                {30, 35, 42},
                {52, 60, 72},
                {78, 88, 102},
                {108, 118, 134},
                {142, 152, 168},
            };
            auto hash01 = [](uint32_t i) noexcept -> double {
                uint32_t x = (i + 1u) * 2654435761u;
                x = (x ^ (x >> 13)) * 1274126177u;
                x = x ^ (x >> 16);
                return static_cast<double>(x) / 4294967296.0;
            };
            const bool active = (snap.modelState == "generating" || snap.modelState == "reading");
            const uint32_t activeSeed = static_cast<uint32_t>(state.tick) * 37u + 11u;
            const char* vSym = plain ? "#" : "⬢";
            const char* hSym = plain ? "*" : "⬢";
            const char* rSym = plain ? "." : "⬡";

            int mr = 0;
            while (static_cast<int>(rightRows.size()) < bodyH) {
                const int rowIdx = static_cast<int>(rightRows.size());
                const int w = rw[static_cast<size_t>(rowIdx)];
                const bool odd = (mr % 2 == 1);
                const int hexCols = std::clamp((w - (odd ? 3 : 2)) / 2, 6, 60);
                std::string line = odd ? "  " : " ";
                for (int mc = 0; mc < hexCols; ++mc) {
                    const uint32_t idx = static_cast<uint32_t>(mr) * 64u + static_cast<uint32_t>(mc);
                    if (hash01(idx) < vramRatio) {
                        const bool isHot = active && (((idx * 17u + activeSeed) % 19u) == 0u);
                        const Rgb& col = isHot ? kColPureBlack : kMonoHexTones[idx % 5u];
                        line += Fg(col, plain) + (isHot ? hSym : vSym) + " ";
                    } else {
                        line += Fg(Rgb{166, 174, 188}, plain) + rSym + " ";
                    }
                }
                pushR(std::move(line));
                ++mr;
            }
        }
    }
    while (static_cast<int>(rightRows.size()) < bodyH) pushR("");
    return {std::move(leftRows), std::move(rightRows)};
}

std::pair<std::vector<std::string>, std::vector<std::string>> BuildRequestsDiagonalBody(
    const TuiSnapshot& snap,
    const TuiViewState& state,
    const std::vector<int>& lw,
    const std::vector<int>& rw,
    int bodyH) {
    const bool plain = state.plainMode;
    std::vector<std::string> leftRows, rightRows;
    auto pushL = [&](std::string s) {
        if (static_cast<int>(leftRows.size()) < bodyH)
            leftRows.push_back(PadStyledRow(s, lw[leftRows.size()], kColObsidianBg, plain));
    };
    auto pushR = [&](std::string s) {
        if (static_cast<int>(rightRows.size()) < bodyH)
            rightRows.push_back(PadStyledRow(s, rw[rightRows.size()], kColPureWhite, plain));
    };

    const int n = static_cast<int>(snap.recentRequests.size());
    const int sel = (n > 0) ? std::clamp(state.requestSelectedIndex, 0, n - 1) : 0;
    pushL(MakeSectionRuleRow("RECENT & ACTIVE REQUESTS", std::to_string(n) + " records",
                             lw[0], kColPureWhite, kColBorderStrong, kColMuted, kColObsidianBg, plain, 1));
    pushL("   " + Fg(kColMuted, plain) + FitDisplayWidth("REQUEST ID", 19, false) + " "
          + FitDisplayWidth("STAT", 6, false) + " "
          + FitDisplayWidth("PR/CA", 9, false) + " "
          + FitDisplayWidth("GEN", 5, false) + " "
          + FitDisplayWidth("DECODE", 9, false));

    const int visibleRows = std::max(1, bodyH - 3);
    int offset = std::clamp(state.requestScrollOffset, 0, std::max(0, n - visibleRows));
    if (sel < offset) offset = sel;
    if (sel >= offset + visibleRows) offset = sel - visibleRows + 1;
    for (int i = offset; i < n && static_cast<int>(leftRows.size()) < bodyH; ++i) {
        const auto& r = snap.recentRequests[static_cast<size_t>(i)];
        const bool isSel = (i == sel);
        const Rgb bgRow = isSel ? kColPureWhite : kColObsidianBg;
        const Rgb fgMain = isSel ? kColPureBlack : kColText;
        const Rgb fgMute = isSel ? Rgb{72, 80, 94} : kColMuted;
        std::string stShort = (r.status == "completed") ? "DONE" : (r.status == "cancelled" ? "CANC" : "RUN");
        std::string line = (isSel ? Bg(kColPureWhite, plain) + Fg(kColPureBlack, plain) + Bold(plain) + " > "
                                  : Bg(kColObsidianBg, plain) + "   ")
                         + Fg(fgMain, plain) + FitDisplayWidth(r.id, 19, true) + " "
                         + Fg(r.status == "completed" ? fgMain : fgMute, plain) + FitDisplayWidth(stShort, 6, false) + " "
                         + Fg(fgMute, plain) + FitDisplayWidth(std::to_string(r.promptTokens) + "/" + std::to_string(r.cachedPromptTokens), 9, false) + " "
                         + Fg(fgMain, plain) + FitDisplayWidth(std::to_string(r.generatedTokens), 5, false) + " "
                         + Fg(fgMain, plain) + FitDisplayWidth(FmtDouble(r.tokPerS, 1) + "t/s", 9, false);
        const int curIdx = static_cast<int>(leftRows.size());
        leftRows.push_back(PadStyledRow(line, lw[static_cast<size_t>(curIdx)], bgRow, plain));
    }
    if (n == 0) pushL("   " + Fg(kColMuted, plain) + "(no completed requests recorded)");
    while (static_cast<int>(leftRows.size()) < bodyH) pushL("");

    // Right: Detailed Monochrome Inspector for selected entry
    pushR(MakeSectionRuleRow("REQUEST TELEMETRY INSPECTOR", "Up/Dn Nav",
                             rw[0], kColPureBlack, kColLightDivider, kColLightMuted, kColPureWhite, plain, 1));
    if (n > 0) {
        const auto& r = snap.recentRequests[static_cast<size_t>(sel)];
        const double hitPct = r.promptTokens > 0 ? (100.0 * r.cachedPromptTokens / r.promptTokens) : 0.0;
        pushR("  " + Fg(kColLightMuted, plain) + "REQUEST ID  " + Bold(plain) + Fg(kColPureBlack, plain) + r.id);
        pushR("  " + Fg(kColLightMuted, plain) + "STATUS      " + Bg(kColPureBlack, plain) + Fg(kColPureWhite, plain) + Bold(plain)
              + " " + r.status + " " + Reset(plain) + Bg(kColPureWhite, plain) + Fg(kColLightMuted, plain) + "  FIN: "
              + Fg(kColPureBlack, plain) + r.finishReason + Fg(kColLightMuted, plain) + " · SSE " + (r.streamed ? "on" : "off"));
        pushR("");
        pushR(MakeSectionRuleRow("CACHE & THROUGHPUT BREAKDOWN", "", rw[rightRows.size()],
                                 kColPureBlack, kColLightDivider, kColLightMuted, kColPureWhite, plain, 1));
        const int barW = std::clamp(rw[rightRows.size()] - 26, 8, 28);
        pushR("  " + Fg(kColLightMuted, plain) + "PREFIX HIT  " + RenderProgressBar(hitPct, barW, kColPureBlack, kColLightTrack, kColPureWhite, plain)
              + Bg(kColPureWhite, plain) + " " + Bold(plain) + Fg(kColPureBlack, plain) + FmtDouble(hitPct, 1) + "%");
        pushR("  " + Fg(kColLightMuted, plain) + "TOKENS      " + Bold(plain) + Fg(kColPureBlack, plain) + std::to_string(r.promptTokens)
              + Fg(kColLightMuted, plain) + " prompt (" + Fg(kColPureBlack, plain) + std::to_string(r.cachedPromptTokens)
              + Fg(kColLightMuted, plain) + " cached) -> " + Bold(plain) + Fg(kColPureBlack, plain) + std::to_string(r.generatedTokens) + " gen");
        pushR("  " + Fg(kColLightMuted, plain) + "TTFT        " + Bold(plain) + Fg(kColPureBlack, plain) + FmtDouble(r.ttftMs, 1) + " ms"
              + Fg(kColLightDivider, plain) + "  │  " + Fg(kColLightMuted, plain) + "DURATION " + Bold(plain) + Fg(kColPureBlack, plain) + FmtDouble(r.durationMs, 0) + " ms");
        pushR("  " + Fg(kColLightMuted, plain) + "DECODE RATE " + Bold(plain) + Fg(kColPureBlack, plain) + FmtDouble(r.tokPerS, 1) + " tok/s"
              + Fg(kColLightDivider, plain) + " │ " + Fg(kColLightMuted, plain) + "PREFILL " + Bold(plain) + Fg(kColLightSlate, plain) + FmtDouble(r.prefillTokPerS, 1) + " t/s");
        pushR("  " + Fg(kColLightMuted, plain) + "STOP TOKEN  " + Fg(kColPureBlack, plain)
              + (r.stopByToken ? ("yes (id=" + std::to_string(r.stopTokenId) + ")") : "no"));
        if (!r.error.empty()) pushR("  " + Fg(kColPureBlack, plain) + Bold(plain) + "ERROR: " + r.error);
    } else {
        pushR("  " + Fg(kColLightMuted, plain) + "No request records available.");
    }
    while (static_cast<int>(rightRows.size()) < bodyH) pushR("");
    return {std::move(leftRows), std::move(rightRows)};
}

std::pair<std::vector<std::string>, std::vector<std::string>> BuildLogsDiagonalBody(
    const TuiSnapshot& snap,
    const TuiViewState& state,
    const std::vector<int>& lw,
    const std::vector<int>& rw,
    int bodyH) {
    const bool plain = state.plainMode;
    std::vector<std::string> leftRows, rightRows;
    auto pushL = [&](std::string s) {
        if (static_cast<int>(leftRows.size()) < bodyH)
            leftRows.push_back(PadStyledRow(s, lw[leftRows.size()], kColObsidianBg, plain));
    };
    auto pushR = [&](std::string s) {
        if (static_cast<int>(rightRows.size()) < bodyH)
            rightRows.push_back(PadStyledRow(s, rw[rightRows.size()], kColPureWhite, plain));
    };

    std::vector<const TuiLogEntry*> filtered;
    int cntErr = 0, cntWrn = 0, cntInf = 0, cntDbg = 0;
    for (const auto& entry : snap.logs) {
        if (entry.numericLevel >= 3) ++cntErr;
        else if (entry.numericLevel == 2) ++cntWrn;
        else if (entry.numericLevel == 1) ++cntInf;
        else ++cntDbg;
        if (entry.numericLevel >= state.logFilterMinLevel) filtered.push_back(&entry);
    }

    static constexpr const char* kFilterNames[4] = {"ALL", "INFO+", "WARN+", "ERR+"};
    const std::string tag = std::string(kFilterNames[std::clamp(state.logFilterMinLevel, 0, 3)])
                          + (state.logFollowTail ? " TAIL" : " HOLD");
    pushL(MakeSectionRuleRow("SERVER & WORKER LOG STREAM", tag,
                             lw[0], kColPureWhite, kColBorderStrong, kColMuted, kColObsidianBg, plain, 1));
    const int n = static_cast<int>(filtered.size());
    const int visH = std::max(1, bodyH - 1);
    const int maxScroll = std::max(0, n - visH);
    const int scrollUp = state.logFollowTail ? 0 : std::clamp(state.logScrollOffset, 0, maxScroll);
    const int end = std::max(0, n - scrollUp);
    const int start = std::max(0, end - visH);
    for (int i = start; i < end; ++i) {
        const int curIdx = static_cast<int>(leftRows.size());
        pushL("  " + FormatLogEntryLine(*filtered[static_cast<size_t>(i)], std::max(24, lw[static_cast<size_t>(curIdx)] - 3), kColObsidianBg, plain));
    }
    if (n == 0) pushL("   " + Fg(kColMuted, plain) + "(no matching logs)");
    while (static_cast<int>(leftRows.size()) < bodyH) pushL("");

    // Right Diagnostics Mix
    pushR(MakeSectionRuleRow("LOG DIAGNOSTICS & MIX", "[f]Filter [a]Tail",
                             rw[0], kColPureBlack, kColLightDivider, kColLightMuted, kColPureWhite, plain, 1));
    const double tot = std::max(1, static_cast<int>(snap.logs.size()));
    const int bw = std::clamp(rw[1] - 24, 8, 28);
    pushR("  " + Fg(kColLightMuted, plain) + "FILTER LEVEL " + Bg(kColPureBlack, plain) + Fg(kColPureWhite, plain) + Bold(plain)
          + " " + kFilterNames[std::clamp(state.logFilterMinLevel, 0, 3)] + " " + Reset(plain) + Bg(kColPureWhite, plain)
          + Fg(kColLightMuted, plain) + "  Mode: " + Fg(kColPureBlack, plain) + (state.logFollowTail ? "FOLLOW TAIL" : "MANUAL SCROLL"));
    pushR("  " + Fg(kColLightMuted, plain) + "VISIBLE LINES " + Bold(plain) + Fg(kColPureBlack, plain) + std::to_string(n)
          + Fg(kColLightMuted, plain) + " / " + std::to_string(snap.logs.size()) + " buffered");
    pushR("");
    pushR(MakeSectionRuleRow("SEVERITY LUMINANCE HISTOGRAM", "", rw[rightRows.size()],
                             kColPureBlack, kColLightDivider, kColLightMuted, kColPureWhite, plain, 1));
    pushR("  " + Bold(plain) + Fg(kColPureBlack, plain) + "ERR " + Reset(plain) + Bg(kColPureWhite, plain)
          + RenderProgressBar(100.0 * cntErr / tot, bw, kColPureBlack, kColLightTrack, kColPureWhite, plain) + " " + std::to_string(cntErr));
    pushR("  " + Fg(kColLightStrong, plain) + "WRN " + RenderProgressBar(100.0 * cntWrn / tot, bw, Rgb{58, 66, 78}, kColLightTrack, kColPureWhite, plain) + " " + std::to_string(cntWrn));
    pushR("  " + Fg(kColLightSlate, plain) + "INF " + RenderProgressBar(100.0 * cntInf / tot, bw, Rgb{108, 118, 134}, kColLightTrack, kColPureWhite, plain) + " " + std::to_string(cntInf));
    pushR("  " + Fg(kColLightMuted, plain) + "DBG " + RenderProgressBar(100.0 * cntDbg / tot, bw, Rgb{164, 174, 188}, kColLightTrack, kColPureWhite, plain) + " " + std::to_string(cntDbg));
    while (static_cast<int>(rightRows.size()) < bodyH) pushR("");
    return {std::move(leftRows), std::move(rightRows)};
}

std::pair<std::vector<std::string>, std::vector<std::string>> BuildConfigDiagonalBody(
    const TuiSnapshot& snap,
    const TuiViewState& state,
    const std::vector<int>& lw,
    const std::vector<int>& rw,
    int bodyH) {
    const bool plain = state.plainMode;
    std::vector<std::string> leftRows, rightRows;
    auto pushL = [&](std::string s) {
        if (static_cast<int>(leftRows.size()) < bodyH)
            leftRows.push_back(PadStyledRow(s, lw[leftRows.size()], kColObsidianBg, plain));
    };
    auto pushR = [&](std::string s) {
        if (static_cast<int>(rightRows.size()) < bodyH)
            rightRows.push_back(PadStyledRow(s, rw[rightRows.size()], kColPureWhite, plain));
    };

    const int nCfg = static_cast<int>(snap.config.items.size());
    const int selCfg = (nCfg > 0) ? std::clamp(state.configSelectedIndex, 0, nCfg - 1) : 0;
    const int visCfg = std::max(1, bodyH - 2);
    int cfgStart = std::clamp(state.configScrollOffset, 0, std::max(0, nCfg - visCfg));
    if (selCfg < cfgStart) cfgStart = selCfg;
    if (selCfg >= cfgStart + visCfg) cfgStart = selCfg - visCfg + 1;
    const int cfgEnd = std::min(nCfg, cfgStart + visCfg);

    pushL(MakeSectionRuleRow("RUNTIME CONFIGURATION", snap.config.valid ? "LOADED" : "OFFLINE",
                             lw[0], kColPureWhite, kColBorderStrong, kColMuted, kColObsidianBg, plain, 1));
    pushL("   " + Fg(kColMuted, plain) + FitDisplayWidth("SCOPE", 10, false) + " "
          + FitDisplayWidth("KEY", 20, false) + " " + FitDisplayWidth("ACTIVE VALUE", 20, false));
    for (int i = cfgStart; i < cfgEnd; ++i) {
        if (static_cast<int>(leftRows.size()) >= bodyH) break;
        const auto& item = snap.config.items[static_cast<size_t>(i)];
        const bool isSel = (i == selCfg);
        const bool isImm = (item.section == "immediate");
        const std::string cursor = isSel ? (Fg(kColPureWhite, plain) + Bold(plain) + (plain ? " > " : " ▸ ")) : "   ";
        const std::string scopeTag = isImm
            ? (Bg(kColPureWhite, plain) + Fg(kColPureBlack, plain) + Bold(plain) + " IMM " + Reset(plain) + Bg(kColObsidianBg, plain))
            : (Bg(Rgb{54, 62, 76}, plain) + Fg(kColText, plain) + " RST " + Reset(plain) + Bg(kColObsidianBg, plain));
        pushL(cursor + scopeTag + "     "
              + (isSel ? Bold(plain) : std::string()) + Fg((isSel || item.differs) ? kColPureWhite : kColText, plain)
              + FitDisplayWidth(item.key, 20, true) + " "
              + ((isSel || item.differs) ? Bold(plain) : std::string()) + Fg((isSel || item.differs) ? kColPureWhite : kColMuted, plain)
              + FitDisplayWidth(item.activeValue, 22, true));
    }
    if (nCfg == 0) pushL("   " + Fg(kColMuted, plain) + "(waiting for /api/config)");
    while (static_cast<int>(leftRows.size()) < bodyH) pushL("");

    pushR(MakeSectionRuleRow("CONFIG SPEC & OVERRIDES", "", rw[0], kColPureBlack, kColLightDivider, kColLightMuted, kColPureWhite, plain, 1));
    pushR("  " + Fg(kColLightMuted, plain) + "ENDPOINT    " + Bold(plain) + Fg(kColPureBlack, plain) + snap.endpointLabel);
    pushR("  " + Fg(kColLightMuted, plain) + "CONFIG FILE " + Fg(kColPureBlack, plain)
          + (snap.config.configPath.empty() ? "(default / preview)" : snap.config.configPath));
    pushR("  " + Fg(kColLightMuted, plain) + "RESTART     " + Bold(plain) + Fg(kColPureBlack, plain)
          + (snap.config.restartPending ? "PENDING" : "Clean (in sync)"));
    if (nCfg > 0) {
        const auto& selItem = snap.config.items[static_cast<size_t>(selCfg)];
        pushR("  " + Fg(kColLightMuted, plain) + "SELECTED    " + Bold(plain) + Fg(kColPureBlack, plain) + selItem.key
              + Reset(plain) + Bg(kColPureWhite, plain) + Fg(kColLightMuted, plain)
              + " (" + (selItem.section == "immediate" ? "hot-patch" : "restart-req") + ")");
    }
    pushR("");
    pushR(MakeSectionRuleRow("MODIFIED / DIFF KEYS", "", rw[rightRows.size()], kColPureBlack, kColLightDivider, kColLightMuted, kColPureWhite, plain, 1));
    bool anyDiff = false;
    for (const auto& item : snap.config.items) {
        if (!item.differs) continue;
        anyDiff = true;
        pushR("  " + Bg(kColPureBlack, plain) + Fg(kColPureWhite, plain) + Bold(plain) + " DIFF " + Reset(plain) + Bg(kColPureWhite, plain)
              + " " + Bold(plain) + Fg(kColPureBlack, plain) + item.key + ": " + item.activeValue
              + Reset(plain) + Bg(kColPureWhite, plain) + Fg(kColLightMuted, plain) + " (saved: " + item.savedValue + ")");
    }
    if (!anyDiff) pushR("  " + Fg(kColLightMuted, plain) + "All runtime settings match saved config.");
    pushR("");
    pushR("  " + Fg(kColLightMuted, plain) + "[j/k] Select  [Enter/+/-] Edit IMM  [r]x2 Restart");
    while (static_cast<int>(rightRows.size()) < bodyH) pushR("");
    return {std::move(leftRows), std::move(rightRows)};
}

std::string RenderDiagonalBipolarFrame(const TuiSnapshot& snap, const TuiViewState& state, int cols, int rows) {
    const bool plain = state.plainMode;
    const int topRiftX = cols - std::clamp(cols * 28 / 100, 34, 42);
    std::vector<int> lw(static_cast<size_t>(rows));
    std::vector<int> rw(static_cast<size_t>(rows));
    for (int r = 0; r < rows; ++r) {
        lw[static_cast<size_t>(r)] = std::clamp(topRiftX - r, 28, cols - 20);
        rw[static_cast<size_t>(r)] = cols - lw[static_cast<size_t>(r)] - 1;
    }

    const std::vector<int> hLw(lw.begin(), lw.begin() + 8);
    const std::vector<int> hRw(rw.begin(), rw.begin() + 8);
    const bool showWordmark = (cols >= 118);
    auto hdrL = BuildBannerLeftRows(snap, state, hLw, showWordmark);
    auto hdrR = BuildBannerRightRows(snap, state, hRw);

    const int bodyH = std::max(8, rows - 9);
    const std::vector<int> bLw(lw.begin() + 8, lw.begin() + 8 + bodyH);
    const std::vector<int> bRw(rw.begin() + 8, rw.begin() + 8 + bodyH);
    std::pair<std::vector<std::string>, std::vector<std::string>> bodyPair;
    if (state.activeTab == TuiTab::Overview) {
        bodyPair = BuildOverviewDiagonalBody(snap, state, bLw, bRw, bodyH);
    } else if (state.activeTab == TuiTab::Requests) {
        bodyPair = BuildRequestsDiagonalBody(snap, state, bLw, bRw, bodyH);
    } else if (state.activeTab == TuiTab::Logs) {
        bodyPair = BuildLogsDiagonalBody(snap, state, bLw, bRw, bodyH);
    } else {
        bodyPair = BuildConfigDiagonalBody(snap, state, bLw, bRw, bodyH);
    }

    const char* riftGlyph = GetSeamGlyphs(state.seamMode, plain).lowerRight;
    std::string frame;
    frame.reserve(static_cast<size_t>(cols) * static_cast<size_t>(rows) * 4u);

    auto emitRow = [&](const std::string& l, const std::string& rStr, int wL, int wR, const Rgb& bgL, const Rgb& bgR, bool nl) {
        frame.append(PadStyledRow(l, wL, bgL, plain));
        frame.append(Bg(bgL, plain) + Fg(kColPureWhite, plain) + riftGlyph);
        frame.append(PadStyledRow(rStr, wR, bgR, plain));
        frame.append(Reset(plain));
        if (nl) frame.push_back('\n');
    };

    for (int r = 0; r < 8; ++r) {
        emitRow(hdrL[static_cast<size_t>(r)], hdrR[static_cast<size_t>(r)],
                lw[static_cast<size_t>(r)], rw[static_cast<size_t>(r)],
                kColPureBlack, kColPureWhite, true);
    }
    for (int i = 0; i < bodyH; ++i) {
        const int r = 8 + i;
        emitRow(bodyPair.first[static_cast<size_t>(i)], bodyPair.second[static_cast<size_t>(i)],
                lw[static_cast<size_t>(r)], rw[static_cast<size_t>(r)],
                kColObsidianBg, kColPureWhite, true);
    }

    // Footer row obeys the exact diagonal boundary at `rows - 1`!
    const int frIdx = rows - 1;
    const std::string& note = !state.statusNotice.empty() ? state.statusNotice : snap.errorMessage;
    std::string fLeft = " " + Bg(kColPureWhite, plain) + Fg(kColPureBlack, plain) + Bold(plain) + " AILA "
                      + Reset(plain) + Bg(kColPureBlack, plain) + " ";
    if (!note.empty()) {
        fLeft += Bold(plain) + Fg(kColPureWhite, plain) + note + Reset(plain) + Bg(kColPureBlack, plain)
               + "  " + Fg(kColMuted, plain) + "[1-4] [q]Quit";
    } else {
        fLeft += Fg(kColPureWhite, plain) + "[1-4]" + Fg(kColMuted, plain) + "Tab "
               + Fg(kColPureWhite, plain) + "[Spc]" + Fg(kColMuted, plain) + (state.paused ? "Run " : "Pause ")
               + Fg(kColPureWhite, plain) + "[b]" + Fg(kColMuted, plain) + "Bar "
               + (!plain ? (Fg(kColPureWhite, plain) + "[s]" + Fg(kColMuted, plain) + "Seam ") : std::string())
               + (snap.isDemo ? (Fg(kColPureWhite, plain) + "[d]" + Fg(kColMuted, plain) + "Demo ") : std::string())
               + (!snap.isDemo && state.activeTab == TuiTab::Config
                      ? (Fg(kColPureWhite, plain) + "[+/-]" + Fg(kColMuted, plain) + "Edit "
                         + Fg(kColPureWhite, plain) + "[r]" + Fg(kColMuted, plain) + "Rst ")
                      : std::string())
               + Fg(kColPureWhite, plain) + "[q]" + Fg(kColMuted, plain) + "Quit";
    }
    std::string fRight = " " + Fg(kColLightMuted, plain) + (snap.isDemo ? "SYNTHETIC TELEMETRY" : "LIVE SERVER")
                       + Fg(kColLightDivider, plain) + "  │  "
                       + Fg(kColPureBlack, plain) + Bold(plain) + "+ " + snap.endpointLabel
                       + Reset(plain) + Bg(kColPureWhite, plain) + " ";
    emitRow(fLeft, fRight, lw[static_cast<size_t>(frIdx)], rw[static_cast<size_t>(frIdx)], kColPureBlack, kColPureWhite, false);
    return frame;
}

// ---------------------------------------------------------------------------
// Monochrome Compact & Narrow Mode Fallback (80x24 or [b] compactBanner toggle)
// Preserves the exact same pure luminance scheme cleanly for narrow panes.
// ---------------------------------------------------------------------------
std::vector<std::string> RenderCompactHeader(const TuiSnapshot& snap, const TuiViewState& state, int cols) {
    const bool plain = state.plainMode;
    const auto [badgeText, ignored] = StatePresentation(snap.modelState, snap.isDemo, snap.connected);
    (void)ignored;
    const double vramUsedG = static_cast<double>(snap.vramUsedBytes) / (1024.0 * 1024.0 * 1024.0);
    const double vramTotG = static_cast<double>(snap.vramTotalBytes > 0 ? snap.vramTotalBytes : snap.vramBudgetBytes) / (1024.0 * 1024.0 * 1024.0);
    const double activeTps = (snap.decodeTokPerS > 0.0) ? snap.decodeTokPerS : snap.lastDecodeTokPerS;

    const int rightW = std::clamp(cols / 3, 12, 36);
    const int leftW0 = std::max(12, cols - rightW - 1);
    const int leftW1 = std::max(11, leftW0 - 1);
    const char* riftChar = GetSeamGlyphs(state.seamMode, plain).lowerRight;

    std::string shortState = "IDLE";
    if (!snap.connected && !snap.isDemo) shortState = "OFFLINE";
    else if (snap.modelState == "generating") shortState = "GEN";
    else if (snap.modelState == "reading") shortState = "PREFILL";
    else if (snap.modelState == "initializing") shortState = "INIT";
    else if (snap.modelState == "error") shortState = "ALERT";
    const std::string compactTag = (rightW >= 34) ? badgeText : ((snap.isDemo ? "DEMO " : "") + shortState);

    std::string l0 = Bg(kColPureBlack, plain) + Fg(kColPureWhite, plain) + Bold(plain)
                   + (plain ? " * " : " ▪ ") + "AILA " + Reset(plain) + Bg(kColPureBlack, plain)
                   + BuildMonochromeNavPills(state, cols < 96, false, plain);
    std::string r0 = Bg(kColPureWhite, plain) + Bold(plain) + Fg(kColPureBlack, plain)
                   + (plain ? " * " : (snap.modelState == "idle" ? " ○ " : " ● ")) + compactTag
                   + Reset(plain) + Bg(kColPureWhite, plain) + Fg(kColLightMuted, plain) + " │ " + FmtUptime(snap.uptimeS);

    const std::string compactTopo = FormatTopologyBadge(snap);
    std::string l1 = Bg(kColPureBlack, plain) + Fg(kColPureWhite, plain) + Bold(plain) + " " + snap.modelId
                   + Reset(plain) + Bg(kColPureBlack, plain) + Fg(kColMuted, plain) + " · " + snap.backend
                   + (!compactTopo.empty() ? (Fg(kColPureWhite, plain) + " · " + compactTopo) : "")
                   + (state.paused ? (Fg(kColPureWhite, plain) + " [PAUSED]") : "");
    std::string r1 = Bg(kColPureWhite, plain) + Bold(plain) + Fg(kColPureBlack, plain)
                   + " " + FmtDouble(activeTps, 1) + " t/s"
                   + Reset(plain) + Bg(kColPureWhite, plain) + Fg(kColLightMuted, plain) + " │ VRAM "
                   + Fg(kColPureBlack, plain) + FmtDouble(vramUsedG, 1) + "/" + FmtDouble(vramTotG, 0) + "G";

    std::vector<std::string> rows;
    rows.push_back(PadStyledRow(l0, leftW0, kColPureBlack, plain)
                 + Bg(kColPureBlack, plain) + Fg(kColPureWhite, plain) + riftChar
                 + PadStyledRow(r0, cols - leftW0 - 1, kColPureWhite, plain));
    rows.push_back(PadStyledRow(l1, leftW1, kColPureBlack, plain)
                 + Bg(kColPureBlack, plain) + Fg(kColPureWhite, plain) + riftChar
                 + PadStyledRow(r1, cols - leftW1 - 1, kColPureWhite, plain));
    return rows;
}

std::vector<std::string> RenderCompactHardwareBox(const TuiSnapshot& snap, int width, int height, const TuiViewState& state) {
    const bool plain = state.plainMode;
    const int innerW = std::max(10, width - 2);
    const int innerH = std::max(1, height - 2);
    const double vramTot = static_cast<double>(snap.vramTotalBytes > 0 ? snap.vramTotalBytes : snap.vramBudgetBytes);
    const double vramUsed = static_cast<double>(snap.vramUsedBytes);
    const double vramPct = vramTot > 0.0 ? std::clamp(100.0 * vramUsed / vramTot, 0.0, 100.0) : 0.0;
    const double ramTot = static_cast<double>(snap.ramTotalBytes);
    const double ramPct = ramTot > 0.0 ? std::clamp(100.0 * static_cast<double>(snap.ramUsedBytes) / ramTot, 0.0, 100.0) : 0.0;

    std::vector<std::string> lines;
    const int barW = std::clamp(innerW - 30, 8, 22);
    if (snap.gpus.size() > 1) {
        std::string parts;
        for (size_t gi = 0; gi < snap.gpus.size(); ++gi) {
            const auto& g = snap.gpus[gi];
            if (gi > 0) parts += (plain ? " | " : " · ");
            parts += "G" + std::to_string(g.index) + " "
                   + (g.hasLoad ? (FmtDouble(g.loadPct, 0) + "%") : "N/A") + " "
                   + FmtBytesGiB(g.vramUsedBytes, 1) + "G";
        }
        lines.push_back(" " + Fg(kColMuted, plain) + "GPU  " + Fg(kColPureWhite, plain) + Bold(plain)
                        + FitDisplayWidth(parts, std::max(10, innerW - 7), false));
    } else {
        const double gPct = snap.hasGpuLoad ? std::clamp(snap.gpuLoadPct, 0.0, 100.0) : 0.0;
        const Rgb gCol = (gPct >= 75.0) ? kColPureWhite : kColSky;
        std::string gpuShort = snap.gpuName;
        for (std::string_view tok : {"(R)", "(TM)", " Graphics"}) {
            if (auto p = gpuShort.find(tok); p != std::string::npos) gpuShort.erase(p, tok.size());
        }
        lines.push_back(" " + Fg(kColMuted, plain) + "GPU  " + Fg(kColPureWhite, plain) + Bold(plain)
                        + FitDisplayWidth(gpuShort, 15, true) + Reset(plain) + Bg(kColSurface, plain) + " "
                        + RenderProgressBar(gPct, barW, gCol, kColBorder, kColSurface, plain) + " "
                        + Fg(gCol, plain) + Bold(plain) + (snap.hasGpuLoad ? (FmtDouble(gPct, 0) + "%") : "N/A"));
    }
    lines.push_back(" " + Fg(kColMuted, plain) + "VRAM " + Fg(kColPureWhite, plain) + Bold(plain)
                    + FitDisplayWidth(FmtBytesGiB(snap.vramUsedBytes, 1) + "/" + FmtBytesGiB(static_cast<uint64_t>(vramTot), 1) + "G", 15, false)
                    + Reset(plain) + Bg(kColSurface, plain) + " "
                    + RenderProgressBar(vramPct, barW, Rgb{188, 198, 212}, kColBorder, kColSurface, plain) + " "
                    + Fg(kColText, plain) + Bold(plain) + FmtDouble(vramPct, 0) + "%");
    {
        std::string cpuInfo = FmtDouble(snap.cpuPct, 0) + "% (" + std::to_string(snap.cpuConfiguredThreads > 0 ? snap.cpuConfiguredThreads : snap.cpuLogicalCores) + "T)";
        lines.push_back(" " + Fg(kColMuted, plain) + "CPU  " + Fg(kColText, plain) + FitDisplayWidth(cpuInfo, 15, false) + " "
                        + RenderProgressBar(snap.cpuPct, barW, kColCobalt, kColBorder, kColSurface, plain) + " "
                        + Fg(kColMuted, plain) + "RAM " + Fg(kColText, plain) + FmtDouble(ramPct, 0) + "%");
    }
    if (innerH >= 4) {
        lines.push_back(" " + Fg(kColMuted, plain) + "HOST " + Fg(kColText, plain)
                        + FmtBytesGiB(snap.ramUsedBytes, 1) + "/" + FmtBytesGiB(snap.ramTotalBytes, 0) + " GiB  │  SPEC "
                        + Fg(kColPureWhite, plain) + snap.speculativeLabel);
    }
    return RenderBoxedPanel(width, height, "SYSTEM & HARDWARE MATRIX", "L0-USM", lines, kColBorderStrong, kColPureWhite, kColSurface, plain);
}

std::vector<std::string> RenderCompactThroughputBox(const TuiSnapshot& snap, int width, int height, const TuiViewState& state) {
    const bool plain = state.plainMode;
    const int innerW = std::max(10, width - 2);
    const int innerH = std::max(1, height - 2);
    const double showDec = (snap.decodeTokPerS > 0.0) ? snap.decodeTokPerS : snap.lastDecodeTokPerS;
    std::vector<std::string> lines;
    lines.push_back(" " + Fg(kColMuted, plain) + "DEC " + Bold(plain) + Fg(kColPureWhite, plain) + FmtDouble(showDec, 1) + " t/s"
                    + Reset(plain) + Bg(kColSurface, plain) + Fg(kColMuted, plain) + " │ PRE " + Fg(kColSky, plain)
                    + FmtDouble(snap.prefillTokPerS, 0) + " t/s │ TTFT " + Fg(kColPureWhite, plain) + FmtDouble(snap.lastTtftMs, 0) + "ms");
    const int sparkW = std::clamp(innerW - 11, 10, 64);
    const int decH = (innerH >= 5) ? 2 : 1;
    double pk = 0.0;
    auto wave = RenderBrailleSparkline(snap.histDecodeTps, sparkW, decH, 100.0, kColPureWhite, kColSurface, plain, &pk);
    for (int r = 0; r < decH; ++r) {
        lines.push_back((r == 0 ? (" " + Fg(kColPureWhite, plain) + "DEC " + Fg(kColMuted, plain) + FitDisplayWidth(FmtDouble(pk, 0), 4, false) + " ") : std::string("          ")) + wave[static_cast<size_t>(r)]);
    }
    if (static_cast<int>(lines.size()) < innerH) {
        lines.push_back(" " + Fg(kColMuted, plain) + "SERVED " + Fg(kColPureWhite, plain) + std::to_string(snap.totalRequestsServed)
                        + " │ PREFIX " + (snap.prefixCacheEnabled ? "ON" : "OFF") + " " + std::to_string(snap.prefixCacheHits) + "h");
    }
    return RenderBoxedPanel(width, height, "THROUGHPUT & PREFIX CACHE", "BRAILLE 1Hz", lines, kColBorderStrong, kColPureWhite, kColSurface, plain);
}

std::vector<std::string> RenderCompactMoeBox(const TuiSnapshot& snap, int width, int height, const TuiViewState& state) {
    const bool plain = state.plainMode;
    const int innerW = std::max(12, width - 2);
    const int innerH = std::max(1, height - 2);
    std::vector<std::string> lines;
    if (!snap.isMoe || snap.expertsTotal <= 0) {
        lines.push_back(" " + Fg(kColMuted, plain) + "Dense / Hybrid Model — 100% VRAM Resident");
        return RenderBoxedPanel(width, height, "MOE EXPERT RESIDENCY", "DENSE", lines, kColBorderStrong, kColPureWhite, kColSurface, plain);
    }
    const double vramRatio = std::clamp(static_cast<double>(snap.expertsVram) / static_cast<double>(snap.expertsTotal), 0.0, 1.0);
    const double hitPct = snap.hasVramHitRate ? snap.vramHitRate * 100.0 : (vramRatio * 100.0);
    const char* hexS = plain ? "#" : "⬢";
    const char* hexH = plain ? "." : "⬡";
    lines.push_back(" " + Fg(kColCobalt, plain) + hexS + " " + Fg(kColPureWhite, plain) + Bold(plain) + "VRAM " + FmtDouble(vramRatio * 100.0, 1) + "%"
                    + Reset(plain) + Bg(kColSurface, plain) + Fg(kColMuted, plain) + " · " + Fg(kColPureWhite, plain) + hexS + " Active · "
                    + Fg(kColDim, plain) + hexH + " " + Fg(kColMuted, plain) + "RAM " + FmtDouble((1.0 - vramRatio) * 100.0, 1) + "% │ "
                    + Fg(kColPureWhite, plain) + "HIT " + FmtDouble(hitPct, 1) + "%");
    static constexpr Rgb kDarkHexTones[5] = {{58, 66, 78}, {80, 90, 104}, {108, 118, 134}, {140, 150, 166}, {172, 182, 198}};
    auto hash01 = [](uint32_t i) noexcept -> double {
        uint32_t x = (i + 1u) * 2654435761u;
        x = (x ^ (x >> 13)) * 1274126177u;
        x = x ^ (x >> 16);
        return static_cast<double>(x) / 4294967296.0;
    };
    const int hexRows = std::max(1, innerH - 1);
    const int hexCols = std::clamp((innerW - 4) / 2, 10, 64);
    const bool active = (snap.modelState == "generating" || snap.modelState == "reading");
    const uint32_t seed = static_cast<uint32_t>(state.tick) * 37u + 11u;
    for (int mr = 0; mr < hexRows; ++mr) {
        std::string r = (mr % 2 == 1) ? "  " : " ";
        for (int mc = 0; mc < hexCols; ++mc) {
            const uint32_t idx = static_cast<uint32_t>(mr) * 64u + static_cast<uint32_t>(mc);
            if (hash01(idx) < vramRatio) {
                const bool hot = active && (((idx * 17u + seed) % 19u) == 0u);
                r += Fg(hot ? kColPureWhite : kDarkHexTones[idx % 5u], plain) + (hot ? (plain ? "*" : "⬢") : hexS) + " ";
            } else {
                r += Fg(kColDim, plain) + hexH + " ";
            }
        }
        lines.push_back(std::move(r));
    }
    return RenderBoxedPanel(width, height, "MOE EXPERT RESIDENCY", std::to_string(snap.expertsTotal) + " // LUMINANCE",
                            lines, kColBorderStrong, kColPureWhite, kColSurface, plain);
}

std::vector<std::string> RenderCompactSlotsBox(const TuiSnapshot& snap, int width, int height, const TuiViewState& state) {
    const bool plain = state.plainMode;
    const int innerW = std::max(10, width - 2);
    const int innerH = std::max(1, height - 2);
    std::vector<std::string> lines;
    const int barW = std::clamp(innerW - 50, 6, 14);
    lines.push_back(" " + Fg(kColMuted, plain) + FitDisplayWidth("SLOT", 5, false) + " " + FitDisplayWidth("STATE", 10, false) + " "
                    + FitDisplayWidth("CONTEXT", barW + 11, false) + " " + FitDisplayWidth("RATE", 9, false));
    for (size_t i = 0; i < snap.slots.size() && static_cast<int>(lines.size()) < innerH; ++i) {
        const auto& s = snap.slots[i];
        const double pct = s.contextCapacity > 0 ? std::clamp(100.0 * s.contextUsed / s.contextCapacity, 0.0, 100.0) : 0.0;
        const Rgb col = (s.state == "generating") ? kColPureWhite : ((s.mode == "cached") ? kColSky : kColDim);
        const std::string tag = (s.state == "generating") ? (plain ? "* GEN" : "● GEN") : ((s.mode == "cached") ? (plain ? "= CACHED" : "◐ CACHED") : "IDLE");
        const double rate = (s.state == "generating" && s.liveTokPerS > 0.0) ? s.liveTokPerS : s.lastTokPerS;
        lines.push_back(" " + Fg(col, plain) + Bold(plain) + FitDisplayWidth("#" + std::to_string(s.slot), 5, false) + Reset(plain) + Bg(kColSurface, plain)
                        + " " + Fg(col, plain) + FitDisplayWidth(tag, 10, false) + " "
                        + RenderProgressBar(pct, barW, col, kColBorder, kColSurface, plain) + " "
                        + Fg(col, plain) + FitDisplayWidth(std::to_string(s.contextUsed) + "/" + std::to_string(s.contextCapacity), 10, false) + " "
                        + Fg(col, plain) + FitDisplayWidth(rate > 0.0 ? (FmtDouble(rate, 1) + " t/s") : "-", 9, false));
    }
    return RenderBoxedPanel(width, height, "CONCURRENT SLOTS", "ACTIVE " + std::to_string(snap.activeRequests) + "/" + std::to_string(snap.maxSessions),
                            lines, kColBorderStrong, kColPureWhite, kColSurface, plain);
}

std::string RenderCompactFooterBar(const TuiSnapshot& snap, const TuiViewState& state, int cols) {
    const bool plain = state.plainMode;
    std::string left = " " + Bg(kColPureWhite, plain) + Fg(kColPureBlack, plain) + Bold(plain) + " AILA TUI "
                     + Reset(plain) + Bg(kColObsidianBg, plain) + " "
                     + Fg(kColPureWhite, plain) + "[1-4]" + Fg(kColMuted, plain) + "View "
                     + Fg(kColPureWhite, plain) + "[Space]" + Fg(kColMuted, plain) + (state.paused ? "Resume " : "Pause ")
                     + Fg(kColPureWhite, plain) + "[b]" + Fg(kColMuted, plain) + "Banner ";
    if (snap.isDemo) left += Fg(kColPureWhite, plain) + "[d]" + Fg(kColMuted, plain) + "Scenario ";
    const std::string& note = !state.statusNotice.empty() ? state.statusNotice : snap.errorMessage;
    if (!note.empty()) {
        left = " " + Bg(kColPureWhite, plain) + Fg(kColPureBlack, plain) + Bold(plain) + " AILA "
             + Reset(plain) + Bg(kColObsidianBg, plain) + " " + Fg(kColPureWhite, plain) + Bold(plain) + note;
    } else {
        left += Fg(kColPureWhite, plain) + "[q]" + Fg(kColMuted, plain) + "Quit";
    }
    return PadStyledRow(left, cols, kColObsidianBg, plain);
}

std::string RenderCompactStackedFrame(const TuiSnapshot& snap, const TuiViewState& state, int cols, int rows) {
    const auto header = RenderCompactHeader(snap, state, cols);
    const std::string footer = RenderCompactFooterBar(snap, state, cols);
    const int bodyH = std::max(4, rows - static_cast<int>(header.size()) - 1);
    std::vector<std::string> body;

    if (state.activeTab == TuiTab::Overview) {
        if (cols >= 104) {
            const int topH = std::min(bodyH, std::clamp(bodyH * 28 / 100, 5, 8));
            const int moeH = (snap.isMoe && snap.expertsTotal > 0 && bodyH >= topH + 12) ? std::clamp(bodyH * 28 / 100, 5, 7) : 0;
            const int remH = std::max(0, bodyH - topH - moeH);
            const int slotsH = (remH >= 7)
                ? std::clamp(static_cast<int>(snap.slots.size()) + 3, 4, remH - 3)
                : remH;
            const int logH = std::max(0, remH - slotsH);
            const int leftW = cols / 2;
            const int rightW = cols - leftW - 1;
            body = MergeHorizontalPanels(RenderCompactHardwareBox(snap, leftW, topH, state),
                                         RenderCompactThroughputBox(snap, rightW, topH, state),
                                         1, kColObsidianBg, state.plainMode);
            if (moeH > 0) {
                auto m = RenderCompactMoeBox(snap, cols, moeH, state);
                body.insert(body.end(), m.begin(), m.end());
            }
            if (slotsH >= 3) {
                auto s = RenderCompactSlotsBox(snap, cols, slotsH, state);
                body.insert(body.end(), s.begin(), s.end());
            }
            if (logH >= 3) {
                std::vector<std::string> logLines;
                for (const auto& entry : snap.logs) {
                    if (entry.numericLevel >= state.logFilterMinLevel) logLines.push_back(FormatLogEntryLine(entry, cols - 4, kColSurface, state.plainMode));
                }
                if (static_cast<int>(logLines.size()) > logH - 2) {
                    logLines.erase(logLines.begin(), logLines.end() - (logH - 2));
                }
                auto l = RenderBoxedPanel(cols, logH, "LIVE LOGS", "[3] Fullscreen", logLines, kColBorderStrong, kColPureWhite, kColSurface, state.plainMode);
                body.insert(body.end(), l.begin(), l.end());
            }
        } else {
            const int hwH = (bodyH >= 22) ? 6 : (bodyH >= 13 ? 5 : 4);
            const int tpH = (bodyH >= 23) ? 5 : (bodyH >= 13 ? 4 : 3);
            const int moeH = (snap.isMoe && snap.expertsTotal > 0 && bodyH >= hwH + tpH + 8) ? std::clamp(bodyH - hwH - tpH - 7, 4, 5) : 0;
            const int remH = std::max(0, bodyH - hwH - tpH - moeH);
            const int slotsH = (remH >= 7)
                ? std::clamp(static_cast<int>(snap.slots.size()) + 3, 4, remH - 3)
                : remH;
            const int logH = std::max(0, remH - slotsH);
            for (auto& x : RenderCompactHardwareBox(snap, cols, hwH, state)) body.push_back(std::move(x));
            for (auto& x : RenderCompactThroughputBox(snap, cols, tpH, state)) body.push_back(std::move(x));
            if (moeH > 0) for (auto& x : RenderCompactMoeBox(snap, cols, moeH, state)) body.push_back(std::move(x));
            if (slotsH >= 3) for (auto& x : RenderCompactSlotsBox(snap, cols, slotsH, state)) body.push_back(std::move(x));
            if (logH >= 3) {
                std::vector<std::string> logLines;
                for (const auto& entry : snap.logs) {
                    if (entry.numericLevel >= state.logFilterMinLevel) logLines.push_back(FormatLogEntryLine(entry, cols - 4, kColSurface, state.plainMode));
                }
                if (static_cast<int>(logLines.size()) > logH - 2) logLines.erase(logLines.begin(), logLines.end() - (logH - 2));
                for (auto& x : RenderBoxedPanel(cols, logH, "LIVE LOGS", "[3] Fullscreen", logLines, kColBorderStrong, kColPureWhite, kColSurface, state.plainMode))
                    body.push_back(std::move(x));
            }
        }
    } else if (state.activeTab == TuiTab::Requests) {
        const int nReq = static_cast<int>(snap.recentRequests.size());
        const int sel = (nReq > 0) ? std::clamp(state.requestSelectedIndex, 0, nReq - 1) : 0;
        const int visH = std::max(1, bodyH - 2);
        const int start = (sel >= visH) ? (sel - visH + 1) : 0;
        const int end = std::min(nReq, start + visH);
        std::vector<std::string> lines;
        for (int i = start; i < end; ++i) {
            const auto& r = snap.recentRequests[static_cast<size_t>(i)];
            const bool isSel = (i == sel);
            lines.push_back((isSel ? (Fg(kColPureWhite, state.plainMode) + Bold(state.plainMode) + "> ") : "  ")
                            + Fg(kColPureWhite, state.plainMode) + FitDisplayWidth(r.id, 18, true) + " "
                            + Fg(kColMuted, state.plainMode) + FitDisplayWidth(r.status, 10, false) + " "
                            + Fg(kColPureWhite, state.plainMode) + FmtDouble(r.tokPerS, 1) + " t/s");
        }
        body = RenderBoxedPanel(cols, bodyH, "RECENT REQUESTS", "j/k Nav", lines, kColBorderStrong, kColPureWhite, kColSurface, state.plainMode);
    } else if (state.activeTab == TuiTab::Logs) {
        std::vector<const TuiLogEntry*> filtered;
        for (const auto& entry : snap.logs) {
            if (entry.numericLevel >= state.logFilterMinLevel) filtered.push_back(&entry);
        }
        const int n = static_cast<int>(filtered.size());
        const int visH = std::max(1, bodyH - 2);
        const int maxScroll = std::max(0, n - visH);
        const int scrollUp = state.logFollowTail ? 0 : std::clamp(state.logScrollOffset, 0, maxScroll);
        const int end = std::max(0, n - scrollUp);
        const int start = std::max(0, end - visH);
        std::vector<std::string> lines;
        for (int i = start; i < end; ++i) {
            lines.push_back(FormatLogEntryLine(*filtered[static_cast<size_t>(i)], cols - 4, kColSurface, state.plainMode));
        }
        body = RenderBoxedPanel(cols, bodyH, "SERVER LOG STREAM", state.logFollowTail ? "TAIL" : "HOLD", lines, kColBorderStrong, kColPureWhite, kColSurface, state.plainMode);
    } else {
        const int nCfg = static_cast<int>(snap.config.items.size());
        const int sel = (nCfg > 0) ? std::clamp(state.configSelectedIndex, 0, nCfg - 1) : 0;
        const int visH = std::max(1, bodyH - 2);
        const int start = (sel >= visH) ? (sel - visH + 1) : 0;
        const int end = std::min(nCfg, start + visH);
        std::vector<std::string> lines;
        for (int i = start; i < end; ++i) {
            const auto& item = snap.config.items[static_cast<size_t>(i)];
            const bool isSel = (i == sel);
            lines.push_back((isSel ? (Fg(kColPureWhite, state.plainMode) + Bold(state.plainMode) + "> ") : "  ")
                            + Fg(kColMuted, state.plainMode) + FitDisplayWidth(item.section, 16, false) + " "
                            + Fg(kColPureWhite, state.plainMode) + FitDisplayWidth(item.key, 22, true) + " " + item.activeValue);
        }
        body = RenderBoxedPanel(cols, bodyH, "RUNTIME CONFIGURATION",
                                snap.config.valid ? (snap.isDemo ? "LOADED" : "[+/-]Edit [r]Rst") : "PREVIEW",
                                lines, kColBorderStrong, kColPureWhite, kColSurface, state.plainMode);
    }

    std::string frame;
    frame.reserve(static_cast<size_t>(cols) * static_cast<size_t>(rows) * 4u);
    int linesEmitted = 0;
    for (const auto& ln : header) {
        if (linesEmitted >= rows - 1) break;
        frame.append(ln).push_back('\n');
        ++linesEmitted;
    }
    for (const auto& ln : body) {
        if (linesEmitted >= rows - 1) break;
        frame.append(ln).push_back('\n');
        ++linesEmitted;
    }
    while (linesEmitted < rows - 1) {
        frame.append(PadStyledRow("", cols, kColObsidianBg, state.plainMode)).push_back('\n');
        ++linesEmitted;
    }
    frame.append(footer);
    return frame;
}

// Helper for JSON parsing
std::string JsonToDisplayString(const Json::Value& v) {
    if (v.isNull()) return "null";
    if (v.isBool()) return v.asBool() ? "true" : "false";
    if (v.isString()) return SanitizeTuiText(v.asString());
    if (v.isInt64()) return std::to_string(v.asInt64());
    if (v.isUInt64()) return std::to_string(v.asUInt64());
    if (v.isDouble()) return FmtDouble(v.asDouble(), 2);
    if (v.isObject() || v.isArray()) return "(" + std::to_string(v.size()) + " entries)";
    return {};
}

} // namespace

// ---------------------------------------------------------------------------
// Public UTF-8 & String Width Functions
// ---------------------------------------------------------------------------
std::string StripAnsi(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size();) {
        if (SkipAnsiCsi(s, i)) continue;
        out.push_back(s[i++]);
    }
    return out;
}

int Utf8DisplayWidth(std::string_view s) noexcept {
    int width = 0;
    size_t i = 0;
    while (i < s.size()) {
        if (SkipAnsiCsi(s, i)) continue;
        const uint32_t cp = DecodeUtf8(s, i);
        width += CodepointWidth(cp);
    }
    return width;
}

std::string FitDisplayWidth(std::string_view s, int targetWidth, bool ellipsis) {
    if (targetWidth <= 0) return {};
    int vis = 0;
    std::string res = TruncatePlainWidth(s, targetWidth, ellipsis, &vis);
    if (vis < targetWidth) {
        res.append(static_cast<size_t>(targetWidth - vis), ' ');
    }
    return res;
}

// ---------------------------------------------------------------------------
// JSON Schema Parsers (aligned 1:1 with HttpServer.cpp & ServerLog.cpp)
// ---------------------------------------------------------------------------
bool ParseTelemetryJson(const Json::Value& root, TuiSnapshot& out) {
    if (!root.isObject()) return false;
    out.connected = true;
    out.isDemo = false;
    out.timestampMs = root.get("timestamp_ms", Json::Int64(0)).asInt64();
    out.uptimeS = root.get("uptime_s", Json::Int64(0)).asInt64();

    if (const auto& m = root["model"]; m.isObject()) {
        out.modelId = SanitizeTuiText(m.get("id", out.modelId).asString());
        out.backend = SanitizeTuiText(m.get("backend", out.backend).asString());
        out.kvType = SanitizeTuiText(m.get("kv_type", out.kvType).asString());
        out.contextTokens = m.get("context_tokens", out.contextTokens).asUInt();
        out.maxSessions = m.get("max_sessions", out.maxSessions).asUInt();
        out.dpSize = m.get("dp_size", out.dpSize).asUInt();
        out.ppMode = m.get("pp_mode", false).asBool();
        out.ppStages = m.get("pp_stages", 0u).asUInt();
        out.ppDevices.clear();
        if (const auto& ppd = m["pp_devices"]; ppd.isArray()) {
            for (const auto& item : ppd) {
                if (item.isString()) out.ppDevices.push_back(SanitizeTuiText(item.asString()));
            }
        }
        out.ppStageLayers = SanitizeTuiText(m.get("pp_stage_layers", "").asString());
        out.pdMode = m.get("pd_mode", false).asBool();
        out.prefillWorkers = m.get("prefill_workers", 0u).asUInt();
        out.decodeWorkers = m.get("decode_workers", 0u).asUInt();
        out.healthyPrefillWorkers = m.get("healthy_prefill_workers", 0u).asUInt();
        out.healthyDecodeWorkers = m.get("healthy_decode_workers", 0u).asUInt();
        out.pdRoutedRequests = m.get("pd_routed_requests", Json::UInt64(0)).asUInt64();
        out.pdBypassedRequests = m.get("pd_bypassed_requests", Json::UInt64(0)).asUInt64();
        out.pdFallbackRequests = m.get("pd_fallback_requests", Json::UInt64(0)).asUInt64();
        out.pdLastTransferBytes = m.get("pd_last_transfer_bytes", Json::UInt64(0)).asUInt64();
        out.pdLastTransferMs = m.get("pd_last_transfer_ms", 0.0).asDouble();
        out.maxDecodeBatchSize = m.get("max_decode_batch_size", out.maxDecodeBatchSize).asUInt();
        out.prefillChunkSize = m.get("prefill_chunk_size", out.prefillChunkSize).asUInt();
        out.host = SanitizeTuiText(m.get("host", out.host).asString());
        out.port = static_cast<uint16_t>(m.get("port", Json::UInt(out.port)).asUInt());
        out.endpointLabel = out.host + ":" + std::to_string(out.port);
    }

    if (const auto& st = root["state"]; st.isObject()) {
        out.modelState = SanitizeTuiText(st.get("model_state", "idle").asString());
        out.phase = SanitizeTuiText(st.get("phase", "idle").asString());
        out.activeRequests = st.get("active_requests", Json::UInt64(0)).asUInt64();
        out.queuedRequests = st.get("queued_requests", Json::UInt64(0)).asUInt64();
        out.activeTokensGenerated = st.get("active_tokens_generated", Json::UInt64(0)).asUInt64();
        out.activePromptTokens = st.get("active_prompt_tokens", Json::UInt64(0)).asUInt64();
        out.activeCachedTokens = st.get("active_cached_tokens", Json::UInt64(0)).asUInt64();
        out.activeMaxNewTokens = st.get("active_max_new_tokens", Json::UInt64(0)).asUInt64();
        out.activeProgressPct = st.get("active_progress_pct", 0.0).asDouble();
        out.errorMessage = SanitizeTuiText(st.get("error_message", "").asString());
    }

    if (const auto& sp = root["speed"]; sp.isObject()) {
        out.decodeTokPerS = sp.get("decode_tok_per_s", 0.0).asDouble();
        out.lastDecodeTokPerS = sp.get("last_decode_tok_per_s", 0.0).asDouble();
        out.prefillTokPerS = sp.get("prefill_tok_per_s", 0.0).asDouble();
        out.lastTtftMs = sp.get("last_ttft_ms", 0.0).asDouble();
        out.lastPromptTokens = sp.get("last_prompt_tokens", Json::UInt64(0)).asUInt64();
        out.lastCachedTokens = sp.get("last_cached_tokens", Json::UInt64(0)).asUInt64();
        out.totalRequestsServed = sp.get("total_requests_served", Json::UInt64(0)).asUInt64();
        out.totalTokensGenerated = sp.get("total_tokens_generated", Json::UInt64(0)).asUInt64();
    }

    if (const auto& hw = root["hardware"]; hw.isObject()) {
        out.gpuName = SanitizeTuiText(hw.get("gpu_name", out.gpuName).asString());
        out.hasGpuLoad = hw["gpu_load_pct"].isNumeric();
        out.gpuLoadPct = out.hasGpuLoad ? hw["gpu_load_pct"].asDouble() : 0.0;
        out.vramUsedBytes = hw.get("vram_used_bytes", Json::UInt64(0)).asUInt64();
        out.vramBudgetBytes = hw.get("vram_budget_bytes", Json::UInt64(0)).asUInt64();
        out.vramTotalBytes = hw.get("vram_total_bytes", Json::UInt64(0)).asUInt64();
        out.usmDeviceBytes = hw.get("usm_device_bytes", Json::UInt64(0)).asUInt64();
        out.cpuPct = hw.get("cpu_pct", 0.0).asDouble();
        out.cpuPhysicalCores = hw.get("cpu_physical_cores", 0u).asUInt();
        out.cpuLogicalCores = hw.get("cpu_logical_cores", 0u).asUInt();
        out.cpuConfiguredThreads = hw.get("cpu_configured_threads", 0u).asUInt();
        out.ramUsedBytes = hw.get("ram_used_bytes", Json::UInt64(0)).asUInt64();
        out.ramTotalBytes = hw.get("ram_total_bytes", Json::UInt64(0)).asUInt64();
        out.ramAvailBytes = hw.get("ram_avail_bytes", Json::UInt64(0)).asUInt64();
        out.hasDiskRead = hw["disk_read_mb_s"].isNumeric();
        out.diskReadMbS = out.hasDiskRead ? hw["disk_read_mb_s"].asDouble() : 0.0;
        out.hasDiskWrite = hw["disk_write_mb_s"].isNumeric();
        out.diskWriteMbS = out.hasDiskWrite ? hw["disk_write_mb_s"].asDouble() : 0.0;
        out.gpus.clear();
        if (const auto& ga = hw["gpus"]; ga.isArray()) {
            for (const auto& item : ga) {
                if (!item.isObject()) continue;
                TuiGpuInfo gi;
                gi.index = item.get("index", 0u).asUInt();
                gi.name = SanitizeTuiText(item.get("name", "").asString());
                gi.hasLoad = item["load_pct"].isNumeric();
                gi.loadPct = gi.hasLoad ? item["load_pct"].asDouble() : 0.0;
                gi.vramUsedBytes = item.get("vram_used_bytes", Json::UInt64(0)).asUInt64();
                gi.vramBudgetBytes = item.get("vram_budget_bytes", Json::UInt64(0)).asUInt64();
                gi.vramTotalBytes = item.get("vram_total_bytes", Json::UInt64(0)).asUInt64();
                out.gpus.push_back(std::move(gi));
            }
        }
    }

    if (const auto& eng = root["engine"]; eng.isObject()) {
        out.isMoe = eng.get("is_moe", false).asBool();
        out.expertsVram = eng.get("experts_vram", Json::Int64(0)).asInt64();
        out.expertsRam = eng.get("experts_ram", Json::Int64(0)).asInt64();
        out.expertsTotal = eng.get("experts_total", Json::Int64(0)).asInt64();
        out.expertsRamGib = eng.get("experts_ram_gib", 0.0).asDouble();
        out.hasVramHitRate = eng["vram_hit_rate"].isNumeric();
        out.vramHitRate = out.hasVramHitRate ? eng["vram_hit_rate"].asDouble() : 0.0;
        out.pleHostRam = eng.get("ple_host_ram", false).asBool();
        out.pleRamGib = eng.get("ple_ram_gib", 0.0).asDouble();
        out.mtpEnabled = eng.get("mtp_enabled", false).asBool();
        out.mtpWidth = eng.get("mtp_width", 0u).asUInt();
        out.mtpDraftSlots = eng.get("mtp_draft_slots", 0u).asUInt();
        if (eng.get("dflash2_enabled", false).asBool()) {
            const int dfBlock = eng.get("dflash2_block_size", 0).asInt();
            out.speculativeLabel = dfBlock > 0 ? ("DFlash 2 B=" + std::to_string(dfBlock)) : "DFlash 2";
        }
        out.hasMtpAcceptRate = eng["mtp_accept_rate"].isNumeric();
        out.mtpAcceptRate = out.hasMtpAcceptRate ? eng["mtp_accept_rate"].asDouble() : 0.0;
        out.hasMtpAvgWindow = eng["mtp_avg_window"].isNumeric();
        out.mtpAvgWindow = out.hasMtpAvgWindow ? eng["mtp_avg_window"].asDouble() : 0.0;
        out.layers = eng.get("layers", 0).asInt();
        out.linearLayers = eng.get("linear_layers", 0).asInt();
        out.prefixCacheEnabled = eng.get("prefix_cache_enabled", true).asBool();
        out.prefixCacheHits = eng.get("prefix_cache_hits", Json::UInt64(0)).asUInt64();
        out.prefixCacheReusedTokens = eng.get("prefix_cache_reused_tokens", Json::UInt64(0)).asUInt64();
        out.prefixCacheIdleSessions = eng.get("prefix_cache_idle_sessions", Json::UInt64(0)).asUInt64();
        out.contextUsedTokens = eng.get("context_used_tokens", Json::UInt64(0)).asUInt64();
        out.contextCapacityTokens = eng.get("context_capacity_tokens", Json::UInt64(0)).asUInt64();
    }

    auto readDoubleArr = [](const Json::Value& arr, std::vector<double>& dst) {
        dst.clear();
        if (!arr.isArray()) return;
        dst.reserve(arr.size());
        for (const auto& v : arr) {
            dst.push_back(v.isNumeric() ? v.asDouble() : 0.0);
        }
    };
    if (const auto& hist = root["history"]; hist.isObject()) {
        readDoubleArr(hist["decode_tps"], out.histDecodeTps);
        readDoubleArr(hist["prefill_tps"], out.histPrefillTps);
        readDoubleArr(hist["gpu_load_pct"], out.histGpuLoadPct);
        readDoubleArr(hist["vram_used_gb"], out.histVramUsedGb);
        readDoubleArr(hist["cpu_pct"], out.histCpuPct);
        readDoubleArr(hist["ram_used_gb"], out.histRamUsedGb);
    }

    out.workers.clear();
    if (const auto& workers = root["workers"]; workers.isArray()) {
        for (const auto& w : workers) {
            if (!w.isObject()) continue;
            TuiWorkerInfo wi;
            wi.index = w.get("index", 0u).asUInt();
            wi.role = SanitizeTuiText(w.get("role", "unified").asString());
            wi.deviceSelector = SanitizeTuiText(w.get("device_selector", "").asString());
            wi.status = SanitizeTuiText(w.get("status", "unknown").asString());
            wi.activeRequests = w.get("active_requests", Json::UInt64(0)).asUInt64();
            wi.maxSessions = w.get("max_sessions", 0u).asUInt();
            wi.cachedSessions = w.get("cached_sessions", Json::UInt64(0)).asUInt64();
            wi.prefixHits = w.get("prefix_hits", Json::UInt64(0)).asUInt64();
            wi.totalServed = w.get("total_served", Json::UInt64(0)).asUInt64();
            wi.totalFailed = w.get("total_failed", Json::UInt64(0)).asUInt64();
            wi.liveDecodeTokPerS = w.get("live_decode_tok_per_s", 0.0).asDouble();
            wi.usmDeviceBytes = w.get("usm_device_bytes", Json::UInt64(0)).asUInt64();
            out.workers.push_back(std::move(wi));
        }
    }

    out.slots.clear();
    if (const auto& slots = root["slots"]; slots.isArray()) {
        for (const auto& s : slots) {
            if (!s.isObject()) continue;
            TuiSlotInfo info;
            info.slot = s.get("slot", 0u).asUInt();
            if (s.isMember("worker_index") && s["worker_index"].isNumeric()) {
                info.workerIndex = s["worker_index"].asInt();
            }
            info.state = SanitizeTuiText(s.get("state", "idle").asString());
            info.requestId = SanitizeTuiText(s.get("request_id", "").asString());
            info.mode = SanitizeTuiText(s.get("mode", "idle").asString());
            info.liveTokPerS = s.get("live_tok_per_s", 0.0).asDouble();
            info.lastTokPerS = s.get("last_tok_per_s", 0.0).asDouble();
            info.outputTokens = s.get("output_tokens", Json::UInt64(0)).asUInt64();
            info.maxNewTokens = s.get("max_new_tokens", Json::UInt64(0)).asUInt64();
            info.promptTokens = s.get("prompt_tokens", Json::UInt64(0)).asUInt64();
            info.cachedTokens = s.get("cached_tokens", Json::UInt64(0)).asUInt64();
            info.contextUsed = s.get("context_used", Json::UInt64(0)).asUInt64();
            info.contextCapacity = s.get("context_capacity", Json::UInt64(0)).asUInt64();
            info.cacheHitPct = s.get("cache_hit_pct", 0.0).asDouble();
            info.prefillTokPerS = s.get("prefill_tok_per_s", 0.0).asDouble();
            info.ttftMs = s.get("ttft_ms", 0.0).asDouble();
            info.elapsedMs = s.get("elapsed_ms", Json::Int64(0)).asInt64();
            out.slots.push_back(std::move(info));
        }
    }

    out.recentRequests.clear();
    if (const auto& recs = root["recent_requests"]; recs.isArray()) {
        for (const auto& r : recs) {
            if (!r.isObject()) continue;
            TuiRequestRecord rec;
            rec.id = SanitizeTuiText(r.get("id", "").asString());
            rec.status = SanitizeTuiText(r.get("status", "").asString());
            rec.finishReason = SanitizeTuiText(r.get("finish_reason", "").asString());
            rec.error = SanitizeTuiText(r.get("error", "").asString());
            rec.promptTokens = r.get("prompt_tokens", Json::UInt64(0)).asUInt64();
            rec.cachedPromptTokens = r.get("cached_prompt_tokens", Json::UInt64(0)).asUInt64();
            rec.generatedTokens = r.get("generated_tokens", Json::UInt64(0)).asUInt64();
            rec.ttftMs = r.get("ttft_ms", 0.0).asDouble();
            rec.durationMs = r.get("duration_ms", 0.0).asDouble();
            rec.prefillTokPerS = r.get("prefill_tok_per_s", 0.0).asDouble();
            rec.tokPerS = r.get("tok_per_s", 0.0).asDouble();
            rec.streamed = r.get("streamed", false).asBool();
            rec.unclosedThinking = r.get("unclosed_thinking", false).asBool();
            rec.stopByToken = r.get("stop_by_token", false).asBool();
            rec.stopTokenId = r.get("stop_token_id", -1).asInt();
            out.recentRequests.push_back(std::move(rec));
        }
    }
    return true;
}

bool ParseLogsJson(const Json::Value& root, std::vector<TuiLogEntry>& out, uint64_t* latestSeqOut) {
    if (!root.isObject() || !root["entries"].isArray()) return false;
    out.clear();
    if (latestSeqOut) *latestSeqOut = root.get("latest_seq", Json::UInt64(0)).asUInt64();
    for (const auto& e : root["entries"]) {
        if (!e.isObject()) continue;
        TuiLogEntry entry;
        entry.seq = e.get("seq", Json::UInt64(0)).asUInt64();
        entry.timestamp = SanitizeTuiText(e.get("timestamp", "").asString());
        entry.level = SanitizeTuiText(e.get("level", "info").asString());
        entry.source = SanitizeTuiText(e.get("source", "").asString());
        entry.message = SanitizeTuiText(e.get("message", "").asString());
        entry.numericLevel = e.get("numeric_level", 1).asInt();
        out.push_back(std::move(entry));
    }
    return true;
}

bool ParseConfigJson(const Json::Value& root, TuiConfigSnapshot& out) {
    if (!root.isObject()) return false;
    out.valid = true;
    out.restartPending = root.get("restart_pending", false).asBool();
    out.initializing = root.get("initializing", false).asBool();
    out.configPath = SanitizeTuiText(root.get("config_path", "").asString());
    out.items.clear();

    const auto& active = root["active"];
    const auto& saved = root["saved"];
    auto collectSection = [&](const char* sectionName) {
        if (!active.isObject() || !active[sectionName].isObject()) return;
        const auto& aSec = active[sectionName];
        const Json::Value emptyObj(Json::objectValue);
        const auto& sSec = (saved.isObject() && saved[sectionName].isObject()) ? saved[sectionName] : emptyObj;
        for (const auto& key : aSec.getMemberNames()) {
            TuiConfigItem item;
            item.section = sectionName;
            item.key = SanitizeTuiText(key);
            item.activeValue = JsonToDisplayString(aSec[key]);
            item.savedValue = sSec.isObject() && sSec.isMember(key) ? JsonToDisplayString(sSec[key]) : item.activeValue;
            item.differs = (item.activeValue != item.savedValue);
            out.items.push_back(std::move(item));
        }
    };
    collectSection("immediate");
    collectSection("restart_required");
    return true;
}

// ---------------------------------------------------------------------------
// Realistic Demo Telemetry Generator (for offline TUI tuning)
// ---------------------------------------------------------------------------
TuiSnapshot GenerateDemoSnapshot(uint64_t tick, TuiDemoScenario scenario) {
    TuiSnapshot s;
    s.connected = true;
    s.isDemo = true;
    s.endpointLabel = "127.0.0.1:8080";
    s.timestampMs = 1765280000000LL + static_cast<int64_t>(tick) * 250;
    s.uptimeS = 8078 + static_cast<int64_t>(tick / 4);

    s.modelId = "Qwen4-35B-A3B-BNB-NF4";
    s.backend = "qwen4exp_nf4";
    s.kvType = "bf16";
    s.contextTokens = 8192;
    s.maxSessions = 4;
    s.maxDecodeBatchSize = 1;
    s.prefillChunkSize = 8192;
    s.host = "127.0.0.1";
    s.port = 8080;

    s.gpuName = "Intel(R) Arc(TM) A770 Graphics";
    s.hasGpuLoad = true;
    s.vramTotalBytes = 16ULL * 1024ULL * 1024ULL * 1024ULL;
    s.vramBudgetBytes = 15489ULL * 1024ULL * 1024ULL;
    s.usmDeviceBytes = 13680ULL * 1024ULL * 1024ULL;
    s.vramUsedBytes = 14192ULL * 1024ULL * 1024ULL;
    s.cpuPhysicalCores = 18;
    s.cpuLogicalCores = 36;
    s.cpuConfiguredThreads = 8;
    s.ramTotalBytes = 64ULL * 1024ULL * 1024ULL * 1024ULL;
    s.ramUsedBytes = 19ULL * 1024ULL * 1024ULL * 1024ULL;
    s.ramAvailBytes = s.ramTotalBytes - s.ramUsedBytes;
    s.hasDiskRead = true;
    s.hasDiskWrite = true;
    s.diskReadMbS = 0.0;
    s.diskWriteMbS = 0.4;

    s.isMoe = true;
    s.expertsVram = 7224;
    s.expertsRam = 3016;
    s.expertsTotal = 10240;
    s.expertsRamGib = 4.58;
    s.hasVramHitRate = true;
    s.vramHitRate = 0.986;
    s.pleHostRam = false;
    s.pleRamGib = 0.0;
    s.speculativeLabel = "DFlash 2 Q2/nf4 (B=8, EAL=4.81)";
    s.layers = 40;
    s.linearLayers = 30;
    s.prefixCacheEnabled = true;
    s.prefixCacheHits = 42;
    s.prefixCacheReusedTokens = 89420;
    s.prefixCacheIdleSessions = 1;
    s.contextUsedTokens = 2176;
    s.contextCapacityTokens = 8192;

    const double wave = std::sin(static_cast<double>(tick) * 0.28);
    const double wave2 = std::cos(static_cast<double>(tick) * 0.19);

    s.totalRequestsServed = 128 + tick / 20;
    s.totalTokensGenerated = 48320 + tick * 6;
    s.lastTtftMs = 42.6;
    s.lastPromptTokens = 2048;
    s.lastCachedTokens = 1920;

    if (scenario == TuiDemoScenario::Generating) {
        s.modelState = "generating";
        s.phase = "generating";
        s.activeRequests = 1;
        s.decodeTokPerS = 122.4 + 4.8 * wave;
        s.lastDecodeTokPerS = s.decodeTokPerS;
        s.prefillTokPerS = 1842.0;
        s.gpuLoadPct = 96.0 + 3.0 * wave;
        s.cpuPct = 24.5 + 4.0 * wave2;
        s.activeTokensGenerated = 180 + (tick * 3) % 320;
        s.activePromptTokens = 2048;
        s.activeCachedTokens = 1920;
        s.activeMaxNewTokens = 512;
        s.activeProgressPct = static_cast<double>(s.activeTokensGenerated) * 100.0 / 512.0;
    } else if (scenario == TuiDemoScenario::Prefilling) {
        s.modelState = "reading";
        s.phase = "prefilling";
        s.activeRequests = 1;
        s.decodeTokPerS = 0.0;
        s.lastDecodeTokPerS = 124.2;
        s.prefillTokPerS = 2095.0 + 60.0 * wave;
        s.gpuLoadPct = 99.0;
        s.cpuPct = 36.0 + 5.0 * wave;
        s.diskReadMbS = 18.4;
        s.activePromptTokens = 8192;
        s.activeCachedTokens = 0;
        s.activeMaxNewTokens = 1024;
    } else if (scenario == TuiDemoScenario::Idle) {
        s.modelState = "idle";
        s.phase = "idle";
        s.activeRequests = 0;
        s.decodeTokPerS = 0.0;
        s.lastDecodeTokPerS = 126.9;
        s.prefillTokPerS = 1839.7;
        s.gpuLoadPct = 1.8 + 0.8 * wave;
        s.cpuPct = 3.2;
        s.vramUsedBytes = 13680ULL * 1024ULL * 1024ULL;
    } else {
        s.modelState = "error";
        s.phase = "error";
        s.activeRequests = 0;
        s.decodeTokPerS = 0.0;
        s.lastDecodeTokPerS = 95.6;
        s.prefillTokPerS = 1738.9;
        s.gpuLoadPct = 0.0;
        s.cpuPct = 12.0;
        s.vramUsedBytes = 15210ULL * 1024ULL * 1024ULL;
        s.errorMessage = "VRAM headroom below reserve (1790 MB); adaptive swap throttled";
    }

    // 60-point synthetic telemetry history
    for (int i = 0; i < 60; ++i) {
        const double t = static_cast<double>(i + static_cast<int>(tick));
        double d = 112.0 + 14.0 * std::sin(t * 0.22) + 5.0 * std::cos(t * 0.45);
        double p = 1750.0 + 280.0 * std::sin(t * 0.14);
        if (i > 48 && scenario == TuiDemoScenario::Idle) d = 0.0;
        if (i > 52 && scenario == TuiDemoScenario::Prefilling) {
            d = 0.0;
            p = 2120.0 + 40.0 * std::sin(t);
        }
        if (i > 50 && scenario == TuiDemoScenario::Alert) d = 18.0;
        s.histDecodeTps.push_back(std::max(0.0, d));
        s.histPrefillTps.push_back(std::max(0.0, p));
    }

    // 4 Slots
    {
        TuiSlotInfo s1;
        s1.slot = 1;
        if (scenario == TuiDemoScenario::Generating) {
            s1.state = "generating";
            s1.mode = "chat";
            s1.requestId = "chatcmpl-9c81a2-1";
            s1.outputTokens = s.activeTokensGenerated;
            s1.maxNewTokens = 512;
            s1.promptTokens = 2048;
            s1.cachedTokens = 1920;
            s1.contextUsed = s1.promptTokens + s1.outputTokens;
            s1.contextCapacity = s.contextTokens;
            s1.cacheHitPct = 93.8;
            s1.liveTokPerS = s.decodeTokPerS;
            s1.ttftMs = 42.6;
            s1.elapsedMs = 1480 + static_cast<int64_t>((tick % 20) * 250);
        } else if (scenario == TuiDemoScenario::Prefilling) {
            s1.state = "reading";
            s1.mode = "chat";
            s1.requestId = "chatcmpl-9c81a2-2";
            s1.promptTokens = 8192;
            s1.contextUsed = 4096 + static_cast<uint64_t>((tick % 8) * 512);
            s1.contextCapacity = s.contextTokens;
            s1.prefillTokPerS = s.prefillTokPerS;
            s1.elapsedMs = 1850;
        } else {
            s1.state = "idle";
            s1.mode = "cached";
            s1.contextUsed = 2048;
            s1.contextCapacity = s.contextTokens;
            s1.cacheHitPct = 100.0;
            s1.lastTokPerS = s.lastDecodeTokPerS;
        }
        s.slots.push_back(std::move(s1));

        TuiSlotInfo s2;
        s2.slot = 2;
        s2.state = "idle";
        s2.mode = "cached";
        s2.contextUsed = 1280;
        s2.contextCapacity = s.contextTokens;
        s2.cacheHitPct = 100.0;
        s2.lastTokPerS = 120.7;
        s.slots.push_back(std::move(s2));

        for (uint32_t k = 3; k <= 4; ++k) {
            TuiSlotInfo sk;
            sk.slot = k;
            sk.state = "idle";
            sk.mode = "idle";
            sk.contextCapacity = s.contextTokens;
            s.slots.push_back(std::move(sk));
        }
    }

    // Recent requests
    s.recentRequests = {
        {"chatcmpl-9c81a2-128", "completed", "stop", "", 2048, 1920, 384, 42.6, 3092.4, 1842.0, 126.9, true, false, true, 248046},
        {"chatcmpl-9c81a2-127", "completed", "stop", "", 512, 480, 256, 38.1, 2110.2, 1690.5, 123.5, true, false, true, 248046},
        {"chatcmpl-9c81a2-126", "completed", "length", "", 4096, 0, 512, 2226.5, 7316.5, 1839.7, 100.6, true, true, false, -1},
        {"chatcmpl-9c81a2-125", "completed", "stop", "", 128, 0, 96, 74.2, 1078.4, 1712.0, 95.6, false, false, true, 248046},
        {"chatcmpl-9c81a2-124", "cancelled", "cancelled", "Client disconnected during SSE drain", 1024, 512, 44, 58.0, 492.0, 1788.0, 118.2, true, false, false, -1},
    };

    // Logs
    s.logs = {
        {101, "2026-12-09 19:56:01.112", "info", "worker:llm", "[Qwen4Exp] Memory Admission: Total=15933MB Static=1922MB Experts=7224/3016", 1},
        {102, "2026-12-09 19:56:01.405", "info", "worker:llm", "[DFlash2] Drafter ready (Q2/nf4, codebooks_host=1, vram=151.4MB)", 1},
        {103, "2026-12-09 19:56:02.018", "info", "http", "Listening on http://127.0.0.1:8080 (WebUI + OpenAI API)", 1},
        {104, "2026-12-09 19:56:14.720", "info", "http", "finished id=chatcmpl-9c81a2-127 completed gen=256 (123.5 t/s)", 1},
        {105, "2026-12-09 19:56:18.334", "warning", "http", "finished id=chatcmpl-9c81a2-124 cancelled disconnect gen=44", 2},
        {106, "2026-12-09 19:56:22.901", "info", "worker:llm", "[DFlash2] step=48 EAL=4.81 decode=126.9 tok/s (Split-K K=16)", 1},
        {107, "2026-12-09 19:56:23.118", "info", "kv-cache", "prefix reused 1920/2048 prompt tokens (hit=93.8%)", 1},
        {108, "2026-12-09 19:56:24.002", "debug", "l0-usm", "device pool headroom 2144 MB free (0 eviction stalls)", 0},
        {109, "2026-12-09 19:56:25.440", "info", "worker:llm", "[DFlash2] step=56 EAL=4.89 decode=127.4 tok/s", 1},
        {110, "2026-12-09 19:56:26.810", "warning", "moe", "hot cluster pinned +12 experts in fast VRAM resident tier", 2},
        {111, "2026-12-09 19:56:27.950", "info", "worker:llm", "[DFlash2] step=64 EAL=4.84 decode=125.8 tok/s", 1},
    };
    if (scenario == TuiDemoScenario::Alert) {
        s.logs.push_back({112, "2026-12-09 19:56:25.004", "error", "telemetry", s.errorMessage, 3});
    }

    // Config preview items
    s.config.valid = true;
    s.config.configPath = "aila-server.json";
    s.config.items = {
        {"immediate", "model_id", s.modelId, s.modelId, false},
        {"immediate", "log_level", "info", "info", false},
        {"immediate", "default_temperature", "0.60", "0.60", false},
        {"immediate", "max_new_tokens", "0 (auto)", "0 (auto)", false},
        {"immediate", "stream_stall_ms", "30000", "30000", false},
        {"restart_required", "backend", s.backend, s.backend, false},
        {"restart_required", "kv_type", s.kvType, s.kvType, false},
        {"restart_required", "context", "8192", "8192", false},
        {"restart_required", "prefill_chunk_size", "8192", "8192", false},
        {"restart_required", "sessions", "4", "4", false},
        {"restart_required", "reuse_sessions", "true", "true", false},
        {"restart_required", "mtp", "off (dflash2)", "auto", true},
    };
    return s;
}

// ---------------------------------------------------------------------------
// Full Frame Composer
// ---------------------------------------------------------------------------
std::string RenderTuiFrame(const TuiSnapshot& snap, const TuiViewState& state, int cols, int rows) {
    cols = std::max(40, cols);
    rows = std::max(16, rows);
    const bool useGlobalDiagonal = (!state.compactBanner && cols >= 114 && rows >= 26);
    if (useGlobalDiagonal) {
        return RenderDiagonalBipolarFrame(snap, state, cols, rows);
    }
    return RenderCompactStackedFrame(snap, state, cols, rows);
}

// ---------------------------------------------------------------------------
// Input Handling & Interactive Terminal Loop
// ---------------------------------------------------------------------------
enum SpecialKeys {
    kKeyUp = 1001,
    kKeyDown = 1002,
    kKeyPageUp = 1003,
    kKeyPageDown = 1004,
};

bool HandleTuiKey(int keyCode, TuiViewState& state, TuiSnapshot* demoTarget) {
    if (keyCode != 'r' && keyCode != 'R') {
        state.confirmRestartPending = false;
    }
    switch (keyCode) {
    case 'q':
    case 'Q':
    case 3:  // Ctrl-C
    case 27: // Esc
        return false;
    case '1':
        state.activeTab = TuiTab::Overview;
        state.confirmRestartPending = false;
        state.statusNotice.clear();
        return true;
    case '2':
        state.activeTab = TuiTab::Requests;
        state.confirmRestartPending = false;
        state.statusNotice.clear();
        return true;
    case '3':
        state.activeTab = TuiTab::Logs;
        state.confirmRestartPending = false;
        state.statusNotice.clear();
        return true;
    case '4':
        state.activeTab = TuiTab::Config;
        state.confirmRestartPending = false;
        state.statusNotice.clear();
        return true;
    case ' ':
    case 'p':
    case 'P':
        state.paused = !state.paused;
        state.statusNotice = state.paused ? "Telemetry paused" : "Telemetry resumed";
        return true;
    case 'b':
    case 'B':
        state.compactBanner = !state.compactBanner;
        state.statusNotice = state.compactBanner ? "Compact banner" : "Prism banner";
        return true;
    case 's':
    case 'S': {
        const int next = (static_cast<int>(state.seamMode) + 1) % 3;
        state.seamMode = static_cast<TuiSeamMode>(next);
        static constexpr const char* kSeamNames[3] = {
            "Seam: Block (\xe2\x96\x9f zero-gap)",
            "Seam: Smooth (\xee\x82\xba Powerline)",
            "Seam: Triangle (\xe2\x97\xa2)",
        };
        state.statusNotice = kSeamNames[next];
        return true;
    }
    case 'd':
    case 'D': {
        const int next = (static_cast<int>(state.demoScenario) + 1) % 4;
        state.demoScenario = static_cast<TuiDemoScenario>(next);
        static constexpr const char* kNames[4] = {"Generating (DFlash2)", "Prefilling (8K)", "Idle (Cached)", "VRAM Alert"};
        state.statusNotice = std::string("Scenario: ") + kNames[next];
        if (demoTarget) {
            *demoTarget = GenerateDemoSnapshot(state.tick, state.demoScenario);
        }
        return true;
    }
    case 'f':
    case 'F':
        state.logFilterMinLevel = (state.logFilterMinLevel + 1) % 4;
        return true;
    case 'a':
    case 'A':
        state.logFollowTail = !state.logFollowTail;
        if (state.logFollowTail) state.logScrollOffset = 0;
        return true;
    case 'k':
    case 'K':
    case kKeyUp:
        if (state.activeTab == TuiTab::Requests) {
            state.requestSelectedIndex = std::max(0, state.requestSelectedIndex - 1);
        } else if (state.activeTab == TuiTab::Logs) {
            state.logFollowTail = false;
            ++state.logScrollOffset;
            if (demoTarget) state.logScrollOffset = std::min(state.logScrollOffset, static_cast<int>(demoTarget->logs.size()));
        } else if (state.activeTab == TuiTab::Config) {
            state.configSelectedIndex = std::max(0, state.configSelectedIndex - 1);
        }
        return true;
    case 'j':
    case 'J':
    case kKeyDown:
        if (state.activeTab == TuiTab::Requests) {
            ++state.requestSelectedIndex;
            if (demoTarget && !demoTarget->recentRequests.empty()) {
                state.requestSelectedIndex = std::min(state.requestSelectedIndex, static_cast<int>(demoTarget->recentRequests.size()) - 1);
            }
        } else if (state.activeTab == TuiTab::Logs) {
            state.logScrollOffset = std::max(0, state.logScrollOffset - 1);
            if (state.logScrollOffset == 0) state.logFollowTail = true;
        } else if (state.activeTab == TuiTab::Config) {
            ++state.configSelectedIndex;
            if (demoTarget && !demoTarget->config.items.empty()) {
                state.configSelectedIndex = std::min(state.configSelectedIndex, static_cast<int>(demoTarget->config.items.size()) - 1);
            }
        }
        return true;
    case kKeyPageUp:
        if (state.activeTab == TuiTab::Logs) {
            state.logFollowTail = false;
            state.logScrollOffset += 10;
            if (demoTarget) state.logScrollOffset = std::min(state.logScrollOffset, static_cast<int>(demoTarget->logs.size()));
        }
        return true;
    case kKeyPageDown:
        if (state.activeTab == TuiTab::Logs) {
            state.logScrollOffset = std::max(0, state.logScrollOffset - 10);
            if (state.logScrollOffset == 0) state.logFollowTail = true;
        }
        return true;
    default:
        return true;
    }
}

namespace {

#ifdef _WIN32
std::atomic<bool> gWinCtrlStop{false};
BOOL WINAPI OnWinTuiCtrl(DWORD event) {
    if (event == CTRL_C_EVENT || event == CTRL_BREAK_EVENT || event == CTRL_CLOSE_EVENT ||
        event == CTRL_SHUTDOWN_EVENT) {
        gWinCtrlStop.store(true);
        return TRUE;
    }
    return FALSE;
}
struct ScopedWinCtrlGuard {
    explicit ScopedWinCtrlGuard(bool enable) : active_(enable) {
        if (active_) {
            gWinCtrlStop.store(false);
            SetConsoleCtrlHandler(OnWinTuiCtrl, TRUE);
        }
    }
    ~ScopedWinCtrlGuard() {
        if (active_) SetConsoleCtrlHandler(OnWinTuiCtrl, FALSE);
    }
    bool active_ = false;
};
#else
volatile std::sig_atomic_t gSigStop = 0;
void OnTuiSig(int) { gSigStop = 1; }
#endif

class ScopedTerminalSession {
public:
    explicit ScopedTerminalSession(bool interactive) : interactive_(interactive) {
        if (!interactive_) return;
#ifdef _WIN32
        hOut_ = GetStdHandle(STD_OUTPUT_HANDLE);
        if (hOut_ != INVALID_HANDLE_VALUE && GetConsoleMode(hOut_, &origOutMode_)) {
            hasOrigOutMode_ = true;
            SetConsoleMode(hOut_, origOutMode_ | ENABLE_VIRTUAL_TERMINAL_PROCESSING | DISABLE_NEWLINE_AUTO_RETURN);
            origOutCp_ = GetConsoleOutputCP();
            SetConsoleOutputCP(CP_UTF8);
        }
        std::fwrite("\x1b[?1049h\x1b[?25l\x1b[2J", 1, 16, stdout);
        std::fflush(stdout);
#else
        if (::isatty(STDIN_FILENO)) {
            if (::tcgetattr(STDIN_FILENO, &origTerm_) == 0) {
                hasOrigTerm_ = true;
                termios raw = origTerm_;
                raw.c_lflag &= static_cast<tcflag_t>(~(ICANON | ECHO));
                raw.c_cc[VMIN] = 0;
                raw.c_cc[VTIME] = 0;
                ::tcsetattr(STDIN_FILENO, TCSANOW, &raw);
            }
        }
        std::fwrite("\x1b[?1049h\x1b[?25l\x1b[2J", 1, 16, stdout);
        std::fflush(stdout);
#endif
    }

    ~ScopedTerminalSession() {
        if (!interactive_) return;
        std::fwrite("\x1b[0m\x1b[?25h\x1b[?1049l", 1, 18, stdout);
        std::fflush(stdout);
#ifdef _WIN32
        if (hasOrigOutMode_) SetConsoleMode(hOut_, origOutMode_);
        if (origOutCp_ != 0) SetConsoleOutputCP(origOutCp_);
#else
        if (hasOrigTerm_) ::tcsetattr(STDIN_FILENO, TCSANOW, &origTerm_);
#endif
    }

    std::pair<int, int> TerminalSize() const {
#ifdef _WIN32
        CONSOLE_SCREEN_BUFFER_INFO csbi{};
        if (hOut_ != INVALID_HANDLE_VALUE && GetConsoleScreenBufferInfo(hOut_, &csbi)) {
            const int w = csbi.srWindow.Right - csbi.srWindow.Left + 1;
            const int h = csbi.srWindow.Bottom - csbi.srWindow.Top + 1;
            if (w > 0 && h > 0) return {w, h};
        }
        return {120, 36};
#else
        winsize ws{};
        if (::ioctl(STDOUT_FILENO, TIOCGWINSZ, &ws) == 0 && ws.ws_col > 0 && ws.ws_row > 0) {
            return {static_cast<int>(ws.ws_col), static_cast<int>(ws.ws_row)};
        }
        return {120, 36};
#endif
    }

    // Returns -1 when no key is ready within timeoutMs.
    int ReadKey(int timeoutMs) const {
#ifdef _WIN32
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeoutMs);
        while (std::chrono::steady_clock::now() < deadline) {
            if (_kbhit()) {
                int ch = _getch();
                if (ch == 0 || ch == 224) {
                    int ext = _getch();
                    if (ext == 72) return kKeyUp;
                    if (ext == 80) return kKeyDown;
                    if (ext == 73) return kKeyPageUp;
                    if (ext == 81) return kKeyPageDown;
                    return -1;
                }
                return ch;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(15));
        }
        return -1;
#else
        if (stdinEof_) {
            std::this_thread::sleep_for(std::chrono::milliseconds(std::min(timeoutMs, 50)));
            return -1;
        }
        pollfd pfd{STDIN_FILENO, POLLIN, 0};
        const int prc = ::poll(&pfd, 1, timeoutMs);
        if (prc <= 0) return -1;
        if ((pfd.revents & (POLLERR | POLLNVAL)) != 0 ||
            ((pfd.revents & POLLHUP) != 0 && (pfd.revents & POLLIN) == 0)) {
            stdinEof_ = true;
            std::this_thread::sleep_for(std::chrono::milliseconds(std::min(timeoutMs, 50)));
            return -1;
        }
        unsigned char c = 0;
        const ssize_t nread = ::read(STDIN_FILENO, &c, 1);
        if (nread == 0) {
            stdinEof_ = true;
            std::this_thread::sleep_for(std::chrono::milliseconds(std::min(timeoutMs, 50)));
            return -1;
        }
        if (nread < 0) return -1;
        if (c == 0x1b) {
            pollfd p2{STDIN_FILENO, POLLIN, 0};
            if (::poll(&p2, 1, 15) <= 0) return 27; // bare Esc
            unsigned char seq[4]{};
            const ssize_t nr = ::read(STDIN_FILENO, seq, sizeof(seq));
            if (nr >= 2 && seq[0] == '[') {
                if (seq[1] == 'A') return kKeyUp;
                if (seq[1] == 'B') return kKeyDown;
                if (seq[1] == '5' && nr >= 3 && seq[2] == '~') return kKeyPageUp;
                if (seq[1] == '6' && nr >= 3 && seq[2] == '~') return kKeyPageDown;
            }
            return -1;
        }
        return static_cast<int>(c);
#endif
    }

private:
    bool interactive_ = false;
#ifdef _WIN32
    HANDLE hOut_ = INVALID_HANDLE_VALUE;
    DWORD origOutMode_ = 0;
    UINT origOutCp_ = 0;
    bool hasOrigOutMode_ = false;
#else
    termios origTerm_{};
    bool hasOrigTerm_ = false;
    mutable bool stdinEof_ = false;
#endif
};

} // namespace

namespace {

bool TryBuildConfigEditPatch(const TuiConfigItem& item, int dir, Json::Value& patchOut, std::string& hintOut) {
    if (item.section != "immediate") {
        hintOut = "Restart-required setting: edit WebUI or JSON config";
        return false;
    }
    patchOut = Json::Value(Json::objectValue);
    Json::Value imm(Json::objectValue);
    if (item.key == "log_level") {
        static constexpr const char* kLevels[5] = {"verbose", "debug", "info", "warning", "error"};
        int idx = 2;
        for (int i = 0; i < 5; ++i) {
            if (item.activeValue == kLevels[i]) { idx = i; break; }
        }
        const int nextIdx = (idx + (dir >= 0 ? 1 : 4)) % 5;
        imm["log_level"] = kLevels[nextIdx];
        patchOut["immediate"] = imm;
        return true;
    }
    if (item.key == "default_temperature") {
        const double cur = std::strtod(item.activeValue.c_str(), nullptr);
        const double next = std::clamp(std::round((cur + (dir >= 0 ? 0.05 : -0.05)) * 100.0) / 100.0, 0.0, 2.0);
        imm["default_temperature"] = next;
        patchOut["immediate"] = imm;
        return true;
    }
    if (item.key == "max_new_tokens") {
        static constexpr uint32_t kSteps[7] = {0, 256, 512, 1024, 2048, 4096, 8192};
        const unsigned long cur = std::strtoul(item.activeValue.c_str(), nullptr, 10);
        int idx = 0;
        for (int i = 0; i < 7; ++i) {
            if (cur == kSteps[i]) { idx = i; break; }
            if (cur > kSteps[i]) idx = i;
        }
        const int nextIdx = (idx + (dir >= 0 ? 1 : 6)) % 7;
        imm["max_new_tokens"] = Json::UInt(kSteps[nextIdx]);
        patchOut["immediate"] = imm;
        return true;
    }
    if (item.key == "stream_stall_ms") {
        const long long cur = std::strtoll(item.activeValue.c_str(), nullptr, 10);
        const long long next = std::clamp<long long>(cur + (dir >= 0 ? 5000 : -5000), 100, 300000);
        imm["stream_stall_ms"] = Json::UInt64(static_cast<uint64_t>(next));
        patchOut["immediate"] = imm;
        return true;
    }
    if (item.key == "request_timeout_ms") {
        const long long cur = std::strtoll(item.activeValue.c_str(), nullptr, 10);
        long long next = cur;
        if (dir >= 0) {
            next = (cur == 0) ? 30000 : std::clamp<long long>(cur + 30000, 1000, 86400000);
        } else {
            next = (cur <= 30000) ? 0 : std::clamp<long long>(cur - 30000, 1000, 86400000);
        }
        imm["request_timeout_ms"] = Json::UInt64(static_cast<uint64_t>(next));
        patchOut["immediate"] = imm;
        return true;
    }
    hintOut = "Read-only in TUI (" + item.key + "): edit WebUI/JSON";
    return false;
}

} // namespace

int RunTuiApp(const TuiAppOptions& options) {
    TuiViewState state;
    state.activeTab = options.initialTab;
    state.compactBanner = options.compactBanner;
    state.plainMode = options.plainMode;
    state.seamMode = options.seamMode;
    state.demoScenario = options.demoScenario;

    const bool liveMode = !options.demo;
    TuiHttpEndpoint endpoint;
    std::unique_ptr<TuiServerPoller> poller;
    if (liveMode) {
        std::string urlErr;
        const std::string rawUrl = options.serverUrl.empty() ? "http://127.0.0.1:8080" : options.serverUrl;
        if (!ParseHttpBaseUrl(rawUrl, endpoint, &urlErr)) {
            std::fprintf(stderr, "AilaTui error: %s\n", urlErr.c_str());
            return 2;
        }
        endpoint.apiKey = options.apiKey;
        poller = std::make_unique<TuiServerPoller>(endpoint);
    }

    TuiSnapshot snap = liveMode ? TuiSnapshot{} : GenerateDemoSnapshot(0, state.demoScenario);
    if (liveMode) {
        snap.isDemo = false;
        snap.endpointLabel = endpoint.host + ":" + std::to_string(endpoint.port);
        snap.modelState = "initializing";
        snap.errorMessage = "Connecting to " + snap.endpointLabel + "...";
        if (options.dumpSnapshot) {
            poller->Poll(snap, true, 1500);
        }
    }

    if (options.dumpSnapshot) {
        const std::string frame = RenderTuiFrame(snap, state, options.dumpCols, options.dumpRows);
        std::fwrite(frame.data(), 1, frame.size(), stdout);
        std::fputc('\n', stdout);
        std::fflush(stdout);
        return 0;
    }

    const bool ownSignals = (options.externalStopRequested == nullptr);
#ifdef _WIN32
    ScopedWinCtrlGuard winCtrlGuard(ownSignals);
#else
    if (ownSignals) {
        gSigStop = 0;
        std::signal(SIGINT, OnTuiSig);
        std::signal(SIGTERM, OnTuiSig);
    }
#endif
    auto shouldStop = [&]() -> bool {
        if (options.externalStopRequested && options.externalStopRequested->load()) return true;
#ifdef _WIN32
        if (ownSignals && gWinCtrlStop.load()) return true;
#else
        if (ownSignals && gSigStop) return true;
#endif
        return false;
    };

    std::mutex mu;
    std::condition_variable cv;
    bool stopPoller = false;
    bool pausedFlag = false;
    bool forcePollNow = liveMode;
    bool hasPendingAction = false;
    bool pendingRestart = false;
    Json::Value pendingPatch;
    uint64_t publishedVersion = 1;
    TuiSnapshot sharedSnap = snap;
    std::string sharedActionNotice;
    uint64_t noticeVersion = 0;
    std::thread pollerThread;

    struct PollerGuard {
        std::mutex& m;
        std::condition_variable& c;
        bool& stop;
        std::thread& t;
        ~PollerGuard() {
            {
                std::lock_guard<std::mutex> lk(m);
                stop = true;
            }
            c.notify_all();
            if (t.joinable()) t.join();
        }
    } pollerGuard{mu, cv, stopPoller, pollerThread};

    if (liveMode) {
        pollerThread = std::thread([&] {
            TuiSnapshot scratch = snap;
            bool isFirstPoll = true;
            while (true) {
                Json::Value patchCopy;
                bool doPatch = false;
                bool doRestart = false;
                bool pausedCopy = false;
                bool forceCfgCopy = false;
                {
                    std::unique_lock<std::mutex> lk(mu);
                    cv.wait_for(lk, std::chrono::milliseconds(std::clamp(options.refreshMs, 50, 5000)), [&] {
                        return stopPoller || forcePollNow || hasPendingAction;
                    });
                    if (stopPoller) break;
                    if (hasPendingAction) {
                        doRestart = pendingRestart;
                        doPatch = !pendingRestart;
                        patchCopy = pendingPatch;
                        hasPendingAction = false;
                        pendingRestart = false;
                    }
                    pausedCopy = pausedFlag;
                    forceCfgCopy = forcePollNow;
                    forcePollNow = false;
                }

                std::string notice;
                bool noticeUpdated = false;
                try {
                    if (doRestart) {
                        poller->PostRestart(notice, 2000);
                        noticeUpdated = true;
                    } else if (doPatch) {
                        poller->PostConfigPatch(patchCopy, scratch, notice, 2000);
                        noticeUpdated = true;
                    }
                    if (!pausedCopy || forceCfgCopy || doPatch || isFirstPoll) {
                        poller->Poll(scratch, isFirstPoll || forceCfgCopy || doPatch, 1500);
                        isFirstPoll = false;
                    }
                } catch (const std::exception& ex) {
                    scratch.connected = false;
                    scratch.errorMessage = SanitizeTuiText(ex.what());
                    notice = "Poller error: " + scratch.errorMessage;
                    noticeUpdated = true;
                } catch (...) {
                    scratch.connected = false;
                    scratch.errorMessage = "Unexpected poller error";
                    notice = scratch.errorMessage;
                    noticeUpdated = true;
                }
                {
                    std::lock_guard<std::mutex> lk(mu);
                    if (!pausedCopy || doPatch || isFirstPoll == false) {
                        sharedSnap = scratch;
                        ++publishedVersion;
                    }
                    if (noticeUpdated) {
                        sharedActionNotice = std::move(notice);
                        ++noticeVersion;
                    }
                }
            }
        });
    }

    ScopedTerminalSession term(true);
    auto lastSample = std::chrono::steady_clock::now();
    uint64_t seenSnapVer = publishedVersion;
    uint64_t seenNoticeVer = noticeVersion;
    auto lastSize = term.TerminalSize();
    bool dirty = true;

    while (!shouldStop()) {
        if (liveMode) {
            std::lock_guard<std::mutex> lk(mu);
            if (publishedVersion != seenSnapVer) {
                snap = sharedSnap;
                seenSnapVer = publishedVersion;
                dirty = true;
            }
            if (noticeVersion != seenNoticeVer) {
                state.statusNotice = sharedActionNotice;
                seenNoticeVer = noticeVersion;
                dirty = true;
            }
        } else {
            const auto now = std::chrono::steady_clock::now();
            if (!state.paused &&
                std::chrono::duration_cast<std::chrono::milliseconds>(now - lastSample).count() >= options.refreshMs) {
                ++state.tick;
                snap = GenerateDemoSnapshot(state.tick, state.demoScenario);
                lastSample = now;
                dirty = true;
            }
        }

        const auto curSize = term.TerminalSize();
        if (curSize != lastSize) {
            lastSize = curSize;
            dirty = true;
        }

        if (dirty) {
            const std::string frame = "\x1b[H" + RenderTuiFrame(snap, state, curSize.first, curSize.second) + "\x1b[J";
            std::fwrite(frame.data(), 1, frame.size(), stdout);
            std::fflush(stdout);
            dirty = false;
        }

        const int key = term.ReadKey(50);
        if (key >= 0) {
            if (key != 'r' && key != 'R') {
                state.confirmRestartPending = false;
            }
            if (liveMode && (key == 'r' || key == 'R')) {
                if (!state.confirmRestartPending) {
                    state.confirmRestartPending = true;
                    state.statusNotice = "Press [r] again to confirm server restart";
                } else {
                    state.confirmRestartPending = false;
                    state.statusNotice = "Sending restart request...";
                    {
                        std::lock_guard<std::mutex> lk(mu);
                        hasPendingAction = true;
                        pendingRestart = true;
                    }
                    cv.notify_all();
                }
                dirty = true;
                continue;
            }
            if (liveMode && state.activeTab == TuiTab::Config &&
                (key == '\r' || key == '\n' || key == '+' || key == '=' || key == '-' || key == '_')) {
                state.confirmRestartPending = false;
                const int nCfg = static_cast<int>(snap.config.items.size());
                if (nCfg > 0) {
                    const int sel = std::clamp(state.configSelectedIndex, 0, nCfg - 1);
                    Json::Value patch;
                    std::string hint;
                    const int dir = (key == '-' || key == '_') ? -1 : 1;
                    if (TryBuildConfigEditPatch(snap.config.items[static_cast<size_t>(sel)], dir, patch, hint)) {
                        state.statusNotice = "Applying " + snap.config.items[static_cast<size_t>(sel)].key + "...";
                        {
                            std::lock_guard<std::mutex> lk(mu);
                            hasPendingAction = true;
                            pendingRestart = false;
                            pendingPatch = std::move(patch);
                        }
                        cv.notify_all();
                    } else {
                        state.statusNotice = std::move(hint);
                    }
                }
                dirty = true;
                continue;
            }
            if (!HandleTuiKey(key, state, liveMode ? nullptr : &snap)) break;
            if (liveMode) {
                const int nCfg = static_cast<int>(snap.config.items.size());
                state.configSelectedIndex = nCfg > 0 ? std::clamp(state.configSelectedIndex, 0, nCfg - 1) : 0;
                const int nReq = static_cast<int>(snap.recentRequests.size());
                state.requestSelectedIndex = nReq > 0 ? std::clamp(state.requestSelectedIndex, 0, nReq - 1) : 0;
                if (!state.logFollowTail) {
                    state.logScrollOffset = std::min(state.logScrollOffset, static_cast<int>(snap.logs.size()));
                }
                const bool wakeNow = (key == '4' || key == ' ' || key == 'p' || key == 'P');
                {
                    std::lock_guard<std::mutex> lk(mu);
                    pausedFlag = state.paused;
                    if (wakeNow) forcePollNow = !state.paused;
                }
                if (wakeNow) cv.notify_all();
            }
            dirty = true;
        }
    }

    return 0;
}

int RunTuiPreviewApp(const TuiAppOptions& options) {
    return RunTuiApp(options);
}

} // namespace aila::server::tui
