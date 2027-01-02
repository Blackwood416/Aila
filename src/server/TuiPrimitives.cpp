#include "server/TuiDashboard.hpp"
#include "server/TuiInternal.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <iomanip>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace aila::server::tui {
namespace {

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


} // namespace

namespace detail {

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
std::string TruncatePlainWidth(std::string_view s, int maxWidth, bool ellipsis, int* outWidth) {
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
std::string FmtDouble(double v, int decimals) {
    if (!std::isfinite(v)) v = 0.0;
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(decimals) << v;
    return oss.str();
}

std::string FmtBytesGiB(uint64_t bytes, int decimals) {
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
                                                double* outPeak) {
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

std::string MakeSectionRuleRow(std::string_view title,
                               std::string_view rightTag,
                               int width,
                               const Rgb& titleCol,
                               const Rgb& ruleCol,
                               const Rgb& tagCol,
                               const Rgb& bgCol,
                               bool plain,
                               int leftPad) {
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
    static constexpr TabDef kTabs[5] = {
        {TuiTab::Overview, "1", "OVERVIEW", "OVR"},
        {TuiTab::Requests, "2", "REQUESTS", "REQ"},
        {TuiTab::Logs, "3", "LOGS", "LOG"},
        {TuiTab::Config, "4", "CONFIG", "CFG"},
        {TuiTab::Cache, "5", "CACHE", "CCH"},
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

} // namespace detail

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
    std::string res = detail::TruncatePlainWidth(s, targetWidth, ellipsis, &vis);
    if (vis < targetWidth) {
        res.append(static_cast<size_t>(targetWidth - vis), ' ');
    }
    return res;
}

} // namespace aila::server::tui
