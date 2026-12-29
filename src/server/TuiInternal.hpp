#pragma once

#include "server/TuiDashboard.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace aila::server::tui::detail {

// ---------------------------------------------------------------------------
// Theme palette: Strict Monochrome Bipolar Luminance System (assets/banner.svg)
// ---------------------------------------------------------------------------
struct Rgb {
    uint8_t r = 0;
    uint8_t g = 0;
    uint8_t b = 0;
};

inline constexpr Rgb kColPureBlack{0, 0, 0};          // #000000 (Banner dark / Light peak ink)
inline constexpr Rgb kColObsidianBg{7, 9, 13};        // #07090d (Global dark hemisphere canvas)
inline constexpr Rgb kColSurface{11, 14, 19};         // #0b0e13 (Compact panel bg)
inline constexpr Rgb kColSurfaceAlt{18, 22, 29};      // #12161d (Inactive dark tab pill / hover)
inline constexpr Rgb kColBorder{30, 36, 46};          // #1e242e (Dark bar track)
inline constexpr Rgb kColBorderStrong{52, 60, 74};    // #343c4a (Dark hairline divider)
inline constexpr Rgb kColDim{74, 82, 96};             // #4a5260 (Idle / DBG dim)
inline constexpr Rgb kColMuted{114, 124, 140};        // #727c8c (Labels & timestamps)
inline constexpr Rgb kColText{226, 232, 240};         // #e2e8f0 (Primary readable silver)
inline constexpr Rgb kColPureWhite{255, 255, 255};    // #ffffff (Peak dark ink / Global light canvas)

// Dark-side luminance semantic aliases
inline constexpr Rgb kColCobalt{146, 156, 172};       // L_Mid (cached / secondary bars)
inline constexpr Rgb kColEmerald{255, 255, 255};      // L_Peak (active / generating / specular)
inline constexpr Rgb kColSky{204, 212, 224};          // L_High (prefill / high ratio)
inline constexpr Rgb kColAmber{216, 222, 232};        // L_Warn (elevated / host RAM distinction)
inline constexpr Rgb kColRose{255, 255, 255};         // L_Crit (critical peak)
inline constexpr Rgb kColTealDeep{46, 52, 62};
inline constexpr Rgb kColTealBright{152, 162, 176};

// Light-side (#FFFFFF canvas) monochrome ink ramp
inline constexpr Rgb kColLightBg{255, 255, 255};      // #ffffff
inline constexpr Rgb kColLightInk{0, 0, 0};           // #000000 (Peak / Hot / Decode)
inline constexpr Rgb kColLightStrong{28, 33, 40};     // #1c2128 (Strong ink)
inline constexpr Rgb kColLightSlate{78, 88, 102};     // #4e5866 (Prefill wave / warm tier)
inline constexpr Rgb kColLightMuted{118, 128, 142};   // #76808e (Secondary labels / uptime)
inline constexpr Rgb kColLightDivider{196, 204, 216}; // #c4ccd8 (Horizontal rule on white)
inline constexpr Rgb kColLightTrack{222, 228, 236};   // #dee4ec (Empty bar track on white)
inline constexpr Rgb kColLightCobalt{58, 66, 78};
inline constexpr Rgb kColLightEmerald{0, 0, 0};
inline constexpr Rgb kColLightAmber{78, 88, 102};
inline constexpr Rgb kColLightRose{0, 0, 0};

struct BilevelCell {
    const char* glyph;
    uint8_t fg;
    uint8_t bg;
};

struct SeamGlyphs {
    const char* lowerRight;
    const char* lowerLeft;
    const char* upperLeft;
    const char* upperRight;
};

enum SpecialKeys {
    kKeyUp = 1001,
    kKeyDown = 1002,
    kKeyPageUp = 1003,
    kKeyPageDown = 1004,
};

// Primitives (TuiPrimitives.cpp)
std::string Fg(const Rgb& c, bool plain);
std::string Bg(const Rgb& c, bool plain);
std::string Bold(bool plain);
std::string Reset(bool plain);
std::string SanitizeTuiText(std::string_view s);
std::string TruncatePlainWidth(std::string_view s, int maxWidth, bool ellipsis, int* outWidth = nullptr);
std::string FmtDouble(double v, int decimals = 1);
std::string FmtBytesGiB(uint64_t bytes, int decimals = 2);
std::string FmtCompactInt(uint64_t v);
std::string FmtUptime(int64_t sec);
std::string PadStyledRow(std::string_view styledContent, int targetWidth, const Rgb& bgCol, bool plain);
std::string RepeatStr(std::string_view unit, int count);
std::string RenderProgressBar(double pct, int barW, const Rgb& fillCol, const Rgb& emptyCol,
                              const Rgb& bgCol, bool plain);
std::string RenderSegmentedBar(int barW,
                               const std::vector<std::pair<double, Rgb>>& segments,
                               const Rgb& emptyCol,
                               const Rgb& bgCol,
                               bool plain);
std::vector<std::string> RenderBrailleSparkline(const std::vector<double>& values,
                                                int width,
                                                int height,
                                                double maxScaleHint,
                                                const Rgb& lineCol,
                                                const Rgb& bgCol,
                                                bool plain,
                                                double* outPeak = nullptr);
std::vector<std::string> RenderBoxedPanel(int width,
                                          int height,
                                          const std::string& title,
                                          const std::string& rightTag,
                                          const std::vector<std::string>& bodyLines,
                                          const Rgb& borderCol,
                                          const Rgb& titleCol,
                                          const Rgb& bgCol,
                                          bool plain);
std::vector<std::string> MergeHorizontalPanels(const std::vector<std::string>& left,
                                               const std::vector<std::string>& right,
                                               int gap,
                                               const Rgb& bgCol,
                                               bool plain);
std::pair<std::string, Rgb> StatePresentation(const std::string& modelState, bool isDemo, bool connected);
SeamGlyphs GetSeamGlyphs(TuiSeamMode mode, bool plain) noexcept;
const char* MapSpriteGlyph(const char* glyph, const SeamGlyphs& sg) noexcept;
std::string MakeSectionRuleRow(std::string_view title,
                               std::string_view rightTag,
                               int width,
                               const Rgb& titleCol,
                               const Rgb& ruleCol,
                               const Rgb& tagCol,
                               const Rgb& bgCol,
                               bool plain,
                               int leftPad = 1);
std::string BuildMonochromeNavPills(const TuiViewState& state, bool shortNames, bool hollowInactive, bool plain);
std::string FormatLogEntryLine(const TuiLogEntry& e, int maxWidth, const Rgb& bgCol, bool plain);

// Renderers (TuiRenderers.cpp)
std::string RenderDiagonalBipolarFrame(const TuiSnapshot& snap, const TuiViewState& state, int cols, int rows);
std::string RenderCompactStackedFrame(const TuiSnapshot& snap, const TuiViewState& state, int cols, int rows);

} // namespace aila::server::tui::detail
