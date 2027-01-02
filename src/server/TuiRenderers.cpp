#include "server/TuiDashboard.hpp"
#include "server/TuiInternal.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace aila::server::tui::detail {
namespace {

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
            l += BuildMonochromeNavPills(state, w < 94, true, plain);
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
    if ((snap.runtime.available || snap.stateCache.available) && static_cast<int>(rightRows.size()) + 4 < bodyH) {
        const std::string rtBadge = snap.runtime.available ? UpperAscii(snap.runtime.state) : "ACTIVE";
        const double ramMb = static_cast<double>(snap.stateCache.ramUsedBytes) / (1024.0 * 1024.0);
        const double diskMb = static_cast<double>(snap.stateCache.diskUsedBytes) / (1024.0 * 1024.0);
        pushR("  " + Fg(kColLightMuted, plain) + "YIELD " + Bold(plain) + Fg(kColPureBlack, plain) + rtBadge
              + Reset(plain) + Bg(kColPureWhite, plain) + Fg(kColLightDivider, plain) + " │ "
              + Fg(kColLightMuted, plain) + "L2 " + Fg(kColPureBlack, plain) + FmtDouble(ramMb, 0) + "M(" + std::to_string(snap.stateCache.ramEntries) + ")"
              + Fg(kColLightDivider, plain) + " │ "
              + Fg(kColLightMuted, plain) + "L3 " + Fg(kColPureBlack, plain) + FmtDouble(diskMb, 0) + "M(" + std::to_string(snap.stateCache.diskEntries) + ")"
              + Fg(kColLightMuted, plain) + " [5]Cache");
    }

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

std::string FormatBytesShort(uint64_t bytes) {
    const double gib = static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0);
    if (gib >= 1.0) return FmtDouble(gib, 2) + "G";
    const double mib = static_cast<double>(bytes) / (1024.0 * 1024.0);
    if (mib >= 1.0) return FmtDouble(mib, 1) + "M";
    const double kib = static_cast<double>(bytes) / 1024.0;
    return FmtDouble(kib, 0) + "K";
}

std::pair<std::vector<std::string>, std::vector<std::string>> BuildCacheDiagonalBody(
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

    const auto& sc = snap.stateCache;
    const auto& rt = snap.runtime;

    const std::string scTag = !sc.available ? "OFFLINE" : (sc.enabled ? "TIERED L2/L3" : "DISABLED");
    pushL(MakeSectionRuleRow("TIERED KV / SESSION STATE CACHE", scTag,
                             lw[0], kColPureWhite, kColBorderStrong, kColMuted, kColObsidianBg, plain, 1));

    const double ramPct = sc.ramMaxBytes > 0
        ? std::clamp(100.0 * static_cast<double>(sc.ramUsedBytes) / static_cast<double>(sc.ramMaxBytes), 0.0, 100.0)
        : 0.0;
    const double diskPct = sc.diskMaxBytes > 0
        ? std::clamp(100.0 * static_cast<double>(sc.diskUsedBytes) / static_cast<double>(sc.diskMaxBytes), 0.0, 100.0)
        : 0.0;
    const int barW = std::clamp(lw[1] - 42, 8, 22);
    pushL("  " + Fg(kColPureWhite, plain) + Bold(plain) + "L2 RAM  " + Reset(plain) + Bg(kColObsidianBg, plain)
          + RenderProgressBar(ramPct, barW, kColPureWhite, kColBorder, kColObsidianBg, plain) + " "
          + Fg(kColPureWhite, plain) + FormatBytesShort(sc.ramUsedBytes) + "/" + FormatBytesShort(sc.ramMaxBytes)
          + Fg(kColMuted, plain) + " (" + std::to_string(sc.ramEntries) + " ent)");
    pushL("  " + Fg(kColPureWhite, plain) + Bold(plain) + "L3 DISK " + Reset(plain) + Bg(kColObsidianBg, plain)
          + RenderProgressBar(diskPct, barW, Rgb{188, 198, 212}, kColBorder, kColObsidianBg, plain) + " "
          + Fg(kColPureWhite, plain) + FormatBytesShort(sc.diskUsedBytes) + "/" + FormatBytesShort(sc.diskMaxBytes)
          + Fg(kColMuted, plain) + " (" + std::to_string(sc.diskEntries) + " ent)");

    pushL("  " + Fg(kColMuted, plain) + "HITS " + Fg(kColPureWhite, plain) + std::to_string(sc.restoreHits)
          + Fg(kColMuted, plain) + " (partial " + std::to_string(sc.partialRestoreHits) + ")"
          + "  MISS " + Fg(kColText, plain) + std::to_string(sc.restoreMisses)
          + Fg(kColMuted, plain) + "  SPILL " + Fg(kColText, plain) + std::to_string(sc.spillsStored)
          + Fg(kColMuted, plain) + "  FAIL " + Fg(sc.restoreFailures + sc.checksumFailures > 0 ? kColPureWhite : kColMuted, plain)
          + std::to_string(sc.restoreFailures + sc.checksumFailures));

    if (static_cast<int>(leftRows.size()) + 3 < bodyH) {
        const int rHdr = static_cast<int>(leftRows.size());
        pushL(MakeSectionRuleRow("CACHED SESSIONS", std::to_string(sc.entries.size()) + " entries",
                                 lw[static_cast<size_t>(rHdr)], kColPureWhite, kColBorderStrong, kColMuted, kColObsidianBg, plain, 1));
        pushL("   " + Fg(kColMuted, plain)
              + FitDisplayWidth("ID", 6, false) + " "
              + FitDisplayWidth("TIER", 9, false) + " "
              + FitDisplayWidth("TOKENS", 8, false) + " "
              + FitDisplayWidth("SIZE", 7, false) + " "
              + FitDisplayWidth("HITS", 5, false) + " "
              + "FLAGS");

        const int nEnt = static_cast<int>(sc.entries.size());
        const int sel = (nEnt > 0) ? std::clamp(state.cacheSelectedIndex, 0, nEnt - 1) : 0;
        const int visH = std::max(1, bodyH - static_cast<int>(leftRows.size()));
        int start = std::clamp(state.cacheScrollOffset, 0, std::max(0, nEnt - visH));
        if (sel < start) start = sel;
        if (sel >= start + visH) start = sel - visH + 1;
        const int end = std::min(nEnt, start + visH);
        for (int i = start; i < end; ++i) {
            if (static_cast<int>(leftRows.size()) >= bodyH) break;
            const auto& e = sc.entries[static_cast<size_t>(i)];
            const bool isSel = (i == sel);
            const std::string cursor = isSel ? (Fg(kColPureWhite, plain) + Bold(plain) + (plain ? " > " : " ▸ ")) : "   ";
            std::string flags;
            if (e.pinned) flags += "PIN ";
            if (e.yieldPreserved) flags += "YLD ";
            if (e.hasDraftState) flags += "DFT ";
            if (e.checkpointCount > 0) flags += "CP" + std::to_string(e.checkpointCount);
            if (flags.empty()) flags = "-";
            pushL(cursor
                  + (isSel ? Bold(plain) : std::string()) + Fg(isSel ? kColPureWhite : kColText, plain)
                  + FitDisplayWidth("#" + std::to_string(e.id), 6, true) + " "
                  + Fg(kColMuted, plain) + FitDisplayWidth(UpperAscii(e.tier), 9, true) + " "
                  + Fg(kColPureWhite, plain) + FitDisplayWidth(FmtCompactInt(e.tokenCount), 8, true) + " "
                  + Fg(kColText, plain) + FitDisplayWidth(FormatBytesShort(e.byteSize), 7, true) + " "
                  + Fg(kColMuted, plain) + FitDisplayWidth(std::to_string(e.hitCount), 5, true) + " "
                  + Fg(e.pinned ? kColPureWhite : kColMuted, plain) + flags);
        }
        if (nEnt == 0) {
            pushL("   " + Fg(kColMuted, plain) + "(no L2/L3 cached session states)");
        }
    }
    while (static_cast<int>(leftRows.size()) < bodyH) pushL("");

    // Right column (white): VRAM Yield & Lifecycle Control
    const std::string rtStateUp = rt.available ? UpperAscii(rt.state) : "N/A";
    pushR(MakeSectionRuleRow("VRAM YIELD LIFECYCLE", rtStateUp, rw[0], kColPureBlack, kColLightDivider, kColLightMuted, kColPureWhite, plain, 1));
    pushR("  " + Fg(kColLightMuted, plain) + "STATE      " + Bold(plain) + Fg(kColPureBlack, plain) + rtStateUp
          + Reset(plain) + Bg(kColPureWhite, plain) + Fg(kColLightMuted, plain) + " (" + rt.level + ")");
    pushR("  " + Fg(kColLightMuted, plain) + "AUTO-WAKE  " + Bold(plain) + Fg(kColPureBlack, plain) + (rt.autoResume ? "ENABLED" : "LOCKED (LEASE)"));
    if (!rt.leaseId.empty() || rt.leaseRemainingMs > 0) {
        const std::string remStr = rt.leaseRemainingMs > 0 ? (FmtDouble(static_cast<double>(rt.leaseRemainingMs) / 1000.0, 1) + "s") : "none";
        pushR("  " + Fg(kColLightMuted, plain) + "LEASE      " + Fg(kColPureBlack, plain)
              + FitDisplayWidth(rt.leaseId.empty() ? "-" : rt.leaseId, 16, true) + " (" + remStr + ")");
    }
    if (!rt.reason.empty()) {
        pushR("  " + Fg(kColLightMuted, plain) + "REASON     " + Fg(kColPureBlack, plain) + FitDisplayWidth(rt.reason, 24, true));
    }
    pushR("  " + Fg(kColLightMuted, plain) + "RECLAIMED  " + Bold(plain) + Fg(kColPureBlack, plain) + FormatBytesShort(rt.vramReclaimedBytes)
          + Reset(plain) + Bg(kColPureWhite, plain) + Fg(kColLightMuted, plain)
          + " (" + FormatBytesShort(rt.vramBeforeBytes) + "->" + FormatBytesShort(rt.vramAfterBytes) + ")");
    pushR("  " + Fg(kColLightMuted, plain) + "SESSIONS   " + Fg(kColPureBlack, plain)
          + "saved=" + std::to_string(rt.preservedSessions) + " restored=" + std::to_string(rt.lastRestoredSessions)
          + " exp=" + FormatBytesShort(rt.exportedBytes));
    pushR("  " + Fg(kColLightMuted, plain) + "CYCLES     " + Fg(kColPureBlack, plain)
          + "yield=" + std::to_string(rt.yieldCount) + " resume=" + std::to_string(rt.resumeCount));
    if (!rt.lastError.empty()) {
        pushR("  " + Bg(kColPureBlack, plain) + Fg(kColPureWhite, plain) + " ERR " + Reset(plain) + Bg(kColPureWhite, plain)
              + " " + Fg(kColPureBlack, plain) + FitDisplayWidth(rt.lastError, 26, true));
    }
    if (static_cast<int>(rightRows.size()) + 4 < bodyH) {
        pushR("");
        pushR(MakeSectionRuleRow("CONTROL ACTIONS", snap.isDemo ? "DEMO" : "LIVE", rw[rightRows.size()],
                                 kColPureBlack, kColLightDivider, kColLightMuted, kColPureWhite, plain, 1));
        pushR("  " + Bold(plain) + Fg(kColPureBlack, plain) + "[y]x2" + Reset(plain) + Bg(kColPureWhite, plain) + Fg(kColLightMuted, plain) + " L2 Full VRAM Yield (0B)");
        pushR("  " + Bold(plain) + Fg(kColPureBlack, plain) + "[v]x2" + Reset(plain) + Bg(kColPureWhite, plain) + Fg(kColLightMuted, plain) + " L1 KV-Only Yield");
        pushR("  " + Bold(plain) + Fg(kColPureBlack, plain) + "[u]  " + Reset(plain) + Bg(kColPureWhite, plain) + Fg(kColLightMuted, plain) + " Resume Runtime");
        pushR("  " + Bold(plain) + Fg(kColPureBlack, plain) + "[w]  " + Reset(plain) + Bg(kColPureWhite, plain) + Fg(kColLightMuted, plain) + " Flush RAM -> Disk");
        pushR("  " + Bold(plain) + Fg(kColPureBlack, plain) + "[l/x]" + Reset(plain) + Bg(kColPureWhite, plain) + Fg(kColLightMuted, plain) + " Pin / Evict Selected");
    }
    while (static_cast<int>(rightRows.size()) < bodyH) pushR("");
    return {std::move(leftRows), std::move(rightRows)};
}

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
                     + Fg(kColPureWhite, plain) + "[1-5]" + Fg(kColMuted, plain) + "View "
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

} // namespace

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
    } else if (state.activeTab == TuiTab::Config) {
        bodyPair = BuildConfigDiagonalBody(snap, state, bLw, bRw, bodyH);
    } else {
        bodyPair = BuildCacheDiagonalBody(snap, state, bLw, bRw, bodyH);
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
               + "  " + Fg(kColMuted, plain) + "[1-5] [q]Quit";
    } else {
        fLeft += Fg(kColPureWhite, plain) + "[1-5]" + Fg(kColMuted, plain) + "Tab "
               + Fg(kColPureWhite, plain) + "[Spc]" + Fg(kColMuted, plain) + (state.paused ? "Run " : "Pause ")
               + Fg(kColPureWhite, plain) + "[b]" + Fg(kColMuted, plain) + "Bar "
               + (!plain ? (Fg(kColPureWhite, plain) + "[s]" + Fg(kColMuted, plain) + "Seam ") : std::string())
               + (snap.isDemo ? (Fg(kColPureWhite, plain) + "[d]" + Fg(kColMuted, plain) + "Demo ") : std::string())
               + (!snap.isDemo && state.activeTab == TuiTab::Config
                      ? (Fg(kColPureWhite, plain) + "[+/-]" + Fg(kColMuted, plain) + "Edit "
                         + Fg(kColPureWhite, plain) + "[r]" + Fg(kColMuted, plain) + "Rst ")
                      : std::string())
               + (!snap.isDemo && state.activeTab == TuiTab::Cache
                      ? (Fg(kColPureWhite, plain) + "[y/v]" + Fg(kColMuted, plain) + "Yld "
                         + Fg(kColPureWhite, plain) + "[u]" + Fg(kColMuted, plain) + "Res "
                         + Fg(kColPureWhite, plain) + "[w/l/x]" + Fg(kColMuted, plain) + "Cache ")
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
    } else if (state.activeTab == TuiTab::Config) {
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
    } else {
        const auto& sc = snap.stateCache;
        const auto& rt = snap.runtime;
        std::vector<std::string> lines;
        lines.push_back(Fg(kColMuted, state.plainMode) + "RUNTIME " + Fg(kColPureWhite, state.plainMode) + Bold(state.plainMode)
                        + UpperAscii(rt.state) + Reset(state.plainMode) + Bg(kColSurface, state.plainMode)
                        + Fg(kColMuted, state.plainMode) + " (" + rt.level + ")  RECLAIM "
                        + Fg(kColPureWhite, state.plainMode) + FormatBytesShort(rt.vramReclaimedBytes)
                        + Fg(kColMuted, state.plainMode) + "  WAKE " + (rt.autoResume ? "AUTO" : "LEASE"));
        lines.push_back(Fg(kColMuted, state.plainMode) + "L2 RAM  " + Fg(kColPureWhite, state.plainMode)
                        + FormatBytesShort(sc.ramUsedBytes) + "/" + FormatBytesShort(sc.ramMaxBytes)
                        + " (" + std::to_string(sc.ramEntries) + ")  "
                        + Fg(kColMuted, state.plainMode) + "L3 DISK " + Fg(kColPureWhite, state.plainMode)
                        + FormatBytesShort(sc.diskUsedBytes) + "/" + FormatBytesShort(sc.diskMaxBytes)
                        + " (" + std::to_string(sc.diskEntries) + ")");
        const int nEnt = static_cast<int>(sc.entries.size());
        const int sel = (nEnt > 0) ? std::clamp(state.cacheSelectedIndex, 0, nEnt - 1) : 0;
        const int visH = std::max(1, bodyH - 4);
        const int start = (sel >= visH) ? (sel - visH + 1) : 0;
        const int end = std::min(nEnt, start + visH);
        for (int i = start; i < end; ++i) {
            const auto& e = sc.entries[static_cast<size_t>(i)];
            const bool isSel = (i == sel);
            lines.push_back((isSel ? (Fg(kColPureWhite, state.plainMode) + Bold(state.plainMode) + "> ") : "  ")
                            + Fg(kColPureWhite, state.plainMode) + "#" + std::to_string(e.id) + " "
                            + Fg(kColMuted, state.plainMode) + FitDisplayWidth(UpperAscii(e.tier), 8, false) + " "
                            + Fg(kColPureWhite, state.plainMode) + FmtCompactInt(e.tokenCount) + "t "
                            + FormatBytesShort(e.byteSize)
                            + (e.pinned ? " [PIN]" : "") + (e.yieldPreserved ? " [YLD]" : ""));
        }
        if (nEnt == 0) lines.push_back(Fg(kColMuted, state.plainMode) + "  (no cached session states)");
        body = RenderBoxedPanel(cols, bodyH, "VRAM YIELD & STATE CACHE",
                                snap.isDemo ? "DEMO" : "[y/v]Yld [u]Res [w/l/x]Cache",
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

} // namespace aila::server::tui::detail
