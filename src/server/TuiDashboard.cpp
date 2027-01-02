#include "server/TuiDashboard.hpp"
#include "server/TuiInternal.hpp"

#include <algorithm>
#include <string>

namespace aila::server::tui {
using namespace detail;

std::string RenderTuiFrame(const TuiSnapshot& snap, const TuiViewState& state, int cols, int rows) {
    cols = std::max(40, cols);
    rows = std::max(16, rows);
    const bool useGlobalDiagonal = (!state.compactBanner && cols >= 114 && rows >= 26);
    if (useGlobalDiagonal) {
        return RenderDiagonalBipolarFrame(snap, state, cols, rows);
    }
    return RenderCompactStackedFrame(snap, state, cols, rows);
}

bool HandleTuiKey(int keyCode, TuiViewState& state, TuiSnapshot* demoTarget) {
    if (keyCode != 'r' && keyCode != 'R') {
        state.confirmRestartPending = false;
    }
    if (keyCode != 'y' && keyCode != 'Y' && keyCode != 'v' && keyCode != 'V') {
        state.confirmYieldLevelPending = 0;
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
    case '5':
        state.activeTab = TuiTab::Cache;
        state.confirmRestartPending = false;
        state.confirmYieldLevelPending = 0;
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
        } else if (state.activeTab == TuiTab::Cache) {
            state.cacheSelectedIndex = std::max(0, state.cacheSelectedIndex - 1);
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
        } else if (state.activeTab == TuiTab::Cache) {
            ++state.cacheSelectedIndex;
            if (demoTarget && !demoTarget->stateCache.entries.empty()) {
                state.cacheSelectedIndex = std::min(state.cacheSelectedIndex, static_cast<int>(demoTarget->stateCache.entries.size()) - 1);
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

} // namespace aila::server::tui
