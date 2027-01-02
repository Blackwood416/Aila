#include "server/TuiDashboard.hpp"
#include "server/TuiHttpClient.hpp"
#include "server/TuiInternal.hpp"

#include <json/json.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <mutex>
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
using detail::kKeyUp;
using detail::kKeyDown;
using detail::kKeyPageUp;
using detail::kKeyPageDown;
using detail::SanitizeTuiText;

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
    enum class PendingActionKind {
        None = 0,
        PatchConfig,
        Restart,
        RuntimeYield,
        RuntimeResume,
        CacheFlush,
        CachePin,
        CacheEvict,
    };
    PendingActionKind pendingAction = PendingActionKind::None;
    Json::Value pendingPatch;
    int pendingYieldLevel = 2;
    std::string pendingLeaseId;
    uint64_t pendingEntryId = 0;
    bool pendingPinState = false;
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
                PendingActionKind actionCopy = PendingActionKind::None;
                Json::Value patchCopy;
                int yieldLevelCopy = 2;
                std::string leaseIdCopy;
                uint64_t entryIdCopy = 0;
                bool pinStateCopy = false;
                bool pausedCopy = false;
                bool forceCfgCopy = false;
                {
                    std::unique_lock<std::mutex> lk(mu);
                    cv.wait_for(lk, std::chrono::milliseconds(std::clamp(options.refreshMs, 50, 5000)), [&] {
                        return stopPoller || forcePollNow || pendingAction != PendingActionKind::None;
                    });
                    if (stopPoller) break;
                    if (pendingAction != PendingActionKind::None) {
                        actionCopy = pendingAction;
                        patchCopy = pendingPatch;
                        yieldLevelCopy = pendingYieldLevel;
                        leaseIdCopy = pendingLeaseId;
                        entryIdCopy = pendingEntryId;
                        pinStateCopy = pendingPinState;
                        pendingAction = PendingActionKind::None;
                    }
                    pausedCopy = pausedFlag;
                    forceCfgCopy = forcePollNow;
                    forcePollNow = false;
                }

                std::string notice;
                bool noticeUpdated = false;
                const bool didAction = (actionCopy != PendingActionKind::None);
                try {
                    if (actionCopy == PendingActionKind::Restart) {
                        poller->PostRestart(notice, 2000);
                        noticeUpdated = true;
                    } else if (actionCopy == PendingActionKind::PatchConfig) {
                        poller->PostConfigPatch(patchCopy, scratch, notice, 2000);
                        noticeUpdated = true;
                    } else if (actionCopy == PendingActionKind::RuntimeYield) {
                        poller->PostRuntimeYield(yieldLevelCopy, "tui_manual", true, notice, 30000);
                        noticeUpdated = true;
                    } else if (actionCopy == PendingActionKind::RuntimeResume) {
                        poller->PostRuntimeResume(leaseIdCopy, notice, 60000);
                        noticeUpdated = true;
                    } else if (actionCopy == PendingActionKind::CacheFlush) {
                        poller->PostCacheFlush(notice, 15000);
                        noticeUpdated = true;
                    } else if (actionCopy == PendingActionKind::CachePin) {
                        poller->PostCachePin(entryIdCopy, pinStateCopy, notice, 5000);
                        noticeUpdated = true;
                    } else if (actionCopy == PendingActionKind::CacheEvict) {
                        poller->PostCacheEvict(entryIdCopy, false, notice, 5000);
                        noticeUpdated = true;
                    }
                    if (!pausedCopy || forceCfgCopy || didAction || isFirstPoll) {
                        poller->Poll(scratch, isFirstPoll || forceCfgCopy || actionCopy == PendingActionKind::PatchConfig, 1500);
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
                    if (!pausedCopy || didAction || isFirstPoll == false) {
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
                        pendingAction = PendingActionKind::Restart;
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
                            pendingAction = PendingActionKind::PatchConfig;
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
            if (liveMode && state.activeTab == TuiTab::Cache) {
                if (key == 'y' || key == 'Y' || key == 'v' || key == 'V') {
                    const int lvl = (key == 'v' || key == 'V') ? 1 : 2;
                    if (state.confirmYieldLevelPending != lvl) {
                        state.confirmYieldLevelPending = lvl;
                        state.statusNotice = (lvl == 2)
                            ? "Press [y] again to confirm L2 Full VRAM Yield"
                            : "Press [v] again to confirm L1 KV-Only Yield";
                    } else {
                        state.confirmYieldLevelPending = 0;
                        state.statusNotice = (lvl == 2) ? "Yielding full VRAM (L2)..." : "Yielding KV cache (L1)...";
                        {
                            std::lock_guard<std::mutex> lk(mu);
                            pendingAction = PendingActionKind::RuntimeYield;
                            pendingYieldLevel = lvl;
                        }
                        cv.notify_all();
                    }
                    dirty = true;
                    continue;
                }
                if (key == 'u' || key == 'U') {
                    state.confirmYieldLevelPending = 0;
                    state.statusNotice = "Resuming runtime...";
                    {
                        std::lock_guard<std::mutex> lk(mu);
                        pendingAction = PendingActionKind::RuntimeResume;
                        pendingLeaseId = snap.runtime.leaseId;
                    }
                    cv.notify_all();
                    dirty = true;
                    continue;
                }
                if (key == 'w' || key == 'W') {
                    state.confirmYieldLevelPending = 0;
                    state.statusNotice = "Flushing RAM state cache to disk...";
                    {
                        std::lock_guard<std::mutex> lk(mu);
                        pendingAction = PendingActionKind::CacheFlush;
                    }
                    cv.notify_all();
                    dirty = true;
                    continue;
                }
                if (key == 'l' || key == 'L' || key == 'x' || key == 'X') {
                    state.confirmYieldLevelPending = 0;
                    const int nEnt = static_cast<int>(snap.stateCache.entries.size());
                    if (nEnt > 0) {
                        const int sel = std::clamp(state.cacheSelectedIndex, 0, nEnt - 1);
                        const auto& entry = snap.stateCache.entries[static_cast<size_t>(sel)];
                        const bool isPin = (key == 'l' || key == 'L');
                        state.statusNotice = isPin
                            ? (std::string(entry.pinned ? "Unpinning #" : "Pinning #") + std::to_string(entry.id) + "...")
                            : ("Evicting #" + std::to_string(entry.id) + "...");
                        {
                            std::lock_guard<std::mutex> lk(mu);
                            pendingAction = isPin ? PendingActionKind::CachePin : PendingActionKind::CacheEvict;
                            pendingEntryId = entry.id;
                            pendingPinState = !entry.pinned;
                        }
                        cv.notify_all();
                    } else {
                        state.statusNotice = "No cache entry selected";
                    }
                    dirty = true;
                    continue;
                }
            }
            if (!HandleTuiKey(key, state, liveMode ? nullptr : &snap)) break;
            if (liveMode) {
                const int nCfg = static_cast<int>(snap.config.items.size());
                state.configSelectedIndex = nCfg > 0 ? std::clamp(state.configSelectedIndex, 0, nCfg - 1) : 0;
                const int nEnt = static_cast<int>(snap.stateCache.entries.size());
                state.cacheSelectedIndex = nEnt > 0 ? std::clamp(state.cacheSelectedIndex, 0, nEnt - 1) : 0;
                const int nReq = static_cast<int>(snap.recentRequests.size());
                state.requestSelectedIndex = nReq > 0 ? std::clamp(state.requestSelectedIndex, 0, nReq - 1) : 0;
                if (!state.logFollowTail) {
                    state.logScrollOffset = std::min(state.logScrollOffset, static_cast<int>(snap.logs.size()));
                }
                const bool wakeNow = (key == '4' || key == '5' || key == ' ' || key == 'p' || key == 'P');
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
