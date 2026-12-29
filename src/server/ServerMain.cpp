#include "server/HttpServer.hpp"
#include "server/EnvCatalog.hpp"
#include "server/ServerConfig.hpp"
#include "server/ServerLog.hpp"
#include "server/SystemTelemetry.hpp"
#include "server/TuiDashboard.hpp"
#include "server/TuiHttpClient.hpp"

#ifdef _WIN32
#include <Windows.h>
#else
#include <csignal>
#include <unistd.h>
#endif
#include <algorithm>
#include <atomic>
#include <charconv>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#ifndef AILA_WORKER_BUILD_ID
#error "The ordinary C++ server requires the expected Worker build identity"
#endif

namespace {

std::atomic<bool> stopRequested{false};

#ifndef _WIN32
void SignalStop(int) { stopRequested.store(true); }

void InstallSignalHandlers() {
    struct sigaction action {};
    action.sa_handler = SignalStop;
    sigemptyset(&action.sa_mask);
    sigaction(SIGINT, &action, nullptr);
    sigaction(SIGTERM, &action, nullptr);
    sigaction(SIGHUP, &action, nullptr);
    std::signal(SIGPIPE, SIG_IGN);
}
#else
BOOL WINAPI ConsoleControl(DWORD event) {
    if (event == CTRL_C_EVENT || event == CTRL_BREAK_EVENT || event == CTRL_CLOSE_EVENT ||
        event == CTRL_SHUTDOWN_EVENT) {
        stopRequested.store(true);
        return TRUE;
    }
    return FALSE;
}
#endif

void PrintTopUsage() {
    std::cout <<
        "AilaServer top [http://host:port] [options]\n"
        "Attach interactive Obsidian Monochrome TUI monitor to a running AilaServer.\n"
        "  [URL]                     Optional target URL (default: http://127.0.0.1:8080)\n"
        "  --attach, --url URL       Target AilaServer HTTP URL\n"
        "  --host ADDR               Target host (default: 127.0.0.1)\n"
        "  --port N                  Target port (default: 8080)\n"
        "  --api-key KEY             Bearer API key (or AILA_SERVER_API_KEY env)\n"
        "  --view NAME               Initial tab: 1/overview, 2/requests, 3/logs, 4/config\n"
        "  --compact, --tui-compact  Use compact 2-row bipolar header\n"
        "  --plain, --tui-plain      Disable ANSI colors & Unicode box drawing\n"
        "  --seam, --tui-seam MODE   Diagonal seam: block (default), smooth (Powerline), tri\n"
        "  --refresh-ms, --tui-refresh-ms N  Poll interval in ms, 50..5000 (250)\n"
        "  --demo                    Preview with synthetic telemetry instead of live attach\n"
        "  --dump WxH                Render single static snapshot frame and exit\n"
        "  --help, -h                Show this help\n";
}

std::string ReadEnvOrEmpty(const char* name) {
#ifdef _WIN32
    char* buf = nullptr;
    size_t len = 0;
    if (_dupenv_s(&buf, &len, name) != 0 || !buf) return {};
    std::string out(buf);
    std::free(buf);
    return out;
#else
    const char* v = std::getenv(name);
    return v ? std::string(v) : std::string();
#endif
}

aila::server::tui::TuiSeamMode ParseSeamModeOrThrow(std::string_view v) {
    if (v == "block") return aila::server::tui::TuiSeamMode::Block;
    if (v == "smooth" || v == "powerline") return aila::server::tui::TuiSeamMode::Powerline;
    if (v == "tri" || v == "triangle") return aila::server::tui::TuiSeamMode::Triangle;
    throw std::invalid_argument("Unknown seam mode (expected block, smooth, or tri): " + std::string(v));
}

uint64_t ParseStrictUnsigned(std::string_view v, uint64_t minVal, uint64_t maxVal, std::string_view flag) {
    if (v.empty()) throw std::invalid_argument("Empty value for " + std::string(flag));
    uint64_t out = 0;
    const auto rc = std::from_chars(v.data(), v.data() + v.size(), out);
    if (rc.ec != std::errc{} || rc.ptr != v.data() + v.size() || out < minVal || out > maxVal) {
        throw std::invalid_argument("Invalid " + std::string(flag) + " (expected " + std::to_string(minVal) + ".." + std::to_string(maxVal) + ")");
    }
    return out;
}

void ValidateCliApiKey(std::string_view key, std::string_view source) {
    if (key.size() > 512) throw std::invalid_argument(std::string(source) + " exceeds 512 bytes");
    for (unsigned char ch : key) {
        if (ch < 0x20u || ch == 0x7Fu) {
            throw std::invalid_argument(std::string(source) + " cannot contain control characters");
        }
    }
}

bool ParseWxH(std::string_view spec, int& cols, int& rows) {
    const size_t x = spec.find('x');
    if (x == std::string_view::npos) return false;
    const auto wSv = spec.substr(0, x);
    const auto hSv = spec.substr(x + 1);
    if (wSv.empty() || hSv.empty()) return false;
    int w = 0, h = 0;
    const auto rw = std::from_chars(wSv.data(), wSv.data() + wSv.size(), w);
    const auto rh = std::from_chars(hSv.data(), hSv.data() + hSv.size(), h);
    if (rw.ec != std::errc{} || rw.ptr != wSv.data() + wSv.size() ||
        rh.ec != std::errc{} || rh.ptr != hSv.data() + hSv.size() ||
        w < 40 || h < 16 || w > 400 || h > 200) {
        return false;
    }
    cols = w;
    rows = h;
    return true;
}

int RunTopSubcommand(int argc, char** argv) {
    aila::server::tui::TuiAppOptions tuiOpts;
    tuiOpts.demo = false;
    std::string host = "127.0.0.1";
    uint16_t port = 8080;
    bool explicitUrl = false;
    if (std::string envKey = ReadEnvOrEmpty("AILA_SERVER_API_KEY"); !envKey.empty()) {
        ValidateCliApiKey(envKey, "AILA_SERVER_API_KEY");
        tuiOpts.apiKey = std::move(envKey);
    }

    for (int i = 2; i < argc; ++i) {
        std::string_view arg(argv[i] ? argv[i] : "");
        std::string_view name = arg;
        std::string_view inlineVal;
        bool hasInline = false;
        if (arg.size() > 2 && arg[0] == '-' && arg[1] == '-') {
            const size_t eq = arg.find('=');
            if (eq != std::string_view::npos) {
                name = arg.substr(0, eq);
                inlineVal = arg.substr(eq + 1);
                hasInline = true;
            }
        }
        auto nextVal = [&](std::string_view flag) -> std::string_view {
            if (hasInline) return inlineVal;
            if (i + 1 >= argc) throw std::invalid_argument("Missing value for " + std::string(flag));
            return argv[++i] ? argv[i] : "";
        };

        if (name == "--help" || name == "-h") {
            PrintTopUsage();
            return 0;
        } else if (name == "--demo") {
            tuiOpts.demo = true;
        } else if (name == "--compact" || name == "--tui-compact") {
            tuiOpts.compactBanner = true;
        } else if (name == "--plain" || name == "--tui-plain") {
            tuiOpts.plainMode = true;
        } else if (name == "--seam" || name == "--tui-seam") {
            tuiOpts.seamMode = ParseSeamModeOrThrow(nextVal(name));
        } else if (name == "--attach" || name == "--url") {
            tuiOpts.serverUrl = std::string(nextVal(name));
            explicitUrl = true;
        } else if (name == "--host") {
            host = std::string(nextVal(name));
        } else if (name == "--port") {
            port = static_cast<uint16_t>(ParseStrictUnsigned(nextVal(name), 1, 65535, name));
        } else if (name == "--api-key") {
            const auto k = nextVal(name);
            ValidateCliApiKey(k, "--api-key");
            tuiOpts.apiKey = std::string(k);
        } else if (name == "--refresh-ms" || name == "--tui-refresh-ms") {
            tuiOpts.refreshMs = static_cast<int>(ParseStrictUnsigned(nextVal(name), 50, 5000, name));
        } else if (name == "--view") {
            const auto v = nextVal(name);
            if (v == "1" || v == "overview") tuiOpts.initialTab = aila::server::tui::TuiTab::Overview;
            else if (v == "2" || v == "requests") tuiOpts.initialTab = aila::server::tui::TuiTab::Requests;
            else if (v == "3" || v == "logs") tuiOpts.initialTab = aila::server::tui::TuiTab::Logs;
            else if (v == "4" || v == "config") tuiOpts.initialTab = aila::server::tui::TuiTab::Config;
            else throw std::invalid_argument("Unknown --view: " + std::string(v));
        } else if (name == "--dump") {
            const auto v = nextVal(name);
            if (!ParseWxH(v, tuiOpts.dumpCols, tuiOpts.dumpRows)) {
                throw std::invalid_argument("Invalid --dump geometry (expected WxH, e.g. 136x38)");
            }
            tuiOpts.dumpSnapshot = true;
        } else if (!arg.empty() && arg[0] != '-' && !explicitUrl) {
            tuiOpts.serverUrl = std::string(arg);
            explicitUrl = true;
        } else {
            throw std::invalid_argument("Unknown option for 'top': " + std::string(arg));
        }
    }

    if (!explicitUrl) {
        tuiOpts.serverUrl = aila::server::tui::MakeServerAttachEndpoint(host, port, tuiOpts.apiKey).url;
    }
    return aila::server::tui::RunTuiApp(tuiOpts);
}

int RunHttpServerWithOptionalTui(const aila::server::ServerOptions& options, bool* restartRequested) {
    // Warm up Linux Level Zero Sysman while single-threaded, before --tui
    // spawns serverThread or Drogon starts its event-loop threads.
    aila::server::PrewarmSystemTelemetry();
    if (!options.tui) {
        return aila::server::RunHttpServer(options, stopRequested, restartRequested);
    }

    aila::server::DefaultServerLog().SetStderrEnabled(false);
    int serverRc = 0;
    std::exception_ptr serverExc;
    bool localRestart = false;

    std::thread serverThread([&] {
        try {
            serverRc = aila::server::RunHttpServer(options, stopRequested, &localRestart);
        } catch (...) {
            serverExc = std::current_exception();
        }
        stopRequested.store(true);
    });

    struct ServerThreadGuard {
        std::thread& t;
        ~ServerThreadGuard() {
            stopRequested.store(true);
            aila::server::DefaultServerLog().SetStderrEnabled(true);
            if (t.joinable()) t.join();
        }
    } srvGuard{serverThread};

    aila::server::tui::TuiAppOptions tuiOpts;
    tuiOpts.demo = false;
    tuiOpts.serverUrl = aila::server::tui::MakeServerAttachEndpoint(options.host, options.port, options.apiKey).url;
    tuiOpts.apiKey = options.apiKey;
    tuiOpts.compactBanner = options.tuiCompact;
    tuiOpts.plainMode = options.tuiPlain;
    tuiOpts.seamMode = ParseSeamModeOrThrow(options.tuiSeam);
    tuiOpts.refreshMs = options.tuiRefreshMs;
    tuiOpts.externalStopRequested = &stopRequested;

    (void)aila::server::tui::RunTuiApp(tuiOpts);
    stopRequested.store(true);
    aila::server::DefaultServerLog().SetStderrEnabled(true);
    if (serverThread.joinable()) serverThread.join();

    if (serverExc) {
        std::rethrow_exception(serverExc);
    }
    if (restartRequested) {
        *restartRequested = localRestart;
    }
    if (!localRestart) {
        std::cout << "AilaServer shutdown " << (serverRc == 0 ? "complete" : "failed") << std::endl;
    }
    return serverRc;
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc >= 2 && std::string_view(argv[1] ? argv[1] : "") == "top") {
            return RunTopSubcommand(argc, argv);
        }

        const auto pristineEnv = aila::server::CaptureEnvironmentBlock();
        aila::server::ServerOptions options;
        options.expectedBuildId = AILA_WORKER_BUILD_ID;

        const auto parsed = aila::server::ParseServerCliArgs(argc, argv, options);
        if (parsed.helpRequested) {
            std::cout << aila::server::ServerCliUsage();
            return 0;
        }
        if (options.tui) {
            aila::server::DefaultServerLog().SetStderrEnabled(false);
        }
        aila::server::ResolveServerStartupOptions(parsed, options);

        if (!options.attachUrl.empty()) {
            aila::server::tui::TuiAppOptions tuiOpts;
            tuiOpts.demo = false;
            tuiOpts.serverUrl = options.attachUrl;
            tuiOpts.apiKey = options.apiKey;
            tuiOpts.compactBanner = options.tuiCompact;
            tuiOpts.plainMode = options.tuiPlain;
            tuiOpts.seamMode = ParseSeamModeOrThrow(options.tuiSeam);
            tuiOpts.refreshMs = options.tuiRefreshMs;
            return aila::server::tui::RunTuiApp(tuiOpts);
        }

        std::string priorityWarning;
        if (!aila::server::ApplyServerProcessPriority(options.processPriority, &priorityWarning)) {
            aila::server::DefaultServerLog().Warn("server", priorityWarning);
        } else if (options.processPriority != "normal") {
            aila::server::DefaultServerLog().Info(
                "server", "Applied process priority class: " + options.processPriority);
        }

        if (const auto nonStd = aila::server::CollectNonStandardEnvOverrides(options.env); !nonStd.empty()) {
            std::string summary;
            for (size_t i = 0; i < nonStd.size(); ++i) {
                if (i > 0) summary += ", ";
                summary += nonStd[i];
            }
            aila::server::DefaultServerLog().Info(
                "config", "Non-standard env overrides active: " + summary);
        }
        bool restartRequested = false;
#ifndef _WIN32
        InstallSignalHandlers();
        const int result = RunHttpServerWithOptionalTui(options, &restartRequested);
        if (restartRequested && result == 0) {
            const auto exePath = aila::server::CurrentServerExecutablePath();
            if (exePath.empty()) {
                std::cerr << "AilaServer: failed to resolve executable path for restart\n";
                return 1;
            }
            auto args = aila::server::BuildRestartArguments(
                exePath, options.workerExecutable, options.configFile,
                options.shutdownFile, options.reportFile,
                options.tui, options.tuiCompact, options.tuiPlain, options.tuiRefreshMs, options.tuiSeam);
            std::vector<char*> argvRestart;
            for (auto& arg : args) argvRestart.push_back(arg.data());
            argvRestart.push_back(nullptr);
            std::vector<char*> envRestart;
            for (const auto& entry : pristineEnv) envRestart.push_back(const_cast<char*>(entry.c_str()));
            envRestart.push_back(nullptr);
            std::cout.flush();
            std::cerr.flush();
            // Replace this process: same PID for systemd, fresh server state.
            ::execve(exePath.c_str(), argvRestart.data(), envRestart.data());
            std::cerr << "AilaServer: execve restart failed\n";
            return 1;
        }
        return result;
#else
        SetConsoleCtrlHandler(ConsoleControl, TRUE);
        const int result = RunHttpServerWithOptionalTui(options, &restartRequested);
        SetConsoleCtrlHandler(ConsoleControl, FALSE);

        if (restartRequested && result == 0) {
            const auto exePath = aila::server::CurrentServerExecutablePath();
            if (exePath.empty()) {
                std::cerr << "AilaServer: failed to resolve executable path for restart\n";
                return 1;
            }
            std::wstring cmdLine = aila::server::BuildRestartCommandLine(
                exePath, options.workerExecutable, options.configFile,
                options.shutdownFile, options.reportFile,
                options.tui, options.tuiCompact, options.tuiPlain, options.tuiRefreshMs, options.tuiSeam);
            STARTUPINFOW si{};
            si.cb = sizeof(si);
            PROCESS_INFORMATION pi{};
            const LPVOID envPtr = pristineEnv.empty() ? nullptr : const_cast<wchar_t*>(pristineEnv.data());
            if (!CreateProcessW(
                    exePath.c_str(),
                    cmdLine.data(),
                    nullptr,
                    nullptr,
                    TRUE,
                    CREATE_UNICODE_ENVIRONMENT,
                    envPtr,
                    nullptr,
                    &si,
                    &pi)) {
                std::cerr << "AilaServer: CreateProcessW restart failed (error=" << GetLastError() << ")\n";
                return 1;
            }
            CloseHandle(pi.hThread);
            if (options.tui) {
                // Keep parent alive waiting on interactive child so shell ReadLine does not contend for the console.
                SetConsoleCtrlHandler(nullptr, TRUE);
                WaitForSingleObject(pi.hProcess, INFINITE);
                DWORD childCode = 0;
                GetExitCodeProcess(pi.hProcess, &childCode);
                CloseHandle(pi.hProcess);
                return static_cast<int>(childCode);
            }
            CloseHandle(pi.hProcess);
            Sleep(100);
        }
        return result;
#endif
    } catch (const std::invalid_argument& error) {
        std::cerr << "AilaServer: " << error.what() << "\nTry 'AilaServer --help' for usage information.\n";
        return 1;
    } catch (const std::exception& error) {
        std::cerr << "AilaServer: " << error.what() << '\n';
        return 1;
    }
}
