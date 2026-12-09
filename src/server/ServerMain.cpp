#include "server/HttpServer.hpp"
#include "server/ServerConfig.hpp"

#ifdef _WIN32
#include <Windows.h>
#else
#include <csignal>
#include <unistd.h>
#endif
#include <atomic>
#include <iostream>
#include <stdexcept>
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

} // namespace

int main(int argc, char** argv) {
    try {
        const auto pristineEnv = aila::server::CaptureEnvironmentBlock();
        aila::server::ServerOptions options;
        options.expectedBuildId = AILA_WORKER_BUILD_ID;

        const auto parsed = aila::server::ParseServerCliArgs(argc, argv, options);
        if (parsed.helpRequested) {
            std::cout << aila::server::ServerCliUsage();
            return 0;
        }
        aila::server::ResolveServerStartupOptions(parsed, options);

        bool restartRequested = false;
#ifndef _WIN32
        InstallSignalHandlers();
        const int result = aila::server::RunHttpServer(options, stopRequested, &restartRequested);
        if (restartRequested && result == 0) {
            const auto exePath = aila::server::CurrentServerExecutablePath();
            if (exePath.empty()) {
                std::cerr << "AilaServer: failed to resolve executable path for restart\n";
                return 1;
            }
            auto args = aila::server::BuildRestartArguments(
                exePath, options.workerExecutable, options.configFile,
                options.shutdownFile, options.reportFile);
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
        const int result = aila::server::RunHttpServer(options, stopRequested, &restartRequested);
        SetConsoleCtrlHandler(ConsoleControl, FALSE);

        if (restartRequested && result == 0) {
            const auto exePath = aila::server::CurrentServerExecutablePath();
            if (exePath.empty()) {
                std::cerr << "AilaServer: failed to resolve executable path for restart\n";
                return 1;
            }
            std::wstring cmdLine = aila::server::BuildRestartCommandLine(
                exePath, options.workerExecutable, options.configFile,
                options.shutdownFile, options.reportFile);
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
