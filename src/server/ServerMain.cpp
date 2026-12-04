#include "server/HttpServer.hpp"
#include "server/ServerConfig.hpp"

#include <Windows.h>
#include <iostream>
#include <stdexcept>
#include <vector>

#ifndef AILA_WORKER_BUILD_ID
#error "The ordinary C++ server requires the expected Worker build identity"
#endif

namespace {

std::atomic<bool> stopRequested{false};

BOOL WINAPI ConsoleControl(DWORD event) {
    if (event == CTRL_C_EVENT || event == CTRL_BREAK_EVENT || event == CTRL_CLOSE_EVENT ||
        event == CTRL_SHUTDOWN_EVENT) {
        stopRequested.store(true);
        return TRUE;
    }
    return FALSE;
}

} // namespace

int main(int argc, char** argv) {
    try {
        const std::vector<wchar_t> pristineEnv = aila::server::CaptureEnvironmentBlock();
        aila::server::ServerOptions options;
        options.expectedBuildId = AILA_WORKER_BUILD_ID;

        const auto parsed = aila::server::ParseServerCliArgs(argc, argv, options);
        if (parsed.helpRequested) {
            std::cout << aila::server::ServerCliUsage();
            return 0;
        }
        aila::server::ResolveServerStartupOptions(parsed, options);

        bool restartRequested = false;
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
    } catch (const std::invalid_argument& error) {
        std::cerr << "AilaServer: " << error.what() << "\nTry 'AilaServer --help' for usage information.\n";
        return 1;
    } catch (const std::exception& error) {
        std::cerr << "AilaServer: " << error.what() << '\n';
        return 1;
    }
}
