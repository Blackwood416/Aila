#ifdef _WIN32
#include <Windows.h>
#include <shellapi.h>
#else
#include <spawn.h>
#include <sys/wait.h>
extern char** environ;
#endif

#include "server/HttpServer.hpp"
#include "server/HttpRouteRegistry.hpp"
#include "server/HttpServerHelpers.hpp"
#include "server/RequestRunner.hpp"
#include "server/ServerLog.hpp"
#include "WebUiAssets.hpp"
#include "utils/Win32Utf8.hpp"

#include <drogon/drogon.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace aila::server {
namespace {

namespace wire = ipc::v2;
using Clock = std::chrono::steady_clock;
using namespace std::chrono_literals;

constexpr size_t kMaxConnections = 128;

WebUiAssetProvider MakeWebUiAssetProvider() {
    WebUiAssetProvider provider;
    provider.isWebUiPath = [](std::string_view path) noexcept -> bool {
        return path == "/favicon.ico" || FindWebUiAsset(path) != nullptr;
    };
    const auto allPaths = AllWebUiAssetPaths();
    provider.routes.assign(allPaths.begin(), allPaths.end());
    provider.lookup = [](std::string_view path) -> std::optional<WebUiAssetView> {
        const auto* asset = FindWebUiAsset(path);
        if (!asset) return std::nullopt;
        return WebUiAssetView{asset->contentType, asset->body, asset->etag};
    };
    return provider;
}

} // namespace

int RunHttpServer(const ServerOptions& options,
                  std::atomic<bool>& stopRequested,
                  bool* restartRequested) {
    if (restartRequested) {
        *restartRequested = false;
    }
    if (options.host.empty() || std::any_of(options.host.begin(), options.host.end(), [](unsigned char ch) {
        return ch <= 0x20 || ch == 0x7f;
    })) {
        throw std::invalid_argument("Invalid --host");
    }
    if (options.memorySampleInterval < 0ms || options.memorySampleInterval > 60000ms ||
        (options.memorySampleInterval != 0ms && options.memorySampleInterval < 100ms)) {
        throw std::invalid_argument("--memory-sample-ms must be 0 or 100..60000");
    }
    if (options.enableWebUi && options.corsOrigin == "*") {
        throw std::invalid_argument(
            "Wildcard --cors-origin '*' cannot be used when WebUI is enabled; pass --no-webui or an explicit origin");
    }

    const auto initialLogLevel = TryParseLogLevel(options.logLevel).value_or(aila::LogLevel::Info);
    if (!options.logFile.empty()) {
        std::string fileErr;
        if (!DefaultServerLog().OpenFile(options.logFile, &fileErr)) {
            throw std::runtime_error(fileErr.empty() ? "Cannot open --log-file" : fileErr);
        }
    }
    InstallAilaLogBridge();
    InstallTrantorLogBridge();
    if (options.tui) {
        DefaultServerLog().SetStderrEnabled(false);
    }
    SyncLogLevelsToRuntime(initialLogLevel);

    const bool hasLlm = !options.modelDirectory.empty();
    const bool hasAsr = !options.asrModelDirectory.empty();
    const bool hasAlign = !options.alignModelDirectory.empty();
    const bool hasTts = !options.ttsModelDirectory.empty();
    const bool hasYolo = !options.yoloModelDirectory.empty();

    if (options.maxDecodeBatchSize < 1 || options.maxDecodeBatchSize > wire::kMaxDecodeBatchSize ||
        options.maxDecodeBatchSize > options.maxSessions) {
        throw std::invalid_argument("--decode-batch-size must be 1..4 and not exceed --sessions");
    }

    const auto* backendDesc = runtime::FindBackend(options.backend);
    const bool isDiffusionLlm = hasLlm && backendDesc != nullptr &&
        backendDesc->family == ModelFamily::DiffusionGemma;
    std::string llmCapability;
    if (hasLlm && !isDiffusionLlm) {
        llmCapability = wire::model_capability(options.backend, options.kvType);
        if (llmCapability.empty()) throw std::invalid_argument("Unsupported server backend: " + options.backend);
    }

    {
        std::string mods;
        auto addMod = [&](const char* name, bool on) {
            if (!on) return;
            if (!mods.empty()) mods += ',';
            mods += name;
        };
        addMod("llm", hasLlm);
        addMod("asr", hasAsr);
        addMod("align", hasAlign);
        addMod("tts", hasTts);
        addMod("yolo", hasYolo);
        DefaultServerLog().Info("server",
            "Starting AilaServer build=" + options.expectedBuildId +
            " listen=" + options.host + ":" + std::to_string(options.port) +
            " config=" + (options.persistentConfigLoaded ? "loaded" : "defaults") +
            "(" + options.configFile.u8string() + ")" +
            " model_id=" + options.modelId +
            " backend=" + options.backend +
            " kv_type=" + options.kvType +
            " modalities=[" + mods + "]" +
            " context=" + std::to_string(options.contextTokens) +
            " max_new_tokens=" + (options.maxNewTokens == 0 ? std::string("auto") : std::to_string(options.maxNewTokens)) +
            " sessions=" + std::to_string(options.maxSessions) +
            (options.WorkerCount() > 1
                ? (" dp_workers=" + std::to_string(options.WorkerCount()) +
                   " total_sessions=" + std::to_string(options.TotalMaxSessions()) +
                   " dp_devices=" + options.dpDevices)
                : std::string{}) +
            " decode_batch=" + std::to_string(options.maxDecodeBatchSize) +
            " reuse_sessions=" + (options.reuseSessions ? "1" : "0") +
            " log_level=" + CanonicalLogLevelName(initialLogLevel) +
            " env_overrides=" + std::to_string(options.appliedEnvCount));
        const auto ppEnvIt = options.env.find("AILA_PP_DEVICES");
        const bool hasPpMultiGpu = (ppEnvIt != options.env.end() && ppEnvIt->second.find(',') != std::string::npos) ||
            (std::getenv("AILA_PP_DEVICES") && std::strchr(std::getenv("AILA_PP_DEVICES"), ',') != nullptr);
        if (hasLlm && backendDesc != nullptr && backendDesc->supportsTwoChatCache &&
            !backendDesc->supportsContinuousBatching && options.maxSessions > 1 && !hasPpMultiGpu) {
            DefaultServerLog().Warn("server",
                "qwen4exp_nf4 does not support continuous decode batching: --sessions " +
                std::to_string(options.maxSessions) +
                " interleaves concurrent requests serially and reserves additional session VRAM "
                "(reducing GPU expert cache slots). For maximum single-GPU throughput or multi-chat "
                "prefix retention without concurrency overhead, prefer --sessions 1 (optionally with "
                "AILA_Q4E_TWO_CHAT_CACHE=1) or cap GPU residency via AILA_Q4E_RESIDENT_SESSIONS=1.");
        }
    }

    const uint32_t effectiveInitialContext = isDiffusionLlm
        ? std::min<uint32_t>(options.contextTokens, 2048)
        : options.contextTokens;
    const uint32_t initialMaxNewTokensCeiling = effectiveInitialContext > 1
        ? std::min<uint32_t>(wire::kExtendedMaxGeneratedTokensV2, effectiveInitialContext - 1)
        : 1;
    const int mediaLogLevel = std::max(0, static_cast<int>(initialLogLevel));

    auto runner = std::make_shared<RequestRunner>(options, initialMaxNewTokensCeiling);
    auto& app = drogon::app();
    app.setThreadNum(2);
    SyncLogLevelsToRuntime(initialLogLevel);
    app.disableSigtermHandling();
    app.enableGzip(false).enableBrotli(false).enableRequestStream(false);
    constexpr size_t kTransportMaxBodyBytes = 64 * 1024 * 1024;
    app.setClientMaxBodySize(kTransportMaxBodyBytes).setClientMaxMemoryBodySize(kTransportMaxBodyBytes);
    app.setMaxConnectionNum(kMaxConnections).setMaxConnectionNumPerIP(kMaxConnections);
    app.setIdleConnectionTimeout(0);
    app.setAfterAcceptSockOptCallback([runner](int descriptor) { runner->SocketOptions(descriptor); });
    app.setConnectionCallback([runner](const trantor::TcpConnectionPtr& connection) { runner->Connected(connection); });

    HttpRouteRegistry::RegisterRoutes(app, runner, options, stopRequested, MakeWebUiAssetProvider());

    std::mutex initSyncMutex;
    std::condition_variable initSyncCv;
    bool loopStarted = false;
    std::exception_ptr initException;
    std::atomic<bool> workerFaultExit{false};
    const auto exitOnFaultEnv = ReadProcessEnvUtf8("AILA_SERVER_EXIT_ON_WORKER_FAULT");
    const bool exitOnWorkerFault = exitOnFaultEnv &&
        (*exitOnFaultEnv == "1" || *exitOnFaultEnv == "true" || *exitOnFaultEnv == "TRUE");
    std::atomic<bool> appEnded{false}, shutdownSucceeded{false};

    app.registerBeginningAdvice([runner, &initSyncMutex, &initSyncCv, &loopStarted] {
        {
            std::lock_guard<std::mutex> lock(initSyncMutex);
            loopStarted = true;
        }
        initSyncCv.notify_all();
        const auto configSnap = runner->SnapshotConfig();
        const auto& opts = configSnap->options;
        DefaultServerLog().Info("server",
            "HTTP server bound on http://" + opts.host + ":" +
            std::to_string(opts.port) + " (initializing models)");
        if (opts.openBrowser && opts.enableWebUi) {
            const std::string urlUtf8 = BuildBrowserLaunchUrl(opts.host, opts.port);
#ifndef _WIN32
            std::thread([urlUtf8] {
                std::string program = "xdg-open";
                std::string url = urlUtf8;
                char* argv[] = {program.data(), url.data(), nullptr};
                pid_t pid = -1;
                if (posix_spawnp(&pid, "xdg-open", nullptr, nullptr, argv, environ) == 0) {
                    int status = 0;
                    (void)waitpid(pid, &status, 0);
                }
            }).detach();
#else
            const std::wstring urlW = aila::win32::utf8_to_wide(urlUtf8, false);
            if (!urlW.empty()) {
                ShellExecuteW(nullptr, L"open", urlW.c_str(), nullptr, nullptr, SW_SHOWNORMAL);
            }
#endif
        }
    });
    app.addListener(options.host, options.port);

    std::thread initThread;
    std::thread shutdownThread;
    try {
        runner->StartTelemetrySampling();
        initThread = std::thread([&] {
            runner->RunWorkerBootstrap(
                stopRequested, appEnded, initSyncMutex, initSyncCv, loopStarted,
                initException, mediaLogLevel, llmCapability);
        });

        shutdownThread = std::thread([&] {
            auto lastFaultCheck = Clock::now();
            int consecutiveDeadPolls = 0;
            while (!stopRequested.load() && !appEnded.load()) {
                if (!options.shutdownFile.empty()) {
                    std::error_code error;
                    if (std::filesystem::exists(options.shutdownFile, error)) stopRequested.store(true);
                }
                if (exitOnWorkerFault) {
                    const auto now = Clock::now();
                    if (now - lastFaultCheck >= 500ms) {
                        lastFaultCheck = now;
                        if (runner->IsReady() && !runner->IsStopping() && runner->LlmDomainDead()) {
                            if (++consecutiveDeadPolls >= 2) {
                                DefaultServerLog().Error("worker:llm",
                                    "LLM worker domain is faulted or closed; exiting for supervisor restart");
                                workerFaultExit.store(true);
                                stopRequested.store(true);
                            }
                        } else {
                            consecutiveDeadPolls = 0;
                        }
                    }
                }
                std::this_thread::sleep_for(25ms);
            }
            {
                std::unique_lock<std::mutex> lock(initSyncMutex);
                initSyncCv.wait(lock, [&] { return runner->IsInitDone(); });
            }
            DefaultServerLog().Info("server", "Shutdown requested; draining active requests and workers");
            runner->BeginShutdown();
            shutdownSucceeded.store(runner->FinishShutdown());
            if (!appEnded.load()) app.getLoop()->queueInLoop([&app] { app.quit(); });
        });
    } catch (...) {
        {
            std::lock_guard<std::mutex> lock(initSyncMutex);
            appEnded.store(true);
            stopRequested.store(true);
        }
        initSyncCv.notify_all();
        if (initThread.joinable()) initThread.join();
        if (shutdownThread.joinable()) shutdownThread.join();
        runner->StopMemorySampling();
        throw;
    }

    try { app.run(); }
    catch (...) {
        {
            std::lock_guard<std::mutex> lock(initSyncMutex);
            appEnded.store(true);
            stopRequested.store(true);
        }
        initSyncCv.notify_all();
        if (initThread.joinable()) initThread.join();
        if (shutdownThread.joinable()) shutdownThread.join();
        throw;
    }
    {
        std::lock_guard<std::mutex> lock(initSyncMutex);
        appEnded.store(true);
        stopRequested.store(true);
    }
    initSyncCv.notify_all();
    if (initThread.joinable()) initThread.join();
    if (shutdownThread.joinable()) shutdownThread.join();
    if (initException) {
        DefaultServerLog().CloseFile();
        std::rethrow_exception(initException);
    }

    const auto report = runner->Report();
    if (!options.reportFile.empty()) {
        if (!options.reportFile.parent_path().empty()) std::filesystem::create_directories(options.reportFile.parent_path());
        std::ofstream file(options.reportFile, std::ios::binary);
        file << JsonText(report) << '\n';
        file.close();
        if (!file) throw std::runtime_error("Could not write the server shutdown report");
    }
    const bool requestedRestart = runner->IsRestartRequested();
    if (requestedRestart && (!shutdownSucceeded.load() || workerFaultExit.load())) {
        DefaultServerLog().Warn("server",
            "AilaServer restart requested after degraded teardown (shutdownSucceeded=" +
            std::string(shutdownSucceeded.load() ? "true" : "false") +
            ", workerFaultExit=" + std::string(workerFaultExit.load() ? "true" : "false") +
            "); proceeding with restart handoff");
    }
    DefaultServerLog().Info("server",
        std::string("AilaServer shutdown ") + (shutdownSucceeded.load() ? "complete" : "failed"));
    DefaultServerLog().CloseFile();
    if (!options.tui) {
        std::cout << "AilaServer shutdown " << (shutdownSucceeded.load() ? "complete" : "failed") << std::endl;
    }
    if (restartRequested) {
        *restartRequested = requestedRestart;
    }
    return aila::server::detail::ResolveHttpServerExitCode(
        shutdownSucceeded.load(), workerFaultExit.load(), requestedRestart);
}

} // namespace aila::server
