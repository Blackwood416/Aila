#include "../TestCommon.hpp"
#include "base/GpuTopologyGuard.hpp"
#include "server/ChatCodec.hpp"
#include "server/EnvCatalog.hpp"
#include "server/HttpServer.hpp"
#include "server/HttpMediaParsers.hpp"
#include "server/HttpServerHelpers.hpp"
#include "server/MediaWorkerClient.hpp"
#include "server/RequestRunner.hpp"
#include "server/ModelWeightPrefetcher.hpp"
#include "server/RuntimeLifecycleController.hpp"
#include "server/SessionStateStore.hpp"
#include "base/SessionStateEnvelope.hpp"
#include "runtime/BackendCatalog.hpp"
#include "server/ServerConfig.hpp"
#include "server/ServerLog.hpp"
#include "server/ServerTelemetryCollector.hpp"
#include "server/SystemTelemetry.hpp"
#include "server/WorkerPool.hpp"
#include "server/ServerJson.hpp"
#include "utils/ModelSpec.hpp"

#ifdef _WIN32
#include <Windows.h>
#else
#include <cstdlib>
#include <string>
namespace {
// Windows CRT semantics: an empty value removes the variable.
inline int _putenv_s(const char* name, const char* value) {
    return (value == nullptr || *value == '\0') ? ::unsetenv(name) : ::setenv(name, value, 1);
}
inline std::string NarrowAscii(const wchar_t* text) {
    std::string out;
    for (; text && *text; ++text) out.push_back(static_cast<char>(*text));
    return out;
}
inline int _wputenv_s(const wchar_t* name, const wchar_t* value) {
    return _putenv_s(NarrowAscii(name).c_str(), NarrowAscii(value).c_str());
}
} // namespace
#endif
#include <json/json.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mutex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

// Fixture paths are written Windows-style; map them to native separators.
std::filesystem::path TestPath(const wchar_t* windowsPath) {
#ifdef _WIN32
    return std::filesystem::path(windowsPath);
#else
    std::string out;
    const wchar_t* p = windowsPath;
    if (p[0] && p[1] == L':') { out = "/"; p += 2; if (*p == L'\\') ++p; }
    for (; *p; ++p) out.push_back(*p == L'\\' ? '/' : static_cast<char>(*p));
    return std::filesystem::path(out);
#endif
}

void Expect(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error("Assertion failed: " + message);
    }
}

template <typename Fn>
void ExpectThrows(Fn&& fn, const std::string& message) {
    bool threw = false;
    try {
        fn();
    } catch (...) {
        threw = true;
    }
    if (!threw) {
        throw std::runtime_error("Expected exception: " + message);
    }
}

void TestServerLog() {
    using namespace aila::server;
    ServerLog log(3, false);
    log.SetLevel(aila::LogLevel::Debug);

    log.Verbose("server", "should be filtered");
    log.Debug("server", "dbg 1");
    log.Info("http", "inf 2\r\n");
    log.Warn("worker:llm", "wrn 3");
    log.Error("config", "err 4");

    uint64_t latest = 0;
    const auto all = log.Query(0, 10, std::nullopt, &latest);
    Expect(latest == 4, "Expected 4 accepted log entries (latest_seq=4)");
    Expect(all.size() == 3, "Ring buffer must retain last 3 entries");
    Expect(all[0].seq == 2 && all[0].level == "info" && all[0].source == "http" && all[0].message == "inf 2",
           "First retained entry mismatch");
    Expect(all[2].seq == 4 && all[2].level == "error" && all[2].source == "config",
           "Last retained entry mismatch");

    const auto sinceTwo = log.Query(2, 10, aila::LogLevel::Warning);
    Expect(sinceTwo.size() == 2, "since=2 & level>=warning should return 2 entries");
    Expect(sinceTwo[0].seq == 3 && sinceTwo[1].seq == 4, "Filtered seq mismatch");

    aila::test::ScopedTempDir tmpLogRoot("aila_server_log_test");
    const auto tmpLogDir = tmpLogRoot.path() / "logs";
    std::error_code ec;
    log.SetAllowedLogDirectory(tmpLogDir);
    std::string err;
    Expect(log.OpenFile(std::filesystem::path("aila_server_log_test.log"), &err), "OpenFile failed: " + err);
    log.Info("server", "disk line hello");
    log.CloseFile();

    const auto tmpFile = tmpLogDir / "aila_server_log_test.log";
    std::ifstream in(tmpFile, std::ios::binary);
    std::ostringstream ss;
    ss << in.rdbuf();
    in.close();
    const std::string content = ss.str();
    Expect(content.find("] [INFO] [server] disk line hello\n") != std::string::npos,
           "Log file line format mismatch: " + content);

    // Reject path traversal, subdirectories, and outside absolute paths.
    Expect(!log.OpenFile(std::filesystem::path("../escape.log"), &err), "OpenFile must reject '..' traversal");
    Expect(!log.OpenFile(std::filesystem::path("sub/nested.log"), &err), "OpenFile must reject subdirectories");
    Expect(!log.OpenFile(tmpLogRoot.path() / "outside_escape.log", &err),
           "OpenFile must reject absolute paths outside allowed log directory");
#ifndef _WIN32
    {
        const auto outsideTarget = tmpLogRoot.path() / "aila_symlink_target.log";
        const auto symlinkPath = tmpLogDir / "link.log";
        std::filesystem::create_symlink(outsideTarget, symlinkPath, ec);
        if (!ec) {
            Expect(!log.OpenFile(std::filesystem::path("link.log"), &err), "OpenFile must reject symlinks");
        }
    }
#endif

    Expect(TryParseLogLevel("VERBOSE") == aila::LogLevel::Verbose, "TryParseLogLevel verbose");
    Expect(TryParseLogLevel("warn") == aila::LogLevel::Warning, "TryParseLogLevel warn");
    Expect(!TryParseLogLevel("bogus").has_value(), "TryParseLogLevel invalid");
    Expect(ClampWorkerLogLevel(-5) == aila::LogLevel::Verbose, "ClampWorkerLogLevel low");
    Expect(ClampWorkerLogLevel(99) == aila::LogLevel::Error, "ClampWorkerLogLevel high");

    auto readFileText = [](const std::filesystem::path& p) {
        std::ifstream f(p, std::ios::binary);
        std::ostringstream buf;
        buf << f.rdbuf();
        return buf.str();
    };

    // Filtered levels must skip ring-buffer writes and observer callbacks.
    {
        ServerLog filterLog(16, false);
        filterLog.SetLevel(aila::LogLevel::Info);
        Expect(filterLog.Level() == aila::LogLevel::Info, "Expected atomic Level() == Info");
        std::atomic<int> observedCount{0};
        filterLog.SetObserver([&](const ServerLogEntry&) { observedCount.fetch_add(1, std::memory_order_relaxed); });

        filterLog.Verbose("http", "filtered verbose");
        filterLog.Debug("http", "filtered debug");
        uint64_t seqAfterFiltered = 999;
        const auto emptyEntries = filterLog.Query(0, 16, std::nullopt, &seqAfterFiltered);
        Expect(seqAfterFiltered == 0 && emptyEntries.empty(),
               "Filtered levels must not advance seq or populate ring buffer");
        Expect(observedCount.load(std::memory_order_relaxed) == 0,
               "Filtered levels must not invoke observer");

        filterLog.Info("http", "accepted info");
        uint64_t seqAfterInfo = 0;
        const auto infoEntries = filterLog.Query(0, 16, std::nullopt, &seqAfterInfo);
        Expect(seqAfterInfo == 1 && infoEntries.size() == 1 && infoEntries[0].message == "accepted info",
               "Accepted Info entry must be recorded in ring buffer");
        Expect(observedCount.load(std::memory_order_relaxed) == 1,
               "Accepted Info entry must invoke observer");
    }

    // Warning and Error entries must flush to disk immediately; CloseFile and destructor must flush buffered Info entries.
    {
        ServerLog flushLog(16, false);
        flushLog.SetLevel(aila::LogLevel::Info);
        flushLog.SetAllowedLogDirectory(tmpLogDir);
        const auto flushPath = tmpLogDir / "flush_policy.log";
        Expect(flushLog.OpenFile(std::filesystem::path("flush_policy.log"), &err),
               "OpenFile flush_policy.log failed: " + err);

        flushLog.Warn("server", "immediate warn flush");
        const std::string afterWarn = readFileText(flushPath);
        Expect(afterWarn.find("] [WARNING] [server] immediate warn flush\n") != std::string::npos,
               "Warning entry must flush to disk immediately: " + afterWarn);

        flushLog.Error("server", "immediate error flush");
        const std::string afterError = readFileText(flushPath);
        Expect(afterError.find("] [ERROR] [server] immediate error flush\n") != std::string::npos,
               "Error entry must flush to disk immediately: " + afterError);

        flushLog.Info("server", "buffered info flushed on close");
        flushLog.CloseFile();
        const std::string afterClose = readFileText(flushPath);
        Expect(afterClose.find("] [INFO] [server] buffered info flushed on close\n") != std::string::npos,
               "CloseFile must flush buffered Info entries: " + afterClose);
    }
    {
        const auto dtorPath = tmpLogDir / "dtor_flush.log";
        {
            ServerLog dtorLog(16, false);
            dtorLog.SetLevel(aila::LogLevel::Info);
            dtorLog.SetAllowedLogDirectory(tmpLogDir);
            Expect(dtorLog.OpenFile(std::filesystem::path("dtor_flush.log"), &err),
                   "OpenFile dtor_flush.log failed: " + err);
            dtorLog.Info("server", "buffered info flushed on destructor");
        }
        const std::string afterDtor = readFileText(dtorPath);
        Expect(afterDtor.find("] [INFO] [server] buffered info flushed on destructor\n") != std::string::npos,
               "ServerLog destructor must flush buffered Info entries: " + afterDtor);
    }

    // Concurrent Log, Query, and SetLevel threads must remain race-free and deadlock-free.
    {
        ServerLog concLog(256, false);
        concLog.SetLevel(aila::LogLevel::Info);
        concLog.SetAllowedLogDirectory(tmpLogDir);
        const auto concPath = tmpLogDir / "concurrent.log";
        Expect(concLog.OpenFile(std::filesystem::path("concurrent.log"), &err),
               "OpenFile concurrent.log failed: " + err);

        std::atomic<bool> done{false};
        constexpr int kWriterThreads = 4;
        constexpr int kMessagesPerThread = 200;
        std::vector<std::thread> writers;
        writers.reserve(kWriterThreads);
        for (int t = 0; t < kWriterThreads; ++t) {
            writers.emplace_back([&, t]() {
                for (int i = 0; i < kMessagesPerThread; ++i) {
                    concLog.Verbose("poll", "filtered verbose " + std::to_string(t) + ":" + std::to_string(i));
                    concLog.Info("worker", "msg " + std::to_string(t) + ":" + std::to_string(i));
                    if ((i % 50) == 0) {
                        concLog.Warn("worker", "warn " + std::to_string(t) + ":" + std::to_string(i));
                    }
                }
            });
        }

        std::atomic<bool> orderOk{true};
        std::thread reader([&]() {
            uint64_t lastSeen = 0;
            while (!done.load(std::memory_order_relaxed)) {
                uint64_t latestSeq = 0;
                const auto batch = concLog.Query(lastSeen, 64, std::nullopt, &latestSeq);
                uint64_t prevSeq = lastSeen;
                for (const auto& entry : batch) {
                    if (entry.seq <= prevSeq) {
                        orderOk.store(false, std::memory_order_relaxed);
                    }
                    prevSeq = entry.seq;
                }
                if (!batch.empty()) {
                    lastSeen = batch.back().seq;
                }
                (void)concLog.QueryJson(0, 16);
                (void)concLog.LatestEntry();
            }
        });

        std::thread levelToggler([&]() {
            while (!done.load(std::memory_order_relaxed)) {
                concLog.SetLevel(aila::LogLevel::Debug);
                concLog.SetLevel(aila::LogLevel::Info);
            }
        });

        for (auto& w : writers) {
            w.join();
        }
        done.store(true, std::memory_order_relaxed);
        reader.join();
        levelToggler.join();
        concLog.CloseFile();

        Expect(orderOk.load(std::memory_order_relaxed),
               "Concurrent Query must observe strictly increasing sequence numbers");
        uint64_t finalSeq = 0;
        const auto finalEntries = concLog.Query(0, 256, std::nullopt, &finalSeq);
        const uint64_t expectedMinSeq = static_cast<uint64_t>(kWriterThreads) * (kMessagesPerThread + (kMessagesPerThread / 50));
        Expect(finalSeq >= expectedMinSeq, "Concurrent writers dropped Info/Warn entries");
        Expect(finalEntries.size() == 256, "Concurrent ring buffer must remain bounded to capacity");

        const std::string concText = readFileText(concPath);
        Expect(concText.find("] [INFO] [worker] msg 0:0\n") != std::string::npos,
               "Concurrent log file missing expected Info entry");
        Expect(concText.find("] [WARNING] [worker] warn 0:0\n") != std::string::npos,
               "Concurrent log file missing expected Warning entry");
    }
}

void TestServerConfigAndEnv() {
    using namespace aila::server;
    PersistentServerConfig cfg;
    const std::string patch = R"({
        "immediate": {
            "log_level": "debug"
        },
        "restart_required": {
            "model": "",
            "yolo_model": "models/yolo26",
            "log_file": "server.log",
            "asr_max_seq": 2048,
            "tts_max_seq": 1024,
            "env": {
                "AILA_Q4E_MTP_WIDTH": "3",
                "ONEAPI_DEVICE_SELECTOR": "level_zero:0"
            }
        }
    })";
    const Json::Value root = ParseStrictConfigJson(patch);
    ConfigPresence presence;
    ApplyConfigPatch(root, cfg, 4096, false, &presence);
    Expect(presence.logLevel && cfg.immediate.logLevel == "debug", "log_level patch failed");
    Expect(presence.yoloModel && cfg.restartRequired.yoloModel == "models/yolo26", "yolo_model patch failed");
    Expect(presence.logFile && cfg.restartRequired.logFile == "server.log", "log_file patch failed");
    Expect(cfg.restartRequired.asrMaxSeq == 2048 && cfg.restartRequired.ttsMaxSeq == 1024, "max_seq patch failed");
    Expect(cfg.restartRequired.env.size() == 2 && cfg.restartRequired.env.at("ONEAPI_DEVICE_SELECTOR") == "level_zero:0", "env patch failed");

    // Empty all 4 models must fail when allowEmptyModel=false.
    PersistentServerConfig emptyModels;
    const Json::Value emptyPatch = ParseStrictConfigJson(R"({"restart_required":{"model":"","asr_model":"","tts_model":"","yolo_model":""}})");
    ExpectThrows([&] { ApplyConfigPatch(emptyPatch, emptyModels, 4096, false, nullptr); },
                 "All 4 models empty should fail");

    // Invalid env key containing '=' or whitespace must fail.
    PersistentServerConfig badEnv;
    badEnv.restartRequired.model = "m";
    const Json::Value badEnvPatch = ParseStrictConfigJson(R"({"restart_required":{"env":{"BAD=KEY":"1"}}})");
    ExpectThrows([&] { ApplyConfigPatch(badEnvPatch, badEnv, 4096, false, nullptr); },
                 "Env key with '=' must fail");

    // Loader, runtime-layer, passthrough, and unlisted env keys must be rejected in ApplyConfigPatch.
    for (const char* forbiddenKey : {
             "LD_PRELOAD",
             "LD_LIBRARY_PATH",
             "DYLD_INSERT_LIBRARIES",
             "XPTI_SUBSCRIBERS",
             "UR_L0_BATCH_SIZE",
             "ZES_ENABLE_SYSMAN",
             "ZET_ENABLE_PROGRAM_INSTRUMENTATION",
             "ZE_ENABLE_TRACING_LAYER",
             "OCL_ICD_FILENAMES",
             "PATH",
             "AILA_WORKER_ENV_PASSTHROUGH",
             "UNLISTED_CUSTOM_KEY",
         }) {
        const Json::Value forbiddenPatch = ParseStrictConfigJson(
            std::string(R"({"restart_required":{"env":{")") + forbiddenKey + R"(":"1"}}})");
        ExpectThrows([&] { ApplyConfigPatch(forbiddenPatch, badEnv, 4096, false, nullptr); },
                     std::string("Forbidden restart_required.env key must fail: ") + forbiddenKey);
    }

    // Disallowed log_file paths must be rejected in ApplyConfigPatch.
    for (const char* badLogPath : {
             "../escape.log",
             "subdir/server.log",
             "/tmp/outside_server.log",
         }) {
        const Json::Value badLogPatch = ParseStrictConfigJson(
            std::string(R"({"restart_required":{"log_file":")") + badLogPath + R"("}})");
        ExpectThrows([&] { ApplyConfigPatch(badLogPatch, badEnv, 4096, false, nullptr); },
                     std::string("Forbidden restart_required.log_file must fail: ") + badLogPath);
    }

    const Json::Value badLvPatch = ParseStrictConfigJson(R"({"immediate":{"log_level":"trace"}})");
    ExpectThrows([&] { ApplyConfigPatch(badLvPatch, badEnv, 4096, false, nullptr); },
                 "Invalid immediate.log_level must fail");

    const auto catalog = EnvCatalogToJson();
    Expect(catalog.isArray() && catalog.size() >= 70, "EnvCatalog must contain full catalog");
    bool foundSycl = false;
    bool foundQ3Graph = false;
    bool foundQ35Graph = false;
    bool foundQ35Offload = false;
    bool foundDgSteps = false;
    bool foundDead = false;
    for (const auto& item : catalog) {
        const std::string key = item["key"].asString();
        if (key == "SYCL_CACHE_PERSISTENT") {
            Expect(item["scrubbed"].asBool(), "SYCL_CACHE_PERSISTENT must be marked scrubbed");
            foundSycl = true;
        }
        if (key == "AILA_Q3_DECODE_GRAPH") foundQ3Graph = true;
        if (key == "AILA_Q35_DECODE_GRAPH") foundQ35Graph = true;
        if (key == "AILA_Q35_KV_OFFLOAD") foundQ35Offload = true;
        if (key == "AILA_DIFFUSION_STEPS") foundDgSteps = true;
        if (key == "AILA_LORA_DIR" || key == "AILA_TTS_STREAM_BATCH" ||
            key == "AILA_DECODE_CHUNK_SIZE" || key == "AILA_CHAT_TEMPLATE" ||
            key == "AILA_DEBUG_PROMPT_TEXT") {
            foundDead = true;
        }
    }
    Expect(foundSycl, "SYCL_CACHE_PERSISTENT missing from EnvCatalog");
    Expect(foundQ3Graph && foundQ35Graph && foundQ35Offload, "Qwen3/3.5 toggles missing from EnvCatalog");
    Expect(foundDgSteps, "AILA_DIFFUSION_STEPS missing from EnvCatalog");
    Expect(!foundDead, "Dead/CLI-only keys must not remain in EnvCatalog");

    // Precedence & passthrough test: configEnv must NEVER add keys to AILA_WORKER_ENV_PASSTHROUGH.
    _wputenv_s(L"AILA_Q4E_MTP_WIDTH", L"from_os");
    _wputenv_s(L"AILA_Q4E_MAX_SWAPS", L"");
    _wputenv_s(L"UR_TEST_V4_SCRUB", L"");
    _wputenv_s(L"AILA_WORKER_ENV_PASSTHROUGH", L"");
    const std::map<std::string, std::string> cfgEnv = {
        {"AILA_Q4E_MTP_WIDTH", "from_cfg"},
        {"AILA_Q4E_MAX_SWAPS", "6"},
        {"UR_TEST_V4_SCRUB", "1"},
    };
    const std::map<std::string, std::string> cliEnv = {
        {"AILA_Q4E_MTP_WIDTH", "from_cli"},
    };
    ApplyStartupEnvOverrides(cfgEnv, cliEnv);
    Expect(ReadProcessEnvUtf8("AILA_Q4E_MTP_WIDTH") == "from_cli", "--env must override OS and config");
    Expect(ReadProcessEnvUtf8("AILA_Q4E_MAX_SWAPS") == "6", "allowlisted config env must apply when unset in OS");
    Expect(!ReadProcessEnvUtf8("UR_TEST_V4_SCRUB").has_value(), "scrubbed config env key must not be applied");
    const auto pt = ReadProcessEnvUtf8("AILA_WORKER_ENV_PASSTHROUGH");
    Expect(!pt.has_value() || pt->find("UR_TEST_V4_SCRUB") == std::string::npos,
           "configEnv key must NEVER be auto-appended to AILA_WORKER_ENV_PASSTHROUGH");
    _wputenv_s(L"AILA_Q4E_MTP_WIDTH", L"");
    _wputenv_s(L"AILA_Q4E_MAX_SWAPS", L"");
    _wputenv_s(L"UR_TEST_V4_SCRUB", L"");
    _wputenv_s(L"AILA_WORKER_ENV_PASSTHROUGH", L"");
}

void TestMediaHelpers() {
    using namespace aila::server;

    const float samples[4] = {0.0f, 1.0f, -1.0f, 0.5f};
    const std::string wav = EncodePcm16WavFromFloat(samples, 4, 24000, 1);
    Expect(wav.size() == 44 + 8, "WAV byte size mismatch");
    Expect(wav.substr(0, 4) == "RIFF" && wav.substr(8, 4) == "WAVE", "Invalid RIFF/WAVE header");

    // Construct an IEEE float32 WAV and convert to PCM16 WAV and raw PCM.
    std::string fwav = wav;
    // Patch format tag to 3 (IEEE float), bitsPerSample to 32, data size to 16
    fwav.resize(44 + 16);
    fwav[20] = 3; fwav[21] = 0; // WAVE_FORMAT_IEEE_FLOAT
    fwav[34] = 32; fwav[35] = 0; // 32-bit
    uint32_t dataBytes = 16;
    uint32_t riffBytes = 36 + dataBytes;
    std::memcpy(&fwav[4], &riffBytes, 4);
    std::memcpy(&fwav[40], &dataBytes, 4);
    std::memcpy(&fwav[44], samples, 16);

    const std::string normWav = NormalizeWavBytesToPcm16(fwav, false);
    Expect(normWav == wav, "NormalizeWavBytesToPcm16 WAV output mismatch");
    const std::string rawPcm = NormalizeWavBytesToPcm16(fwav, true);
    Expect(rawPcm.size() == 8 && rawPcm == wav.substr(44), "NormalizeWavBytesToPcm16 raw PCM mismatch");

    std::string decoded;
    Expect(DecodeBase64Strict("SGVsbG8h", decoded) && decoded == "Hello!", "Base64 decode mismatch");
    Expect(DecodeBase64Strict("YWJj\n", decoded) && decoded == "abc", "Base64 whitespace mismatch");
    Expect(DecodeBase64Strict(" S G \t V s \r\n b G 8 h ", decoded) && decoded == "Hello!",
           "Base64 interleaved whitespace mismatch");
    Expect(DecodeBase64Strict("Zg==", decoded) && decoded == "f", "Base64 double-padding mismatch");
    Expect(DecodeBase64Strict("Zm8=", decoded) && decoded == "fo", "Base64 single-padding mismatch");
    Expect(DecodeBase64Strict("Zm8=\r\n \t", decoded) && decoded == "fo",
           "Base64 trailing whitespace after padding mismatch");
    Expect(DecodeBase64Strict("Z\ng=\t=", decoded) && decoded == "f",
           "Base64 whitespace inside padded quartet mismatch");
    Expect(!DecodeBase64Strict("", decoded), "Empty base64 must fail");
    Expect(!DecodeBase64Strict(" \t\r\n ", decoded), "Whitespace-only base64 must fail");
    Expect(!DecodeBase64Strict("!!!", decoded), "Invalid base64 must fail");
    Expect(!DecodeBase64Strict("SGVsbG8", decoded), "Unpadded non-quartet base64 must fail in strict mode");
    Expect(!DecodeBase64Strict("Zg==AAAA", decoded), "Trailing characters after padding must fail");
    Expect(!DecodeBase64Strict("Zm8= \n AAAA", decoded), "Trailing characters after padded whitespace must fail");
    Expect(!DecodeBase64Strict("Zm=8", decoded), "Padding in third char without fourth pad must fail");
    Expect(!DecodeBase64Strict("=AAA", decoded), "Leading padding must fail");
    Expect(!DecodeBase64Strict("A=AA", decoded), "Second-char padding must fail");
    Expect(!DecodeBase64Strict("====", decoded), "All-padding quartet must fail");
    Expect(!DecodeBase64Strict("SGVsbG8!", decoded), "Invalid char in valid-length base64 must fail");
    // Multi-chunk fast-path + slow-path transition test (> 768 output bytes)
    {
        std::string largeB64;
        largeB64.reserve(4096);
        for (int i = 0; i < 300; ++i) {
            largeB64 += "SGVsbG8h"; // 6 bytes each
            if (i == 150) largeB64 += "\r\n \t";
        }
        largeB64 += "Zm8="; // +2 bytes
        Expect(DecodeBase64Strict(largeB64, decoded) && decoded.size() == 300 * 6 + 2 &&
                   decoded.substr(0, 6) == "Hello!" && decoded.substr(decoded.size() - 2) == "fo",
               "Multi-chunk strict base64 decode mismatch");
    }

    const auto dets = ParseDetectionResultJson(
        R"({"detections":[{"x1":10.5,"y1":20.0,"x2":100.25,"y2":200.5,"confidence":0.9,"classId":0,"className":"person"}]})");
    Expect(dets.size() == 1 && dets[0].className == "person" && dets[0].classId == 0 &&
           std::abs(dets[0].confidence - 0.9f) < 1e-5f, "ParseDetectionResultJson mismatch");
}

void TestCliOpenAndRestartHelpers() {
    using namespace aila::server;

    ServerOptions opts;
    ConfigPresence presence;
    Expect(!opts.openBrowser, "openBrowser should default to false");
    Expect(TryApplyNoValueCliFlag("--open", opts, presence), "--open flag should be recognized");
    Expect(opts.openBrowser, "--open should set openBrowser=true");
    Expect(!presence.enableWebUi && !presence.warmup && !presence.mtp,
           "--open must not mark any persistent config field as provided");
    Expect(!TryApplyNoValueCliFlag("--unknown-flag", opts, presence), "Unknown flag must return false");

    Expect(BuildBrowserLaunchUrl("0.0.0.0", 8080) == "http://127.0.0.1:8080/", "0.0.0.0 browser URL mismatch");
    Expect(BuildBrowserLaunchUrl("::", 18095) == "http://127.0.0.1:18095/", ":: browser URL mismatch");
    Expect(BuildBrowserLaunchUrl("::1", 8080) == "http://[::1]:8080/", "::1 browser URL mismatch");
    Expect(BuildBrowserLaunchUrl("127.0.0.1", 9000) == "http://127.0.0.1:9000/", "loopback browser URL mismatch");

#ifdef _WIN32
    const std::wstring cmd = BuildRestartCommandLine(
        LR"(C:\Program Files\Aila\AilaServer.exe)",
        LR"(C:\Program Files\Aila\aila_runtime\AilaWorker.exe)",
        LR"(C:\Aila\aila-server.json)",
        LR"(C:\Aila\shutdown.flag)",
        LR"(C:\Aila\report.json)");
    Expect(cmd.find(LR"("C:\Program Files\Aila\AilaServer.exe")") == 0, "Exe path should be quoted");
    Expect(cmd.find(LR"(--worker "C:\Program Files\Aila\aila_runtime\AilaWorker.exe")") != std::wstring::npos,
           "Restart command line must include quoted --worker");
    Expect(cmd.find(LR"(--config C:\Aila\aila-server.json)") != std::wstring::npos,
           "Restart command line must include --config");
    Expect(cmd.find(L"--shutdown-file") != std::wstring::npos && cmd.find(L"--report") != std::wstring::npos,
           "Restart command line must preserve --shutdown-file and --report");
    Expect(cmd.find(L"--port") == std::wstring::npos && cmd.find(L"--host") == std::wstring::npos &&
           cmd.find(L"--model") == std::wstring::npos && cmd.find(L"--open") == std::wstring::npos,
           "Restart command line must omit --port/--host/--model/--open so saved config is authoritative");
    const std::wstring tuiCmd = BuildRestartCommandLine(
        LR"(C:\Program Files\Aila\AilaServer.exe)",
        LR"(C:\Program Files\Aila\aila_runtime\AilaWorker.exe)",
        LR"(C:\Aila\aila-server.json)",
        {}, {},
        true, true, true, 300, "smooth");
    Expect(tuiCmd.find(L"--tui ") != std::wstring::npos &&
           tuiCmd.find(L"--tui-compact") != std::wstring::npos &&
           tuiCmd.find(L"--tui-plain") != std::wstring::npos &&
           tuiCmd.find(L"--tui-refresh-ms 300") != std::wstring::npos &&
           tuiCmd.find(L"--tui-seam smooth") != std::wstring::npos,
           "Restart command line must preserve --tui flags and --tui-seam");

    _wputenv_s(L"AILA_TEST_PRISTINE_BEFORE", L"keep_me");
    _wputenv_s(L"AILA_TEST_PRISTINE_AFTER", L"");
    const auto block = CaptureEnvironmentBlock();
    _wputenv_s(L"AILA_TEST_PRISTINE_AFTER", L"mutated_later");
    Expect(block.size() >= 2 && block[block.size() - 1] == L'\0' && block[block.size() - 2] == L'\0',
           "Captured environment block must be double-NUL terminated");
    std::wstring joined;
    for (const wchar_t* p = block.data(); *p != L'\0'; p += wcslen(p) + 1) {
        joined.append(p);
        joined.push_back(L'\n');
    }
    Expect(joined.find(L"AILA_TEST_PRISTINE_BEFORE=keep_me\n") != std::wstring::npos,
           "Captured environment block missing pre-existing variable");
    Expect(joined.find(L"AILA_TEST_PRISTINE_AFTER=") == std::wstring::npos,
           "Captured environment block must not reflect later _wputenv_s mutations");
#else
    const auto args = BuildRestartArguments(
        "/opt/Aila Server/AilaServer",
        "/opt/Aila Server/aila_runtime/AilaWorker",
        "/srv/aila/aila-server.json",
        "/srv/aila/shutdown.flag",
        "/srv/aila/report.json");
    Expect(!args.empty() && args[0] == "/opt/Aila Server/AilaServer", "argv[0] must be the server path");
    auto hasPair = [&](const std::string& flag, const std::string& value) {
        for (size_t i = 0; i + 1 < args.size(); ++i)
            if (args[i] == flag && args[i + 1] == value) return true;
        return false;
    };
    Expect(hasPair("--worker", "/opt/Aila Server/aila_runtime/AilaWorker"), "Restart argv must include --worker");
    Expect(hasPair("--config", "/srv/aila/aila-server.json"), "Restart argv must include --config");
    Expect(hasPair("--shutdown-file", "/srv/aila/shutdown.flag") && hasPair("--report", "/srv/aila/report.json"),
           "Restart argv must preserve --shutdown-file and --report");
    for (const auto& arg : args)
        Expect(arg != "--port" && arg != "--host" && arg != "--model" && arg != "--open",
               "Restart argv must omit --port/--host/--model/--open so saved config is authoritative");
    const auto tuiArgs = BuildRestartArguments(
        "/opt/Aila/AilaServer",
        "/opt/Aila/AilaWorker",
        "/srv/aila/aila-server.json",
        {}, {},
        true, true, true, 300, "smooth");
    auto hasFlag = [&](const std::string& f) {
        for (const auto& a : tuiArgs) if (a == f) return true;
        return false;
    };
    auto hasTuiPair = [&](const std::string& flag, const std::string& value) {
        for (size_t i = 0; i + 1 < tuiArgs.size(); ++i)
            if (tuiArgs[i] == flag && tuiArgs[i + 1] == value) return true;
        return false;
    };
    Expect(hasFlag("--tui") && hasFlag("--tui-compact") && hasFlag("--tui-plain") &&
           hasTuiPair("--tui-refresh-ms", "300") && hasTuiPair("--tui-seam", "smooth"),
           "Restart argv must preserve --tui flags and --tui-seam");

    _wputenv_s(L"AILA_TEST_PRISTINE_BEFORE", L"keep_me");
    _wputenv_s(L"AILA_TEST_PRISTINE_AFTER", L"");
    const auto block = CaptureEnvironmentBlock();
    _wputenv_s(L"AILA_TEST_PRISTINE_AFTER", L"mutated_later");
    bool sawBefore = false, sawAfter = false;
    for (const auto& entry : block) {
        if (entry == "AILA_TEST_PRISTINE_BEFORE=keep_me") sawBefore = true;
        if (entry.rfind("AILA_TEST_PRISTINE_AFTER=", 0) == 0) sawAfter = true;
    }
    Expect(sawBefore, "Captured environment missing pre-existing variable");
    Expect(!sawAfter, "Captured environment must not reflect later mutations");
#endif
    _wputenv_s(L"AILA_TEST_PRISTINE_BEFORE", L"");
    _wputenv_s(L"AILA_TEST_PRISTINE_AFTER", L"");

    {
        ServerOptions mutexOpts;
        const auto parsed = ParseServerCliArgs(std::vector<std::string>{"--tui", "--no-webui"}, mutexOpts);
        bool threw = false;
        try {
            ResolveServerStartupOptions(parsed, mutexOpts);
        } catch (const std::invalid_argument& e) {
            threw = std::string(e.what()).find("--tui") != std::string::npos;
        }
        Expect(threw, "--tui + --no-webui must fail validation in ResolveServerStartupOptions");
    }
}

void TestCorsAndApiKeyAuth() {
    using namespace aila::server;

    // Constant-time equality and Bearer header parsing.
    Expect(ConstantTimeEqual("", ""), "ConstantTimeEqual empty");
    Expect(ConstantTimeEqual("secret-123", "secret-123"), "ConstantTimeEqual match");
    Expect(!ConstantTimeEqual("secret-123", "secret-124"), "ConstantTimeEqual same-len mismatch");
    Expect(!ConstantTimeEqual("secret", "secret-123"), "ConstantTimeEqual shorter");
    Expect(!ConstantTimeEqual("secret-123", "secret"), "ConstantTimeEqual longer");

    Expect(ExtractBearerToken("Bearer abc-123") == std::optional<std::string_view>{"abc-123"}, "Bearer exact");
    Expect(ExtractBearerToken("  bearer   abc-123  ") == std::optional<std::string_view>{"abc-123"}, "Bearer trim/case");
    Expect(!ExtractBearerToken("Basic abc-123").has_value(), "Basic scheme rejected");
    Expect(!ExtractBearerToken("Bearer   ").has_value(), "Empty bearer rejected");
    Expect(!ExtractBearerToken("Bearertoken").has_value(), "Missing space after Bearer rejected");
    Expect(IsAuthorizedBearerHeader("", ""), "Empty expected key allows unauthenticated");
    Expect(IsAuthorizedBearerHeader("Bearer topsecret", "topsecret"), "Matching Bearer authorized");
    Expect(!IsAuthorizedBearerHeader("Bearer wrong", "topsecret"), "Wrong Bearer rejected");
    Expect(!IsAuthorizedBearerHeader("", "topsecret"), "Missing header rejected");

    // Validation helpers.
    Expect(IsValidCorsOrigin("*") && IsCorsEnabled("*"), "* CORS valid and enabled");
    Expect(IsValidCorsOrigin("http://localhost:3000") && IsCorsEnabled("http://localhost:3000"), "Origin CORS valid");
    Expect(IsValidCorsOrigin("none") && !IsCorsEnabled("none"), "none disables CORS");
    Expect(IsValidCorsOrigin("OFF") && !IsCorsEnabled("OFF"), "OFF disables CORS");
    Expect(!IsValidCorsOrigin("") && !IsValidCorsOrigin("http://bad origin") && !IsValidCorsOrigin("http://bad\n"),
           "Invalid CORS origins rejected");
    Expect(IsAuthorizedRequest("", "", ""), "Empty expectedApiKey allows all");
    Expect(IsAuthorizedRequest("Bearer secret123", "", "secret123"), "Valid Bearer accepted");
    Expect(!IsAuthorizedRequest("Bearer wrong", "", "secret123"), "Wrong Bearer rejected");
    Expect(!IsAuthorizedRequest("", "", "secret123"), "Missing auth rejected when key set");
    Expect(IsAuthorizedRequest("", "secret123", "secret123"), "Valid X-API-Key accepted when Authorization omitted");
    Expect(IsAuthorizedRequest("", "  secret123  ", "secret123"), "Trimmed X-API-Key accepted");
    Expect(!IsAuthorizedRequest("", "wrong", "secret123"), "Wrong X-API-Key rejected");
    Expect(!IsAuthorizedRequest("Bearer wrong", "secret123", "secret123"),
           "Wrong Authorization must not fall back to X-API-Key");
    Expect(IsValidApiKey("") && IsValidApiKey("sk-aila-123"), "Valid API keys accepted");
    Expect(!IsValidApiKey("bad\nkey") && !IsValidApiKey("bad\rkey") && !IsValidApiKey(std::string_view("bad\0key", 7)),
           "Control chars in API key rejected");

    // CLI value flag parsing.
    ServerOptions opts;
    ConfigPresence cli;
    Expect(opts.corsOrigin == "none" && opts.apiKey.empty(), "ServerOptions CORS/API key defaults");

    // Host, Origin, and CORS attachment policy helpers.
    Expect(IsAllowedHostHeader("127.0.0.1:8080", "127.0.0.1", 8080), "Matching IPv4 Host allowed");
    Expect(IsAllowedHostHeader("localhost:8080", "127.0.0.1", 8080), "Loopback alias Host allowed");
    Expect(IsAllowedHostHeader("[::1]:8080", "127.0.0.1", 8080), "IPv6 loopback alias Host allowed");
    Expect(IsAllowedHostHeader("127.0.0.1:8080", "::1", 8080), "IPv4 loopback alias allowed on ::1 bind");
    Expect(IsAllowedHostHeader("lan.example:8080", "0.0.0.0", 8080), "Custom Host allowed on 0.0.0.0 wildcard bind");
    Expect(IsAllowedHostHeader("lan.example:8080", "::", 8080), "Custom Host allowed on :: wildcard bind");
    Expect(!IsAllowedHostHeader("lan.example:9999", "0.0.0.0", 8080), "Mismatched port rejected on 0.0.0.0 wildcard bind");
    Expect(!IsAllowedHostHeader("127.0.0.1:9999", "127.0.0.1", 8080), "Mismatched port Host rejected");
    Expect(!IsAllowedHostHeader("evil.example:8080", "127.0.0.1", 8080), "Foreign Host rejected");
    Expect(!IsAllowedHostHeader("rebind.invalid:8080", "127.0.0.1", 8080), "DNS rebinding Host rejected");
    Expect(!IsAllowedHostHeader("", "127.0.0.1", 8080), "Empty Host rejected");

    // Path-scoped Host header validation (blocks DNS rebinding across read-only admin,
    // health, /v1/* inference/media, and WebUI routes; keeps /healthz host-agnostic).
    Expect(!RequiresHostHeaderValidation("/healthz"), "/healthz remains exempt for minimal liveness probes");
    Expect(IsHostHeaderAllowedForPath("/healthz", "rebind.invalid:8080", "127.0.0.1", 8080),
           "/healthz allows foreign Host for liveness probes");
    for (const std::string_view protectedPath : {
             std::string_view("/api/config"),
             std::string_view("/api/logs"),
             std::string_view("/api/telemetry"),
             std::string_view("/api/restart"),
             std::string_view("/api/cache/lock"),
             std::string_view("/health"),
             std::string_view("/v1/models"),
             std::string_view("/v1/chat/completions"),
             std::string_view("/v1/completions"),
             std::string_view("/v1/audio/transcriptions"),
             std::string_view("/"),
             std::string_view("/app.js"),
         }) {
        Expect(RequiresHostHeaderValidation(protectedPath),
               std::string("Host validation required for ") + std::string(protectedPath));
        Expect(!IsHostHeaderAllowedForPath(protectedPath, "rebind.invalid:8080", "127.0.0.1", 8080),
               std::string("Foreign Host rejected on ") + std::string(protectedPath));
        Expect(IsHostHeaderAllowedForPath(protectedPath, "127.0.0.1:8080", "127.0.0.1", 8080),
               std::string("127.0.0.1 Host allowed on ") + std::string(protectedPath));
        Expect(IsHostHeaderAllowedForPath(protectedPath, "localhost:8080", "127.0.0.1", 8080),
               std::string("localhost Host allowed on ") + std::string(protectedPath));
        Expect(IsHostHeaderAllowedForPath(protectedPath, "[::1]:8080", "127.0.0.1", 8080),
               std::string("[::1] Host allowed on ") + std::string(protectedPath));
        Expect(IsHostHeaderAllowedForPath(protectedPath, "lan.example:8080", "0.0.0.0", 8080),
               std::string("Wildcard 0.0.0.0 allows custom Host on ") + std::string(protectedPath));
        Expect(IsHostHeaderAllowedForPath(protectedPath, "lan.example:8080", "::", 8080),
               std::string("Wildcard :: allows custom Host on ") + std::string(protectedPath));
    }

    Expect(IsAllowedOriginHeader("http://127.0.0.1:8080", "127.0.0.1", 8080, "none", true), "Same-origin allowed");
    Expect(!IsAllowedOriginHeader("https://evil.example", "127.0.0.1", 8080, "none", true), "Foreign Origin rejected");
    Expect(!IsAllowedOriginHeader("null", "127.0.0.1", 8080, "none", true), "Null Origin rejected");
    Expect(IsAllowedOriginHeader("http://localhost:5173", "127.0.0.1", 8080, "http://localhost:5173", true),
           "Allowlisted explicit Origin allowed");
    Expect(!IsAllowedOriginHeader("https://evil.example", "127.0.0.1", 8080, "*", true),
           "Wildcard CORS must never allow foreign Origin on admin endpoints");
    Expect(!ShouldAttachCorsHeaders("/v1/models", "none", "https://evil.example", "127.0.0.1", 8080),
           "Default 'none' omits CORS headers");
    Expect(!ShouldAttachCorsHeaders("/api/config", "*", "https://evil.example", "127.0.0.1", 8080),
           "Wildcard CORS must never attach to /api/config");
    Expect(!ShouldAttachCorsHeaders("/api/restart", "*", "https://evil.example", "127.0.0.1", 8080),
           "Wildcard CORS must never attach to /api/restart");
    Expect(ShouldAttachCorsHeaders("/v1/models", "*", "https://client.example", "127.0.0.1", 8080),
           "Wildcard CORS attaches to /v1/models when explicitly enabled");

    // Wildcard bind (0.0.0.0 and ::) must compare Origin against the request Host header.
    Expect(!IsAllowedOriginHeader("http://untrusted.invalid:8080", "0.0.0.0", 8080, "none", true, "127.0.0.1:8080"),
           "Wildcard IPv4 bind must reject mismatched Origin vs Host");
    Expect(!IsAllowedOriginHeader("http://untrusted.invalid:8080", "::", 8080, "none", true, "127.0.0.1:8080"),
           "Wildcard IPv6 bind must reject mismatched Origin vs Host");
    Expect(!IsAllowedOriginHeader("http://untrusted.invalid:8080", "0.0.0.0", 8080, "none", true, ""),
           "Wildcard IPv4 bind must reject empty Host header");
    Expect(!IsAllowedOriginHeader("http://untrusted.invalid:8080", "::", 8080, "none", true, "bad host"),
           "Wildcard IPv6 bind must reject malformed Host header");
    Expect(!IsAllowedOriginHeader("http://untrusted.invalid:8080", "0.0.0.0", 8080, "none", true, "0.0.0.0:8080"),
           "Wildcard bind must not treat Host 0.0.0.0 as wildcard for foreign Origin");
    Expect(!IsAllowedOriginHeader("http://192.168.1.50:8080", "0.0.0.0", 8080, "none", true, "192.168.1.50:9090"),
           "Wildcard bind must reject mismatched Host port");
    Expect(IsAllowedOriginHeader("http://192.168.1.50:8080", "0.0.0.0", 8080, "none", true, "192.168.1.50:8080"),
           "Wildcard IPv4 bind allows matching LAN Origin and Host");
    Expect(IsAllowedOriginHeader("http://192.168.1.50:8080", "::", 8080, "none", true, "192.168.1.50:8080"),
           "Wildcard IPv6 bind allows matching LAN Origin and Host");
    Expect(IsAllowedOriginHeader("http://localhost:8080", "0.0.0.0", 8080, "none", true, "127.0.0.1:8080"),
           "Wildcard bind allows loopback equivalence between Origin and Host");
    Expect(IsAllowedOriginHeader("http://[::1]:8080", "::", 8080, "none", true, "[::1]:8080"),
           "Wildcard IPv6 bind allows matching IPv6 loopback Origin and Host");
    Expect(!ShouldAttachCorsHeaders("/api/config", "http://localhost:5173", "http://untrusted.invalid:8080",
                                    "0.0.0.0", 8080, "127.0.0.1:8080"),
           "Wildcard bind omits CORS headers for mismatched Origin vs Host");
    Expect(ShouldAttachCorsHeaders("/api/config", "http://localhost:5173", "http://localhost:5173",
                                   "0.0.0.0", 8080, "127.0.0.1:8080"),
           "Wildcard bind attaches CORS headers for explicitly allowlisted Origin");

    // Wildcard cors_origin '*' must be rejected when enable_webui is true, allowed when false.
    {
        PersistentServerConfig wildcardCfg;
        wildcardCfg.restartRequired.model = "models/qwen3";
        const Json::Value badWildcard = ParseStrictConfigJson(R"({"restart_required":{"cors_origin":"*","enable_webui":true}})");
        ExpectThrows([&] { ApplyConfigPatch(badWildcard, wildcardCfg, 4096, false, nullptr); },
                     "Wildcard cors_origin '*' with enable_webui=true must fail");
        const Json::Value okWildcard = ParseStrictConfigJson(R"({"restart_required":{"cors_origin":"*","enable_webui":false}})");
        ApplyConfigPatch(okWildcard, wildcardCfg, 4096, false, nullptr);
        Expect(wildcardCfg.restartRequired.corsOrigin == "*" && !wildcardCfg.restartRequired.enableWebUi,
               "Wildcard cors_origin '*' with enable_webui=false should succeed");
    }
    Expect(TryApplyValueCliFlag("--cors-origin", "https://webui.local", opts, cli), "--cors-origin handled");
    Expect(cli.corsOrigin && opts.corsOrigin == "https://webui.local", "--cors-origin stored");
    Expect(TryApplyValueCliFlag("--api-key", "cli-secret", opts, cli), "--api-key handled");
    Expect(cli.apiKey && opts.apiKey == "cli-secret", "--api-key stored");
    Expect(TryApplyValueCliFlag("--api-key", "", opts, cli) && opts.apiKey.empty(), "Explicit empty --api-key disables auth");
    Expect(!TryApplyValueCliFlag("--unknown-opt", "val", opts, cli), "Unknown flag returns false");
    ExpectThrows([&] { TryApplyValueCliFlag("--cors-origin", "bad\r\n", opts, cli); }, "--cors-origin CR/LF rejected");
    ExpectThrows([&] { TryApplyValueCliFlag("--api-key", "bad\nkey", opts, cli); }, "--api-key LF rejected");
    ExpectThrows([&] { TryApplyValueCliFlag("--api-key", std::string_view("bad\0key", 7), opts, cli); }, "--api-key NUL rejected");

    // Config patch, persistence JSON, and BuildApiConfigPayload secret masking.
    PersistentServerConfig active;
    active.restartRequired.model = "models/qwen3";
    PersistentServerConfig saved = active;

    const Json::Value setPatch = ParseStrictConfigJson(R"({
        "restart_required": {
            "cors_origin": "http://127.0.0.1:5173",
            "api_key": "super-secret-token-xyz"
        }
    })");
    ApplyConfigPatch(setPatch, saved, 4096, false, nullptr);
    Expect(saved.restartRequired.corsOrigin == "http://127.0.0.1:5173", "cors_origin patch");
    Expect(saved.restartRequired.apiKey == "super-secret-token-xyz", "api_key patch");
    Expect(ToJson(saved)["restart_required"]["api_key"].asString() == "super-secret-token-xyz",
           "ToJson preserves api_key for disk persistence");

    const Json::Value apiPayload = BuildApiConfigPayload(
        std::filesystem::path(L"C:\\Aila\\aila-server.json"),
        true, true, active, saved, 32768, 4096);
    Expect(!apiPayload["active"]["restart_required"].isMember("api_key"),
           "BuildApiConfigPayload must omit active api_key");
    Expect(!apiPayload["saved"]["restart_required"].isMember("api_key"),
           "BuildApiConfigPayload must omit saved api_key");
    Expect(!apiPayload["active"]["restart_required"]["api_key_configured"].asBool(),
           "active api_key_configured must be false");
    Expect(apiPayload["saved"]["restart_required"]["api_key_configured"].asBool(),
           "saved api_key_configured must be true");
    Json::StreamWriterBuilder writer;
    writer["indentation"] = "";
    const std::string apiJsonText = Json::writeString(writer, apiPayload);
    Expect(apiJsonText.find("super-secret-token-xyz") == std::string::npos,
           "BuildApiConfigPayload must never emit plaintext API key");
    Expect(apiPayload["limits"]["max_vision_images"].asUInt() == 8u,
           "Default BuildApiConfigPayload max_vision_images must conservatively be 8");
    Expect(apiPayload["limits"]["min_stream_stall_ms"].asUInt64() == 100u &&
           apiPayload["limits"]["max_stream_stall_ms"].asUInt64() == 300000u &&
           apiPayload["limits"]["min_stream_buffer_bytes"].asUInt64() == 32768u &&
           apiPayload["limits"]["max_stream_buffer_bytes"].asUInt64() == 16u * 1024u * 1024u,
           "BuildApiConfigPayload must expose authoritative stream stall/buffer limits");
    const Json::Value expandedVisionPayload = BuildApiConfigPayload(
        std::filesystem::path(L"C:\\Aila\\aila-server.json"),
        true, true, active, saved, 32768, 4096, 16u);
    Expect(expandedVisionPayload["limits"]["max_vision_images"].asUInt() == 16u,
           "BuildApiConfigPayload must expose negotiated max_vision_images=16");

    // Omitting api_key in patch must preserve existing key.
    const Json::Value preservePatch = ParseStrictConfigJson(R"({"immediate":{"max_new_tokens":512}})");
    ApplyConfigPatch(preservePatch, saved, 4096, false, nullptr);
    Expect(saved.restartRequired.apiKey == "super-secret-token-xyz", "Omitting api_key preserves existing key");

    // Empty api_key in patch must clear existing key.
    const Json::Value clearPatch = ParseStrictConfigJson(R"({"restart_required":{"api_key":""}})");
    ApplyConfigPatch(clearPatch, saved, 4096, false, nullptr);
    Expect(saved.restartRequired.apiKey.empty(), "Empty api_key clears existing key");

    // Control characters in config patch must fail.
    const Json::Value badPatch = ParseStrictConfigJson(R"({"restart_required":{"api_key":"bad\nsecret"}})");
    ExpectThrows([&] { ApplyConfigPatch(badPatch, saved, 4096, false, nullptr); },
                 "Control chars in restart_required.api_key must fail");
}

void TestActiveEnvEffectiveCatalogAllowlist() {
    using namespace aila::server;

    struct ScopedEnvRestore {
        std::string key;
        std::optional<std::string> prev;
        explicit ScopedEnvRestore(std::string k) : key(std::move(k)), prev(ReadProcessEnvUtf8(key)) {}
        ~ScopedEnvRestore() {
            if (prev.has_value()) {
                SetProcessEnvUtf8(key, *prev);
            } else {
                UnsetProcessEnvUtf8(key);
            }
        }
    };

    const ScopedEnvRestore restoreSecret("AILA_TEST_HOST_SECRET");
    const ScopedEnvRestore restoreActiveSecret("AILA_TEST_ACTIVE_HOST_SECRET");
    const ScopedEnvRestore restoreApiKey("AILA_SERVER_API_KEY");
    const ScopedEnvRestore restoreCataloged("AILA_LOG_LEVEL");

    Expect(SetProcessEnvUtf8("AILA_TEST_HOST_SECRET", "host-secret-value-42"),
           "Set uncataloged host secret env var");
    Expect(SetProcessEnvUtf8("AILA_TEST_ACTIVE_HOST_SECRET", "active-host-secret-84"),
           "Set active uncataloged host secret env var");
    Expect(SetProcessEnvUtf8("AILA_SERVER_API_KEY", "env-api-key-secret-99"),
           "Set AILA_SERVER_API_KEY host env var");
    Expect(SetProcessEnvUtf8("AILA_LOG_LEVEL", "debug"),
           "Set cataloged AILA_LOG_LEVEL host env var");

    PersistentServerConfig active;
    active.restartRequired.model = "models/qwen3";
    active.restartRequired.env["AILA_TEST_ACTIVE_HOST_SECRET"] = "configured-active-placeholder";
    PersistentServerConfig saved = active;

    const Json::Value uncatalogedEnvPatch = ParseStrictConfigJson(R"({
        "restart_required": {
            "env": {
                "AILA_TEST_HOST_SECRET": "configured-saved-placeholder",
                "AILA_LOG_LEVEL": "warning"
            }
        }
    })");
    ExpectThrows([&] { ApplyConfigPatch(uncatalogedEnvPatch, saved, 4096, false, nullptr); },
                 "Uncataloged env key must be rejected in ApplyConfigPatch");

    const Json::Value catalogedEnvPatch = ParseStrictConfigJson(R"({
        "restart_required": {
            "env": {
                "AILA_LOG_LEVEL": "warning"
            }
        }
    })");
    ApplyConfigPatch(catalogedEnvPatch, saved, 4096, false, nullptr);
    Expect(saved.restartRequired.env.at("AILA_LOG_LEVEL") == "warning",
           "Cataloged env key remains editable in saved config");
    // Simulate a legacy/manually-edited saved config containing an uncataloged key
    // to verify BuildApiConfigPayload defense-in-depth still omits it from active_env_effective.
    saved.restartRequired.env["AILA_TEST_HOST_SECRET"] = "configured-saved-placeholder";

    const Json::Value apiPayload = BuildApiConfigPayload(
        TestPath(L"C:\\Aila\\aila-server.json"),
        true, true, active, saved, 32768, 4096);
    const Json::Value& effective = apiPayload["active_env_effective"];
    Expect(effective.isObject(), "active_env_effective must be a JSON object");
    Expect(!effective.isMember("AILA_TEST_HOST_SECRET"),
           "active_env_effective must omit uncataloged saved env key");
    Expect(!effective.isMember("AILA_TEST_ACTIVE_HOST_SECRET"),
           "active_env_effective must omit uncataloged active env key");
    Expect(!effective.isMember("AILA_SERVER_API_KEY"),
           "active_env_effective must omit AILA_SERVER_API_KEY");
    Expect(effective.isMember("AILA_LOG_LEVEL") && effective["AILA_LOG_LEVEL"].asString() == "debug",
           "active_env_effective must still return live value for cataloged keys");

    Json::StreamWriterBuilder writer;
    writer["indentation"] = "";
    const std::string apiJsonText = Json::writeString(writer, apiPayload);
    Expect(apiJsonText.find("host-secret-value-42") == std::string::npos,
           "BuildApiConfigPayload must never emit uncataloged saved host env secret");
    Expect(apiJsonText.find("active-host-secret-84") == std::string::npos,
           "BuildApiConfigPayload must never emit uncataloged active host env secret");
    Expect(apiJsonText.find("env-api-key-secret-99") == std::string::npos,
           "BuildApiConfigPayload must never emit AILA_SERVER_API_KEY host env secret");

    // Reserved auth key must be rejected case-insensitively in ApplyConfigPatch and ValidateRestartRequiredConfig.
    for (const char* reservedKey : {"AILA_SERVER_API_KEY", "aila_server_api_key", "Aila_Server_Api_Key"}) {
        const Json::Value reservedPatch = ParseStrictConfigJson(
            std::string(R"({"restart_required":{"env":{")") + reservedKey + R"(":"override"}}})");
        ExpectThrows([&] { ApplyConfigPatch(reservedPatch, saved, 4096, false, nullptr); },
                     std::string("ApplyConfigPatch must reject reserved env key ") + reservedKey);

        RestartRequiredConfig directCfg = saved.restartRequired;
        directCfg.env[reservedKey] = "override";
        ExpectThrows([&] { ValidateRestartRequiredConfig(directCfg, false); },
                     std::string("ValidateRestartRequiredConfig must reject reserved env key ") + reservedKey);
    }
}

void TestForcedAlignerConfigAndPayload() {
    using namespace aila::server;

    Expect(IsValidBackend("qwen3_forced_aligner"), "qwen3_forced_aligner must be valid backend");

    PersistentServerConfig cfg;
    const Json::Value patch = ParseStrictConfigJson(R"({
        "restart_required": {
            "backend": "qwen3_forced_aligner",
            "align_model": "models/Qwen3-ForcedAligner-0.6B",
            "align_max_seq": 8192
        }
    })");
    ConfigPresence presence;
    ApplyConfigPatch(patch, cfg, 4096, false, &presence);
    Expect(presence.alignModel && cfg.restartRequired.alignModel == "models/Qwen3-ForcedAligner-0.6B",
           "align_model patch stored");
    Expect(presence.alignMaxSeq && cfg.restartRequired.alignMaxSeq == 8192, "align_max_seq patch stored");
    const Json::Value jsonOut = ToJson(cfg);
    Expect(jsonOut["restart_required"]["align_model"].asString() == "models/Qwen3-ForcedAligner-0.6B",
           "ToJson emits align_model");
    Expect(jsonOut["restart_required"]["align_max_seq"].asUInt() == 8192u, "ToJson emits align_max_seq");

    const std::string rawText = std::string("\xE4\xBD\xA0\xE5\xA5\xBD"); // "你好" (6 bytes UTF-8)
    std::vector<std::byte> attachment;
    attachment.reserve(rawText.size());
    for (unsigned char ch : rawText) attachment.push_back(static_cast<std::byte>(ch));
    const auto items = ParseAlignmentResultPayload(
        R"({"wordCount":2,"textByteCount":6,"words":[{"textOffset":0,"textBytes":3,"startMs":100,"endMs":320},{"textOffset":3,"textBytes":3,"startMs":320,"endMs":640}]})",
        attachment);
    Expect(items.size() == 2, "ParseAlignmentResultPayload item count");
    Expect(items[0].text == "\xE4\xBD\xA0" && items[0].startMs == 100 && items[0].endMs == 320, "Item 0 parsed");
    Expect(items[1].text == "\xE5\xA5\xBD" && items[1].startMs == 320 && items[1].endMs == 640, "Item 1 parsed");

    ExpectThrows([&] {
        (void)ParseAlignmentResultPayload(
            R"({"wordCount":1,"textByteCount":99,"words":[{"textOffset":0,"textBytes":3,"startMs":0,"endMs":10}]})",
            attachment);
    }, "Mismatched textByteCount must throw");
}

void TestModelSpecBackendInference() {
    using namespace aila::server;
    aila::test::ScopedTempDir baseDir("aila_v4_modelspec_test");
    const auto& base = baseDir.path();
    std::error_code ec;
    auto writeJson = [&](const std::string& sub, const std::string& filename, const std::string& json) {
        const auto dir = base / sub;
        std::filesystem::create_directories(dir, ec);
        std::ofstream ofs(dir / filename, std::ios::binary | std::ios::trunc);
        ofs << json;
        return dir;
    };

    const auto q35Nf4 = writeJson("q35_nf4", "config.json", R"({
        "model_type": "qwen3_5",
        "quantization_config": {"quant_method": "bitsandbytes", "load_in_4bit": true, "bnb_4bit_quant_type": "nf4", "bnb_4bit_compute_dtype": "float16"},
        "text_config": {"hidden_size": 1024, "num_hidden_layers": 24, "vocab_size": 248320},
        "vision_config": {"depth": 12, "hidden_size": 768, "out_hidden_size": 1024}
    })");
    Expect(InferServerBackendFromModelDir(q35Nf4) == std::optional<std::string>("qwen35_nf4"),
           "Qwen3.5 NF4 should infer qwen35_nf4");

    const auto q35Bf16 = writeJson("q35_bf16", "config.json", R"({
        "model_type": "qwen3_5",
        "text_config": {
            "hidden_size": 2560, "num_attention_heads": 16, "num_key_value_heads": 4,
            "head_dim": 256, "num_hidden_layers": 32, "intermediate_size": 9216,
            "linear_num_key_heads": 16, "linear_num_value_heads": 32,
            "linear_key_head_dim": 128, "linear_value_head_dim": 128, "linear_conv_kernel_dim": 4,
            "vocab_size": 248320
        }
    })");
    Expect(InferServerBackendFromModelDir(q35Bf16) == std::optional<std::string>("qwen35_bf16"),
           "Qwen3.5 BF16 should infer qwen35_bf16");

    const auto q3Nf4 = writeJson("q3_nf4", "config.json", R"({
        "model_type": "qwen3",
        "quantization_config": {"quant_method": "bitsandbytes", "load_in_4bit": true, "bnb_4bit_quant_type": "nf4", "bnb_4bit_compute_dtype": "float16"},
        "hidden_size": 1024, "num_hidden_layers": 28, "vocab_size": 151936
    })");
    Expect(InferServerBackendFromModelDir(q3Nf4) == std::optional<std::string>("qwen3_nf4"),
           "Qwen3 NF4 should infer qwen3_nf4");

    const auto q3Bf16 = writeJson("q3_bf16", "config.json", R"({
        "model_type": "qwen3",
        "hidden_size": 1024, "num_hidden_layers": 28, "vocab_size": 151936
    })");
    Expect(InferServerBackendFromModelDir(q3Bf16) == std::optional<std::string>("qwen3_bf16"),
           "Qwen3 BF16 should infer qwen3_bf16");
    Expect(IsValidBackend("qwen3_bf16"), "qwen3_bf16 must be a valid server backend");

    const auto dgNf4 = writeJson("dg_nf4", "config.json", R"({
        "model_type": "diffusion_gemma",
        "quantization_config": {"quant_method": "bitsandbytes", "load_in_4bit": true, "bnb_4bit_quant_type": "nf4", "bnb_4bit_compute_dtype": "bfloat16"},
        "canvas_length": 256,
        "text_config": {"hidden_size": 2816, "num_hidden_layers": 30, "vocab_size": 262144},
        "vision_config": {"hidden_size": 1152}
    })");
    Expect(InferServerBackendFromModelDir(dgNf4) == std::optional<std::string>("diffusion_gemma_nf4"),
           "DiffusionGemma NF4 should infer diffusion_gemma_nf4");
    Expect(IsValidBackend("diffusion_gemma_nf4"), "diffusion_gemma_nf4 must be a valid server backend");

    const auto asr = writeJson("asr", "config.json", R"({"model_type": "qwen3_asr"})");
    Expect(InferServerBackendFromModelDir(asr) == std::optional<std::string>("qwen3_asr"),
           "Qwen3-ASR should infer qwen3_asr");

    const auto align = writeJson("align", "config.json", R"({
        "model_type": "qwen3_asr",
        "thinker_config": {"model_type": "qwen3_forced_aligner", "classify_num": 5000}
    })");
    Expect(InferServerBackendFromModelDir(align) == std::optional<std::string>("qwen3_forced_aligner"),
           "Qwen3-ForcedAligner should infer qwen3_forced_aligner");

    const std::string topoHash(64, 'a');
    const auto yolo = writeJson("yolo", "config.json",
        std::string(R"({"model_type":"yolo26","format_version":1,"task":"detect","scale":"n",)") +
        R"("input_width":640,"input_height":640,"num_classes":1,"reg_max":1,"end2end":true,)" +
        R"("dtype":"float16","strides":[8,16,32],"class_names":["person"],"topology_sha256":")" + topoHash + R"("})");
    (void)writeJson("yolo", "manifest.json",
        std::string(R"({"format":"aila-yolo26-conversion","format_version":1,"scale":"n","num_classes":1,"topology_sha256":")") +
        topoHash + R"("})");
    Expect(InferServerBackendFromModelDir(yolo) == std::optional<std::string>("yolo26"),
           "YOLO26 manifest should infer yolo26");

    const auto emptyDir = base / "empty";
    std::filesystem::create_directories(emptyDir, ec);
    Expect(!InferServerBackendFromModelDir(emptyDir).has_value(),
           "Directory without config.json/manifest.json should return nullopt");

    for (const char* q4Type : {"qwen4_exp", "qwen4_exp_text", "qwen4_moe", "qwen4_moe_text"}) {
        const auto q4Dir = writeJson(std::string("q4_") + q4Type, "config.json",
            std::string(R"({"model_type":")") + q4Type + R"(","quantization_config":{"quant_method":"bitsandbytes","load_in_4bit":true,"bnb_4bit_quant_type":"nf4","bnb_4bit_compute_dtype":"float16"},"hidden_size":2560,"num_hidden_layers":48,"vocab_size":151936})");
        Expect(InferServerBackendFromModelDir(q4Dir) == std::optional<std::string>("qwen4exp_nf4"),
               std::string("Qwen4 variant should infer qwen4exp_nf4: ") + q4Type);
    }

    const auto q4Bf16 = writeJson("q4_bf16", "config.json",
        R"({"model_type":"qwen4_moe","hidden_size":2560,"num_hidden_layers":48,"vocab_size":151936})");
    Expect(!InferServerBackendFromModelDir(q4Bf16).has_value(),
           "Non-NF4 qwen4_moe must be rejected by server backend inference");

    const auto q35OtherQuant = writeJson("q35_gptq", "config.json", R"({
        "model_type": "qwen3_5",
        "quantization_config": {"quant_method": "gptq"},
        "text_config": {"hidden_size": 1024, "num_hidden_layers": 24, "vocab_size": 248320}
    })");
    Expect(!InferServerBackendFromModelDir(q35OtherQuant).has_value(),
           "Unsupported quantized qwen3_5 checkpoint must be rejected");

    const auto tts = writeJson("tts", "config.json", R"({"model_type": "qwen3_tts"})");
    Expect(InferServerBackendFromModelDir(tts) == std::optional<std::string>("qwen3_tts"),
           "Qwen3-TTS should infer qwen3_tts");

    // Unified ModelSpec quantization policy enforcement in InferServerBackendFromModelDir:
    const auto q3BadBnb = writeJson("q3_bad_bnb_bf16", "config.json", R"({
        "model_type": "qwen3",
        "quantization_config": {"quant_method": "bitsandbytes", "load_in_4bit": true, "bnb_4bit_quant_type": "nf4", "bnb_4bit_compute_dtype": "bfloat16"},
        "hidden_size": 1024, "num_hidden_layers": 28, "vocab_size": 151936
    })");
    Expect(!InferServerBackendFromModelDir(q3BadBnb).has_value(),
           "Qwen3 BNB4 with bfloat16 compute must be rejected by server backend inference");

    const auto q3BadMlxGs = writeJson("q3_bad_mlx_gs", "config.json", R"({
        "model_type": "qwen3",
        "quantization": {"bits": 4, "group_size": 16, "mode": "affine"},
        "hidden_size": 1024, "num_hidden_layers": 28, "vocab_size": 151936
    })");
    Expect(!InferServerBackendFromModelDir(q3BadMlxGs).has_value(),
           "Qwen3 MLX with invalid group_size=16 must be rejected by server backend inference");

    const auto q35NonExact = writeJson("q35_non_exact", "config.json", R"({
        "model_type": "qwen3_5",
        "quantization_config": {"quant_method": "bitsandbytes", "load_in_4bit": true, "bnb_4bit_quant_type": "nf4", "bnb_4bit_compute_dtype": "float16"},
        "text_config": {"hidden_size": 2560, "num_hidden_layers": 32, "vocab_size": 248320}
    })");
    Expect(!InferServerBackendFromModelDir(q35NonExact).has_value(),
           "Non-exact Qwen3.5 hybrid spec must be rejected by server backend inference");

    const auto ttsQuant = writeJson("tts_quant", "config.json", R"({
        "model_type": "qwen3_tts",
        "quantization_config": {"quant_method": "bitsandbytes", "load_in_4bit": true, "bnb_4bit_quant_type": "nf4", "bnb_4bit_compute_dtype": "float16"}
    })");
    Expect(!InferServerBackendFromModelDir(ttsQuant).has_value(),
           "Quantized Qwen3-TTS must be rejected by server backend inference");

    const auto voxQuant = writeJson("vox_quant", "config.json", R"({
        "architecture": "voxcpm2",
        "quantization_config": {"quant_method": "bitsandbytes", "load_in_4bit": true, "bnb_4bit_quant_type": "nf4", "bnb_4bit_compute_dtype": "float16"}
    })");
    Expect(!InferServerBackendFromModelDir(voxQuant).has_value(),
           "Quantized VoxCPM2 must be rejected by server backend inference");

    const auto asrBnb = writeJson("asr_bnb", "config.json", R"({
        "model_type": "qwen3_asr",
        "quantization_config": {"quant_method": "bitsandbytes", "load_in_4bit": true, "bnb_4bit_quant_type": "nf4", "bnb_4bit_compute_dtype": "float16"}
    })");
    Expect(InferServerBackendFromModelDir(asrBnb) == std::optional<std::string>("qwen3_asr"),
           "Qwen3-ASR with valid BNB4 NF4 float16 must infer qwen3_asr");

    const auto asrBnbBf16 = writeJson("asr_bnb_bf16", "config.json", R"({
        "model_type": "qwen3_asr",
        "quantization_config": {"quant_method": "bitsandbytes", "load_in_4bit": true, "bnb_4bit_quant_type": "nf4", "bnb_4bit_compute_dtype": "bfloat16"}
    })");
    Expect(!InferServerBackendFromModelDir(asrBnbBf16).has_value(),
           "Qwen3-ASR with BNB4 bfloat16 compute must be rejected");
}

void TestCliUsageAlignmentModelIdAndResolution() {
    using namespace aila::server;

    // 1. Every CLI flag listed in ServerCliUsage() must be recognized by ParseServerCliArgs.
    const std::string usage = ServerCliUsage();
    std::set<std::string> documentedFlags;
    for (size_t i = 0; i < usage.size(); ++i) {
        if (usage[i] == '-' && i + 1 < usage.size() && usage[i + 1] == '-') {
            if (i > 0 && (std::isalnum(static_cast<unsigned char>(usage[i - 1])) || usage[i - 1] == '-')) {
                continue;
            }
            size_t j = i + 2;
            while (j < usage.size() &&
                   (std::islower(static_cast<unsigned char>(usage[j])) ||
                    std::isdigit(static_cast<unsigned char>(usage[j])) ||
                    usage[j] == '-')) {
                ++j;
            }
            if (j > i + 2) {
                documentedFlags.insert(usage.substr(i, j - i));
            }
            i = j;
        }
    }
    Expect(documentedFlags.count("--max-new-tokens") == 1 &&
           documentedFlags.count("--backend") == 1 &&
           documentedFlags.count("--model") == 1 &&
           documentedFlags.count("--help") == 1,
           "Usage must document core flags");

    auto dummyValueForFlag = [](std::string_view flag) -> std::string {
        if (flag == "--env") return "AILA_TEST_DUMMY=1";
        if (flag == "--backend") return "auto";
        if (flag == "--kv-type") return "auto";
        if (flag == "--log-level") return "info";
        if (flag == "--host" || flag == "--cors-origin") return "127.0.0.1";
        if (flag == "--port" || flag == "--sessions" || flag == "--decode-batch-size" || flag == "--reuse-sessions") return "1";
        if (flag == "--cpu-threads") return "4";
        if (flag == "--vram-reserve-mb") return "1400";
        if (flag == "--host-ram-budget-mb") return "16384";
        if (flag == "--cache-ram-mb" || flag == "--cache-disk-mb") return "1024";
        if (flag == "--cache-disk-min-tokens") return "256";
        if (flag == "--vram-yield-auto-resume") return "on";
        if (flag == "--gpu-layers") return "16";
        if (flag == "--dflash2-quant") return "nf4";
        if (flag == "--dp-devices" || flag == "--pp-devices") return "0,1";
        if (flag == "--pd-prefill-devices" || flag == "--pd-decode-devices") return "0";
        if (flag == "--pd-min-prefill-tokens") return "256";
        if (flag == "--pp-split") return "20,20";
        if (flag == "--pp-prefill-micro-chunk") return "1024";
        if (flag == "--llm-device-selector" || flag == "--media-device-selector") return "level_zero:0";
        if (flag == "--process-priority") return "above_normal";
        if (flag == "--default-temperature") return "0.6";
        if (flag == "--max-body-bytes" || flag == "--max-output-bytes" || flag == "--stream-buffer-bytes") return "65536";
        if (flag == "--stream-stall-ms" || flag == "--request-timeout-ms") return "1000";
        if (flag == "--max-device-bytes" || flag == "--max-pinned-host-bytes" ||
            flag == "--max-session-host-bytes") return "0";
        if (flag == "--memory-sample-ms") return "100";
        if (flag == "--tui-refresh-ms") return "250";
        if (flag == "--tui-seam") return "smooth";
        if (flag == "--attach") return "http://127.0.0.1:8080";
        if (flag == "--asr-max-seq" || flag == "--align-max-seq" || flag == "--tts-max-seq" ||
            flag == "--context" || flag == "--prefill-chunk-size" || flag == "--max-new-tokens" ||
            flag == "--mtp-max-context") return "64";
        return "value";
    };

    for (const auto& flag : documentedFlags) {
        if (flag == "--help") {
            ServerOptions opts;
            const auto parsed = ParseServerCliArgs(std::vector<std::string>{"--help"}, opts);
            Expect(parsed.helpRequested, "--help must set helpRequested");
            continue;
        }
        if (flag == "--mtp" || flag == "--no-mtp" || flag == "--no-webui" ||
            flag == "--no-warmup" || flag == "--open" ||
            flag == "--tui" || flag == "--tui-compact" || flag == "--tui-plain" ||
            flag == "--ple-host-ram" || flag == "--no-ple-host-ram" ||
            flag == "--dflash2-gpu-codebooks" || flag == "--no-dflash2-gpu-codebooks") {
            ServerOptions opts;
            (void)ParseServerCliArgs(std::vector<std::string>{flag}, opts);
            continue;
        }
        {
            ServerOptions opts;
            const std::string val = dummyValueForFlag(flag);
            (void)ParseServerCliArgs(std::vector<std::string>{flag, val}, opts);
        }
        {
            ServerOptions opts;
            const std::string val = dummyValueForFlag(flag);
            (void)ParseServerCliArgs(std::vector<std::string>{flag + "=" + val}, opts);
        }
    }

    // 2. Test --flag=value, error reporting distinction, and strict temperature validation.
    {
        ServerOptions opts;
        const auto parsed = ParseServerCliArgs(std::vector<std::string>{
            "--max-new-tokens=2048", "--backend=auto", "--mtp=off", "--env=FOO=bar=baz", "--cors-origin=none"
        }, opts);
        Expect(parsed.cliProvided.maxNewTokens && opts.maxNewTokens == 2048, "--max-new-tokens=2048 failed");
        Expect(parsed.cliProvided.backend && opts.configuredBackend == "auto", "--backend=auto failed");
        Expect(parsed.cliProvided.mtp && opts.mtp == "off", "--mtp=off failed");
        Expect(parsed.cliProvided.env && parsed.cliEnvOverrides.at("FOO") == "bar=baz", "--env=FOO=bar=baz failed");
        Expect(parsed.cliProvided.corsOrigin && opts.corsOrigin == "none", "--cors-origin=none failed");
    }
    {
        // Auto (0) and >32K generation, body, & output byte ceilings.
        ServerOptions opts;
        Expect(opts.maxNewTokens == 0 && opts.maxBodyBytes == 0 && opts.maxOutputBytes == 0,
               "ServerOptions should default maxNewTokens/maxBodyBytes/maxOutputBytes to 0 (auto)");
        (void)ParseServerCliArgs(std::vector<std::string>{
            "--max-new-tokens=auto", "--max-body-bytes=auto", "--max-output-bytes=auto"
        }, opts);
        Expect(opts.maxNewTokens == 0 && opts.maxBodyBytes == 0 && opts.maxOutputBytes == 0,
               "--max-new-tokens=auto, --max-body-bytes=auto and --max-output-bytes=auto failed");
        (void)ParseServerCliArgs(std::vector<std::string>{
            "--max-new-tokens=131072", "--max-body-bytes=33554432", "--max-output-bytes=268435456",
            "--stream-buffer-bytes=16777216", "--stream-stall-ms=300000"
        }, opts);
        Expect(opts.maxNewTokens == 131072 && opts.maxBodyBytes == 33554432 && opts.maxOutputBytes == 268435456 &&
               opts.streamBufferBytes == 16777216 && opts.streamStallTimeout.count() == 300000,
               "Explicit >32K max-new-tokens, 32MiB max-body-bytes, 256MiB max-output-bytes and raised stream limits failed");
        Expect(EffectiveMaxNewTokens(0, 131071) == 131071, "Auto EffectiveMaxNewTokens should track ceiling");
        Expect(EffectiveMaxNewTokens(65536, 131071) == 65536, "Explicit EffectiveMaxNewTokens below ceiling preserved");
        Expect(EffectiveMaxNewTokens(200000, 131071) == 131071, "Explicit EffectiveMaxNewTokens clamped to ceiling");
        Expect(EffectiveMaxBodyBytes(0, 4096) == 2 * 1024 * 1024, "Auto EffectiveMaxBodyBytes floors at 2MiB for 4K context");
        Expect(EffectiveMaxBodyBytes(0, 32768) == 2 * 1024 * 1024, "Auto EffectiveMaxBodyBytes gives 2MiB for 32K context");
        Expect(EffectiveMaxBodyBytes(0, 65536) == 4 * 1024 * 1024, "Auto EffectiveMaxBodyBytes scales to 4MiB for 64K context");
        Expect(EffectiveMaxBodyBytes(0, 262144) == 16 * 1024 * 1024, "Auto EffectiveMaxBodyBytes scales to 16MiB for 256K context");
        Expect(EffectiveMaxBodyBytes(0, 524288) == 32 * 1024 * 1024 && EffectiveMaxBodyBytes(0, 1048576) == 32 * 1024 * 1024,
               "Auto EffectiveMaxBodyBytes saturates at 32MiB for 512K+ contexts");
        Expect(EffectiveMaxBodyBytes(1048576, 262144) == 1048576, "Explicit EffectiveMaxBodyBytes preserved");
        Expect(EffectiveMaxOutputBytes(0, 512) == 262144, "Auto EffectiveMaxOutputBytes floors at 256KiB");
        Expect(EffectiveMaxOutputBytes(0, 32768) == 8388608, "Auto EffectiveMaxOutputBytes scales at 256B/token (32K -> 8MiB)");
        Expect(EffectiveMaxOutputBytes(0, 65536) == 16777216, "Auto EffectiveMaxOutputBytes scales at 256B/token (64K -> 16MiB)");
        Expect(EffectiveMaxOutputBytes(0, 262143) == 67108608, "Auto EffectiveMaxOutputBytes scales for 256K (~64MiB)");
        Expect(EffectiveMaxOutputBytes(268435456, 262143) == 268435456, "Explicit 256MiB EffectiveMaxOutputBytes preserved");

        // Request timeout defaults to 0 (unlimited), accepts 0 or 1000..86400000, and rejects (0, 1000).
        ServerOptions defaultTimeoutOpts;
        Expect(defaultTimeoutOpts.requestTimeout.count() == 0, "requestTimeout should default to 0 (unlimited)");
        (void)ParseServerCliArgs(std::vector<std::string>{"--request-timeout-ms=0"}, defaultTimeoutOpts);
        Expect(defaultTimeoutOpts.requestTimeout.count() == 0, "--request-timeout-ms=0 failed");
        (void)ParseServerCliArgs(std::vector<std::string>{"--request-timeout-ms=3600000"}, defaultTimeoutOpts);
        Expect(defaultTimeoutOpts.requestTimeout.count() == 3600000, "--request-timeout-ms=3600000 failed");
        (void)ParseServerCliArgs(std::vector<std::string>{"--request-timeout-ms", "86400000"}, defaultTimeoutOpts);
        Expect(defaultTimeoutOpts.requestTimeout.count() == 86400000, "--request-timeout-ms 86400000 failed");

        PersistentServerConfig timeoutCfg;
        timeoutCfg.restartRequired.model = "m";
        Expect(timeoutCfg.immediate.requestTimeoutMs == 0, "ImmediateConfig.requestTimeoutMs should default to 0");
        ApplyConfigPatch(ParseStrictConfigJson(R"({"immediate":{"request_timeout_ms":0}})"), timeoutCfg, 4096, false);
        Expect(timeoutCfg.immediate.requestTimeoutMs == 0, "Config patch request_timeout_ms=0 failed");
        ApplyConfigPatch(ParseStrictConfigJson(R"({"immediate":{"request_timeout_ms":3600000}})"), timeoutCfg, 4096, false);
        Expect(timeoutCfg.immediate.requestTimeoutMs == 3600000, "Config patch request_timeout_ms=3600000 failed");
        ExpectThrows([&] {
            ApplyConfigPatch(ParseStrictConfigJson(R"({"immediate":{"request_timeout_ms":500}})"), timeoutCfg, 4096, false);
        }, "Config patch request_timeout_ms=500 must fail");
        ExpectThrows([&] {
            ApplyConfigPatch(ParseStrictConfigJson(R"({"immediate":{"request_timeout_ms":86400001}})"), timeoutCfg, 4096, false);
        }, "Config patch request_timeout_ms=86400001 must fail");
    }

    auto expectErrorContains = [](const std::vector<std::string>& args, std::string_view needle, const std::string& label) {
        bool caught = false;
        try {
            ServerOptions opts;
            (void)ParseServerCliArgs(args, opts);
        } catch (const std::exception& ex) {
            caught = true;
            if (std::string_view(ex.what()).find(needle) == std::string_view::npos) {
                throw std::runtime_error(label + ": expected '" + std::string(needle) + "' in error: " + ex.what());
            }
        }
        if (!caught) {
            throw std::runtime_error(label + ": expected exception");
        }
    };
    expectErrorContains({"--bogus"}, "Unknown option --bogus", "Unknown option at end of argv");
    expectErrorContains({"--max-new-tokens"}, "Missing value for --max-new-tokens", "Missing value error");
    expectErrorContains({"--open=1"}, "does not accept a value", "No-value flag rejecting =value");
    expectErrorContains({"--mtp=bogus"}, "Invalid --mtp", "Invalid --mtp=mode");
    expectErrorContains({"--default-temperature", " 0.6"}, "Invalid --default-temperature", "Whitespace temperature rejected");
    expectErrorContains({"--request-timeout-ms", "500"}, "Invalid --request-timeout-ms", "Sub-second request timeout rejected");
    expectErrorContains({"--request-timeout-ms", "86400001"}, "Invalid --request-timeout-ms", "Above-max request timeout rejected");

    // Extended context ceiling: 1048576 accepted on CLI and in config, 1048577 rejected.
    {
        ServerOptions ctxOpts;
        (void)ParseServerCliArgs(std::vector<std::string>{
            "--context=1048576", "--max-new-tokens=1048576", "--mtp-max-context=1048576"}, ctxOpts);
        Expect(ctxOpts.contextTokens == 1048576 && ctxOpts.maxNewTokens == 1048576 &&
               ctxOpts.mtpMaxContext == 1048576, "1048576 context ceilings failed");

        PersistentServerConfig ctxCfg;
        ctxCfg.restartRequired.model = "m";
        ApplyConfigPatch(ParseStrictConfigJson(R"({"restart_required":{"context":1048576}})"), ctxCfg, 4096, false);
        Expect(ctxCfg.restartRequired.context == 1048576, "Config patch context=1048576 failed");
        ExpectThrows([&] {
            ApplyConfigPatch(ParseStrictConfigJson(R"({"restart_required":{"context":1048577}})"), ctxCfg, 4096, false);
        }, "Config patch context=1048577 must fail");
    }
    expectErrorContains({"--context=1048577"}, "Invalid --context", "Above-max context rejected");
    expectErrorContains({"--max-new-tokens=1048577"}, "Invalid --max-new-tokens", "Above-max max-new-tokens rejected");
    expectErrorContains({"--mtp-max-context=1048577"}, "Invalid --mtp-max-context", "Above-max mtp-max-context rejected");

    // Per-role device selectors: accept ONEAPI_DEVICE_SELECTOR values, reject whitespace.
    {
        ServerOptions selOpts;
        (void)ParseServerCliArgs(std::vector<std::string>{
            "--llm-device-selector=level_zero:0;opencl:cpu", "--media-device-selector=level_zero:*;!level_zero:1"}, selOpts);
        Expect(selOpts.llmDeviceSelector == "level_zero:0;opencl:cpu" &&
               selOpts.mediaDeviceSelector == "level_zero:*;!level_zero:1", "Per-role device selectors failed");
        PersistentServerConfig selCfg;
        selCfg.restartRequired.model = "m";
        ApplyConfigPatch(ParseStrictConfigJson(
            R"({"restart_required":{"llm_device_selector":"level_zero:0","media_device_selector":"level_zero:1"}})"),
            selCfg, 4096, false);
        Expect(selCfg.restartRequired.llmDeviceSelector == "level_zero:0" &&
               selCfg.restartRequired.mediaDeviceSelector == "level_zero:1",
               "Config patch device selectors failed");
        ExpectThrows([&] {
            ApplyConfigPatch(ParseStrictConfigJson(
                R"({"restart_required":{"llm_device_selector":"bad value"}})"), selCfg, 4096, false);
        }, "Config patch bad llm_device_selector must fail");
        ExpectThrows([&] {
            ApplyConfigPatch(ParseStrictConfigJson(
                R"({"restart_required":{"media_device_selector":"bad value"}})"), selCfg, 4096, false);
        }, "Config patch bad media_device_selector must fail");
        const Json::Value selJson = ToJson(selCfg.restartRequired);
        Expect(selJson["llm_device_selector"].asString() == "level_zero:0" &&
               selJson["media_device_selector"].asString() == "level_zero:1",
               "ToJson device selectors failed");
        ApplyConfigPatch(ParseStrictConfigJson(
            R"({"restart_required":{"llm_device_selector":"","media_device_selector":""}})"),
            selCfg, 4096, false);
        Expect(selCfg.restartRequired.llmDeviceSelector.empty() &&
               selCfg.restartRequired.mediaDeviceSelector.empty(),
               "Empty device selectors must clear to inherit");
    }
    expectErrorContains({"--llm-device-selector", "bad value"}, "Invalid --llm-device-selector", "Whitespace llm selector rejected");
    expectErrorContains({"--media-device-selector=bad value"}, "Invalid --media-device-selector", "Whitespace media selector rejected");

    // 3. Test DeriveDefaultModelId across directory shapes.
    Expect(DeriveDefaultModelId(TestPath(LR"(D:\QwenModels\Qwen4-35B-A3B-BNB-NF4)"), "qwen4exp_nf4") == "Qwen4-35B-A3B-BNB-NF4",
           "Canonical Qwen4 directory name");
    Expect(DeriveDefaultModelId(TestPath(LR"(models\qwen3-0.6B-bnb-nf4-offline\)"), "qwen3_nf4") == "qwen3-0.6B-bnb-nf4-offline",
           "Trailing backslash stripped before deriving model_id");
    Expect(DeriveDefaultModelId(TestPath(LR"(D:\Models\MyModel-VL\checkpoint\)"), "qwen35_nf4") == "MyModel-VL",
           "Generic leaf falls back to parent directory name");
    Expect(DeriveDefaultModelId(TestPath(LR"(models\yolo26\aila\n)"), "yolo26") == "yolo26-n",
           "YOLO26 short leaf prefixes yolo26-");
    Expect(DeriveDefaultModelId({}, "qwen3_asr") == "qwen3-asr", "Empty dir uses backend fallback");

    // 4. End-to-end ResolveServerStartupOptions with isolated temp config & model dirs.
    aila::test::ScopedTempDir baseDir("aila_v4_cli_resolve_test");
    const auto& base = baseDir.path();
    std::error_code ec;

    const auto fakeWorker = base / "AilaFakeWorker.exe";
    {
        std::ofstream ofs(fakeWorker, std::ios::binary | std::ios::trunc);
        ofs << "stub";
    }
    const auto q4Dir = base / "Qwen4-35B-A3B-BNB-NF4";
    std::filesystem::create_directories(q4Dir, ec);
    {
        std::ofstream ofs(q4Dir / "config.json", std::ios::binary | std::ios::trunc);
        ofs << R"({"model_type":"qwen4_moe","quantization_config":{"quant_method":"bitsandbytes","load_in_4bit":true,"bnb_4bit_quant_type":"nf4","bnb_4bit_compute_dtype":"float16"},"hidden_size":2560,"num_hidden_layers":48,"vocab_size":151936})";
    }
    const auto cfgPath = base / "aila-server.json";
    {
        std::ofstream ofs(cfgPath, std::ios::binary | std::ios::trunc);
        ofs << R"({
            "immediate": {
                "model_id": "from-file-id",
                "max_new_tokens": 512
            },
            "restart_required": {
                "model": "Qwen4-35B-A3B-BNB-NF4",
                "backend": "auto",
                "context": 4096
            }
        })";
    }

    const auto prevCwd = std::filesystem::current_path();
    try {
        std::filesystem::current_path(base);

        // 4a. --max-new-tokens=2048 overrides config 512; --backend auto resolves qwen4exp_nf4; omitted prefill_chunk_size defaults to 8192; relative path causes no false restart_pending.
        {
            ServerOptions opts;
            const auto parsed = ParseServerCliArgs(std::vector<std::string>{
                "--worker", fakeWorker.u8string(),
                "--config", cfgPath.u8string(),
                "--max-new-tokens=2048"
            }, opts);
            ResolveServerStartupOptions(parsed, opts);
            Expect(opts.backend == "qwen4exp_nf4", "Expected resolved qwen4exp_nf4 backend");
            Expect(opts.configuredBackend == "auto", "Expected configuredBackend preserved as auto");
            Expect(opts.prefillChunkSize == 8192, "qwen4exp_nf4 should default prefillChunkSize to 8192 when omitted");
            Expect(opts.maxNewTokens == 2048, "CLI --max-new-tokens=2048 should override saved 512");
            Expect(opts.modelId == "from-file-id", "Saved immediate.model_id should apply when --model-id omitted");
            Expect(opts.hasInitialSavedConfig &&
                   opts.initialSavedConfig.restartRequired == ExtractRestartRequiredConfig(opts),
                   "Relative model path in config matching cwd/model must not cause false restart_pending");
        }

        // 4a2. Full SaveConfigFileAtomic config with explicit prefill_chunk_size=256 beats code default 8192, and CLI --prefill-chunk-size=1024 beats file 256.
        {
            const auto fullCfgPath = base / "full-server.json";
            PersistentServerConfig diskCfg;
            diskCfg.restartRequired.model = "Qwen4-35B-A3B-BNB-NF4";
            diskCfg.restartRequired.backend = "auto";
            diskCfg.restartRequired.prefillChunkSize = 256;
            SaveConfigFileAtomic(fullCfgPath, diskCfg);

            ServerOptions optsFromFile;
            const auto p1 = ParseServerCliArgs(std::vector<std::string>{
                "--worker", fakeWorker.u8string(),
                "--config", fullCfgPath.u8string()
            }, optsFromFile);
            ResolveServerStartupOptions(p1, optsFromFile);
            Expect(optsFromFile.prefillChunkSize == 256, "Saved prefill_chunk_size=256 should override default 8192");

            ServerOptions optsFromCli;
            const auto p2 = ParseServerCliArgs(std::vector<std::string>{
                "--worker", fakeWorker.u8string(),
                "--config", fullCfgPath.u8string(),
                "--prefill-chunk-size=1024"
            }, optsFromCli);
            ResolveServerStartupOptions(p2, optsFromCli);
            Expect(optsFromCli.prefillChunkSize == 1024, "CLI --prefill-chunk-size=1024 should override saved 256");
        }

        // 4b. When model_id omitted from both CLI and file, derive directory name; clamp max_new_tokens < context.
        {
            const auto bareCfgPath = base / "bare-server.json";
            ServerOptions opts;
            const auto parsed = ParseServerCliArgs(std::vector<std::string>{
                "--worker", fakeWorker.u8string(),
                "--config", bareCfgPath.u8string(),
                "--model", q4Dir.u8string(),
                "--context", "2048",
                "--max-new-tokens", "5000"
            }, opts);
            ResolveServerStartupOptions(parsed, opts);
            Expect(opts.modelId == "Qwen4-35B-A3B-BNB-NF4", "Expected directory-derived model_id, got: " + opts.modelId);
            Expect(opts.maxNewTokens == 2047, "Expected maxNewTokens clamped to context - 1 (2047)");
            Expect(std::abs(opts.defaultTemperature - 1.0) < 1e-6 &&
                   std::abs(opts.defaultTopP - 0.95) < 1e-6 &&
                   opts.defaultTopK == 20,
                   "qwen4exp_nf4 without generation_config.json should default to family preset 1.0/0.95/20");
        }

        // 4b2. generation_config.json overrides family preset, and CLI --default-temperature overrides generation_config.json.
        {
            {
                std::ofstream ofs(q4Dir / "generation_config.json", std::ios::binary | std::ios::trunc);
                ofs << R"({"do_sample":true,"temperature":0.85,"top_p":0.9,"top_k":40})";
            }
            const auto d = ResolveModelSamplingDefaults(q4Dir, "qwen4exp_nf4");
            Expect(d.source == "generation_config" && std::abs(d.temperature - 0.85) < 1e-6 &&
                   std::abs(d.topP - 0.9) < 1e-6 && d.topK == 40,
                   "ResolveModelSamplingDefaults did not load generation_config.json");

            ServerOptions optsAuto;
            const auto pAuto = ParseServerCliArgs(std::vector<std::string>{
                "--worker", fakeWorker.u8string(),
                "--config", (base / "sampling-auto.json").u8string(),
                "--model", q4Dir.u8string()
            }, optsAuto);
            ResolveServerStartupOptions(pAuto, optsAuto);
            Expect(std::abs(optsAuto.defaultTemperature - 0.85) < 1e-6 &&
                   std::abs(optsAuto.defaultTopP - 0.9) < 1e-6 &&
                   optsAuto.defaultTopK == 40,
                   "ResolveServerStartupOptions did not apply generation_config.json defaults");

            ServerOptions optsCli;
            const auto pCli = ParseServerCliArgs(std::vector<std::string>{
                "--worker", fakeWorker.u8string(),
                "--config", (base / "sampling-cli.json").u8string(),
                "--model", q4Dir.u8string(),
                "--default-temperature", "0.3"
            }, optsCli);
            ResolveServerStartupOptions(pCli, optsCli);
            Expect(std::abs(optsCli.defaultTemperature - 0.3) < 1e-6 &&
                   std::abs(optsCli.defaultTopP - 0.9) < 1e-6 &&
                   optsCli.defaultTopK == 40,
                   "CLI --default-temperature must beat generation_config.json");

            // Non-sampling generation_config (do_sample=false) must fall back to family preset.
            {
                std::ofstream ofs(q4Dir / "generation_config.json", std::ios::binary | std::ios::trunc);
                ofs << R"({"do_sample":false,"temperature":0.000001})";
            }
            const auto dIgnore = ResolveModelSamplingDefaults(q4Dir, "qwen4exp_nf4");
            Expect(dIgnore.source == "family_preset" && std::abs(dIgnore.temperature - 1.0) < 1e-6,
                   "do_sample=false generation_config must not override chat sampling defaults");
            std::filesystem::remove(q4Dir / "generation_config.json", ec);
        }

        // 4c. Decode batch size > sessions must fail even when model directory does not exist (matches batching_socket_tests.py).
        {
            bool caught = false;
            try {
                ServerOptions opts;
                const auto parsed = ParseServerCliArgs(std::vector<std::string>{
                    "--worker", fakeWorker.u8string(),
                    "--model", (base / "missing-dir").u8string(),
                    "--sessions", "1",
                    "--decode-batch-size", "2"
                }, opts);
                ResolveServerStartupOptions(parsed, opts);
            } catch (const std::exception& ex) {
                caught = std::string_view(ex.what()).find("--decode-batch-size") != std::string_view::npos;
            }
            Expect(caught, "Expected --decode-batch-size validation failure before model existence check");
        }

        // 4d. Single-modality media-only without --backend auto-detects ASR backend & dir name.
        {
            const auto asrDir = base / "Qwen3-ASR-0.6B-BNB-NF4";
            std::filesystem::create_directories(asrDir, ec);
            ServerOptions opts;
            const auto parsed = ParseServerCliArgs(std::vector<std::string>{
                "--worker", fakeWorker.u8string(),
                "--config", (base / "none.json").u8string(),
                "--asr-model", asrDir.u8string()
            }, opts);
            ResolveServerStartupOptions(parsed, opts);
            Expect(opts.backend == "qwen3_asr", "Expected qwen3_asr for ASR-only server");
            Expect(opts.configuredBackend == "auto", "configuredBackend must remain auto");
            Expect(opts.modelId == "Qwen3-ASR-0.6B-BNB-NF4", "Expected ASR dir-derived modelId");
        }

        // 4e. --prefill-chunk-size and aila-server.json prefill_chunk_size propagate to canonical AILA_PREFILL_CHUNK
        // without polluting options.env, while explicit --env / config env (global or legacy) still takes precedence.
        {
            const auto q4eDir = base / "Qwen4-35B-A3B-BNB-NF4";
            aila::test::ScopedEnv prevGlobalChunk("AILA_PREFILL_CHUNK", std::nullopt);
            aila::test::ScopedEnv prevLegacyChunk("AILA_Q35_PREFILL_CHUNK", std::nullopt);

            // CLI --prefill-chunk-size 4096 -> AILA_PREFILL_CHUNK=4096, options.env clean
            {
                ServerOptions opts;
                const auto parsed = ParseServerCliArgs(std::vector<std::string>{
                    "--worker", fakeWorker.u8string(),
                    "--config", (base / "none.json").u8string(),
                    "--model", q4eDir.u8string(),
                    "--prefill-chunk-size", "4096"
                }, opts);
                ResolveServerStartupOptions(parsed, opts);
                Expect(opts.prefillChunkSize == 4096, "Expected prefillChunkSize=4096");
                Expect(ReadProcessEnvUtf8("AILA_PREFILL_CHUNK") == "4096",
                       "CLI --prefill-chunk-size must propagate to canonical AILA_PREFILL_CHUNK");
                Expect(opts.env.count("AILA_PREFILL_CHUNK") == 0,
                       "CLI --prefill-chunk-size must not pollute options.env");
            }

            // CLI --prefill-chunk-size 4096 + explicit legacy --env AILA_Q35_PREFILL_CHUNK=2048 -> --env wins
            UnsetProcessEnvUtf8("AILA_PREFILL_CHUNK");
            UnsetProcessEnvUtf8("AILA_Q35_PREFILL_CHUNK");
            {
                ServerOptions opts;
                const auto parsed = ParseServerCliArgs(std::vector<std::string>{
                    "--worker", fakeWorker.u8string(),
                    "--config", (base / "none.json").u8string(),
                    "--model", q4eDir.u8string(),
                    "--prefill-chunk-size", "4096",
                    "--env", "AILA_Q35_PREFILL_CHUNK=2048"
                }, opts);
                ResolveServerStartupOptions(parsed, opts);
                Expect(!ReadProcessEnvUtf8("AILA_PREFILL_CHUNK").has_value(),
                       "Explicit legacy --env must prevent synthetic AILA_PREFILL_CHUNK override");
                Expect(ReadProcessEnvUtf8("AILA_Q35_PREFILL_CHUNK") == "2048",
                       "Explicit --env AILA_Q35_PREFILL_CHUNK must override --prefill-chunk-size");
            }

            // aila-server.json prefill_chunk_size=3072 -> propagates to AILA_PREFILL_CHUNK
            const auto chunkCfgPath = base / "chunk-cfg.json";
            {
                std::ofstream out(chunkCfgPath, std::ios::binary | std::ios::trunc);
                out << R"({"immediate":{},"restart_required":{"model":")"
                    << q4eDir.generic_u8string()
                    << R"(","prefill_chunk_size":3072}})";
            }
            SetProcessEnvUtf8("AILA_PREFILL_CHUNK", "8192");
            UnsetProcessEnvUtf8("AILA_Q35_PREFILL_CHUNK");
            {
                ServerOptions opts;
                const auto parsed = ParseServerCliArgs(std::vector<std::string>{
                    "--worker", fakeWorker.u8string(),
                    "--config", chunkCfgPath.u8string()
                }, opts);
                ResolveServerStartupOptions(parsed, opts);
                Expect(opts.prefillChunkSize == 3072, "Expected prefillChunkSize=3072 from config file");
                Expect(ReadProcessEnvUtf8("AILA_PREFILL_CHUNK") == "3072",
                       "aila-server.json prefill_chunk_size must propagate to AILA_PREFILL_CHUNK");
            }
        }

        std::filesystem::current_path(prevCwd);
    } catch (...) {
        std::filesystem::current_path(prevCwd);
        throw;
    }

    _wputenv_s(L"AILA_PREFILL_CHUNK", L"");
    _wputenv_s(L"AILA_Q35_PREFILL_CHUNK", L"");
    _wputenv_s(L"AILA_Q4E_SERVER_MTP", L"");
    _wputenv_s(L"AILA_Q4E_MTP_DRAFT", L"");
    _wputenv_s(L"AILA_Q4E_MTP_MAX_CONTEXT", L"");
    _wputenv_s(L"AILA_INIT_WARMUP", L"");
    _wputenv_s(L"AILA_INIT_WARMUP_BATCH", L"");
    _wputenv_s(L"AILA_SERVER_PRIORITY", L"");
}

void TestDFlash2RelativePathResolution() {
    using namespace aila::server;
    aila::test::ScopedTempDir baseDir("aila_v4_dflash2_rel_test");
    const auto& base = baseDir.path();
    std::error_code ec;
    const auto fakeWorker = base / "AilaFakeWorker.exe";
    { std::ofstream ofs(fakeWorker, std::ios::binary | std::ios::trunc); ofs << "stub"; }
    const auto q4Dir = base / "Qwen4-35B-A3B-BNB-NF4";
    std::filesystem::create_directories(q4Dir, ec);
    {
        std::ofstream ofs(q4Dir / "config.json", std::ios::binary | std::ios::trunc);
        ofs << R"({"model_type":"qwen4_moe","quantization_config":{"quant_method":"bitsandbytes","load_in_4bit":true,"bnb_4bit_quant_type":"nf4","bnb_4bit_compute_dtype":"float16"},"hidden_size":2560,"num_hidden_layers":48,"vocab_size":151936})";
    }
    const auto dfDir = base / "models" / "Qwen4-35B-A3B-Dflash2";
    std::filesystem::create_directories(dfDir, ec);
    const auto expectedDfAbs = std::filesystem::absolute(dfDir).lexically_normal();

    const auto prevCwd = std::filesystem::current_path();
    struct CwdAndEnvGuard {
        std::filesystem::path prev;
        ~CwdAndEnvGuard() {
            std::error_code e;
            std::filesystem::current_path(prev, e);
            _wputenv_s(L"AILA_DFLASH2_MODEL", L"");
            _wputenv_s(L"AILA_DFLASH2_QUANT", L"");
            _wputenv_s(L"AILA_Q4E_SERVER_MTP", L"");
            _wputenv_s(L"AILA_Q4E_MTP_DRAFT", L"");
            _wputenv_s(L"AILA_Q4E_VRAM_RESERVE_MB", L"");
        }
    } guard{prevCwd};

    std::filesystem::current_path(base);
    _wputenv_s(L"AILA_DFLASH2_MODEL", L"");

    // 1. CLI --dflash2-model relative path resolves to absolute normalized path
    {
        ServerOptions opts;
        const auto parsed = ParseServerCliArgs(std::vector<std::string>{
            "--worker", fakeWorker.u8string(),
            "--model", "./Qwen4-35B-A3B-BNB-NF4",
            "--dflash2-model", "./models/Qwen4-35B-A3B-Dflash2",
            "--config", (base / "none.json").u8string()
        }, opts);
        ResolveServerStartupOptions(parsed, opts);
        const auto it = opts.env.find("AILA_DFLASH2_MODEL");
        Expect(it != opts.env.end(), "AILA_DFLASH2_MODEL must be present in resolved options.env");
        Expect(std::filesystem::u8path(it->second) == expectedDfAbs,
               "Relative --dflash2-model must resolve to absolute path: got " + it->second);
        const auto procEnv = ReadProcessEnvUtf8("AILA_DFLASH2_MODEL");
        Expect(procEnv.has_value() && std::filesystem::u8path(*procEnv) == expectedDfAbs,
               "Process env AILA_DFLASH2_MODEL must also be updated to absolute path for child workers");
    }

    // 2. Process env AILA_DFLASH2_MODEL relative path also resolves into options.env as absolute
    {
        _wputenv_s(L"AILA_DFLASH2_MODEL", L"models/Qwen4-35B-A3B-Dflash2");
        ServerOptions opts;
        const auto parsed = ParseServerCliArgs(std::vector<std::string>{
            "--worker", fakeWorker.u8string(),
            "--model", "Qwen4-35B-A3B-BNB-NF4",
            "--config", (base / "none.json").u8string()
        }, opts);
        ResolveServerStartupOptions(parsed, opts);
        const auto it = opts.env.find("AILA_DFLASH2_MODEL");
        Expect(it != opts.env.end() && std::filesystem::u8path(it->second) == expectedDfAbs,
               "Relative env AILA_DFLASH2_MODEL must resolve to absolute path");
        _wputenv_s(L"AILA_DFLASH2_MODEL", L"");
    }

    // 3. Non-existent relative --dflash2-model throws immediately at startup validation
    ExpectThrows([&] {
        ServerOptions opts;
        const auto parsed = ParseServerCliArgs(std::vector<std::string>{
            "--worker", fakeWorker.u8string(),
            "--model", "Qwen4-35B-A3B-BNB-NF4",
            "--dflash2-model", "./models/does-not-exist",
            "--config", (base / "none.json").u8string()
        }, opts);
        ResolveServerStartupOptions(parsed, opts);
    }, "Missing --dflash2-model directory must fail fast");
}

#ifdef __linux__
void TestTelemetryDrmDevice() {
    using aila::server::IsTelemetryDrmDevice;
    // Exercise the prefilter without requiring an installed GPU or privileges.
    struct stat st{};
    st.st_mode = S_IFCHR | 0660;
    st.st_rdev = makedev(226, 0);
    Expect(IsTelemetryDrmDevice(st), "DRM primary node should be sampled");
    st.st_rdev = makedev(226, 128);
    Expect(IsTelemetryDrmDevice(st), "DRM render node should be sampled");
    st.st_mode = S_IFREG | 0644;
    Expect(!IsTelemetryDrmDevice(st), "Only character devices should be sampled");
    st.st_mode = S_IFCHR;
    st.st_rdev = makedev(1, 3);
    Expect(!IsTelemetryDrmDevice(st), "Non-DRM character devices should be skipped");
}
#endif

void TestTelemetryGpuSelection() {
    using namespace aila::server;
    const uint64_t GiB = 1024ULL * 1024ULL * 1024ULL;
    // Hybrid RTX 5090 (32 GB) + Intel Arc A770 (16 GB) + Intel UHD 770 (128 MB) + Microsoft Basic Render Driver
    const std::vector<TelemetryGpuCandidate> hybrid = {
        {0x10DEu, 32ULL * GiB, false, "NVIDIA GeForce RTX 5090", "luid_0x00000000_0x00010001"},
        {0x8086u, 16ULL * GiB, false, "Intel(R) Arc(TM) A770 Graphics", "luid_0x00000000_0x00010002"},
        {0x8086u, 128ULL * 1024ULL * 1024ULL, false, "Intel(R) UHD Graphics 770", "luid_0x00000000_0x00010003"},
        {0x1414u, 64ULL * GiB, true, "Microsoft Basic Render Driver", "luid_0x00000000_0x00010004"},
    };
    const auto picked = SelectPreferredTelemetryGpuIndex(hybrid);
    Expect(picked.has_value() && *picked == 1,
           "Windows telemetry must prefer Intel discrete Arc A770 over higher-VRAM NVIDIA RTX 5090");

    // Intel iGPU + NVIDIA dGPU: still prefer Intel (SYCL/L0 target) over non-Intel
    const std::vector<TelemetryGpuCandidate> igpuAndNvidia = {
        {0x10DEu, 32ULL * GiB, false, "NVIDIA GeForce RTX 5090", "luid_0x00000000_0x00010001"},
        {0x8086u, 128ULL * 1024ULL * 1024ULL, false, "Intel(R) UHD Graphics 770", "luid_0x00000000_0x00010003"},
    };
    const auto pickedIgpu = SelectPreferredTelemetryGpuIndex(igpuAndNvidia);
    Expect(pickedIgpu.has_value() && *pickedIgpu == 1,
           "Windows telemetry must prefer Intel adapter over non-Intel adapter");

    // Two Intel discrete GPUs: pick higher VRAM by default, or respect LUID/name overrides
    const std::vector<TelemetryGpuCandidate> dualArc = {
        {0x8086u, 12ULL * GiB, false, "Intel(R) Arc(TM) B580 Graphics", "luid_0x00000000_0x00020001"},
        {0x8086u, 16ULL * GiB, false, "Intel(R) Arc(TM) A770 Graphics", "luid_0x00000000_0x00020002"},
    };
    Expect(SelectPreferredTelemetryGpuIndex(dualArc) == std::optional<size_t>(1),
           "Dual Intel discrete GPUs must default to larger dedicated VRAM");
    Expect(SelectPreferredTelemetryGpuIndex(dualArc, "0x00020001") == std::optional<size_t>(0),
           "AILA_TELEMETRY_GPU_LUID override must select matching adapter");
    Expect(SelectPreferredTelemetryGpuIndex(dualArc, "", "b580") == std::optional<size_t>(0),
           "AILA_TELEMETRY_GPU_NAME override must select matching adapter (case-insensitive)");

    // Non-Intel only fallback: pick largest hardware GPU, never software
    const std::vector<TelemetryGpuCandidate> nonIntel = {
        {0x1414u, 64ULL * GiB, true, "Microsoft Basic Render Driver", "luid_0x00000000_0x00030001"},
        {0x1002u, 8ULL * GiB, false, "AMD Radeon", "luid_0x00000000_0x00030002"},
        {0x10DEu, 24ULL * GiB, false, "NVIDIA RTX", "luid_0x00000000_0x00030003"},
    };
    Expect(SelectPreferredTelemetryGpuIndex(nonIntel) == std::optional<size_t>(2),
           "Non-Intel fallback must pick largest hardware VRAM and ignore software adapters");

    // Multi-GPU selection returns all discrete GPUs in the top Intel tier
    const std::vector<TelemetryGpuCandidate> dualA770WithIgpuAndWarp = {
        {0x1414u, 64ULL * GiB, true, "Microsoft Basic Render Driver", "luid_0x00000000_0x00000001"},
        {0x8086u, 512ULL * (1ULL << 20), false, "Intel UHD Graphics", "luid_0x00000000_0x00000002"},
        {0x8086u, 16ULL * GiB, false, "Intel(R) Arc(TM) A770 Graphics", "luid_0x00000000_0x00000003"},
        {0x8086u, 16ULL * GiB, false, "Intel(R) Arc(TM) A770 Graphics", "luid_0x00000000_0x00000004"},
    };
    const auto multi = SelectMonitoredTelemetryGpuIndices(dualA770WithIgpuAndWarp);
    Expect(multi.size() == 2 && multi[0] == 2 && multi[1] == 3,
           "SelectMonitoredTelemetryGpuIndices must return both Intel discrete A770 GPUs");
    const auto pinned = SelectMonitoredTelemetryGpuIndices(dualA770WithIgpuAndWarp, "0x00000004");
    Expect(pinned.size() == 1 && pinned[0] == 3,
           "Explicit LUID override must pin monitoring to a single GPU");
}

void TestProcessPriorityConfigAndPrecedence() {
    using namespace aila::server;
    struct EnvResetGuard {
        ~EnvResetGuard() { _wputenv_s(L"AILA_SERVER_PRIORITY", L""); }
    } envResetGuard;

    _wputenv_s(L"AILA_SERVER_PRIORITY", L"");

    // 1. CLI parsing & validation
    {
        ServerOptions opts;
        Expect(opts.processPriority == "normal", "Default processPriority must be normal");
        const auto parsed = ParseServerCliArgs(std::vector<std::string>{"--process-priority", "above_normal"}, opts);
        Expect(parsed.cliProvided.processPriority && opts.processPriority == "above_normal",
               "--process-priority above_normal parsing failed");
    }
    {
        ServerOptions opts;
        const auto parsed = ParseServerCliArgs(std::vector<std::string>{"--process-priority=high"}, opts);
        Expect(parsed.cliProvided.processPriority && opts.processPriority == "high",
               "--process-priority=high parsing failed");
    }
    ExpectThrows([&] {
        ServerOptions opts;
        (void)ParseServerCliArgs(std::vector<std::string>{"--process-priority", "realtime"}, opts);
    }, "Invalid --process-priority must throw");

    // 2. ApplyConfigPatch & ToJson roundtrip
    {
        PersistentServerConfig cfg;
        cfg.restartRequired.model = "m";
        ApplyConfigPatch(ParseStrictConfigJson(R"({"restart_required":{"process_priority":"above_normal"}})"),
                         cfg, 4096, false);
        Expect(cfg.restartRequired.processPriority == "above_normal", "Config patch process_priority failed");
        Expect(ToJson(cfg.restartRequired)["process_priority"].asString() == "above_normal",
               "ToJson process_priority mismatch");
        ExpectThrows([&] {
            ApplyConfigPatch(ParseStrictConfigJson(R"({"restart_required":{"process_priority":"idle"}})"),
                             cfg, 4096, false);
        }, "Invalid config patch process_priority must throw");
    }

    // 3. Precedence: CLI > Config > Env (AILA_SERVER_PRIORITY) > Default
    aila::test::ScopedTempDir baseDir("aila_v4_priority_test");
    const auto& base = baseDir.path();
    std::error_code ec;
    const auto fakeWorker = base / "AilaFakeWorker.exe";
    { std::ofstream ofs(fakeWorker, std::ios::binary | std::ios::trunc); ofs << "stub"; }
    const auto q4Dir = base / "Qwen4-35B-A3B-BNB-NF4";
    std::filesystem::create_directories(q4Dir, ec);
    {
        std::ofstream ofs(q4Dir / "config.json", std::ios::binary | std::ios::trunc);
        ofs << R"({"model_type":"qwen4_moe","quantization_config":{"quant_method":"bitsandbytes","load_in_4bit":true,"bnb_4bit_quant_type":"nf4","bnb_4bit_compute_dtype":"float16"},"hidden_size":2560,"num_hidden_layers":48,"vocab_size":151936})";
    }
    const auto cfgPath = base / "aila-server.json";
    {
        PersistentServerConfig diskCfg;
        diskCfg.restartRequired.model = q4Dir.u8string();
        diskCfg.restartRequired.backend = "auto";
        diskCfg.restartRequired.processPriority = "above_normal";
        SaveConfigFileAtomic(cfgPath, diskCfg);
    }
    const auto emptyCfgPath = base / "aila-server-no-priority.json";

    try {
        // Env > Default when neither CLI nor Config provides process_priority
        {
            _wputenv_s(L"AILA_SERVER_PRIORITY", L"high");
            ServerOptions opts;
            const auto parsed = ParseServerCliArgs(std::vector<std::string>{
                "--worker", fakeWorker.u8string(), "--model", q4Dir.u8string(), "--config", emptyCfgPath.u8string()
            }, opts);
            ResolveServerStartupOptions(parsed, opts);
            Expect(opts.processPriority == "high", "AILA_SERVER_PRIORITY must apply when CLI and config omit process_priority");
        }
        // Config > Env
        {
            _wputenv_s(L"AILA_SERVER_PRIORITY", L"high");
            ServerOptions opts;
            const auto parsed = ParseServerCliArgs(std::vector<std::string>{
                "--worker", fakeWorker.u8string(), "--config", cfgPath.u8string()
            }, opts);
            ResolveServerStartupOptions(parsed, opts);
            Expect(opts.processPriority == "above_normal", "Saved config process_priority must override AILA_SERVER_PRIORITY");
        }
        // CLI > Config > Env
        {
            _wputenv_s(L"AILA_SERVER_PRIORITY", L"high");
            ServerOptions opts;
            const auto parsed = ParseServerCliArgs(std::vector<std::string>{
                "--worker", fakeWorker.u8string(), "--config", cfgPath.u8string(), "--process-priority", "normal"
            }, opts);
            ResolveServerStartupOptions(parsed, opts);
            Expect(opts.processPriority == "normal", "CLI --process-priority must override saved config and env");
        }
        // Invalid Env throws when fallback is used
        ExpectThrows([&] {
            _wputenv_s(L"AILA_SERVER_PRIORITY", L"invalid_level");
            ServerOptions opts;
            const auto parsed = ParseServerCliArgs(std::vector<std::string>{
                "--worker", fakeWorker.u8string(), "--model", q4Dir.u8string(), "--config", emptyCfgPath.u8string()
            }, opts);
            ResolveServerStartupOptions(parsed, opts);
        }, "Invalid AILA_SERVER_PRIORITY must throw");
        _wputenv_s(L"AILA_SERVER_PRIORITY", L"");
    } catch (...) {
        _wputenv_s(L"AILA_SERVER_PRIORITY", L"");
        throw;
    }
}

void TestMultimodalPrefixReuseHelpers() {
    using namespace aila::server;

    // FIPS 180-4 test vectors for SHA-256 (empty, short, and multi-block).
    Expect(ComputeSha256Hex("") == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
           "SHA-256 empty string mismatch");
    Expect(ComputeSha256Hex("abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
           "SHA-256 'abc' mismatch");
    Expect(ComputeSha256Hex("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq") ==
               "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1",
           "SHA-256 multi-block vector mismatch");
    const std::string hashA = ComputeSha256Hex("fake-png-image-A");
    const std::string hashB = ComputeSha256Hex("fake-png-image-B");
    Expect(hashA != hashB && hashA.size() == 64 && hashB.size() == 64, "Distinct image hashes expected");

    // Cryptographic SHA-256: determinism, avalanche, and multi-thread safety.
    {
        std::string buf(16384, '\x5a');
        const std::string baseHash = ComputeSha256Hex(buf);
        Expect(baseHash.size() == 64 && baseHash == ComputeSha256Hex(buf),
               "ComputeSha256Hex must be deterministic 64-char lowercase hex");
        for (const char ch : baseHash) {
            Expect((ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'f'),
                   "ComputeSha256Hex emitted non-hex character");
        }
        for (size_t pos : {size_t{0}, size_t{15}, size_t{16}, size_t{8191}, size_t{16383}}) {
            buf[pos] ^= '\x01';
            const std::string flipped = ComputeSha256Hex(buf);
            Expect(flipped != baseHash, "Single-bit flip must change ComputeSha256Hex");
            buf[pos] ^= '\x01';
        }
        // Concurrent calls across threads must agree with single-threaded results.
        std::vector<std::thread> workers;
        std::atomic<bool> ok{true};
        for (int t = 0; t < 4; ++t) {
            workers.emplace_back([&] {
                for (int iter = 0; iter < 16; ++iter) {
                    if (ComputeSha256Hex(buf) != baseHash ||
                        ComputeSha256Hex("abc") != "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad") {
                        ok.store(false);
                    }
                }
            });
        }
        for (auto& w : workers) w.join();
        Expect(ok.load(), "Concurrent SHA-256 calls produced inconsistent results");
    }

    constexpr int32_t kVisStart = 151652;
    constexpr int32_t kImgPad = 151655;
    constexpr int32_t kVisEnd = 151653;

    // 1. Text-only cache reused by text + new image request (Turn 2 -> Turn 3).
    {
        const std::vector<int32_t> cached = {1, 2, 3, 4, 5, 6, 7};
        const std::vector<int32_t> prompt = {1, 2, 3, 4, kVisStart, kImgPad, kImgPad, kImgPad, kVisEnd, 9};
        const std::vector<VisionTokenSpan> promptSpans = {{5, 8, hashA}};
        const size_t lcp = ComputeMultimodalPrefixLcp(cached, {}, prompt, promptSpans, prompt.size() - 1);
        Expect(lcp == 4, "Text->Image should reuse all 4 matching pre-image text tokens");
    }

    // 2. Vision cache reused by follow-up turn with same image (Turn 3 -> Turn 4).
    {
        const std::vector<int32_t> cached = {1, 2, kVisStart, kImgPad, kImgPad, kImgPad, kVisEnd, 10, 11};
        const std::vector<VisionTokenSpan> cachedSpans = {{3, 6, hashA}};
        const std::vector<int32_t> prompt = {1, 2, kVisStart, kImgPad, kImgPad, kImgPad, kVisEnd, 10, 11, 12, 13};
        const std::vector<VisionTokenSpan> promptSpans = {{3, 6, hashA}};
        const size_t lcp = ComputeMultimodalPrefixLcp(cached, cachedSpans, prompt, promptSpans, prompt.size() - 1);
        Expect(lcp == cached.size(), "Image->Followup with same image must achieve exact prefix hit");
    }

    // 3. Same dimensions & identical <|image_pad|> tokens, but DIFFERENT image bytes -> stop before image!
    {
        const std::vector<int32_t> cached = {1, 2, kVisStart, kImgPad, kImgPad, kImgPad, kVisEnd, 10, 11};
        const std::vector<VisionTokenSpan> cachedSpans = {{3, 6, hashA}};
        const std::vector<int32_t> prompt = {1, 2, kVisStart, kImgPad, kImgPad, kImgPad, kVisEnd, 10, 11, 12};
        const std::vector<VisionTokenSpan> promptSpans = {{3, 6, hashB}};
        const size_t lcp = ComputeMultimodalPrefixLcp(cached, cachedSpans, prompt, promptSpans, prompt.size() - 1);
        Expect(lcp == 3, "Different image with same token count must stop before <|image_pad|> span");
    }

    // 4. Never split in the middle of an image span (even if raw tokens match partially).
    {
        const std::vector<int32_t> cached = {1, 2, kVisStart, kImgPad, kImgPad, kImgPad, kVisEnd, 10};
        const std::vector<VisionTokenSpan> cachedSpans = {{3, 6, hashA}};
        const std::vector<int32_t> prompt = {1, 2, kVisStart, kImgPad, kImgPad, 99};
        const std::vector<VisionTokenSpan> promptSpans = {{3, 6, hashA}};
        const size_t lcp = ComputeMultimodalPrefixLcp(cached, cachedSpans, prompt, promptSpans, prompt.size() - 1);
        Expect(lcp == 3, "Partial match inside image span must clamp before image start");
    }

    // 5. Plain-text request reusing a vision session stops before the cached image span.
    {
        const std::vector<int32_t> cached = {1, 2, kVisStart, kImgPad, kImgPad, kVisEnd, 10};
        const std::vector<VisionTokenSpan> cachedSpans = {{3, 5, hashA}};
        const std::vector<int32_t> prompt = {1, 2, kVisStart, kImgPad, kImgPad, kVisEnd, 20};
        const size_t lcp = ComputeMultimodalPrefixLcp(cached, cachedSpans, prompt, {}, prompt.size() - 1);
        Expect(lcp == 3, "Plain-text request must not match across cached vision image span");
    }

    // 6. Multi-image: Image A matches, Image B differs -> keeps Image A + intermediate text, stops before Image B!
    {
        const std::vector<int32_t> cached = {
            1, 2, kVisStart, kImgPad, kImgPad, kVisEnd, 10, 11, kVisStart, kImgPad, kImgPad, kVisEnd, 20
        };
        const std::vector<VisionTokenSpan> cachedSpans = {{3, 5, hashA}, {9, 11, hashA}};
        const std::vector<int32_t> prompt = {
            1, 2, kVisStart, kImgPad, kImgPad, kVisEnd, 10, 11, kVisStart, kImgPad, kImgPad, kVisEnd, 20, 21
        };
        const std::vector<VisionTokenSpan> promptSpans = {{3, 5, hashA}, {9, 11, hashB}};
        const size_t lcp = ComputeMultimodalPrefixLcp(cached, cachedSpans, prompt, promptSpans, prompt.size() - 1);
        Expect(lcp == 9, "Multi-image should keep matching first image + text and stop before mismatched second image");
    }
}


void TestDpDevicesConfigAndPrecedence() {
    using namespace aila::server;
    struct EnvResetGuard {
        ~EnvResetGuard() {
#ifdef _WIN32
            _wputenv_s(L"AILA_DP_DEVICES", L"");
            _wputenv_s(L"AILA_PP_DEVICES", L"");
#else
            unsetenv("AILA_DP_DEVICES");
            unsetenv("AILA_PP_DEVICES");
#endif
        }
    } envResetGuard;
#ifdef _WIN32
    _wputenv_s(L"AILA_DP_DEVICES", L"");
    _wputenv_s(L"AILA_PP_DEVICES", L"");
#else
    unsetenv("AILA_DP_DEVICES");
    unsetenv("AILA_PP_DEVICES");
#endif

    // 1. ParseDpDeviceSelectors normalization & validation
    Expect(ParseDpDeviceSelectors("").empty(), "Empty dp-devices must produce empty vector");
    {
        const auto sels = ParseDpDeviceSelectors("0, 1");
        Expect(sels.size() == 2 && sels[0] == "level_zero:0" && sels[1] == "level_zero:1",
               "Numeric dp-devices must normalize to level_zero:<idx>");
    }
    {
        const auto sels = ParseDpDeviceSelectors("level_zero:0,level_zero:1,opencl:2");
        Expect(sels.size() == 3 && sels[0] == "level_zero:0" && sels[2] == "opencl:2",
               "Explicit selectors must be preserved");
    }
    ExpectThrows([] { (void)ParseDpDeviceSelectors("0"); }, "Single device in --dp-devices must throw");
    ExpectThrows([] { (void)ParseDpDeviceSelectors("0,"); }, "Trailing comma in --dp-devices must throw");
    ExpectThrows([] { (void)ParseDpDeviceSelectors("0,99"); }, "Out-of-range GPU index in --dp-devices must throw");
    ExpectThrows([] { (void)ParseDpDeviceSelectors("0,gpu1"); }, "Selector without colon in --dp-devices must throw");
    Expect(!IsValidDpDevicesSpec("0"), "IsValidDpDevicesSpec must reject single entry");
    Expect(IsValidDpDevicesSpec("0,1"), "IsValidDpDevicesSpec must accept 0,1");

    // 2. Config JSON patch & roundtrip
    {
        PersistentServerConfig cfg;
        cfg.restartRequired.model = "m";
        ApplyConfigPatch(ParseStrictConfigJson(R"({"restart_required":{"dp_devices":"0,1"}})"),
                         cfg, 4096, false);
        Expect(cfg.restartRequired.dpDevices == "0,1", "Config patch dp_devices failed");
        Expect(ToJson(cfg.restartRequired)["dp_devices"].asString() == "0,1", "ToJson dp_devices mismatch");
        ExpectThrows([&] {
            ApplyConfigPatch(ParseStrictConfigJson(R"({"restart_required":{"dp_devices":"0"}})"),
                             cfg, 4096, false);
        }, "Invalid dp_devices config patch must throw");
    }

    // 3. Precedence (CLI > Config > Env) and mutual-exclusion checks
    aila::test::ScopedTempDir baseDir("aila_v4_dp_test");
    const auto& base = baseDir.path();
    std::error_code ec;
    const auto fakeWorker = base / "AilaFakeWorker.exe";
    { std::ofstream ofs(fakeWorker, std::ios::binary | std::ios::trunc); ofs << "stub"; }
    const auto q4Dir = base / "Qwen4-35B-A3B-BNB-NF4";
    std::filesystem::create_directories(q4Dir, ec);
    {
        std::ofstream ofs(q4Dir / "config.json", std::ios::binary | std::ios::trunc);
        ofs << R"({"model_type":"qwen4_moe","quantization_config":{"quant_method":"bitsandbytes","load_in_4bit":true,"bnb_4bit_quant_type":"nf4","bnb_4bit_compute_dtype":"float16"},"hidden_size":2560,"num_hidden_layers":48,"vocab_size":151936})";
    }
    const auto cfgPath = base / "aila-server.json";
    {
        PersistentServerConfig diskCfg;
        diskCfg.restartRequired.model = q4Dir.u8string();
        diskCfg.restartRequired.backend = "auto";
        diskCfg.restartRequired.dpDevices = "0,1";
        SaveConfigFileAtomic(cfgPath, diskCfg);
    }
    const auto emptyCfgPath = base / "aila-server-empty.json";

    try {
        // Env applies when CLI & Config omit dp_devices
        {
#ifdef _WIN32
            _wputenv_s(L"AILA_DP_DEVICES", L"0,1");
#else
            setenv("AILA_DP_DEVICES", "0,1", 1);
#endif
            ServerOptions opts;
            const auto parsed = ParseServerCliArgs(std::vector<std::string>{
                "--worker", fakeWorker.u8string(), "--model", q4Dir.u8string(),
                "--sessions", "3", "--config", emptyCfgPath.u8string()
            }, opts);
            ResolveServerStartupOptions(parsed, opts);
            Expect(opts.WorkerCount() == 2 && opts.TotalMaxSessions() == 6 && opts.TotalSessionCapacity() == 6,
                   "AILA_DP_DEVICES must scale WorkerCount and TotalMaxSessions");
        }
        // CLI overrides Config and Env
        {
            ServerOptions opts;
            const auto parsed = ParseServerCliArgs(std::vector<std::string>{
                "--worker", fakeWorker.u8string(), "--model", q4Dir.u8string(),
                "--dp-devices", "0,1,2", "--sessions", "2", "--decode-batch-size", "2", "--config", cfgPath.u8string()
            }, opts);
            ResolveServerStartupOptions(parsed, opts);
            Expect(opts.WorkerCount() == 3 && opts.TotalMaxSessions() == 6,
                   "CLI --dp-devices must override config and env");
        }
        // Mutual exclusion with --pp-devices
        ExpectThrows([&] {
            ServerOptions opts;
            const auto parsed = ParseServerCliArgs(std::vector<std::string>{
                "--worker", fakeWorker.u8string(), "--model", q4Dir.u8string(),
                "--dp-devices", "0,1", "--pp-devices", "0,1", "--config", emptyCfgPath.u8string()
            }, opts);
            ResolveServerStartupOptions(parsed, opts);
        }, "--dp-devices with --pp-devices must throw");
        // Mutual exclusion with --llm-device-selector
        ExpectThrows([&] {
            ServerOptions opts;
            const auto parsed = ParseServerCliArgs(std::vector<std::string>{
                "--worker", fakeWorker.u8string(), "--model", q4Dir.u8string(),
                "--dp-devices", "0,1", "--llm-device-selector", "level_zero:0",
                "--config", emptyCfgPath.u8string()
            }, opts);
            ResolveServerStartupOptions(parsed, opts);
        }, "--dp-devices with --llm-device-selector must throw");
    } catch (...) {
        throw;
    }
}



void TestPdDevicesConfigAndPrecedence() {
    using namespace aila::server;
    namespace fs = std::filesystem;
    aila::test::ScopedTempDir dirGuard("aila_v4_pd_test");
    const auto& dir = dirGuard.path();
    std::error_code initEc;
    const auto modelDir = dir / "Qwen4-35B-A3B-BNB-NF4";
    fs::create_directories(modelDir, initEc);
    {
        std::ofstream ofs(modelDir / "config.json", std::ios::binary | std::ios::trunc);
        ofs << R"({"model_type":"qwen4_moe","quantization_config":{"quant_method":"bitsandbytes","load_in_4bit":true,"bnb_4bit_quant_type":"nf4","bnb_4bit_compute_dtype":"float16"},"hidden_size":2560,"num_hidden_layers":48,"vocab_size":151936})";
    }
    const auto fakeWorker = dir / "AilaFakeWorker.exe";
    { std::ofstream ofs(fakeWorker, std::ios::binary | std::ios::trunc); ofs << "stub"; }

    struct EnvGuard {
        std::string key;
        std::optional<std::string> prev;
        explicit EnvGuard(std::string k) : key(std::move(k)) {
            if (const char* v = std::getenv(key.c_str())) prev = v;
        }
        ~EnvGuard() {
#ifdef _WIN32
            if (prev) _putenv_s(key.c_str(), prev->c_str());
            else _putenv_s(key.c_str(), "");
#else
            if (prev) setenv(key.c_str(), prev->c_str(), 1);
            else unsetenv(key.c_str());
#endif
        }
        void Set(const char* val) {
#ifdef _WIN32
            _putenv_s(key.c_str(), val ? val : "");
#else
            if (val && *val) setenv(key.c_str(), val, 1);
            else unsetenv(key.c_str());
#endif
        }
    };
    EnvGuard envP("AILA_PD_PREFILL_DEVICES");
    EnvGuard envD("AILA_PD_DECODE_DEVICES");
    EnvGuard envThr("AILA_PD_MIN_PREFILL_TOKENS");
    EnvGuard envDp("AILA_DP_DEVICES");
    EnvGuard envPp("AILA_PP_DEVICES");
    envP.Set(""); envD.Set(""); envThr.Set(""); envDp.Set(""); envPp.Set("");

    const auto emptyCfg = dir / "empty.json";

    {
        ServerOptions opts;
        const auto parsed = ParseServerCliArgs({
            "--worker", fakeWorker.u8string(), "--model", modelDir.u8string(), "--backend", "qwen4exp_nf4",
            "--pd-prefill-devices", "0", "--pd-decode-devices", "1",
            "--pd-min-prefill-tokens", "128", "--sessions", "4", "--decode-batch-size", "4",
            "--config", emptyCfg.u8string()
        }, opts);
        ResolveServerStartupOptions(parsed, opts);
        Expect(opts.IsPdMode(), "PD mode must be active");
        Expect(opts.pdPrefillDeviceSelectors == std::vector<std::string>{"level_zero:0"},
               "PD prefill selector must normalize to level_zero:0");
        Expect(opts.pdDecodeDeviceSelectors == std::vector<std::string>{"level_zero:1"},
               "PD decode selector must normalize to level_zero:1");
        Expect(opts.pdMinPrefillTokens == 128, "PD min prefill tokens must match CLI");
        Expect(opts.WorkerCount() == 2, "1P1D worker count must be 2");
        Expect(opts.TotalMaxSessions() == 4, "1P1D total max sessions must equal decode worker sessions");
    }

    const auto cfgPath = dir / "pd.json";
    {
        std::ofstream out(cfgPath);
        out << R"({"restart_required":{"pd_prefill_devices":"level_zero:0","pd_decode_devices":"level_zero:1,level_zero:2","pd_min_prefill_tokens":512}})";
    }
    envP.Set("0");
    envD.Set("3");
    envThr.Set("64");
    {
        ServerOptions opts;
        const auto parsed = ParseServerCliArgs({
            "--worker", fakeWorker.u8string(), "--model", modelDir.u8string(), "--backend", "qwen4exp_nf4",
            "--sessions", "2", "--decode-batch-size", "2", "--config", cfgPath.u8string()
        }, opts);
        ResolveServerStartupOptions(parsed, opts);
        Expect(opts.pdDecodeDeviceSelectors.size() == 2 && opts.pdMinPrefillTokens == 512,
               "Config PD settings must override env");
        Expect(opts.TotalMaxSessions() == 4, "1P2D with sessions=2 must have TotalMaxSessions=4");
    }
    {
        ServerOptions opts;
        const auto parsed = ParseServerCliArgs({
            "--worker", fakeWorker.u8string(), "--model", modelDir.u8string(), "--backend", "qwen4exp_nf4",
            "--pd-prefill-devices", "0", "--pd-decode-devices", "1", "--pd-min-prefill-tokens", "32",
            "--sessions", "2", "--decode-batch-size", "2", "--config", cfgPath.u8string()
        }, opts);
        ResolveServerStartupOptions(parsed, opts);
        Expect(opts.pdDecodeDeviceSelectors.size() == 1 && opts.pdMinPrefillTokens == 32,
               "CLI PD settings must override config and env");
    }

    envP.Set(""); envD.Set(""); envThr.Set("");
    ExpectThrows([&] {
        ServerOptions opts;
        const auto parsed = ParseServerCliArgs({
            "--worker", fakeWorker.u8string(), "--model", modelDir.u8string(), "--backend", "qwen4exp_nf4",
            "--pd-prefill-devices", "0", "--config", emptyCfg.u8string()
        }, opts);
        ResolveServerStartupOptions(parsed, opts);
    }, "Unpaired --pd-prefill-devices must throw");

    ExpectThrows([&] {
        ServerOptions opts;
        const auto parsed = ParseServerCliArgs({
            "--worker", fakeWorker.u8string(), "--model", modelDir.u8string(), "--backend", "qwen4exp_nf4",
            "--pd-prefill-devices", "0", "--pd-decode-devices", "1",
            "--dp-devices", "0,1", "--config", emptyCfg.u8string()
        }, opts);
        ResolveServerStartupOptions(parsed, opts);
    }, "PD with --dp-devices must throw");

    ExpectThrows([&] {
        ServerOptions opts;
        const auto parsed = ParseServerCliArgs({
            "--worker", fakeWorker.u8string(), "--model", modelDir.u8string(), "--backend", "qwen4exp_nf4",
            "--pd-prefill-devices", "0", "--pd-decode-devices", "1",
            "--pp-devices", "0,1", "--config", emptyCfg.u8string()
        }, opts);
        ResolveServerStartupOptions(parsed, opts);
    }, "PD with --pp-devices must throw");

    ExpectThrows([&] {
        ServerOptions opts;
        const auto parsed = ParseServerCliArgs({
            "--worker", fakeWorker.u8string(), "--model", modelDir.u8string(), "--backend", "qwen4exp_nf4",
            "--pd-prefill-devices", "0", "--pd-decode-devices", "1",
            "--llm-device-selector", "level_zero:0", "--config", emptyCfg.u8string()
        }, opts);
        ResolveServerStartupOptions(parsed, opts);
    }, "PD with --llm-device-selector must throw");
}


void TestScopedPdPrefillEnv() {
    auto getEnv = [](const char* k) -> std::optional<std::string> {
        return aila::server::ReadProcessEnvUtf8(k);
    };
    auto setEnv = [](const char* k, const char* v) {
        if (v) aila::server::SetProcessEnvUtf8(k, v);
        else aila::server::UnsetProcessEnvUtf8(k);
    };

    const char* keys[] = {
        "AILA_PD_DRAFT_SYNC",
        "AILA_DFLASH2_MODEL",
        "AILA_DFLASH2_QUANT",
        "AILA_DFLASH2_GPU_CODEBOOKS",
        "AILA_Q4E_SERVER_MTP",
        "AILA_Q4E_MTP_DRAFT",
    };
    std::vector<std::pair<const char*, std::optional<std::string>>> backup;
    for (const char* k : keys) backup.emplace_back(k, getEnv(k));
    struct RestoreGuard {
        decltype(backup)& b;
        decltype(setEnv)& s;
        ~RestoreGuard() {
            for (const auto& [k, v] : b) s(k, v ? v->c_str() : nullptr);
        }
    } guard{backup, setEnv};

    auto applyToPosixEnv = [](const std::vector<aila::runtime::EnvironmentDelta>& deltas) {
        const auto isolated = aila::runtime::build_isolated_posix_environment(
            {
                "AILA_DFLASH2_MODEL=D:/models/dflash2",
                "AILA_DFLASH2_QUANT=q2",
                "AILA_DFLASH2_GPU_CODEBOOKS=1",
                "AILA_Q4E_SERVER_MTP=1",
                "AILA_Q4E_MTP_DRAFT=1",
            },
            deltas);
        std::map<std::string, std::string> envMap;
        for (const auto& entry : isolated.entries) {
            const size_t eq = entry.find('=');
            if (eq != std::string::npos) {
                envMap[entry.substr(0, eq)] = entry.substr(eq + 1);
            }
        }
        return envMap;
    };

    // Default (AILA_PD_DRAFT_SYNC unset => true): keep draft model/MTP, force host codebooks,
    // without mutating the parent process environment.
    setEnv("AILA_PD_DRAFT_SYNC", nullptr);
    setEnv("AILA_DFLASH2_MODEL", "D:/models/dflash2");
    setEnv("AILA_DFLASH2_QUANT", "q2");
    setEnv("AILA_DFLASH2_GPU_CODEBOOKS", "1");
    setEnv("AILA_Q4E_SERVER_MTP", "1");
    setEnv("AILA_Q4E_MTP_DRAFT", "1");
    {
        std::vector<aila::runtime::EnvironmentDelta> deltas;
        aila::server::detail::AppendPdPrefillDeltas(deltas);
        const auto childEnv = applyToPosixEnv(deltas);
        Expect(childEnv.at("AILA_DFLASH2_MODEL") == "D:/models/dflash2",
               "sync=default must preserve AILA_DFLASH2_MODEL in child env");
        Expect(childEnv.at("AILA_DFLASH2_QUANT") == "q2",
               "sync=default must preserve AILA_DFLASH2_QUANT in child env");
        Expect(childEnv.at("AILA_Q4E_SERVER_MTP") == "1",
               "sync=default must preserve AILA_Q4E_SERVER_MTP in child env");
        Expect(childEnv.at("AILA_Q4E_MTP_DRAFT") == "1",
               "sync=default must preserve AILA_Q4E_MTP_DRAFT in child env");
        Expect(childEnv.at("AILA_DFLASH2_GPU_CODEBOOKS") == "0",
               "sync=default must force AILA_DFLASH2_GPU_CODEBOOKS=0 in child env");
        Expect(getEnv("AILA_DFLASH2_GPU_CODEBOOKS") == std::optional<std::string>("1"),
               "sync=default must not mutate parent AILA_DFLASH2_GPU_CODEBOOKS");
    }

    // Disabled (AILA_PD_DRAFT_SYNC=0): scrub all draft settings in child env only.
    setEnv("AILA_PD_DRAFT_SYNC", "0");
    {
        std::vector<aila::runtime::EnvironmentDelta> deltas;
        aila::server::detail::AppendPdPrefillDeltas(deltas);
        const auto childEnv = applyToPosixEnv(deltas);
        Expect(childEnv.count("AILA_DFLASH2_MODEL") == 0, "sync=0 must unset AILA_DFLASH2_MODEL in child env");
        Expect(childEnv.count("AILA_DFLASH2_QUANT") == 0, "sync=0 must unset AILA_DFLASH2_QUANT in child env");
        Expect(childEnv.count("AILA_DFLASH2_GPU_CODEBOOKS") == 0, "sync=0 must unset AILA_DFLASH2_GPU_CODEBOOKS in child env");
        Expect(childEnv.at("AILA_Q4E_SERVER_MTP") == "0",
               "sync=0 must set AILA_Q4E_SERVER_MTP=0 in child env");
        Expect(childEnv.at("AILA_Q4E_MTP_DRAFT") == "0",
               "sync=0 must set AILA_Q4E_MTP_DRAFT=0 in child env");
        Expect(getEnv("AILA_DFLASH2_MODEL") == std::optional<std::string>("D:/models/dflash2"),
               "sync=0 must not mutate parent AILA_DFLASH2_MODEL");
        Expect(getEnv("AILA_DFLASH2_QUANT") == std::optional<std::string>("q2"),
               "sync=0 must not mutate parent AILA_DFLASH2_QUANT");
        Expect(getEnv("AILA_DFLASH2_GPU_CODEBOOKS") == std::optional<std::string>("1"),
               "sync=0 must not mutate parent AILA_DFLASH2_GPU_CODEBOOKS");
        Expect(getEnv("AILA_Q4E_SERVER_MTP") == std::optional<std::string>("1"),
               "sync=0 must not mutate parent AILA_Q4E_SERVER_MTP");
        Expect(getEnv("AILA_Q4E_MTP_DRAFT") == std::optional<std::string>("1"),
               "sync=0 must not mutate parent AILA_Q4E_MTP_DRAFT");
    }
}

void TestMultiGpuCacheRetentionHelpers() {
    using aila::server::detail::IsStrongPrefixCacheMatch;
    using aila::server::detail::ShouldOffloadToPdPrefill;

    // Cold long prompt offloads to P-worker.
    Expect(ShouldOffloadToPdPrefill(4096, 0, 0, 256),
           "cold long prompt must offload to P-worker");
    // Short prompt bypasses P-worker.
    Expect(!ShouldOffloadToPdPrefill(200, 0, 0, 256),
           "short prompt below threshold must bypass P-worker");
    // Warm D-worker cache (8K) + 512-token followup, P-worker cold -> stay on D-worker.
    Expect(!ShouldOffloadToPdPrefill(8704, 8192, 0, 256),
           "followup hitting warm D-worker cache must stay on D-worker when P-worker is cold");
    // Warm D-worker cache (8K) + 512-token followup, P-worker also warm (>=8K) -> offload to P-worker.
    Expect(ShouldOffloadToPdPrefill(8704, 8192, 8192, 256),
           "followup may offload to P-worker when P-worker matches D-worker warm cache");
    // Small D-worker cache (1K) + huge new suffix (4K) -> offload to P-worker.
    Expect(ShouldOffloadToPdPrefill(5120, 1024, 0, 256),
           "large uncached suffix exceeding D-worker cache should offload to P-worker");
    // Exact full cache hit -> never offload.
    Expect(!ShouldOffloadToPdPrefill(2048, 2048, 2048, 256),
           "full prefix cache hit must not offload");

    // Prefix cache strong-match helper.
    Expect(IsStrongPrefixCacheMatch(90, 100), "short prefix at 90% must match");
    Expect(!IsStrongPrefixCacheMatch(89, 100), "short prefix below 90% must not match");
    Expect(IsStrongPrefixCacheMatch(512, 1024), "long prefix >=512 and >=50% must match");
    Expect(IsStrongPrefixCacheMatch(4096, 6000), "long prefix after thinking strip must match");
    Expect(!IsStrongPrefixCacheMatch(400, 1000), "long prefix <512 and <90% must not match");
    Expect(!IsStrongPrefixCacheMatch(512, 1200), "long prefix <50% must not match");
    Expect(!IsStrongPrefixCacheMatch(0, 100), "zero lcp must not match");
    Expect(!IsStrongPrefixCacheMatch(100, 0), "zero cached len must not match");

    // Prefix cache tiered-LRU eviction comparator.
    using aila::server::detail::PrefixCacheVictimCandidate;
    using aila::server::detail::IsBetterPrefixCacheVictim;
    const PrefixCacheVictimCandidate emptySlot{true, false, 0, 100, 0};
    const PrefixCacheVictimCandidate shortOld{false, false, 48, 1, 0};
    const PrefixCacheVictimCandidate shortNew{false, false, 28, 2, 0};
    const PrefixCacheVictimCandidate longOld{false, false, 314, 1, 0};
    const PrefixCacheVictimCandidate longNew{false, false, 512, 3, 0};
    const PrefixCacheVictimCandidate visionShort{false, true, 32, 1, 0};
    Expect(IsBetterPrefixCacheVictim(emptySlot, shortOld), "empty slot must be evicted before any populated slot");
    Expect(IsBetterPrefixCacheVictim(shortOld, shortNew), "equal-tier short prompts must evict LRU (smaller seq)");
    Expect(!IsBetterPrefixCacheVictim(shortNew, shortOld), "strict weak ordering: anti-symmetry on short LRU");
    Expect(IsBetterPrefixCacheVictim(shortNew, longOld), "recent short side request must be evicted before older long prefix");
    Expect(!IsBetterPrefixCacheVictim(longOld, shortNew), "long prefix must be protected against short side requests");
    Expect(IsBetterPrefixCacheVictim(longOld, longNew), "two long prefixes must evict LRU (smaller seq)");
    Expect(IsBetterPrefixCacheVictim(shortNew, visionShort), "multimodal cached prefix must be protected over short text side request");
    Expect(!IsBetterPrefixCacheVictim(shortOld, shortOld), "irreflexivity");
}

void TestTelemetryDrmFdinfoParsingAndLoad() {
    using namespace aila::server;
    // 1. i915 style nanosecond engine counters + multi-instance capacity.
    const char* i915LinesPrev[] = {
        "drm-driver:\ti915",
        "drm-client-id:\t109",
        "drm-pdev:\t0000:09:00.0",
        "drm-engine-render:\t0 ns",
        "drm-engine-copy:\t1000000000 ns",
        "drm-engine-video:\t200000000 ns",
        "drm-engine-capacity-video:\t2",
        "drm-engine-compute:\t500000000 ns",
    };
    const char* i915LinesCurr[] = {
        "drm-driver:\ti915",
        "drm-client-id:\t109",
        "drm-pdev:\t0000:09:00.0",
        "drm-engine-render:\t0 ns",
        "drm-engine-copy:\t1100000000 ns",
        "drm-engine-video:\t1000000000 ns",
        "drm-engine-capacity-video:\t2",
        "drm-engine-compute:\t1250000000 ns",
    };
    DrmFdinfoSample sPrev, sCurr;
    for (const char* line : i915LinesPrev) ParseDrmFdinfoLine(line, sPrev);
    for (const char* line : i915LinesCurr) ParseDrmFdinfoLine(line, sCurr);
    Expect(sPrev.isDrm && sPrev.pdev == "0000:09:00.0" && sPrev.clientId == "109", "i915 header fields parsed");
    Expect(sPrev.counters.count("capacity-video") == 0, "drm-engine-capacity- must not be misparsed as an engine class");
    Expect(sPrev.counters["video"].capacity == 2, "drm-engine-capacity-video must set capacity=2");
    DrmClientEngineMap prevMap{{sPrev.clientId, sPrev.counters}};
    DrmClientEngineMap currMap{{sCurr.clientId, sCurr.counters}};
    // Over 1.0 s: compute delta = 0.75 s (75%), video delta = 0.80 s / 2 = 40%, copy = 10% -> max = 75%.
    const double i915Load = ComputeDrmEngineLoadPct(prevMap, currMap, 1000000000ULL);
    Expect(i915Load > 74.9 && i915Load < 75.1, "i915 compute engine load should be ~75%");
    // Too-short elapsed window (<50 ms) must not produce a spike.
    Expect(ComputeDrmEngineLoadPct(prevMap, currMap, 10000000ULL) == 0.0, "sub-50ms window must return 0% for ns mode");

    // 2. xe style cycle counters (independent of elapsedNs).
    const char* xePrevLines[] = {
        "drm-driver:\txe",
        "drm-client-id:\t42",
        "drm-pdev:\t0000:03:00.0",
        "drm-cycles-rcs:\t1000",
        "drm-total-cycles-rcs:\t10000",
    };
    const char* xeCurrLines[] = {
        "drm-driver:\txe",
        "drm-client-id:\t42",
        "drm-pdev:\t0000:03:00.0",
        "drm-cycles-rcs:\t1600",
        "drm-total-cycles-rcs:\t11000",
    };
    DrmFdinfoSample xPrev, xCurr;
    for (const char* line : xePrevLines) ParseDrmFdinfoLine(line, xPrev);
    for (const char* line : xeCurrLines) ParseDrmFdinfoLine(line, xCurr);
    DrmClientEngineMap xePrevMap{{xPrev.clientId, xPrev.counters}};
    DrmClientEngineMap xeCurrMap{{xCurr.clientId, xCurr.counters}};
    const double xeLoad = ComputeDrmEngineLoadPct(xePrevMap, xeCurrMap, 0ULL);
    Expect(xeLoad > 59.9 && xeLoad < 60.1, "xe cycle load should be 60%");
}

void TestIssue48MultiGpuTelemetryAndStageExperts() {
    using namespace aila::server;
    const uint64_t GiB = 1024ULL * 1024ULL * 1024ULL;

    // Issue #48 Bug 1 & Bug 2: DXGI reports [A750, A770, Ghost A750] while Level Zero
    // reports [0: A770, 1: A750]. FilterAndOrderHardwareGpus must drop the virtual
    // display ghost adapter, reorder to Level Zero order, and recompute totals.
    HardwareSnapshot raw;
    raw.gpus.push_back(GpuDeviceSnapshot{0, "Intel(R) Arc(TM) A750 Graphics", "luid_0x00000000_0x000107D5", 12.0, 300ULL << 20, 7ULL * GiB, 8ULL * GiB});
    raw.gpus.push_back(GpuDeviceSnapshot{1, "Intel(R) Arc(TM) A770 Graphics", "luid_0x00000000_0x00011870", 88.0, 12500ULL << 20, 15ULL * GiB, 16ULL * GiB});
    raw.gpus.push_back(GpuDeviceSnapshot{2, "Intel(R) Arc(TM) A750 Graphics", "luid_0x00000000_0x0001C0A2", 0.0, 0, 7ULL * GiB, 8ULL * GiB});
    raw.vramTotalBytes = 32ULL * GiB;
    raw.vramUsedBytes = (300ULL + 12500ULL) << 20;

    const std::vector<std::string> l0Order{
        "luid_0x00000000_0x00011870", // L0[0] = A770
        "luid_0x00000000_0x000107d5", // L0[1] = A750 (case-insensitive match)
    };
    const HardwareSnapshot filtered = FilterAndOrderHardwareGpus(raw, l0Order, false);
    Expect(filtered.gpus.size() == 2, "Virtual display duplicate adapter must be filtered out");
    Expect(filtered.gpus[0].index == 0 && filtered.gpus[0].luidText == "luid_0x00000000_0x00011870",
           "L0[0] (A770) must be ordered first");
    Expect(filtered.gpus[0].vramUsedBytes == (12500ULL << 20), "L0[0] must carry A770 VRAM");
    Expect(filtered.gpus[1].index == 1 && filtered.gpus[1].luidText == "luid_0x00000000_0x000107D5",
           "L0[1] (A750) must be ordered second");
    Expect(filtered.gpus[1].vramUsedBytes == (300ULL << 20), "L0[1] must carry A750 VRAM");
    Expect(filtered.vramTotalBytes == 24ULL * GiB, "Aggregate VRAM total must exclude ghost adapter (24 GiB, not 32 GiB)");
    Expect(filtered.gpuLoadPct && *filtered.gpuLoadPct > 49.9 && *filtered.gpuLoadPct < 50.1,
           "Aggregate GPU load must average only real L0 adapters (50%)");

    // User override must bypass L0 filtering.
    const HardwareSnapshot overridden = FilterAndOrderHardwareGpus(raw, l0Order, true);
    Expect(overridden.gpus.size() == 3, "Explicit user telemetry GPU override must bypass L0 filter");

    // Fail-open when no LUID matches (e.g., Linux PCI address vs empty/unrelated LUID).
    const HardwareSnapshot noMatch = FilterAndOrderHardwareGpus(raw, {"luid_0x00000000_0xDEADBEEF"}, false);
    Expect(noMatch.gpus.size() == 3, "Filter must fail open when no adapter matches");

    // Issue #48 Bug 3: MoE experts must sum across PP stages within a worker,
    // without double-counting independent DP worker replicas.
    using aila::server::detail::StageExpertCounts;
    using aila::server::detail::AggregateWorkerStageExperts;
    std::map<std::string, std::map<int, StageExpertCounts>> ppExperts;
    ppExperts["worker:llm"][0] = StageExpertCounts{7409, 783, 1.85};
    ppExperts["worker:llm"][1] = StageExpertCounts{2048, 0, 0.0};
    const auto ppAgg = AggregateWorkerStageExperts(ppExperts);
    Expect(ppAgg.valid, "PP expert aggregation must be valid");
    Expect(ppAgg.vram == 9457, "PP experts_vram must sum Stage 0 + Stage 1 (7409 + 2048)");
    Expect(ppAgg.ram == 783, "PP experts_ram must sum Stage 0 + Stage 1 (783 + 0)");
    Expect(ppAgg.total == 10240, "PP experts_total must be 10240");
    Expect(ppAgg.ramGib > 1.84 && ppAgg.ramGib < 1.86, "PP experts_ram_gib must sum across stages");

    std::map<std::string, std::map<int, StageExpertCounts>> dpExperts;
    dpExperts["worker:llm:0"][0] = StageExpertCounts{9457, 783, 1.85};
    dpExperts["worker:llm:1"][0] = StageExpertCounts{9457, 783, 1.85};
    const auto dpAgg = AggregateWorkerStageExperts(dpExperts);
    Expect(dpAgg.valid && dpAgg.vram == 9457 && dpAgg.ram == 783 && dpAgg.total == 10240,
           "DP worker replicas must not double-count MoE experts");
}

void TestMultiGpuTopologyGuard() {
    using namespace aila::multigpu;

    auto mk = [](int idx, uint32_t vid, uint32_t did, double vram_gib, bool igpu, int drv, const char* name) {
        GpuDeviceProfile p{};
        p.l0_index = idx;
        p.vendor_id = vid;
        p.device_id = did;
        p.vram_bytes = static_cast<uint64_t>(vram_gib * static_cast<double>(kGiB));
        p.integrated = igpu;
        p.driver_index = drv;
        p.name = name;
        p.arch = ClassifyGpuArch(vid, did, igpu);
        return p;
    };

    // 1. Homogeneous dual A770 (issue #39 baseline).
    {
        const std::vector<GpuDeviceProfile> dual = {
            mk(0, 0x8086, 0x56a0, 15.56, false, 0, "Intel Arc A770"),
            mk(1, 0x8086, 0x56a0, 15.56, false, 0, "Intel Arc A770"),
        };
        const auto res = ValidatePpTopology({0, 1}, dual);
        Expect(res.ok, "Dual A770 PP must pass");
        Expect(res.warnings.empty(), "Homogeneous dual A770 same-driver PP should have no warnings");
        const auto even = ComputeVramWeightedPpSplit(40, {dual[0].vram_bytes, dual[1].vram_bytes}, false);
        Expect(even == std::vector<int>({20, 20}), "Dual A770 even split must be [20, 20]");
        const auto spec = ComputeVramWeightedPpSplit(40, {dual[0].vram_bytes, dual[1].vram_bytes}, true);
        Expect(spec == std::vector<int>({24, 16}), "Dual A770 speculative tail split must be [24, 16]");
    }

    // 2. Triple A770 (experimental warning + 4-layer block split [16, 12, 12]).
    {
        const std::vector<GpuDeviceProfile> triple = {
            mk(0, 0x8086, 0x56a0, 15.11, false, 0, "Intel Arc A770"),
            mk(1, 0x8086, 0x56a0, 15.11, false, 0, "Intel Arc A770"),
            mk(2, 0x8086, 0x56a0, 15.11, false, 0, "Intel Arc A770"),
        };
        const auto res = ValidatePpTopology({0, 1, 2}, triple);
        Expect(res.ok, "Triple A770 PP must pass");
        Expect(!res.warnings.empty(), "Triple A770 PP must emit experimental warning");
        const auto sp = ComputeVramWeightedPpSplit(
            40, {triple[0].vram_bytes, triple[1].vram_bytes, triple[2].vram_bytes}, false);
        Expect(sp == std::vector<int>({16, 12, 12}), "Triple A770 40-layer split must be [16, 12, 12]");
    }

    // 3. Heterogeneous DG2: A770 (15.56 GiB) + A750 (7.75 GiB) (john-borton in issue #39).
    {
        const std::vector<GpuDeviceProfile> het = {
            mk(0, 0x8086, 0x56a0, 15.56, false, 0, "Intel Arc A770"),
            mk(1, 0x8086, 0x56a1, 7.75, false, 0, "Intel Arc A750"),
        };
        const auto res = ValidatePpTopology({0, 1}, het);
        Expect(res.ok, "A770 + A750 PP must pass");
        bool sawHetWarn = false;
        for (const auto& w : res.warnings) {
            if (w.find("Heterogeneous VRAM") != std::string::npos) sawHetWarn = true;
        }
        Expect(sawHetWarn, "A770 + A750 must emit heterogeneous VRAM warning");
        const auto fwd = ComputeVramWeightedPpSplit(40, {het[0].vram_bytes, het[1].vram_bytes}, false);
        Expect(fwd == std::vector<int>({28, 12}), "A770+A750 weighted split must be [28, 12]");
        const auto rev = ComputeVramWeightedPpSplit(40, {het[1].vram_bytes, het[0].vram_bytes}, false);
        Expect(rev == std::vector<int>({16, 24}), "A750+A770 weighted split must be [16, 24]");
    }

    // 4. Small DG2: A770 + A380 (6 GiB) rejected by default, allowed with override.
    {
        const std::vector<GpuDeviceProfile> smallDg2 = {
            mk(0, 0x8086, 0x56a0, 15.56, false, 0, "Intel Arc A770"),
            mk(1, 0x8086, 0x56a5, 6.00, false, 0, "Intel Arc A380"),
        };
        Expect(!ValidatePpTopology({0, 1}, smallDg2, false, false, false).ok,
               "A770 + A380 (6 GiB) must be rejected by default");
        Expect(ValidatePpTopology({0, 1}, smallDg2, true, false, false).ok,
               "A770 + A380 must be allowed with allow_unsupported_gpu=true");
    }

    // 5. Mixed DG2 + Xe2 (B580 0xe20b + A770 0x56a0, duncanmcqueen in issue #39).
    {
        const std::vector<GpuDeviceProfile> mixed = {
            mk(0, 0x8086, 0xe20b, 11.33, false, 0, "Intel Arc B580"),
            mk(1, 0x8086, 0x56a0, 15.11, false, 1, "Intel Arc A770"),
        };
        const auto singleB580 = ValidateSingleDevice(mixed[0], mixed);
        Expect(!singleB580.ok, "Selecting B580 must be rejected by default");
        Expect(singleB580.error.find("level_zero:1") != std::string::npos,
               "B580 rejection must recommend A770 at level_zero:1");
        Expect(!ValidatePpTopology({0, 1}, mixed, false, false, false).ok,
               "Cross-architecture B580+A770 PP must be rejected");
        Expect(!ValidatePpTopology({0, 1}, mixed, true, false, false).ok,
               "Cross-architecture B580+A770 PP must remain rejected even with allow_unsupported_gpu=true");
    }

    // 6. A770M + Iris Xe iGPU reporting 57 GiB (yeweimei in issue #39).
    {
        const std::vector<GpuDeviceProfile> igpuHost = {
            mk(0, 0x8086, 0x5690, 15.11, false, 0, "Intel Arc A770M"),
            mk(1, 0x8086, 0x46a6, 57.01, true, 1, "Intel Iris Xe Graphics"),
        };
        const auto igpuRes = ValidateSingleDevice(igpuHost[1], igpuHost);
        Expect(!igpuRes.ok, "Selecting Iris Xe iGPU must be rejected even with 57 GiB reported");
        Expect(igpuRes.error.find("SKIP (iGPU)") != std::string::npos,
               "iGPU rejection must include device table marking SKIP (iGPU)");
        Expect(ValidateSingleDevice(igpuHost[0], igpuHost).ok,
               "A770M (0x5690) must be accepted");
    }

    // 7. Asymmetric PCIe bandwidth advice for PP / PD / DP.
    {
        const std::vector<PcieBandwidthSample> samples = {
            {0, "Intel Arc A770", 23.0, 22.0},
            {1, "Intel Arc A770", 1.83, 1.90},
        };
        const auto wPp = EvaluatePcieAsymmetry(samples, "pp");
        const auto wPd = EvaluatePcieAsymmetry(samples, "pd");
        const auto wDp = EvaluatePcieAsymmetry(samples, "dp");
        Expect(!wPp.empty() && wPp[0].find("PP") != std::string::npos, "Asymmetric PP warning missing");
        Expect(!wPd.empty() && wPd[0].find("D-worker") != std::string::npos, "Asymmetric PD warning missing");
        Expect(!wDp.empty() && wDp[0].find("DP") != std::string::npos, "Asymmetric DP advice missing");
        const auto wSym = EvaluatePcieAsymmetry({{0, "A770", 12.0, 12.0}, {1, "A770", 11.5, 11.5}}, "pp");
        Expect(wSym.empty(), "Symmetric fast PCIe should produce no warnings");
    }

    // 8. Host RAM warnings for 2 and 3+ workers.
    {
        Expect(!EvaluateHostRamForMultiGpu(24ull * kGiB, 2, true, "pd").empty(),
               "2 workers with 24 GiB RAM must warn");
        Expect(EvaluateHostRamForMultiGpu(64ull * kGiB, 2, true, "pd").empty(),
               "2 workers with 64 GiB RAM must not warn");
        Expect(!EvaluateHostRamForMultiGpu(40ull * kGiB, 3, true, "dp").empty(),
               "3 workers with 40 GiB RAM must warn");
        Expect(EvaluateHostRamForMultiGpu(64ull * kGiB, 3, true, "dp").empty(),
               "3 workers with 64 GiB RAM must not warn");
    }

    // 9. Server CLI duplicate / P-D overlap rejection and env override.
    {
        using aila::server::ParseServerCliArgs;
        using aila::server::ResolveServerStartupOptions;
        using aila::server::ServerOptions;
        aila::test::ScopedTempDir tempDirGuard("aila_topo_guard_tests");
        const auto& tempDir = tempDirGuard.path();
        const auto emptyCfg = tempDir / "empty.json";
        const auto fakeWorker = tempDir / "fake_worker.exe";
        { std::ofstream f(emptyCfg); f << "{}"; }
        { std::ofstream f(fakeWorker); f << "stub"; }
        aila::test::ScopedEnv dupGuard("AILA_ALLOW_DUPLICATE_DEVICES", std::nullopt);
        aila::test::ScopedEnv dpGuard("AILA_DP_DEVICES", std::nullopt);
        aila::test::ScopedEnv pdPGuard("AILA_PD_PREFILL_DEVICES", std::nullopt);
        aila::test::ScopedEnv pdDGuard("AILA_PD_DECODE_DEVICES", std::nullopt);
        aila::test::ScopedEnv ppGuard("AILA_PP_DEVICES", std::nullopt);

        ExpectThrows([&] {
            ServerOptions opts;
            const auto parsed = ParseServerCliArgs(std::vector<std::string>{
                "--worker", fakeWorker.u8string(), "--model", tempDir.u8string(),
                "--backend", "qwen4exp_nf4", "--dp-devices", "0,0",
                "--config", emptyCfg.u8string()
            }, opts);
            ResolveServerStartupOptions(parsed, opts);
        }, "Duplicate --dp-devices 0,0 must throw by default");

        ExpectThrows([&] {
            ServerOptions opts;
            const auto parsed = ParseServerCliArgs(std::vector<std::string>{
                "--worker", fakeWorker.u8string(), "--model", tempDir.u8string(),
                "--backend", "qwen4exp_nf4",
                "--pd-prefill-devices", "0", "--pd-decode-devices", "0",
                "--config", emptyCfg.u8string()
            }, opts);
            ResolveServerStartupOptions(parsed, opts);
        }, "Overlapping --pd-prefill-devices 0 / --pd-decode-devices 0 must throw by default");

        {
            aila::test::ScopedEnv allowDupGuard("AILA_ALLOW_DUPLICATE_DEVICES", std::string("1"));
            ServerOptions opts1;
            const auto parsed1 = ParseServerCliArgs(std::vector<std::string>{
                "--worker", fakeWorker.u8string(), "--model", tempDir.u8string(),
                "--backend", "qwen4exp_nf4", "--dp-devices", "0,0",
                "--config", emptyCfg.u8string()
            }, opts1);
            ResolveServerStartupOptions(parsed1, opts1);

            ServerOptions opts2;
            const auto parsed2 = ParseServerCliArgs(std::vector<std::string>{
                "--worker", fakeWorker.u8string(), "--model", tempDir.u8string(),
                "--backend", "qwen4exp_nf4",
                "--pd-prefill-devices", "0", "--pd-decode-devices", "0",
                "--config", emptyCfg.u8string()
            }, opts2);
            ResolveServerStartupOptions(parsed2, opts2);
        }
    }
}

void TestTelemetryMutexDecouplingAndHealthFields() {
    using namespace aila::server;
    namespace wire = aila::ipc::v2;

    // 1. Structured IPC v2 engine_telemetry_v1 path + static lock-free SerializeTelemetrySnapshot.
    {
        ServerTelemetryCollector collector;
        ServerOptions opts;
        opts.backend = "qwen35_nf4";
        opts.kvType = "tq4";
        opts.contextTokens = 32768;
        collector.InitFromOptions(opts);

        wire::EngineTelemetryMetadata meta;
        meta.workerDeviceLuid = "00000000:00012345";
        meta.gpuMappings.push_back(wire::EngineTelemetryGpuMapping{0, -1, "00000000:00012345", true});
        meta.moeStages.push_back(wire::EngineTelemetryStageExperts{0, 64, 16, 12.5});
        meta.pleHostRam = true;
        meta.pleRamGib = 6.25;
        meta.mtpEnabled = true;
        meta.mtpWidth = 3;
        meta.mtpDraftSlots = 4;
        meta.layers = 48;
        meta.linearLayers = 12;
        collector.ObserveModelTelemetry("worker:llm", meta);

        {
            const auto mtpSnap = collector.SnapshotEngineState();
            Expect(mtpSnap.mtpEnabled && mtpSnap.mtpWidth == 3 && mtpSnap.mtpDraftSlots == 4,
                   "Structured MTP fields mismatch");
        }

        wire::EngineTelemetryMetadata dfMeta;
        dfMeta.dflash2Enabled = true;
        dfMeta.dflash2Quant = "nf4";
        dfMeta.dflash2BlockSize = 8;
        dfMeta.dflash2CodebooksOnHost = true;
        dfMeta.dflash2DraftVramMb = 1024.5;
        dfMeta.dflash2SessionKvMb = 128.25;
        collector.ObserveModelTelemetry("worker:llm", dfMeta);

        wire::EngineTelemetryEvent hitEv;
        hitEv.vramHitRate = 87.5;
        collector.ObserveTelemetryEvent("worker:llm", hitEv);

        wire::EngineTelemetryEvent mtpEv;
        mtpEv.mtpAcceptRate = 72.0;
        mtpEv.mtpAvgWindow = 2.4;
        collector.ObserveTelemetryEvent("worker:llm", mtpEv);

        collector.RecordRequestStart(512, 128);
        collector.RecordFirstToken(1250.0, 42.5);
        collector.RecordToken(88.5);
        collector.UpdateLastDecodeTokPerS(91.25);

        const auto eng = collector.SnapshotEngineState();
        Expect(eng.isMoe && eng.expertsVram == 64 && eng.expertsRam == 16 && eng.expertsTotal == 80,
               "Structured MoE stage counts mismatch");
        Expect(eng.layers == 48 && eng.linearLayers == 12, "Structured layer counts mismatch");
        Expect(!eng.mtpEnabled && eng.dflash2Enabled && eng.dflash2Quant == "nf4" && eng.dflash2BlockSize == 8,
               "Structured DFlash2 fields must supersede MTP");
        const auto hitRate = collector.CurrentVramHitRate();
        Expect(hitRate.has_value() && std::abs(*hitRate - 87.5) < 1e-6, "CurrentVramHitRate must return 87.5");

        TelemetrySnapshot snap;
        snap.isReady = true;
        snap.modelId = "test-model";
        snap.backend = "qwen35_nf4";
        collector.PopulateSnapshot(snap, {"worker:llm"}, {}, 0);
        const Json::Value json = ServerTelemetryCollector::SerializeTelemetrySnapshot(snap);
        Expect(json["engine"]["is_moe"].asBool(), "Serialized engine.is_moe must be true");
        Expect(json["engine"]["experts_vram"].asInt64() == 64, "Serialized experts_vram mismatch");
        Expect(json["engine"]["experts_ram"].asInt64() == 16, "Serialized experts_ram mismatch");
        Expect(json["engine"]["layers"].asInt() == 48, "Serialized engine.layers mismatch");
        Expect(!json["engine"]["mtp_enabled"].asBool(), "Serialized mtp_enabled must be false when DFlash2 active");
        Expect(json["engine"]["dflash2_enabled"].asBool(), "Serialized dflash2_enabled must be true");
        Expect(std::abs(json["engine"]["vram_hit_rate"].asDouble() - 87.5) < 1e-6,
               "Serialized vram_hit_rate mismatch");
        Expect(std::abs(json["speed"]["last_decode_tok_per_s"].asDouble() - 91.25) < 1e-6,
               "Serialized speed.last_decode_tok_per_s mismatch");
        Expect(json["speed"]["total_tokens_generated"].asUInt64() == 1,
               "UpdateLastDecodeTokPerS must not inflate total_tokens_generated");
    }

    // 2. Legacy fallback log-parsing path (older worker without engine_telemetry_v1).
    {
        ServerTelemetryCollector collector;
        ServerLogEntry e1;
        e1.source = "worker:llm";
        e1.message = "Loading native RAM complement: 24 experts, 8.50 GiB, GPU-only experts=40";
        collector.ObserveLogLine(e1);

        ServerLogEntry e2;
        e2.source = "worker:llm";
        e2.message = "[Q4E MTP] enabled=1 width=3 layers=48 linear=12 draft_slots=4";
        collector.ObserveLogLine(e2);

        ServerLogEntry e3;
        e3.source = "worker:llm";
        e3.message = "[Q4E] hit_rate=0.875 accept_rate=0.665 em_per_win=2.1";
        collector.ObserveLogLine(e3);

        const auto eng = collector.SnapshotEngineState();
        Expect(eng.isMoe && eng.expertsVram == 40 && eng.expertsRam == 24 && eng.expertsTotal == 64,
               "Fallback ObserveLogLine must parse MoE expert counts");
        Expect(std::abs(eng.expertsRamGib - 8.5) < 1e-6,
               "Fallback ObserveLogLine must parse MoE RAM GiB");
        Expect(eng.mtpEnabled && eng.mtpWidth == 3 && eng.layers == 48 &&
               eng.linearLayers == 12 && eng.mtpDraftSlots == 4,
               "Fallback ObserveLogLine must parse [Q4E MTP] metadata");
        Expect(eng.vramHitRate.has_value() && std::abs(*eng.vramHitRate - 87.5) < 1e-6,
               "Fallback ObserveLogLine must parse hit_rate");
        Expect(eng.mtpAcceptRate.has_value() && std::abs(*eng.mtpAcceptRate - 66.5) < 1e-6 &&
               eng.mtpAvgWindow.has_value() && std::abs(*eng.mtpAvgWindow - 2.1) < 1e-6,
               "Fallback ObserveLogLine must parse accept_rate and em_per_win");
    }

    // 2b. RequestRunner::Report() /health contract and safe weak_ptr observer lifecycle.
    {
        ServerOptions runnerOpts;
        runnerOpts.backend = "qwen35_nf4";
        runnerOpts.kvType = "tq4";
        runnerOpts.contextTokens = 4096;
        auto runner = std::make_shared<RequestRunner>(runnerOpts, 1024);
        runner->StartTelemetrySampling();
        const Json::Value health = runner->Report();
        Expect(health.isObject() && health.isMember("model_state") &&
               health.isMember("queued_requests") && health.isMember("decode_tok_per_s") &&
               health.isMember("max_sessions") && health.isMember("active_requests"),
               "RequestRunner::Report() must expose core /health fields");
        runner.reset();
        // Logging after RequestRunner destruction must remain safe (no UAF via DefaultServerLog observer).
        DefaultServerLog().Info("test", "post-destroy log safety check");
    }

    // 3. Concurrent writer + reader stress test proving telemetryMutex_ decoupling and lock-free serialization.
    {
        ServerTelemetryCollector collector;
        std::atomic<bool> done{false};
        std::thread writer([&] {
            for (int i = 1; i <= 200; ++i) {
                wire::EngineTelemetryEvent ev;
                ev.vramHitRate = 50.0 + (i % 50);
                collector.ObserveTelemetryEvent("worker:llm", ev);
                collector.RecordToken(50.0 + (i % 20));
                collector.ObserveTransport(static_cast<size_t>(i * 64), 256, (i % 3) == 0);
            }
            done.store(true, std::memory_order_release);
        });
        int snapshotsSerialized = 0;
        while (!done.load(std::memory_order_acquire) || snapshotsSerialized < 20) {
            TelemetrySnapshot snap;
            collector.PopulateSnapshot(snap, {"worker:llm"}, {}, 0);
            const Json::Value out = ServerTelemetryCollector::SerializeTelemetrySnapshot(snap);
            Expect(out.isObject() && out.isMember("engine") && out.isMember("speed"),
                   "Concurrent SerializeTelemetrySnapshot produced malformed JSON");
            ++snapshotsSerialized;
            if (done.load(std::memory_order_acquire) && snapshotsSerialized >= 20) break;
        }
        writer.join();
        const auto tsnap = collector.SnapshotTransportMetrics();
        Expect(tsnap.peakPending >= 200 * 64 && tsnap.pauseTicks > 0,
               "Transport metrics were not recorded under concurrent updates");
    }
}

void TestTelemetryConsumerLeaseAndDeltaReset() {
    using namespace aila::server;
    using namespace std::chrono_literals;

    const auto waitUntil = [](const std::function<bool()>& pred,
                              std::chrono::milliseconds timeout = std::chrono::milliseconds(2000)) {
        const auto deadline = std::chrono::steady_clock::now() + timeout;
        while (!pred()) {
            if (std::chrono::steady_clock::now() >= deadline) return false;
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        return true;
    };

    // 1. Consumer lease wake/pause transitions, startup baseline, and delta reset on resume.
    {
        ServerTelemetryCollector collector;
        std::atomic<int> sampleCount{0};
        std::atomic<int> resetCount{0};

        TelemetrySamplerHooks hooks;
        hooks.sample = [&]() -> HardwareSnapshot {
            const int n = ++sampleCount;
            HardwareSnapshot hw;
            hw.gpuName = "Intel Arc A770 Test";
            hw.vramTotalBytes = 16ULL << 30;
            hw.vramUsedBytes = 4ULL << 30;
            hw.cpuPhysicalCores = 12;
            hw.cpuLogicalCores = 24;
            hw.cpuPct = 10.0 + static_cast<double>(n);
            hw.ramTotalBytes = 64ULL << 30;
            hw.ramUsedBytes = 16ULL << 30;
            hw.ramAvailBytes = 48ULL << 30;
            hw.gpuLoadPct = 25.0;
            return hw;
        };
        hooks.resetBaselines = [&]() {
            ++resetCount;
        };

        collector.ConfigureTelemetrySamplingForTest(25ms, 90ms, std::move(hooks));
        collector.StartTelemetrySampling(
            []() { return 42.0; },
            []() { return std::vector<std::string>{}; },
            false);

        // Must capture exactly 1 startup baseline sample and then pause while idle.
        Expect(waitUntil([&] { return collector.IsTelemetrySamplingPaused(); }),
               "Telemetry collector must pause after startup baseline when no consumer polls");
        Expect(sampleCount.load() == 1, "Startup must capture exactly 1 baseline sample before pausing");
        Expect(resetCount.load() == 0, "Startup baseline must not invoke ResetBaselines");

        std::this_thread::sleep_for(80ms);
        Expect(sampleCount.load() == 1,
               "Paused telemetry collector must execute zero samples while no consumer polls");

        // First consumer poll returns populated startup metadata and wakes the collector.
        TelemetrySnapshot snap;
        collector.PopulateSnapshot(snap, {}, {}, 0);
        Expect(snap.latestHardware.gpuName == "Intel Arc A770 Test",
               "Startup baseline must populate gpuName before first consumer poll");
        Expect(snap.latestHardware.vramTotalBytes == (16ULL << 30),
               "Startup baseline must populate vramTotalBytes before first consumer poll");
        Expect(snap.latestHardware.cpuPhysicalCores == 12 && snap.latestHardware.cpuLogicalCores == 24,
               "Startup baseline must populate CPU core counts before first consumer poll");
        Expect(snap.configuredCpuThreads == 6,
               "Startup baseline must populate configuredCpuThreads before first consumer poll");

        // Collector must wake immediately, reset delta baselines once, and resume periodic sampling.
        Expect(waitUntil([&] { return sampleCount.load() >= 4; }),
               "PopulateSnapshot must wake paused telemetry collector and resume periodic sampling");
        Expect(resetCount.load() == 1,
               "Resuming from idle must call ResetBaselines exactly once (not on every active tick)");

        TelemetrySnapshot activeSnap;
        collector.PopulateSnapshot(activeSnap, {}, {}, 0);
        const Json::Value json = ServerTelemetryCollector::SerializeTelemetrySnapshot(activeSnap);
        Expect(json.isObject() && json.isMember("hardware") && json.isMember("history"),
               "Active /api/telemetry JSON must contain hardware and history fields");
        Expect(json["history"].isObject() && json["history"]["cpu_pct"].isArray() &&
               json["history"]["cpu_pct"].size() >= 3,
               "Active sampling must accumulate telemetry history points");

        // Once the consumer stops polling and the lease expires, sampling must pause again.
        Expect(waitUntil([&] { return collector.IsTelemetrySamplingPaused(); }),
               "Telemetry collector must pause again after consumer lease expires");
        const int samplesAtPause = sampleCount.load();
        std::this_thread::sleep_for(80ms);
        Expect(sampleCount.load() == samplesAtPause,
               "Telemetry collector must not sample after lease expiry pause");

        // Second wake must trigger a second delta baseline reset.
        TelemetrySnapshot wakeSnap;
        collector.PopulateSnapshot(wakeSnap, {}, {}, 0);
        Expect(waitUntil([&] { return sampleCount.load() > samplesAtPause; }),
               "Second PopulateSnapshot must wake collector from idle pause");
        Expect(resetCount.load() == 2,
               "Second resume from idle must reset delta baselines again");

        collector.StopTelemetrySampling();
    }

    // 2. Host SystemTelemetrySampler::ResetBaselines clears delta state for the next sample.
    {
        SystemTelemetrySampler sampler;
        (void)sampler.Sample();
        std::this_thread::sleep_for(60ms);
        (void)sampler.Sample();
        sampler.ResetBaselines();
        const HardwareSnapshot afterReset = sampler.Sample();
        Expect(afterReset.cpuPct == 0.0,
               "First Sample() after ResetBaselines must not emit a stale CPU delta");
        Expect(!afterReset.diskReadMbS.has_value() && !afterReset.diskWriteMbS.has_value(),
               "First Sample() after ResetBaselines must not emit stale disk throughput deltas");
        Expect(!afterReset.gpuLoadPct.has_value(),
               "First Sample() after ResetBaselines must not emit a stale GPU load delta");
    }
}

#ifdef __linux__
void TestTelemetryDrmFdinfoCacheAndReuseGuards() {
    using namespace aila::server;
    using namespace std::chrono_literals;

    struct FakeFdEntry {
        struct stat st{};
        DrmFdinfoSample fdinfo;
        bool isDrmDevice = false;
    };

    auto makeDrmStat = [](unsigned minorNum) {
        struct stat st{};
        st.st_mode = S_IFCHR | 0660;
        st.st_rdev = makedev(226, minorNum);
        return st;
    };
    auto makeNonDrmCharStat = []() {
        struct stat st{};
        st.st_mode = S_IFCHR | 0666;
        st.st_rdev = makedev(1, 3); // /dev/null
        return st;
    };
    auto makeFanotifyLikeStat = []() {
        struct stat st{};
        st.st_mode = S_IFREG | 0600;
        st.st_rdev = 0;
        return st;
    };
    auto makeXeSample = [](const std::string& pdev, const std::string& clientId,
                           uint64_t cycles, uint64_t totalCycles) {
        DrmFdinfoSample s;
        s.isDrm = true;
        s.pdev = pdev;
        s.clientId = clientId;
        DrmEngineCounters c;
        c.cycles = cycles;
        c.totalCycles = totalCycles;
        c.hasCycles = true;
        c.hasTotalCycles = true;
        s.counters["rcs"] = c;
        return s;
    };

    std::map<std::pair<std::string, std::string>, FakeFdEntry> procTable;
    int enumerateCalls = 0;
    int statCalls = 0;
    int fdinfoReads = 0;
    int missingFdinfoReads = 0;
    int nonDrmFdinfoReads = 0;

    DrmFdProbeOps ops;
    ops.enumerateProcFds = [&](const DrmFdProbeOps::EnumerateCallback& cb) -> bool {
        ++enumerateCalls;
        for (const auto& [key, entry] : procTable) {
            cb(key.first, key.second, entry.st);
        }
        return true;
    };
    ops.statFd = [&](std::string_view pid, std::string_view fd, struct stat& st) -> bool {
        ++statCalls;
        const auto it = procTable.find({std::string(pid), std::string(fd)});
        if (it == procTable.end()) return false;
        st = it->second.st;
        return true;
    };
    ops.readFdinfo = [&](std::string_view pid, std::string_view fd, DrmFdinfoSample& sample) -> bool {
        ++fdinfoReads;
        const auto it = procTable.find({std::string(pid), std::string(fd)});
        if (it == procTable.end()) {
            ++missingFdinfoReads;
            return false;
        }
        if (!it->second.isDrmDevice) ++nonDrmFdinfoReads;
        sample = it->second.fdinfo;
        return true;
    };

    const std::string targetPci = "0000:03:00.0";
    procTable[{"1001", "5"}] = FakeFdEntry{makeDrmStat(128), makeXeSample(targetPci, "42", 1000, 10000), true};
    procTable[{"1002", "6"}] = FakeFdEntry{makeDrmStat(129), makeXeSample("0000:09:00.0", "77", 500, 10000), true};
    procTable[{"1003", "7"}] = FakeFdEntry{makeFanotifyLikeStat(), DrmFdinfoSample{}, false};

    DrmFdinfoCache cache(ops, 20000ms);
    const auto t0 = DrmFdinfoCache::Clock::time_point{100s};
    DrmClientEngineMap prevEngines;
    Expect(cache.Sample(targetPci, t0, prevEngines), "Initial DRM discovery must succeed");
    Expect(enumerateCalls == 1 && cache.FullDiscoveryCount() == 1,
           "Initial sample must run one full /proc discovery sweep");
    Expect(cache.CachedTargetCount() == 1,
           "Only DRM FDs matching target GPU PCI address should be cached");
    Expect(prevEngines.size() == 1 && prevEngines.count("42") == 1,
           "Initial discovery must populate matching DRM client counters");
    Expect(nonDrmFdinfoReads == 0,
           "Full discovery must never open fdinfo for non-DRM descriptors");

    // Cache hit within rescan interval: direct fdinfo read, zero /proc walks.
    procTable[{"1001", "5"}].fdinfo = makeXeSample(targetPci, "42", 3500, 15000);
    DrmClientEngineMap currEngines;
    Expect(cache.Sample(targetPci, t0 + 1s, currEngines), "Cached DRM sample must succeed");
    Expect(enumerateCalls == 1, "Active tick within rescan interval must not walk /proc");
    Expect(cache.DirectReadCount() == 1, "Active tick must read cached DRM fdinfo directly");
    const double loadPct = ComputeDrmEngineLoadPct(prevEngines, currEngines, 1000000000ULL);
    Expect(std::abs(loadPct - 50.0) < 1e-6, "Cached DRM fdinfo delta must compute accurate 50% load");

    // FD reuse guard: cached (1001, 5) reused as non-DRM descriptor (fanotify / /dev/null) must
    // be rejected by IsTelemetryDrmDevice() WITHOUT reading fdinfo, evicted, and trigger rediscovery.
    procTable[{"1001", "5"}] = FakeFdEntry{makeNonDrmCharStat(), DrmFdinfoSample{}, false};
    procTable[{"2001", "8"}] = FakeFdEntry{makeDrmStat(128), makeXeSample(targetPci, "99", 2000, 20000), true};
    DrmClientEngineMap afterReuse;
    Expect(cache.Sample(targetPci, t0 + 2s, afterReuse), "Sample after FD reuse must succeed");
    Expect(nonDrmFdinfoReads == 0,
           "IsTelemetryDrmDevice reuse guard must prevent opening fdinfo on reused non-DRM FDs");
    Expect(enumerateCalls == 2,
           "Evicting the last cached DRM entry must trigger immediate rediscovery");
    Expect(cache.CachedTargetCount() == 1 && afterReuse.count("99") == 1,
           "Rediscovery after cache exhaustion must find replacement DRM FD");

    // Closed FD eviction: statFd returns false -> evict without reading fdinfo, trigger rediscovery.
    const uint64_t directReadsBeforeClose = cache.DirectReadCount();
    procTable.erase({"2001", "8"});
    DrmClientEngineMap afterClose;
    Expect(cache.Sample(targetPci, t0 + 3s, afterClose), "Sample after FD close must succeed");
    Expect(cache.DirectReadCount() == directReadsBeforeClose && missingFdinfoReads == 0,
           "Closed cached FD must be evicted on stat failure without reading fdinfo");
    Expect(enumerateCalls == 3 && cache.CachedTargetCount() == 0 && afterClose.empty(),
           "Evicting closed final entry must rediscover and leave cache empty when no clients exist");

    // Steady-state empty cache must NOT walk /proc on every 1 Hz tick.
    DrmClientEngineMap idleEmpty;
    Expect(cache.Sample(targetPci, t0 + 4s, idleEmpty), "Empty steady-state sample must succeed");
    Expect(cache.Sample(targetPci, t0 + 15s, idleEmpty), "Empty steady-state sample within interval must succeed");
    Expect(enumerateCalls == 3,
           "Empty steady-state cache must wait for periodic rescan interval before walking /proc");

    // Periodic rescan interval elapses (20s after t0 + 3s): discovers newly launched GPU process.
    procTable[{"3001", "9"}] = FakeFdEntry{makeDrmStat(128), makeXeSample(targetPci, "123", 4000, 40000), true};
    DrmClientEngineMap afterPeriodic;
    Expect(cache.Sample(targetPci, t0 + 23s, afterPeriodic), "Periodic rescan sample must succeed");
    Expect(enumerateCalls == 4, "Periodic rescan must run once rescan interval elapses");
    Expect(cache.CachedTargetCount() == 1 && afterPeriodic.count("123") == 1,
           "Periodic rescan must discover newly started GPU process");

    // Mismatched drm-pdev eviction: cached FD now points to a different GPU's DRM device.
    procTable[{"3001", "9"}].fdinfo = makeXeSample("0000:09:00.0", "123", 5000, 50000);
    DrmClientEngineMap afterPdevMismatch;
    Expect(cache.Sample(targetPci, t0 + 24s, afterPdevMismatch), "Sample after pdev mismatch must succeed");
    Expect(enumerateCalls == 5 && cache.CachedTargetCount() == 0 && afterPdevMismatch.empty(),
           "Cached entry with mismatched drm-pdev must be evicted immediately");
}
#endif

namespace {
// Minimal in-process mock InferenceTransport for direct CPU WorkerPool unit tests.
class MockWorkerTransport final : public aila::runtime::InferenceTransport {
public:
    explicit MockWorkerTransport(std::string epoch) : epoch_(std::move(epoch)) {
        namespace wire = aila::ipc::v2;
        wire::Hello hello;
        hello.epoch = epoch_;
        hello.buildId = "test-build";
        hello.executable = "/fake/worker";
        hello.runtimeDirectory = "/fake";
        hello.currentDirectory = "/fake";
        hello.path = "/fake";
        hello.capabilities = wire::default_capabilities();
        aila::ipc::Frame frame;
        wire::ValidationError err;
        Expect(wire::make_hello(hello, frame, err), "MockWorkerTransport failed to encode Hello: " + err.message);
        responses_.push_back(std::move(frame));
    }

    bool ReadResponse(aila::ipc::Frame& frame, std::string& error) override {
        std::unique_lock<std::mutex> lock(mutex_);
        cv_.wait(lock, [&] { return !responses_.empty() || stopped_; });
        if (responses_.empty()) { error = "stopped"; return false; }
        frame = std::move(responses_.front());
        responses_.pop_front();
        return true;
    }

    bool ReadEvent(aila::ipc::Frame& frame, std::string& error) override {
        std::unique_lock<std::mutex> lock(mutex_);
        cv_.wait(lock, [&] { return stopped_; });
        (void)frame;
        error = "stopped";
        return false;
    }

    bool WriteCommand(const aila::ipc::Frame& frame, std::string& error) override {
        namespace wire = aila::ipc::v2;
        std::lock_guard<std::mutex> lock(mutex_);
        if (stopped_) { error = "stopped"; return false; }
        wire::Command cmd;
        wire::ValidationError val;
        if (!wire::parse_command(frame, cmd, val, limits_)) { error = val.message; return false; }
        wire::Response resp;
        resp.epoch = epoch_;
        resp.rpcId = cmd.rpcId;
        resp.method = cmd.method;
        switch (cmd.method) {
        case wire::Method::WorkerConfigure:
            limits_ = cmd.limits;
            resp.limits = limits_;
            resp.maxDecodeBatchSize = cmd.maxDecodeBatchSize;
            resp.capabilities = wire::default_capabilities();
            resp.worker.domainStatus = wire::DomainStatus::Ready;
            break;
        case wire::Method::ModelLoad:
            lastModelMaxSeq_ = cmd.maxSequenceLength;
            resp.model = {++modelId_, 2048, cmd.maxSequenceLength, 4096,
                          {std::string(wire::model_capability(cmd.backend, cmd.kvType)),
                           "token_requests_v1", "session_lifecycle_v1"},
                          std::nullopt, std::nullopt};
            break;
        case wire::Method::SessionCreate:
            resp.session = {++sessionId_, cmd.modelId, lastModelMaxSeq_, 4096, false, 0};
            break;
        case wire::Method::HandleRelease:
            resp.releaseAccepted = true;
            break;
        case wire::Method::WorkerShutdown:
            resp.worker.domainStatus = wire::DomainStatus::Closed;
            resp.lastEventOrdinal = 0;
            {
                aila::ipc::Frame out;
                wire::ValidationError err;
                Expect(wire::make_response(resp, out, err), err.message);
                responses_.push_back(std::move(out));
                stopped_ = true;
                cv_.notify_all();
            }
            return true;
        default:
            break;
        }
        aila::ipc::Frame out;
        wire::ValidationError err;
        Expect(wire::make_response(resp, out, err), err.message);
        responses_.push_back(std::move(out));
        cv_.notify_all();
        return true;
    }

    void SetLimits(const aila::ipc::v2::Limits& value) override {
        std::lock_guard<std::mutex> lock(mutex_);
        limits_ = value;
    }
    void Stop(bool) noexcept override {
        std::lock_guard<std::mutex> lock(mutex_);
        stopped_ = true;
        cv_.notify_all();
    }
    bool WaitForExit(std::chrono::milliseconds, std::string&) override { return true; }

private:
    std::string epoch_;
    aila::ipc::v2::Limits limits_;
    std::mutex mutex_;
    std::condition_variable cv_;
    std::deque<aila::ipc::Frame> responses_;
    bool stopped_ = false;
    uint64_t modelId_ = 0;
    uint64_t sessionId_ = 0;
    uint32_t lastModelMaxSeq_ = 2048;
};

aila::server::LlmWorkerInstance MakeMockWorker(size_t index, aila::server::WorkerRole role,
                                               uint32_t maxSessions, const std::string& epochHex) {
    using namespace aila::runtime;
    auto transport = std::make_shared<MockWorkerTransport>(epochHex);
    ExpectedInferenceIdentity id{"test-build", "/fake/worker", "/fake", "/fake", "/fake"};
    InferenceClientOptions opts;
    opts.commandTimeout = std::chrono::seconds(2);
    opts.shutdownTimeout = std::chrono::seconds(2);
    auto client = InferenceClient::Connect(transport, id, opts);
    auto model = client->LoadQwen3("/fake/model");
    aila::server::LlmWorkerInstance w;
    w.index = index;
    w.role = role;
    w.maxSessions = maxSessions;
    w.sessionCapacity = maxSessions;
    w.logSource = "worker:llm:" + std::to_string(index);
    w.client = std::move(client);
    w.model = std::move(model);
    return w;
}
} // namespace

void TestWorkerPoolRoutingCacheAndPdRelease() {
    using namespace aila::server;

    // 1. DP routing, prefix-cache affinity, locked-session protection, and tiered LRU eviction.
    {
        WorkerPool pool(/*reuseSessions=*/true, /*pdMode=*/false);
        std::vector<LlmWorkerInstance> workers;
        workers.push_back(MakeMockWorker(0, WorkerRole::Unified, 2, "00000000000000000000000000000001"));
        workers.push_back(MakeMockWorker(1, WorkerRole::Unified, 2, "00000000000000000000000000000002"));
        pool.SetWorkers(std::move(workers), 2048);
        Expect(pool.WorkerCount() == 2, "WorkerPool must hold 2 DP workers");

        // Acquire first slot on worker 0 and return a cached session with prefix [10, 20, 30, 40].
        auto t0 = pool.AcquireWorkerSession({10, 20, 30, 40});
        Expect(t0.slotAcquired && !t0.allWorkersBusy && !t0.noHealthyWorkers && t0.model,
               "First DP AcquireWorkerSession must succeed");
        auto s0 = t0.model->CreateSession();
        const uint64_t s0LocalId = s0->Info().sessionId;
        pool.KeepSession(t0.workerIndex, CachedSession{s0, {10, 20, 30, 40}, {}, false, 0, {}});
        pool.ReleaseWorkerSlot(t0.workerIndex);

        // Request sharing only 50% of cached prefix (2 of 4 tokens) must NOT steal the cached session
        // under kSessionReuseMinPercent = 90%.
        {
            auto tWeak = pool.AcquireWorkerSession({10, 20, 99, 98});
            Expect(tWeak.slotAcquired && !tWeak.session,
                   "50% prefix overlap must not trigger strong reuse under 90% threshold");
            pool.ReleaseWorkerSlot(tWeak.workerIndex);
        }

        // Second request sharing 100% of cached prefix [10, 20, 30, 40] must route to the same worker and reuse s0!
        auto t1 = pool.AcquireWorkerSession({10, 20, 30, 40, 50});
        Expect(t1.slotAcquired && t1.workerIndex == t0.workerIndex && t1.session && t1.commonPrefix == 4,
               "Prefix-aware DP routing must route to cached worker and reuse matching session");
        pool.KeepSession(t1.workerIndex, CachedSession{t1.session, {10, 20, 30, 40, 50}, {}, false, 0, {}});
        pool.ReleaseWorkerSlot(t1.workerIndex);

        // Lock the cached session via EncodePublicSessionId + SetCachedSessionLock.
        const uint64_t pubId = pool.EncodePublicSessionId(t0.workerIndex, s0LocalId);
        Expect(pool.SetCachedSessionLock(pubId, true), "SetCachedSessionLock(true) must find cached session");

        // Fill capacity on t0.workerIndex with an unlocked session, then insert a third session:
        // tiered LRU must evict the unlocked session and preserve the locked session!
        auto sUnlocked = t0.model->CreateSession();
        pool.KeepSession(t0.workerIndex, CachedSession{sUnlocked, {90, 91}, {}, false, 0, {}});
        auto sNew = t0.model->CreateSession();
        pool.KeepSession(t0.workerIndex, CachedSession{sNew, {92, 93}, {}, false, 0, {}});

        // Verify locked session still exists by unlocking it (returns true only if still cached).
        Expect(pool.SetCachedSessionLock(pubId, false), "Locked cached session must survive LRU eviction");

        // Exhaust all 4 slots across both workers and verify allWorkersBusy.
        std::vector<size_t> held;
        for (int i = 0; i < 4; ++i) {
            auto r = pool.AcquireWorkerSession({100 + i}, {}, false, false, {}, std::nullopt, false);
            Expect(r.slotAcquired, "Should acquire all 4 DP slots");
            held.push_back(r.workerIndex);
        }
        auto busy = pool.AcquireWorkerSession({200}, {}, false, false, {}, std::nullopt, false);
        Expect(!busy.slotAcquired && busy.allWorkersBusy && !busy.noHealthyWorkers,
               "AcquireWorkerSession must report allWorkersBusy when all slots are active");
        for (size_t idx : held) pool.ReleaseWorkerSlot(idx);

        pool.ShutdownAllWorkers(std::chrono::seconds(2));
    }

    // 2. PD role filtering + PD metrics + async PdRelease queue.
    {
        WorkerPool pool(/*reuseSessions=*/true, /*pdMode=*/true);
        std::vector<LlmWorkerInstance> workers;
        workers.push_back(MakeMockWorker(0, WorkerRole::Prefill, 1, "00000000000000000000000000000010"));
        workers.push_back(MakeMockWorker(1, WorkerRole::Decode, 1, "00000000000000000000000000000020"));
        pool.SetWorkers(std::move(workers), 2048);

        Expect(pool.HasHealthyWorkersWithRole(WorkerRole::Prefill), "PD pool must report healthy Prefill worker");
        Expect(pool.HasHealthyWorkersWithRole(WorkerRole::Decode), "PD pool must report healthy Decode worker");

        auto pSlot = pool.AcquireWorkerSession({1, 2, 3}, {}, false, false, {}, WorkerRole::Prefill, false);
        Expect(pSlot.slotAcquired && pSlot.workerIndex == 0, "Prefill role must route to worker 0");
        auto dSlot = pool.AcquireWorkerSession({1, 2, 3}, {}, false, false, {}, WorkerRole::Decode, false);
        Expect(dSlot.slotAcquired && dSlot.workerIndex == 1, "Decode role must route to worker 1");
        pool.ReleaseWorkerSlot(pSlot.workerIndex);
        pool.ReleaseWorkerSlot(dSlot.workerIndex);

        pool.RecordPdRouted(4096, 1500);
        pool.RecordPdBypassed();
        pool.RecordPdFallback();
        const auto pdm = pool.SnapshotPdMetrics();
        Expect(pdm.routed == 1 && pdm.bypassed == 1 && pdm.fallback == 1 &&
               pdm.lastTransferBytes == 4096 && pdm.lastTransferUs == 1500,
               "PD metrics counters mismatch");
        const std::string key1 = pool.NextPdTransferKey();
        const std::string key2 = pool.NextPdTransferKey();
        Expect(!key1.empty() && key1 != key2, "NextPdTransferKey must produce unique non-empty keys");

        pool.ShutdownAllWorkers(std::chrono::seconds(2));
    }
}

void TestSseStreamPumpBackpressure() {
    using namespace aila::server;
    using Clock = SseStreamPump::Clock;
    SseStreamPump pump;
    const size_t limit = 1024;
    const auto timeout = std::chrono::milliseconds(500);
    const auto t0 = Clock::now();

    Expect(SseStreamPump::IsDoneFrame("data: [DONE]\n\n"), "IsDoneFrame must recognize SSE DONE sentinel");
    Expect(!SseStreamPump::IsDoneFrame("data: {}\n\n"), "IsDoneFrame must reject normal data frames");

    // Enqueue FIFO frames and verify CanEnqueue high-water boundary.
    const std::string f1 = "data: {\"chunk\":1}\n\n";
    const std::string f2 = "data: {\"chunk\":2}\n\n";
    Expect(pump.CanEnqueue(f1.size(), limit), "CanEnqueue must allow small frame");
    Expect(pump.Enqueue(f1), "First Enqueue must ask caller to schedule Pump");
    Expect(!pump.Enqueue(f2), "Second Enqueue while scheduled must not re-schedule");
    Expect(pump.PendingFrameCount() == 2 && pump.PendingBytes() == f1.size() + f2.size(),
           "Pending frame count/bytes mismatch");
    Expect(!pump.CanEnqueue(limit + 1, limit), "CanEnqueue must reject frame exceeding stream limit");
    Expect(!pump.CanEnqueue(SIZE_MAX, limit), "CanEnqueue must reject SIZE_MAX without unsigned wrap-around");
    Expect(SseStreamPump::ChunkedFrameBytes(SIZE_MAX) == SIZE_MAX,
           "ChunkedFrameBytes must saturate instead of wrapping on SIZE_MAX");

    // Fail-closed transport limit check (SIZE_MAX and pending > limit).
    {
        const auto sMax = pump.NextStep(SIZE_MAX, limit, timeout, t0);
        Expect(sMax.action == SseStreamPump::Action::TransportLimitExceeded,
               "SIZE_MAX socket pending must fail closed with TransportLimitExceeded");
        const auto sOver = pump.NextStep(limit + 1, limit, timeout, t0);
        Expect(sOver.action == SseStreamPump::Action::TransportLimitExceeded,
               "socketPendingBytes > limit must return TransportLimitExceeded");
    }

    // Stalled -> SlowClientTimeout transition when socket buffer cannot fit next chunked frame.
    {
        const size_t almostFull = limit - 2;
        const auto s1 = pump.NextStep(almostFull, limit, timeout, t0);
        Expect(s1.action == SseStreamPump::Action::Stalled && pump.IsStalled(),
               "Insufficient socket headroom must enter Stalled state");
        const auto s2 = pump.NextStep(almostFull, limit, timeout, t0 + std::chrono::milliseconds(600));
        Expect(s2.action == SseStreamPump::Action::SlowClientTimeout,
               "Stalled beyond timeout must return SlowClientTimeout");
    }

    // Recovery when socket drains: pops f1 and f2 in FIFO order, clears stalled state.
    {
        const auto p1 = pump.NextStep(0, limit, timeout, t0 + std::chrono::milliseconds(610));
        Expect(p1.action == SseStreamPump::Action::SendFrame && p1.frame == f1 && !pump.IsStalled(),
               "First NextStep after drain must emit f1 and clear stalled state");
        const auto p2 = pump.NextStep(0, limit, timeout, t0 + std::chrono::milliseconds(620));
        Expect(p2.action == SseStreamPump::Action::SendFrame && p2.frame == f2,
               "Second NextStep must emit f2 in FIFO order");
        Expect(pump.Empty() && pump.PendingBytes() == 0, "Pump must be empty after draining all frames");
    }

    // RequestEnd -> BeginDrain -> Idle.
    {
        pump.ClearPumpScheduled();
        Expect(pump.RequestEnd(), "RequestEnd when not scheduled must request Pump");
        const auto drain = pump.NextStep(0, limit, timeout, t0 + std::chrono::milliseconds(630));
        Expect(drain.action == SseStreamPump::Action::BeginDrain,
               "NextStep after RequestEnd on empty queue must return BeginDrain");
        pump.MarkDrainStarted();
        const auto idle = pump.NextStep(0, limit, timeout, t0 + std::chrono::milliseconds(640));
        Expect(idle.action == SseStreamPump::Action::Idle,
               "NextStep after MarkDrainStarted must return Idle");
    }

    // Single frame larger than streamBufferLimit must fail immediately with TransportLimitExceeded
    // when socketPendingBytes == 0 instead of stalling for stallTimeout.
    {
        SseStreamPump tinyPump;
        tinyPump.Enqueue(std::string(64, 'x'));
        const auto tooBig = tinyPump.NextStep(0, 32, timeout, t0);
        Expect(tooBig.action == SseStreamPump::Action::TransportLimitExceeded,
               "Oversized frame on empty socket must return TransportLimitExceeded immediately");
    }
}

void TestEnvironmentDeltaHelpers() {
    using namespace aila::server::detail;
    using aila::runtime::EnvironmentDelta;

    const char* prevSel = std::getenv("ONEAPI_DEVICE_SELECTOR");
    const std::string savedSel = prevSel ? std::string(prevSel) : std::string();

    std::vector<EnvironmentDelta> deltas;
    AppendDeviceSelectorDelta(deltas, "level_zero:1");
    Expect(deltas.size() == 1 && deltas[0].value.has_value() &&
           deltas[0].name == "ONEAPI_DEVICE_SELECTOR" && *deltas[0].value == "level_zero:1",
           "AppendDeviceSelectorDelta must emit Set(ONEAPI_DEVICE_SELECTOR)");

    deltas.clear();
    AppendDFlash2ScrubDeltas(deltas);
    Expect(deltas.size() == 3, "AppendDFlash2ScrubDeltas must emit 3 unset deltas");
    for (const auto& d : deltas) {
        Expect(!d.value.has_value(), "DFlash2 scrub deltas must all be Unset");
    }

    deltas.clear();
    AppendPdPrefillDeltas(deltas, /*syncDraft=*/true);
    Expect(deltas.size() == 1 && deltas[0].value.has_value() &&
           deltas[0].name == "AILA_DFLASH2_GPU_CODEBOOKS" && *deltas[0].value == "0",
           "AppendPdPrefillDeltas(true) must force codebooks to host RAM");

    deltas.clear();
    AppendPdPrefillDeltas(deltas, /*syncDraft=*/false);
    Expect(deltas.size() == 5, "AppendPdPrefillDeltas(false) must scrub DFlash2 + disable MTP");

    // Verify parent process environment was never mutated.
    const char* afterSel = std::getenv("ONEAPI_DEVICE_SELECTOR");
    Expect((prevSel == nullptr) == (afterSel == nullptr) &&
           (!afterSel || savedSel == std::string(afterSel)),
           "EnvironmentDelta helpers must not mutate parent process environment");
}

void TestVoxCpm2BackendAndHttpParsing() {
    using namespace aila::server;
    aila::test::ScopedTempDir tempDirGuard("aila_voxcpm2_server_test");
    const auto& tempDir = tempDirGuard.path();
    const auto voxDir = tempDir / "my_custom_tts_dir";
    std::filesystem::create_directories(voxDir);
    const auto fakeWorker = tempDir / "AilaWorker.exe";
    const auto emptyCfg = tempDir / "empty.json";
    {
        std::ofstream(voxDir / "config.json") << R"({"architecture":"voxcpm2","hidden_size":2048})";
        std::ofstream(fakeWorker) << "stub";
        std::ofstream(emptyCfg) << "{}";
    }
    std::string detail;
    const auto inferred = InferServerBackendFromModelDir(voxDir, &detail);
    Expect(inferred.has_value() && *inferred == "voxcpm2",
           "InferServerBackendFromModelDir must detect voxcpm2 regardless of directory name");

    {
        ServerOptions opts;
        const auto parsed = ParseServerCliArgs(std::vector<std::string>{
            "--worker", fakeWorker.u8string(),
            "--tts-model", voxDir.u8string(),
            "--config", emptyCfg.u8string(),
        }, opts);
        ResolveServerStartupOptions(parsed, opts);
        Expect(opts.backend == "voxcpm2", "--tts-model pointing to VoxCPM2 must resolve backend=voxcpm2");
    }
    {
        ServerOptions opts;
        const auto parsed = ParseServerCliArgs(std::vector<std::string>{
            "--worker", fakeWorker.u8string(),
            "--model", voxDir.u8string(),
            "--config", emptyCfg.u8string(),
        }, opts);
        ResolveServerStartupOptions(parsed, opts);
        Expect(opts.backend == "voxcpm2", "--model pointing to VoxCPM2 with --backend auto must resolve voxcpm2");
        Expect(opts.ttsModelDirectory == voxDir, "Single-modality VoxCPM2 --model must map to ttsModelDirectory");
    }

    // ParseTtsHttpRequest VoxCPM2 + seed fields
    {
        auto req = drogon::HttpRequest::newHttpRequest();
        req->setMethod(drogon::Post);
        req->addHeader("Content-Type", "application/json");
        req->setBody(R"({"input":"Hello VoxCPM2","seed":42,"inference_timesteps":12,"cfg_value":2.5,"max_patches":300})");
        const auto parsed = aila::server::detail::ParseTtsHttpRequest(req);
        Expect(parsed.useFixedSeed && parsed.samplingSeed == 42, "seed=42 must parse");
        Expect(parsed.inferenceTimesteps.has_value() && *parsed.inferenceTimesteps == 12, "inference_timesteps=12 must parse");
        Expect(parsed.cfgValue.has_value() && std::abs(*parsed.cfgValue - 2.5) < 1e-6, "cfg_value=2.5 must parse");
        Expect(parsed.maxPatches.has_value() && *parsed.maxPatches == 300, "max_patches=300 must parse");
    }
    {
        auto badReq = drogon::HttpRequest::newHttpRequest();
        badReq->setMethod(drogon::Post);
        badReq->addHeader("Content-Type", "application/json");
        badReq->setBody(R"({"input":"Bad","inference_timesteps":101})");
        ExpectThrows([&] { (void)aila::server::detail::ParseTtsHttpRequest(badReq); }, "inference_timesteps > 100 must throw");
    }
    {
        auto badCfg = drogon::HttpRequest::newHttpRequest();
        badCfg->setMethod(drogon::Post);
        badCfg->addHeader("Content-Type", "application/json");
        badCfg->setBody(R"({"input":"Bad","cfg_value":0})");
        ExpectThrows([&] { (void)aila::server::detail::ParseTtsHttpRequest(badCfg); }, "cfg_value <= 0 must throw");
    }
}

void TestMuseGlimmerAndMistralLarge5Inference() {
    using namespace aila::server;
    aila::test::ScopedTempDir tempDirGuard("aila_mlx_backends_server_test");
    const auto& tempDir = tempDirGuard.path();
    const auto mgDir = tempDir / "mg_model";
    const auto ml5Dir = tempDir / "ml5_model";
    std::filesystem::create_directories(mgDir);
    std::filesystem::create_directories(ml5Dir);
    {
        std::ofstream(mgDir / "config.json") << R"({
            "model_type": "muse_glimmer",
            "architectures": ["MuseGlimmerForConditionalGeneration"],
            "text_config": {"model_type":"muse_glimmer_text","hidden_size":4096,"num_hidden_layers":2,"num_attention_heads":32,"num_key_value_heads":8,"head_dim":128,"vocab_size":200064,"max_position_embeddings":131072},
            "quantization": {"group_size": 64, "bits": 4}
        })";
        std::ofstream(ml5Dir / "config.json") << R"({
            "model_type": "mistral_large5",
            "architectures": ["MistralLarge5ForConditionalGeneration"],
            "text_config": {"model_type":"mistral_large5_text","hidden_size":4096,"num_hidden_layers":2,"num_attention_heads":32,"num_key_value_heads":8,"head_dim":128,"vocab_size":262144,"max_position_embeddings":262144},
            "quantization": {"mode": "mxfp4", "bits": 4, "group_size": 32}
        })";
    }
    std::string detail;
    const auto mgBackend = InferServerBackendFromModelDir(mgDir, &detail);
    Expect(mgBackend.has_value() && *mgBackend == "muse_glimmer_mlx4",
           "InferServerBackendFromModelDir must detect muse_glimmer_mlx4 (got: " + detail + ")");
    const auto ml5Backend = InferServerBackendFromModelDir(ml5Dir, &detail);
    Expect(ml5Backend.has_value() && *ml5Backend == "mistral_large5_mxfp4",
           "InferServerBackendFromModelDir must detect mistral_large5_mxfp4 (got: " + detail + ")");
    Expect(IsValidBackend("muse_glimmer_mlx4") && IsValidBackend("mistral_large5_mxfp4"),
           "IsValidBackend must accept muse_glimmer_mlx4 and mistral_large5_mxfp4");
    Expect(IsAllowedConfigEnvKey("AILA_MG_VRAM_RESERVE_MB") && IsAllowedConfigEnvKey("AILA_ML5_PREFILL_CHUNK"),
           "EnvCatalog must allow AILA_MG_* and AILA_ML5_* keys");
}

void TestDory2ModelSpecBackendCatalogAndEnv() {
    using namespace aila::server;
    using namespace aila::runtime;

    aila::test::ScopedTempDir tempDirGuard("aila_dory2_server_test");
    const auto& tempDir = tempDirGuard.path();
    const auto bf16Dir = tempDir / "dory2_bf16";
    const auto mlxDir = tempDir / "dory2_mlx";
    const auto badQuantDir = tempDir / "dory2_bad_quant";
    const auto badGroupDir = tempDir / "dory2_bad_group";
    std::filesystem::create_directories(bf16Dir);
    std::filesystem::create_directories(mlxDir);
    std::filesystem::create_directories(badQuantDir);
    std::filesystem::create_directories(badGroupDir);

    // 1. parse_dory2 via load_from_dir with layer_types (BF16).
    {
        std::ofstream(bf16Dir / "config.json") << R"({
            "model_type": "dory2",
            "architectures": ["Dory2ForCausalLM"],
            "hidden_size": 3072,
            "intermediate_size": 12288,
            "head_dim": 128,
            "num_hidden_layers": 6,
            "num_attention_heads": 24,
            "num_key_value_heads": 8,
            "rms_norm_eps": 1e-5,
            "vocab_size": 131072,
            "tie_word_embeddings": true,
            "max_position_embeddings": 65536,
            "linear_num_value_heads": 96,
            "linear_value_head_dim": 32,
            "linear_num_key_heads": 8,
            "linear_key_head_dim": 64,
            "linear_conv_kernel_dim": 4,
            "linear_num_householder": 3,
            "n_input_layers": 2,
            "n_recurrent_layers": 2,
            "n_output_layers": 2,
            "n_recurrent_loops": 4,
            "loop_conditioning_hidden_size": 256,
            "loop_conditioning_max_loops": 4,
            "loop_adapter_rank": 128,
            "loop_input_mixing": false,
            "recurrent_kv_cache_mode": "last_loop",
            "bos_token_id": 1,
            "eos_token_id": 11,
            "layer_types": ["linear_attention", "full_attention", "mlp", "linear_attention", "full_attention", "unknown_block"]
        })";
    }
    {
        ModelSpec spec;
        std::string err;
        Expect(aila::modelspec::load_from_dir(bf16Dir.string(), spec, &err),
               "load_from_dir must parse Dory2 BF16 config.json (err: " + err + ")");
        Expect(spec.family == ModelFamily::Dory2 && spec.model_type == "dory2",
               "Dory2 config must resolve to ModelFamily::Dory2");
        Expect(!spec.is_quantized(), "Unquantized Dory2 config must report !is_quantized()");
        const auto& cfg = spec.dory2;
        Expect(cfg.hidden_size == 3072 && cfg.intermediate_size == 12288 && cfg.head_dim == 128 &&
               cfg.num_hidden_layers == 6 && cfg.num_attention_heads == 24 && cfg.num_key_value_heads == 8 &&
               cfg.vocab_size == 131072 && cfg.tie_word_embeddings && cfg.max_position_embeddings == 65536,
               "Dory2 core geometry fields mismatch");
        Expect(cfg.linear_num_value_heads == 96 && cfg.linear_value_head_dim == 32 &&
               cfg.linear_num_key_heads == 8 && cfg.linear_key_head_dim == 64 &&
               cfg.linear_conv_kernel_dim == 4 && cfg.linear_num_householder == 3,
               "Dory2 linear-attention fields mismatch");
        Expect(cfg.n_input_layers == 2 && cfg.n_recurrent_layers == 2 && cfg.n_output_layers == 2 &&
               cfg.n_recurrent_loops == 4 && cfg.loop_conditioning_hidden_size == 256 &&
               cfg.loop_conditioning_max_loops == 4 && cfg.loop_adapter_rank == 128 &&
               !cfg.loop_input_mixing && cfg.recurrent_kv_cache_mode == "last_loop" &&
               cfg.bos_token_id == 1 && cfg.eos_token_id == 11,
               "Dory2 recurrent loop fields mismatch");
        Expect(cfg.layer_pattern == "M*-M*?",
               "Dory2 layer_types mapping mismatch: got '" + cfg.layer_pattern + "'");
    }

    // 2. parse_dory2 via load_from_dir with block_types fallback (MLX affine group_size=64).
    {
        std::ofstream(mlxDir / "config.json") << R"({
            "model_type": "dory2",
            "architectures": ["Dory2ForCausalLM"],
            "hidden_size": 3072,
            "num_hidden_layers": 4,
            "block_types": ["mlp", "linear_attention", "full_attention", "mlp"],
            "quantization": {"group_size": 64, "bits": 4}
        })";
        ModelSpec spec;
        std::string err;
        Expect(aila::modelspec::load_from_dir(mlxDir.string(), spec, &err),
               "load_from_dir must parse Dory2 MLX config.json (err: " + err + ")");
        Expect(spec.family == ModelFamily::Dory2 && spec.is_mlx_affine() &&
               spec.quantization.bits == 4 && spec.quantization.group_size == 64,
               "Dory2 MLX affine quantization fields mismatch");
        Expect(spec.dory2.layer_pattern == "-M*-",
               "Dory2 block_types mapping mismatch: got '" + spec.dory2.layer_pattern + "'");
    }

    // 3. InferServerBackendFromModelDir for dory2_bf16, dory2_mlx, and invalid quantizations.
    {
        std::ofstream(badQuantDir / "config.json") << R"({
            "model_type": "dory2",
            "quantization_config": {"quant_method": "bitsandbytes", "bnb_4bit_quant_type": "nf4", "bnb_4bit_compute_dtype": "float16", "load_in_4bit": true}
        })";
        std::ofstream(badGroupDir / "config.json") << R"({
            "model_type": "dory2",
            "quantization": {"group_size": 32, "bits": 4}
        })";

        std::string detail;
        const auto bf16Backend = InferServerBackendFromModelDir(bf16Dir, &detail);
        Expect(bf16Backend.has_value() && *bf16Backend == "dory2_bf16",
               "InferServerBackendFromModelDir must detect dory2_bf16 (got: " + detail + ")");

        const auto mlxBackend = InferServerBackendFromModelDir(mlxDir, &detail);
        Expect(mlxBackend.has_value() && *mlxBackend == "dory2_mlx",
               "InferServerBackendFromModelDir must detect dory2_mlx (got: " + detail + ")");

        detail.clear();
        const auto nf4Backend = InferServerBackendFromModelDir(badQuantDir, &detail);
        Expect(!nf4Backend.has_value() && detail.find("bitsandbytes") != std::string::npos,
               "InferServerBackendFromModelDir must reject Dory2 NF4 quantization (got: " + detail + ")");

        detail.clear();
        const auto badGsBackend = InferServerBackendFromModelDir(badGroupDir, &detail);
        Expect(!badGsBackend.has_value() && detail.find("group_size=64") != std::string::npos,
               "InferServerBackendFromModelDir must reject Dory2 MLX group_size!=64");
    }

    // 4. BackendCatalog descriptors & BuildApiConfigPayload JSON exposure for dory2_bf16 and dory2_mlx.
    {
        Expect(IsValidBackend(std::string(kBackendDory2Bf16)) && IsValidBackend(std::string(kBackendDory2Mlx)),
               "IsValidBackend must accept dory2_bf16 and dory2_mlx");
        for (const std::string_view id : {kBackendDory2Bf16, kBackendDory2Mlx}) {
            const auto* desc = FindBackend(id);
            Expect(desc != nullptr, "BackendCatalog missing " + std::string(id));
            Expect(desc->modality == BackendModality::Llm &&
                   desc->family == ModelFamily::Dory2 &&
                   desc->modalityName == "llm" &&
                   desc->fallbackModelId == "dory2" &&
                   desc->defaultPrefillChunkSize == 128 &&
                   desc->prefillChunkEnvVar == "AILA_DORY2_PREFILL_CHUNK" &&
                   !desc->supportsInt8Kv && !desc->supportsTwoChatCache && !desc->isMoe &&
                   !desc->supportsContinuousBatching && !desc->supportsDp && !desc->supportsPd &&
                   desc->usesWorkerV2Load,
                   "BackendCatalog descriptor mismatch for " + std::string(id));
        }

        PersistentServerConfig cfg;
        const Json::Value payload = BuildApiConfigPayload(
            "aila-server.json", false, false, cfg, cfg, 4095, 4096);
        bool sawBf16 = false;
        bool sawMlx = false;
        for (const auto& entry : payload["backend_catalog"]) {
            const std::string id = entry["id"].asString();
            if (id == kBackendDory2Bf16) {
                sawBf16 = true;
                Expect(entry["modality"].asString() == "llm" &&
                       !entry["supports_continuous_batching"].asBool() &&
                       !entry["is_moe"].asBool(),
                       "dory2_bf16 JSON backend_catalog entry mismatch");
            } else if (id == kBackendDory2Mlx) {
                sawMlx = true;
                Expect(entry["modality"].asString() == "llm" &&
                       !entry["supports_continuous_batching"].asBool() &&
                       !entry["is_moe"].asBool(),
                       "dory2_mlx JSON backend_catalog entry mismatch");
            }
        }
        Expect(sawBf16 && sawMlx, "BuildApiConfigPayload must expose dory2_bf16 and dory2_mlx");
    }

    // 5. EnvCatalog AILA_DORY2_* keys and exact Experimental / Test tier classification.
    {
        const std::vector<std::pair<std::string, std::string>> expectedTiers = {
            {"AILA_DORY2_LOOPS", "experimental"},
            {"AILA_DORY2_KV_CACHE", "experimental"},
            {"AILA_DORY2_PREFILL_CHUNK", "experimental"},
            {"AILA_DORY2_L0_GRAPH", "experimental"},
            {"AILA_DORY2_DISABLE_FUSE", "test"},
            {"AILA_DORY2_CHECK_FUSE", "test"},
        };
        const auto catalogJson = EnvCatalogToJson();
        std::map<std::string, std::string> actualTiers;
        for (const auto& item : catalogJson) {
            const std::string key = item["key"].asString();
            if (key.rfind("AILA_DORY2_", 0) == 0) {
                actualTiers[key] = item["tier"].asString();
            }
        }
        Expect(actualTiers.size() == expectedTiers.size(),
               "Unexpected number of AILA_DORY2_* keys in EnvCatalog");
        for (const auto& [key, expectedTier] : expectedTiers) {
            Expect(IsAllowedConfigEnvKey(key), "EnvCatalog must allow " + key);
            const auto it = actualTiers.find(key);
            Expect(it != actualTiers.end() && it->second == expectedTier,
                   "EnvCatalog tier mismatch for " + key + " (expected " + expectedTier + ")");
        }
    }
}

void TestBackendCatalogAndApiConfigPayload() {
    using namespace aila::server;
    using namespace aila::runtime;

    const auto& catalog = GetBackendCatalog();
    Expect(catalog.size() >= 13, "BackendCatalog must contain all concrete backends");

    const auto* vox = FindBackend("voxcpm2");
    Expect(vox != nullptr, "BackendCatalog must contain voxcpm2");
    Expect(vox->modality == BackendModality::Tts && vox->family == ModelFamily::VoxCPM2,
           "voxcpm2 descriptor modality/family mismatch");
    Expect(!vox->supportsContinuousBatching && !vox->supportsInt8Kv && !vox->isMoe,
           "voxcpm2 capability flags mismatch");

    const auto* q4e = FindBackend("qwen4exp_nf4");
    Expect(q4e != nullptr && q4e->supportsInt8Kv && q4e->supportsTwoChatCache && q4e->isMoe &&
           q4e->supportsContinuousBatching && q4e->defaultPrefillChunkSize == 8192,
           "qwen4exp_nf4 descriptor mismatch");

    const auto* mg = FindBackend("muse_glimmer_mlx4");
    Expect(mg != nullptr && mg->supportsContinuousBatching && !mg->isMoe,
           "muse_glimmer_mlx4 descriptor mismatch");

    const auto* q3 = FindBackend("qwen3_nf4");
    Expect(q3 != nullptr && q3->supportsContinuousBatching && !q3->supportsInt8Kv && !q3->isMoe &&
           q3->defaultPrefillChunkSize == 512,
           "qwen3_nf4 descriptor mismatch");

    // Verify BuildApiConfigPayload exposes backend_catalog including voxcpm2 and all catalog IDs.
    PersistentServerConfig cfg;
    const Json::Value payload = BuildApiConfigPayload(
        "aila-server.json", false, false, cfg, cfg, 4095, 4096);
    Expect(payload.isMember("backend_catalog") && payload["backend_catalog"].isArray(),
           "BuildApiConfigPayload must expose backend_catalog array");
    const auto& jsonCatalog = payload["backend_catalog"];
    Expect(jsonCatalog.size() == catalog.size(), "backend_catalog size must match GetBackendCatalog()");

    bool sawVoxCpm2 = false;
    bool sawQwen4Exp = false;
    for (const auto& entry : jsonCatalog) {
        Expect(entry.isObject() && entry["id"].isString() && entry["label"].isString() &&
               entry["modality"].isString() && entry["supports_continuous_batching"].isBool(),
               "backend_catalog entry missing required metadata fields");
        const std::string id = entry["id"].asString();
        if (id == "voxcpm2") {
            sawVoxCpm2 = true;
            Expect(entry["modality"].asString() == "tts", "voxcpm2 JSON modality must be tts");
        }
        if (id == "qwen4exp_nf4") {
            sawQwen4Exp = true;
            Expect(entry["supports_int8_kv"].asBool() && entry["is_moe"].asBool() &&
                   entry["supports_continuous_batching"].asBool(),
                   "qwen4exp_nf4 JSON capabilities mismatch");
        }
        if (id == "muse_glimmer_mlx4") {
            Expect(entry["supports_continuous_batching"].asBool(),
                   "muse_glimmer_mlx4 JSON capabilities mismatch");
        }
    }
    Expect(sawVoxCpm2 && sawQwen4Exp, "backend_catalog must contain voxcpm2 and qwen4exp_nf4");

    // Verify ParseStrictConfigJson preserves stackLimit=32 rejection on deeply nested config payloads.
    std::string deepOpen, deepClose;
    for (int i = 0; i < 40; ++i) {
        deepOpen += "{\"a\":";
        deepClose += "}";
    }
    const std::string deepJson = deepOpen + "1" + deepClose;
    bool rejectedDeep = false;
    try {
        (void)ParseStrictConfigJson(deepJson);
    } catch (const ApiError& e) {
        rejectedDeep = (e.httpStatus == 400 && e.code == "invalid_json");
    }
    Expect(rejectedDeep, "ParseStrictConfigJson must reject nesting beyond stackLimit=32 with 400 invalid_json");
}
} // namespace


void TestGlobalResourceConfigAndTiers() {
    using namespace aila::server;
    const auto catalogJson = EnvCatalogToJson();
    Expect(catalogJson.isArray() && !catalogJson.empty(), "EnvCatalogToJson must be a non-empty array");

    bool sawVramGlobal = false;
    bool sawCpuGlobal = false;
    bool sawPrefillGlobal = false;
    bool sawVramLegacyAlias = false;
    for (const auto& item : catalogJson) {
        Expect(item.isMember("tier") && item["tier"].isString(), "Every EnvCatalog item must include tier");
        const std::string tier = item["tier"].asString();
        Expect(tier == "standard" || tier == "experimental" || tier == "test",
               "EnvCatalog tier must be standard/experimental/test, got: " + tier);
        const std::string key = item["key"].asString();
        if (key == "AILA_VRAM_RESERVE_MB") {
            sawVramGlobal = (tier == "standard");
        } else if (key == "AILA_CPU_THREADS") {
            sawCpuGlobal = (tier == "standard");
        } else if (key == "AILA_PREFILL_CHUNK") {
            sawPrefillGlobal = (tier == "standard");
        } else if (key == "AILA_ML5_VRAM_RESERVE_MB") {
            sawVramLegacyAlias = (item.isMember("canonical_key") &&
                                  item["canonical_key"].asString() == "AILA_VRAM_RESERVE_MB");
        }
    }
    Expect(sawVramGlobal && sawCpuGlobal && sawPrefillGlobal,
           "Global P1 resource keys must be registered as standard tier in EnvCatalog");
    Expect(sawVramLegacyAlias,
           "Legacy AILA_ML5_VRAM_RESERVE_MB must point canonical_key to AILA_VRAM_RESERVE_MB");
    Expect(IsAllowedConfigEnvKey("AILA_VRAM_RESERVE_MB") &&
           IsAllowedConfigEnvKey("AILA_HOST_RAM_BUDGET_MB") &&
           IsAllowedConfigEnvKey("AILA_CPU_THREADS") &&
           IsAllowedConfigEnvKey("AILA_PREFILL_CHUNK") &&
           IsAllowedConfigEnvKey("AILA_GPU_LAYERS") &&
           IsAllowedConfigEnvKey("AILA_SKIP_VISION") &&
           IsAllowedConfigEnvKey("AILA_KV_QUANT_FORMAT") &&
           IsAllowedConfigEnvKey("AILA_PP_DEVICES"),
           "P1 global resource & multi-GPU keys must be allowed in EnvCatalog");

    // Verify Server CLI global resource flags map cleanly to canonical global env vars.
    {
        ServerOptions opts;
        const auto parsed = ParseServerCliArgs(std::vector<std::string>{
            "--cpu-threads", "6",
            "--vram-reserve-mb", "1600",
            "--host-ram-budget-mb", "24576",
            "--gpu-layers", "28"
        }, opts);
        Expect(parsed.cliEnvOverrides.at("AILA_CPU_THREADS") == "6",
               "--cpu-threads must map to canonical AILA_CPU_THREADS");
        Expect(parsed.cliEnvOverrides.at("AILA_VRAM_RESERVE_MB") == "1600",
               "--vram-reserve-mb must map to AILA_VRAM_RESERVE_MB");
        Expect(parsed.cliEnvOverrides.at("AILA_HOST_RAM_BUDGET_MB") == "24576",
               "--host-ram-budget-mb must map to AILA_HOST_RAM_BUDGET_MB");
        Expect(parsed.cliEnvOverrides.at("AILA_GPU_LAYERS") == "28",
               "--gpu-layers must map to AILA_GPU_LAYERS");
    }

    // Verify CollectNonStandardEnvOverrides ignores Standard keys and reports Experimental/Test keys.
    {
        aila::test::ScopedEnv stdOnly("AILA_VRAM_RESERVE_MB", std::string("1200"));
        aila::test::ScopedEnv expAlias("AILA_ML5_VRAM_RESERVE_MB", std::string("900"));
        aila::test::ScopedEnv testFlag("AILA_PROFILE_Q3_DECODE", std::string("1"));
        const auto notes = CollectNonStandardEnvOverrides({});
        bool foundStd = false, foundExp = false, foundTest = false;
        for (const auto& n : notes) {
            if (n.rfind("AILA_VRAM_RESERVE_MB=", 0) == 0) foundStd = true;
            if (n.find("AILA_ML5_VRAM_RESERVE_MB=900") != std::string::npos &&
                n.find("AILA_VRAM_RESERVE_MB") != std::string::npos) foundExp = true;
            if (n.find("AILA_PROFILE_Q3_DECODE=1") != std::string::npos &&
                n.find("test") != std::string::npos) foundTest = true;
        }
        Expect(!foundStd, "Standard keys must not be flagged as non-standard overrides");
        Expect(foundExp, "Experimental legacy alias must be reported with canonical key hint");
        Expect(foundTest, "Test-tier override must be reported as test");
    }
}


void TestBatch2BServerPerformanceContracts() {
    using namespace aila::server;

    // 1. WorkerPool block prefix hashing parity with ComputeMultimodalPrefixLcp across multi-block prompts.
    {
        std::vector<int32_t> cached(1500);
        for (size_t i = 0; i < cached.size(); ++i) cached[i] = static_cast<int32_t>(i * 7 + 13);
        const std::vector<size_t> divergePoints = {0, 1, 255, 256, 257, 512, 777, 1024, 1499, 1500};
        WorkerPool pool(true, true);
        std::vector<LlmWorkerInstance> workers;
        workers.push_back(MakeMockWorker(0, WorkerRole::Decode, 2, "00000000000000000000000000000011"));
        workers.push_back(MakeMockWorker(1, WorkerRole::Prefill, 2, "00000000000000000000000000000012"));
        auto dSess = workers[0].model->CreateSession();
        auto pSess = workers[1].model->CreateSession();
        pool.SetWorkers(std::move(workers), 4096);

        std::vector<int32_t> pSub(cached.begin(), cached.begin() + 600);
        pool.KeepSession(0, CachedSession{dSess, cached, {}, false, 0, {}});
        pool.KeepSession(1, CachedSession{pSess, pSub, {}, false, 0, {}});

        for (const size_t dp : divergePoints) {
            std::vector<int32_t> prompt = cached;
            if (dp < prompt.size()) prompt[dp] ^= 0x55AA;
            prompt.push_back(99999);

            const size_t expectedDecode = ComputeMultimodalPrefixLcp(cached, {}, prompt, {}, prompt.size() - 1);
            const size_t expectedPrefill = ComputeMultimodalPrefixLcp(pSub, {}, prompt, {}, prompt.size() - 1);

            const auto [gotDecode, gotPrefill] = pool.EstimateBestPdPrefixLcps(prompt, {});
            Expect(gotDecode == expectedDecode, "Block-hashed Decode LCP must match exact linear LCP");
            Expect(gotPrefill == expectedPrefill, "Block-hashed Prefill LCP must match exact linear LCP");
            Expect(pool.EstimateBestPrefixLcp(WorkerRole::Decode, prompt, {}) == expectedDecode,
                   "EstimateBestPrefixLcp(Decode) must match exact linear LCP");
        }
        pool.ShutdownAllWorkers(std::chrono::seconds(2));
    }

    // 2. WorkerPool WaitForSlotChange wakes immediately on ReleaseWorkerSlot.
    {
        WorkerPool pool(true, false);
        std::vector<LlmWorkerInstance> workers(1);
        workers[0].role = WorkerRole::Unified;
        workers[0].maxSessions = 1;
        workers[0].sessionCapacity = 1;
        workers[0].activeSlots = 1;
        pool.SetWorkers(std::move(workers), 4096);

        const uint64_t seq = pool.SlotChangeSeq();
        std::thread releaser([&] {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            pool.ReleaseWorkerSlot(0);
        });
        const auto start = std::chrono::steady_clock::now();
        const bool woke = pool.WaitForSlotChange(seq, start + std::chrono::milliseconds(500));
        const auto elapsedMs = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - start).count();
        releaser.join();
        Expect(woke, "WaitForSlotChange must wake when ReleaseWorkerSlot frees a slot");
        Expect(elapsedMs < 200, "WaitForSlotChange must wake promptly rather than waiting for timeout");
    }

    // 3. SseStreamPump::DrainBatch drains multiple frames under one lock and preserves stall/drain semantics.
    {
        SseStreamPump pump;
        const auto now = SseStreamPump::Clock::now();
        pump.Enqueue("data: 1\n\n");
        pump.Enqueue("data: 2\n\n");
        pump.Enqueue("data: 3\n\n");
        pump.RequestEnd();

        std::vector<std::string> batch;
        size_t maxHandoff = 0;
        const auto action = pump.DrainBatch(0, 4096, std::chrono::milliseconds(100), now, batch, maxHandoff, 32);
        Expect(action == SseStreamPump::Action::BeginDrain, "DrainBatch must finish with BeginDrain when all frames fit");
        Expect(batch.size() == 3, "DrainBatch must drain all 3 queued frames");
        Expect(batch[0] == "data: 1\n\n" && batch[2] == "data: 3\n\n", "DrainBatch must preserve FIFO frame order");
        Expect(maxHandoff == 9, "DrainBatch must report peak frame bytes");

        // Tight limit: first frame fits, second must stall on subsequent call.
        SseStreamPump tight;
        tight.Enqueue("data: 1234567890\n\n");
        tight.Enqueue("data: abcdefghij\n\n");
        const size_t oneFrameLimit = SseStreamPump::ChunkedFrameBytes(18) + SseStreamPump::kClosingChunkBytes;
        const auto a1 = tight.DrainBatch(0, oneFrameLimit, std::chrono::milliseconds(50), now, batch, maxHandoff, 32);
        Expect(a1 == SseStreamPump::Action::SendFrame && batch.size() == 1,
               "DrainBatch must return SendFrame after draining the frame that fits");
        const auto a2 = tight.DrainBatch(oneFrameLimit - 2, oneFrameLimit, std::chrono::milliseconds(50), now, batch, maxHandoff, 32);
        Expect(a2 == SseStreamPump::Action::Stalled && batch.empty(),
               "DrainBatch must report Stalled when socket buffer has no room for next frame");
    }

    // 4. ServerJson single-pass strict checks (BOM, escaped dup key, depth limit, compact size estimate, escaping).
    {
        StrictJsonParseOptions opts;
        opts.maxBytes = 4096;
        opts.stackLimit = 4;

        const auto ok = ParseStrictJsonObject(R"({"a":1,"b":"hi\n\"world\"","c":[true,null,2.5]})", opts);
        Expect(ok["a"].asInt64() == 1 && ok["b"].asString() == "hi\n\"world\"", "Single-pass parse must preserve values");

        ValidateStrictJsonObject(R"({"x":{"y":[1,2,3]}})", opts);
        Expect(EstimateCompactJsonBytes(ok, 4096) == JsonText(ok).size(),
               "EstimateCompactJsonBytes must match JsonText size on typical objects");

        std::string escaped;
        AppendJsonEscapedString(escaped, std::string_view("a\"b\\c\n\t\x01", 8));
        Expect(escaped == "\"a\\\"b\\\\c\\n\\t\\u0001\"", "AppendJsonEscapedString must match RFC-8259 escaping");

        auto expectReject = [&](std::string_view bad, const char* label) {
            bool threw = false;
            try { (void)ParseStrictJsonObject(bad, opts); } catch (const ApiError&) { threw = true; }
            Expect(threw, label);
            threw = false;
            try { ValidateStrictJsonObject(bad, opts); } catch (const ApiError&) { threw = true; }
            Expect(threw, label);
        };
        expectReject(std::string("\xEF\xBB\xBF{\"a\":1}"), "Must reject UTF-8 BOM");
        expectReject(R"({"a":1,"a":2})", "Must reject duplicate keys");
        expectReject(R"({"a":1,"\u0061":2})", "Must reject duplicate keys after unescaping");
        expectReject(R"({"a":{"b":{"c":{"d":{"e":1}}}}})", "Must reject nesting beyond stackLimit");
        expectReject(R"([1,2,3])", "Must reject non-object root");
    }
}

void TestRestartExitCodeAndWorkerPoolRollback() {
    using namespace aila::server;
    using Clock = std::chrono::steady_clock;

    // 1. ResolveHttpServerExitCode: requested restarts always return 0 for respawn handoff;
    //    non-restart shutdowns preserve truthful exit codes (0 clean, 2 non-graceful, 3 worker fault).
    Expect(detail::ResolveHttpServerExitCode(true, false, false) == 0, "clean non-restart exit must be 0");
    Expect(detail::ResolveHttpServerExitCode(false, false, false) == 2, "unclean non-restart exit must be 2");
    Expect(detail::ResolveHttpServerExitCode(true, true, false) == 3, "worker fault non-restart exit must be 3");
    Expect(detail::ResolveHttpServerExitCode(false, true, false) == 3, "worker fault + unclean non-restart exit must be 3");
    Expect(detail::ResolveHttpServerExitCode(true, false, true) == 0, "clean restart exit must be 0");
    Expect(detail::ResolveHttpServerExitCode(false, false, true) == 0, "restart after drain timeout must return 0");
    Expect(detail::ResolveHttpServerExitCode(true, true, true) == 0, "restart after worker fault must return 0");
    Expect(detail::ResolveHttpServerExitCode(false, true, true) == 0, "restart after degraded fault teardown must return 0");

    // 2. WorkerPool::RollbackWorkerSlot wakes busy-slot waiters without waking ResourceLimit capacity waiters.
    WorkerPool pool(/*reuseSessions=*/true, /*pdMode=*/false);
    std::vector<LlmWorkerInstance> workers;
    workers.push_back(MakeMockWorker(0, WorkerRole::Unified, 1, "00000000000000000000000000000011"));
    pool.SetWorkers(std::move(workers), 1024);

    const uint64_t slotSeq0 = pool.SlotChangeSeq();
    const uint64_t capSeq0 = pool.CapacityReleaseSeq();
    auto acq = pool.AcquireWorkerSession({1, 2, 3});
    Expect(acq.slotAcquired, "AcquireWorkerSession must acquire slot");

    // Rollback failed ResourceLimit acquisition: slotChangeSeq advances, capacityReleaseSeq does NOT.
    pool.RollbackWorkerSlot(acq.workerIndex);
    Expect(pool.SlotChangeSeq() == slotSeq0 + 1, "RollbackWorkerSlot must advance SlotChangeSeq");
    Expect(pool.CapacityReleaseSeq() == capSeq0, "RollbackWorkerSlot must NOT advance CapacityReleaseSeq");

    const auto t0 = Clock::now();
    const bool wokenByRollback = pool.WaitForCapacityRelease(capSeq0, t0 + std::chrono::milliseconds(30));
    const auto elapsedMs = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - t0).count();
    Expect(!wokenByRollback, "WaitForCapacityRelease must time out when only rollback occurred");
    Expect(elapsedMs >= 15, "WaitForCapacityRelease must actually sleep instead of busy-spinning");

    // Genuine ReleaseWorkerSlot advances both sequences and wakes WaitForCapacityRelease immediately.
    auto acq2 = pool.AcquireWorkerSession({4, 5, 6});
    Expect(acq2.slotAcquired, "Second AcquireWorkerSession must succeed after rollback");
    const uint64_t capSeq1 = pool.CapacityReleaseSeq();
    pool.ReleaseWorkerSlot(acq2.workerIndex);
    Expect(pool.CapacityReleaseSeq() == capSeq1 + 1, "ReleaseWorkerSlot must advance CapacityReleaseSeq");
    Expect(pool.WaitForCapacityRelease(capSeq1, Clock::now() + std::chrono::milliseconds(50)),
           "WaitForCapacityRelease must wake immediately after ReleaseWorkerSlot");
}

void TestWebUiStaticAssetHelpers() {
    using namespace aila::server::detail;

    // Accept-Encoding parsing
    Expect(AcceptsGzipEncoding("gzip"), "Single gzip token must match");
    Expect(AcceptsGzipEncoding("deflate, GZIP, br"), "Case-insensitive gzip in list must match");
    Expect(AcceptsGzipEncoding("br;q=1.0, gzip;q=0.8"), "Non-zero q-value must match");
    Expect(!AcceptsGzipEncoding(""), "Empty Accept-Encoding must not match");
    Expect(!AcceptsGzipEncoding("deflate, br"), "Missing gzip must not match");
    Expect(!AcceptsGzipEncoding("gzip;q=0"), "gzip;q=0 must be rejected");
    Expect(!AcceptsGzipEncoding("gzip; q=0.000"), "gzip; q=0.000 must be rejected");
    Expect(!AcceptsGzipEncoding("x-gzip2"), "Partial token name must not match");

    // If-None-Match weak comparison
    constexpr std::string_view kEtag = "\"0123456789abcdef0123456789abcdef\"";
    Expect(IfNoneMatchMatches(kEtag, kEtag), "Exact strong ETag must match");
    Expect(IfNoneMatchMatches("W/\"0123456789abcdef0123456789abcdef\"", kEtag),
           "Weak ETag must match strong ETag");
    Expect(IfNoneMatchMatches("\"other\", \"0123456789abcdef0123456789abcdef\", \"third\"", kEtag),
           "Comma-separated ETag list must match");
    Expect(IfNoneMatchMatches("*", kEtag), "Wildcard If-None-Match must match");
    Expect(!IfNoneMatchMatches("\"different\"", kEtag), "Mismatched ETag must not match");
    Expect(!IfNoneMatchMatches("", kEtag), "Empty If-None-Match must not match");
    Expect(!IfNoneMatchMatches(kEtag, ""), "Empty server ETag must not match");

    // Compression eligibility & Cache-Control policy
    Expect(ShouldGzipWebUiAsset("text/html; charset=utf-8"), "HTML must be compressible");
    Expect(ShouldGzipWebUiAsset("text/css; charset=utf-8"), "CSS must be compressible");
    Expect(ShouldGzipWebUiAsset("application/javascript; charset=utf-8"), "JS must be compressible");
    Expect(!ShouldGzipWebUiAsset("font/woff2"), "font/woff2 must skip gzip");

    Expect(WebUiAssetCacheControl("/", "text/html; charset=utf-8") == "no-cache",
           "Root HTML must use no-cache");
    Expect(WebUiAssetCacheControl("/app.js", "application/javascript; charset=utf-8") == "no-cache",
           "Core JS must use no-cache");
    Expect(WebUiAssetCacheControl("/vendor/katex/katex.min.css", "text/css; charset=utf-8") ==
               "public, max-age=86400, immutable",
           "Vendored KaTeX CSS must be immutable");
    Expect(WebUiAssetCacheControl("/vendor/katex/katex.min.js", "application/javascript; charset=utf-8") ==
               "public, max-age=86400, immutable",
           "Vendored KaTeX JS must be immutable");
    Expect(WebUiAssetCacheControl("/vendor/katex/fonts/KaTeX_Main-Regular.woff2", "font/woff2") ==
               "public, max-age=86400, immutable",
           "Vendored KaTeX woff2 font must be immutable");
}

void TestRequestRunnerImmutableConfigSnapshot() {
    using namespace aila::server;
    const auto uniqueSuffix = std::to_string(
        std::chrono::steady_clock::now().time_since_epoch().count());
    const std::filesystem::path cfgPath =
        std::filesystem::temp_directory_path() / ("aila_config_snapshot_test_" + uniqueSuffix + ".json");
    struct Cleanup {
        std::filesystem::path path;
        ~Cleanup() {
            std::error_code ec;
            std::filesystem::remove(path, ec);
        }
    } cleanup{cfgPath};

    ServerOptions opts;
    opts.modelDirectory = cfgPath.parent_path() / "fake_model_dir";
    opts.backend = "qwen35_nf4";
    opts.kvType = "tq4";
    opts.contextTokens = 4096;
    opts.maxNewTokens = 512;
    opts.defaultTemperature = 0.7f;
    opts.configFile = cfgPath;

    auto runner = std::make_shared<RequestRunner>(opts, 1024);

    // 1. Sequential and concurrent reads share the exact same immutable ConfigSnapshot pointer.
    const auto initialSnap = runner->SnapshotConfig();
    Expect(initialSnap != nullptr, "Initial SnapshotConfig() must be non-null");
    Expect(initialSnap->options.maxNewTokens == 512 && initialSnap->chat.maxNewTokens == 512,
           "Initial ConfigSnapshot must reflect constructor options and chat settings");
    Expect(runner->SnapshotConfig().get() == initialSnap.get(),
           "Repeated SnapshotConfig() calls without mutations must share the same pointer");

    {
        std::atomic<bool> start{false};
        std::atomic<bool> mismatch{false};
        std::vector<std::thread> readers;
        readers.reserve(4);
        for (int t = 0; t < 4; ++t) {
            readers.emplace_back([&] {
                while (!start.load(std::memory_order_acquire)) {}
                for (int i = 0; i < 200; ++i) {
                    const auto snap = runner->SnapshotConfig();
                    if (!snap || snap.get() != initialSnap.get()) {
                        mismatch.store(true, std::memory_order_relaxed);
                        break;
                    }
                }
            });
        }
        start.store(true, std::memory_order_release);
        for (auto& th : readers) th.join();
        Expect(!mismatch.load(std::memory_order_relaxed),
               "Concurrent SnapshotConfig() reads without mutations must share identical pointer");
    }

    // 2. UpdateConfig publishes a replacement snapshot while preserving older in-flight snapshots.
    runner->SetReady(true);
    const Json::Value updatePayload = runner->UpdateConfig(
        R"({"immediate":{"max_new_tokens":256,"default_temperature":0.42}})");
    Expect(updatePayload.isObject(), "UpdateConfig must return a JSON object");

    const auto updatedSnap = runner->SnapshotConfig();
    Expect(updatedSnap != nullptr && updatedSnap.get() != initialSnap.get(),
           "UpdateConfig must publish a new ConfigSnapshot pointer");
    Expect(updatedSnap->options.maxNewTokens == 256 && updatedSnap->chat.maxNewTokens == 256,
           "Updated ConfigSnapshot must reflect new max_new_tokens");
    Expect(std::abs(updatedSnap->chat.defaultTemperature - 0.42f) < 1e-5f,
           "Updated ConfigSnapshot must reflect new default_temperature");
    Expect(initialSnap->options.maxNewTokens == 512 && initialSnap->chat.maxNewTokens == 512 &&
           std::abs(initialSnap->chat.defaultTemperature - 0.7f) < 1e-5f,
           "Previously held ConfigSnapshot must remain immutable after UpdateConfig");
    Expect(runner->SnapshotConfig().get() == updatedSnap.get(),
           "Subsequent SnapshotConfig() reads must share the newly published pointer");

    // 3. Concurrent readers + UpdateConfig writers and post-destruction lifetime safety.
    {
        std::atomic<bool> writerDone{false};
        std::atomic<bool> invalidSnap{false};
        std::vector<std::thread> readers;
        readers.reserve(3);
        for (int t = 0; t < 3; ++t) {
            readers.emplace_back([&] {
                while (!writerDone.load(std::memory_order_acquire)) {
                    const auto snap = runner->SnapshotConfig();
                    if (!snap || snap->options.backend != "qwen35_nf4" ||
                        snap->options.maxNewTokens != snap->chat.maxNewTokens ||
                        snap->options.maxNewTokens < 128 || snap->options.maxNewTokens > 512) {
                        invalidSnap.store(true, std::memory_order_relaxed);
                        break;
                    }
                }
            });
        }
        for (int i = 0; i < 12; ++i) {
            const uint32_t nextTokens = 128u + static_cast<uint32_t>((i % 4) * 64);
            (void)runner->UpdateConfig(
                std::string(R"({"immediate":{"max_new_tokens":)") + std::to_string(nextTokens) + "}}");
        }
        writerDone.store(true, std::memory_order_release);
        for (auto& th : readers) th.join();
        Expect(!invalidSnap.load(std::memory_order_relaxed),
               "Concurrent readers must always observe consistent immutable ConfigSnapshots");
    }

    const auto inFlightSnap = runner->SnapshotConfig();
    const uint32_t capturedTokens = inFlightSnap->options.maxNewTokens;
    runner.reset();
    Expect(inFlightSnap->options.backend == "qwen35_nf4" &&
           inFlightSnap->options.maxNewTokens == capturedTokens &&
           inFlightSnap->chat.maxNewTokens == capturedTokens,
           "In-flight ConfigSnapshot must remain valid after RequestRunner destruction");
}


void TestSessionStateStoreAndPolicies() {
    using namespace aila::server;
    namespace fs = std::filesystem;

    const fs::path tmpDir = fs::temp_directory_path() / "aila_test_state_store_v2";
    std::error_code ec;
    fs::remove_all(tmpDir, ec);

    auto makeValidEnvelope = [](const std::vector<int32_t>& tokens,
                                aila::state::StateTruncationMode mode,
                                const std::vector<uint32_t>& checkpoints,
                                const std::string& payload) {
        std::vector<uint8_t> buf(payload.size() + 4096);
        aila::state::MemoryStateSink sink(buf.data(), buf.size());
        aila::state::StateEnvelopeBuilder::InitParams params;
        params.modelFamilyId = 1;
        params.truncationMode = mode;
        params.contextLength = static_cast<uint32_t>(tokens.size());
        params.numLayers = 2;
        params.checkpointLengths = checkpoints;
        params.baseFingerprint.fill(0x42);
        aila::state::StateEnvelopeBuilder builder(sink, params);
        builder.BeginSection(aila::state::StateSectionKind::MainLayerState, 0);
        builder.WriteSectionBytes(payload.data(), payload.size());
        builder.EndSection();
        const size_t total = builder.Finalize();
        buf.resize(total);
        return std::make_shared<std::vector<uint8_t>>(std::move(buf));
    };

    StateCacheConfig cfg;
    cfg.enabled = true;
    cfg.ramBytes = 256 * 1024;
    cfg.diskBytes = 1024 * 1024;
    cfg.minTokens = 4;
    cfg.diskMinTokens = 8;
    cfg.diskDir = tmpDir;
    cfg.ttlMs = 3600ull * 1000ull;

    SessionStateStore store(cfg);
    const std::string fp = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

    // 1. Store Arbitrary-truncation entry into RAM + async Disk and verify non-destructive read
    std::vector<int32_t> toks1(96);
    for (int i = 0; i < 96; ++i) toks1[i] = 100 + i;
    auto bytes1 = makeValidEnvelope(toks1, aila::state::StateTruncationMode::Arbitrary, {}, std::string(4096, 'A'));

    StateStoreRequest sreq;
    sreq.fingerprint = fp;
    sreq.tokens = toks1;
    sreq.truncationMode = aila::state::StateTruncationMode::Arbitrary;
    sreq.priority = StateEntryPriority::Normal;
    sreq.forcePersistToDisk = true;
    const uint64_t id1 = store.StoreRam(sreq, bytes1);
    Expect(id1 != 0, "StoreRam must return non-zero entry id");
    store.WaitDiskIdle();

    std::vector<int32_t> prompt1 = toks1;
    prompt1.push_back(999);
    prompt1.push_back(1000);
    auto match1 = store.FindBestMatch(fp, prompt1, {}, 1);
    Expect(match1.has_value(), "FindBestMatch must find stored entry");
    Expect(match1->usablePrefix == 96, "Full prefix usable tokens must be 96");
    Expect(!match1->fromDisk && match1->ramBytes != nullptr, "Must hit RAM tier first");

    // Non-destructive: second lookup must still hit!
    auto match1b = store.FindBestMatch(fp, prompt1, {}, 1);
    Expect(match1b.has_value() && match1b->usablePrefix == 96, "FindBestMatch must be non-destructive");

    // Partial prefix match under Arbitrary truncation (first 70 tokens match)
    std::vector<int32_t> promptPartial(toks1.begin(), toks1.begin() + 70);
    promptPartial.push_back(7777);
    auto matchPartial = store.FindBestMatch(fp, promptPartial, {}, 1);
    Expect(matchPartial.has_value() && matchPartial->usablePrefix == 70,
           "Arbitrary truncation must support exact LCP=70");

    // Wrong fingerprint must never match
    auto matchWrongFp = store.FindBestMatch("ffffffffffffffff", prompt1, {}, 1);
    Expect(!matchWrongFp.has_value(), "Mismatched fingerprint must never match");

    // 2. Checkpoints truncation mode (Qwen4Exp / Qwen3.5 Hybrid)
    std::vector<int32_t> toks2(128);
    for (int i = 0; i < 128; ++i) toks2[i] = 500 + i;
    auto bytes2 = makeValidEnvelope(toks2, aila::state::StateTruncationMode::Checkpoints,
                                    {32, 64, 96, 128}, std::string(4096, 'B'));
    StateStoreRequest sreq2;
    sreq2.fingerprint = fp;
    sreq2.tokens = toks2;
    sreq2.truncationMode = aila::state::StateTruncationMode::Checkpoints;
    sreq2.checkpointLengths = {32, 64, 96, 128};
    sreq2.priority = StateEntryPriority::YieldPreserved;
    sreq2.forcePersistToDisk = true;
    const uint64_t id2 = store.StoreRam(sreq2, bytes2);
    Expect(id2 != 0, "Checkpoints entry store must succeed");

    // LCP = 80 should snap down to checkpoint 64!
    std::vector<int32_t> promptCp(toks2.begin(), toks2.begin() + 80);
    promptCp.push_back(9999);
    auto matchCp = store.FindBestMatch(fp, promptCp, {}, 1);
    Expect(matchCp.has_value() && matchCp->usablePrefix == 64,
           "Checkpoints mode must snap usablePrefix down to <= LCP checkpoint (64)");

    // 3. Direct-file adoption (AdoptStagedFile) bypassing diskMinTokens (VRAM yield disk tier)
    std::vector<int32_t> toks3 = {1, 2, 3, 4}; // shorter than diskMinTokens=8
    auto bytes3 = makeValidEnvelope(toks3, aila::state::StateTruncationMode::ExactOnly, {}, std::string(2048, 'C'));
    const fs::path staged = store.AllocateStagingPath();
    {
        std::ofstream ofs(staged, std::ios::binary | std::ios::trunc);
        ofs.write(reinterpret_cast<const char*>(bytes3->data()), static_cast<std::streamsize>(bytes3->size()));
    }
    StateStoreRequest sreq3;
    sreq3.fingerprint = fp;
    sreq3.tokens = toks3;
    sreq3.truncationMode = aila::state::StateTruncationMode::ExactOnly;
    sreq3.priority = StateEntryPriority::YieldPreserved;
    sreq3.forcePersistToDisk = true;
    sreq3.keepInRam = false;
    const uint64_t id3 = store.AdoptStagedFile(sreq3, staged);
    Expect(id3 != 0, "AdoptStagedFile must succeed");

    // ExactOnly requires at least 1 trailing uncached token (prompt.size() - 1 >= cached tokens)
    Expect(!store.FindBestMatch(fp, toks3, {}, 1).has_value(),
           "ExactOnly must require at least 1 uncached token for next-token logits");
    std::vector<int32_t> prompt3 = {1, 2, 3, 4, 5};
    auto match3 = store.FindBestMatch(fp, prompt3, {}, 1);
    Expect(match3.has_value() && match3->fromDisk && match3->usablePrefix == 4,
           "Adopted file must hit Disk tier with exact match");
    auto loaded3 = store.LoadVerifiedBytes(*match3);
    Expect(loaded3 != nullptr && loaded3->size() == bytes3->size(),
           "LoadVerifiedBytes must verify and return adopted file bytes");

    // 4. Disk corruption detection (evict RAM copy first so LoadVerifiedBytes reads from disk)
    (void)store.Clear(StateClearScope::Ram, true);
    auto match3Disk = store.FindBestMatch(fp, prompt3, {}, 1);
    Expect(match3Disk.has_value() && match3Disk->fromDisk && !match3Disk->diskStatePath.empty(),
           "Disk entry must still be found after clearing RAM");
    {
        std::fstream fsCorrupt(match3Disk->diskStatePath, std::ios::binary | std::ios::in | std::ios::out);
        Expect(fsCorrupt.is_open(), "Disk state file must exist");
        fsCorrupt.seekp(-16, std::ios::end);
        const char bad = 0x5A;
        fsCorrupt.write(&bad, 1);
    }
    auto loadedBad = store.LoadVerifiedBytes(*match3Disk);
    Expect(loadedBad == nullptr, "Corrupted disk file must be rejected by checksum verification");
    Expect(store.Stats().checksumFailures >= 1, "checksumFailures counter must increment");

    // 5. Pinning, YieldPreserved protection, listing, Clear(includePinned=false/true)
    Expect(store.SetPinned(id1, true), "SetPinned(id1, true) must succeed");
    Expect(store.ListEntries().size() >= 2, "ListEntries must report remaining entries");
    // Both id1 (pinned) and id2 (YieldPreserved) are protected against non-forced Clear
    Expect(store.Clear(StateClearScope::All, false).evictedCount == 0,
           "Pinned and YieldPreserved entries must both survive Clear(All, false)");
    Expect(store.ClearYieldPreservedFlag() >= 1,
           "ClearYieldPreservedFlag must downgrade YieldPreserved entries");
    const auto clearedNonPinned = store.Clear(StateClearScope::All, false);
    Expect(clearedNonPinned.evictedCount >= 1, "Clear(All, false) must remove non-pinned entries");
    Expect(store.ListEntries().size() == 1, "Pinned entry must survive Clear(All, false)");
    const auto clearedPinned = store.Clear(StateClearScope::All, true);
    Expect(clearedPinned.evictedCount == 1 && store.ListEntries().empty(),
           "Clear(All, true) must remove pinned entries");

    // 6. Hardening regressions: DiskReadLease defers unlink while reader holds match,
    //    DemoteDiskBackedRam never deletes unflushed RAM entries, SetPinned persists across restart,
    //    and orphan .state/.tmp files are reclaimed on startup scan.
    {
        std::vector<int32_t> toksA(32, 77);
        auto bytesA = makeValidEnvelope(toksA, aila::state::StateTruncationMode::Arbitrary, {}, std::string(2048, 'X'));
        StateStoreRequest reqA;
        reqA.fingerprint = fp;
        reqA.tokens = toksA;
        reqA.truncationMode = aila::state::StateTruncationMode::Arbitrary;
        reqA.priority = StateEntryPriority::Normal;
        reqA.forcePersistToDisk = true;
        const uint64_t idA = store.StoreRam(reqA, bytesA);
        store.WaitDiskIdle();
        Expect(store.SetPinned(idA, true), "SetPinned(idA, true) must succeed");

        // Hold a disk read lease via FindBestMatch, then evict while lease is held.
        std::vector<int32_t> promptA = toksA;
        promptA.push_back(9999);
        auto leasedMatch = store.FindBestMatch(fp, promptA, {}, 1);
        Expect(leasedMatch.has_value() && !leasedMatch->diskStatePath.empty(),
               "Leased match must carry diskStatePath");
        const fs::path leasedPath = leasedMatch->diskStatePath;
        Expect(fs::exists(leasedPath), "Disk state file must exist before eviction");

        // Reopen a second store on the same dir BEFORE evicting to verify SetPinned persistence + orphan cleanup.
        const fs::path orphanState = leasedPath.parent_path() / "entry_999999.state";
        {
            std::ofstream ofs(orphanState, std::ios::binary);
            ofs << "orphan";
        }
        Expect(fs::exists(orphanState), "Orphan file created");
        {
            SessionStateStore reloaded(cfg);
            const auto list = reloaded.ListEntries();
            Expect(list.size() == 1 && list[0].id == idA && list[0].pinned,
                   "SetPinned must persist into .meta and survive reload");
            Expect(!fs::exists(orphanState), "ScanDiskLocked must reclaim orphan .state files");
        }

        // Now evict idA on primary store while leasedMatch is still alive -> file must remain readable!
        Expect(store.Evict(idA, true), "Evict(idA, true) must succeed");
        Expect(fs::exists(leasedPath), "DiskReadLease must defer file deletion while match is in use");
        leasedMatch.reset();
        Expect(!fs::exists(leasedPath), "Releasing last DiskReadLease must delete deferred file");

        // DemoteDiskBackedRam must NOT delete RAM-only entries when disk is disabled.
        StateCacheConfig ramOnlyCfg = cfg;
        ramOnlyCfg.diskBytes = 0;
        SessionStateStore ramOnlyStore(ramOnlyCfg);
        StateStoreRequest reqB;
        reqB.fingerprint = fp;
        reqB.tokens = toksA;
        reqB.truncationMode = aila::state::StateTruncationMode::Arbitrary;
        reqB.priority = StateEntryPriority::YieldPreserved;
        const uint64_t idB = ramOnlyStore.StoreRam(reqB, bytesA);
        Expect(idB != 0, "RAM-only store must admit YieldPreserved entry");
        const auto demoted = ramOnlyStore.DemoteDiskBackedRam();
        Expect(demoted.evictedCount == 0 && ramOnlyStore.ListEntries().size() == 1,
               "DemoteDiskBackedRam must never discard entries that are not durably on disk");
    }

    // 7. Security policy regression: state-changing cache & runtime endpoints must require CSRF validation.
    Expect(IsStateChangingApiPath("/api/cache/entries"),
           "/api/cache/entries must be protected by CSRF state-changing policy");
    Expect(IsStateChangingApiPath("/api/runtime/prefetch"),
           "/api/runtime/prefetch must be protected by CSRF state-changing policy");

    fs::remove_all(tmpDir, ec);
}

void TestRuntimeLifecycleController() {
    using namespace aila::server;

    std::atomic<size_t> activeReqs{0};
    std::atomic<int> shutdownCalls{0};
    std::atomic<int> trimCalls{0};
    std::atomic<int> respawnCalls{0};
    std::atomic<int> cancelCalls{0};
    std::atomic<uint64_t> fakeVramUsed{10ull << 30};
    std::atomic<uint64_t> fakeVramBudget{15ull << 30};

    RuntimeLifecycleController ctrl(true, 512ull << 20);
    RuntimeLifecycleHooks hooks;
    hooks.activeRequestCount = [&]() { return activeReqs.load(); };
    hooks.cancelActiveRequests = [&](const std::string&) {
        ++cancelCalls;
        activeReqs.store(0);
    };
    hooks.preserveSessions = [&](const YieldRequest&) {
        SessionPreserveSummary s;
        s.preservedSessions = 2;
        s.exportedBytes = 32ull << 20;
        return s;
    };
    hooks.shutdownWorkers = [&](YieldScope, std::string&) {
        ++shutdownCalls;
        fakeVramUsed.store(200ull << 20); // Simulate 9.8 GiB reclaimed
        return true;
    };
    hooks.releaseKvAndTrimWorkers = [&](YieldScope, std::string&) {
        ++trimCalls;
        fakeVramUsed.store(8ull << 30);
        return true;
    };
    hooks.respawnWorkers = [&](YieldLevel, YieldScope, RestoreSessionPolicy, size_t& restoredOut, std::string&) {
        ++respawnCalls;
        std::this_thread::sleep_for(std::chrono::milliseconds(40));
        fakeVramUsed.store(10ull << 30);
        restoredOut = 2;
        return true;
    };
    hooks.probeVram = [&]() {
        VramObservation obs;
        obs.valid = true;
        obs.usedBytes = fakeVramUsed.load();
        obs.budgetBytes = fakeVramBudget.load();
        obs.availableBytes = obs.budgetBytes > obs.usedBytes ? (obs.budgetBytes - obs.usedBytes) : 0;
        return obs;
    };
    ctrl.SetHooks(std::move(hooks));
    ctrl.MarkActive();

    // 1. DrainPolicy::Wait timeout when busy (cancelOnDrainTimeout=false)
    activeReqs.store(1);
    {
        YieldRequest req;
        req.drainPolicy = DrainPolicy::Wait;
        req.drainTimeoutMs = 30;
        req.cancelOnDrainTimeout = false;
        const auto res = ctrl.YieldRuntime(req);
        Expect(!res.ok && res.httpStatus == 409, "Drain timeout must return 409 when active requests do not finish");
        Expect(ctrl.StateFast() == RuntimePowerState::Active, "State must remain Active after drain timeout");
    }

    // 2. DrainPolicy::Cancel cancels active requests and succeeds Level 2 yield with Lease
    std::string activeLeaseId;
    {
        YieldRequest req;
        req.level = YieldLevel::FullVramYield;
        req.drainPolicy = DrainPolicy::Cancel;
        req.autoResume = false;
        req.leaseTtlMs = 60000;
        req.reason = "comfyui_gen";
        const auto res = ctrl.YieldRuntime(req);
        Expect(res.ok && res.status.state == RuntimePowerState::Suspended, "Level 2 Yield must succeed");
        Expect(cancelCalls.load() == 1 && shutdownCalls.load() == 1, "Cancel & shutdown hooks must fire");
        Expect(res.status.preservedSessions == 2, "Preserved session count must be recorded");
        Expect(res.status.vramReclaimedBytes > (9ull << 30), "Reclaimed VRAM must be measured");
        Expect(!res.status.leaseId.empty(), "Lease ID must be generated");
        activeLeaseId = res.status.leaseId;
    }

    // 3. Lease blocks auto-resume at request admission and rejects Resume without matching lease_id
    {
        const auto ensure = ctrl.EnsureActiveForRequest(std::chrono::milliseconds(500));
        Expect(ensure.outcome == EnsureActiveOutcome::LeaseHeld,
               "Active lease with auto_resume=false must block auto-resume");
        const auto noLeaseRes = ctrl.Resume(ResumeRequest{});
        Expect(!noLeaseRes.ok && noLeaseRes.httpStatus == 409 && noLeaseRes.errorCode == "lease_mismatch",
               "Resume without lease_id under an active blocking lease must return 409 lease_mismatch");
    }

    // 4. VRAM preflight rejects Resume when ComfyUI is still occupying VRAM, unless force=true
    fakeVramUsed.store(13ull << 30); // Only 2 GiB free vs ~9.8 GiB required
    {
        ResumeRequest rreq;
        rreq.leaseId = activeLeaseId;
        rreq.force = false;
        const auto res = ctrl.Resume(rreq);
        Expect(!res.ok && res.errorCode == "insufficient_vram" && res.httpStatus == 409,
               "VRAM preflight must reject resume when available VRAM is insufficient");
        Expect(ctrl.StateFast() == RuntimePowerState::Suspended, "State must stay Suspended after preflight failure");
    }

    // 5. Release VRAM -> Resume succeeds with matching lease_id (single-flight coalescing across concurrent callers)
    fakeVramUsed.store(200ull << 20);
    {
        const int beforeRespawns = respawnCalls.load();
        ResumeRequest rreq;
        rreq.leaseId = activeLeaseId;
        LifecycleOpResult r1, r2;
        std::thread t1([&] { r1 = ctrl.Resume(rreq); });
        std::thread t2([&] { r2 = ctrl.Resume(rreq); });
        t1.join();
        t2.join();
        Expect(r1.ok && r2.ok, "Both coalesced concurrent Resume calls must succeed");
        Expect(respawnCalls.load() == beforeRespawns + 1, "Single-flight coalescing must invoke respawnWorkers exactly once");
        Expect(ctrl.StateFast() == RuntimePowerState::Active, "State must be Active after Resume");
    }

    // 5b. Adaptive full-VRAM model (~14.1 GiB on 15 GiB budget) resumes cleanly once external workload unloads
    //     models leaving ~750 MiB framework context (available ~14.25 GiB >= 85% budget cap ~12.75 GiB).
    {
        const int beforeShutdowns = shutdownCalls.load();
        fakeVramUsed.store(14400ull << 20);
        YieldRequest yReq;
        yReq.level = YieldLevel::FullVramYield;
        yReq.autoResume = false;
        yReq.leaseTtlMs = 60000;
        yReq.reason = "comfyui";
        const auto yFull = ctrl.YieldRuntime(yReq);
        Expect(yFull.ok, "Full-VRAM yield should succeed");
        fakeVramUsed.store(750ull << 20);
        ResumeRequest rFull;
        rFull.leaseId = yFull.status.leaseId;
        const auto resFull = ctrl.Resume(rFull);
        Expect(resFull.ok, "Adaptive full-VRAM model must resume once external models are freed");
        shutdownCalls.store(beforeShutdowns);
    }

    // 6. Level 1 yield -> Level 2 upgrade -> Auto-resume when autoResume=true & no lease
    {
        YieldRequest req1;
        req1.level = YieldLevel::KvOnly;
        req1.autoResume = true;
        const auto r1 = ctrl.YieldRuntime(req1);
        Expect(r1.ok && r1.status.yieldLevel == YieldLevel::KvOnly && trimCalls.load() == 1,
               "Level 1 yield must call releaseKvAndTrimWorkers");

        YieldRequest req2;
        req2.level = YieldLevel::FullVramYield;
        req2.autoResume = true;
        const auto r2 = ctrl.YieldRuntime(req2);
        Expect(r2.ok && r2.status.yieldLevel == YieldLevel::FullVramYield && shutdownCalls.load() == 2,
               "Upgrading Level 1 -> Level 2 yield must succeed");

        const auto ensure = ctrl.EnsureActiveForRequest(std::chrono::milliseconds(5000));
        Expect(ensure.outcome == EnsureActiveOutcome::Ready && ctrl.StateFast() == RuntimePowerState::Active,
               "Auto-resume must transparently wake runtime when auto_resume=true and no lease is held");
    }

    // 7. Hardening regressions: monotonic Lease TTL auto-unblock, epoch timestamps,
    //    default auto_resume=false when reason is set, repeat-yield cannot weaken lease,
    //    L1->L2 upgrade failure rolls back to Suspended, and throwing hook never wedges state machine.
    {
        YieldRequest reqReason;
        reqReason.level = YieldLevel::FullVramYield;
        reqReason.reason = "comfyui_ttl_test";
        reqReason.leaseTtlMs = 80; // Very short TTL to verify steady_clock unblock
        const auto yr = ctrl.YieldRuntime(reqReason);
        Expect(yr.ok && !yr.status.autoResume && yr.status.suspendedAtMs > 1700000000000ull &&
               yr.status.leaseExpiresAtMs >= yr.status.suspendedAtMs,
               "Reason-bearing yield must default auto_resume=false and report Unix epoch timestamps");
        Expect(ctrl.IsAutoResumeBlocked(), "Lease must block auto-resume before TTL expires");

        // Repeat yield trying to relax auto_resume=true must be rejected with 409 lease_held.
        YieldRequest weakenReq;
        weakenReq.level = YieldLevel::FullVramYield;
        weakenReq.autoResume = true;
        const auto wr = ctrl.YieldRuntime(weakenReq);
        Expect(!wr.ok && wr.httpStatus == 409 && wr.errorCode == "lease_held",
               "Repeat yield must not weaken an active blocking lease");

        // Wait for short TTL to expire -> IsAutoResumeBlocked() must flip false!
        std::this_thread::sleep_for(std::chrono::milliseconds(110));
        Expect(!ctrl.IsAutoResumeBlocked(), "Expired TTL lease must unblock auto-resume");
        const auto ensureAfterTtl = ctrl.EnsureActiveForRequest(std::chrono::milliseconds(5000));
        Expect(ensureAfterTtl.outcome == EnsureActiveOutcome::Ready && ctrl.StateFast() == RuntimePowerState::Active,
               "Auto-resume must wake runtime once lease TTL expires");

        // L1 with active blocking lease must reject L1->L2 upgrade attempting auto_resume=true.
        YieldRequest l1LockReq;
        l1LockReq.level = YieldLevel::KvOnly;
        l1LockReq.reason = "comfyui_l1_lock";
        l1LockReq.leaseTtlMs = 60000;
        const auto l1LockRes = ctrl.YieldRuntime(l1LockReq);
        Expect(l1LockRes.ok && !l1LockRes.status.autoResume, "L1 yield with reason must hold blocking lease");
        YieldRequest l2Weaken;
        l2Weaken.level = YieldLevel::FullVramYield;
        l2Weaken.autoResume = true;
        const auto l2WeakenRes = ctrl.YieldRuntime(l2Weaken);
        Expect(!l2WeakenRes.ok && l2WeakenRes.httpStatus == 409 && l2WeakenRes.errorCode == "lease_held",
               "L1->L2 upgrade must not weaken an active blocking lease");
        ResumeRequest unlockL1;
        unlockL1.leaseId = l1LockRes.status.leaseId;
        Expect(ctrl.Resume(unlockL1).ok, "Resume with matching L1 lease_id must succeed");

        // L1 -> L2 upgrade preserve failure must roll back to Suspended (not Active).
        YieldRequest l1Req;
        l1Req.level = YieldLevel::KvOnly;
        l1Req.autoResume = true;
        Expect(ctrl.YieldRuntime(l1Req).ok, "L1 yield must succeed");
        auto failHooks = hooks;
        failHooks.preserveSessions = [](const YieldRequest&) {
            SessionPreserveSummary s;
            s.errorMessage = "simulated_preserve_err";
            return s;
        };
        ctrl.SetHooks(failHooks);
        YieldRequest l2FailReq;
        l2FailReq.level = YieldLevel::FullVramYield;
        const auto l2FailRes = ctrl.YieldRuntime(l2FailReq);
        Expect(!l2FailRes.ok && ctrl.StateFast() == RuntimePowerState::Suspended,
               "Failed L1->L2 upgrade must roll back to Suspended instead of Active");

        // Throwing hook during Resume must transition cleanly to Failed (never wedged in Resuming).
        auto throwHooks = hooks;
        throwHooks.respawnWorkers = [](YieldLevel, YieldScope, RestoreSessionPolicy, size_t&, std::string&) -> bool {
            throw std::runtime_error("boom_respawn");
        };
        ctrl.SetHooks(throwHooks);
        bool threw = false;
        try {
            (void)ctrl.Resume(ResumeRequest{});
        } catch (const std::runtime_error&) {
            threw = true;
        }
        Expect(threw && ctrl.StateFast() == RuntimePowerState::Failed,
               "Throwing hook during Resume must transition cleanly to Failed instead of wedging");

        // Recovery with force=true after restoring healthy hooks must succeed.
        ctrl.SetHooks(hooks);
        ResumeRequest forceReq;
        forceReq.force = true;
        const auto recRes = ctrl.Resume(forceReq);
        Expect(recRes.ok && ctrl.StateFast() == RuntimePowerState::Active,
               "Force resume after Failed state must recover cleanly");
    }
}

void TestModelWeightPrefetcher() {
    using namespace aila::server;
    const auto tmpDir = std::filesystem::temp_directory_path() / "aila_prefetch_unit_test";
    std::error_code ec;
    std::filesystem::remove_all(tmpDir, ec);
    std::filesystem::create_directories(tmpDir, ec);
    {
        std::ofstream f1(tmpDir / "model-00001.safetensors", std::ios::binary);
        std::string blob(256 * 1024, 'A');
        f1.write(blob.data(), static_cast<std::streamsize>(blob.size()));
        std::ofstream f2(tmpDir / "model-00002.safetensors", std::ios::binary);
        f2.write(blob.data(), static_cast<std::streamsize>(blob.size()));
        std::ofstream f3(tmpDir / "README.md", std::ios::binary);
        f3 << "ignored";
    }
    ModelWeightPrefetcher prefetcher;
    WeightPrefetchOptions opts;
    opts.minFreeRamBytes = 0;
    bool already = false;
    prefetcher.Start(tmpDir, opts, &already);
    Expect(!already, "First prefetcher start should not be marked alreadyRunning");
    for (int i = 0; i < 200; ++i) {
        if (prefetcher.Snapshot().state != WeightPrefetchState::Running) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    const auto doneSnap = prefetcher.Snapshot();
    Expect(doneSnap.state == WeightPrefetchState::Completed, "Prefetcher must complete cleanly");
    Expect(doneSnap.filesTotal == 2 && doneSnap.filesDone == 2, "Prefetcher must only process .safetensors shards");
    Expect(doneSnap.bytesPrefetched == 512 * 1024, "Prefetcher must report exact prefetched byte count");

    if (ModelWeightPrefetcher::QueryAvailableHostRamBytes() > 0) {
        WeightPrefetchOptions guardOpts;
        guardOpts.minFreeRamBytes = 1024ULL << 40; // 1 PiB
        prefetcher.Start(tmpDir, guardOpts);
        for (int i = 0; i < 200; ++i) {
            if (prefetcher.Snapshot().state != WeightPrefetchState::Running) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        Expect(prefetcher.Snapshot().state == WeightPrefetchState::StoppedLowRam,
               "Prefetcher must stop politely with StoppedLowRam when host free RAM is below guard");
    }
    // Multi-directory prewarm (target model + DFlash2 draft model)
    {
        const auto dfDir = tmpDir / "dflash2";
        std::filesystem::create_directories(dfDir, ec);
        std::ofstream fdf(dfDir / "draft.safetensors", std::ios::binary);
        std::string blob(128 * 1024, 'D');
        fdf.write(blob.data(), static_cast<std::streamsize>(blob.size()));
        fdf.close();
        WeightPrefetchOptions multiOpts;
        multiOpts.minFreeRamBytes = 0;
        prefetcher.Start(std::vector<std::filesystem::path>{tmpDir, dfDir}, multiOpts);
        for (int i = 0; i < 200; ++i) {
            if (prefetcher.Snapshot().state != WeightPrefetchState::Running) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        const auto multiSnap = prefetcher.Snapshot();
        Expect(multiSnap.state == WeightPrefetchState::Completed, "Multi-dir prefetcher must complete");
        Expect(multiSnap.filesTotal == 3 && multiSnap.filesDone == 3, "Multi-dir prefetcher must cover target + DFlash2 shards");
        Expect(multiSnap.bytesPrefetched == (512 + 128) * 1024, "Multi-dir prefetcher byte total must match");
    }
    prefetcher.CancelAndJoin();
    std::filesystem::remove_all(tmpDir, ec);
}

int main() {
    try {
        TestServerLog();
        TestServerConfigAndEnv();
        TestMediaHelpers();
        TestCliOpenAndRestartHelpers();
        TestCorsAndApiKeyAuth();
        TestActiveEnvEffectiveCatalogAllowlist();
        TestForcedAlignerConfigAndPayload();
        TestModelSpecBackendInference();
        TestCliUsageAlignmentModelIdAndResolution();
        TestDFlash2RelativePathResolution();
#ifdef __linux__
        TestTelemetryDrmDevice();
#endif
        TestTelemetryGpuSelection();
        TestProcessPriorityConfigAndPrecedence();
        TestMultimodalPrefixReuseHelpers();
        TestDpDevicesConfigAndPrecedence();
        TestPdDevicesConfigAndPrecedence();
        TestScopedPdPrefillEnv();
        TestMultiGpuCacheRetentionHelpers();
        TestTelemetryDrmFdinfoParsingAndLoad();
        TestIssue48MultiGpuTelemetryAndStageExperts();
        TestMultiGpuTopologyGuard();
        TestTelemetryMutexDecouplingAndHealthFields();
        TestTelemetryConsumerLeaseAndDeltaReset();
#ifdef __linux__
        TestTelemetryDrmFdinfoCacheAndReuseGuards();
#endif
        TestWorkerPoolRoutingCacheAndPdRelease();
        TestSseStreamPumpBackpressure();
        TestEnvironmentDeltaHelpers();
        TestVoxCpm2BackendAndHttpParsing();
        TestGlobalResourceConfigAndTiers();
        TestMuseGlimmerAndMistralLarge5Inference();
        TestDory2ModelSpecBackendCatalogAndEnv();
        TestBackendCatalogAndApiConfigPayload();
        TestBatch2BServerPerformanceContracts();
        TestRestartExitCodeAndWorkerPoolRollback();
        TestWebUiStaticAssetHelpers();
        TestRequestRunnerImmutableConfigSnapshot();
        TestSessionStateStoreAndPolicies();
        TestRuntimeLifecycleController();
        TestModelWeightPrefetcher();
        std::cout << "AilaServerV4Tests passed" << std::endl;
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "AilaServerV4Tests failed: " << e.what() << '\n';
        return 1;
    }
}
