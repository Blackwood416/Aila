#include "server/EnvCatalog.hpp"
#include "server/HttpServer.hpp"
#include "server/MediaWorkerClient.hpp"
#include "server/ServerConfig.hpp"
#include "server/ServerLog.hpp"

#include <Windows.h>
#include <json/json.h>

#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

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

    const auto tmpFile = std::filesystem::temp_directory_path() / "aila_server_log_test.log";
    std::error_code ec;
    std::filesystem::remove(tmpFile, ec);
    std::string err;
    Expect(log.OpenFile(tmpFile, &err), "OpenFile failed: " + err);
    log.Info("server", "disk line hello");
    log.CloseFile();

    std::ifstream in(tmpFile, std::ios::binary);
    std::ostringstream ss;
    ss << in.rdbuf();
    in.close();
    std::filesystem::remove(tmpFile, ec);
    const std::string content = ss.str();
    Expect(content.find("] [INFO] [server] disk line hello\n") != std::string::npos,
           "Log file line format mismatch: " + content);

    Expect(TryParseLogLevel("VERBOSE") == aila::LogLevel::Verbose, "TryParseLogLevel verbose");
    Expect(TryParseLogLevel("warn") == aila::LogLevel::Warning, "TryParseLogLevel warn");
    Expect(!TryParseLogLevel("bogus").has_value(), "TryParseLogLevel invalid");
    Expect(ClampWorkerLogLevel(-5) == aila::LogLevel::Verbose, "ClampWorkerLogLevel low");
    Expect(ClampWorkerLogLevel(99) == aila::LogLevel::Error, "ClampWorkerLogLevel high");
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
            "log_file": "logs/server.log",
            "asr_max_seq": 2048,
            "tts_max_seq": 1024,
            "env": {
                "AILA_Q4E_MTP_WIDTH": "3",
                "UR_L0_BATCH_SIZE": "64"
            }
        }
    })";
    const Json::Value root = ParseStrictConfigJson(patch);
    ConfigPresence presence;
    ApplyConfigPatch(root, cfg, 4096, false, &presence);
    Expect(presence.logLevel && cfg.immediate.logLevel == "debug", "log_level patch failed");
    Expect(presence.yoloModel && cfg.restartRequired.yoloModel == "models/yolo26", "yolo_model patch failed");
    Expect(presence.logFile && cfg.restartRequired.logFile == "logs/server.log", "log_file patch failed");
    Expect(cfg.restartRequired.asrMaxSeq == 2048 && cfg.restartRequired.ttsMaxSeq == 1024, "max_seq patch failed");
    Expect(cfg.restartRequired.env.size() == 2 && cfg.restartRequired.env.at("UR_L0_BATCH_SIZE") == "64", "env patch failed");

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

    const Json::Value badLvPatch = ParseStrictConfigJson(R"({"immediate":{"log_level":"trace"}})");
    ExpectThrows([&] { ApplyConfigPatch(badLvPatch, badEnv, 4096, false, nullptr); },
                 "Invalid immediate.log_level must fail");

    const auto catalog = EnvCatalogToJson();
    Expect(catalog.isArray() && catalog.size() >= 70, "EnvCatalog must contain full catalog");
    bool foundSycl = false;
    for (const auto& item : catalog) {
        if (item["key"].asString() == "SYCL_CACHE_PERSISTENT") {
            Expect(item["scrubbed"].asBool(), "SYCL_CACHE_PERSISTENT must be marked scrubbed");
            foundSycl = true;
        }
    }
    Expect(foundSycl, "SYCL_CACHE_PERSISTENT missing from EnvCatalog");

    // Precedence & passthrough test using unique test variable names.
    _wputenv_s(L"AILA_TEST_V4_OS", L"from_os");
    _wputenv_s(L"AILA_TEST_V4_CFG", L"");
    _wputenv_s(L"UR_TEST_V4_SCRUB", L"");
    _wputenv_s(L"AILA_WORKER_ENV_PASSTHROUGH", L"");
    const std::map<std::string, std::string> cfgEnv = {
        {"AILA_TEST_V4_OS", "from_cfg"},
        {"AILA_TEST_V4_CFG", "from_cfg"},
        {"UR_TEST_V4_SCRUB", "1"},
    };
    const std::map<std::string, std::string> cliEnv = {
        {"AILA_TEST_V4_OS", "from_cli"},
    };
    ApplyStartupEnvOverrides(cfgEnv, cliEnv);
    Expect(ReadProcessEnvUtf8("AILA_TEST_V4_OS") == "from_cli", "--env must override OS and config");
    Expect(ReadProcessEnvUtf8("AILA_TEST_V4_CFG") == "from_cfg", "config env must apply when unset in OS");
    const auto pt = ReadProcessEnvUtf8("AILA_WORKER_ENV_PASSTHROUGH");
    Expect(pt.has_value() && pt->find("UR_TEST_V4_SCRUB") != std::string::npos,
           "Scrubbed key must auto-append to AILA_WORKER_ENV_PASSTHROUGH");
    _wputenv_s(L"AILA_TEST_V4_OS", L"");
    _wputenv_s(L"AILA_TEST_V4_CFG", L"");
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
    Expect(!DecodeBase64Strict("!!!", decoded), "Invalid base64 must fail");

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
    _wputenv_s(L"AILA_TEST_PRISTINE_BEFORE", L"");
    _wputenv_s(L"AILA_TEST_PRISTINE_AFTER", L"");
}

} // namespace

int main() {
    try {
        TestServerLog();
        TestServerConfigAndEnv();
        TestMediaHelpers();
        TestCliOpenAndRestartHelpers();
        std::cout << "AilaServerV4Tests passed" << std::endl;
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "AilaServerV4Tests failed: " << e.what() << '\n';
        return 1;
    }
}
