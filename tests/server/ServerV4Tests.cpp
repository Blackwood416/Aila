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
    Expect(IsValidApiKey("") && IsValidApiKey("sk-aila-123"), "Valid API keys accepted");
    Expect(!IsValidApiKey("bad\nkey") && !IsValidApiKey("bad\rkey") && !IsValidApiKey(std::string_view("bad\0key", 7)),
           "Control chars in API key rejected");

    // CLI value flag parsing.
    ServerOptions opts;
    ConfigPresence cli;
    Expect(opts.corsOrigin == "*" && opts.apiKey.empty(), "ServerOptions CORS/API key defaults");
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
    const auto base = std::filesystem::temp_directory_path() / "aila_v4_modelspec_test";
    std::error_code ec;
    std::filesystem::remove_all(base, ec);
    std::filesystem::create_directories(base, ec);
    auto writeJson = [&](const std::string& sub, const std::string& filename, const std::string& json) {
        const auto dir = base / sub;
        std::filesystem::create_directories(dir, ec);
        std::ofstream ofs(dir / filename, std::ios::binary | std::ios::trunc);
        ofs << json;
        return dir;
    };

    const auto q35Nf4 = writeJson("q35_nf4", "config.json", R"({
        "model_type": "qwen3_5",
        "quantization_config": {"quant_method": "bitsandbytes", "load_in_4bit": true},
        "text_config": {"hidden_size": 1024, "num_hidden_layers": 24, "vocab_size": 248320},
        "vision_config": {"depth": 12, "hidden_size": 768, "out_hidden_size": 1024}
    })");
    Expect(InferServerBackendFromModelDir(q35Nf4) == std::optional<std::string>("qwen35_nf4"),
           "Qwen3.5 NF4 should infer qwen35_nf4");

    const auto q35Bf16 = writeJson("q35_bf16", "config.json", R"({
        "model_type": "qwen3_5",
        "text_config": {"hidden_size": 2560, "num_hidden_layers": 32, "vocab_size": 248320}
    })");
    Expect(InferServerBackendFromModelDir(q35Bf16) == std::optional<std::string>("qwen35_bf16"),
           "Qwen3.5 BF16 should infer qwen35_bf16");

    const auto q3Nf4 = writeJson("q3_nf4", "config.json", R"({
        "model_type": "qwen3",
        "quantization_config": {"quant_method": "bitsandbytes", "load_in_4bit": true},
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
        "quantization_config": {"quant_method": "bitsandbytes", "load_in_4bit": true, "bnb_4bit_quant_type": "nf4"},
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

    std::filesystem::remove_all(base, ec);
}

} // namespace

int main() {
    try {
        TestServerLog();
        TestServerConfigAndEnv();
        TestMediaHelpers();
        TestCliOpenAndRestartHelpers();
        TestCorsAndApiKeyAuth();
        TestForcedAlignerConfigAndPayload();
        TestModelSpecBackendInference();
        std::cout << "AilaServerV4Tests passed" << std::endl;
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "AilaServerV4Tests failed: " << e.what() << '\n';
        return 1;
    }
}
