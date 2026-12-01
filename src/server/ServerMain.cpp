#include "server/HttpServer.hpp"
#include "server/EnvCatalog.hpp"
#include "server/ServerLog.hpp"

#include <Windows.h>
#include <charconv>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string_view>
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

uint64_t Number(std::string_view text, uint64_t minimum, uint64_t maximum, const std::string& name) {
    uint64_t value = 0;
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), value);
    if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size() || value < minimum || value > maximum)
        throw std::invalid_argument("Invalid " + name);
    return value;
}

std::filesystem::path CurrentExecutablePath() {
    std::vector<wchar_t> buffer(MAX_PATH);
    for (;;) {
        const DWORD copied = GetModuleFileNameW(nullptr, buffer.data(), static_cast<DWORD>(buffer.size()));
        if (copied == 0) {
            return {};
        }
        if (copied < buffer.size()) {
            return std::filesystem::path(std::wstring(buffer.data(), copied)).lexically_normal();
        }
        if (buffer.size() > (std::numeric_limits<DWORD>::max)() / 2) {
            return {};
        }
        buffer.resize(buffer.size() * 2);
    }
}

std::filesystem::path DefaultWorkerExecutable() {
    const auto exePath = CurrentExecutablePath();
    if (exePath.empty()) {
        return {};
    }
    const auto exeDir = exePath.parent_path();
    const auto splitWorker = (exeDir / L"aila_runtime" / L"AilaWorker.exe").lexically_normal();
    std::error_code ec;
    if (std::filesystem::is_regular_file(splitWorker, ec)) {
        return splitWorker;
    }
    const auto siblingWorker = (exeDir / L"AilaWorker.exe").lexically_normal();
    if (std::filesystem::is_regular_file(siblingWorker, ec)) {
        return siblingWorker;
    }
    return {};
}

void Usage() {
    std::cout << "AilaServer --model <model directory> [--worker <AilaWorker.exe>] [options]\n"
                 "  --worker PATH               Path to AilaWorker.exe (default: aila_runtime\\AilaWorker.exe beside AilaServer.exe)\n"
                 "  --config PATH               Persistent JSON config file (default: aila-server.json beside AilaServer.exe)\n"
                 "  --backend NAME              Auto-detected from --model when omitted; or explicit qwen3_nf4, qwen3_bf16, qwen35_nf4, qwen35_bf16, qwen4exp_nf4, diffusion_gemma_nf4, qwen3_asr, qwen3_forced_aligner, qwen3_tts or yolo26\n"
                 "  --asr-model PATH            Co-host Qwen3-ASR model directory\n"
                 "  --align-model PATH          Co-host Qwen3-ForcedAligner model directory\n"
                 "  --tts-model PATH            Co-host Qwen3-TTS model directory\n"
                 "  --yolo-model PATH           Co-host YOLO26 model directory\n"
                 "  --asr-max-seq N             Max sequence length for ASR worker, 32..262144 (4096)\n"
                 "  --align-max-seq N           Max sequence length for ForcedAligner worker, 32..262144 (4096)\n"
                 "  --tts-max-seq N             Max sequence length for TTS worker, 32..262144 (4096)\n"
                 "  --kv-type TYPE              auto (default), bf16, or int8 (qwen4exp_nf4 only)\n"
                 "  --host ADDR                 Listen address (127.0.0.1)\n"
                 "  --port N                    Listen port (8080)\n"
                 "  --cors-origin VALUE         CORS Allow-Origin header (*, origin URL, or none/off)\n"
                 "  --api-key VALUE             Optional Bearer API key (or AILA_SERVER_API_KEY env)\n"
                 "  --log-level LEVEL           verbose, debug, info (default), warning, error\n"
                 "  --log-file PATH             Optional UTF-8 server log file sink\n"
                 "  --env KEY=VALUE             Set worker/runtime environment variable (repeatable)\n"
                 "  --no-webui                  Disable built-in WebUI routes\n"
                 "  --open                      Open WebUI in default browser once HTTP listener is bound\n"
                 "  --no-warmup                 Skip worker init warmup during startup\n"
                 "  --model-id NAME             HTTP model name (qwen3 / qwen3.5)\n"
                 "  --context N                 Session capacity, 32..262144 (4096)\n"
                 "  --prefill-chunk-size N       Prefill work per scheduler step, 1..8192 (8192 for qwen4exp_nf4, 512 otherwise)\n"
                 "  --mtp / --no-mtp            Enable or disable speculative MTP decoding (qwen4exp_nf4)\n"
                 "  --mtp-max-context N         Maximum context tracked by MTP (32768)\n"
                 "  --reuse-sessions N           Reuse exact completed token prefixes, 0/1 (1)\n"
                 "  --sessions N                Concurrent requests, 1..4 (4)\n"
                 "  --decode-batch-size N       Compatible decode rows, 1..4 and <= sessions (1)\n"
                 "  --max-new-tokens N          Per-request generation limit, 1..32768 (1024)\n"
                 "  --default-temperature N       Default temperature when omitted, 0..2 (0.6)\n"
                 "  --max-body-bytes N           Request body and rendered prompt limit (65536)\n"
                 "  --max-output-bytes N        Per-request serialized output limit (262144)\n"
                 "  --max-device-bytes N         Worker explicit USM device ceiling (0=unlimited)\n"
                 "  --max-pinned-host-bytes N    Worker pinned host ceiling (0=unlimited)\n"
                 "  --max-session-host-bytes N   Total Session host mirror payload (0=unlimited)\n"
                 "  --memory-sample-ms N         Runtime USM samples, 0=off or 100..60000\n"
                 "  --stream-buffer-bytes N     Trantor pending output gate (65536)\n"
                 "  --stream-stall-ms N          Slow-client timeout (5000)\n"
                 "  --request-timeout-ms N       Total request deadline (120000)\n"
                 "  --shutdown-file PATH        Shut down when this file appears\n"
                 "  --report PATH               Write bounded final metrics as JSON\n"
                 "Ctrl+C stops admission, cancels requests, and shuts down Worker.\n";
}

} // namespace

int main(int argc, char** argv) {
    try {
        const std::vector<wchar_t> pristineEnv = aila::server::CaptureEnvironmentBlock();
        aila::server::ServerOptions options;
        options.expectedBuildId = AILA_WORKER_BUILD_ID;
        options.kvType = "auto";
        options.configuredKvType = "auto";

        aila::server::ConfigPresence cliProvided;
        std::map<std::string, std::string> cliEnvOverrides;
        bool configProvided = false;
        std::filesystem::path cliConfigPath;

        for (int index = 1; index < argc; ++index) {
            const std::string name(argv[index]);
            if (name == "--help" || name == "-h") { Usage(); return 0; }
            if (aila::server::TryApplyNoValueCliFlag(name, options, cliProvided)) continue;
            if (index + 1 == argc) throw std::invalid_argument("Missing value for " + name);
            const std::string value(argv[++index]);
            if (aila::server::TryApplyValueCliFlag(name, value, options, cliProvided)) continue;
            if (name == "--worker") options.workerExecutable = std::filesystem::u8path(value);
            else if (name == "--config") {
                if (value.empty()) throw std::invalid_argument("Invalid --config");
                cliConfigPath = std::filesystem::u8path(value);
                configProvided = true;
            }
            else if (name == "--model") { options.modelDirectory = std::filesystem::u8path(value); cliProvided.model = true; }
            else if (name == "--asr-model") { options.asrModelDirectory = std::filesystem::u8path(value); cliProvided.asrModel = true; }
            else if (name == "--align-model") { options.alignModelDirectory = std::filesystem::u8path(value); cliProvided.alignModel = true; }
            else if (name == "--tts-model") { options.ttsModelDirectory = std::filesystem::u8path(value); cliProvided.ttsModel = true; }
            else if (name == "--yolo-model") { options.yoloModelDirectory = std::filesystem::u8path(value); cliProvided.yoloModel = true; }
            else if (name == "--asr-max-seq") { options.asrMaxSeq = static_cast<uint32_t>(Number(value, 32, 262144, name)); cliProvided.asrMaxSeq = true; }
            else if (name == "--align-max-seq") { options.alignMaxSeq = static_cast<uint32_t>(Number(value, 32, 262144, name)); cliProvided.alignMaxSeq = true; }
            else if (name == "--tts-max-seq") { options.ttsMaxSeq = static_cast<uint32_t>(Number(value, 32, 262144, name)); cliProvided.ttsMaxSeq = true; }
            else if (name == "--log-level") {
                const auto parsed = aila::server::TryParseLogLevel(value);
                if (!parsed) throw std::invalid_argument("Invalid --log-level: " + value);
                options.logLevel = aila::server::CanonicalLogLevelName(*parsed);
                cliProvided.logLevel = true;
            }
            else if (name == "--log-file") {
                options.logFile = std::filesystem::u8path(value);
                cliProvided.logFile = true;
            }
            else if (name == "--env") {
                const auto eq = value.find('=');
                if (eq == std::string::npos || eq == 0) {
                    throw std::invalid_argument("Invalid --env (expected KEY=VALUE): " + value);
                }
                const std::string envKey = value.substr(0, eq);
                const std::string envVal = value.substr(eq + 1);
                if (!aila::server::IsValidEnvKey(envKey)) {
                    throw std::invalid_argument("Invalid --env key: " + envKey);
                }
                if (!aila::server::IsValidEnvValue(envVal)) {
                    throw std::invalid_argument("Invalid --env value for: " + envKey);
                }
                cliEnvOverrides[envKey] = envVal;
                cliProvided.env = true;
            }
            else if (name == "--backend") { options.backend = value; cliProvided.backend = true; }
            else if (name == "--kv-type") { options.configuredKvType = value; cliProvided.kvType = true; }
            else if (name == "--model-id") { options.modelId = value; cliProvided.modelId = true; }
            else if (name == "--host") {
                if (!aila::server::IsValidHost(value)) throw std::invalid_argument("Invalid --host");
                options.host = value;
                cliProvided.host = true;
            }
            else if (name == "--port") { options.port = static_cast<uint16_t>(Number(value, 1, 65535, name)); cliProvided.port = true; }
            else if (name == "--context") { options.contextTokens = static_cast<uint32_t>(Number(value, 32, 262144, name)); cliProvided.context = true; }
            else if (name == "--prefill-chunk-size") { options.prefillChunkSize = static_cast<uint32_t>(Number(value, 1, 8192, name)); cliProvided.prefillChunkSize = true; }
            else if (name == "--mtp-max-context") { options.mtpMaxContext = static_cast<uint32_t>(Number(value, 2, 262144, name)); cliProvided.mtpMaxContext = true; }
            else if (name == "--reuse-sessions") { options.reuseSessions = Number(value, 0, 1, name) != 0; cliProvided.reuseSessions = true; }
            else if (name == "--sessions") { options.maxSessions = static_cast<uint32_t>(Number(value, 1, 4, name)); cliProvided.sessions = true; }
            else if (name == "--decode-batch-size") { options.maxDecodeBatchSize = static_cast<uint32_t>(Number(value, 1, 4, name)); cliProvided.decodeBatchSize = true; }
            else if (name == "--max-new-tokens") { options.maxNewTokens = static_cast<uint32_t>(Number(value, 1, 32768, name)); cliProvided.maxNewTokens = true; }
            else if (name == "--default-temperature") {
                char* end = nullptr;
                const double parsed = std::strtod(value.c_str(), &end);
                if (value.empty() || !end || *end != '\0' || !aila::server::IsValidTemperature(parsed))
                    throw std::invalid_argument("Invalid --default-temperature");
                options.defaultTemperature = parsed;
                cliProvided.defaultTemperature = true;
            }
            else if (name == "--max-body-bytes") { options.maxBodyBytes = static_cast<size_t>(Number(value, 65536, 4 * 1024 * 1024, name)); cliProvided.maxBodyBytes = true; }
            else if (name == "--max-output-bytes") { options.maxOutputBytes = static_cast<size_t>(Number(value, 4096, 4 * 1024 * 1024, name)); cliProvided.maxOutputBytes = true; }
            else if (name == "--max-device-bytes") { options.maxDeviceBytes = Number(value, 0, (std::numeric_limits<uint64_t>::max)(), name); cliProvided.maxDeviceBytes = true; }
            else if (name == "--max-pinned-host-bytes") { options.maxPinnedHostBytes = Number(value, 0, (std::numeric_limits<uint64_t>::max)(), name); cliProvided.maxPinnedHostBytes = true; }
            else if (name == "--max-session-host-bytes") { options.maxSessionHostBytes = Number(value, 0, (std::numeric_limits<uint64_t>::max)(), name); cliProvided.maxSessionHostBytes = true; }
            else if (name == "--memory-sample-ms") {
                const uint64_t ms = Number(value, 0, 60000, name);
                if (!aila::server::IsValidMemorySampleMs(ms)) throw std::invalid_argument("Invalid --memory-sample-ms");
                options.memorySampleInterval = std::chrono::milliseconds(ms);
                cliProvided.memorySampleMs = true;
            }
            else if (name == "--stream-buffer-bytes") { options.streamBufferBytes = static_cast<size_t>(Number(value, 32768, 1024 * 1024, name)); cliProvided.streamBufferBytes = true; }
            else if (name == "--stream-stall-ms") { options.streamStallTimeout = std::chrono::milliseconds(Number(value, 100, 60000, name)); cliProvided.streamStallMs = true; }
            else if (name == "--request-timeout-ms") { options.requestTimeout = std::chrono::milliseconds(Number(value, 1000, 600000, name)); cliProvided.requestTimeoutMs = true; }
            else if (name == "--shutdown-file") options.shutdownFile = std::filesystem::u8path(value);
            else if (name == "--report") options.reportFile = std::filesystem::u8path(value);
            else throw std::invalid_argument("Unknown option " + name);
        }

        options.configFile = configProvided ? cliConfigPath : aila::server::DefaultConfigPath();
        options.configFile = std::filesystem::absolute(options.configFile).lexically_normal();

        aila::server::PersistentServerConfig fileConfig;
        aila::server::ConfigPresence filePresence;
        {
            std::error_code ec;
            if (std::filesystem::exists(options.configFile, ec)) {
                if (ec || !std::filesystem::is_regular_file(options.configFile, ec)) {
                    throw std::invalid_argument("Config path exists but is not a regular file: " + options.configFile.u8string());
                }
                aila::server::LoadConfigFile(options.configFile, fileConfig, filePresence);
                options.persistentConfigLoaded = true;

                if (!cliProvided.model && filePresence.model && !fileConfig.restartRequired.model.empty()) {
                    options.modelDirectory = std::filesystem::u8path(fileConfig.restartRequired.model);
                }
                if (!cliProvided.asrModel && filePresence.asrModel && !fileConfig.restartRequired.asrModel.empty()) {
                    options.asrModelDirectory = std::filesystem::u8path(fileConfig.restartRequired.asrModel);
                }
                if (!cliProvided.alignModel && filePresence.alignModel && !fileConfig.restartRequired.alignModel.empty()) {
                    options.alignModelDirectory = std::filesystem::u8path(fileConfig.restartRequired.alignModel);
                }
                if (!cliProvided.ttsModel && filePresence.ttsModel && !fileConfig.restartRequired.ttsModel.empty()) {
                    options.ttsModelDirectory = std::filesystem::u8path(fileConfig.restartRequired.ttsModel);
                }
                if (!cliProvided.yoloModel && filePresence.yoloModel && !fileConfig.restartRequired.yoloModel.empty()) {
                    options.yoloModelDirectory = std::filesystem::u8path(fileConfig.restartRequired.yoloModel);
                }
                if (!cliProvided.asrMaxSeq && filePresence.asrMaxSeq) options.asrMaxSeq = fileConfig.restartRequired.asrMaxSeq;
                if (!cliProvided.alignMaxSeq && filePresence.alignMaxSeq) options.alignMaxSeq = fileConfig.restartRequired.alignMaxSeq;
                if (!cliProvided.ttsMaxSeq && filePresence.ttsMaxSeq) options.ttsMaxSeq = fileConfig.restartRequired.ttsMaxSeq;
                if (!cliProvided.logFile && filePresence.logFile && !fileConfig.restartRequired.logFile.empty()) {
                    options.logFile = std::filesystem::u8path(fileConfig.restartRequired.logFile);
                }
                if (!cliProvided.backend && filePresence.backend) options.backend = fileConfig.restartRequired.backend;
                if (!cliProvided.kvType && filePresence.kvType) options.configuredKvType = fileConfig.restartRequired.kvType;
                if (!cliProvided.host && filePresence.host) options.host = fileConfig.restartRequired.host;
                if (!cliProvided.port && filePresence.port) options.port = fileConfig.restartRequired.port;
                if (!cliProvided.corsOrigin && filePresence.corsOrigin) options.corsOrigin = fileConfig.restartRequired.corsOrigin;
                if (!cliProvided.apiKey && filePresence.apiKey) options.apiKey = fileConfig.restartRequired.apiKey;
                if (!cliProvided.enableWebUi && filePresence.enableWebUi) options.enableWebUi = fileConfig.restartRequired.enableWebUi;
                if (!cliProvided.context && filePresence.context) options.contextTokens = fileConfig.restartRequired.context;
                if (!cliProvided.prefillChunkSize && filePresence.prefillChunkSize) options.prefillChunkSize = fileConfig.restartRequired.prefillChunkSize;
                if (!cliProvided.sessions && filePresence.sessions) options.maxSessions = fileConfig.restartRequired.sessions;
                if (!cliProvided.decodeBatchSize && filePresence.decodeBatchSize) options.maxDecodeBatchSize = fileConfig.restartRequired.decodeBatchSize;
                if (!cliProvided.reuseSessions && filePresence.reuseSessions) options.reuseSessions = fileConfig.restartRequired.reuseSessions;
                if (!cliProvided.mtp && filePresence.mtp) options.mtp = fileConfig.restartRequired.mtp;
                if (!cliProvided.mtpMaxContext && filePresence.mtpMaxContext) options.mtpMaxContext = fileConfig.restartRequired.mtpMaxContext;
                if (!cliProvided.warmup && filePresence.warmup) options.warmup = fileConfig.restartRequired.warmup;
                if (!cliProvided.memorySampleMs && filePresence.memorySampleMs) options.memorySampleInterval = std::chrono::milliseconds(fileConfig.restartRequired.memorySampleMs);
                if (!cliProvided.maxDeviceBytes && filePresence.maxDeviceBytes) options.maxDeviceBytes = fileConfig.restartRequired.maxDeviceBytes;
                if (!cliProvided.maxPinnedHostBytes && filePresence.maxPinnedHostBytes) options.maxPinnedHostBytes = fileConfig.restartRequired.maxPinnedHostBytes;
                if (!cliProvided.maxSessionHostBytes && filePresence.maxSessionHostBytes) options.maxSessionHostBytes = fileConfig.restartRequired.maxSessionHostBytes;

                if (!cliProvided.modelId && filePresence.modelId) options.modelId = fileConfig.immediate.modelId;
                if (!cliProvided.logLevel && filePresence.logLevel) options.logLevel = fileConfig.immediate.logLevel;
                if (!cliProvided.defaultTemperature && filePresence.defaultTemperature) options.defaultTemperature = fileConfig.immediate.defaultTemperature;
                if (!cliProvided.maxNewTokens && filePresence.maxNewTokens) options.maxNewTokens = fileConfig.immediate.maxNewTokens;
                if (!cliProvided.maxBodyBytes && filePresence.maxBodyBytes) options.maxBodyBytes = static_cast<size_t>(fileConfig.immediate.maxBodyBytes);
                if (!cliProvided.maxOutputBytes && filePresence.maxOutputBytes) options.maxOutputBytes = static_cast<size_t>(fileConfig.immediate.maxOutputBytes);
                if (!cliProvided.requestTimeoutMs && filePresence.requestTimeoutMs) options.requestTimeout = std::chrono::milliseconds(fileConfig.immediate.requestTimeoutMs);
                if (!cliProvided.streamStallMs && filePresence.streamStallMs) options.streamStallTimeout = std::chrono::milliseconds(fileConfig.immediate.streamStallMs);
                if (!cliProvided.streamBufferBytes && filePresence.streamBufferBytes) options.streamBufferBytes = static_cast<size_t>(fileConfig.immediate.streamBufferBytes);
            }
        }

        options.env = fileConfig.restartRequired.env;
        for (const auto& [k, v] : cliEnvOverrides) {
            options.env[k] = v;
        }
        if (options.env.size() > 256) {
            throw std::invalid_argument("Too many --env / config env entries (max 256)");
        }
        options.appliedEnvCount = aila::server::ApplyStartupEnvOverrides(fileConfig.restartRequired.env, cliEnvOverrides);

        if (!cliProvided.logLevel && !filePresence.logLevel) {
            if (const auto envLog = aila::server::ReadProcessEnvUtf8("AILA_LOG_LEVEL"); envLog && !envLog->empty()) {
                options.logLevel = aila::server::CanonicalLogLevelName(aila::log_level_from_string(*envLog));
            }
        }
        if (!cliProvided.apiKey && options.apiKey.empty()) {
            if (const auto envKey = aila::server::ReadProcessEnvUtf8("AILA_SERVER_API_KEY"); envKey && !envKey->empty()) {
                if (!aila::server::IsValidApiKey(*envKey)) {
                    throw std::invalid_argument("Invalid AILA_SERVER_API_KEY");
                }
                options.apiKey = *envKey;
            }
        }

        if (!options.modelDirectory.empty() && !cliProvided.backend && !filePresence.backend) {
            std::string inferDetail;
            if (const auto inferred = aila::server::InferServerBackendFromModelDir(
                    options.modelDirectory, &inferDetail)) {
                options.backend = *inferred;
                aila::server::DefaultServerLog().Info("server",
                    "Auto-detected backend=" + options.backend + " from " + options.modelDirectory.u8string() +
                    (inferDetail.empty() ? "" : " (" + inferDetail + ")"));
            }
        }

        if (!aila::server::IsValidBackend(options.backend)) {
            throw std::invalid_argument(
                "--backend must be qwen3_nf4, qwen3_bf16, qwen35_nf4, qwen35_bf16, qwen4exp_nf4, diffusion_gemma_nf4, qwen3_asr, qwen3_forced_aligner, qwen3_tts or yolo26");
        }
        // Single-modality convenience: --backend qwen3_asr|qwen3_forced_aligner|qwen3_tts|yolo26 with --model PATH
        if ((options.backend == "qwen3_asr" || options.backend == "qwen3_forced_aligner" ||
             options.backend == "qwen3_tts" || options.backend == "yolo26") &&
            !options.modelDirectory.empty()) {
            if (options.backend == "qwen3_asr" && options.asrModelDirectory.empty()) {
                options.asrModelDirectory = std::move(options.modelDirectory);
            } else if (options.backend == "qwen3_forced_aligner" && options.alignModelDirectory.empty()) {
                options.alignModelDirectory = std::move(options.modelDirectory);
            } else if (options.backend == "qwen3_tts" && options.ttsModelDirectory.empty()) {
                options.ttsModelDirectory = std::move(options.modelDirectory);
            } else if (options.backend == "yolo26" && options.yoloModelDirectory.empty()) {
                options.yoloModelDirectory = std::move(options.modelDirectory);
            }
            options.modelDirectory.clear();
        }

        if (options.workerExecutable.empty()) {
            options.workerExecutable = DefaultWorkerExecutable();
        }
        if (options.modelDirectory.empty() && options.asrModelDirectory.empty() &&
            options.alignModelDirectory.empty() && options.ttsModelDirectory.empty() &&
            options.yoloModelDirectory.empty()) {
            Usage();
            throw std::invalid_argument("--model is required");
        }
        if (options.workerExecutable.empty()) {
            Usage();
            throw std::invalid_argument(
                "--worker is required (auto-lookup checked aila_runtime\\AilaWorker.exe and AilaWorker.exe beside AilaServer.exe)");
        }
        if (!cliProvided.prefillChunkSize && !filePresence.prefillChunkSize && options.backend == "qwen4exp_nf4")
            options.prefillChunkSize = 8192;
        if (!cliProvided.kvType && !filePresence.kvType) {
            if (const char* value = std::getenv("AILA_SERVER_KV_TYPE")) options.configuredKvType = value;
        }
        if (!aila::server::IsValidKvType(options.configuredKvType))
            throw std::invalid_argument("--kv-type must be auto, bf16 or int8");
        options.kvType = options.configuredKvType;
        if (options.kvType == "auto") {
            const char* envQuant = std::getenv("AILA_KV_QUANT");
            const char* envFmt = std::getenv("AILA_KV_QUANT_FORMAT");
            const bool envInt8 = envQuant && std::atoi(envQuant) != 0 &&
                envFmt && (std::string(envFmt) == "int8" || std::string(envFmt) == "INT8");
            if (options.backend == "qwen4exp_nf4" && (options.contextTokens > 65536 || envInt8)) {
                options.kvType = "int8";
            } else {
                options.kvType = "bf16";
            }
        }
        if (options.kvType != "bf16" && options.kvType != "int8")
            throw std::invalid_argument("--kv-type must be auto, bf16 or int8");
        if (options.kvType == "int8" && options.backend != "qwen4exp_nf4")
            throw std::invalid_argument("--kv-type int8 is only supported by qwen4exp_nf4");
        if (options.mtp == "on") {
            _putenv_s("AILA_Q4E_SERVER_MTP", "1");
        } else if (options.mtp == "off") {
            _putenv_s("AILA_Q4E_SERVER_MTP", "0");
            _putenv_s("AILA_Q4E_MTP_DRAFT", "0");
        }
        if (cliProvided.mtpMaxContext || filePresence.mtpMaxContext) {
            _putenv_s("AILA_Q4E_MTP_MAX_CONTEXT", std::to_string(options.mtpMaxContext).c_str());
        } else if (const char* envMtpCtx = std::getenv("AILA_Q4E_MTP_MAX_CONTEXT")) {
            uint64_t parsedCtx = 0;
            const std::string_view sv(envMtpCtx);
            const auto res = std::from_chars(sv.data(), sv.data() + sv.size(), parsedCtx);
            if (res.ec == std::errc{} && res.ptr == sv.data() + sv.size() && parsedCtx >= 2 && parsedCtx <= 262144) {
                options.mtpMaxContext = static_cast<uint32_t>(parsedCtx);
            }
        }
        if (!options.warmup) {
            _putenv_s("AILA_INIT_WARMUP", "0");
        } else {
            const char* existingWarmup = std::getenv("AILA_INIT_WARMUP");
            if (!existingWarmup || existingWarmup[0] == '\0') {
                _putenv_s("AILA_INIT_WARMUP", "1");
            }
            if (options.maxDecodeBatchSize > 1) {
                const char* existingBatch = std::getenv("AILA_INIT_WARMUP_BATCH");
                if (!existingBatch || existingBatch[0] == '\0') {
                    _putenv_s("AILA_INIT_WARMUP_BATCH", std::to_string(options.maxDecodeBatchSize).c_str());
                }
            }
        }
        if (!cliProvided.modelId && !filePresence.modelId) {
            options.modelId = (options.backend == "qwen3_nf4" || options.backend == "qwen3_bf16") ? "qwen3"
                : options.backend == "qwen4exp_nf4" ? "qwen4exp"
                : options.backend == "diffusion_gemma_nf4" ? "diffusion-gemma"
                : options.backend == "qwen3_asr" ? "qwen3-asr"
                : options.backend == "qwen3_forced_aligner" ? "qwen3-forced-aligner"
                : options.backend == "qwen3_tts" ? "qwen3-tts"
                : options.backend == "yolo26" ? "yolo26" : "qwen3.5";
        }
        if (!aila::server::IsValidModelId(options.modelId))
            throw std::invalid_argument("--model-id must contain 1..128 ASCII model-name characters");
        if (options.maxNewTokens >= options.contextTokens)
            options.maxNewTokens = options.contextTokens - 1;
        options.workerExecutable = std::filesystem::absolute(options.workerExecutable).lexically_normal();
        if (!options.modelDirectory.empty())
            options.modelDirectory = std::filesystem::absolute(options.modelDirectory).lexically_normal();
        if (!options.asrModelDirectory.empty())
            options.asrModelDirectory = std::filesystem::absolute(options.asrModelDirectory).lexically_normal();
        if (!options.alignModelDirectory.empty())
            options.alignModelDirectory = std::filesystem::absolute(options.alignModelDirectory).lexically_normal();
        if (!options.ttsModelDirectory.empty())
            options.ttsModelDirectory = std::filesystem::absolute(options.ttsModelDirectory).lexically_normal();
        if (!options.yoloModelDirectory.empty())
            options.yoloModelDirectory = std::filesystem::absolute(options.yoloModelDirectory).lexically_normal();
        if (!options.logFile.empty())
            options.logFile = std::filesystem::absolute(options.logFile).lexically_normal();

        if (options.persistentConfigLoaded) {
            aila::server::PersistentServerConfig saved;
            saved.immediate = aila::server::ExtractImmediateConfig(options);
            saved.restartRequired = aila::server::ExtractRestartRequiredConfig(options);
            if (filePresence.modelId) saved.immediate.modelId = fileConfig.immediate.modelId;
            if (filePresence.logLevel) saved.immediate.logLevel = fileConfig.immediate.logLevel;
            if (filePresence.defaultTemperature) saved.immediate.defaultTemperature = fileConfig.immediate.defaultTemperature;
            if (filePresence.maxNewTokens) saved.immediate.maxNewTokens = fileConfig.immediate.maxNewTokens;
            if (filePresence.maxBodyBytes) saved.immediate.maxBodyBytes = fileConfig.immediate.maxBodyBytes;
            if (filePresence.maxOutputBytes) saved.immediate.maxOutputBytes = fileConfig.immediate.maxOutputBytes;
            if (filePresence.requestTimeoutMs) saved.immediate.requestTimeoutMs = fileConfig.immediate.requestTimeoutMs;
            if (filePresence.streamStallMs) saved.immediate.streamStallMs = fileConfig.immediate.streamStallMs;
            if (filePresence.streamBufferBytes) saved.immediate.streamBufferBytes = fileConfig.immediate.streamBufferBytes;

            if (filePresence.model) {
                if (fileConfig.restartRequired.model.empty()) {
                    saved.restartRequired.model.clear();
                } else {
                    const auto fileModelNorm = std::filesystem::absolute(std::filesystem::u8path(fileConfig.restartRequired.model)).lexically_normal();
                    saved.restartRequired.model = (!options.modelDirectory.empty() && fileModelNorm == options.modelDirectory)
                        ? options.modelDirectory.u8string()
                        : fileConfig.restartRequired.model;
                }
            }
            if (filePresence.asrModel) saved.restartRequired.asrModel = fileConfig.restartRequired.asrModel;
            if (filePresence.alignModel) saved.restartRequired.alignModel = fileConfig.restartRequired.alignModel;
            if (filePresence.ttsModel) saved.restartRequired.ttsModel = fileConfig.restartRequired.ttsModel;
            if (filePresence.yoloModel) saved.restartRequired.yoloModel = fileConfig.restartRequired.yoloModel;
            if (filePresence.asrMaxSeq) saved.restartRequired.asrMaxSeq = fileConfig.restartRequired.asrMaxSeq;
            if (filePresence.alignMaxSeq) saved.restartRequired.alignMaxSeq = fileConfig.restartRequired.alignMaxSeq;
            if (filePresence.ttsMaxSeq) saved.restartRequired.ttsMaxSeq = fileConfig.restartRequired.ttsMaxSeq;
            if (filePresence.logFile) saved.restartRequired.logFile = fileConfig.restartRequired.logFile;
            if (filePresence.backend) saved.restartRequired.backend = fileConfig.restartRequired.backend;
            if (filePresence.kvType) saved.restartRequired.kvType = fileConfig.restartRequired.kvType;
            if (filePresence.host) saved.restartRequired.host = fileConfig.restartRequired.host;
            if (filePresence.port) saved.restartRequired.port = fileConfig.restartRequired.port;
            if (filePresence.corsOrigin) saved.restartRequired.corsOrigin = fileConfig.restartRequired.corsOrigin;
            if (filePresence.apiKey) saved.restartRequired.apiKey = fileConfig.restartRequired.apiKey;
            if (filePresence.enableWebUi) saved.restartRequired.enableWebUi = fileConfig.restartRequired.enableWebUi;
            if (filePresence.context) saved.restartRequired.context = fileConfig.restartRequired.context;
            if (filePresence.prefillChunkSize) saved.restartRequired.prefillChunkSize = fileConfig.restartRequired.prefillChunkSize;
            if (filePresence.sessions) saved.restartRequired.sessions = fileConfig.restartRequired.sessions;
            if (filePresence.decodeBatchSize) saved.restartRequired.decodeBatchSize = fileConfig.restartRequired.decodeBatchSize;
            if (filePresence.reuseSessions) saved.restartRequired.reuseSessions = fileConfig.restartRequired.reuseSessions;
            if (filePresence.mtp) saved.restartRequired.mtp = fileConfig.restartRequired.mtp;
            if (filePresence.mtpMaxContext) saved.restartRequired.mtpMaxContext = fileConfig.restartRequired.mtpMaxContext;
            if (filePresence.warmup) saved.restartRequired.warmup = fileConfig.restartRequired.warmup;
            if (filePresence.memorySampleMs) saved.restartRequired.memorySampleMs = fileConfig.restartRequired.memorySampleMs;
            if (filePresence.maxDeviceBytes) saved.restartRequired.maxDeviceBytes = fileConfig.restartRequired.maxDeviceBytes;
            if (filePresence.maxPinnedHostBytes) saved.restartRequired.maxPinnedHostBytes = fileConfig.restartRequired.maxPinnedHostBytes;
            if (filePresence.maxSessionHostBytes) saved.restartRequired.maxSessionHostBytes = fileConfig.restartRequired.maxSessionHostBytes;
            if (filePresence.env) saved.restartRequired.env = fileConfig.restartRequired.env;

            options.initialSavedConfig = std::move(saved);
            options.hasInitialSavedConfig = true;
        }

        bool restartRequested = false;
        SetConsoleCtrlHandler(ConsoleControl, TRUE);
        const int result = aila::server::RunHttpServer(options, stopRequested, &restartRequested);
        SetConsoleCtrlHandler(ConsoleControl, FALSE);

        if (restartRequested && result == 0) {
            const auto exePath = CurrentExecutablePath();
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
    } catch (const std::exception& error) {
        std::cerr << "AilaServer: " << error.what() << '\n';
        return 1;
    }
}
