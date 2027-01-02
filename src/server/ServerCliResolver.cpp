#include "server/ServerConfig.hpp"
#include "server/ServerConfigInternal.hpp"

#include "base/GpuTopologyGuard.hpp"
#include "base/PipelineConfig.hpp"
#include "ipc/InferenceProtocol.hpp"
#include "runtime/BackendCatalog.hpp"
#include "server/EnvCatalog.hpp"
#include "server/HttpServer.hpp"
#include "server/ServerLog.hpp"

#ifdef _WIN32
#include <Windows.h>
#define AILA_WORKER_FILE_NAME L"AilaWorker.exe"
#define AILA_WORKER_TEXT "AilaWorker.exe"
#define AILA_SERVER_TEXT "AilaServer.exe"
#define AILA_SPLIT_WORKER_TEXT "aila_runtime\\AilaWorker.exe"
#else
#include <cstdlib>
#define AILA_WORKER_FILE_NAME "AilaWorker"
#define AILA_WORKER_TEXT "AilaWorker"
#define AILA_SERVER_TEXT "AilaServer"
#define AILA_SPLIT_WORKER_TEXT "aila_runtime/AilaWorker"
namespace {
// Windows CRT semantics: an empty value removes the variable.
inline int _putenv_s(const char* name, const char* value) {
    return (value == nullptr || *value == '\0') ? ::unsetenv(name) : ::setenv(name, value, 1);
}
} // namespace
#endif

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace aila::server {
namespace {
using namespace config_detail;

std::filesystem::path DefaultWorkerExecutable() {
    const auto exePath = CurrentServerExecutablePath();
    if (exePath.empty()) {
        return {};
    }
    const auto exeDir = exePath.parent_path();
    const auto splitWorker = (exeDir / L"aila_runtime" / AILA_WORKER_FILE_NAME).lexically_normal();
    std::error_code ec;
    if (std::filesystem::is_regular_file(splitWorker, ec)) {
        return splitWorker;
    }
    const auto siblingWorker = (exeDir / AILA_WORKER_FILE_NAME).lexically_normal();
    if (std::filesystem::is_regular_file(siblingWorker, ec)) {
        return siblingWorker;
    }
    return {};
}

uint64_t ParseCliUnsigned(std::string_view text, uint64_t minimum, uint64_t maximum, std::string_view name) {
    uint64_t value = 0;
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), value);
    if (text.empty() || parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size() ||
        value < minimum || value > maximum) {
        throw std::invalid_argument("Invalid " + std::string(name) + " (expected integer in " +
                                    std::to_string(minimum) + ".." + std::to_string(maximum) + ")");
    }
    return value;
}

double ParseCliTemperature(std::string_view value) {
    if (value.empty() ||
        std::isspace(static_cast<unsigned char>(value.front())) ||
        std::isspace(static_cast<unsigned char>(value.back()))) {
        throw std::invalid_argument("Invalid --default-temperature");
    }
    const std::string copy(value);
    char* end = nullptr;
    const double parsed = std::strtod(copy.c_str(), &end);
    if (!end || *end != '\0' || !IsValidTemperature(parsed)) {
        throw std::invalid_argument("Invalid --default-temperature (expected finite number in 0..2)");
    }
    return parsed;
}

enum class CliArgKind { None, Required };

struct CliOptionDef {
    std::string_view flag;
    std::string_view alias;
    CliArgKind argKind;
    std::string_view label;
    std::string_view description;
};

constexpr CliOptionDef kCliOptions[] = {
    {"--help", "-h", CliArgKind::None, "--help, -h",
     "Show this help message and exit"},
    {"--model", {}, CliArgKind::Required, "--model PATH",
     "LLM (or single-modality) model directory"},
    {"--worker", {}, CliArgKind::Required, "--worker PATH",
     "Path to " AILA_WORKER_TEXT " (default: " AILA_SPLIT_WORKER_TEXT " or sibling " AILA_WORKER_TEXT ")"},
    {"--config", {}, CliArgKind::Required, "--config PATH",
     "Persistent JSON config file (default: aila-server.json beside " AILA_SERVER_TEXT ")"},
    {"--backend", {}, CliArgKind::Required, "--backend NAME",
     "auto (default: infer from --model), qwen3_nf4, qwen3_bf16, qwen35_nf4, qwen35_bf16, qwen4exp_nf4, muse_glimmer_mlx4, muse_glimmer_nf4, mistral_large5_mxfp4, dory2_bf16, dory2_mlx, diffusion_gemma_nf4, qwen3_asr, qwen3_forced_aligner, qwen3_tts, voxcpm2, yolo26"},
    {"--model-id", {}, CliArgKind::Required, "--model-id NAME",
     "HTTP model name (default: sanitized model directory name; fallback per backend)"},
    {"--asr-model", {}, CliArgKind::Required, "--asr-model PATH",
     "Co-host Qwen3-ASR model directory"},
    {"--align-model", {}, CliArgKind::Required, "--align-model PATH",
     "Co-host Qwen3-ForcedAligner model directory"},
    {"--tts-model", {}, CliArgKind::Required, "--tts-model PATH",
     "Co-host Qwen3-TTS model directory"},
    {"--yolo-model", {}, CliArgKind::Required, "--yolo-model PATH",
     "Co-host YOLO26 model directory"},
    {"--asr-max-seq", {}, CliArgKind::Required, "--asr-max-seq N",
     "Max sequence length for ASR worker, 32..262144 (4096)"},
    {"--align-max-seq", {}, CliArgKind::Required, "--align-max-seq N",
     "Max sequence length for ForcedAligner worker, 32..262144 (4096)"},
    {"--tts-max-seq", {}, CliArgKind::Required, "--tts-max-seq N",
     "Max sequence length for TTS worker, 32..262144 (4096)"},
    {"--kv-type", {}, CliArgKind::Required, "--kv-type TYPE",
     "auto (default), bf16, or int8 (qwen4exp_nf4 only)"},
    {"--llm-device-selector", {}, CliArgKind::Required, "--llm-device-selector VALUE",
     "ONEAPI_DEVICE_SELECTOR for the LLM worker process only (e.g. level_zero:0; empty = inherit)"},
    {"--media-device-selector", {}, CliArgKind::Required, "--media-device-selector VALUE",
     "ONEAPI_DEVICE_SELECTOR for ASR/align/TTS/YOLO worker processes only (e.g. level_zero:1; empty = inherit)"},
    {"--process-priority", {}, CliArgKind::Required, "--process-priority LEVEL",
     "Scheduling priority for server and child workers: normal (default), above_normal, high (or AILA_SERVER_PRIORITY env)"},
    {"--host", {}, CliArgKind::Required, "--host ADDR",
     "Listen address (127.0.0.1)"},
    {"--port", {}, CliArgKind::Required, "--port N",
     "Listen port, 1..65535 (8080)"},
    {"--cors-origin", {}, CliArgKind::Required, "--cors-origin VALUE",
     "CORS Allow-Origin header (none/off, origin URL, or * with --no-webui) (none)"},
    {"--api-key", {}, CliArgKind::Required, "--api-key VALUE",
     "Optional Bearer API key (or AILA_SERVER_API_KEY env; pass \"\" to disable)"},
    {"--log-level", {}, CliArgKind::Required, "--log-level LEVEL",
     "verbose, debug, info (default), warning, error"},
    {"--log-file", {}, CliArgKind::Required, "--log-file PATH",
     "Optional UTF-8 server log file sink"},
    {"--env", {}, CliArgKind::Required, "--env KEY=VALUE",
     "Set worker/runtime environment variable (repeatable)"},
    {"--no-webui", {}, CliArgKind::None, "--no-webui",
     "Disable built-in WebUI routes and /api/{config,logs,restart}"},
    {"--open", {}, CliArgKind::None, "--open",
     "Open WebUI in default browser once HTTP listener is bound"},
    {"--tui", {}, CliArgKind::None, "--tui",
     "Launch interactive Obsidian monochrome TUI monitor alongside HTTP server"},
    {"--tui-compact", {}, CliArgKind::None, "--tui-compact",
     "Start TUI monitor with compact 2-row bipolar header"},
    {"--tui-plain", {}, CliArgKind::None, "--tui-plain",
     "Start TUI monitor in plain ASCII mode without ANSI escapes"},
    {"--tui-seam", {}, CliArgKind::Required, "--tui-seam MODE",
     "TUI diagonal seam style: block (zero-gap), smooth (Nerd Powerline), tri"},
    {"--tui-refresh-ms", {}, CliArgKind::Required, "--tui-refresh-ms N",
     "TUI telemetry poll interval ms, 50..5000 (250)"},
    {"--attach", {}, CliArgKind::Required, "--attach URL",
     "Attach standalone TUI monitor to a running AilaServer HTTP URL"},
    {"--no-warmup", {}, CliArgKind::None, "--no-warmup",
     "Skip worker init warmup during startup"},
    {"--context", {}, CliArgKind::Required, "--context N",
     "Session context capacity, 32..1048576 (4096)"},
    {"--prefill-chunk-size", {}, CliArgKind::Required, "--prefill-chunk-size N",
     "Prefill tokens per scheduler step, 1..8192 (8192 for qwen4exp_nf4, 512 otherwise)"},
    {"--mtp", "--no-mtp", CliArgKind::None, "--mtp / --no-mtp",
     "Enable or disable speculative MTP decoding (or --mtp=auto|on|off) (auto)"},
    {"--mtp-max-context", {}, CliArgKind::Required, "--mtp-max-context N",
     "Maximum context tracked by MTP, 2..1048576 (262144)"},
    {"--cpu-threads", {}, CliArgKind::Required, "--cpu-threads N",
     "Global CPU worker thread limit across heterogeneous backends, 1..18 (auto)"},
    {"--vram-reserve-mb", {}, CliArgKind::Required, "--vram-reserve-mb N",
     "Global VRAM headroom reserve in MiB across all backends, 0..65536 (backend default)"},
    {"--host-ram-budget-mb", {}, CliArgKind::Required, "--host-ram-budget-mb N",
     "Global host RAM budget cap in MiB for offloaded arenas, 0..1048576 (0 = auto)"},
    {"--gpu-layers", {}, CliArgKind::Required, "--gpu-layers N",
     "Global GPU-resident layer count override for layer-split backends, 0..512 (auto)"},
    {"--ple-host-ram", "--no-ple-host-ram", CliArgKind::None, "--ple-host-ram / --no-ple-host-ram",
     "Offload Qwen4Exp PLE N-gram lookup table into host RAM (off)"},
    {"--dflash2-model", {}, CliArgKind::Required, "--dflash2-model PATH",
     "Opt-in DFlash 2 speculative drafter directory (greedy & lossless sampling)"},
    {"--dflash2-quant", {}, CliArgKind::Required, "--dflash2-quant MODE",
     "DFlash 2 drafter weight precision: nf4/q2 (default), bf16, q1, q3"},
    {"--dflash2-gpu-codebooks", "--no-dflash2-gpu-codebooks", CliArgKind::None, "--dflash2-gpu-codebooks / --no-dflash2-gpu-codebooks",
     "Keep DFlash 2 selector codebooks in VRAM instead of host RAM (off)"},
    {"--dp-devices", {}, CliArgKind::Required, "--dp-devices SPEC",
     "Data-parallel multi-worker GPU list (e.g. 0,1 or level_zero:0,level_zero:1; spawns one LLM worker per entry with --sessions slots each)"},
    {"--pd-prefill-devices", {}, CliArgKind::Required, "--pd-prefill-devices SPEC",
     "PD disaggregation Prefill-worker GPU list (e.g. 0 or level_zero:0; pair with --pd-decode-devices)"},
    {"--pd-decode-devices", {}, CliArgKind::Required, "--pd-decode-devices SPEC",
     "PD disaggregation Decode-worker GPU list (e.g. 1 or level_zero:1; pair with --pd-prefill-devices)"},
    {"--pd-min-prefill-tokens", {}, CliArgKind::Required, "--pd-min-prefill-tokens N",
     "Smart hybrid routing threshold for PD disaggregation: uncached prompt tokens >= N offload to P-worker (256)"},
    {"--pp-devices", {}, CliArgKind::Required, "--pp-devices IDS",
     "Multi-GPU pipeline parallelism device list for Qwen4Exp (e.g. 0,1)"},
    {"--pp-split", {}, CliArgKind::Required, "--pp-split LAYERS",
     "Optional per-stage layer split for --pp-devices (e.g. 20,20)"},
    {"--pp-prefill-micro-chunk", {}, CliArgKind::Required, "--pp-prefill-micro-chunk N",
     "Prefill micro-chunk size for PP double-buffered pipelining, 0=off (auto)"},
    {"--reuse-sessions", {}, CliArgKind::Required, "--reuse-sessions 0|1",
     "Reuse exact completed token prefixes, 0/1 (1)"},
    {"--sessions", {}, CliArgKind::Required, "--sessions N",
     "Concurrent request slots, 1..8 (4; up to 8 for multi-GPU PP)"},
    {"--cache-ram-mb", {}, CliArgKind::Required, "--cache-ram-mb N",
     "State cache host-RAM budget in MiB, 0..1048576 (8192)"},
    {"--cache-disk-mb", {}, CliArgKind::Required, "--cache-disk-mb N",
     "State cache disk persistence budget in MiB, 0..1048576 (16384)"},
    {"--cache-disk-min-tokens", {}, CliArgKind::Required, "--cache-disk-min-tokens N",
     "Minimum cached tokens for normal disk persistence, 0..1048576 (32768)"},
    {"--cache-dir", {}, CliArgKind::Required, "--cache-dir PATH",
     "State cache disk persistence directory (default: state-cache beside aila-server.json)"},
    {"--vram-yield-auto-resume", {}, CliArgKind::Required, "--vram-yield-auto-resume 0|1",
     "Auto-resume workers on inference when suspended without an active lease, 0/1 (1)"},
    {"--decode-batch-size", {}, CliArgKind::Required, "--decode-batch-size N",
     "Compatible decode rows, 1..4 and <= sessions (4)"},
    {"--max-new-tokens", {}, CliArgKind::Required, "--max-new-tokens N",
     "Per-request generation limit, 0/auto (= context - 1) or 1..1048576 (auto)"},
    {"--default-temperature", {}, CliArgKind::Required, "--default-temperature N",
     "Default temperature when omitted, 0..2 (0.6)"},
    {"--max-body-bytes", {}, CliArgKind::Required, "--max-body-bytes N",
     "Request body & rendered prompt limit, 0/auto or 65536..33554432 (auto)"},
    {"--max-output-bytes", {}, CliArgKind::Required, "--max-output-bytes N",
     "Per-request serialized output limit, 0/auto or 4096..268435456 (auto)"},
    {"--max-device-bytes", {}, CliArgKind::Required, "--max-device-bytes N",
     "Worker explicit USM device ceiling (0=unlimited)"},
    {"--max-pinned-host-bytes", {}, CliArgKind::Required, "--max-pinned-host-bytes N",
     "Worker pinned host ceiling (0=unlimited)"},
    {"--max-session-host-bytes", {}, CliArgKind::Required, "--max-session-host-bytes N",
     "Total Session host mirror payload (0=unlimited)"},
    {"--memory-sample-ms", {}, CliArgKind::Required, "--memory-sample-ms N",
     "Runtime USM samples, 0=off or 100..60000 (0)"},
    {"--stream-buffer-bytes", {}, CliArgKind::Required, "--stream-buffer-bytes N",
     "Trantor pending output gate, 32768..16777216 (524288)"},
    {"--stream-stall-ms", {}, CliArgKind::Required, "--stream-stall-ms N",
     "Slow-client SSE stall timeout ms, 100..300000 (30000)"},
    {"--request-timeout-ms", {}, CliArgKind::Required, "--request-timeout-ms N",
     "Per-request inactivity timeout ms, 0=unlimited or 1000..86400000 (0)"},
    {"--shutdown-file", {}, CliArgKind::Required, "--shutdown-file PATH",
     "Shut down when this file appears"},
    {"--report", {}, CliArgKind::Required, "--report PATH",
     "Write bounded final metrics as JSON"},
};

const CliOptionDef* FindCliOption(std::string_view name) noexcept {
    for (const auto& def : kCliOptions) {
        if (def.flag == name || (!def.alias.empty() && def.alias == name)) {
            return &def;
        }
    }
    return nullptr;
}

std::string NormalizeSavedPathField(bool presentInFile, const std::string& fileValue,
                                    const std::filesystem::path& activeNormalized) {
    if (!presentInFile) {
        return activeNormalized.u8string();
    }
    if (fileValue.empty()) {
        return {};
    }
    std::error_code ec;
    const auto fileAbs = std::filesystem::absolute(std::filesystem::u8path(fileValue), ec);
    const auto fileNorm = (ec ? std::filesystem::u8path(fileValue) : fileAbs).lexically_normal();
    if (!activeNormalized.empty() && fileNorm == activeNormalized) {
        return activeNormalized.u8string();
    }
    return fileValue;
}

} // namespace

bool TryApplyNoValueCliFlag(std::string_view name, ServerOptions& options, ConfigPresence& cliProvided) noexcept {
    if (name == "--mtp") { options.mtp = "on"; cliProvided.mtp = true; return true; }
    if (name == "--no-mtp") { options.mtp = "off"; cliProvided.mtp = true; return true; }
    if (name == "--no-webui") { options.enableWebUi = false; cliProvided.enableWebUi = true; return true; }
    if (name == "--no-warmup") { options.warmup = false; cliProvided.warmup = true; return true; }
    if (name == "--open") { options.openBrowser = true; return true; }
    if (name == "--tui") { options.tui = true; return true; }
    if (name == "--tui-compact") { options.tuiCompact = true; return true; }
    if (name == "--tui-plain") { options.tuiPlain = true; return true; }
    return false;
}

bool TryApplyValueCliFlag(std::string_view name, std::string_view value,
                          ServerOptions& options, ConfigPresence& cliProvided) {
    if (name == "--cors-origin") {
        if (!IsValidCorsOrigin(value)) {
            throw std::invalid_argument("Invalid --cors-origin");
        }
        options.corsOrigin = std::string(value);
        cliProvided.corsOrigin = true;
        return true;
    }
    if (name == "--api-key") {
        if (!IsValidApiKey(value)) {
            throw std::invalid_argument("Invalid --api-key");
        }
        options.apiKey = std::string(value);
        cliProvided.apiKey = true;
        return true;
    }
    return false;
}

std::string ServerCliUsage() {
    std::string out =
        "AilaServer --model <model_dir> [--worker <" AILA_WORKER_TEXT ">] [options]\n"
        "AilaServer top [http://host:port] [--api-key KEY] [--tui-compact] [--tui-plain]\n"
        "  Value flags accept \"--<option> value\" and \"--<option>=value\"; multimodal-only mode uses --asr-model/--align-model/--tts-model/--yolo-model.\n";
    constexpr size_t kLabelWidth = 28;
    for (const auto& def : kCliOptions) {
        out += "  ";
        out += def.label;
        if (def.label.size() < kLabelWidth) {
            out.append(kLabelWidth - def.label.size(), ' ');
        } else {
            out.push_back(' ');
        }
        out += def.description;
        out.push_back('\n');
    }
    out += "Ctrl+C stops admission, cancels requests, and shuts down Worker.\n";
    return out;
}

CliParseResult ParseServerCliArgs(const std::vector<std::string>& args, ServerOptions& options) {
    CliParseResult result;
    for (size_t index = 0; index < args.size(); ++index) {
        const std::string_view arg(args[index]);
        std::string_view name = arg;
        std::string_view inlineValue;
        bool hasInlineValue = false;
        if (arg.size() > 2 && arg[0] == '-' && arg[1] == '-') {
            const size_t eq = arg.find('=');
            if (eq != std::string_view::npos) {
                name = arg.substr(0, eq);
                inlineValue = arg.substr(eq + 1);
                hasInlineValue = true;
            }
        }

        const CliOptionDef* def = FindCliOption(name);
        if (!def) {
            throw std::invalid_argument("Unknown option " + std::string(name));
        }

        if (def->flag == "--help") {
            if (hasInlineValue) {
                throw std::invalid_argument("Option " + std::string(name) + " does not accept a value");
            }
            result.helpRequested = true;
            return result;
        }

        if (def->argKind == CliArgKind::None) {
            if (hasInlineValue) {
                if (name == "--mtp") {
                    if (!IsValidMtpMode(inlineValue)) {
                        throw std::invalid_argument("Invalid --mtp (expected auto, on or off)");
                    }
                    options.mtp = std::string(inlineValue);
                    result.cliProvided.mtp = true;
                    continue;
                }
                if (name == "--dflash2-gpu-codebooks") {
                    if (inlineValue == "1" || inlineValue == "on" || inlineValue == "true") {
                        result.cliEnvOverrides["AILA_DFLASH2_GPU_CODEBOOKS"] = "1";
                        result.cliProvided.env = true;
                        continue;
                    }
                    if (inlineValue == "0" || inlineValue == "off" || inlineValue == "false") {
                        result.cliEnvOverrides["AILA_DFLASH2_GPU_CODEBOOKS"] = "0";
                        result.cliProvided.env = true;
                        continue;
                    }
                    throw std::invalid_argument("Invalid --dflash2-gpu-codebooks (expected on/off or 1/0)");
                }
                if (name == "--ple-host-ram") {
                    if (inlineValue == "1" || inlineValue == "on" || inlineValue == "true") {
                        result.cliEnvOverrides["AILA_Q4E_PLE_HOST_RAM"] = "1";
                        result.cliProvided.env = true;
                        continue;
                    }
                    if (inlineValue == "0" || inlineValue == "off" || inlineValue == "false") {
                        result.cliEnvOverrides["AILA_Q4E_PLE_HOST_RAM"] = "0";
                        result.cliProvided.env = true;
                        continue;
                    }
                    throw std::invalid_argument("Invalid --ple-host-ram (expected on/off or 1/0)");
                }
                throw std::invalid_argument("Option " + std::string(name) + " does not accept a value");
            }
            if (name == "--ple-host-ram") {
                result.cliEnvOverrides["AILA_Q4E_PLE_HOST_RAM"] = "1";
                result.cliProvided.env = true;
                continue;
            }
            if (name == "--no-ple-host-ram") {
                result.cliEnvOverrides["AILA_Q4E_PLE_HOST_RAM"] = "0";
                result.cliProvided.env = true;
                continue;
            }
            if (name == "--dflash2-gpu-codebooks") {
                result.cliEnvOverrides["AILA_DFLASH2_GPU_CODEBOOKS"] = "1";
                result.cliProvided.env = true;
                continue;
            }
            if (name == "--no-dflash2-gpu-codebooks") {
                result.cliEnvOverrides["AILA_DFLASH2_GPU_CODEBOOKS"] = "0";
                result.cliProvided.env = true;
                continue;
            }
            (void)TryApplyNoValueCliFlag(name, options, result.cliProvided);
            continue;
        }

        std::string_view value;
        if (hasInlineValue) {
            value = inlineValue;
        } else {
            if (index + 1 >= args.size()) {
                throw std::invalid_argument("Missing value for " + std::string(name));
            }
            value = args[++index];
        }

        if (TryApplyValueCliFlag(name, value, options, result.cliProvided)) continue;

        if (name == "--worker") {
            if (value.empty()) throw std::invalid_argument("Invalid --worker (path cannot be empty)");
            options.workerExecutable = std::filesystem::u8path(std::string(value));
        } else if (name == "--config") {
            if (value.empty()) throw std::invalid_argument("Invalid --config");
            result.cliConfigPath = std::filesystem::u8path(std::string(value));
            result.configProvided = true;
        } else if (name == "--model") {
            options.modelDirectory = std::filesystem::u8path(std::string(value));
            result.cliProvided.model = true;
        } else if (name == "--asr-model") {
            options.asrModelDirectory = std::filesystem::u8path(std::string(value));
            result.cliProvided.asrModel = true;
        } else if (name == "--align-model") {
            options.alignModelDirectory = std::filesystem::u8path(std::string(value));
            result.cliProvided.alignModel = true;
        } else if (name == "--tts-model") {
            options.ttsModelDirectory = std::filesystem::u8path(std::string(value));
            result.cliProvided.ttsModel = true;
        } else if (name == "--yolo-model") {
            options.yoloModelDirectory = std::filesystem::u8path(std::string(value));
            result.cliProvided.yoloModel = true;
        } else if (name == "--asr-max-seq") {
            options.asrMaxSeq = static_cast<uint32_t>(ParseCliUnsigned(value, 32, 262144, name));
            result.cliProvided.asrMaxSeq = true;
        } else if (name == "--align-max-seq") {
            options.alignMaxSeq = static_cast<uint32_t>(ParseCliUnsigned(value, 32, 262144, name));
            result.cliProvided.alignMaxSeq = true;
        } else if (name == "--tts-max-seq") {
            options.ttsMaxSeq = static_cast<uint32_t>(ParseCliUnsigned(value, 32, 262144, name));
            result.cliProvided.ttsMaxSeq = true;
        } else if (name == "--log-level") {
            const auto parsedLevel = TryParseLogLevel(value);
            if (!parsedLevel) throw std::invalid_argument("Invalid --log-level: " + std::string(value));
            options.logLevel = CanonicalLogLevelName(*parsedLevel);
            result.cliProvided.logLevel = true;
        } else if (name == "--log-file") {
            options.logFile = std::filesystem::u8path(std::string(value));
            result.cliProvided.logFile = true;
        } else if (name == "--env") {
            const auto eq = value.find('=');
            if (eq == std::string_view::npos || eq == 0) {
                throw std::invalid_argument("Invalid --env (expected KEY=VALUE): " + std::string(value));
            }
            const std::string envKey(value.substr(0, eq));
            const std::string envVal(value.substr(eq + 1));
            if (!IsValidEnvKey(envKey)) {
                throw std::invalid_argument("Invalid --env key: " + envKey);
            }
            if (!IsValidEnvValue(envVal)) {
                throw std::invalid_argument("Invalid --env value for: " + envKey);
            }
            result.cliEnvOverrides[envKey] = envVal;
            result.cliProvided.env = true;
        } else if (name == "--backend") {
            options.configuredBackend = std::string(value);
            result.cliProvided.backend = true;
        } else if (name == "--kv-type") {
            options.configuredKvType = std::string(value);
            result.cliProvided.kvType = true;
        } else if (name == "--llm-device-selector") {
            if (!IsValidDeviceSelector(value)) {
                throw std::invalid_argument("Invalid --llm-device-selector (expected a ONEAPI_DEVICE_SELECTOR value without whitespace)");
            }
            options.llmDeviceSelector = std::string(value);
            result.cliProvided.llmDeviceSelector = true;
        } else if (name == "--media-device-selector") {
            if (!IsValidDeviceSelector(value)) {
                throw std::invalid_argument("Invalid --media-device-selector (expected a ONEAPI_DEVICE_SELECTOR value without whitespace)");
            }
            options.mediaDeviceSelector = std::string(value);
            result.cliProvided.mediaDeviceSelector = true;
        } else if (name == "--process-priority") {
            if (!IsValidProcessPriority(value)) {
                throw std::invalid_argument("--process-priority must be normal, above_normal or high");
            }
            options.processPriority = std::string(value);
            result.cliProvided.processPriority = true;
        } else if (name == "--model-id") {
            if (!IsValidModelId(value)) {
                throw std::invalid_argument("--model-id must contain 1..128 ASCII model-name characters");
            }
            options.modelId = std::string(value);
            result.cliProvided.modelId = true;
        } else if (name == "--host") {
            if (!IsValidHost(value)) throw std::invalid_argument("Invalid --host");
            options.host = std::string(value);
            result.cliProvided.host = true;
        } else if (name == "--port") {
            options.port = static_cast<uint16_t>(ParseCliUnsigned(value, 1, 65535, name));
            result.cliProvided.port = true;
        } else if (name == "--context") {
            options.contextTokens = static_cast<uint32_t>(ParseCliUnsigned(value, 32, 1048576, name));
            result.cliProvided.context = true;
        } else if (name == "--prefill-chunk-size") {
            options.prefillChunkSize = static_cast<uint32_t>(ParseCliUnsigned(value, 1, 16384, name));
            result.cliProvided.prefillChunkSize = true;
        } else if (name == "--mtp-max-context") {
            options.mtpMaxContext = static_cast<uint32_t>(ParseCliUnsigned(value, 2, 1048576, name));
            result.cliProvided.mtpMaxContext = true;
        } else if (name == "--cpu-threads") {
            const uint64_t threads = ParseCliUnsigned(value, 1, 18, name);
            result.cliEnvOverrides["AILA_CPU_THREADS"] = std::to_string(threads);
            result.cliProvided.env = true;
        } else if (name == "--vram-reserve-mb") {
            const uint64_t reserveMb = ParseCliUnsigned(value, 0, 65536, name);
            result.cliEnvOverrides["AILA_VRAM_RESERVE_MB"] = std::to_string(reserveMb);
            result.cliProvided.env = true;
        } else if (name == "--host-ram-budget-mb") {
            const uint64_t budgetMb = ParseCliUnsigned(value, 0, 1048576, name);
            result.cliEnvOverrides["AILA_HOST_RAM_BUDGET_MB"] = std::to_string(budgetMb);
            result.cliProvided.env = true;
        } else if (name == "--gpu-layers") {
            const uint64_t layers = ParseCliUnsigned(value, 0, 512, name);
            result.cliEnvOverrides["AILA_GPU_LAYERS"] = std::to_string(layers);
            result.cliProvided.env = true;
        } else if (name == "--dflash2-model") {
            if (value.empty()) {
                throw std::invalid_argument("--dflash2-model must not be empty");
            }
            result.cliEnvOverrides["AILA_DFLASH2_MODEL"] = std::string(value);
            result.cliProvided.env = true;
        } else if (name == "--dflash2-quant") {
            std::string ql(value);
            std::transform(ql.begin(), ql.end(), ql.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
            if (ql != "nf4" && ql != "bf16" && ql != "q0" && ql != "q1" && ql != "q2" && ql != "q3" &&
                ql != "q4" && ql != "q5" && ql != "int4sym" && ql != "int4sym-fc" &&
                ql != "int4sym-all" && ql != "int4sym-all-linear" &&
                ql != "mlx2" && ql != "mlx3" && ql != "mlx4" && ql != "mlx4-all" && ql != "mlx4-all-linear" &&
                ql != "mlx5" && ql != "mlx6" && ql != "mlx8") {
                throw std::invalid_argument(
                    "Invalid --dflash2-quant (expected nf4, bf16, q1..q5, int4sym, int4sym-all, mlx2, mlx3, mlx4, mlx4-all, mlx5, mlx6 or mlx8)");
            }
            result.cliEnvOverrides["AILA_DFLASH2_QUANT"] = std::string(value);
            result.cliProvided.env = true;
        } else if (name == "--dp-devices") {
            (void)ParseDpDeviceSelectors(value);
            options.dpDevices = std::string(value);
            result.cliProvided.dpDevices = true;
        } else if (name == "--pd-prefill-devices") {
            (void)ParsePdDeviceSelectors(value, "--pd-prefill-devices");
            options.pdPrefillDevices = std::string(value);
            result.cliProvided.pdPrefillDevices = true;
        } else if (name == "--pd-decode-devices") {
            (void)ParsePdDeviceSelectors(value, "--pd-decode-devices");
            options.pdDecodeDevices = std::string(value);
            result.cliProvided.pdDecodeDevices = true;
        } else if (name == "--pd-min-prefill-tokens") {
            options.pdMinPrefillTokens = static_cast<uint32_t>(ParseCliUnsigned(value, 1, 262144, name));
            result.cliProvided.pdMinPrefillTokens = true;
        } else if (name == "--pp-devices") {
            if (value.empty()) {
                throw std::invalid_argument("--pp-devices must not be empty (e.g. 0,1)");
            }
            std::vector<int> parsed;
            std::string err;
            if (!aila::pipeline::PipelineConfig::ParseDeviceList(value, parsed, &err)) {
                throw std::invalid_argument("Invalid --pp-devices list: " + std::string(value) + " (" + err + ")");
            }
            if (parsed.size() < 2) {
                throw std::invalid_argument("--pp-devices requires at least 2 comma-separated GPU indices (e.g. 0,1)");
            }
            result.cliEnvOverrides["AILA_PP_DEVICES"] = std::string(value);
            result.cliProvided.env = true;
        } else if (name == "--pp-split") {
            if (value.empty()) {
                throw std::invalid_argument("--pp-split must not be empty (e.g. 20,20)");
            }
            std::vector<int> parsed;
            std::string err;
            if (!aila::pipeline::PipelineConfig::ParseSplitList(value, parsed, &err)) {
                throw std::invalid_argument("Invalid --pp-split list: " + std::string(value) + " (" + err + ")");
            }
            if (parsed.size() < 2) {
                throw std::invalid_argument("--pp-split requires at least 2 comma-separated positive layer counts (e.g. 20,20)");
            }
            result.cliEnvOverrides["AILA_PP_SPLIT"] = std::string(value);
            result.cliProvided.env = true;
        } else if (name == "--pp-prefill-micro-chunk") {
            const uint64_t mc = ParseCliUnsigned(value, 0, 65536, name);
            result.cliEnvOverrides["AILA_PP_PREFILL_MICRO_CHUNK"] = std::to_string(mc);
            result.cliProvided.env = true;
        } else if (name == "--reuse-sessions") {
            options.reuseSessions = ParseCliUnsigned(value, 0, 1, name) != 0;
            result.cliProvided.reuseSessions = true;
        } else if (name == "--sessions") {
            options.maxSessions = static_cast<uint32_t>(ParseCliUnsigned(value, 1, 8, name));
            result.cliProvided.sessions = true;
        } else if (name == "--decode-batch-size") {
            options.maxDecodeBatchSize = static_cast<uint32_t>(ParseCliUnsigned(value, 1, 4, name));
            result.cliProvided.decodeBatchSize = true;
        } else if (name == "--cache-ram-mb") {
            options.cacheRamMb = ParseCliUnsigned(value, 0, 1048576, name);
            result.cliProvided.cacheRamMb = true;
        } else if (name == "--cache-disk-mb") {
            options.cacheDiskMb = ParseCliUnsigned(value, 0, 1048576, name);
            result.cliProvided.cacheDiskMb = true;
        } else if (name == "--cache-disk-min-tokens") {
            options.cacheDiskMinTokens = ParseCliUnsigned(value, 0, 1048576, name);
            result.cliProvided.cacheDiskMinTokens = true;
        } else if (name == "--cache-dir") {
            if (value.empty()) throw std::invalid_argument("Invalid --cache-dir (path cannot be empty)");
            options.cacheDir = std::filesystem::u8path(std::string(value));
            result.cliProvided.cacheDir = true;
        } else if (name == "--vram-yield-auto-resume") {
            if (value == "1" || value == "on" || value == "true" || value == "yes") {
                options.vramYieldAutoResume = true;
            } else if (value == "0" || value == "off" || value == "false" || value == "no") {
                options.vramYieldAutoResume = false;
            } else {
                throw std::invalid_argument("Invalid --vram-yield-auto-resume (expected 0|1|on|off|true|false)");
            }
            result.cliProvided.vramYieldAutoResume = true;
        } else if (name == "--max-new-tokens") {
            if (value == "auto") {
                options.maxNewTokens = 0;
            } else {
                options.maxNewTokens = static_cast<uint32_t>(
                    ParseCliUnsigned(value, 0, kMaxConfiguredMaxNewTokens, name));
            }
            result.cliProvided.maxNewTokens = true;
        } else if (name == "--default-temperature") {
            options.defaultTemperature = ParseCliTemperature(value);
            result.cliProvided.defaultTemperature = true;
        } else if (name == "--max-body-bytes") {
            if (value == "auto") {
                options.maxBodyBytes = 0;
            } else {
                const uint64_t parsed = ParseCliUnsigned(value, 0, kMaxBodyBytes, name);
                if (parsed != 0 && parsed < kMinBodyBytes) {
                    throw std::invalid_argument(
                        "Invalid --max-body-bytes (expected 0/auto or " +
                        std::to_string(kMinBodyBytes) + ".." + std::to_string(kMaxBodyBytes) + ")");
                }
                options.maxBodyBytes = static_cast<size_t>(parsed);
            }
            result.cliProvided.maxBodyBytes = true;
        } else if (name == "--max-output-bytes") {
            if (value == "auto") {
                options.maxOutputBytes = 0;
            } else {
                const uint64_t parsed = ParseCliUnsigned(value, 0, kMaxOutputBytes, name);
                if (parsed != 0 && parsed < kMinOutputBytes) {
                    throw std::invalid_argument(
                        "Invalid --max-output-bytes (expected 0/auto or " +
                        std::to_string(kMinOutputBytes) + ".." + std::to_string(kMaxOutputBytes) + ")");
                }
                options.maxOutputBytes = static_cast<size_t>(parsed);
            }
            result.cliProvided.maxOutputBytes = true;
        } else if (name == "--max-device-bytes") {
            options.maxDeviceBytes = ParseCliUnsigned(value, 0, (std::numeric_limits<uint64_t>::max)(), name);
            result.cliProvided.maxDeviceBytes = true;
        } else if (name == "--max-pinned-host-bytes") {
            options.maxPinnedHostBytes = ParseCliUnsigned(value, 0, (std::numeric_limits<uint64_t>::max)(), name);
            result.cliProvided.maxPinnedHostBytes = true;
        } else if (name == "--max-session-host-bytes") {
            options.maxSessionHostBytes = ParseCliUnsigned(value, 0, (std::numeric_limits<uint64_t>::max)(), name);
            result.cliProvided.maxSessionHostBytes = true;
        } else if (name == "--memory-sample-ms") {
            const uint64_t ms = ParseCliUnsigned(value, 0, 60000, name);
            if (!IsValidMemorySampleMs(ms)) {
                throw std::invalid_argument("Invalid --memory-sample-ms (expected 0 or 100..60000)");
            }
            options.memorySampleInterval = std::chrono::milliseconds(ms);
            result.cliProvided.memorySampleMs = true;
        } else if (name == "--stream-buffer-bytes") {
            options.streamBufferBytes = static_cast<size_t>(
                ParseCliUnsigned(value, kMinStreamBufferBytes, kMaxStreamBufferBytes, name));
            result.cliProvided.streamBufferBytes = true;
        } else if (name == "--stream-stall-ms") {
            options.streamStallTimeout = std::chrono::milliseconds(
                ParseCliUnsigned(value, kMinStreamStallMs, kMaxStreamStallMs, name));
            result.cliProvided.streamStallMs = true;
        } else if (name == "--request-timeout-ms") {
            const uint64_t parsed = ParseCliUnsigned(value, 0, kMaxRequestTimeoutMs, name);
            if (!IsValidRequestTimeoutMs(parsed)) {
                throw std::invalid_argument(
                    "Invalid --request-timeout-ms (expected 0 or " +
                    std::to_string(kMinRequestTimeoutMs) + ".." + std::to_string(kMaxRequestTimeoutMs) + ")");
            }
            options.requestTimeout = std::chrono::milliseconds(parsed);
            result.cliProvided.requestTimeoutMs = true;
        } else if (name == "--shutdown-file") {
            if (value.empty()) throw std::invalid_argument("Invalid --shutdown-file");
            options.shutdownFile = std::filesystem::u8path(std::string(value));
        } else if (name == "--report") {
            if (value.empty()) throw std::invalid_argument("Invalid --report");
            options.reportFile = std::filesystem::u8path(std::string(value));
        } else if (name == "--tui-seam") {
            if (value != "block" && value != "smooth" && value != "powerline" && value != "tri" && value != "triangle") {
                throw std::invalid_argument("Invalid --tui-seam (expected block, smooth, or tri)");
            }
            options.tuiSeam = std::string(value);
        } else if (name == "--tui-refresh-ms") {
            options.tuiRefreshMs = static_cast<int>(ParseCliUnsigned(value, 50, 5000, name));
        } else if (name == "--attach") {
            if (value.empty()) throw std::invalid_argument("Invalid --attach URL");
            options.attachUrl = std::string(value);
        } else {
            throw std::invalid_argument("Unknown option " + std::string(name));
        }
    }
    return result;
}

CliParseResult ParseServerCliArgs(int argc, const char* const* argv, ServerOptions& options) {
    std::vector<std::string> args;
    if (argc > 1 && argv != nullptr) {
        args.reserve(static_cast<size_t>(argc - 1));
        for (int index = 1; index < argc; ++index) {
            args.emplace_back(argv[index] ? argv[index] : "");
        }
    }
    return ParseServerCliArgs(args, options);
}

void ResolveServerStartupOptions(const CliParseResult& parsed, ServerOptions& options) {
    const ConfigPresence& cliProvided = parsed.cliProvided;
    if (!options.attachUrl.empty()) {
        if (!cliProvided.apiKey) {
            if (const auto envKey = ReadProcessEnvUtf8("AILA_SERVER_API_KEY"); envKey && !envKey->empty()) {
                if (!IsValidApiKey(*envKey)) {
                    throw std::invalid_argument("Invalid AILA_SERVER_API_KEY");
                }
                options.apiKey = *envKey;
            }
        }
        return;
    }

    options.configFile = parsed.configProvided ? parsed.cliConfigPath : DefaultConfigPath();
    options.configFile = std::filesystem::absolute(options.configFile).lexically_normal();

    PersistentServerConfig fileConfig;
    ConfigPresence filePresence;
    {
        std::error_code ec;
        if (std::filesystem::exists(options.configFile, ec)) {
            if (ec || !std::filesystem::is_regular_file(options.configFile, ec)) {
                throw std::invalid_argument("Config path exists but is not a regular file: " + options.configFile.u8string());
            }
            LoadConfigFile(options.configFile, fileConfig, filePresence);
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
            if (!cliProvided.backend && filePresence.backend) options.configuredBackend = fileConfig.restartRequired.backend;
            if (!cliProvided.kvType && filePresence.kvType) options.configuredKvType = fileConfig.restartRequired.kvType;
            if (!cliProvided.llmDeviceSelector && filePresence.llmDeviceSelector && !fileConfig.restartRequired.llmDeviceSelector.empty()) options.llmDeviceSelector = fileConfig.restartRequired.llmDeviceSelector;
            if (!cliProvided.dpDevices && filePresence.dpDevices && !fileConfig.restartRequired.dpDevices.empty()) options.dpDevices = fileConfig.restartRequired.dpDevices;
            if (!cliProvided.pdPrefillDevices && filePresence.pdPrefillDevices && !fileConfig.restartRequired.pdPrefillDevices.empty()) options.pdPrefillDevices = fileConfig.restartRequired.pdPrefillDevices;
            if (!cliProvided.pdDecodeDevices && filePresence.pdDecodeDevices && !fileConfig.restartRequired.pdDecodeDevices.empty()) options.pdDecodeDevices = fileConfig.restartRequired.pdDecodeDevices;
            if (!cliProvided.pdMinPrefillTokens && filePresence.pdMinPrefillTokens) options.pdMinPrefillTokens = fileConfig.restartRequired.pdMinPrefillTokens;
            if (!cliProvided.mediaDeviceSelector && filePresence.mediaDeviceSelector && !fileConfig.restartRequired.mediaDeviceSelector.empty()) options.mediaDeviceSelector = fileConfig.restartRequired.mediaDeviceSelector;
            if (!cliProvided.processPriority && filePresence.processPriority) options.processPriority = fileConfig.restartRequired.processPriority;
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
            if (!cliProvided.cacheRamMb && filePresence.cacheRamMb) options.cacheRamMb = fileConfig.restartRequired.cacheRamMb;
            if (!cliProvided.cacheDiskMb && filePresence.cacheDiskMb) options.cacheDiskMb = fileConfig.restartRequired.cacheDiskMb;
            if (!cliProvided.cacheDiskMinTokens && filePresence.cacheDiskMinTokens) options.cacheDiskMinTokens = fileConfig.restartRequired.cacheDiskMinTokens;
            if (!cliProvided.cacheDir && filePresence.cacheDir && !fileConfig.restartRequired.cacheDir.empty()) {
                options.cacheDir = std::filesystem::u8path(fileConfig.restartRequired.cacheDir);
            }
            if (!cliProvided.vramYieldAutoResume && filePresence.vramYieldAutoResume) options.vramYieldAutoResume = fileConfig.restartRequired.vramYieldAutoResume;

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
    for (const auto& [k, v] : parsed.cliEnvOverrides) {
        options.env[k] = v;
    }
    if (options.env.size() > 256) {
        throw std::invalid_argument("Too many --env / config env entries (max 256)");
    }
    options.appliedEnvCount = ApplyStartupEnvOverrides(fileConfig.restartRequired.env, parsed.cliEnvOverrides);

    if (!cliProvided.logLevel && !filePresence.logLevel) {
        if (const auto envLog = ReadProcessEnvUtf8("AILA_LOG_LEVEL"); envLog && !envLog->empty()) {
            options.logLevel = CanonicalLogLevelName(aila::log_level_from_string(*envLog));
        }
    }
    if (const auto parsedLevel = TryParseLogLevel(options.logLevel)) {
        DefaultServerLog().SetLevel(*parsedLevel);
    }
    if (!cliProvided.apiKey && options.apiKey.empty()) {
        if (const auto envKey = ReadProcessEnvUtf8("AILA_SERVER_API_KEY"); envKey && !envKey->empty()) {
            if (!IsValidApiKey(*envKey)) {
                throw std::invalid_argument("Invalid AILA_SERVER_API_KEY");
            }
            options.apiKey = *envKey;
        }
    }

    if (!cliProvided.processPriority && !filePresence.processPriority) {
        if (const auto envPriority = ReadProcessEnvUtf8("AILA_SERVER_PRIORITY"); envPriority && !envPriority->empty()) {
            if (!IsValidProcessPriority(*envPriority)) {
                throw std::invalid_argument("Invalid AILA_SERVER_PRIORITY (expected normal, above_normal or high)");
            }
            options.processPriority = *envPriority;
        }
    }
    if (!IsValidProcessPriority(options.processPriority)) {
        throw std::invalid_argument("--process-priority must be normal, above_normal or high");
    }
    if (!IsValidHost(options.host)) {
        throw std::invalid_argument("Invalid --host");
    }
    if (options.port < 1) {
        throw std::invalid_argument("--port must be in 1..65535");
    }
    if (!IsValidCorsOrigin(options.corsOrigin)) {
        throw std::invalid_argument("Invalid --cors-origin");
    }
    if (options.enableWebUi && options.corsOrigin == "*") {
        throw std::invalid_argument(
            "Wildcard --cors-origin '*' cannot be used when WebUI is enabled; pass --no-webui or an explicit origin");
    }
    if (!IsValidApiKey(options.apiKey)) {
        throw std::invalid_argument("Invalid --api-key");
    }
    if (!IsValidTemperature(options.defaultTemperature)) {
        throw std::invalid_argument("Invalid --default-temperature");
    }
    if (options.contextTokens < 32 || options.contextTokens > 1048576) {
        throw std::invalid_argument("--context must be in 32..1048576");
    }
    if (options.prefillChunkSize < 1 || options.prefillChunkSize > 16384) {
        throw std::invalid_argument("--prefill-chunk-size must be in 1..16384");
    }
    if (options.maxSessions < 1 || options.maxSessions > 8) {
        throw std::invalid_argument("--sessions must be in 1..8");
    }
    if (!cliProvided.decodeBatchSize && !filePresence.decodeBatchSize &&
        options.maxDecodeBatchSize > options.maxSessions) {
        options.maxDecodeBatchSize = options.maxSessions;
    }
    if (options.maxDecodeBatchSize < 1 || options.maxDecodeBatchSize > 4 ||
        options.maxDecodeBatchSize > options.maxSessions) {
        throw std::invalid_argument("--decode-batch-size must be in 1..4 and <= --sessions");
    }
    if (!IsValidMtpMode(options.mtp)) {
        throw std::invalid_argument("--mtp must be auto, on or off");
    }
    if (options.mtpMaxContext < 2 || options.mtpMaxContext > 1048576) {
        throw std::invalid_argument("--mtp-max-context must be in 2..1048576");
    }
    if (!IsValidMemorySampleMs(static_cast<uint64_t>(options.memorySampleInterval.count()))) {
        throw std::invalid_argument("--memory-sample-ms must be 0 or 100..60000");
    }
    if (options.cacheRamMb > 1048576) throw std::invalid_argument("--cache-ram-mb must be in 0..1048576");
    if (options.cacheDiskMb > 1048576) throw std::invalid_argument("--cache-disk-mb must be in 0..1048576");
    if (options.cacheDiskMinTokens > 1048576) throw std::invalid_argument("--cache-disk-min-tokens must be in 0..1048576");
    if (!IsValidBackend(options.configuredBackend)) {
        throw std::invalid_argument(
            "--backend must be " + runtime::FormatBackendIdList(true, true));
    }

    if (options.tui && !options.enableWebUi) {
        throw std::invalid_argument("--tui cannot be combined with --no-webui (requires /api/{telemetry,logs,config})");
    }
    if (options.workerExecutable.empty()) {
        options.workerExecutable = DefaultWorkerExecutable();
    }
    if (options.modelDirectory.empty() && options.asrModelDirectory.empty() &&
        options.alignModelDirectory.empty() && options.ttsModelDirectory.empty() &&
        options.yoloModelDirectory.empty()) {
        throw std::invalid_argument("--model is required (pass --model PATH or --asr-model / --align-model / --tts-model / --yolo-model; run --help for details)");
    }
    if (options.workerExecutable.empty()) {
        throw std::invalid_argument(
            "--worker is required (auto-lookup checked " AILA_SPLIT_WORKER_TEXT " and " AILA_WORKER_TEXT " beside " AILA_SERVER_TEXT ")");
    }

    options.backend = options.configuredBackend;
    if (options.backend == "auto") {
        if (!options.modelDirectory.empty()) {
            std::error_code ec;
            if (!std::filesystem::is_directory(options.modelDirectory, ec)) {
                throw std::invalid_argument("Model directory does not exist: " + options.modelDirectory.u8string());
            }
            std::string inferDetail;
            const auto inferred = InferServerBackendFromModelDir(options.modelDirectory, &inferDetail);
            if (!inferred) {
                throw std::invalid_argument(
                    "Cannot auto-detect --backend from " + options.modelDirectory.u8string() +
                    (inferDetail.empty() ? "" : " (" + inferDetail + ")") +
                    "; pass --backend explicitly");
            }
            options.backend = *inferred;
            DefaultServerLog().Info("server",
                "Auto-detected backend=" + options.backend + " from " + options.modelDirectory.u8string() +
                (inferDetail.empty() ? "" : " (" + inferDetail + ")"));
            if (options.backend == "muse_glimmer_nf4" &&
                inferDetail.find("vision") != std::string::npos) {
                bool museVisionEnv = false;
#ifdef _WIN32
                char buf[16] = {};
                const DWORD len = GetEnvironmentVariableA(
                    "AILA_MUSE_VISION", buf, static_cast<DWORD>(sizeof(buf)));
                if (len > 0 && len < sizeof(buf)) {
                    museVisionEnv = (buf[0] == '1' || buf[0] == 't' || buf[0] == 'T' ||
                                     buf[0] == 'y' || buf[0] == 'Y');
                }
#else
                if (const char* v = std::getenv("AILA_MUSE_VISION")) {
                    museVisionEnv = (v[0] == '1' || v[0] == 't' || v[0] == 'T' ||
                                     v[0] == 'y' || v[0] == 'Y');
                }
#endif
                if (!museVisionEnv) {
                    DefaultServerLog().Info(
                        "server",
                        "Muse Glimmer: vision weights available; pass -Vision / AILA_MUSE_VISION=1 to enable image inputs");
                }
            }
        } else {
            const int mediaCount =
                (!options.asrModelDirectory.empty() ? 1 : 0) +
                (!options.alignModelDirectory.empty() ? 1 : 0) +
                (!options.ttsModelDirectory.empty() ? 1 : 0) +
                (!options.yoloModelDirectory.empty() ? 1 : 0);
            if (mediaCount == 1) {
                if (!options.asrModelDirectory.empty()) options.backend = "qwen3_asr";
                else if (!options.alignModelDirectory.empty()) options.backend = "qwen3_forced_aligner";
                else if (!options.ttsModelDirectory.empty()) {
                    const auto inferredTts = InferServerBackendFromModelDir(options.ttsModelDirectory);
                    options.backend = (inferredTts && *inferredTts == "voxcpm2") ? "voxcpm2" : "qwen3_tts";
                }
                else if (!options.yoloModelDirectory.empty()) options.backend = "yolo26";
            } else {
                options.backend = "multimodal";
            }
        }
    }

    const auto* resolvedBackend = runtime::FindBackend(options.backend);

    // Single-modality convenience: --backend <media> with --model PATH
    if (resolvedBackend != nullptr &&
        resolvedBackend->modality != runtime::BackendModality::Llm &&
        !options.modelDirectory.empty()) {
        auto assignSingleMedia = [&](std::filesystem::path& targetDir, const char* conflictFlag) {
            if (!targetDir.empty()) {
                throw std::invalid_argument(
                    std::string("Cannot specify both --model (backend ") + options.backend + ") and " + conflictFlag);
            }
            targetDir = std::move(options.modelDirectory);
            options.modelDirectory.clear();
        };
        switch (resolvedBackend->modality) {
            case runtime::BackendModality::Asr:
                assignSingleMedia(options.asrModelDirectory, "--asr-model");
                break;
            case runtime::BackendModality::Align:
                assignSingleMedia(options.alignModelDirectory, "--align-model");
                break;
            case runtime::BackendModality::Tts:
                assignSingleMedia(options.ttsModelDirectory, "--tts-model");
                break;
            case runtime::BackendModality::Vision:
                assignSingleMedia(options.yoloModelDirectory, "--yolo-model");
                break;
            case runtime::BackendModality::Llm:
                break;
        }
    }

    if (!cliProvided.prefillChunkSize && !filePresence.prefillChunkSize && resolvedBackend != nullptr) {
        options.prefillChunkSize = resolvedBackend->defaultPrefillChunkSize;
        if (options.backend == "muse_glimmer_nf4") {
            const auto ppDevicesOpt = [&]() -> std::optional<std::string> {
                if (const auto it = parsed.cliEnvOverrides.find("AILA_PP_DEVICES");
                    it != parsed.cliEnvOverrides.end() && !it->second.empty()) {
                    return it->second;
                }
                if (const auto it = options.env.find("AILA_PP_DEVICES"); it != options.env.end() && !it->second.empty()) {
                    return it->second;
                }
                return ReadProcessEnvUtf8("AILA_PP_DEVICES");
            }();
            const bool musePpPipeline =
                ppDevicesOpt.has_value() && ppDevicesOpt->find(',') != std::string::npos;
            options.prefillChunkSize = musePpPipeline ? 16384u : 8192u;
        }
    }
    {
        // Propagate --prefill-chunk-size / aila-server.json prefill_chunk_size to
        // the backend's prefill chunk env var while keeping explicit --env / config
        // env overrides higher precedence and avoiding synthetic pollution of options.env.
        const std::string legacyChunkEnv =
            (resolvedBackend != nullptr && !resolvedBackend->prefillChunkEnvVar.empty())
                ? std::string(resolvedBackend->prefillChunkEnvVar)
                : std::string("AILA_Q35_PREFILL_CHUNK");
        const bool explicitGlobalCli = parsed.cliEnvOverrides.count("AILA_PREFILL_CHUNK") > 0;
        const bool explicitGlobalFile = fileConfig.restartRequired.env.count("AILA_PREFILL_CHUNK") > 0;
        const bool explicitLegacyCli = parsed.cliEnvOverrides.count(legacyChunkEnv) > 0;
        const bool explicitLegacyFile = fileConfig.restartRequired.env.count(legacyChunkEnv) > 0;
        if (cliProvided.prefillChunkSize && !explicitGlobalCli && !explicitLegacyCli) {
            _putenv_s("AILA_PREFILL_CHUNK", std::to_string(options.prefillChunkSize).c_str());
        } else if (filePresence.prefillChunkSize && !explicitGlobalCli && !explicitGlobalFile &&
                   !explicitLegacyCli && !explicitLegacyFile) {
            _putenv_s("AILA_PREFILL_CHUNK", std::to_string(options.prefillChunkSize).c_str());
        }
    }
    if (!cliProvided.kvType && !filePresence.kvType) {
        if (const auto envKv = ReadProcessEnvUtf8("AILA_SERVER_KV_TYPE"); envKv && !envKv->empty()) {
            options.configuredKvType = *envKv;
        }
    }
    if (!IsValidKvType(options.configuredKvType)) {
        throw std::invalid_argument("--kv-type must be auto, bf16 or int8");
    }
    options.kvType = options.configuredKvType;
    if (options.kvType == "auto") {
        const auto envQuant = ReadProcessEnvUtf8("AILA_KV_QUANT");
        const auto envFmt = ReadProcessEnvUtf8("AILA_KV_QUANT_FORMAT");
        const bool envInt8 = envQuant && std::atoi(envQuant->c_str()) != 0 &&
            envFmt && (*envFmt == "int8" || *envFmt == "INT8");
        const bool supportsInt8Kv = resolvedBackend != nullptr && resolvedBackend->supportsInt8Kv;
        if (supportsInt8Kv && (options.contextTokens > 65536 || envInt8)) {
            options.kvType = "int8";
        } else {
            options.kvType = "bf16";
        }
    }
    if (options.kvType != "bf16" && options.kvType != "int8") {
        throw std::invalid_argument("--kv-type must be auto, bf16 or int8");
    }
    if (options.kvType == "int8" && (resolvedBackend == nullptr || !resolvedBackend->supportsInt8Kv)) {
        throw std::invalid_argument("--kv-type int8 is only supported by qwen4exp_nf4");
    }
    if (const auto flag = ReadProcessEnvUtf8("AILA_Q4E_TWO_CHAT_CACHE")) {
        options.twoChatCache = *flag == "1" || *flag == "true" || *flag == "on";
    }
    // With multiple retained sessions on 16GB A770, keeping full >=16K QSA KV caches
    // GPU-resident across 2..4 sessions (~488 MB/session) exhausts DXGI headroom and
    // triggers WDDM paging. Auto-enable QSA KV streaming (~165 MB/session) unless
    // explicitly configured by the user.
    const auto ppDevicesOpt = [&]() -> std::optional<std::string> {
        if (auto it = options.env.find("AILA_PP_DEVICES"); it != options.env.end() && !it->second.empty()) {
            return it->second;
        }
        return ReadProcessEnvUtf8("AILA_PP_DEVICES");
    }();
    if (!cliProvided.dpDevices && !filePresence.dpDevices && options.dpDevices.empty()) {
        if (const auto envDp = ReadProcessEnvUtf8("AILA_DP_DEVICES"); envDp && !envDp->empty()) {
            options.dpDevices = *envDp;
        }
    }
    if (!cliProvided.pdPrefillDevices && !filePresence.pdPrefillDevices && options.pdPrefillDevices.empty()) {
        if (const auto envP = ReadProcessEnvUtf8("AILA_PD_PREFILL_DEVICES"); envP && !envP->empty()) {
            options.pdPrefillDevices = *envP;
        }
    }
    if (!cliProvided.pdDecodeDevices && !filePresence.pdDecodeDevices && options.pdDecodeDevices.empty()) {
        if (const auto envD = ReadProcessEnvUtf8("AILA_PD_DECODE_DEVICES"); envD && !envD->empty()) {
            options.pdDecodeDevices = *envD;
        }
    }
    if (!cliProvided.pdMinPrefillTokens && !filePresence.pdMinPrefillTokens) {
        if (const auto envThr = ReadProcessEnvUtf8("AILA_PD_MIN_PREFILL_TOKENS"); envThr && !envThr->empty()) {
            options.pdMinPrefillTokens = static_cast<uint32_t>(ParseCliUnsigned(*envThr, 1, 262144, "AILA_PD_MIN_PREFILL_TOKENS"));
        }
    }
    options.dpDeviceSelectors = ParseDpDeviceSelectors(options.dpDevices);
    if (options.pdPrefillDevices.empty() != options.pdDecodeDevices.empty()) {
        throw std::invalid_argument("--pd-prefill-devices and --pd-decode-devices must both be specified");
    }
    options.pdPrefillDeviceSelectors = ParsePdDeviceSelectors(options.pdPrefillDevices, "--pd-prefill-devices");
    options.pdDecodeDeviceSelectors = ParsePdDeviceSelectors(options.pdDecodeDevices, "--pd-decode-devices");
    {
        bool allowDuplicateDevices = false;
        if (const auto envDup = ReadProcessEnvUtf8("AILA_ALLOW_DUPLICATE_DEVICES"); envDup && !envDup->empty()) {
            allowDuplicateDevices = (*envDup == "1" || *envDup == "true" || *envDup == "TRUE" || *envDup == "on");
        }
        const auto selCheck = aila::multigpu::ValidateServerMultiGpuSelectors(
            options.dpDeviceSelectors,
            options.pdPrefillDeviceSelectors,
            options.pdDecodeDeviceSelectors,
            allowDuplicateDevices);
        if (!selCheck.ok) {
            throw std::invalid_argument(selCheck.error);
        }
        for (const auto& w : selCheck.warnings) {
            DefaultServerLog().Warn("server", w);
        }
    }
    if (options.IsPdMode()) {
        uint32_t pSessions = 1;
        if (const auto envPs = ReadProcessEnvUtf8("AILA_PD_PREFILL_SESSIONS"); envPs && !envPs->empty()) {
            pSessions = static_cast<uint32_t>(ParseCliUnsigned(*envPs, 1, 4, "AILA_PD_PREFILL_SESSIONS"));
        }
        options.pdPrefillSessions = std::min(pSessions, options.maxSessions);
    }
    const bool hasPpMultiGpu = ppDevicesOpt.has_value() && ppDevicesOpt->find(',') != std::string::npos;
    if (!options.dpDeviceSelectors.empty()) {
        if (options.modelDirectory.empty()) {
            throw std::invalid_argument("--dp-devices requires --model");
        }
        if (resolvedBackend != nullptr && !resolvedBackend->supportsDp) {
            throw std::invalid_argument("--dp-devices is not supported for " + options.backend);
        }
        if (hasPpMultiGpu) {
            throw std::invalid_argument("--dp-devices cannot be combined with --pp-devices / AILA_PP_DEVICES");
        }
        if (!options.llmDeviceSelector.empty()) {
            throw std::invalid_argument("--dp-devices cannot be combined with --llm-device-selector");
        }
        if (options.IsPdMode()) {
            throw std::invalid_argument("--dp-devices cannot be combined with --pd-prefill-devices / --pd-decode-devices");
        }
    }
    if (options.IsPdMode()) {
        if (options.modelDirectory.empty()) {
            throw std::invalid_argument("--pd-prefill-devices / --pd-decode-devices require --model");
        }
        if (resolvedBackend != nullptr && !resolvedBackend->supportsPd) {
            throw std::invalid_argument("PD disaggregation is not supported for " + options.backend);
        }
        if (hasPpMultiGpu) {
            throw std::invalid_argument("PD disaggregation cannot be combined with --pp-devices / AILA_PP_DEVICES");
        }
        if (!options.llmDeviceSelector.empty()) {
            throw std::invalid_argument("PD disaggregation cannot be combined with --llm-device-selector");
        }
    }
    if (resolvedBackend != nullptr && resolvedBackend->supportsTwoChatCache && !hasPpMultiGpu && options.SessionCapacity() > 1 && options.contextTokens >= 16384) {
        const bool hasKvStream = (options.env.find("AILA_Q4E_KV_STREAM") != options.env.end()) ||
                                 ReadProcessEnvUtf8("AILA_Q4E_KV_STREAM").has_value();
        if (!hasKvStream) {
            _putenv_s("AILA_Q4E_KV_STREAM", "1");
            const bool hasResident = (options.env.find("AILA_Q4E_KV_RESIDENT_TOKENS") != options.env.end()) ||
                                     ReadProcessEnvUtf8("AILA_Q4E_KV_RESIDENT_TOKENS").has_value();
            if (!hasResident) {
                _putenv_s("AILA_Q4E_KV_RESIDENT_TOKENS", "8208");
            }
            DefaultServerLog().Info(
                "server",
                "[Q4E Concurrency] Auto-enabled QSA KV streaming for session capacity=" +
                    std::to_string(options.SessionCapacity()) + " context=" +
                    std::to_string(options.contextTokens) +
                    " (override with AILA_Q4E_KV_STREAM=0)");
        }
    }

    if (options.mtp == "on") {
        _putenv_s("AILA_Q4E_SERVER_MTP", "1");
    } else if (options.mtp == "off") {
        _putenv_s("AILA_Q4E_SERVER_MTP", "0");
        _putenv_s("AILA_Q4E_MTP_DRAFT", "0");
    }
    if (cliProvided.mtpMaxContext || filePresence.mtpMaxContext) {
        _putenv_s("AILA_Q4E_MTP_MAX_CONTEXT", std::to_string(options.mtpMaxContext).c_str());
    } else if (const auto envMtpCtx = ReadProcessEnvUtf8("AILA_Q4E_MTP_MAX_CONTEXT")) {
        uint64_t parsedCtx = 0;
        const std::string_view sv(*envMtpCtx);
        const auto res = std::from_chars(sv.data(), sv.data() + sv.size(), parsedCtx);
        if (res.ec == std::errc{} && res.ptr == sv.data() + sv.size() && parsedCtx >= 2 && parsedCtx <= 1048576) {
            options.mtpMaxContext = static_cast<uint32_t>(parsedCtx);
        }
    }
    {
        std::string dfModel;
        if (const auto it = options.env.find("AILA_DFLASH2_MODEL"); it != options.env.end()) {
            dfModel = it->second;
        } else if (const auto envDf = ReadProcessEnvUtf8("AILA_DFLASH2_MODEL"); envDf && !envDf->empty()) {
            dfModel = *envDf;
        }
        if (!dfModel.empty()) {
            std::error_code dfEc;
            const auto dfRaw = std::filesystem::u8path(dfModel);
            const auto dfAbs = std::filesystem::absolute(dfRaw, dfEc);
            const auto dfNorm = (dfEc ? dfRaw : dfAbs).lexically_normal();
            if (!std::filesystem::is_directory(dfNorm, dfEc)) {
                throw std::invalid_argument("DFlash 2 model directory does not exist: " + dfNorm.u8string());
            }
            dfModel = dfNorm.u8string();
            // Worker launches with cwd=runtimeDirectory, and ApplyStartupEnvOverrides already
            // published the raw value into the process environment above. Update both options.env
            // and the process environment so AilaWorker always receives the absolute UTF-8 path.
            options.env["AILA_DFLASH2_MODEL"] = dfModel;
            (void)SetProcessEnvUtf8("AILA_DFLASH2_MODEL", dfModel);
            std::string dfQuant = "nf4";
            if (const auto it = options.env.find("AILA_DFLASH2_QUANT"); it != options.env.end() && !it->second.empty()) {
                dfQuant = it->second;
            } else if (const auto envQ = ReadProcessEnvUtf8("AILA_DFLASH2_QUANT"); envQ && !envQ->empty()) {
                dfQuant = *envQ;
            } else {
                _putenv_s("AILA_DFLASH2_QUANT", "nf4");
            }
            // Reuse outer hasPpMultiGpu resolved from options.env / process env above.
            bool gpuCodebooks = false;
            if (const auto it = options.env.find("AILA_DFLASH2_GPU_CODEBOOKS"); it != options.env.end()) {
                gpuCodebooks = (it->second == "1" || it->second == "true" || it->second == "on");
            } else if (const auto envCb = ReadProcessEnvUtf8("AILA_DFLASH2_GPU_CODEBOOKS"); envCb) {
                gpuCodebooks = (*envCb == "1" || *envCb == "true" || *envCb == "on");
            } else if (hasPpMultiGpu && options.backend != "muse_glimmer_nf4") {
                gpuCodebooks = true;
                options.env["AILA_DFLASH2_GPU_CODEBOOKS"] = "1";
                _putenv_s("AILA_DFLASH2_GPU_CODEBOOKS", "1");
                DefaultServerLog().Info("server", "[DFlash2 PP] Auto-enabling --dflash2-gpu-codebooks (multi-GPU tail stage VRAM headroom)");
            }
            if (options.mtp == "on") {
                DefaultServerLog().Warn("server", "[DFlash2] Both --dflash2-model and --mtp=on were configured; disabling built-in MTP so DFlash 2 owns speculative decoding and VRAM budget");
            }
            _putenv_s("AILA_Q4E_SERVER_MTP", "0");
            _putenv_s("AILA_Q4E_MTP_DRAFT", "0");
            const bool hasReserveEnv = (options.env.find("AILA_VRAM_RESERVE_MB") != options.env.end()) ||
                                       (ReadProcessEnvUtf8("AILA_VRAM_RESERVE_MB").has_value()) ||
                                       (options.env.find("AILA_Q4E_VRAM_RESERVE_MB") != options.env.end()) ||
                                       (ReadProcessEnvUtf8("AILA_Q4E_VRAM_RESERVE_MB").has_value());
            if (!hasReserveEnv) {
                std::string ql = dfQuant;
                std::transform(ql.begin(), ql.end(), ql.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
                const char* reserve = "1320";
                if (ql == "bf16" || ql == "q0") {
                    reserve = gpuCodebooks ? "2100" : "1800";
                } else if (ql == "mlx8") {
                    reserve = gpuCodebooks ? "1850" : "1550";
                } else if (ql == "mlx6" || ql == "mlx5") {
                    reserve = gpuCodebooks ? "1750" : "1450";
                } else {
                    reserve = gpuCodebooks ? "1620" : "1320";
                }
                _putenv_s("AILA_Q4E_VRAM_RESERVE_MB", reserve);
                _putenv_s("AILA_Q4E_VRAM_RESERVE_TAIL_ONLY", "1");
            }
        }
    }
    if (!options.warmup) {
        _putenv_s("AILA_INIT_WARMUP", "0");
    } else {
        const auto existingWarmup = ReadProcessEnvUtf8("AILA_INIT_WARMUP");
        if (!existingWarmup || existingWarmup->empty()) {
            _putenv_s("AILA_INIT_WARMUP", "1");
        }
        if (options.maxDecodeBatchSize > 1) {
            const auto existingBatch = ReadProcessEnvUtf8("AILA_INIT_WARMUP_BATCH");
            if (!existingBatch || existingBatch->empty()) {
                _putenv_s("AILA_INIT_WARMUP_BATCH", std::to_string(options.maxDecodeBatchSize).c_str());
            }
        }
    }

    options.workerExecutable = std::filesystem::absolute(options.workerExecutable).lexically_normal();
    if (!options.modelDirectory.empty()) {
        options.modelDirectory = std::filesystem::absolute(options.modelDirectory).lexically_normal();
    }
    if (!options.asrModelDirectory.empty()) {
        options.asrModelDirectory = std::filesystem::absolute(options.asrModelDirectory).lexically_normal();
    }
    if (!options.alignModelDirectory.empty()) {
        options.alignModelDirectory = std::filesystem::absolute(options.alignModelDirectory).lexically_normal();
    }
    if (!options.ttsModelDirectory.empty()) {
        options.ttsModelDirectory = std::filesystem::absolute(options.ttsModelDirectory).lexically_normal();
    }
    if (!options.yoloModelDirectory.empty()) {
        options.yoloModelDirectory = std::filesystem::absolute(options.yoloModelDirectory).lexically_normal();
    }
    if (!options.logFile.empty()) {
        options.logFile = std::filesystem::absolute(options.logFile).lexically_normal();
    }
    if (!options.shutdownFile.empty()) {
        options.shutdownFile = std::filesystem::absolute(options.shutdownFile).lexically_normal();
    }
    if (!options.reportFile.empty()) {
        options.reportFile = std::filesystem::absolute(options.reportFile).lexically_normal();
    }

    if (!cliProvided.modelId && !filePresence.modelId) {
        std::filesystem::path primaryDir = options.modelDirectory;
        if (primaryDir.empty()) {
            const int mediaCount =
                (!options.asrModelDirectory.empty() ? 1 : 0) +
                (!options.alignModelDirectory.empty() ? 1 : 0) +
                (!options.ttsModelDirectory.empty() ? 1 : 0) +
                (!options.yoloModelDirectory.empty() ? 1 : 0);
            if (mediaCount == 1) {
                if (!options.asrModelDirectory.empty()) primaryDir = options.asrModelDirectory;
                else if (!options.alignModelDirectory.empty()) primaryDir = options.alignModelDirectory;
                else if (!options.ttsModelDirectory.empty()) primaryDir = options.ttsModelDirectory;
                else if (!options.yoloModelDirectory.empty()) primaryDir = options.yoloModelDirectory;
            }
        }
        options.modelId = DeriveDefaultModelId(primaryDir, options.backend);
    }
    if (!IsValidModelId(options.modelId)) {
        throw std::invalid_argument("--model-id must contain 1..128 ASCII model-name characters");
    }
    if (!options.modelDirectory.empty()) {
        const auto samplingDefaults = ResolveModelSamplingDefaults(options.modelDirectory, options.backend);
        if (!cliProvided.defaultTemperature && !filePresence.defaultTemperature) {
            options.defaultTemperature = samplingDefaults.temperature;
        }
        options.defaultTopP = samplingDefaults.topP;
        options.defaultTopK = samplingDefaults.topK;
        std::ostringstream sampLog;
        sampLog.imbue(std::locale::classic());
        sampLog << "Default sampling: temperature=" << std::fixed << std::setprecision(2) << options.defaultTemperature
                << " top_p=" << options.defaultTopP
                << " top_k=" << options.defaultTopK
                << " source=" << (cliProvided.defaultTemperature ? "cli"
                    : filePresence.defaultTemperature ? "config" : samplingDefaults.source);
        DefaultServerLog().Info("server", sampLog.str());
    }
    if (options.maxNewTokens > 0 && options.maxNewTokens >= options.contextTokens) {
        options.maxNewTokens = options.contextTokens - 1;
    }

    if (options.persistentConfigLoaded) {
        PersistentServerConfig saved;
        saved.immediate = ExtractImmediateConfig(options);
        saved.restartRequired = ExtractRestartRequiredConfig(options);
        if (filePresence.modelId) saved.immediate.modelId = fileConfig.immediate.modelId;
        if (filePresence.logLevel) saved.immediate.logLevel = fileConfig.immediate.logLevel;
        if (filePresence.defaultTemperature) saved.immediate.defaultTemperature = fileConfig.immediate.defaultTemperature;
        if (filePresence.maxNewTokens) saved.immediate.maxNewTokens = fileConfig.immediate.maxNewTokens;
        if (filePresence.maxBodyBytes) saved.immediate.maxBodyBytes = fileConfig.immediate.maxBodyBytes;
        if (filePresence.maxOutputBytes) saved.immediate.maxOutputBytes = fileConfig.immediate.maxOutputBytes;
        if (filePresence.requestTimeoutMs) saved.immediate.requestTimeoutMs = fileConfig.immediate.requestTimeoutMs;
        if (filePresence.streamStallMs) saved.immediate.streamStallMs = fileConfig.immediate.streamStallMs;
        if (filePresence.streamBufferBytes) saved.immediate.streamBufferBytes = fileConfig.immediate.streamBufferBytes;

        saved.restartRequired.model = NormalizeSavedPathField(
            filePresence.model, fileConfig.restartRequired.model, options.modelDirectory);
        saved.restartRequired.asrModel = NormalizeSavedPathField(
            filePresence.asrModel, fileConfig.restartRequired.asrModel, options.asrModelDirectory);
        saved.restartRequired.alignModel = NormalizeSavedPathField(
            filePresence.alignModel, fileConfig.restartRequired.alignModel, options.alignModelDirectory);
        saved.restartRequired.ttsModel = NormalizeSavedPathField(
            filePresence.ttsModel, fileConfig.restartRequired.ttsModel, options.ttsModelDirectory);
        saved.restartRequired.yoloModel = NormalizeSavedPathField(
            filePresence.yoloModel, fileConfig.restartRequired.yoloModel, options.yoloModelDirectory);
        saved.restartRequired.logFile = NormalizeSavedPathField(
            filePresence.logFile, fileConfig.restartRequired.logFile, options.logFile);

        if (filePresence.asrMaxSeq) saved.restartRequired.asrMaxSeq = fileConfig.restartRequired.asrMaxSeq;
        if (filePresence.alignMaxSeq) saved.restartRequired.alignMaxSeq = fileConfig.restartRequired.alignMaxSeq;
        if (filePresence.ttsMaxSeq) saved.restartRequired.ttsMaxSeq = fileConfig.restartRequired.ttsMaxSeq;
        if (filePresence.backend) saved.restartRequired.backend = fileConfig.restartRequired.backend;
        if (filePresence.kvType) saved.restartRequired.kvType = fileConfig.restartRequired.kvType;
        if (filePresence.llmDeviceSelector) saved.restartRequired.llmDeviceSelector = fileConfig.restartRequired.llmDeviceSelector;
        if (filePresence.dpDevices) saved.restartRequired.dpDevices = fileConfig.restartRequired.dpDevices;
        if (filePresence.pdPrefillDevices) saved.restartRequired.pdPrefillDevices = fileConfig.restartRequired.pdPrefillDevices;
        if (filePresence.pdDecodeDevices) saved.restartRequired.pdDecodeDevices = fileConfig.restartRequired.pdDecodeDevices;
        if (filePresence.pdMinPrefillTokens) saved.restartRequired.pdMinPrefillTokens = fileConfig.restartRequired.pdMinPrefillTokens;
        if (filePresence.mediaDeviceSelector) saved.restartRequired.mediaDeviceSelector = fileConfig.restartRequired.mediaDeviceSelector;
        if (filePresence.processPriority) saved.restartRequired.processPriority = fileConfig.restartRequired.processPriority;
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
        if (filePresence.cacheRamMb) saved.restartRequired.cacheRamMb = fileConfig.restartRequired.cacheRamMb;
        if (filePresence.cacheDiskMb) saved.restartRequired.cacheDiskMb = fileConfig.restartRequired.cacheDiskMb;
        if (filePresence.cacheDiskMinTokens) saved.restartRequired.cacheDiskMinTokens = fileConfig.restartRequired.cacheDiskMinTokens;
        if (filePresence.cacheDir) saved.restartRequired.cacheDir = fileConfig.restartRequired.cacheDir;
        if (filePresence.vramYieldAutoResume) saved.restartRequired.vramYieldAutoResume = fileConfig.restartRequired.vramYieldAutoResume;
        if (filePresence.env) saved.restartRequired.env = fileConfig.restartRequired.env;

        options.initialSavedConfig = std::move(saved);
        options.hasInitialSavedConfig = true;
    }
}

} // namespace aila::server
