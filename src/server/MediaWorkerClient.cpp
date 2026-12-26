#include "server/MediaWorkerClient.hpp"

#ifdef _WIN32
#include <Windows.h>
#else
#include <cstdlib>
#include <unistd.h>
#endif
#include <simdjson.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <limits>
#include <locale>
#include <sstream>

namespace aila::server {
namespace {

std::string JsonString(std::string_view value) {
    constexpr char kHex[] = "0123456789abcdef";
    std::string out = "\"";
    out.reserve(value.size() + 8);
    for (const unsigned char ch : value) {
        switch (ch) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (ch < 0x20) {
                    out += "\\u00";
                    out += kHex[ch >> 4];
                    out += kHex[ch & 0x0f];
                } else {
                    out += static_cast<char>(ch);
                }
                break;
        }
    }
    out += '"';
    return out;
}

std::string NullableJsonString(std::string_view value) {
    if (value.empty()) return "null";
    return JsonString(value);
}

std::string JsonFloat(double value) {
    std::ostringstream os;
    os.imbue(std::locale::classic());
    os << std::showpoint << std::setprecision(9) << value;
    return os.str();
}

std::string BuildLegacyConfigJson(std::optional<double> temperature,
                                  std::optional<double> topP,
                                  std::optional<int> topK,
                                  std::optional<double> repetitionPenalty,
                                  std::optional<int> maxTokens) {
    if (!temperature && !topP && !topK && !repetitionPenalty && !maxTokens) {
        return "null";
    }
    const double temp = temperature.value_or(0.6);
    const int doSample = temp > 0.0 ? 1 : 0;
    std::ostringstream os;
    os.imbue(std::locale::classic());
    os << "{\"max_new_tokens\":" << maxTokens.value_or(512)
       << ",\"temperature\":" << JsonFloat(temp)
       << ",\"top_k\":" << topK.value_or(20)
       << ",\"top_p\":" << JsonFloat(topP.value_or(0.95))
       << ",\"repetition_penalty\":" << JsonFloat(repetitionPenalty.value_or(1.0))
       << ",\"presence_penalty\":0.0"
       << ",\"frequency_penalty\":0.0"
       << ",\"do_sample\":" << doSample
       << ",\"decode_chunk_size\":12"
       << ",\"stream_chunk_size\":4}";
    return os.str();
}

std::wstring SanitizeExtensionW(std::string_view ext) {
    std::wstring clean;
    if (ext.empty()) return L".bin";
    size_t start = 0;
    if (ext[0] == '.') {
        clean.push_back(L'.');
        start = 1;
    } else {
        clean.push_back(L'.');
    }
    for (size_t i = start; i < ext.size() && clean.size() < 12; ++i) {
        const unsigned char ch = static_cast<unsigned char>(ext[i]);
        if ((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || (ch >= '0' && ch <= '9')) {
            clean.push_back(static_cast<wchar_t>(ch));
        }
    }
    return clean.size() > 1 ? clean : L".bin";
}

class ScopedTempFile final {
public:
    explicit ScopedTempFile(std::string_view ext) {
        static std::atomic<uint64_t> counter{1};
#ifndef _WIN32
        std::error_code tempError;
        const auto tempDir = std::filesystem::temp_directory_path(tempError);
        if (tempError) {
            throw MediaWorkerError(500, "temp_file_failed", "temp_directory_path failed");
        }
        const uint64_t id = counter.fetch_add(1, std::memory_order_relaxed);
        const long pid = static_cast<long>(::getpid());
        path_ = tempDir / (L"aila_media_" + std::to_wstring(pid) + L"_" + std::to_wstring(id) + SanitizeExtensionW(ext));
#else
        wchar_t tempDir[MAX_PATH + 1]{};
        const DWORD len = GetTempPathW(MAX_PATH + 1, tempDir);
        if (len == 0 || len > MAX_PATH) {
            throw MediaWorkerError(500, "temp_file_failed", "GetTempPathW failed");
        }
        const uint64_t id = counter.fetch_add(1, std::memory_order_relaxed);
        const DWORD pid = GetCurrentProcessId();
        path_ = std::filesystem::path(tempDir) /
                (L"aila_media_" + std::to_wstring(pid) + L"_" + std::to_wstring(id) + SanitizeExtensionW(ext));
#endif
    }

    ~ScopedTempFile() noexcept {
        if (!path_.empty()) {
#ifdef _WIN32
            DeleteFileW(path_.c_str());
#else
            std::error_code ignored;
            std::filesystem::remove(path_, ignored);
#endif
        }
    }

    ScopedTempFile(const ScopedTempFile&) = delete;
    ScopedTempFile& operator=(const ScopedTempFile&) = delete;

    void WriteAll(std::string_view bytes) const {
        std::ofstream out(path_, std::ios::binary | std::ios::trunc);
        if (!out) {
            throw MediaWorkerError(500, "temp_file_failed", "Cannot create temporary media file");
        }
        if (!bytes.empty()) {
            out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
        }
        out.flush();
        if (!out) {
            throw MediaWorkerError(500, "temp_file_failed", "Failed writing temporary media file");
        }
    }

    std::string ReadAll() const {
        std::ifstream in(path_, std::ios::binary | std::ios::ate);
        if (!in) {
            throw MediaWorkerError(500, "temp_file_failed", "Cannot read generated media output file");
        }
        const auto size = in.tellg();
        if (size < 0) {
            throw MediaWorkerError(500, "temp_file_failed", "Failed sizing generated media output file");
        }
        std::string data(static_cast<size_t>(size), '\0');
        in.seekg(0, std::ios::beg);
        if (size > 0 && !in.read(data.data(), size)) {
            throw MediaWorkerError(500, "temp_file_failed", "Failed reading generated media output file");
        }
        return data;
    }

    std::string Utf8Path() const {
        return path_.u8string();
    }

private:
    std::filesystem::path path_;
};

uint16_t ReadLe16(const uint8_t* p) noexcept {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

uint32_t ReadLe32(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

void AppendLe16(std::string& out, uint16_t v) {
    out.push_back(static_cast<char>(v & 0xff));
    out.push_back(static_cast<char>((v >> 8) & 0xff));
}

void AppendLe32(std::string& out, uint32_t v) {
    out.push_back(static_cast<char>(v & 0xff));
    out.push_back(static_cast<char>((v >> 8) & 0xff));
    out.push_back(static_cast<char>((v >> 16) & 0xff));
    out.push_back(static_cast<char>((v >> 24) & 0xff));
}

int16_t FloatToPcm16(float sample) noexcept {
    if (!std::isfinite(sample)) return 0;
    const float clamped = std::clamp(sample, -1.0f, 1.0f);
    const long rounded = std::lround(clamped * 32767.0f);
    return static_cast<int16_t>(std::clamp<long>(rounded, -32768L, 32767L));
}

std::string ParseWorkerErrorMessage(const ipc::Frame& response, std::string_view fallback) {
    simdjson::dom::parser parser;
    simdjson::dom::element root;
    std::string_view msg;
    if (parser.parse(response.header.payload_json).get(root) == simdjson::SUCCESS &&
        root["message"].get_string().get(msg) == simdjson::SUCCESS && !msg.empty()) {
        return std::string(msg);
    }
    return std::string(fallback);
}

int ParseWorkerErrorCode(const ipc::Frame& response) noexcept {
    simdjson::dom::parser parser;
    simdjson::dom::element root;
    int64_t code = 0;
    if (parser.parse(response.header.payload_json).get(root) == simdjson::SUCCESS &&
        root["code"].get_int64().get(code) == simdjson::SUCCESS) {
        return static_cast<int>(code);
    }
    return 6; // AILA_ERR_RUNTIME
}

int HttpStatusForWorkerCode(int workerCode) noexcept {
    // 1 = AILA_ERR_INVALID_ARGUMENT, 3 = AILA_ERR_JSON_PARSE, 5 = CONTEXT_OVERFLOW
    if (workerCode == 1 || workerCode == 3 || workerCode == 5) return 400;
    return 500;
}

} // namespace

std::string EncodePcm16BytesFromFloat(const float* samples, size_t sampleCount) {
    std::string pcm;
    pcm.reserve(sampleCount * sizeof(int16_t));
    for (size_t i = 0; i < sampleCount; ++i) {
        const int16_t s = FloatToPcm16(samples ? samples[i] : 0.0f);
        AppendLe16(pcm, static_cast<uint16_t>(s));
    }
    return pcm;
}

std::string EncodePcm16WavFromFloat(const float* samples, size_t sampleCount,
                                    uint32_t sampleRate, uint16_t channels) {
    const std::string pcm = EncodePcm16BytesFromFloat(samples, sampleCount);
    const uint32_t dataSize = static_cast<uint32_t>(pcm.size());
    const uint32_t riffSize = 36u + dataSize;
    const uint16_t bitsPerSample = 16;
    const uint16_t blockAlign = static_cast<uint16_t>(channels * (bitsPerSample / 8));
    const uint32_t byteRate = sampleRate * blockAlign;

    std::string wav;
    wav.reserve(44 + pcm.size());
    wav.append("RIFF", 4);
    AppendLe32(wav, riffSize);
    wav.append("WAVE", 4);
    wav.append("fmt ", 4);
    AppendLe32(wav, 16); // PCM fmt chunk size
    AppendLe16(wav, 1);  // WAVE_FORMAT_PCM
    AppendLe16(wav, channels);
    AppendLe32(wav, sampleRate);
    AppendLe32(wav, byteRate);
    AppendLe16(wav, blockAlign);
    AppendLe16(wav, bitsPerSample);
    wav.append("data", 4);
    AppendLe32(wav, dataSize);
    wav.append(pcm);
    return wav;
}

std::string NormalizeWavBytesToPcm16(std::string_view wavBytes, bool rawPcmOnly) {
    if (wavBytes.size() < 44 ||
        wavBytes.substr(0, 4) != "RIFF" ||
        wavBytes.substr(8, 4) != "WAVE") {
        return std::string(wavBytes);
    }
    const uint8_t* ptr = reinterpret_cast<const uint8_t*>(wavBytes.data());
    size_t offset = 12;
    uint16_t audioFormat = 0;
    uint16_t channels = 1;
    uint32_t sampleRate = 24000;
    uint16_t bitsPerSample = 16;
    bool hasFmt = false;
    std::string_view dataChunk;

    while (offset + 8 <= wavBytes.size()) {
        const std::string_view chunkId(wavBytes.data() + offset, 4);
        const uint32_t chunkSize = ReadLe32(ptr + offset + 4);
        offset += 8;
        if (offset + chunkSize > wavBytes.size()) {
            break;
        }
        if (chunkId == "fmt " && chunkSize >= 16) {
            audioFormat = ReadLe16(ptr + offset);
            channels = ReadLe16(ptr + offset + 2);
            sampleRate = ReadLe32(ptr + offset + 4);
            bitsPerSample = ReadLe16(ptr + offset + 14);
            hasFmt = true;
        } else if (chunkId == "data") {
            dataChunk = wavBytes.substr(offset, chunkSize);
        }
        offset += chunkSize + (chunkSize & 1u);
    }

    if (!hasFmt || dataChunk.empty()) {
        return std::string(wavBytes);
    }
    if (audioFormat == 1 && bitsPerSample == 16) {
        return rawPcmOnly ? std::string(dataChunk) : std::string(wavBytes);
    }
    if (audioFormat == 3 && bitsPerSample == 32 && (dataChunk.size() % sizeof(float) == 0)) {
        const size_t sampleCount = dataChunk.size() / sizeof(float);
        std::vector<float> samples(sampleCount);
        std::memcpy(samples.data(), dataChunk.data(), dataChunk.size());
        if (rawPcmOnly) {
            return EncodePcm16BytesFromFloat(samples.data(), samples.size());
        }
        return EncodePcm16WavFromFloat(samples.data(), samples.size(), sampleRate, channels);
    }
    return std::string(wavBytes);
}

bool DecodeBase64Strict(std::string_view input, std::string& output) {
    output.clear();
    static constexpr int kInvalid = -1;
    static constexpr int kPad = -2;
    auto decodeChar = [](unsigned char ch) noexcept -> int {
        if (ch >= 'A' && ch <= 'Z') return ch - 'A';
        if (ch >= 'a' && ch <= 'z') return ch - 'a' + 26;
        if (ch >= '0' && ch <= '9') return ch - '0' + 52;
        if (ch == '+') return 62;
        if (ch == '/') return 63;
        if (ch == '=') return kPad;
        return kInvalid;
    };

    std::string cleaned;
    cleaned.reserve(input.size());
    for (const unsigned char ch : input) {
        if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') continue;
        cleaned.push_back(static_cast<char>(ch));
    }
    if (cleaned.empty() || (cleaned.size() % 4) != 0) {
        return false;
    }

    output.reserve((cleaned.size() / 4) * 3);
    for (size_t i = 0; i < cleaned.size(); i += 4) {
        const int a = decodeChar(static_cast<unsigned char>(cleaned[i]));
        const int b = decodeChar(static_cast<unsigned char>(cleaned[i + 1]));
        const int c = decodeChar(static_cast<unsigned char>(cleaned[i + 2]));
        const int d = decodeChar(static_cast<unsigned char>(cleaned[i + 3]));
        if (a < 0 || b < 0 || c == kInvalid || d == kInvalid) return false;
        if (c == kPad && d != kPad) return false;
        if ((c == kPad || d == kPad) && (i + 4 != cleaned.size())) return false;

        const uint32_t triple = (static_cast<uint32_t>(a) << 18) |
                                (static_cast<uint32_t>(b) << 12) |
                                (static_cast<uint32_t>(c == kPad ? 0 : c) << 6) |
                                static_cast<uint32_t>(d == kPad ? 0 : d);
        output.push_back(static_cast<char>((triple >> 16) & 0xff));
        if (c != kPad) output.push_back(static_cast<char>((triple >> 8) & 0xff));
        if (d != kPad) output.push_back(static_cast<char>(triple & 0xff));
    }
    return true;
}

std::vector<VisionDetection> ParseDetectionResultJson(std::string_view payloadJson) {
    simdjson::dom::parser parser;
    simdjson::dom::element root;
    simdjson::dom::array arr;
    if (parser.parse(payloadJson.data(), payloadJson.size()).get(root) != simdjson::SUCCESS ||
        root["detections"].get_array().get(arr) != simdjson::SUCCESS) {
        throw MediaWorkerError(500, "worker_protocol_error", "Malformed vision detection payload from worker");
    }
    std::vector<VisionDetection> out;
    for (simdjson::dom::element elem : arr) {
        simdjson::dom::object obj;
        double x1 = 0, y1 = 0, x2 = 0, y2 = 0, conf = 0;
        int64_t classId = 0;
        std::string_view className;
        if (elem.get_object().get(obj) != simdjson::SUCCESS ||
            obj["x1"].get_double().get(x1) != simdjson::SUCCESS ||
            obj["y1"].get_double().get(y1) != simdjson::SUCCESS ||
            obj["x2"].get_double().get(x2) != simdjson::SUCCESS ||
            obj["y2"].get_double().get(y2) != simdjson::SUCCESS ||
            obj["confidence"].get_double().get(conf) != simdjson::SUCCESS ||
            obj["classId"].get_int64().get(classId) != simdjson::SUCCESS ||
            obj["className"].get_string().get(className) != simdjson::SUCCESS) {
            throw MediaWorkerError(500, "worker_protocol_error", "Malformed detection entry from worker");
        }
        VisionDetection det;
        det.x1 = static_cast<float>(x1);
        det.y1 = static_cast<float>(y1);
        det.x2 = static_cast<float>(x2);
        det.y2 = static_cast<float>(y2);
        det.confidence = static_cast<float>(conf);
        det.classId = static_cast<int>(classId);
        det.className.assign(className.data(), className.size());
        out.push_back(std::move(det));
    }
    return out;
}

std::vector<AlignedItem> ParseAlignmentResultPayload(std::string_view payloadJson,
                                                     const std::vector<std::byte>& attachment) {
    simdjson::dom::parser parser;
    simdjson::dom::element root;
    simdjson::dom::object obj;
    uint64_t wordCount = 0;
    uint64_t textByteCount = 0;
    simdjson::dom::array words;
    if (parser.parse(payloadJson.data(), payloadJson.size()).get(root) != simdjson::SUCCESS ||
        root.get_object().get(obj) != simdjson::SUCCESS ||
        obj["wordCount"].get_uint64().get(wordCount) != simdjson::SUCCESS ||
        obj["textByteCount"].get_uint64().get(textByteCount) != simdjson::SUCCESS ||
        obj["words"].get_array().get(words) != simdjson::SUCCESS ||
        textByteCount != attachment.size()) {
        throw MediaWorkerError(500, "worker_protocol_error", "Malformed alignment result JSON from worker");
    }
    std::vector<AlignedItem> out;
    out.reserve(static_cast<size_t>(wordCount));
    for (simdjson::dom::element elem : words) {
        simdjson::dom::object itemObj;
        uint64_t textOffset = 0;
        uint64_t textBytes = 0;
        int64_t startMs = 0;
        int64_t endMs = 0;
        if (elem.get_object().get(itemObj) != simdjson::SUCCESS ||
            itemObj["textOffset"].get_uint64().get(textOffset) != simdjson::SUCCESS ||
            itemObj["textBytes"].get_uint64().get(textBytes) != simdjson::SUCCESS ||
            itemObj["startMs"].get_int64().get(startMs) != simdjson::SUCCESS ||
            itemObj["endMs"].get_int64().get(endMs) != simdjson::SUCCESS ||
            textOffset > attachment.size() ||
            textBytes > attachment.size() - textOffset) {
            throw MediaWorkerError(500, "worker_protocol_error", "Malformed alignment item from worker");
        }
        AlignedItem item;
        if (textBytes > 0) {
            item.text.assign(reinterpret_cast<const char*>(attachment.data() + textOffset),
                             static_cast<size_t>(textBytes));
        }
        item.startMs = static_cast<int>(startMs);
        item.endMs = static_cast<int>(endMs);
        out.push_back(std::move(item));
    }
    if (out.size() != static_cast<size_t>(wordCount)) {
        throw MediaWorkerError(500, "worker_protocol_error", "Alignment word count mismatch from worker");
    }
    return out;
}

namespace {
bool IsVoxCpm2ModelDirectory(const std::filesystem::path& directory) {
    std::ifstream file(directory / "config.json", std::ios::binary);
    if (!file) return false;
    std::ostringstream text;
    text << file.rdbuf();
    std::string value = text.str();
    std::transform(value.begin(), value.end(), value.begin(),
                   [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
    return value.find("\"architecture\"") != std::string::npos &&
           value.find("\"voxcpm2\"") != std::string::npos;
}
}  // namespace

MediaWorkerClient::MediaWorkerClient(std::string modality,
                                     std::filesystem::path workerExecutable,
                                     std::filesystem::path modelDirectory,
                                     std::string expectedBuildId,
                                     int maxSeqLen,
                                     ServerLog& logger)
    : modality_(std::move(modality)),
      logSource_(modality_ == "diffusion_gemma" ? "worker:llm" : ("worker:" + modality_)),
      workerExecutable_(std::move(workerExecutable)),
      modelDirectory_(std::move(modelDirectory)),
      expectedBuildId_(std::move(expectedBuildId)),
      maxSeqLen_(std::max(1, maxSeqLen)),
      logger_(logger) {
    voxcpm2Model_ = IsVoxCpm2ModelDirectory(modelDirectory_);
}

MediaWorkerClient::~MediaWorkerClient() noexcept {
    Shutdown();
}

void MediaWorkerClient::Start(int initialLogLevel) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (ready_.load()) return;

    worker_.set_log_handler([this](int level, std::string_view message) {
        logger_.Log(ClampWorkerLogLevel(level), logSource_, message);
    });

#ifndef _WIN32
    std::optional<std::string> savedWarmup;
    if (modality_ == "tts") {
        if (const char* previous = std::getenv("AILA_INIT_WARMUP")) savedWarmup = std::string(previous);
        ::setenv("AILA_INIT_WARMUP", "0", 1);
    }
    struct WarmupRestore {
        bool active = false;
        std::optional<std::string> prev;
        ~WarmupRestore() {
            if (!active) return;
            if (prev) ::setenv("AILA_INIT_WARMUP", prev->c_str(), 1);
            else ::unsetenv("AILA_INIT_WARMUP");
        }
    } warmupRestore{modality_ == "tts", std::move(savedWarmup)};
#else
    std::optional<std::wstring> savedWarmup;
    if (modality_ == "tts") {
        wchar_t buf[64]{};
        const DWORD n = GetEnvironmentVariableW(L"AILA_INIT_WARMUP", buf, 64);
        if (n > 0 && n < 64) {
            savedWarmup = std::wstring(buf, n);
        }
        SetEnvironmentVariableW(L"AILA_INIT_WARMUP", L"0");
    }
    struct WarmupRestore {
        bool active = false;
        std::optional<std::wstring> prev;
        ~WarmupRestore() {
            if (!active) return;
            if (prev) SetEnvironmentVariableW(L"AILA_INIT_WARMUP", prev->c_str());
            else SetEnvironmentVariableW(L"AILA_INIT_WARMUP", nullptr);
        }
    } warmupRestore{modality_ == "tts", std::move(savedWarmup)};
#endif

    const auto runtimeDir = workerExecutable_.parent_path();
    worker_.start(
        runtimeDir,
        workerExecutable_,
        runtime::ExpectedHandshake{
            ipc::kProtocolVersion,
            ipc::kPublicAbiVersion,
            expectedBuildId_,
        },
        std::chrono::seconds(10));

    const int clampedLevel = std::clamp(initialLogLevel, 0, 3);
    const ipc::Frame logResp = RequestLocked(
        "log.set_level",
        std::string("{\"level\":") + std::to_string(clampedLevel) + "}",
        {},
        std::chrono::seconds(10));
    if (logResp.header.kind != "result") {
        throw std::runtime_error(ParseWorkerErrorMessage(logResp, "Failed setting media worker log level"));
    }

    const std::string initPayload =
        std::string("{\"model\":") + JsonString(modelDirectory_.u8string()) +
        ",\"maxSeqLen\":" + std::to_string(maxSeqLen_) + "}";
    const ipc::Frame initResp = RequestLocked(
        "engine.init",
        initPayload,
        {},
        std::chrono::minutes(10));
    if (initResp.header.kind != "result") {
        throw std::runtime_error(ParseWorkerErrorMessage(initResp, "Failed initializing " + modality_ + " worker"));
    }

    ready_.store(true);
}

void MediaWorkerClient::Shutdown() noexcept {
    shuttingDown_.store(true);
    std::lock_guard<std::mutex> lock(mutex_);
    if (ready_.exchange(false)) {
        try {
            if (worker_.healthy()) {
                (void)RequestLocked("shutdown", "{}", {}, std::chrono::seconds(2));
            }
        } catch (...) {
        }
    }
    try {
        worker_.shutdown(std::chrono::seconds(5));
    } catch (...) {
    }
}

void MediaWorkerClient::SetLogLevel(int level) {
    const int clamped = std::clamp(level, 0, 3);
    pendingLogLevel_.store(clamped, std::memory_order_release);
    std::unique_lock<std::mutex> lock(mutex_, std::try_to_lock);
    if (lock.owns_lock() && ready_.load() && !shuttingDown_.load() && worker_.healthy()) {
        try {
            ApplyPendingLogLevelLocked();
        } catch (...) {
        }
    }
}

void MediaWorkerClient::ApplyPendingLogLevelLocked() {
    const int pending = pendingLogLevel_.exchange(-1, std::memory_order_acq_rel);
    if (pending < 0 || !ready_.load() || shuttingDown_.load() || !worker_.healthy()) {
        return;
    }
    const ipc::Frame resp = RequestLocked(
        "log.set_level",
        std::string("{\"level\":") + std::to_string(std::clamp(pending, 0, 3)) + "}",
        {},
        std::chrono::seconds(5));
    (void)resp;
}

bool MediaWorkerClient::IsReady() const noexcept {
    return ready_.load() && !shuttingDown_.load();
}

bool MediaWorkerClient::IsHealthy() const {
    return ready_.load() && !shuttingDown_.load() && worker_.healthy();
}

std::string MediaWorkerClient::LastError() const {
    return worker_.last_error();
}

ipc::Frame MediaWorkerClient::RequestLocked(std::string method,
                                            std::string payloadJson,
                                            std::vector<std::byte> attachment,
                                            std::chrono::milliseconds timeout) {
    ipc::Frame req;
    req.header.protocol = ipc::kProtocolVersion;
    req.header.abi = ipc::kPublicAbiVersion;
    req.header.request_id = nextRequestId_++;
    if (nextRequestId_ == 0 || nextRequestId_ == (std::numeric_limits<uint64_t>::max)()) {
        nextRequestId_ = 1;
    }
    req.header.kind = "request";
    req.header.method = std::move(method);
    req.header.payload_json = std::move(payloadJson);
    req.attachment = std::move(attachment);
    return worker_.request(req, timeout);
}

AsrResult MediaWorkerClient::Transcribe(std::string_view audioBytes,
                                      std::string_view filenameExt,
                                      std::string_view forcedLanguage,
                                      std::string_view systemPrompt,
                                      float segmentSec,
                                      int pastTextConditioning,
                                      std::optional<double> temperature) {
    if (audioBytes.empty()) {
        throw MediaWorkerError(400, "invalid_request", "Audio input must not be empty");
    }
    std::lock_guard<std::mutex> lock(mutex_);
    if (!IsHealthy()) {
        throw MediaWorkerError(503, "worker_unavailable", "ASR worker is not healthy");
    }
    ApplyPendingLogLevelLocked();

    ScopedTempFile tempAudio(filenameExt.empty() ? std::string_view(".wav") : filenameExt);
    tempAudio.WriteAll(audioBytes);

    const std::string configJson = BuildLegacyConfigJson(
        temperature, std::nullopt, std::nullopt, std::nullopt, std::nullopt);
    const std::string payload =
        std::string("{\"wavPath\":") + JsonString(tempAudio.Utf8Path()) +
        ",\"segmentSec\":" + JsonFloat(std::max(0.0f, segmentSec)) +
        ",\"pastTextConditioning\":" + std::to_string(pastTextConditioning ? 1 : 0) +
        ",\"config\":" + configJson +
        ",\"forcedLanguage\":" + NullableJsonString(forcedLanguage) +
        ",\"systemPrompt\":" + NullableJsonString(systemPrompt) + "}";

    ipc::Frame req;
    req.header.protocol = ipc::kProtocolVersion;
    req.header.abi = ipc::kPublicAbiVersion;
    req.header.request_id = nextRequestId_++;
    if (nextRequestId_ == 0 || nextRequestId_ == (std::numeric_limits<uint64_t>::max)()) {
        nextRequestId_ = 1;
    }
    req.header.kind = "request";
    req.header.method = "asr.transcribe";
    req.header.payload_json = payload;

    bool terminalSeen = false;
    const ipc::Frame resp = worker_.request_stream(
        req,
        [&](const ipc::Frame& event) {
            if (event.header.kind != "event" || event.header.method != "asr.transcribe" ||
                event.header.request_id != req.header.request_id) {
                throw MediaWorkerError(500, "worker_protocol_error", "Invalid ASR stream event identity");
            }
            simdjson::dom::parser parser;
            simdjson::dom::element root;
            std::string_view kind;
            if (parser.parse(event.header.payload_json).get(root) == simdjson::SUCCESS &&
                root["event"].get_string().get(kind) == simdjson::SUCCESS &&
                kind == "end") {
                terminalSeen = true;
                return runtime::WorkerProcess::StreamEventAction::End;
            }
            return runtime::WorkerProcess::StreamEventAction::Continue;
        },
        std::chrono::minutes(10));

    if (resp.header.kind == "error") {
        const int code = ParseWorkerErrorCode(resp);
        throw MediaWorkerError(HttpStatusForWorkerCode(code), "asr_failed",
                               ParseWorkerErrorMessage(resp, "ASR transcription failed"));
    }

    simdjson::dom::parser parser;
    simdjson::dom::element root;
    uint64_t transcriptBytes = 0;
    uint64_t languageBytes = 0;
    if (resp.header.kind != "result" || resp.header.method != "asr.transcribe" ||
        !terminalSeen ||
        parser.parse(resp.header.payload_json).get(root) != simdjson::SUCCESS ||
        root["transcriptBytes"].get_uint64().get(transcriptBytes) != simdjson::SUCCESS ||
        root["languageBytes"].get_uint64().get(languageBytes) != simdjson::SUCCESS ||
        transcriptBytes > resp.attachment.size() ||
        languageBytes != resp.attachment.size() - transcriptBytes) {
        throw MediaWorkerError(500, "worker_protocol_error", "Malformed ASR result payload from worker");
    }

    AsrResult out;
    if (transcriptBytes > 0) {
        out.text.assign(reinterpret_cast<const char*>(resp.attachment.data()),
                        static_cast<size_t>(transcriptBytes));
    }
    if (languageBytes > 0) {
        out.language.assign(reinterpret_cast<const char*>(resp.attachment.data() + transcriptBytes),
                            static_cast<size_t>(languageBytes));
    }
    return out;
}

AlignResult MediaWorkerClient::Align(std::string_view audioBytes,
                                     std::string_view filenameExt,
                                     std::string_view text,
                                     std::string_view language) {
    if (audioBytes.empty()) {
        throw MediaWorkerError(400, "invalid_request", "Audio input must not be empty");
    }
    if (text.empty()) {
        throw MediaWorkerError(400, "invalid_request", "Alignment text must not be empty");
    }
    std::lock_guard<std::mutex> lock(mutex_);
    if (!IsHealthy()) {
        throw MediaWorkerError(503, "worker_unavailable", "ForcedAligner worker is not healthy");
    }
    ApplyPendingLogLevelLocked();

    ScopedTempFile tempAudio(filenameExt.empty() ? std::string_view(".wav") : filenameExt);
    tempAudio.WriteAll(audioBytes);

    const std::string effectiveLang = language.empty() ? std::string("Chinese") : std::string(language);
    const std::string payload =
        std::string("{\"wavPath\":") + JsonString(tempAudio.Utf8Path()) +
        ",\"text\":" + JsonString(text) +
        ",\"language\":" + JsonString(effectiveLang) + "}";

    const ipc::Frame resp = RequestLocked("align.file", payload, {}, std::chrono::minutes(10));
    if (resp.header.kind == "error") {
        const int code = ParseWorkerErrorCode(resp);
        throw MediaWorkerError(HttpStatusForWorkerCode(code), "align_failed",
                               ParseWorkerErrorMessage(resp, "Forced alignment failed"));
    }
    if (resp.header.kind != "result" || resp.header.method != "align.file") {
        throw MediaWorkerError(500, "worker_protocol_error", "Malformed alignment response from worker");
    }

    AlignResult result;
    result.text.assign(text);
    result.language = effectiveLang;
    result.items = ParseAlignmentResultPayload(resp.header.payload_json, resp.attachment);
    return result;
}

TtsResult MediaWorkerClient::Synthesize(const TtsRequestParams& params) {
    if (params.text.empty()) {
        throw MediaWorkerError(400, "invalid_request", "input text must not be empty");
    }
    std::lock_guard<std::mutex> lock(mutex_);
    if (!IsHealthy()) {
        throw MediaWorkerError(503, "worker_unavailable", "TTS worker is not healthy");
    }
    ApplyPendingLogLevelLocked();

    const bool rawPcm = (params.format == "pcm");
    // VoxCPM2 emits 48 kHz and needs the WAV result path (the in-memory result
    // has no sample-rate field). Keep the original fast path for Qwen TTS.
    const bool useSimpleInMemory =
        !voxcpm2Model_ && params.voice.empty() && params.instruct.empty() &&
        params.language.empty() && params.referenceAudioBytes.empty() &&
        params.referenceText.empty() && params.voiceCloneMode == 0 &&
        !params.useFixedSeed && !params.inferenceTimesteps &&
        !params.cfgValue && !params.maxPatches;

    const std::string configJson = BuildLegacyConfigJson(
        params.temperature, params.topP, params.topK, params.repetitionPenalty, params.maxTokens);

    if (useSimpleInMemory) {
        const std::string payload =
            std::string("{\"text\":") + JsonString(params.text) +
            ",\"embeddingCount\":0,\"elementSize\":4,\"byteCount\":0" +
            ",\"config\":" + configJson + "}";
        const ipc::Frame resp = RequestLocked("tts.synthesize_text_to_wav", payload, {}, std::chrono::minutes(10));
        if (resp.header.kind == "error") {
            const int code = ParseWorkerErrorCode(resp);
            throw MediaWorkerError(HttpStatusForWorkerCode(code), "tts_failed",
                                   ParseWorkerErrorMessage(resp, "TTS synthesis failed"));
        }
        simdjson::dom::parser parser;
        simdjson::dom::element root;
        uint64_t sampleCount = 0;
        uint64_t elementSize = 0;
        uint64_t byteCount = 0;
        if (resp.header.kind != "result" || resp.header.method != "tts.synthesize_text_to_wav" ||
            parser.parse(resp.header.payload_json).get(root) != simdjson::SUCCESS ||
            root["sampleCount"].get_uint64().get(sampleCount) != simdjson::SUCCESS ||
            root["elementSize"].get_uint64().get(elementSize) != simdjson::SUCCESS ||
            root["byteCount"].get_uint64().get(byteCount) != simdjson::SUCCESS ||
            elementSize != sizeof(float) ||
            byteCount != sampleCount * sizeof(float) ||
            byteCount != resp.attachment.size()) {
            throw MediaWorkerError(500, "worker_protocol_error", "Malformed TTS float32 result from worker");
        }
        std::vector<float> samples(static_cast<size_t>(sampleCount));
        if (!samples.empty()) {
            std::memcpy(samples.data(), resp.attachment.data(), resp.attachment.size());
        }
        TtsResult out;
        if (rawPcm) {
            out.audioBytes = EncodePcm16BytesFromFloat(samples.data(), samples.size());
            out.contentType = "audio/pcm";
        } else {
            out.audioBytes = EncodePcm16WavFromFloat(samples.data(), samples.size(), 24000, 1);
            out.contentType = "audio/wav";
        }
        return out;
    }

    std::unique_ptr<ScopedTempFile> refFile;
    std::string refPath;
    if (!params.referenceAudioBytes.empty()) {
        refFile = std::make_unique<ScopedTempFile>(
            params.referenceAudioExt.empty() ? std::string_view(".wav") : params.referenceAudioExt);
        refFile->WriteAll(params.referenceAudioBytes);
        refPath = refFile->Utf8Path();
    }

    ScopedTempFile outWav(".wav");
    const std::string payload =
        std::string("{\"text\":") + JsonString(params.text) +
        ",\"referenceAudioPath\":" + NullableJsonString(refPath) +
        ",\"speakerName\":" + NullableJsonString(params.voice) +
        ",\"instructText\":" + NullableJsonString(params.instruct) +
        ",\"language\":" + NullableJsonString(params.language) +
        ",\"config\":" + configJson +
        ",\"outputWavPath\":" + JsonString(outWav.Utf8Path()) +
        ",\"referenceText\":" + NullableJsonString(params.referenceText) +
        ",\"voiceCloneMode\":" + std::to_string(params.voiceCloneMode) +
        (params.useFixedSeed ? ",\"seed\":" + std::to_string(params.samplingSeed) : std::string()) +
        (params.inferenceTimesteps ? ",\"inferenceTimesteps\":" + std::to_string(*params.inferenceTimesteps) : std::string()) +
        (params.cfgValue ? ",\"cfgValue\":" + JsonFloat(*params.cfgValue) : std::string()) +
        (params.maxPatches ? ",\"maxPatches\":" + std::to_string(*params.maxPatches) : std::string()) +
        "}";

    const ipc::Frame resp = RequestLocked("tts.synthesize", payload, {}, std::chrono::minutes(10));
    if (resp.header.kind == "error") {
        const int code = ParseWorkerErrorCode(resp);
        throw MediaWorkerError(HttpStatusForWorkerCode(code), "tts_failed",
                               ParseWorkerErrorMessage(resp, "TTS synthesis failed"));
    }
    if (resp.header.kind != "result" || resp.header.method != "tts.synthesize") {
        throw MediaWorkerError(500, "worker_protocol_error", "Malformed TTS file result from worker");
    }

    const std::string rawWav = outWav.ReadAll();
    TtsResult out;
    out.audioBytes = NormalizeWavBytesToPcm16(rawWav, rawPcm);
    out.contentType = rawPcm ? "audio/pcm" : "audio/wav";
    return out;
}

std::vector<VisionDetection> MediaWorkerClient::DetectEncoded(std::string_view imageBytes,
                                                            float confidenceThreshold,
                                                            int maxDetections) {
    if (imageBytes.empty()) {
        throw MediaWorkerError(400, "invalid_request", "Image bytes must not be empty");
    }
    if (!std::isfinite(confidenceThreshold) || confidenceThreshold < 0.0f || confidenceThreshold > 1.0f) {
        throw MediaWorkerError(400, "invalid_parameter", "confidence must be in [0, 1]");
    }
    if (maxDetections < 1 || maxDetections > 300) {
        throw MediaWorkerError(400, "invalid_parameter", "max_detections must be in [1, 300]");
    }

    std::lock_guard<std::mutex> lock(mutex_);
    if (!IsHealthy()) {
        throw MediaWorkerError(503, "worker_unavailable", "YOLO worker is not healthy");
    }
    ApplyPendingLogLevelLocked();

    std::vector<std::byte> attachment(imageBytes.size());
    std::memcpy(attachment.data(), imageBytes.data(), imageBytes.size());

    const std::string payload =
        std::string("{\"confidenceThreshold\":") + JsonFloat(confidenceThreshold) +
        ",\"maxDetections\":" + std::to_string(maxDetections) +
        ",\"byteCount\":" + std::to_string(attachment.size()) + "}";

    const ipc::Frame resp = RequestLocked(
        "vision.detect_encoded", payload, std::move(attachment), std::chrono::minutes(5));
    if (resp.header.kind == "error") {
        const int code = ParseWorkerErrorCode(resp);
        throw MediaWorkerError(HttpStatusForWorkerCode(code), "vision_failed",
                               ParseWorkerErrorMessage(resp, "Vision detection failed"));
    }
    if (resp.header.kind != "result" || resp.header.method != "vision.detect_encoded") {
        throw MediaWorkerError(500, "worker_protocol_error", "Malformed vision detection response from worker");
    }
    return ParseDetectionResultJson(resp.header.payload_json);
}

DiffusionChatResult MediaWorkerClient::GenerateMessagesStream(
    std::string_view messagesJson,
    const DiffusionChatParams& params,
    const std::function<bool(std::string_view)>& onChunk,
    const std::function<bool()>& isCancelled,
    std::chrono::milliseconds timeout) {
    if (messagesJson.empty()) {
        throw MediaWorkerError(400, "invalid_request", "Messages JSON must not be empty");
    }
    std::lock_guard<std::mutex> lock(mutex_);
    if (!IsHealthy()) {
        throw MediaWorkerError(503, "worker_unavailable", "DiffusionGemma worker is not healthy");
    }
    ApplyPendingLogLevelLocked();

    // Reset context before each stateless HTTP chat completion so prior turns
    // or vision embedding overrides never leak across requests.
    const ipc::Frame resetResp = RequestLocked("engine.reset", "{}", {}, std::chrono::seconds(10));
    if (resetResp.header.kind != "result") {
        throw MediaWorkerError(500, "worker_reset_failed",
                               ParseWorkerErrorMessage(resetResp, "Failed resetting DiffusionGemma worker context"));
    }

    std::ostringstream cfg;
    cfg.imbue(std::locale::classic());
    cfg << "{\"max_new_tokens\":" << params.maxNewTokens
        << ",\"temperature\":" << JsonFloat(params.temperature)
        << ",\"top_k\":" << params.topK
        << ",\"top_p\":" << JsonFloat(params.topP)
        << ",\"repetition_penalty\":" << JsonFloat(params.repetitionPenalty)
        << ",\"presence_penalty\":" << JsonFloat(params.presencePenalty)
        << ",\"frequency_penalty\":" << JsonFloat(params.frequencyPenalty)
        << ",\"do_sample\":" << (params.doSample ? 1 : 0)
        << ",\"decode_chunk_size\":12"
        << ",\"stream_chunk_size\":4"
        << ",\"sampling_seed\":" << params.samplingSeed
        << ",\"use_fixed_seed\":" << (params.useFixedSeed ? 1 : 0) << "}";

    ipc::Frame req;
    req.header.protocol = ipc::kProtocolVersion;
    req.header.abi = ipc::kPublicAbiVersion;
    req.header.request_id = nextRequestId_++;
    if (nextRequestId_ == 0 || nextRequestId_ == (std::numeric_limits<uint64_t>::max)()) {
        nextRequestId_ = 1;
    }
    req.header.kind = "request";
    req.header.method = "generate.messages_stream";
    req.header.payload_json = std::string("{\"input\":") + JsonString(messagesJson) +
                              ",\"config\":" + cfg.str() + "}";

    DiffusionChatResult result;
    const ipc::Frame resp = worker_.request_stream(
        req,
        [&](const ipc::Frame& event) -> runtime::WorkerProcess::StreamEventAction {
            if (event.header.kind != "event" || event.header.method != "generate.messages_stream" ||
                event.header.request_id != req.header.request_id) {
                throw MediaWorkerError(500, "worker_protocol_error", "Invalid DiffusionGemma stream event identity");
            }
            simdjson::dom::parser parser;
            simdjson::dom::element root;
            std::string_view kind;
            if (parser.parse(event.header.payload_json).get(root) == simdjson::SUCCESS &&
                root["event"].get_string().get(kind) == simdjson::SUCCESS) {
                if (kind == "end") {
                    return runtime::WorkerProcess::StreamEventAction::End;
                }
                if (kind == "token") {
                    if (isCancelled && isCancelled()) {
                        result.cancelled = true;
                        return runtime::WorkerProcess::StreamEventAction::Cancel;
                    }
                    if (!event.attachment.empty()) {
                        std::string_view chunk(reinterpret_cast<const char*>(event.attachment.data()),
                                               event.attachment.size());
                        ++result.emittedChunks;
                        if (onChunk && !onChunk(chunk)) {
                            result.cancelled = true;
                            return runtime::WorkerProcess::StreamEventAction::Cancel;
                        }
                    }
                }
            }
            return runtime::WorkerProcess::StreamEventAction::Continue;
        },
        timeout,
        isCancelled);

    if (resp.header.kind == "error") {
        const int code = ParseWorkerErrorCode(resp);
        throw MediaWorkerError(HttpStatusForWorkerCode(code), "generation_failed",
                               ParseWorkerErrorMessage(resp, "DiffusionGemma generation failed"));
    }
    if (resp.header.kind != "result" || resp.header.method != "generate.messages_stream") {
        throw MediaWorkerError(500, "worker_protocol_error", "Malformed DiffusionGemma stream result from worker");
    }
    {
        simdjson::dom::parser resultParser;
        simdjson::dom::element root;
        if (resultParser.parse(resp.header.payload_json).get(root) == simdjson::SUCCESS) {
            uint64_t promptTokens = 0;
            uint64_t generatedTokens = 0;
            std::string_view finishReason;
            const bool hasPrompt = root["promptTokens"].get_uint64().get(promptTokens) == simdjson::SUCCESS;
            const bool hasGen = root["generatedTokens"].get_uint64().get(generatedTokens) == simdjson::SUCCESS;
            const bool hasReason = root["finishReason"].get_string().get(finishReason) == simdjson::SUCCESS;
            if (hasPrompt && hasGen &&
                promptTokens <= (std::numeric_limits<uint32_t>::max)() &&
                generatedTokens <= (std::numeric_limits<uint32_t>::max)()) {
                result.hasStats = true;
                result.promptTokens = static_cast<uint32_t>(promptTokens);
                result.generatedTokens = static_cast<uint32_t>(generatedTokens);
            }
            if (hasReason) {
                result.finishReason.assign(finishReason.data(), finishReason.size());
            }
        }
    }
    return result;
}

} // namespace aila::server
