#pragma once

#include "runtime/WorkerProcess.hpp"
#include "server/ServerLog.hpp"

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace aila::server {

class MediaWorkerError : public std::runtime_error {
public:
    MediaWorkerError(int httpStatus, std::string code, std::string message)
        : std::runtime_error(std::move(message)), httpStatus_(httpStatus), code_(std::move(code)) {}

    int HttpStatus() const noexcept { return httpStatus_; }
    const std::string& Code() const noexcept { return code_; }

private:
    int httpStatus_;
    std::string code_;
};

struct AsrResult {
    std::string text;
    std::string language;
};

struct AlignedItem {
    std::string text;
    int startMs = 0;
    int endMs = 0;
};

struct AlignResult {
    std::string text;
    std::string language;
    std::vector<AlignedItem> items;
};

struct VisionDetection {
    float x1 = 0.0f;
    float y1 = 0.0f;
    float x2 = 0.0f;
    float y2 = 0.0f;
    float confidence = 0.0f;
    int classId = 0;
    std::string className;
};

struct TtsRequestParams {
    std::string text;
    std::string voice;          // speakerName (CustomVoice)
    std::string instruct;       // instructText (VoiceDesign / CustomVoice)
    std::string language;
    std::string referenceAudioBytes;
    std::string referenceAudioExt = ".wav";
    std::string referenceText;
    int voiceCloneMode = 0;
    std::string format = "wav"; // "wav" | "pcm"
    std::optional<double> temperature;
    std::optional<double> topP;
    std::optional<int> topK;
    std::optional<double> repetitionPenalty;
    std::optional<int> maxTokens;
    std::optional<int> inferenceTimesteps;
    std::optional<double> cfgValue;
    std::optional<int> maxPatches;
    uint64_t samplingSeed = 0;
    bool useFixedSeed = false;
};

struct TtsResult {
    std::string audioBytes;
    std::string contentType; // "audio/wav" or "audio/pcm"
};

struct DiffusionChatParams {
    uint32_t maxNewTokens = 256;
    double temperature = 0.6;
    double topP = 0.95;
    uint32_t topK = 20;
    double repetitionPenalty = 1.0;
    double presencePenalty = 0.0;
    double frequencyPenalty = 0.0;
    bool doSample = true;
    uint64_t samplingSeed = 0;
    bool useFixedSeed = false;
};

struct DiffusionChatResult {
    bool cancelled = false;
    uint64_t emittedChunks = 0;
    bool hasStats = false;
    uint32_t promptTokens = 0;
    uint32_t generatedTokens = 0;
    std::string finishReason;
};

// Pure-host audio / vision / base64 helpers (also covered by CPU unit tests).
std::string EncodePcm16WavFromFloat(const float* samples, size_t sampleCount,
                                    uint32_t sampleRate = 24000, uint16_t channels = 1);
std::string EncodePcm16BytesFromFloat(const float* samples, size_t sampleCount);
std::string NormalizeWavBytesToPcm16(std::string_view wavBytes, bool rawPcmOnly = false);
bool DecodeBase64Strict(std::string_view input, std::string& output);
std::vector<VisionDetection> ParseDetectionResultJson(std::string_view payloadJson);
std::vector<AlignedItem> ParseAlignmentResultPayload(std::string_view payloadJson,
                                                     const std::vector<std::byte>& attachment);

class MediaWorkerClient final {
public:
    MediaWorkerClient(std::string modality,
                      std::filesystem::path workerExecutable,
                      std::filesystem::path modelDirectory,
                      std::string expectedBuildId,
                      int maxSeqLen,
                      ServerLog& logger);
    ~MediaWorkerClient() noexcept;

    MediaWorkerClient(const MediaWorkerClient&) = delete;
    MediaWorkerClient& operator=(const MediaWorkerClient&) = delete;

    void Start(int initialLogLevel,
               const std::vector<runtime::EnvironmentDelta>& environmentDeltas = {});
    void Shutdown() noexcept;
    void SetLogLevel(int level);

    bool IsReady() const noexcept;
    bool IsHealthy() const;
    const std::string& Modality() const noexcept { return modality_; }
    const std::filesystem::path& ModelDirectory() const noexcept { return modelDirectory_; }
    bool IsVoxCpm2() const noexcept { return voxcpm2Model_; }
    const char* TtsBackendName() const noexcept { return voxcpm2Model_ ? "voxcpm2" : "qwen3_tts"; }
    std::string LastError() const;

    AsrResult Transcribe(std::string_view audioBytes,
                         std::string_view filenameExt,
                         std::string_view forcedLanguage = {},
                         std::string_view systemPrompt = {},
                         float segmentSec = 0.0f,
                         int pastTextConditioning = 1,
                         std::optional<double> temperature = std::nullopt);

    AlignResult Align(std::string_view audioBytes,
                      std::string_view filenameExt,
                      std::string_view text,
                      std::string_view language = "Chinese");

    TtsResult Synthesize(const TtsRequestParams& params);

    std::vector<VisionDetection> DetectEncoded(std::string_view imageBytes,
                                               float confidenceThreshold = 0.25f,
                                               int maxDetections = 100);

    DiffusionChatResult GenerateMessagesStream(
        std::string_view messagesJson,
        const DiffusionChatParams& params,
        const std::function<bool(std::string_view)>& onChunk,
        const std::function<bool()>& isCancelled,
        std::chrono::milliseconds timeout = std::chrono::minutes(10));

private:
    void ApplyPendingLogLevelLocked();
    ipc::Frame RequestLocked(std::string method,
                             std::string payloadJson,
                             std::vector<std::byte> attachment = {},
                             std::chrono::milliseconds timeout = std::chrono::minutes(10));

    const std::string modality_;
    const std::string logSource_;
    const std::filesystem::path workerExecutable_;
    const std::filesystem::path modelDirectory_;
    const std::string expectedBuildId_;
    const int maxSeqLen_;
    ServerLog& logger_;

    mutable std::mutex mutex_;
    runtime::WorkerProcess worker_;
    std::atomic<bool> ready_{false};
    std::atomic<bool> shuttingDown_{false};
    std::atomic<int> pendingLogLevel_{-1};
    uint64_t nextRequestId_ = 1;
    bool voxcpm2Model_ = false;
};

} // namespace aila::server
