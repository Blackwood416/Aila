#pragma once

#include "ipc/IpcProtocol.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace aila::runtime::v1media {

enum class ErrorKind {
    InvalidArgument,
    ProtocolError,
    WorkerError,
};

class RpcError : public std::runtime_error {
public:
    RpcError(ErrorKind kind, std::string message, int worker_code = 0)
        : std::runtime_error(std::move(message)), kind_(kind), worker_code_(worker_code) {}

    ErrorKind kind() const noexcept { return kind_; }
    int worker_code() const noexcept { return worker_code_; }

private:
    ErrorKind kind_;
    int worker_code_;
};

struct LegacyGenConfig {
    int max_new_tokens = 512;
    float temperature = 0.6f;
    int top_k = 20;
    float top_p = 0.95f;
    float repetition_penalty = 1.0f;
    float presence_penalty = 0.0f;
    float frequency_penalty = 0.0f;
    int do_sample = 1;
    int decode_chunk_size = 12;
    int stream_chunk_size = 4;
};

struct AsrTranscribeRequest {
    std::string wav_path;
    std::optional<LegacyGenConfig> config;
    std::optional<std::string> forced_language;
    std::optional<std::string> system_prompt;
    float segment_sec = 0.0f;
    int past_text_conditioning = 1;
};

struct AsrStreamEvent {
    enum class Kind { Token, End };
    Kind kind = Kind::Token;
    std::string token;
    uint64_t event_count = 0;
};

struct AsrTranscribeResult {
    std::string transcript;
    std::string language;
    uint64_t event_count = 0;
};

struct TtsSynthesizeRequest {
    std::string text;
    std::optional<std::string> reference_audio_path;
    std::optional<std::string> speaker_name;
    std::optional<std::string> instruct_text;
    std::optional<std::string> language;
    std::optional<LegacyGenConfig> config;
    std::optional<std::string> output_wav_path;
    std::optional<std::string> reference_text;
    int voice_clone_mode = 0;
    std::optional<uint64_t> seed;
    std::optional<int> inference_timesteps;
    std::optional<double> cfg_value;
    std::optional<int> max_patches;
};

struct TtsTextToWavRequest {
    std::string text;
    const float* speaker_embedding = nullptr;
    int speaker_embedding_len = 0;
    std::optional<LegacyGenConfig> config;
};

struct VisionDetectConfig {
    float confidence_threshold = 0.25f;
    int max_detections = 300;
};

struct VisionDetection {
    float x1 = 0.0f;
    float y1 = 0.0f;
    float x2 = 0.0f;
    float y2 = 0.0f;
    float confidence = 0.0f;
    int class_id = 0;
    std::string class_name;
};

struct AlignFileRequest {
    std::string wav_path;
    std::string text;
    std::string language;
};

struct AlignWordsRequest {
    const float* samples = nullptr;
    int sample_count = 0;
    int sample_rate = 16000;
    const std::vector<std::string>* input_words = nullptr;
};

struct AlignedWord {
    std::string text;
    int start_ms = 0;
    int end_ms = 0;
};

struct WorkerErrorPayload {
    int code = 6;
    std::string message;
};

// Pure host validation & JSON serialization helpers.
bool is_valid_utf8_no_nul(std::string_view value) noexcept;
bool is_finite_float(float value) noexcept;
bool validate_legacy_gen_config(const LegacyGenConfig& config) noexcept;
bool validate_vision_detect_config(const VisionDetectConfig& config) noexcept;

std::string json_string(std::string_view value);
std::string json_nullable_string(const std::optional<std::string>& value);
std::string json_float(float value);
std::string json_double(double value);
std::string serialize_legacy_gen_config(const std::optional<LegacyGenConfig>& config);

// Request builders (throw RpcError(ErrorKind::InvalidArgument, ...) on invalid inputs).
std::string build_asr_transcribe_payload(const AsrTranscribeRequest& request);
std::string build_tts_synthesize_payload(const TtsSynthesizeRequest& request);
std::pair<std::string, std::vector<std::byte>> build_tts_text_to_wav_request(
    const TtsTextToWavRequest& request);
std::pair<std::string, std::vector<std::byte>> build_vision_detect_encoded_request(
    const void* bytes, size_t size, const VisionDetectConfig& config);
std::string build_vision_detect_file_payload(
    std::string_view path, const VisionDetectConfig& config);
std::string build_align_file_payload(const AlignFileRequest& request);
std::pair<std::string, std::vector<std::byte>> build_align_words_request(
    const AlignWordsRequest& request, uint64_t request_id_for_header_check = 0);

// Strict response & error parsers (throw RpcError(ErrorKind::ProtocolError, ...) on malformed wire data).
WorkerErrorPayload parse_worker_error(
    const ipc::Frame& response,
    std::string_view expected_method,
    std::string_view fallback_message);

WorkerErrorPayload parse_worker_stream_error(
    const ipc::Frame& response,
    std::string_view expected_method,
    std::string_view fallback_message);

AsrStreamEvent parse_asr_stream_event(
    const ipc::Frame& event,
    uint64_t expected_request_id,
    bool terminal_already_seen);

AsrTranscribeResult parse_asr_transcribe_result(
    const ipc::Frame& response,
    bool terminal_seen);

std::vector<float> parse_float32_audio_result(
    const ipc::Frame& response,
    std::string_view expected_method);

std::vector<VisionDetection> parse_vision_detection_payload(std::string_view payload_json);

std::vector<VisionDetection> parse_vision_detection_result(
    const ipc::Frame& response,
    std::string_view expected_method);

std::vector<AlignedWord> parse_alignment_payload(
    std::string_view payload_json,
    const std::vector<std::byte>& attachment);

std::vector<AlignedWord> parse_alignment_result(
    const ipc::Frame& response,
    std::string_view expected_method);

} // namespace aila::runtime::v1media
