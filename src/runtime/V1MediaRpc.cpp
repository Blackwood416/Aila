#include "runtime/V1MediaRpc.hpp"

#include "simdjson.h"

#include <cmath>
#include <cstring>
#include <iomanip>
#include <limits>
#include <locale>
#include <sstream>

namespace aila::runtime::v1media {
namespace {

RpcError invalid_argument(std::string detail) {
    return RpcError(ErrorKind::InvalidArgument, std::move(detail));
}

RpcError protocol_error(std::string_view detail) {
    return RpcError(ErrorKind::ProtocolError, "worker response was invalid: " + std::string(detail));
}

bool valid_optional_string(const std::optional<std::string>& value) noexcept {
    return !value.has_value() || is_valid_utf8_no_nul(*value);
}

std::string attachment_text(
    const std::vector<std::byte>& attachment,
    size_t offset,
    size_t count) {
    if (count == 0) {
        return {};
    }
    return std::string(
        reinterpret_cast<const char*>(attachment.data() + offset),
        count);
}

size_t count_object_fields(simdjson::dom::object object) {
    size_t fields = 0;
    for (auto field : object) {
        (void)field;
        ++fields;
    }
    return fields;
}

bool encoded_request_header_fits(
    std::string_view method,
    std::string_view payload,
    uint64_t request_id) {
    ipc::FrameHeader header;
    header.protocol = ipc::kProtocolVersion;
    header.abi = ipc::kPublicAbiVersion;
    header.request_id = request_id;
    header.kind = "request";
    header.method.assign(method);
    header.payload_json.assign(payload);
    size_t ignored = 0;
    return ipc::encoded_header_size(header, ignored);
}

std::string detection_config_fields(const VisionDetectConfig& config) {
    return std::string("\"confidenceThreshold\":") + json_float(config.confidence_threshold) +
           ",\"maxDetections\":" + std::to_string(config.max_detections);
}

} // namespace

bool is_valid_utf8_no_nul(std::string_view value) noexcept {
    return value.find('\0') == std::string_view::npos && simdjson::validate_utf8(value);
}

bool is_finite_float(float value) noexcept {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    return (bits & 0x7f800000u) != 0x7f800000u;
}

bool validate_legacy_gen_config(const LegacyGenConfig& config) noexcept {
    return is_finite_float(config.temperature) &&
           is_finite_float(config.top_p) &&
           is_finite_float(config.repetition_penalty) &&
           is_finite_float(config.presence_penalty) &&
           is_finite_float(config.frequency_penalty);
}

bool validate_vision_detect_config(const VisionDetectConfig& config) noexcept {
    return is_finite_float(config.confidence_threshold) &&
           config.confidence_threshold >= 0.0f &&
           config.confidence_threshold <= 1.0f &&
           config.max_detections >= 1 &&
           config.max_detections <= 300;
}

std::string json_string(std::string_view value) {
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

std::string json_nullable_string(const std::optional<std::string>& value) {
    if (!value.has_value()) {
        return "null";
    }
    return json_string(*value);
}

std::string json_float(float value) {
    std::ostringstream stream;
    stream.imbue(std::locale::classic());
    stream << std::setprecision((std::numeric_limits<float>::max_digits10)) << value;
    return stream.str();
}

std::string json_double(double value) {
    std::ostringstream stream;
    stream.imbue(std::locale::classic());
    stream << std::setprecision(9) << value;
    return stream.str();
}

std::string serialize_legacy_gen_config(const std::optional<LegacyGenConfig>& config) {
    if (!config.has_value()) {
        return "null";
    }
    return std::string("{") +
        "\"max_new_tokens\":" + std::to_string(config->max_new_tokens) + "," +
        "\"temperature\":" + json_float(config->temperature) + "," +
        "\"top_k\":" + std::to_string(config->top_k) + "," +
        "\"top_p\":" + json_float(config->top_p) + "," +
        "\"repetition_penalty\":" + json_float(config->repetition_penalty) + "," +
        "\"presence_penalty\":" + json_float(config->presence_penalty) + "," +
        "\"frequency_penalty\":" + json_float(config->frequency_penalty) + "," +
        "\"do_sample\":" + std::to_string(config->do_sample) + "," +
        "\"decode_chunk_size\":" + std::to_string(config->decode_chunk_size) + "," +
        "\"stream_chunk_size\":" + std::to_string(config->stream_chunk_size) + "}";
}

std::string build_asr_transcribe_payload(const AsrTranscribeRequest& request) {
    if (request.wav_path.empty() || !is_valid_utf8_no_nul(request.wav_path) ||
        !valid_optional_string(request.forced_language) ||
        !valid_optional_string(request.system_prompt) ||
        (request.config.has_value() && !validate_legacy_gen_config(*request.config)) ||
        !is_finite_float(request.segment_sec) || request.segment_sec < 0.0f) {
        throw invalid_argument("ASR transcription arguments are invalid");
    }
    return std::string("{\"wavPath\":") + json_string(request.wav_path) +
           ",\"config\":" + serialize_legacy_gen_config(request.config) +
           ",\"forcedLanguage\":" + json_nullable_string(request.forced_language) +
           ",\"systemPrompt\":" + json_nullable_string(request.system_prompt) +
           ",\"segmentSec\":" + json_float(request.segment_sec) +
           ",\"pastTextConditioning\":" + std::to_string(request.past_text_conditioning) + "}";
}

std::string build_tts_synthesize_payload(const TtsSynthesizeRequest& request) {
    if (!is_valid_utf8_no_nul(request.text) ||
        !valid_optional_string(request.reference_audio_path) ||
        !valid_optional_string(request.speaker_name) ||
        !valid_optional_string(request.instruct_text) ||
        !valid_optional_string(request.language) ||
        !valid_optional_string(request.output_wav_path) ||
        !valid_optional_string(request.reference_text) ||
        (request.config.has_value() && !validate_legacy_gen_config(*request.config)) ||
        (request.cfg_value.has_value() && !std::isfinite(*request.cfg_value))) {
        throw invalid_argument("TTS synthesis arguments are invalid");
    }
    std::string payload = std::string("{\"text\":") + json_string(request.text) +
        ",\"referenceAudioPath\":" + json_nullable_string(request.reference_audio_path) +
        ",\"speakerName\":" + json_nullable_string(request.speaker_name) +
        ",\"instructText\":" + json_nullable_string(request.instruct_text) +
        ",\"language\":" + json_nullable_string(request.language) +
        ",\"config\":" + serialize_legacy_gen_config(request.config);
    if (request.output_wav_path.has_value()) {
        payload += ",\"outputWavPath\":" + json_string(*request.output_wav_path);
    }
    payload += ",\"referenceText\":" + json_nullable_string(request.reference_text) +
               ",\"voiceCloneMode\":" + std::to_string(request.voice_clone_mode);
    if (request.seed.has_value()) {
        payload += ",\"seed\":" + std::to_string(*request.seed);
    }
    if (request.inference_timesteps.has_value()) {
        payload += ",\"inferenceTimesteps\":" + std::to_string(*request.inference_timesteps);
    }
    if (request.cfg_value.has_value()) {
        payload += ",\"cfgValue\":" + json_double(*request.cfg_value);
    }
    if (request.max_patches.has_value()) {
        payload += ",\"maxPatches\":" + std::to_string(*request.max_patches);
    }
    payload += "}";
    return payload;
}

std::pair<std::string, std::vector<std::byte>> build_tts_text_to_wav_request(
    const TtsTextToWavRequest& request) {
    if (!is_valid_utf8_no_nul(request.text) ||
        (request.config.has_value() && !validate_legacy_gen_config(*request.config))) {
        throw invalid_argument("TTS text synthesis arguments are invalid");
    }
    const int normalized_embedding_len =
        request.speaker_embedding != nullptr && request.speaker_embedding_len > 0
            ? request.speaker_embedding_len
            : 0;
    const size_t bytes = static_cast<size_t>(normalized_embedding_len) * sizeof(float);
    if (bytes > ipc::kMaxAttachmentBytes) {
        throw invalid_argument("speaker embedding is too large");
    }
    std::vector<std::byte> attachment(bytes);
    if (bytes != 0) {
        std::memcpy(attachment.data(), request.speaker_embedding, bytes);
    }
    std::string payload = std::string("{\"text\":") + json_string(request.text) +
        ",\"embeddingCount\":" + std::to_string(normalized_embedding_len) +
        ",\"elementSize\":4,\"byteCount\":" + std::to_string(bytes) +
        ",\"config\":" + serialize_legacy_gen_config(request.config) + "}";
    return {std::move(payload), std::move(attachment)};
}

std::pair<std::string, std::vector<std::byte>> build_vision_detect_encoded_request(
    const void* bytes, size_t size, const VisionDetectConfig& config) {
    if (bytes == nullptr || size == 0 || size > ipc::kMaxAttachmentBytes ||
        !validate_vision_detect_config(config)) {
        throw invalid_argument("encoded detection arguments are invalid");
    }
    std::vector<std::byte> attachment(size);
    std::memcpy(attachment.data(), bytes, size);
    std::string payload = "{" + detection_config_fields(config) +
        ",\"byteCount\":" + std::to_string(size) + "}";
    return {std::move(payload), std::move(attachment)};
}

std::string build_vision_detect_file_payload(
    std::string_view path, const VisionDetectConfig& config) {
    if (path.empty() || !is_valid_utf8_no_nul(path) || !validate_vision_detect_config(config)) {
        throw invalid_argument("detection file arguments are invalid");
    }
    return "{" + detection_config_fields(config) + ",\"path\":" + json_string(path) + "}";
}

std::string build_align_file_payload(const AlignFileRequest& request) {
    if (request.wav_path.empty() || !is_valid_utf8_no_nul(request.wav_path) ||
        request.text.empty() || !is_valid_utf8_no_nul(request.text) ||
        request.language.empty() || !is_valid_utf8_no_nul(request.language)) {
        throw invalid_argument("alignment file arguments are invalid");
    }
    return std::string("{\"wavPath\":") + json_string(request.wav_path) +
           ",\"text\":" + json_string(request.text) +
           ",\"language\":" + json_string(request.language) + "}";
}

std::pair<std::string, std::vector<std::byte>> build_align_words_request(
    const AlignWordsRequest& request, uint64_t request_id_for_header_check) {
    if (request.samples == nullptr || request.sample_count <= 0 ||
        request.input_words == nullptr || request.input_words->empty() ||
        request.input_words->size() > static_cast<size_t>((std::numeric_limits<int>::max)()) ||
        static_cast<size_t>(request.sample_count) > ipc::kMaxAttachmentBytes / sizeof(float)) {
        throw invalid_argument("pre-tokenized alignment arguments are invalid");
    }
    const size_t audio_bytes = static_cast<size_t>(request.sample_count) * sizeof(float);
    size_t total_bytes = audio_bytes;
    for (const std::string& word : *request.input_words) {
        if (!is_valid_utf8_no_nul(word) || word.size() > ipc::kMaxAttachmentBytes - total_bytes) {
            throw invalid_argument("pre-tokenized alignment words are invalid or too large");
        }
        total_bytes += word.size();
    }

    std::string lengths = "[";
    for (size_t index = 0; index < request.input_words->size(); ++index) {
        if (index != 0) {
            lengths += ',';
        }
        lengths += std::to_string((*request.input_words)[index].size());
    }
    lengths += ']';

    std::string payload = std::string("{\"sampleCount\":") +
        std::to_string(request.sample_count) + ",\"sampleRate\":" +
        std::to_string(request.sample_rate) + ",\"elementSize\":" +
        std::to_string(sizeof(float)) + ",\"audioByteCount\":" +
        std::to_string(audio_bytes) + ",\"wordCount\":" +
        std::to_string(request.input_words->size()) + ",\"wordByteLengths\":" + lengths +
        ",\"byteCount\":" + std::to_string(total_bytes) + "}";

    if (request_id_for_header_check != 0 &&
        !encoded_request_header_fits("align.words", payload, request_id_for_header_check)) {
        throw invalid_argument("pre-tokenized alignment metadata is too large");
    }

    std::vector<std::byte> attachment(total_bytes);
    std::memcpy(attachment.data(), request.samples, audio_bytes);
    size_t offset = audio_bytes;
    for (const std::string& word : *request.input_words) {
        if (!word.empty()) {
            std::memcpy(attachment.data() + offset, word.data(), word.size());
            offset += word.size();
        }
    }
    return {std::move(payload), std::move(attachment)};
}

WorkerErrorPayload parse_worker_error(
    const ipc::Frame& response,
    std::string_view expected_method,
    std::string_view fallback_message) {
    if (response.header.method != expected_method) {
        throw protocol_error("method did not match the request");
    }
    if (response.header.kind != "error") {
        throw protocol_error("kind was neither result nor error");
    }
    if (!response.attachment.empty()) {
        throw protocol_error("error response contained an attachment");
    }
    simdjson::dom::parser parser;
    simdjson::dom::element payload;
    int64_t code = 0;
    std::string_view message;
    if (!simdjson::validate_utf8(response.header.payload_json) ||
        parser.parse(response.header.payload_json).get(payload) != simdjson::SUCCESS ||
        payload["code"].get_int64().get(code) != simdjson::SUCCESS ||
        payload["message"].get_string().get(message) != simdjson::SUCCESS ||
        code < 0 || code > (std::numeric_limits<int>::max)()) {
        throw protocol_error("error payload requires integer code and string message");
    }
    return {
        code == 0 ? 6 : static_cast<int>(code),
        message.empty() ? std::string(fallback_message) : std::string(message),
    };
}

WorkerErrorPayload parse_worker_stream_error(
    const ipc::Frame& response,
    std::string_view expected_method,
    std::string_view fallback_message) {
    if (response.header.method != expected_method ||
        response.header.kind != "error" ||
        !response.attachment.empty()) {
        throw protocol_error("stream error response identity was invalid");
    }
    simdjson::dom::parser parser;
    simdjson::dom::element payload;
    simdjson::dom::object object;
    int64_t code = 0;
    uint64_t event_count = 0;
    std::string_view message;
    if (!simdjson::validate_utf8(response.header.payload_json) ||
        parser.parse(response.header.payload_json).get(payload) != simdjson::SUCCESS ||
        payload.get_object().get(object) != simdjson::SUCCESS ||
        object["code"].get_int64().get(code) != simdjson::SUCCESS ||
        object["message"].get_string().get(message) != simdjson::SUCCESS ||
        object["eventCount"].get_uint64().get(event_count) != simdjson::SUCCESS ||
        code < 0 || code > (std::numeric_limits<int>::max)() ||
        event_count == 0 || event_count > ipc::kMaxStreamEventCount) {
        throw protocol_error("stream error payload requires code, message, and bounded eventCount");
    }
    if (count_object_fields(object) != 3) {
        throw protocol_error("stream error payload contained unexpected fields");
    }
    return {
        code == 0 ? 6 : static_cast<int>(code),
        message.empty() ? std::string(fallback_message) : std::string(message),
    };
}

AsrStreamEvent parse_asr_stream_event(
    const ipc::Frame& event,
    uint64_t expected_request_id,
    bool terminal_already_seen) {
    if (event.header.protocol != ipc::kProtocolVersion ||
        event.header.abi != ipc::kPublicAbiVersion ||
        event.header.kind != "event" ||
        event.header.method != "asr.transcribe" ||
        event.header.request_id != expected_request_id ||
        terminal_already_seen) {
        throw protocol_error("ASR token event identity was invalid");
    }
    simdjson::dom::parser parser;
    simdjson::dom::element root;
    simdjson::dom::object object;
    std::string_view kind;
    if (!simdjson::validate_utf8(event.header.payload_json) ||
        parser.parse(event.header.payload_json).get(root) != simdjson::SUCCESS ||
        root.get_object().get(object) != simdjson::SUCCESS ||
        object["event"].get_string().get(kind) != simdjson::SUCCESS) {
        throw protocol_error("ASR token event schema was invalid");
    }
    const size_t fields = count_object_fields(object);
    if (kind == "end") {
        uint64_t count = 0;
        if (fields != 2 || !event.attachment.empty() ||
            object["eventCount"].get_uint64().get(count) != simdjson::SUCCESS ||
            count == 0 || count > ipc::kMaxStreamEventCount) {
            throw protocol_error("ASR terminal event schema was invalid");
        }
        AsrStreamEvent out;
        out.kind = AsrStreamEvent::Kind::End;
        out.event_count = count;
        return out;
    }
    uint64_t bytes = 0;
    if (kind != "token" || fields != 2 ||
        object["byteCount"].get_uint64().get(bytes) != simdjson::SUCCESS ||
        bytes != event.attachment.size()) {
        throw protocol_error("ASR token event attachment was invalid");
    }
    std::string token = attachment_text(event.attachment, 0, event.attachment.size());
    if (!is_valid_utf8_no_nul(token)) {
        throw protocol_error("ASR token event was not valid UTF-8");
    }
    AsrStreamEvent out;
    out.kind = AsrStreamEvent::Kind::Token;
    out.token = std::move(token);
    return out;
}

AsrTranscribeResult parse_asr_transcribe_result(
    const ipc::Frame& response,
    bool terminal_seen) {
    simdjson::dom::parser parser;
    simdjson::dom::element root;
    simdjson::dom::object object;
    uint64_t transcript_bytes = 0;
    uint64_t language_bytes = 0;
    uint64_t event_count = 0;
    if (response.header.kind != "result" ||
        response.header.method != "asr.transcribe" ||
        !simdjson::validate_utf8(response.header.payload_json) ||
        parser.parse(response.header.payload_json).get(root) != simdjson::SUCCESS ||
        root.get_object().get(object) != simdjson::SUCCESS ||
        object["transcriptBytes"].get_uint64().get(transcript_bytes) != simdjson::SUCCESS ||
        object["languageBytes"].get_uint64().get(language_bytes) != simdjson::SUCCESS ||
        object["eventCount"].get_uint64().get(event_count) != simdjson::SUCCESS ||
        transcript_bytes > response.attachment.size() ||
        language_bytes != response.attachment.size() - transcript_bytes ||
        !terminal_seen) {
        throw protocol_error("ASR result lengths were invalid");
    }
    if (count_object_fields(object) != 3) {
        throw protocol_error("ASR result contained unexpected fields");
    }
    AsrTranscribeResult result;
    result.transcript = attachment_text(
        response.attachment, 0, static_cast<size_t>(transcript_bytes));
    result.language = attachment_text(
        response.attachment,
        static_cast<size_t>(transcript_bytes),
        static_cast<size_t>(language_bytes));
    result.event_count = event_count;
    if (!is_valid_utf8_no_nul(result.transcript) || !is_valid_utf8_no_nul(result.language)) {
        throw protocol_error("ASR result strings were invalid");
    }
    return result;
}

std::vector<float> parse_float32_audio_result(
    const ipc::Frame& response,
    std::string_view expected_method) {
    if (response.header.kind != "result" || response.header.method != expected_method) {
        throw protocol_error("audio result identity did not match request");
    }
    simdjson::dom::parser parser;
    simdjson::dom::element root;
    simdjson::dom::object object;
    uint64_t count = 0;
    uint64_t element_size = 0;
    uint64_t bytes = 0;
    if (!simdjson::validate_utf8(response.header.payload_json) ||
        parser.parse(response.header.payload_json).get(root) != simdjson::SUCCESS ||
        root.get_object().get(object) != simdjson::SUCCESS ||
        object["sampleCount"].get_uint64().get(count) != simdjson::SUCCESS ||
        object["elementSize"].get_uint64().get(element_size) != simdjson::SUCCESS ||
        object["byteCount"].get_uint64().get(bytes) != simdjson::SUCCESS ||
        count > static_cast<uint64_t>((std::numeric_limits<int>::max)()) ||
        element_size != sizeof(float) ||
        count > (std::numeric_limits<size_t>::max)() / sizeof(float) ||
        bytes != count * sizeof(float) ||
        bytes != response.attachment.size()) {
        throw protocol_error("audio result shape did not match float32 attachment");
    }
    if (count_object_fields(object) != 3) {
        throw protocol_error("audio result contained unexpected fields");
    }
    std::vector<float> output(static_cast<size_t>(count));
    if (!output.empty()) {
        std::memcpy(output.data(), response.attachment.data(), response.attachment.size());
    }
    for (const float value : output) {
        if (!is_finite_float(value)) {
            throw protocol_error("audio result contained non-finite samples");
        }
    }
    return output;
}

std::vector<VisionDetection> parse_vision_detection_payload(std::string_view payload_json) {
    if (!simdjson::validate_utf8(payload_json)) {
        throw protocol_error("detection result encoding was invalid");
    }
    simdjson::dom::parser parser;
    simdjson::dom::element root;
    simdjson::dom::object object;
    simdjson::dom::array entries;
    if (parser.parse(payload_json.data(), payload_json.size()).get(root) != simdjson::SUCCESS ||
        root.get_object().get(object) != simdjson::SUCCESS ||
        object["detections"].get_array().get(entries) != simdjson::SUCCESS) {
        throw protocol_error("detection result shape was invalid");
    }
    if (count_object_fields(object) != 1) {
        throw protocol_error("detection result contained extra fields");
    }
    std::vector<VisionDetection> output;
    for (simdjson::dom::element element : entries) {
        if (output.size() >= 300) {
            throw protocol_error("detection result exceeded limit");
        }
        simdjson::dom::object entry;
        double x1 = 0, y1 = 0, x2 = 0, y2 = 0, confidence = 0;
        int64_t class_id = 0;
        std::string_view class_name;
        if (element.get_object().get(entry) != simdjson::SUCCESS ||
            entry["x1"].get_double().get(x1) != simdjson::SUCCESS ||
            entry["y1"].get_double().get(y1) != simdjson::SUCCESS ||
            entry["x2"].get_double().get(x2) != simdjson::SUCCESS ||
            entry["y2"].get_double().get(y2) != simdjson::SUCCESS ||
            entry["confidence"].get_double().get(confidence) != simdjson::SUCCESS ||
            entry["classId"].get_int64().get(class_id) != simdjson::SUCCESS ||
            entry["className"].get_string().get(class_name) != simdjson::SUCCESS ||
            !std::isfinite(x1) || !std::isfinite(y1) || !std::isfinite(x2) ||
            !std::isfinite(y2) || !std::isfinite(confidence) ||
            confidence < 0.0 || confidence > 1.0 ||
            class_id < 0 || class_id > (std::numeric_limits<int>::max)() ||
            !is_valid_utf8_no_nul(class_name)) {
            throw protocol_error("detection entry was invalid");
        }
        if (count_object_fields(entry) != 7) {
            throw protocol_error("detection entry contained extra fields");
        }
        output.push_back({
            static_cast<float>(x1),
            static_cast<float>(y1),
            static_cast<float>(x2),
            static_cast<float>(y2),
            static_cast<float>(confidence),
            static_cast<int>(class_id),
            std::string(class_name),
        });
    }
    return output;
}

std::vector<VisionDetection> parse_vision_detection_result(
    const ipc::Frame& response,
    std::string_view expected_method) {
    if (response.header.kind != "result" ||
        response.header.method != expected_method ||
        !response.attachment.empty()) {
        throw protocol_error("detection result identity or attachment was invalid");
    }
    return parse_vision_detection_payload(response.header.payload_json);
}

std::vector<AlignedWord> parse_alignment_payload(
    std::string_view payload_json,
    const std::vector<std::byte>& attachment) {
    if (!simdjson::validate_utf8(payload_json)) {
        throw protocol_error("alignment result encoding was invalid");
    }
    simdjson::dom::parser parser;
    simdjson::dom::element root;
    simdjson::dom::object object;
    simdjson::dom::array entries;
    uint64_t count = 0;
    uint64_t text_bytes = 0;
    if (parser.parse(payload_json.data(), payload_json.size()).get(root) != simdjson::SUCCESS ||
        root.get_object().get(object) != simdjson::SUCCESS ||
        object["wordCount"].get_uint64().get(count) != simdjson::SUCCESS ||
        object["textByteCount"].get_uint64().get(text_bytes) != simdjson::SUCCESS ||
        object["words"].get_array().get(entries) != simdjson::SUCCESS ||
        count > static_cast<uint64_t>((std::numeric_limits<int>::max)()) ||
        text_bytes != attachment.size()) {
        throw protocol_error("alignment result shape was invalid");
    }
    if (count_object_fields(object) != 3) {
        throw protocol_error("alignment result contained unexpected fields");
    }
    std::vector<AlignedWord> output;
    output.reserve(static_cast<size_t>(count));
    size_t expected_offset = 0;
    for (simdjson::dom::element entry_element : entries) {
        simdjson::dom::object entry;
        uint64_t offset = 0;
        uint64_t bytes = 0;
        int64_t start = 0;
        int64_t end = 0;
        if (entry_element.get_object().get(entry) != simdjson::SUCCESS ||
            entry["textOffset"].get_uint64().get(offset) != simdjson::SUCCESS ||
            entry["textBytes"].get_uint64().get(bytes) != simdjson::SUCCESS ||
            entry["startMs"].get_int64().get(start) != simdjson::SUCCESS ||
            entry["endMs"].get_int64().get(end) != simdjson::SUCCESS ||
            output.size() >= count ||
            offset != expected_offset ||
            bytes > attachment.size() - expected_offset ||
            start < (std::numeric_limits<int>::min)() ||
            start > (std::numeric_limits<int>::max)() ||
            end < (std::numeric_limits<int>::min)() ||
            end > (std::numeric_limits<int>::max)()) {
            throw protocol_error("alignment word metadata was invalid");
        }
        if (count_object_fields(entry) != 4) {
            throw protocol_error("alignment word metadata contained unexpected fields");
        }
        std::string text = attachment_text(attachment, expected_offset, static_cast<size_t>(bytes));
        if (!is_valid_utf8_no_nul(text)) {
            throw protocol_error("alignment word text was not C-string-safe UTF-8");
        }
        output.push_back({std::move(text), static_cast<int>(start), static_cast<int>(end)});
        expected_offset += static_cast<size_t>(bytes);
    }
    if (output.size() != count || expected_offset != attachment.size()) {
        throw protocol_error("alignment result count or text bytes did not match");
    }
    return output;
}

std::vector<AlignedWord> parse_alignment_result(
    const ipc::Frame& response,
    std::string_view expected_method) {
    if (response.header.kind != "result" || response.header.method != expected_method) {
        throw protocol_error("alignment result identity did not match request");
    }
    return parse_alignment_payload(response.header.payload_json, response.attachment);
}

} // namespace aila::runtime::v1media
