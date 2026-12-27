#include "runtime/V1MediaRpc.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace aila::runtime::v1media;

void expect(bool cond, const char* msg) {
    if (!cond) {
        throw std::runtime_error(std::string("V1MediaRpcTests FAILED: ") + msg);
    }
}

template <typename Fn>
void expect_rpc_error(Fn&& fn, ErrorKind expected_kind, const char* msg) {
    try {
        fn();
    } catch (const RpcError& err) {
        if (err.kind() != expected_kind) {
            throw std::runtime_error(std::string("V1MediaRpcTests FAILED (wrong ErrorKind): ") + msg);
        }
        return;
    }
    throw std::runtime_error(std::string("V1MediaRpcTests FAILED (expected RpcError): ") + msg);
}

std::vector<std::byte> to_bytes(std::string_view text) {
    std::vector<std::byte> out(text.size());
    if (!text.empty()) {
        std::memcpy(out.data(), text.data(), text.size());
    }
    return out;
}

void test_utf8_and_float_validation() {
    expect(is_valid_utf8_no_nul("hello world"), "ASCII should be valid");
    expect(is_valid_utf8_no_nul("\xE4\xB8\xAD\xE6\x96\x87"), "UTF-8 CJK should be valid");
    expect(!is_valid_utf8_no_nul(std::string("abc\0def", 7)), "embedded NUL must be rejected");
    expect(!is_valid_utf8_no_nul("\xFF\xFE"), "invalid UTF-8 bytes must be rejected");
    expect(is_finite_float(0.0f) && is_finite_float(-1.5f), "finite floats");
    expect(!is_finite_float(std::numeric_limits<float>::quiet_NaN()), "NaN must be rejected");
    expect(!is_finite_float(std::numeric_limits<float>::infinity()), "Inf must be rejected");
}

void test_request_builders() {
    // 1. ASR transcribe payload
    {
        AsrTranscribeRequest req;
        req.wav_path = "/tmp/sample.wav";
        req.forced_language = "en";
        const std::string payload = build_asr_transcribe_payload(req);
        expect(payload.find("\"wavPath\":\"/tmp/sample.wav\"") != std::string::npos, "wavPath serialized");
        expect(payload.find("\"forcedLanguage\":\"en\"") != std::string::npos, "forcedLanguage serialized");

        req.wav_path = "\xC0\xAF";
        expect_rpc_error([&] { (void)build_asr_transcribe_payload(req); },
                         ErrorKind::InvalidArgument, "invalid UTF-8 wavPath must fail");
    }

    // 2. TTS synthesize & text-to-wav requests
    {
        TtsSynthesizeRequest req;
        req.text = "Hello world";
        req.output_wav_path = "/tmp/out.wav";
        req.config = LegacyGenConfig{};
        req.config->temperature = std::numeric_limits<float>::quiet_NaN();
        expect_rpc_error([&] { (void)build_tts_synthesize_payload(req); },
                         ErrorKind::InvalidArgument, "NaN temperature must fail");

        req.config->temperature = 0.7f;
        const std::string payload = build_tts_synthesize_payload(req);
        expect(payload.find("\"text\":\"Hello world\"") != std::string::npos, "TTS text serialized");
        expect(payload.find("\"outputWavPath\":\"/tmp/out.wav\"") != std::string::npos, "outputWavPath serialized");
    }
    {
        const float emb[2] = {0.5f, -0.25f};
        TtsTextToWavRequest req;
        req.text = "Speak this";
        req.speaker_embedding = emb;
        req.speaker_embedding_len = 2;
        const auto [payload, attachment] = build_tts_text_to_wav_request(req);
        expect(payload.find("\"text\":\"Speak this\"") != std::string::npos, "text_to_wav text serialized");
        expect(attachment.size() == sizeof(emb), "speaker embedding attachment preserved");
    }

    // 3. Vision detect encoded & file requests
    {
        const uint8_t png[4] = {0x89, 0x50, 0x4E, 0x47};
        VisionDetectConfig cfg;
        cfg.confidence_threshold = 0.25f;
        cfg.max_detections = 100;
        const auto [payload, attachment] = build_vision_detect_encoded_request(png, sizeof(png), cfg);
        expect(attachment.size() == 4, "vision attachment preserved");
        expect(payload.find("\"maxDetections\":100") != std::string::npos, "maxDetections serialized");

        cfg.confidence_threshold = std::numeric_limits<float>::infinity();
        expect_rpc_error([&] { (void)build_vision_detect_encoded_request(png, sizeof(png), cfg); },
                         ErrorKind::InvalidArgument, "Inf threshold must fail");
    }

    // 4. Align file & align words requests
    {
        AlignFileRequest req;
        req.wav_path = "/tmp/in.wav";
        req.text = "hello world";
        req.language = "en";
        const std::string payload = build_align_file_payload(req);
        expect(payload.find("\"wavPath\":\"/tmp/in.wav\"") != std::string::npos, "align wavPath serialized");

        const float pcm[3] = {0.1f, -0.2f, 0.3f};
        const std::vector<std::string> words = {"hello", "world"};
        AlignWordsRequest wreq;
        wreq.samples = pcm;
        wreq.sample_count = 3;
        wreq.sample_rate = 16000;
        wreq.input_words = &words;
        const auto [wpayload, watt] = build_align_words_request(wreq, 1);
        expect(watt.size() == sizeof(pcm) + std::string("helloworld").size(),
               "align_words attachment includes PCM + UTF-8 word bytes");
        expect(wpayload.find("\"sampleRate\":16000") != std::string::npos, "align_words sampleRate");
    }
}

void test_parsers_valid_and_strict_rejections() {
    // 1. ASR stream event & transcribe result
    {
        aila::ipc::Frame ev;
        ev.header.request_id = 7;
        ev.header.kind = "event";
        ev.header.method = "asr.transcribe";
        ev.header.payload_json = R"({"event":"token","byteCount":5})";
        ev.attachment = to_bytes("hello");
        const AsrStreamEvent parsed_ev = parse_asr_stream_event(ev, 7, false);
        expect(parsed_ev.kind == AsrStreamEvent::Kind::Token && parsed_ev.token == "hello",
               "ASR stream token event");

        aila::ipc::Frame end_ev;
        end_ev.header.request_id = 7;
        end_ev.header.kind = "event";
        end_ev.header.method = "asr.transcribe";
        end_ev.header.payload_json = R"({"event":"end","eventCount":2})";
        const AsrStreamEvent parsed_end = parse_asr_stream_event(end_ev, 7, false);
        expect(parsed_end.kind == AsrStreamEvent::Kind::End && parsed_end.event_count == 2,
               "ASR stream end event");

        aila::ipc::Frame frame;
        frame.header.kind = "result";
        frame.header.method = "asr.transcribe";
        frame.attachment = to_bytes("hello worlden");
        frame.header.payload_json = R"({"transcriptBytes":11,"languageBytes":2,"eventCount":2})";
        const AsrTranscribeResult res = parse_asr_transcribe_result(frame, true);
        expect(res.transcript == "hello world" && res.language == "en" && res.event_count == 2,
               "ASR result fields");

        frame.header.payload_json = R"({"transcriptBytes":11,"languageBytes":2,"eventCount":2,"extra":1})";
        expect_rpc_error([&] { (void)parse_asr_transcribe_result(frame, true); },
                         ErrorKind::ProtocolError, "extra ASR field must be rejected");
    }

    // 2. Float32 audio result
    {
        aila::ipc::Frame frame;
        frame.header.kind = "result";
        frame.header.method = "tts.synthesize_text_to_wav";
        const float samples[2] = {0.25f, -0.5f};
        frame.attachment.resize(sizeof(samples));
        std::memcpy(frame.attachment.data(), samples, sizeof(samples));
        frame.header.payload_json = R"({"sampleCount":2,"elementSize":4,"byteCount":8})";

        const std::vector<float> audio = parse_float32_audio_result(frame, "tts.synthesize_text_to_wav");
        expect(audio.size() == 2 && audio[0] == 0.25f && audio[1] == -0.5f, "audio samples decoded");

        frame.header.payload_json = R"({"sampleCount":3,"elementSize":4,"byteCount":12})";
        expect_rpc_error([&] { (void)parse_float32_audio_result(frame, "tts.synthesize_text_to_wav"); },
                         ErrorKind::ProtocolError, "mismatched sampleCount must fail");

        // Non-finite float sample rejected
        const float bad_samples[2] = {0.25f, std::numeric_limits<float>::quiet_NaN()};
        std::memcpy(frame.attachment.data(), bad_samples, sizeof(bad_samples));
        frame.header.payload_json = R"({"sampleCount":2,"elementSize":4,"byteCount":8})";
        expect_rpc_error([&] { (void)parse_float32_audio_result(frame, "tts.synthesize_text_to_wav"); },
                         ErrorKind::ProtocolError, "NaN audio sample must fail");
    }

    // 3. Vision detection result
    {
        aila::ipc::Frame frame;
        frame.header.kind = "result";
        frame.header.method = "vision.detect_encoded";
        frame.header.payload_json =
            R"({"detections":[{"x1":10.5,"y1":20.5,"x2":100.0,"y2":200.0,"confidence":0.95,"classId":0,"className":"person"}]})";
        const auto dets = parse_vision_detection_result(frame, "vision.detect_encoded");
        expect(dets.size() == 1 && dets[0].class_name == "person" && dets[0].class_id == 0,
               "detection decoded");

        frame.header.payload_json =
            R"({"detections":[{"x1":1,"y1":2,"x2":3,"y2":4,"confidence":0.9,"classId":0,"className":"a","bogus":true}]})";
        expect_rpc_error([&] { (void)parse_vision_detection_result(frame, "vision.detect_encoded"); },
                         ErrorKind::ProtocolError, "unknown detection field must fail");
    }

    // 4. Alignment result
    {
        aila::ipc::Frame frame;
        frame.header.kind = "result";
        frame.header.method = "align.words";
        frame.attachment = to_bytes("helloworld");
        frame.header.payload_json =
            R"({"wordCount":2,"textByteCount":10,"words":[{"textOffset":0,"textBytes":5,"startMs":100,"endMs":250},{"textOffset":5,"textBytes":5,"startMs":260,"endMs":400}]})";
        const auto words = parse_alignment_result(frame, "align.words");
        expect(words.size() == 2 && words[0].text == "hello" && words[1].text == "world",
               "alignment words decoded");

        // Out-of-bounds textBytes rejected
        frame.header.payload_json =
            R"({"wordCount":1,"textByteCount":10,"words":[{"textOffset":0,"textBytes":99,"startMs":100,"endMs":250}]})";
        expect_rpc_error([&] { (void)parse_alignment_result(frame, "align.words"); },
                         ErrorKind::ProtocolError, "OOB textBytes must fail");

        // Non-monotonic offset rejected
        frame.header.payload_json =
            R"({"wordCount":2,"textByteCount":10,"words":[{"textOffset":5,"textBytes":5,"startMs":100,"endMs":250},{"textOffset":0,"textBytes":5,"startMs":260,"endMs":400}]})";
        expect_rpc_error([&] { (void)parse_alignment_result(frame, "align.words"); },
                         ErrorKind::ProtocolError, "non-monotonic offsets must fail");
    }

    // 5. Worker error parsing
    {
        aila::ipc::Frame frame;
        frame.header.kind = "error";
        frame.header.method = "asr.transcribe";
        frame.header.payload_json = R"({"code":42,"message":"something broke"})";
        const WorkerErrorPayload parsed = parse_worker_error(frame, "asr.transcribe", "fallback");
        expect(parsed.code == 42 && parsed.message == "something broke", "worker error parsed");
    }
}

}  // namespace

int main() {
    test_utf8_and_float_validation();
    test_request_builders();
    test_parsers_valid_and_strict_rejections();
    std::cout << "V1MediaRpcTests PASS\n";
    return 0;
}
