#include "server/HttpMediaParsers.hpp"
#include "server/HttpServerHelpers.hpp"
#include "server/ChatCodec.hpp"

#include <drogon/MultiPart.h>
#include <simdjson.h>

#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace aila::server::detail {

std::string MediaContentTypeBase(const drogon::HttpRequestPtr& request) {
    return ContentTypeBase(request->getHeader("content-type"));
}

std::string DecodeBase64Field(std::string_view raw, std::string_view fieldName) {
    if (raw.rfind("data:", 0) == 0) {
        const auto comma = raw.find(',');
        if (comma == std::string_view::npos) {
            throw ApiError(400, "invalid_parameter", "Malformed data URI", std::string(fieldName));
        }
        const auto header = raw.substr(0, comma);
        if (header.find(";base64") == std::string_view::npos) {
            throw ApiError(400, "invalid_parameter", "Data URI must be base64-encoded", std::string(fieldName));
        }
        raw.remove_prefix(comma + 1);
    }
    std::string out;
    if (!DecodeBase64Strict(raw, out) || out.empty()) {
        throw ApiError(400, "invalid_parameter", "Invalid or empty base64 payload", std::string(fieldName));
    }
    return out;
}

bool ParseDoubleStr(std::string_view text, double& out) noexcept {
    if (text.empty()) return false;
    std::string tmp(text);
    char* end = nullptr;
    out = std::strtod(tmp.c_str(), &end);
    return end && *end == '\0' && std::isfinite(out);
}

bool ParseIntStr(std::string_view text, int& out) noexcept {
    if (text.empty()) return false;
    const auto res = std::from_chars(text.data(), text.data() + text.size(), out);
    return res.ec == std::errc{} && res.ptr == text.data() + text.size();
}

bool ParseBoolOrIntFlagStr(std::string_view text, int& out) noexcept {
    if (text == "1" || text == "true" || text == "TRUE" || text == "True") { out = 1; return true; }
    if (text == "0" || text == "false" || text == "FALSE" || text == "False") { out = 0; return true; }
    return false;
}

ParsedAsrHttp ParseAsrHttpRequest(const drogon::HttpRequestPtr& request) {
    ParsedAsrHttp parsed;
    const auto ct = MediaContentTypeBase(request);
    if (ct == "multipart/form-data") {
        drogon::MultiPartParser mp;
        if (mp.parse(request) != 0) {
            throw ApiError(400, "invalid_request", "Malformed multipart/form-data body");
        }
        const auto& files = mp.getFiles();
        const drogon::HttpFile* audioFile = nullptr;
        for (const auto& f : files) {
            if (f.getItemName() == "file" || f.getItemName() == "audio") {
                audioFile = &f;
                break;
            }
        }
        if (!audioFile && !files.empty()) audioFile = &files.front();
        if (!audioFile || audioFile->fileLength() == 0) {
            throw ApiError(400, "invalid_parameter", "Missing audio file upload ('file')", "file");
        }
        parsed.audioBytes.assign(audioFile->fileContent());
        const auto ext = audioFile->getFileExtension();
        if (!ext.empty()) parsed.filenameExt = "." + std::string(ext);

        const auto& params = mp.getParameters();
        if (auto it = params.find("language"); it != params.end()) parsed.language = it->second;
        if (auto it = params.find("prompt"); it != params.end()) parsed.prompt = it->second;
        if (auto it = params.find("response_format"); it != params.end() && !it->second.empty()) {
            parsed.responseFormat = it->second;
        }
        if (auto it = params.find("temperature"); it != params.end() && !it->second.empty()) {
            double v = 0.0;
            if (!ParseDoubleStr(it->second, v) || v < 0.0 || v > 2.0) {
                throw ApiError(400, "invalid_parameter", "temperature must be in [0, 2]", "temperature");
            }
            parsed.temperature = v;
        }
        if (auto it = params.find("segment_sec"); it != params.end() && !it->second.empty()) {
            double v = 0.0;
            if (!ParseDoubleStr(it->second, v) || v < 0.0) {
                throw ApiError(400, "invalid_parameter", "segment_sec must be >= 0", "segment_sec");
            }
            parsed.segmentSec = static_cast<float>(v);
        }
        if (auto it = params.find("past_text_conditioning"); it != params.end() && !it->second.empty()) {
            int flag = 1;
            if (!ParseBoolOrIntFlagStr(it->second, flag)) {
                throw ApiError(400, "invalid_parameter", "past_text_conditioning must be boolean or 0/1", "past_text_conditioning");
            }
            parsed.pastTextConditioning = flag;
        }
    } else if (ct == "application/json") {
        simdjson::dom::parser parser;
        simdjson::dom::element root;
        simdjson::dom::object obj;
        if (parser.parse(request->body().data(), request->body().size()).get(root) != simdjson::SUCCESS ||
            root.get_object().get(obj) != simdjson::SUCCESS) {
            throw ApiError(400, "invalid_json", "Expected a valid JSON object");
        }
        std::string_view b64;
        if (obj["audio_base64"].get_string().get(b64) != simdjson::SUCCESS) {
            throw ApiError(400, "invalid_parameter", "audio_base64 is required", "audio_base64");
        }
        parsed.audioBytes = DecodeBase64Field(b64, "audio_base64");
        std::string_view sv;
        if (obj["ext"].get_string().get(sv) == simdjson::SUCCESS && !sv.empty()) {
            parsed.filenameExt = std::string(sv);
        } else if (obj["filename"].get_string().get(sv) == simdjson::SUCCESS && !sv.empty()) {
            const auto dot = sv.rfind('.');
            if (dot != std::string_view::npos) parsed.filenameExt = std::string(sv.substr(dot));
        }
        if (obj["language"].get_string().get(sv) == simdjson::SUCCESS) parsed.language.assign(sv);
        if (obj["prompt"].get_string().get(sv) == simdjson::SUCCESS) parsed.prompt.assign(sv);
        if (obj["response_format"].get_string().get(sv) == simdjson::SUCCESS && !sv.empty()) {
            parsed.responseFormat.assign(sv);
        }
        double d = 0.0;
        if (obj["temperature"].get_double().get(d) == simdjson::SUCCESS) {
            if (!std::isfinite(d) || d < 0.0 || d > 2.0) {
                throw ApiError(400, "invalid_parameter", "temperature must be in [0, 2]", "temperature");
            }
            parsed.temperature = d;
        }
        if (obj["segment_sec"].get_double().get(d) == simdjson::SUCCESS) {
            if (!std::isfinite(d) || d < 0.0) {
                throw ApiError(400, "invalid_parameter", "segment_sec must be >= 0", "segment_sec");
            }
            parsed.segmentSec = static_cast<float>(d);
        }
        simdjson::dom::element pastEl;
        if (obj["past_text_conditioning"].get(pastEl) == simdjson::SUCCESS) {
            bool b = false;
            int64_t iv = 0;
            if (pastEl.get_bool().get(b) == simdjson::SUCCESS) {
                parsed.pastTextConditioning = b ? 1 : 0;
            } else if (pastEl.get_int64().get(iv) == simdjson::SUCCESS && (iv == 0 || iv == 1)) {
                parsed.pastTextConditioning = static_cast<int>(iv);
            } else {
                throw ApiError(400, "invalid_parameter", "past_text_conditioning must be boolean or 0/1", "past_text_conditioning");
            }
        }
    } else {
        throw ApiError(415, "unsupported_media_type", "Use multipart/form-data or application/json");
    }

    if (parsed.responseFormat != "json" && parsed.responseFormat != "verbose_json" &&
        parsed.responseFormat != "text") {
        throw ApiError(400, "invalid_parameter", "response_format must be json, verbose_json or text", "response_format");
    }
    return parsed;
}

ParsedAlignHttp ParseAlignHttpRequest(const drogon::HttpRequestPtr& request) {
    ParsedAlignHttp parsed;
    const auto ct = MediaContentTypeBase(request);
    if (ct == "multipart/form-data") {
        drogon::MultiPartParser mp;
        if (mp.parse(request) != 0) {
            throw ApiError(400, "invalid_request", "Malformed multipart/form-data body");
        }
        const auto& files = mp.getFiles();
        const drogon::HttpFile* audioFile = nullptr;
        for (const auto& f : files) {
            if (f.getItemName() == "file" || f.getItemName() == "audio") {
                audioFile = &f;
                break;
            }
        }
        if (!audioFile && !files.empty()) audioFile = &files.front();
        if (!audioFile || audioFile->fileLength() == 0) {
            throw ApiError(400, "invalid_parameter", "Missing audio file upload ('file')", "file");
        }
        parsed.audioBytes.assign(audioFile->fileContent());
        const auto ext = audioFile->getFileExtension();
        if (!ext.empty()) parsed.filenameExt = "." + std::string(ext);

        const auto& params = mp.getParameters();
        if (auto it = params.find("text"); it != params.end()) parsed.text = it->second;
        if (auto it = params.find("language"); it != params.end() && !it->second.empty()) parsed.language = it->second;
    } else if (ct == "application/json") {
        simdjson::dom::parser parser;
        simdjson::dom::element root;
        simdjson::dom::object obj;
        if (parser.parse(request->body().data(), request->body().size()).get(root) != simdjson::SUCCESS ||
            root.get_object().get(obj) != simdjson::SUCCESS) {
            throw ApiError(400, "invalid_json", "Expected a valid JSON object");
        }
        std::string_view b64;
        if (obj["audio_base64"].get_string().get(b64) != simdjson::SUCCESS) {
            throw ApiError(400, "invalid_parameter", "audio_base64 is required", "audio_base64");
        }
        parsed.audioBytes = DecodeBase64Field(b64, "audio_base64");
        std::string_view sv;
        if (obj["ext"].get_string().get(sv) == simdjson::SUCCESS && !sv.empty()) {
            parsed.filenameExt = std::string(sv);
        } else if (obj["filename"].get_string().get(sv) == simdjson::SUCCESS && !sv.empty()) {
            const auto dot = sv.rfind('.');
            if (dot != std::string_view::npos) parsed.filenameExt = std::string(sv.substr(dot));
        }
        if (obj["text"].get_string().get(sv) == simdjson::SUCCESS) parsed.text.assign(sv);
        if (obj["language"].get_string().get(sv) == simdjson::SUCCESS && !sv.empty()) parsed.language.assign(sv);
    } else {
        throw ApiError(415, "unsupported_media_type", "Use multipart/form-data or application/json");
    }

    if (parsed.text.empty()) {
        throw ApiError(400, "invalid_parameter", "text must be a non-empty string", "text");
    }
    return parsed;
}

TtsRequestParams ParseTtsHttpRequest(const drogon::HttpRequestPtr& request) {
    if (MediaContentTypeBase(request) != "application/json") {
        throw ApiError(415, "unsupported_media_type", "Use application/json");
    }
    simdjson::dom::parser parser;
    simdjson::dom::element root;
    simdjson::dom::object obj;
    if (parser.parse(request->body().data(), request->body().size()).get(root) != simdjson::SUCCESS ||
        root.get_object().get(obj) != simdjson::SUCCESS) {
        throw ApiError(400, "invalid_json", "Expected a valid JSON object");
    }

    TtsRequestParams params;
    std::string_view sv;
    if (obj["input"].get_string().get(sv) != simdjson::SUCCESS || sv.empty()) {
        throw ApiError(400, "invalid_parameter", "input must be a non-empty string", "input");
    }
    params.text.assign(sv);

    if (obj["speaker"].get_string().get(sv) == simdjson::SUCCESS && !sv.empty()) {
        params.voice.assign(sv);
    } else if (obj["voice"].get_string().get(sv) == simdjson::SUCCESS && !sv.empty()) {
        params.voice.assign(sv);
    }
    if (obj["instruct"].get_string().get(sv) == simdjson::SUCCESS) params.instruct.assign(sv);
    if (obj["language"].get_string().get(sv) == simdjson::SUCCESS) params.language.assign(sv);
    if (obj["response_format"].get_string().get(sv) == simdjson::SUCCESS && !sv.empty()) {
        params.format.assign(sv);
    }
    if (params.format != "wav" && params.format != "pcm") {
        throw ApiError(400, "invalid_parameter", "response_format must be wav or pcm", "response_format");
    }
    if (obj["reference_audio_base64"].get_string().get(sv) == simdjson::SUCCESS && !sv.empty()) {
        params.referenceAudioBytes = DecodeBase64Field(sv, "reference_audio_base64");
    }
    if (obj["reference_audio_ext"].get_string().get(sv) == simdjson::SUCCESS && !sv.empty()) {
        params.referenceAudioExt.assign(sv);
    }
    if (obj["reference_text"].get_string().get(sv) == simdjson::SUCCESS) params.referenceText.assign(sv);

    int64_t iv = 0;
    if (obj["voice_clone_mode"].get_int64().get(iv) == simdjson::SUCCESS) {
        if (iv < 0 || iv > 2) throw ApiError(400, "invalid_parameter", "voice_clone_mode must be 0..2", "voice_clone_mode");
        params.voiceCloneMode = static_cast<int>(iv);
    }
    if (obj["top_k"].get_int64().get(iv) == simdjson::SUCCESS) {
        if (iv < 0 || iv > 10000) throw ApiError(400, "invalid_parameter", "top_k out of range", "top_k");
        params.topK = static_cast<int>(iv);
    }
    if (obj["max_tokens"].get_int64().get(iv) == simdjson::SUCCESS) {
        if (iv < 1 || iv > 32768) throw ApiError(400, "invalid_parameter", "max_tokens must be in 1..32768", "max_tokens");
        params.maxTokens = static_cast<int>(iv);
    }
    double dv = 0.0;
    if (obj["temperature"].get_double().get(dv) == simdjson::SUCCESS) {
        if (!std::isfinite(dv) || dv < 0.0 || dv > 2.0) throw ApiError(400, "invalid_parameter", "temperature must be in [0, 2]", "temperature");
        params.temperature = dv;
    }
    if (obj["top_p"].get_double().get(dv) == simdjson::SUCCESS) {
        if (!std::isfinite(dv) || dv <= 0.0 || dv > 1.0) throw ApiError(400, "invalid_parameter", "top_p must be in (0, 1]", "top_p");
        params.topP = dv;
    }
    if (obj["repetition_penalty"].get_double().get(dv) == simdjson::SUCCESS) {
        if (!std::isfinite(dv) || dv <= 0.0 || dv > 10.0) throw ApiError(400, "invalid_parameter", "repetition_penalty must be > 0", "repetition_penalty");
        params.repetitionPenalty = dv;
    }
    if (obj["inference_timesteps"].get_int64().get(iv) == simdjson::SUCCESS) {
        if (iv < 1 || iv > 100) {
            throw ApiError(400, "invalid_parameter", "inference_timesteps must be in 1..100", "inference_timesteps");
        }
        params.inferenceTimesteps = static_cast<int>(iv);
    }
    if (obj["cfg_value"].get_double().get(dv) == simdjson::SUCCESS) {
        if (!std::isfinite(dv) || dv <= 0.0 || dv > 10.0) {
            throw ApiError(400, "invalid_parameter", "cfg_value must be in (0, 10]", "cfg_value");
        }
        params.cfgValue = dv;
    }
    if (obj["max_patches"].get_int64().get(iv) == simdjson::SUCCESS) {
        if (iv < 0 || iv > 2000) {
            throw ApiError(400, "invalid_parameter", "max_patches must be in 0..2000", "max_patches");
        }
        params.maxPatches = static_cast<int>(iv);
    }
    simdjson::dom::element seedEl;
    if (obj["seed"].get(seedEl) == simdjson::SUCCESS) {
        uint64_t seed = 0;
        if (seedEl.get_uint64().get(seed) != simdjson::SUCCESS) {
            throw ApiError(400, "invalid_parameter", "seed must be a non-negative integer", "seed");
        }
        params.samplingSeed = seed;
        params.useFixedSeed = true;
    }
    return params;
}

ParsedVisionHttp ParseVisionHttpRequest(const drogon::HttpRequestPtr& request) {
    ParsedVisionHttp parsed;
    const auto ct = MediaContentTypeBase(request);
    if (ct == "multipart/form-data") {
        drogon::MultiPartParser mp;
        if (mp.parse(request) != 0) {
            throw ApiError(400, "invalid_request", "Malformed multipart/form-data body");
        }
        const auto& files = mp.getFiles();
        const drogon::HttpFile* imageFile = nullptr;
        for (const auto& f : files) {
            if (f.getItemName() == "image" || f.getItemName() == "file") {
                imageFile = &f;
                break;
            }
        }
        if (!imageFile && !files.empty()) imageFile = &files.front();
        if (!imageFile || imageFile->fileLength() == 0) {
            throw ApiError(400, "invalid_parameter", "Missing image file upload ('image' or 'file')", "image");
        }
        parsed.imageBytes.assign(imageFile->fileContent());
        const auto& params = mp.getParameters();
        if (auto it = params.find("confidence"); it != params.end() && !it->second.empty()) {
            double v = 0.0;
            if (!ParseDoubleStr(it->second, v) || v < 0.0 || v > 1.0) {
                throw ApiError(400, "invalid_parameter", "confidence must be in [0, 1]", "confidence");
            }
            parsed.confidence = static_cast<float>(v);
        }
        if (auto it = params.find("max_detections"); it != params.end() && !it->second.empty()) {
            int v = 0;
            if (!ParseIntStr(it->second, v) || v < 1 || v > 300) {
                throw ApiError(400, "invalid_parameter", "max_detections must be in [1, 300]", "max_detections");
            }
            parsed.maxDetections = v;
        }
    } else if (ct == "application/json") {
        simdjson::dom::parser parser;
        simdjson::dom::element root;
        simdjson::dom::object obj;
        if (parser.parse(request->body().data(), request->body().size()).get(root) != simdjson::SUCCESS ||
            root.get_object().get(obj) != simdjson::SUCCESS) {
            throw ApiError(400, "invalid_json", "Expected a valid JSON object");
        }
        std::string_view sv;
        if (obj["image_base64"].get_string().get(sv) == simdjson::SUCCESS) {
            parsed.imageBytes = DecodeBase64Field(sv, "image_base64");
        } else if (obj["image_url"].get_string().get(sv) == simdjson::SUCCESS) {
            if (sv.rfind("data:", 0) != 0) {
                throw ApiError(400, "invalid_parameter", "Only data:...;base64,... image_url URIs are supported", "image_url");
            }
            parsed.imageBytes = DecodeBase64Field(sv, "image_url");
        } else {
            throw ApiError(400, "invalid_parameter", "image_base64 or image_url is required", "image_base64");
        }
        double dv = 0.0;
        if (obj["confidence"].get_double().get(dv) == simdjson::SUCCESS) {
            if (!std::isfinite(dv) || dv < 0.0 || dv > 1.0) {
                throw ApiError(400, "invalid_parameter", "confidence must be in [0, 1]", "confidence");
            }
            parsed.confidence = static_cast<float>(dv);
        }
        int64_t iv = 0;
        if (obj["max_detections"].get_int64().get(iv) == simdjson::SUCCESS) {
            if (iv < 1 || iv > 300) {
                throw ApiError(400, "invalid_parameter", "max_detections must be in [1, 300]", "max_detections");
            }
            parsed.maxDetections = static_cast<int>(iv);
        }
    } else {
        throw ApiError(415, "unsupported_media_type", "Use multipart/form-data or application/json");
    }
    return parsed;
}

} // namespace aila::server::detail
