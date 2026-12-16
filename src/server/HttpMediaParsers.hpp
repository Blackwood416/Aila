#pragma once

#include "server/MediaWorkerClient.hpp"

#include <drogon/HttpRequest.h>

#include <optional>
#include <string>
#include <string_view>

namespace aila::server::detail {

std::string MediaContentTypeBase(const drogon::HttpRequestPtr& request);
std::string DecodeBase64Field(std::string_view raw, std::string_view fieldName);
bool ParseDoubleStr(std::string_view text, double& out) noexcept;
bool ParseIntStr(std::string_view text, int& out) noexcept;
bool ParseBoolOrIntFlagStr(std::string_view text, int& out) noexcept;

struct ParsedAsrHttp {
    std::string audioBytes;
    std::string filenameExt = ".wav";
    std::string language;
    std::string prompt;
    std::string responseFormat = "json";
    float segmentSec = 0.0f;
    int pastTextConditioning = 1;
    std::optional<double> temperature;
};

ParsedAsrHttp ParseAsrHttpRequest(const drogon::HttpRequestPtr& request);

struct ParsedAlignHttp {
    std::string audioBytes;
    std::string filenameExt = ".wav";
    std::string text;
    std::string language = "Chinese";
};

ParsedAlignHttp ParseAlignHttpRequest(const drogon::HttpRequestPtr& request);

TtsRequestParams ParseTtsHttpRequest(const drogon::HttpRequestPtr& request);

struct ParsedVisionHttp {
    std::string imageBytes;
    float confidence = 0.25f;
    int maxDetections = 100;
};

ParsedVisionHttp ParseVisionHttpRequest(const drogon::HttpRequestPtr& request);

} // namespace aila::server::detail
