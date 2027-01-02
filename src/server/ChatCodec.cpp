#include "server/ChatCodec.hpp"

#include "server/ChatCodecInternal.hpp"
#include "server/ServerJson.hpp"
#include "utils/Tokenizer.hpp"

#include <json/json.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace aila::server {
namespace chat_detail {

[[noreturn]] void Invalid(const std::string& param, const std::string& message) {
    throw ApiError(400, "invalid_parameter", message, param);
}

std::string SafeDiagnostic(std::string_view value, size_t maximum) {
    std::string output;
    output.reserve(std::min(value.size(), maximum));
    for (size_t offset = 0; offset < value.size();) {
        const int length = ScalarLength(value, offset);
        if (length <= 0) {
            if (output.size() == maximum) break;
            output.push_back('?');
            ++offset;
            continue;
        }
        if (static_cast<size_t>(length) > maximum - output.size()) break;
        if (length == 1 && static_cast<unsigned char>(value[offset]) < 0x20) output.push_back(' ');
        else output.append(value.data() + offset, static_cast<size_t>(length));
        offset += static_cast<size_t>(length);
    }
    return output;
}

Json::Value ParseBody(std::string_view body, size_t maxBytes) {
    StrictJsonParseOptions options;
    options.maxBytes = maxBytes;
    options.stackLimit = 64;
    options.tooLargeMessage = "Chat request body exceeds the configured byte limit";
    options.invalidUtf8Message = "Request body must be a UTF-8 JSON object";
    options.syntaxErrorMessage = "Request body must contain valid JSON strings, numbers and structure";
    options.structureLimitMessage = "Request body exceeds the JSON structure limits";
    options.invalidObjectMessage = "Request body must be one strict JSON object without duplicate keys";
    return ParseStrictJsonObject(body, options);
}

void Fields(const Json::Value& object, std::initializer_list<std::string_view> allowed, const std::string& prefix) {
    if (!object.isObject()) Invalid(prefix, "Expected a JSON object");
    for (const auto& name : object.getMemberNames()) {
        if (std::find(allowed.begin(), allowed.end(), name) == allowed.end()) {
            const auto parameter = prefix.empty() ? name : prefix + "." + name;
            throw ApiError(400, "unsupported_parameter",
                           "Unsupported parameter: '" + parameter + "'", parameter);
        }
    }
}

std::string_view StringView(const Json::Value& value, const std::string& param, bool empty, size_t maxBytes) {
    if (!value.isString()) Invalid(param, "Expected a string");
    const char* begin = nullptr;
    const char* end = nullptr;
    if (!value.getString(&begin, &end)) Invalid(param, "Expected a string");
    const size_t length = (begin != nullptr && end != nullptr) ? static_cast<size_t>(end - begin) : 0;
    const std::string_view text = length > 0 ? std::string_view(begin, length) : std::string_view{};
    if ((!empty && text.empty()) || text.size() > maxBytes) {
        Invalid(param, "String is empty or exceeds its allowed length");
    }
    return text;
}

std::string String(const Json::Value& value, const std::string& param, bool empty, size_t maxBytes) {
    return std::string(StringView(value, param, empty, maxBytes));
}

std::string Identifier(const Json::Value& value, const std::string& param, size_t maximum) {
    auto name = String(value, param, false, maximum);
    for (const unsigned char character : name) {
        if (!(character >= 'a' && character <= 'z') && !(character >= 'A' && character <= 'Z') &&
            !(character >= '0' && character <= '9') && character != '_' && character != '-' &&
            character != '.' && character != '/' && character != ':') {
            Invalid(param, "Identifiers may contain only ASCII letters, digits, underscores, hyphens, dots, slashes and colons");
        }
    }
    return name;
}

std::string ToolCallId(const Json::Value& value, const std::string& param, size_t maximum) {
    return String(value, param, false, maximum);
}

std::string ToolArguments(const Json::Value& value, const std::string& param) {
    const auto text = String(value, param, false, kMaxToolArgumentBytes);
    StrictJsonParseOptions options;
    options.maxBytes = kMaxToolArgumentBytes;
    options.stackLimit = 64;
    try { ValidateStrictJsonObject(text, options); return text; }
    catch (const ApiError&) { Invalid(param, "Function arguments must encode one strict JSON object"); }
}

std::string Trim(std::string_view text) {
    const auto first = text.find_first_not_of(" \t\r\n");
    if (first == std::string_view::npos) return {};
    return std::string(text.substr(first, text.find_last_not_of(" \t\r\n") - first + 1));
}

size_t LongestSuffixMatchingPrefix(std::string_view value, std::string_view marker) {
    if (marker.size() <= 1) return 0;
    const size_t maxLen = std::min(value.size(), marker.size() - 1);
    for (size_t len = maxLen; len > 0; --len) {
        if (value.compare(value.size() - len, len, marker.data(), len) == 0) {
            return len;
        }
    }
    return 0;
}

} // namespace chat_detail

using namespace chat_detail;

ApiError::ApiError(int status, std::string errorCode, std::string message, std::string parameter)
    : std::runtime_error(std::move(message)), httpStatus(status), code(std::move(errorCode)), param(std::move(parameter)) {}

std::string ApiError::ToJson() const {
    Json::Value result(Json::objectValue);
    Json::Value error(Json::objectValue);
    error["message"] = SafeDiagnostic(what(), 512);
    const char* type = "invalid_request_error";
    if (httpStatus >= 500) {
        type = "server_error";
    } else if (httpStatus == 429) {
        type = "rate_limit_error";
    } else if (httpStatus == 401 || httpStatus == 403) {
        type = "authentication_error";
    } else if (httpStatus == 404) {
        type = "not_found_error";
    }
    error["type"] = type;
    error["code"] = SafeDiagnostic(code, 64);
    if (param.empty()) error["param"] = Json::nullValue;
    else error["param"] = SafeDiagnostic(param, 128);
    result["error"] = std::move(error);
    return JsonText(result);
}

void FinalizeVisionChat(PreparedChat& prepared, const std::vector<uint32_t>& tokenCounts,
                        const Tokenizer& tokenizer, const ChatSettings& settings) {
    if (prepared.images.empty() || prepared.renderedPromptTemplate.empty() || prepared.visionSentinelPrefix.empty()) {
        throw ApiError(500, "vision_prompt_state_invalid", "Prepared chat does not contain pending vision images");
    }
    if (tokenCounts.size() != prepared.images.size()) {
        throw ApiError(500, "vision_segment_mismatch", "Encoded vision segment count does not match request image count");
    }
    std::string expanded = prepared.renderedPromptTemplate;
    const bool museTokens =
        tokenizer.special_token_id("<|image_start|>") >= 0 &&
        tokenizer.special_token_id("<|patch|>") >= 0 &&
        tokenizer.special_token_id("<|image_end|>") >= 0;
    const char* tokStart = museTokens ? "<|image_start|>" : "<|vision_start|>";
    const char* tokPad   = museTokens ? "<|patch|>"       : "<|image_pad|>";
    const char* tokEnd   = museTokens ? "<|image_end|>"   : "<|vision_end|>";
    for (size_t i = 0; i < tokenCounts.size(); ++i) {
        if (tokenCounts[i] == 0) {
            throw ApiError(500, "vision_segment_empty", "Encoded vision segment produced zero tokens");
        }
        const std::string sentinel = prepared.visionSentinelPrefix + std::to_string(i) + ">>";
        const size_t pos = expanded.find(sentinel);
        if (pos == std::string::npos) {
            throw ApiError(500, "vision_sentinel_missing", "Image placeholder missing from rendered chat template");
        }
        std::string replacement;
        replacement.reserve(32 + static_cast<size_t>(tokenCounts[i]) * 13);
        replacement += tokStart;
        for (uint32_t t = 0; t < tokenCounts[i]; ++t) {
            replacement += tokPad;
        }
        replacement += tokEnd;
        expanded.replace(pos, sentinel.size(), replacement);
    }
    const auto ids = tokenizer.encode(expanded);
    if (ids.empty() || ids.size() > settings.maxPromptTokens) {
        Invalid("messages", "Rendered multimodal prompt token count exceeds the server limit or is empty");
    }
    if (ids.size() >= settings.maxContextTokens) {
        throw ApiError(400, "context_length_exceeded",
                       "Multimodal prompt fills or exceeds the configured context",
                       "messages");
    }
    const uint32_t remaining = settings.maxContextTokens - static_cast<uint32_t>(ids.size());
    if (prepared.autoMaxNewTokens) {
        prepared.options.generation.maxNewTokens = std::min(settings.maxNewTokens, remaining);
    } else if (prepared.options.generation.maxNewTokens > remaining) {
        prepared.options.generation.maxNewTokens = remaining;
    }
    if (prepared.autoThinkingReserve && prepared.options.thinkingBudget) {
        const uint32_t maxNew = prepared.options.generation.maxNewTokens;
        if (maxNew < 4096) {
            prepared.options.thinkingBudget.reset();
            prepared.chatRequest.generation_config.thinking_budget_tokens = -1;
            prepared.autoThinkingReserve = false;
        } else {
            const uint32_t reserve = std::clamp<uint32_t>(maxNew / 4, 1024u, 8192u);
            prepared.options.thinkingBudget->maxTokens = maxNew - reserve;
            prepared.chatRequest.generation_config.thinking_budget_tokens =
                static_cast<int>(prepared.options.thinkingBudget->maxTokens);
        }
    }
    prepared.promptIds.clear();
    prepared.promptIds.reserve(ids.size());
    for (const int token : ids) {
        if (token < 0 || token >= tokenizer.vocab_size()) {
            throw ApiError(500, "tokenizer_failed", "Tokenizer returned an invalid multimodal prompt token");
        }
        prepared.promptIds.push_back(static_cast<int32_t>(token));
    }
    prepared.visionTokenSpans.clear();
    const int imagePadId = tokenizer.special_token_id(tokPad);
    if (imagePadId >= 0) {
        std::vector<std::pair<size_t, size_t>> spans;
        spans.reserve(tokenCounts.size());
        for (size_t i = 0; i < prepared.promptIds.size();) {
            if (prepared.promptIds[i] != imagePadId) {
                ++i;
                continue;
            }
            size_t j = i + 1;
            while (j < prepared.promptIds.size() && prepared.promptIds[j] == imagePadId) ++j;
            spans.emplace_back(i, j);
            i = j;
        }
        bool spansValid = (spans.size() == tokenCounts.size());
        for (size_t i = 0; spansValid && i < spans.size(); ++i) {
            spansValid = ((spans[i].second - spans[i].first) == tokenCounts[i]);
        }
        if (spansValid) {
            prepared.visionTokenSpans = std::move(spans);
        }
    }
    prepared.renderedPromptTemplate.clear();
    prepared.renderedPromptTemplate.shrink_to_fit();
}

std::string ComputeSha256Hex(std::string_view data) {
    static constexpr std::array<uint32_t, 64> kRound = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
    };
    auto rotr = [](uint32_t x, uint32_t n) noexcept { return (x >> n) | (x << (32u - n)); };
    std::array<uint32_t, 8> h = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    auto compress = [&](const uint8_t block[64]) noexcept {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(block[i * 4]) << 24) |
                   (static_cast<uint32_t>(block[i * 4 + 1]) << 16) |
                   (static_cast<uint32_t>(block[i * 4 + 2]) << 8) |
                   static_cast<uint32_t>(block[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
        uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t temp1 = hh + S1 + ch + kRound[i] + w[i];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t temp2 = S0 + maj;
            hh = g; g = f; f = e; e = d + temp1;
            d = c; c = b; b = a; a = temp1 + temp2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    };

    const auto* bytes = reinterpret_cast<const uint8_t*>(data.data());
    size_t remaining = data.size();
    size_t offset = 0;
    while (remaining >= 64) {
        compress(bytes + offset);
        offset += 64;
        remaining -= 64;
    }
    uint8_t tail[128] = {};
    if (remaining > 0) std::memcpy(tail, bytes + offset, remaining);
    tail[remaining] = 0x80u;
    const size_t totalBlocks = (remaining + 1 + 8 <= 64) ? 1u : 2u;
    const uint64_t bitLen = static_cast<uint64_t>(data.size()) * 8ull;
    const size_t lenOffset = totalBlocks * 64 - 8;
    for (int i = 0; i < 8; ++i) {
        tail[lenOffset + static_cast<size_t>(i)] = static_cast<uint8_t>((bitLen >> (56 - i * 8)) & 0xffu);
    }
    compress(tail);
    if (totalBlocks == 2u) compress(tail + 64);

    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(64, '0');
    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 8; ++j) {
            out[static_cast<size_t>(i * 8 + j)] = kHex[(h[static_cast<size_t>(i)] >> (28 - j * 4)) & 0xfu];
        }
    }
    return out;
}

size_t ComputeMultimodalPrefixLcp(const std::vector<int32_t>& cachedTokens,
                                  const std::vector<VisionTokenSpan>& cachedSpans,
                                  const std::vector<int32_t>& promptTokens,
                                  const std::vector<VisionTokenSpan>& promptSpans,
                                  size_t maxPrefix) {
    const size_t limit = std::min({cachedTokens.size(), promptTokens.size(), maxPrefix});
    size_t lcp = 0;
    while (lcp < limit && cachedTokens[lcp] == promptTokens[lcp]) ++lcp;
    if (lcp == 0) return 0;

    size_t ci = 0;
    size_t pi = 0;
    while (true) {
        const bool hasC = (ci < cachedSpans.size() && cachedSpans[ci].startToken < lcp);
        const bool hasP = (pi < promptSpans.size() && promptSpans[pi].startToken < lcp);
        if (!hasC && !hasP) break;
        if (!hasC) {
            lcp = std::min(lcp, promptSpans[pi].startToken);
            break;
        }
        if (!hasP) {
            lcp = std::min(lcp, cachedSpans[ci].startToken);
            break;
        }
        const auto& cs = cachedSpans[ci];
        const auto& ps = promptSpans[pi];
        if (cs.startToken != ps.startToken || cs.endToken != ps.endToken || cs.sha256 != ps.sha256) {
            lcp = std::min(lcp, std::min(cs.startToken, ps.startToken));
            break;
        }
        if (cs.endToken > lcp) {
            // Never allow prefix reuse to terminate in the middle of an image span.
            lcp = std::min(lcp, cs.startToken);
            break;
        }
        ++ci;
        ++pi;
    }
    return lcp;
}

bool ExtractVisionProbePrefix(const PreparedChat& prepared,
                              const std::vector<std::string>& imageHashes,
                              const std::vector<std::optional<uint32_t>>& cachedTokenCounts,
                              const Tokenizer& tokenizer,
                              std::vector<int32_t>& outPromptIds,
                              std::vector<VisionTokenSpan>& outSpans) {
    outPromptIds.clear();
    outSpans.clear();
    if (prepared.images.empty() || prepared.renderedPromptTemplate.empty() ||
        prepared.visionSentinelPrefix.empty() ||
        imageHashes.size() != prepared.images.size() ||
        cachedTokenCounts.size() != prepared.images.size()) {
        return false;
    }
    size_t earliestMissPos = std::string::npos;
    for (size_t i = 0; i < prepared.images.size(); ++i) {
        if (cachedTokenCounts[i].has_value()) continue;
        const std::string sentinel = prepared.visionSentinelPrefix + std::to_string(i) + ">>";
        const size_t pos = prepared.renderedPromptTemplate.find(sentinel);
        if (pos == std::string::npos) return false;
        if (earliestMissPos == std::string::npos || pos < earliestMissPos) {
            earliestMissPos = pos;
        }
    }
    if (earliestMissPos == std::string::npos || earliestMissPos == 0) {
        return false;
    }
    std::string prefix = prepared.renderedPromptTemplate.substr(0, earliestMissPos);
    const bool museTokens =
        tokenizer.special_token_id("<|image_start|>") >= 0 &&
        tokenizer.special_token_id("<|patch|>") >= 0 &&
        tokenizer.special_token_id("<|image_end|>") >= 0;
    std::vector<std::pair<size_t, uint32_t>> prefixImages; // (imageIdx, tokenCount)
    for (size_t i = 0; i < prepared.images.size(); ++i) {
        const std::string sentinel = prepared.visionSentinelPrefix + std::to_string(i) + ">>";
        const size_t pos = prefix.find(sentinel);
        if (pos == std::string::npos) continue;
        if (!cachedTokenCounts[i].has_value() || *cachedTokenCounts[i] == 0) {
            return false;
        }
        const uint32_t count = *cachedTokenCounts[i];
        std::string replacement;
        replacement.reserve(32 + static_cast<size_t>(count) * 13);
        replacement += museTokens ? "<|image_start|>" : "<|vision_start|>";
        for (uint32_t t = 0; t < count; ++t) {
            replacement += museTokens ? "<|patch|>" : "<|image_pad|>";
        }
        replacement += museTokens ? "<|image_end|>" : "<|vision_end|>";
        prefix.replace(pos, sentinel.size(), replacement);
        prefixImages.emplace_back(i, count);
    }
    if (prefix.empty()) return false;
    const auto ids = tokenizer.encode(prefix);
    if (ids.empty()) return false;
    outPromptIds.reserve(ids.size());
    for (const int token : ids) {
        if (token < 0 || token >= tokenizer.vocab_size()) {
            outPromptIds.clear();
            return false;
        }
        outPromptIds.push_back(static_cast<int32_t>(token));
    }
    if (!prefixImages.empty()) {
        const int imagePadId = tokenizer.special_token_id(
            museTokens ? "<|patch|>" : "<|image_pad|>");
        if (imagePadId < 0) {
            outPromptIds.clear();
            return false;
        }
        std::vector<std::pair<size_t, size_t>> runs;
        runs.reserve(prefixImages.size());
        for (size_t i = 0; i < outPromptIds.size();) {
            if (outPromptIds[i] != imagePadId) { ++i; continue; }
            size_t j = i + 1;
            while (j < outPromptIds.size() && outPromptIds[j] == imagePadId) ++j;
            runs.emplace_back(i, j);
            i = j;
        }
        if (runs.size() != prefixImages.size()) {
            outPromptIds.clear();
            return false;
        }
        outSpans.reserve(runs.size());
        for (size_t i = 0; i < runs.size(); ++i) {
            if (runs[i].second - runs[i].first != prefixImages[i].second) {
                outPromptIds.clear();
                outSpans.clear();
                return false;
            }
            outSpans.push_back(VisionTokenSpan{
                runs[i].first, runs[i].second, imageHashes[prefixImages[i].first]
            });
        }
    }
    return true;
}

std::string DecodeChatToken(const Tokenizer& tokenizer, const PreparedChat& prepared, int32_t tokenId) {
    if (!prepared.chatRequest.tools.empty() && prepared.chatRequest.tool_choice != chat::ToolChoice::None) {
        for (const char* marker : {"<tool_call>", "</tool_call>"}) {
            const int markerId = tokenizer.special_token_id(marker);
            if (markerId >= 0 && tokenId == markerId) return marker;
        }
    }
    return tokenizer.decode(tokenId);
}

} // namespace aila::server
