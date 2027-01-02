#include "server/ChatCodec.hpp"

#include "server/ChatCodecInternal.hpp"
#include "server/ServerJson.hpp"
#include "utils/Tokenizer.hpp"

#include <json/json.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <Windows.h>
#include <bcrypt.h>
#elif defined(AILA_HAS_OPENSSL_SHA256)
#include <openssl/evp.h>
#endif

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

namespace {

struct VisionSentinelMatch {
    size_t pos = 0;
    size_t sentinelLen = 0;
    size_t imageIdx = 0;
    uint32_t tokenCount = 0;
};

struct VisionSpecialTokens {
    const char* tokStart = "<|vision_start|>";
    const char* tokPad = "<|image_pad|>";
    const char* tokEnd = "<|vision_end|>";
    int startId = -1;
    int padId = -1;
    int endId = -1;

    bool CanSpliceDirectly() const noexcept {
        return startId >= 0 && padId >= 0 && endId >= 0 &&
               startId != padId && endId != padId;
    }
};

VisionSpecialTokens ResolveVisionSpecialTokens(const Tokenizer& tokenizer) {
    VisionSpecialTokens result;
    const int museStart = tokenizer.special_token_id("<|image_start|>");
    const int musePad = tokenizer.special_token_id("<|patch|>");
    const int museEnd = tokenizer.special_token_id("<|image_end|>");
    if (museStart >= 0 && musePad >= 0 && museEnd >= 0) {
        result.tokStart = "<|image_start|>";
        result.tokPad = "<|patch|>";
        result.tokEnd = "<|image_end|>";
        result.startId = museStart;
        result.padId = musePad;
        result.endId = museEnd;
        return result;
    }
    result.startId = tokenizer.special_token_id(result.tokStart);
    result.padId = tokenizer.special_token_id(result.tokPad);
    result.endId = tokenizer.special_token_id(result.tokEnd);
    return result;
}

bool SpliceVisionPromptTokens(std::string_view text,
                              const std::vector<VisionSentinelMatch>& sortedMatches,
                              const Tokenizer& tokenizer,
                              const VisionSpecialTokens& tokens,
                              std::vector<int32_t>& outIds,
                              std::vector<std::pair<size_t, size_t>>& outSpans,
                              bool& outTextHadPad) {
    outIds.clear();
    outSpans.clear();
    outTextHadPad = false;

    const int vocabSize = tokenizer.vocab_size();
    if (tokens.startId < 0 || tokens.startId >= vocabSize ||
        tokens.padId < 0 || tokens.padId >= vocabSize ||
        tokens.endId < 0 || tokens.endId >= vocabSize) {
        return false;
    }

    size_t totalVisionTokens = 0;
    for (const auto& match : sortedMatches) {
        totalVisionTokens += static_cast<size_t>(match.tokenCount) + 2;
    }
    outIds.reserve(text.size() / 4 + totalVisionTokens + 16);
    outSpans.reserve(sortedMatches.size());

    auto appendSegment = [&](std::string_view segment) -> bool {
        if (segment.empty()) return true;
        const auto segIds = tokenizer.encode(std::string(segment));
        for (const int tok : segIds) {
            if (tok < 0 || tok >= vocabSize) return false;
            if (tok == tokens.padId) outTextHadPad = true;
            outIds.push_back(static_cast<int32_t>(tok));
        }
        return true;
    };

    size_t cursor = 0;
    for (const auto& match : sortedMatches) {
        if (match.pos < cursor || match.pos + match.sentinelLen > text.size()) {
            return false;
        }
        if (!appendSegment(text.substr(cursor, match.pos - cursor))) {
            return false;
        }
        outIds.push_back(static_cast<int32_t>(tokens.startId));
        const size_t padStart = outIds.size();
        outIds.insert(outIds.end(), match.tokenCount, static_cast<int32_t>(tokens.padId));
        const size_t padEnd = outIds.size();
        outIds.push_back(static_cast<int32_t>(tokens.endId));
        outSpans.emplace_back(padStart, padEnd);
        cursor = match.pos + match.sentinelLen;
    }
    if (!appendSegment(text.substr(cursor))) {
        return false;
    }
    return true;
}

std::string BytesToLowerHex(const uint8_t* bytes, size_t count) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(count * 2, '0');
    for (size_t i = 0; i < count; ++i) {
        out[i * 2] = kHex[(bytes[i] >> 4) & 0xfu];
        out[i * 2 + 1] = kHex[bytes[i] & 0xfu];
    }
    return out;
}

std::string ComputeSha256HexScalar(std::string_view data) {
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

    uint8_t digest[32];
    for (int i = 0; i < 8; ++i) {
        digest[i * 4] = static_cast<uint8_t>((h[static_cast<size_t>(i)] >> 24) & 0xffu);
        digest[i * 4 + 1] = static_cast<uint8_t>((h[static_cast<size_t>(i)] >> 16) & 0xffu);
        digest[i * 4 + 2] = static_cast<uint8_t>((h[static_cast<size_t>(i)] >> 8) & 0xffu);
        digest[i * 4 + 3] = static_cast<uint8_t>(h[static_cast<size_t>(i)] & 0xffu);
    }
    return BytesToLowerHex(digest, sizeof(digest));
}

} // namespace

void FinalizeVisionChat(PreparedChat& prepared, const std::vector<uint32_t>& tokenCounts,
                        const Tokenizer& tokenizer, const ChatSettings& settings) {
    if (prepared.images.empty() || prepared.renderedPromptTemplate.empty() || prepared.visionSentinelPrefix.empty()) {
        throw ApiError(500, "vision_prompt_state_invalid", "Prepared chat does not contain pending vision images");
    }
    if (tokenCounts.size() != prepared.images.size()) {
        throw ApiError(500, "vision_segment_mismatch", "Encoded vision segment count does not match request image count");
    }
    const VisionSpecialTokens visionTokens = ResolveVisionSpecialTokens(tokenizer);
    std::vector<VisionSentinelMatch> matches;
    matches.reserve(tokenCounts.size());
    for (size_t i = 0; i < tokenCounts.size(); ++i) {
        if (tokenCounts[i] == 0) {
            throw ApiError(500, "vision_segment_empty", "Encoded vision segment produced zero tokens");
        }
        const std::string sentinel = prepared.visionSentinelPrefix + std::to_string(i) + ">>";
        const size_t pos = prepared.renderedPromptTemplate.find(sentinel);
        if (pos == std::string::npos) {
            throw ApiError(500, "vision_sentinel_missing", "Image placeholder missing from rendered chat template");
        }
        matches.push_back(VisionSentinelMatch{pos, sentinel.size(), i, tokenCounts[i]});
    }
    std::sort(matches.begin(), matches.end(),
              [](const VisionSentinelMatch& a, const VisionSentinelMatch& b) { return a.pos < b.pos; });

    std::vector<int32_t> builtIds;
    std::vector<std::pair<size_t, size_t>> builtSpans;
    bool builtSpansValid = false;

    if (visionTokens.CanSpliceDirectly()) {
        bool textHadPad = false;
        if (!SpliceVisionPromptTokens(prepared.renderedPromptTemplate, matches, tokenizer,
                                      visionTokens, builtIds, builtSpans, textHadPad)) {
            throw ApiError(500, "tokenizer_failed", "Tokenizer returned an invalid multimodal prompt token");
        }
        builtSpansValid = !textHadPad && builtSpans.size() == tokenCounts.size();
    } else {
        std::string expanded = prepared.renderedPromptTemplate;
        for (size_t i = 0; i < tokenCounts.size(); ++i) {
            const std::string sentinel = prepared.visionSentinelPrefix + std::to_string(i) + ">>";
            const size_t pos = expanded.find(sentinel);
            if (pos == std::string::npos) {
                throw ApiError(500, "vision_sentinel_missing", "Image placeholder missing from rendered chat template");
            }
            std::string replacement;
            replacement.reserve(32 + static_cast<size_t>(tokenCounts[i]) * 13);
            replacement += visionTokens.tokStart;
            for (uint32_t t = 0; t < tokenCounts[i]; ++t) {
                replacement += visionTokens.tokPad;
            }
            replacement += visionTokens.tokEnd;
            expanded.replace(pos, sentinel.size(), replacement);
        }
        const auto ids = tokenizer.encode(expanded);
        builtIds.reserve(ids.size());
        for (const int token : ids) {
            if (token < 0 || token >= tokenizer.vocab_size()) {
                throw ApiError(500, "tokenizer_failed", "Tokenizer returned an invalid multimodal prompt token");
            }
            builtIds.push_back(static_cast<int32_t>(token));
        }
        if (visionTokens.padId >= 0) {
            builtSpans.reserve(tokenCounts.size());
            for (size_t i = 0; i < builtIds.size();) {
                if (builtIds[i] != visionTokens.padId) {
                    ++i;
                    continue;
                }
                size_t j = i + 1;
                while (j < builtIds.size() && builtIds[j] == visionTokens.padId) ++j;
                builtSpans.emplace_back(i, j);
                i = j;
            }
            builtSpansValid = (builtSpans.size() == tokenCounts.size());
            for (size_t i = 0; builtSpansValid && i < builtSpans.size(); ++i) {
                builtSpansValid = ((builtSpans[i].second - builtSpans[i].first) == tokenCounts[i]);
            }
        }
    }

    if (builtIds.empty() || builtIds.size() > settings.maxPromptTokens) {
        Invalid("messages", "Rendered multimodal prompt token count exceeds the server limit or is empty");
    }
    if (builtIds.size() >= settings.maxContextTokens) {
        throw ApiError(400, "context_length_exceeded",
                       "Multimodal prompt fills or exceeds the configured context",
                       "messages");
    }
    const uint32_t remaining = settings.maxContextTokens - static_cast<uint32_t>(builtIds.size());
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
    prepared.promptIds = std::move(builtIds);
    prepared.visionTokenSpans.clear();
    if (builtSpansValid) {
        prepared.visionTokenSpans = std::move(builtSpans);
    }
    prepared.renderedPromptTemplate.clear();
    prepared.renderedPromptTemplate.shrink_to_fit();
}

std::string ComputeSha256Hex(std::string_view data) {
#ifdef _WIN32
    if (data.size() <= static_cast<size_t>((std::numeric_limits<ULONG>::max)())) {
        struct ScopedSha256Provider {
            BCRYPT_ALG_HANDLE handle = nullptr;
            ScopedSha256Provider() {
                if (BCryptOpenAlgorithmProvider(&handle, BCRYPT_SHA256_ALGORITHM, nullptr, 0) < 0) {
                    handle = nullptr;
                }
            }
            ~ScopedSha256Provider() {
                if (handle) BCryptCloseAlgorithmProvider(handle, 0);
            }
        };
        static const ScopedSha256Provider provider;
        if (provider.handle) {
            uint8_t digest[32] = {};
            const NTSTATUS status = BCryptHash(
                provider.handle, nullptr, 0,
                const_cast<PUCHAR>(reinterpret_cast<const UCHAR*>(data.data())),
                static_cast<ULONG>(data.size()),
                digest, static_cast<ULONG>(sizeof(digest)));
            if (status >= 0) {
                return BytesToLowerHex(digest, sizeof(digest));
            }
        }
    }
#elif defined(AILA_HAS_OPENSSL_SHA256)
    uint8_t digest[32] = {};
    unsigned int digestLen = 0;
    if (EVP_Digest(data.data(), data.size(), digest, &digestLen, EVP_sha256(), nullptr) == 1 &&
        digestLen == sizeof(digest)) {
        return BytesToLowerHex(digest, sizeof(digest));
    }
#endif
    return ComputeSha256HexScalar(data);
}

std::string ComputeVisionImageHashHex(std::string_view data) {
    // MurmurHash3_x64_128 (seed = 0): fast, deterministic, thread-safe 128-bit digest
    // for internal vision cache keys (VisionTokenSpan & vision token-count lookup).
    auto rotl64 = [](uint64_t x, int r) noexcept -> uint64_t {
        return (x << r) | (x >> (64 - r));
    };
    auto fmix64 = [](uint64_t k) noexcept -> uint64_t {
        k ^= k >> 33;
        k *= 0xff51afd7ed558ccdULL;
        k ^= k >> 33;
        k *= 0xc4ceb9fe1a85ec53ULL;
        k ^= k >> 33;
        return k;
    };

    constexpr uint64_t c1 = 0x87c37b91114253d5ULL;
    constexpr uint64_t c2 = 0x4cf5ad432745937fULL;

    uint64_t h1 = 0;
    uint64_t h2 = 0;

    const auto* bytes = reinterpret_cast<const uint8_t*>(data.data());
    const size_t len = data.size();
    const size_t nblocks = len / 16;

    for (size_t i = 0; i < nblocks; ++i) {
        uint64_t k1 = 0;
        uint64_t k2 = 0;
        std::memcpy(&k1, bytes + i * 16, sizeof(k1));
        std::memcpy(&k2, bytes + i * 16 + 8, sizeof(k2));

        k1 *= c1; k1 = rotl64(k1, 31); k1 *= c2; h1 ^= k1;
        h1 = rotl64(h1, 27); h1 += h2; h1 = h1 * 5 + 0x52dce729ULL;

        k2 *= c2; k2 = rotl64(k2, 33); k2 *= c1; h2 ^= k2;
        h2 = rotl64(h2, 31); h2 += h1; h2 = h2 * 5 + 0x38495ab5ULL;
    }

    const uint8_t* tail = bytes + nblocks * 16;
    uint64_t k1 = 0;
    uint64_t k2 = 0;
    switch (len & 15) {
    case 15: k2 ^= static_cast<uint64_t>(tail[14]) << 48; [[fallthrough]];
    case 14: k2 ^= static_cast<uint64_t>(tail[13]) << 40; [[fallthrough]];
    case 13: k2 ^= static_cast<uint64_t>(tail[12]) << 32; [[fallthrough]];
    case 12: k2 ^= static_cast<uint64_t>(tail[11]) << 24; [[fallthrough]];
    case 11: k2 ^= static_cast<uint64_t>(tail[10]) << 16; [[fallthrough]];
    case 10: k2 ^= static_cast<uint64_t>(tail[9]) << 8;   [[fallthrough]];
    case 9:  k2 ^= static_cast<uint64_t>(tail[8]) << 0;
             k2 *= c2; k2 = rotl64(k2, 33); k2 *= c1; h2 ^= k2; [[fallthrough]];
    case 8:  k1 ^= static_cast<uint64_t>(tail[7]) << 56; [[fallthrough]];
    case 7:  k1 ^= static_cast<uint64_t>(tail[6]) << 48; [[fallthrough]];
    case 6:  k1 ^= static_cast<uint64_t>(tail[5]) << 40; [[fallthrough]];
    case 5:  k1 ^= static_cast<uint64_t>(tail[4]) << 32; [[fallthrough]];
    case 4:  k1 ^= static_cast<uint64_t>(tail[3]) << 24; [[fallthrough]];
    case 3:  k1 ^= static_cast<uint64_t>(tail[2]) << 16; [[fallthrough]];
    case 2:  k1 ^= static_cast<uint64_t>(tail[1]) << 8;  [[fallthrough]];
    case 1:  k1 ^= static_cast<uint64_t>(tail[0]) << 0;
             k1 *= c1; k1 = rotl64(k1, 31); k1 *= c2; h1 ^= k1;
             break;
    default:
             break;
    }

    h1 ^= static_cast<uint64_t>(len);
    h2 ^= static_cast<uint64_t>(len);
    h1 += h2;
    h2 += h1;
    h1 = fmix64(h1);
    h2 = fmix64(h2);
    h1 += h2;
    h2 += h1;

    uint8_t digest[16];
    std::memcpy(digest, &h1, sizeof(h1));
    std::memcpy(digest + 8, &h2, sizeof(h2));
    return BytesToLowerHex(digest, sizeof(digest));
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
    const std::string_view prefixView(prepared.renderedPromptTemplate.data(), earliestMissPos);
    const VisionSpecialTokens visionTokens = ResolveVisionSpecialTokens(tokenizer);
    std::vector<VisionSentinelMatch> matches;
    for (size_t i = 0; i < prepared.images.size(); ++i) {
        const std::string sentinel = prepared.visionSentinelPrefix + std::to_string(i) + ">>";
        const size_t pos = prefixView.find(sentinel);
        if (pos == std::string_view::npos) continue;
        if (!cachedTokenCounts[i].has_value() || *cachedTokenCounts[i] == 0) {
            return false;
        }
        matches.push_back(VisionSentinelMatch{pos, sentinel.size(), i, *cachedTokenCounts[i]});
    }
    std::sort(matches.begin(), matches.end(),
              [](const VisionSentinelMatch& a, const VisionSentinelMatch& b) { return a.pos < b.pos; });

    if (matches.empty()) {
        const auto ids = tokenizer.encode(std::string(prefixView));
        if (ids.empty()) return false;
        outPromptIds.reserve(ids.size());
        for (const int token : ids) {
            if (token < 0 || token >= tokenizer.vocab_size()) {
                outPromptIds.clear();
                return false;
            }
            outPromptIds.push_back(static_cast<int32_t>(token));
        }
        return true;
    }

    if (visionTokens.CanSpliceDirectly()) {
        std::vector<std::pair<size_t, size_t>> rawSpans;
        bool textHadPad = false;
        if (!SpliceVisionPromptTokens(prefixView, matches, tokenizer, visionTokens,
                                      outPromptIds, rawSpans, textHadPad) ||
            outPromptIds.empty() || textHadPad || rawSpans.size() != matches.size()) {
            outPromptIds.clear();
            outSpans.clear();
            return false;
        }
        outSpans.reserve(rawSpans.size());
        for (size_t i = 0; i < rawSpans.size(); ++i) {
            outSpans.push_back(VisionTokenSpan{
                rawSpans[i].first, rawSpans[i].second, imageHashes[matches[i].imageIdx]
            });
        }
        return true;
    }

    std::string prefix(prefixView);
    for (const auto& match : matches) {
        const std::string sentinel = prepared.visionSentinelPrefix + std::to_string(match.imageIdx) + ">>";
        const size_t pos = prefix.find(sentinel);
        if (pos == std::string::npos) return false;
        std::string replacement;
        replacement.reserve(32 + static_cast<size_t>(match.tokenCount) * 13);
        replacement += visionTokens.tokStart;
        for (uint32_t t = 0; t < match.tokenCount; ++t) {
            replacement += visionTokens.tokPad;
        }
        replacement += visionTokens.tokEnd;
        prefix.replace(pos, sentinel.size(), replacement);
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
    if (visionTokens.padId < 0) {
        outPromptIds.clear();
        return false;
    }
    std::vector<std::pair<size_t, size_t>> runs;
    runs.reserve(matches.size());
    for (size_t i = 0; i < outPromptIds.size();) {
        if (outPromptIds[i] != visionTokens.padId) { ++i; continue; }
        size_t j = i + 1;
        while (j < outPromptIds.size() && outPromptIds[j] == visionTokens.padId) ++j;
        runs.emplace_back(i, j);
        i = j;
    }
    if (runs.size() != matches.size()) {
        outPromptIds.clear();
        return false;
    }
    outSpans.reserve(runs.size());
    for (size_t i = 0; i < runs.size(); ++i) {
        if (runs[i].second - runs[i].first != matches[i].tokenCount) {
            outPromptIds.clear();
            outSpans.clear();
            return false;
        }
        outSpans.push_back(VisionTokenSpan{
            runs[i].first, runs[i].second, imageHashes[matches[i].imageIdx]
        });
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
