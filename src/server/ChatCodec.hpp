#pragma once

#include "chat/ChatTypes.hpp"
#include "runtime/InferenceClient.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

class Tokenizer;

namespace aila::server {

class ApiError : public std::runtime_error {
public:
    ApiError(int status, std::string errorCode, std::string message, std::string parameter = {});
    std::string ToJson() const;

    int httpStatus;
    std::string code;
    std::string param;
};

struct ChatSettings {
    std::string modelId;
    uint32_t maxContextTokens = 4096;
    uint32_t maxPromptTokens = 4096;
    uint32_t maxNewTokens = 1024;
    // Prefill work per scheduler step. Bounded by the prompt limit at render time.
    uint32_t prefillChunkSize = 512;
    // Per-request body and rendered-prompt byte ceiling. 1 MiB is the legacy
    // default; the server CLI may raise it up to 4 MiB.
    size_t maxBodyBytes = 2 * 1024 * 1024;
    size_t maxOutputBytes = 262144;
    double defaultTemperature = 0.6;
    double defaultTopP = 0.95;
    uint32_t defaultTopK = 20;
    ModelFamily family = ModelFamily::Qwen3Dense;
    bool allowVision = false;
    chat::ReasoningEffortCapabilities reasoningEffort;
};

struct ChatVisionImage {
    std::string bytes;
    std::string ext;
};

struct PreparedChat {
    bool stream = false;
    bool includeUsage = false;
    bool parallelToolCalls = true;
    std::vector<int32_t> promptIds;
    std::vector<ChatVisionImage> images;
    std::vector<std::string> stopSequences;
    std::vector<std::string> allowedTools;
    std::string renderedPromptTemplate;
    std::string visionSentinelPrefix;
    runtime::InferenceRequestOptions options;
    chat::ChatRequest chatRequest;
    // A generation prompt can already contain an opening <think> marker.
    bool startsInReasoning = false;
    // True when prompt tokenization happens inside an isolated IPC v1 worker
    // (e.g. DiffusionGemma), so host-side promptIds is intentionally empty.
    bool workerTokenized = false;
    // True when the caller omitted both max_tokens and max_completion_tokens so
    // the generation limit adapts to remaining context once prompt length is known.
    bool autoMaxNewTokens = false;
    // True when B3-3 auto answer-room thinking reserve populated options.thinkingBudget.
    bool autoThinkingReserve = false;
    uint64_t cachedPromptTokens = 0; // Server-owned exact prefix reuse, not a request field.
};

// Strict text and function-tool OpenAI-style input (plus data-URI image parts when
// settings.allowVision is true). Unknown fields and unsupported features
// are rejected before template rendering or inference admission. The full
// prompt + requested generation must fit the Session, including reused tokens.
PreparedChat PrepareChat(std::string_view body, const Tokenizer& tokenizer,
                         const ChatSettings& settings);

// Prepare an OpenAI-style chat request (text and optional data-URI images) for
// an IPC v1 external chat backend such as DiffusionGemma, where template
// rendering, vision encoding, and tokenization occur inside the worker.
PreparedChat PrepareDiffusionChat(std::string_view body, const ChatSettings& settings);

// Serialize a PreparedChat from PrepareDiffusionChat into an OpenAI-style
// messages JSON array, substituting any image sentinels with staged local paths.
std::string BuildDiffusionMessagesJson(const PreparedChat& prepared,
                                       const std::vector<std::string>& stagedImagePaths);

// Finalize a multimodal PreparedChat after worker-side vision encoding has returned
// the per-image token counts. Expands image sentinels into <|vision_start|> + N*<|image_pad|>
// + <|vision_end|>, tokenizes, and checks context limits.
void FinalizeVisionChat(PreparedChat& prepared, const std::vector<uint32_t>& tokenCounts,
                        const Tokenizer& tokenizer, const ChatSettings& settings);

// Tool markers can be added-token IDs that legacy Tokenizer::decode hides.
// Preserve them only for an HTTP request that actually offers function tools.
std::string DecodeChatToken(const Tokenizer& tokenizer, const PreparedChat& prepared, int32_t tokenId);

struct ChatIdentity {
    std::string id;
    std::string model;
    int64_t createdUnixSeconds = 0;
};

struct ChatCompletion {
    std::string json;
    // Complete "data: ...\n\n" SSE frames, including the final [DONE].
    std::vector<std::string> sseFrames;
    int httpStatus = 200;
    bool failed = false;
    std::string errorSummary;
    // Bounded diagnostics, e.g. an unsolicited tool block retained as text.
    std::vector<std::string> warnings;
};

// Single-consumer adapter. Tokenizer::decode may split UTF-8 scalars or control
// markers between calls; only complete UTF-8 is emitted. Normal serialized
// output and raw input text are bounded by maxOutputBytes, with a reserved
// failure envelope. No socket or inference callbacks run in this class.
class ChatOutput final {
public:
    ChatOutput(ChatIdentity identity, const PreparedChat& prepared, size_t maxOutputBytes = 262144);
    ~ChatOutput();
    ChatOutput(ChatOutput&&) noexcept;
    ChatOutput& operator=(ChatOutput&&) noexcept;
    ChatOutput(const ChatOutput&) = delete;
    ChatOutput& operator=(const ChatOutput&) = delete;

    std::vector<std::string> Begin();
    std::vector<std::string> PushText(std::string_view bytes);
    std::vector<std::string> PushToken(std::string_view bytes);
    bool StopSequenceMatched() const noexcept;
    ChatCompletion Finish(const ipc::v2::Summary& summary, bool localFailure = false);
    // Use after a thrown ApiError or another HTTP-layer failure; stream output
    // receives an error payload and [DONE], never a successful finish_reason.
    ChatCompletion Fail(const ApiError& error);

private:
    struct State;
    std::unique_ptr<State> state_;
};

} // namespace aila::server
