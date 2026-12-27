#include "aila_api.h"
#include "api/aila_internal.hpp"
#include "engine/Engine.hpp"
#include "chat/ChatJson.hpp"
#include "chat/StructuredStreamParser.hpp"
#include "utils/ForceAlignerPostProcess.hpp"
#include "base/Profiling.hpp"
#include "AudioPreprocessor.hpp"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <functional>
#include <limits>
#include <mutex>
#include <string>
#include <thread>

// ============================================================
// Version
// ============================================================
#ifdef AILA_VERSION
static const char* AILA_VERSION_STRING = AILA_VERSION;
#else
static const char* AILA_VERSION_STRING = "0.3.0";
#endif

// ============================================================
// Opaque handle wraps InferenceEngine
// ============================================================
struct AilaEngine {
    InferenceEngine engine;
};

// ============================================================
// Helper: Convert C config to C++ config
// ============================================================
static GenerationConfig to_cpp_config(const AilaGenConfig* c_config) {
    GenerationConfig cfg;
    if (!c_config) return cfg;

    cfg.max_new_tokens     = c_config->max_new_tokens;
    cfg.temperature        = c_config->temperature;
    cfg.top_k              = c_config->top_k;
    cfg.top_p              = c_config->top_p;
    cfg.repetition_penalty = c_config->repetition_penalty;
    cfg.presence_penalty   = c_config->presence_penalty;
    cfg.frequency_penalty  = c_config->frequency_penalty;
    cfg.do_sample          = (c_config->do_sample != 0);
    cfg.decode_chunk_size  = c_config->decode_chunk_size;
    cfg.stream_chunk_size  = c_config->stream_chunk_size;
    return cfg;
}

static bool v2_has_field(const AilaGenConfigV2* c_config, size_t offset, size_t size) {
    return c_config &&
           c_config->struct_size >= offset + size;
}

#define AILA_V2_HAS_FIELD(config, field) \
    v2_has_field((config), offsetof(AilaGenConfigV2, field), sizeof((config)->field))

static GenerationConfig to_cpp_config_v2(const AilaGenConfigV2* c_config) {
    GenerationConfig cfg;
    if (!c_config) return cfg;

    if (AILA_V2_HAS_FIELD(c_config, max_new_tokens)) {
        cfg.max_new_tokens = c_config->max_new_tokens;
    }
    if (AILA_V2_HAS_FIELD(c_config, temperature)) {
        cfg.temperature = c_config->temperature;
    }
    if (AILA_V2_HAS_FIELD(c_config, top_k)) {
        cfg.top_k = c_config->top_k;
    }
    if (AILA_V2_HAS_FIELD(c_config, top_p)) {
        cfg.top_p = c_config->top_p;
    }
    if (AILA_V2_HAS_FIELD(c_config, repetition_penalty)) {
        cfg.repetition_penalty = c_config->repetition_penalty;
    }
    if (AILA_V2_HAS_FIELD(c_config, presence_penalty)) {
        cfg.presence_penalty = c_config->presence_penalty;
    }
    if (AILA_V2_HAS_FIELD(c_config, frequency_penalty)) {
        cfg.frequency_penalty = c_config->frequency_penalty;
    }
    if (AILA_V2_HAS_FIELD(c_config, do_sample)) {
        cfg.do_sample = (c_config->do_sample != 0);
    }
    if (AILA_V2_HAS_FIELD(c_config, decode_chunk_size)) {
        cfg.decode_chunk_size = c_config->decode_chunk_size;
    }
    if (AILA_V2_HAS_FIELD(c_config, stream_chunk_size)) {
        cfg.stream_chunk_size = c_config->stream_chunk_size;
    }
    if (AILA_V2_HAS_FIELD(c_config, thinking_budget_tokens)) {
        cfg.thinking_budget_tokens = std::max(-1, c_config->thinking_budget_tokens);
    }
    if (AILA_V2_HAS_FIELD(c_config, sampling_seed)) {
        cfg.sampling_seed = c_config->sampling_seed;
    }
    if (AILA_V2_HAS_FIELD(c_config, use_fixed_seed)) {
        cfg.use_fixed_seed = (c_config->use_fixed_seed != 0);
    }
    return cfg;
}

#undef AILA_V2_HAS_FIELD

static char* copy_string_result(const std::string& result) {
    char* out = static_cast<char*>(malloc(result.size() + 1));
    if (!out) return nullptr;
    memcpy(out, result.c_str(), result.size() + 1);
    return out;
}

static int to_c_error_code(EngineErrorCode code) {
    switch (code) {
        case EngineErrorCode::Ok: return AILA_OK;
        case EngineErrorCode::InvalidArgument: return AILA_ERR_INVALID_ARGUMENT;
        case EngineErrorCode::TemplateError: return AILA_ERR_TEMPLATE;
        case EngineErrorCode::JsonParseError: return AILA_ERR_JSON_PARSE;
        case EngineErrorCode::VisionNotEnabled: return AILA_ERR_VISION_NOT_ENABLED;
        case EngineErrorCode::ContextOverflow: return AILA_ERR_CONTEXT_OVERFLOW;
        case EngineErrorCode::ModelCapability: return AILA_ERR_MODEL_CAPABILITY;
        default: return AILA_ERR_RUNTIME;
    }
}

static int to_c_chat_stream_event_type(aila::chat::StructuredStreamEventType type) {
    switch (type) {
        case aila::chat::StructuredStreamEventType::ReasoningDelta:
            return AILA_CHAT_STREAM_REASONING_DELTA;
        case aila::chat::StructuredStreamEventType::ContentDelta:
            return AILA_CHAT_STREAM_CONTENT_DELTA;
        case aila::chat::StructuredStreamEventType::ToolCallDelta:
            return AILA_CHAT_STREAM_TOOL_CALL_DELTA;
        case aila::chat::StructuredStreamEventType::Warning:
            return AILA_CHAT_STREAM_WARNING;
        case aila::chat::StructuredStreamEventType::Final:
            return AILA_CHAT_STREAM_FINAL;
    }
    return AILA_CHAT_STREAM_CONTENT_DELTA;
}

static int run_streaming_call(AilaEngine* engine,
                              AilaTokenCallback callback,
                              void* user_data,
                              const std::function<void(bool&)>& invoke) {
    if (!engine || !callback) return -1;
    try {
        bool aborted = false;
        invoke(aborted);
        if (engine->engine.last_error_code() != EngineErrorCode::Ok) {
            return -1;
        }
        return aborted ? 1 : 0;
    } catch (const std::exception& e) {
        AILA_LOG_ERROR("[C-API] Stream generate failed: %s", e.what());
        return -1;
    } catch (...) {
        AILA_LOG_ERROR("[C-API] Stream generate failed: unknown exception");
        return -1;
    }
}

// ============================================================
// API Implementation
// ============================================================

AILA_API const char* aila_version(void) {
    return AILA_VERSION_STRING;
}

AILA_API AilaEngine* aila_engine_create(void) {
    try {
        return new AilaEngine();
    } catch (...) {
        return nullptr;
    }
}

AILA_API int aila_engine_init(AilaEngine* engine, const char* model_dir, int max_seq_len) {
    if (!engine || !model_dir) return -1;
    try {
        bool ok = engine->engine.init(std::string(model_dir), max_seq_len);
        return ok ? 0 : -1;
    } catch (const std::exception& e) {
        AILA_LOG_ERROR("[C-API] Init failed: %s", e.what());
        return -1;
    } catch (...) {
        AILA_LOG_ERROR("[C-API] Init failed: unknown exception");
        return -1;
    }
}

AILA_API void aila_engine_destroy(AilaEngine* engine) {
    delete engine;
}

AILA_API AilaGenConfig aila_default_gen_config(void) {
    AilaGenConfig cfg;
    cfg.max_new_tokens     = 512;
    cfg.temperature        = 0.6f;
    cfg.top_k              = 20;
    cfg.top_p              = 0.95f;
    cfg.repetition_penalty = 1.0f;
    cfg.presence_penalty   = 0.0f;
    cfg.frequency_penalty  = 0.0f;
    cfg.do_sample          = 1;
    cfg.decode_chunk_size  = 12;
    cfg.stream_chunk_size  = 4;
    return cfg;
}

AILA_API AilaGenConfigV2 aila_default_gen_config_v2(void) {
    const AilaGenConfig base = aila_default_gen_config();
    AilaGenConfigV2 cfg{};
    cfg.struct_size = sizeof(AilaGenConfigV2);
    cfg.max_new_tokens = base.max_new_tokens;
    cfg.temperature = base.temperature;
    cfg.top_k = base.top_k;
    cfg.top_p = base.top_p;
    cfg.repetition_penalty = base.repetition_penalty;
    cfg.presence_penalty = base.presence_penalty;
    cfg.frequency_penalty = base.frequency_penalty;
    cfg.do_sample = base.do_sample;
    cfg.decode_chunk_size = base.decode_chunk_size;
    cfg.stream_chunk_size = base.stream_chunk_size;
    cfg.thinking_budget_tokens = -1;
    cfg.sampling_seed = 42;
    cfg.use_fixed_seed = 0;
    return cfg;
}

AILA_API AilaDetectionConfig aila_default_detection_config(void) {
    AilaDetectionConfig config{};
    config.struct_size = sizeof(AilaDetectionConfig);
    config.confidence_threshold = 0.25f;
    config.max_detections = 300;
    return config;
}

static bool to_cpp_detection_config(const AilaDetectionConfig* source,
                                    DetectionConfig& destination) {
    if (!source) return true;
    if (source->struct_size < offsetof(AilaDetectionConfig, max_detections) +
                                  sizeof(source->max_detections)) return false;
    destination.confidence_threshold = source->confidence_threshold;
    destination.max_detections = source->max_detections;
    return std::isfinite(destination.confidence_threshold) &&
           destination.confidence_threshold >= 0.0f &&
           destination.confidence_threshold <= 1.0f &&
           destination.max_detections >= 1 && destination.max_detections <= 300;
}

static int copy_detection_result(const std::vector<Detection>& source,
                                 AilaDetection** out_detections, int* out_count) {
    if (source.empty()) return AILA_OK;
    if (source.size() > static_cast<size_t>((std::numeric_limits<int>::max)())) {
        return AILA_ERR_RUNTIME;
    }
    auto* output = static_cast<AilaDetection*>(
        std::calloc(source.size(), sizeof(AilaDetection)));
    if (!output) return AILA_ERR_RUNTIME;
    for (size_t index = 0; index < source.size(); ++index) {
        output[index].struct_size = sizeof(AilaDetection);
        output[index].x1 = source[index].x1;
        output[index].y1 = source[index].y1;
        output[index].x2 = source[index].x2;
        output[index].y2 = source[index].y2;
        output[index].confidence = source[index].confidence;
        output[index].class_id = source[index].class_id;
        output[index].class_name = copy_string_result(source[index].class_name);
        if (!output[index].class_name) {
            for (size_t prior = 0; prior < index; ++prior) {
                std::free(const_cast<char*>(output[prior].class_name));
            }
            std::free(output);
            return AILA_ERR_RUNTIME;
        }
    }
    *out_detections = output;
    *out_count = static_cast<int>(source.size());
    return AILA_OK;
}

template <typename Invoke>
static int run_detection(AilaEngine* engine, const AilaDetectionConfig* config,
                         AilaDetection** out_detections, int* out_count, Invoke&& invoke) {
    if (out_detections) *out_detections = nullptr;
    if (out_count) *out_count = 0;
    if (!engine || !out_detections || !out_count) return AILA_ERR_INVALID_ARGUMENT;
    DetectionConfig cpp_config;
    if (!to_cpp_detection_config(config, cpp_config)) return AILA_ERR_INVALID_ARGUMENT;
    try {
        std::vector<Detection> detections = invoke(cpp_config);
        if (engine->engine.last_error_code() != EngineErrorCode::Ok) {
            return to_c_error_code(engine->engine.last_error_code());
        }
        return copy_detection_result(detections, out_detections, out_count);
    } catch (const std::exception& error) {
        AILA_LOG_ERROR("[C-API] Detection failed: %s", error.what());
        return AILA_ERR_RUNTIME;
    } catch (...) {
        AILA_LOG_ERROR("[C-API] Detection failed: unknown exception");
        return AILA_ERR_RUNTIME;
    }
}

AILA_API int aila_detect_file(AilaEngine* engine, const char* image_path,
                              const AilaDetectionConfig* config,
                              AilaDetection** out_detections, int* out_count) {
    if (!image_path) {
        if (out_detections) *out_detections = nullptr;
        if (out_count) *out_count = 0;
        return AILA_ERR_INVALID_ARGUMENT;
    }
    return run_detection(engine, config, out_detections, out_count,
        [&](const DetectionConfig& value) { return engine->engine.detect_file(image_path, value); });
}

AILA_API int aila_detect_encoded(AilaEngine* engine, const void* encoded_bytes,
                                 size_t encoded_size, const AilaDetectionConfig* config,
                                 AilaDetection** out_detections, int* out_count) {
    if (!encoded_bytes || encoded_size == 0) {
        if (out_detections) *out_detections = nullptr;
        if (out_count) *out_count = 0;
        return AILA_ERR_INVALID_ARGUMENT;
    }
    return run_detection(engine, config, out_detections, out_count,
        [&](const DetectionConfig& value) {
            return engine->engine.detect_encoded(
                static_cast<const uint8_t*>(encoded_bytes), encoded_size, value);
        });
}

AILA_API int aila_detect_pixels(AilaEngine* engine, const void* pixels, size_t size_bytes,
                                int width, int height, int row_stride, AilaPixelFormat format,
                                const AilaDetectionConfig* config,
                                AilaDetection** out_detections, int* out_count) {
    if (!pixels || width <= 0 || height <= 0 || row_stride <= 0 ||
        format < AILA_PIXEL_RGB8 || format > AILA_PIXEL_BGRA8) {
        if (out_detections) *out_detections = nullptr;
        if (out_count) *out_count = 0;
        return AILA_ERR_INVALID_ARGUMENT;
    }
    return run_detection(engine, config, out_detections, out_count,
        [&](const DetectionConfig& value) {
            ImageView image;
            image.data = static_cast<const uint8_t*>(pixels); image.size_bytes = size_bytes;
            image.width = width; image.height = height; image.row_stride = row_stride;
            image.format = static_cast<PixelFormat>(format);
            return engine->engine.detect_pixels(image, value);
        });
}

AILA_API void aila_free_detections(AilaDetection* detections, int count) {
    if (!detections) return;
    for (int index = 0; index < count; ++index) {
        std::free(const_cast<char*>(detections[index].class_name));
    }
    std::free(detections);
}

AILA_API char* aila_generate(AilaEngine* engine, const char* prompt, const AilaGenConfig* config) {
    if (!engine || !prompt) return nullptr;

    try {
        GenerationConfig cfg = to_cpp_config(config);
        std::string result = engine->engine.generate(std::string(prompt), cfg, nullptr);
        if (engine->engine.last_error_code() != EngineErrorCode::Ok) {
            return nullptr;
        }

        return copy_string_result(result);
    } catch (const std::exception& e) {
        AILA_LOG_ERROR("[C-API] Generate failed: %s", e.what());
        return nullptr;
    } catch (...) {
        AILA_LOG_ERROR("[C-API] Generate failed: unknown exception");
        return nullptr;
    }
}

AILA_API char* aila_generate_messages(AilaEngine* engine, const char* messages_json,
                                      const AilaGenConfig* config) {
    if (!engine || !messages_json) return nullptr;
    try {
        GenerationConfig cfg = to_cpp_config(config);
        std::string result = engine->engine.generate_messages_json(std::string(messages_json), cfg, nullptr);
        if (engine->engine.last_error_code() != EngineErrorCode::Ok) {
            return nullptr;
        }
        return copy_string_result(result);
    } catch (const std::exception& e) {
        AILA_LOG_ERROR("[C-API] Generate messages failed: %s", e.what());
        return nullptr;
    } catch (...) {
        AILA_LOG_ERROR("[C-API] Generate messages failed: unknown exception");
        return nullptr;
    }
}

AILA_API char* aila_generate_chat_json(AilaEngine* engine, const char* chat_request_json,
                                       const AilaGenConfig* config) {
    if (!engine || !chat_request_json) return nullptr;
    try {
        GenerationConfig cfg = to_cpp_config(config);
        std::string result = engine->engine.generate_chat_json(std::string(chat_request_json), cfg, nullptr);
        if (engine->engine.last_error_code() != EngineErrorCode::Ok) {
            return nullptr;
        }
        return copy_string_result(result);
    } catch (const std::exception& e) {
        AILA_LOG_ERROR("[C-API] Generate chat JSON failed: %s", e.what());
        return nullptr;
    } catch (...) {
        AILA_LOG_ERROR("[C-API] Generate chat JSON failed: unknown exception");
        return nullptr;
    }
}

AILA_API char* aila_generate_chat_json_ex(AilaEngine* engine, const char* chat_request_json,
                                          const AilaGenConfigV2* config) {
    if (!engine || !chat_request_json) return nullptr;
    if (config && config->struct_size == 0) return nullptr;
    try {
        GenerationConfig cfg = to_cpp_config_v2(config);
        std::string result = engine->engine.generate_chat_json(std::string(chat_request_json), cfg, nullptr);
        if (engine->engine.last_error_code() != EngineErrorCode::Ok) {
            return nullptr;
        }
        return copy_string_result(result);
    } catch (const std::exception& e) {
        AILA_LOG_ERROR("[C-API] Generate chat JSON v2 failed: %s", e.what());
        return nullptr;
    } catch (...) {
        AILA_LOG_ERROR("[C-API] Generate chat JSON v2 failed: unknown exception");
        return nullptr;
    }
}

AILA_API int aila_generate_chat_json_stream_ex(AilaEngine* engine,
                                               const char* chat_request_json,
                                               const AilaGenConfigV2* config,
                                               AilaChatStreamCallback callback,
                                               void* user_data) {
    if (!engine || !chat_request_json || !callback) return -1;
    if (config && config->struct_size == 0) return -1;

    try {
        GenerationConfig cfg = to_cpp_config_v2(config);
        aila::chat::ChatRequest request;
        std::string parse_error;
        if (!aila::chat::parse_chat_request_json(std::string(chat_request_json), cfg, request, &parse_error)) {
            AILA_LOG_ERROR("[C-API] Structured chat stream parse failed: %s", parse_error.c_str());
            engine->engine.set_error(EngineErrorCode::JsonParseError, parse_error);
            return -1;
        }

        std::string warnings_json;
        std::string tool_calls_json;
        return engine->engine.generate_chat_request_stream(
            request,
            [&](const aila::chat::StructuredStreamEvent& cpp_event) {
                warnings_json.clear();
                tool_calls_json.clear();
                if (!cpp_event.warnings.empty()) {
                    warnings_json = "[";
                    for (size_t i = 0; i < cpp_event.warnings.size(); ++i) {
                        if (i != 0) {
                            warnings_json += ",";
                        }
                        warnings_json += aila::chat::json_escape_string(cpp_event.warnings[i]);
                    }
                    warnings_json += "]";
                }
                if (cpp_event.type == aila::chat::StructuredStreamEventType::Final &&
                    !cpp_event.tool_calls.empty()) {
                    tool_calls_json = aila::chat::tool_calls_to_json(cpp_event.tool_calls);
                }

                AilaChatStreamEvent event{};
                event.struct_size = sizeof(AilaChatStreamEvent);
                event.type = to_c_chat_stream_event_type(cpp_event.type);
                event.text = cpp_event.text.empty() ? nullptr : cpp_event.text.c_str();
                event.tool_call_id = cpp_event.tool_call_id.empty() ? nullptr : cpp_event.tool_call_id.c_str();
                event.tool_name = cpp_event.tool_name.empty() ? nullptr : cpp_event.tool_name.c_str();
                event.arguments_delta = cpp_event.arguments_delta.empty() ? nullptr : cpp_event.arguments_delta.c_str();
                event.finish_reason = cpp_event.finish_reason.empty() ? nullptr : cpp_event.finish_reason.c_str();
                event.warnings_json = warnings_json.empty() ? nullptr : warnings_json.c_str();
                event.tool_calls_json = tool_calls_json.empty() ? nullptr : tool_calls_json.c_str();
                return callback(&event, user_data) == 0;
            });
    } catch (const std::exception& e) {
        AILA_LOG_ERROR("[C-API] Structured chat stream failed: %s", e.what());
        return -1;
    } catch (...) {
        AILA_LOG_ERROR("[C-API] Structured chat stream failed: unknown exception");
        return -1;
    }
}

AILA_API int aila_generate_messages_stream(AilaEngine* engine, const char* messages_json,
                                           const AilaGenConfig* config,
                                           AilaTokenCallback callback, void* user_data) {
    if (!engine || !messages_json || !callback) return -1;

    GenerationConfig cfg = to_cpp_config(config);
    return run_streaming_call(engine, callback, user_data, [&](bool& aborted) {
        engine->engine.generate_messages_json(std::string(messages_json), cfg,
            [&](const std::string& token_text) {
                if (!aborted) {
                    int ret = callback(token_text.c_str(), user_data);
                    if (ret != 0) aborted = true;
                }
            });
    });
}

int aila_internal_generate_messages_stream_v2(AilaEngine* engine, const char* messages_json,
                                              const AilaGenConfigV2* config,
                                              AilaTokenCallback callback, void* user_data) {
    if (!engine || !messages_json || !callback) return -1;
    if (config && config->struct_size == 0) return -1;

    GenerationConfig cfg = to_cpp_config_v2(config);
    return run_streaming_call(engine, callback, user_data, [&](bool& aborted) {
        engine->engine.generate_messages_json(std::string(messages_json), cfg,
            [&](const std::string& token_text) {
                if (!aborted) {
                    int ret = callback(token_text.c_str(), user_data);
                    if (ret != 0) aborted = true;
                }
            });
    });
}

void aila_internal_last_generation_stats(AilaEngine* engine,
                                         int* prompt_tokens,
                                         int* generated_tokens,
                                         std::string* finish_reason) {
    if (!engine) {
        if (prompt_tokens) *prompt_tokens = 0;
        if (generated_tokens) *generated_tokens = 0;
        if (finish_reason) finish_reason->clear();
        return;
    }
    if (prompt_tokens) *prompt_tokens = engine->engine.last_generation_prompt_tokens();
    if (generated_tokens) *generated_tokens = engine->engine.last_generation_generated_tokens();
    if (finish_reason) *finish_reason = engine->engine.last_generation_finish_reason();
}

AILA_API int aila_generate_stream(AilaEngine* engine, const char* prompt,
                                   const AilaGenConfig* config,
                                   AilaTokenCallback callback, void* user_data) {
    if (!engine || !prompt || !callback) return -1;

    GenerationConfig cfg = to_cpp_config(config);
    return run_streaming_call(engine, callback, user_data, [&](bool& aborted) {
        engine->engine.generate(std::string(prompt), cfg,
            [&](const std::string& token_text) {
                if (!aborted) {
                    int ret = callback(token_text.c_str(), user_data);
                    if (ret != 0) aborted = true;
                }
            });
    });
}

AILA_API void aila_free_string(char* str) {
    free(str);
}

AILA_API void aila_set_log_callback(AilaLogCallback callback, void* user_data) {
    aila::set_log_callback(callback, user_data);
}

AILA_API void aila_set_log_level(int level) {
    if (level >= 0 && level <= 3) {
        aila::set_log_level(static_cast<aila::LogLevel>(level));
    }
}

AILA_API void aila_engine_reset_context(AilaEngine* engine) {
    if (engine) {
        engine->engine.reset_context();
    }
}

AILA_API int aila_engine_context_length(AilaEngine* engine) {
    if (!engine) return 0;
    return engine->engine.context_length();
}

AILA_API int aila_last_error_code(AilaEngine* engine) {
    if (!engine) return AILA_ERR_INVALID_ARGUMENT;
    return to_c_error_code(engine->engine.last_error_code());
}

AILA_API const char* aila_last_error_message(AilaEngine* engine) {
    static const char* kEmpty = "";
    if (!engine) return kEmpty;
    return engine->engine.last_error_message().c_str();
}

AILA_API char* aila_transcribe(
    AilaEngine* engine,
    const char* wav_path,
    const AilaGenConfig* config,
    const char* forced_language,
    const char* system_prompt,
    float segment_sec,
    int past_text_conditioning,
    AilaTokenCallback token_callback,
    void* user_data,
    char** language_out
) {
    if (language_out) {
        *language_out = nullptr;
    }
    if (!engine || !wav_path) {
        return nullptr;
    }

    try {
        GenerationConfig cfg = to_cpp_config(config);
        std::string cpp_lang;
        std::string cpp_forced = forced_language ? forced_language : "";
        std::string cpp_sys = system_prompt ? system_prompt : "";
        bool cpp_past = (past_text_conditioning != 0);

        std::function<void(const std::string&)> token_cb = nullptr;
        if (token_callback) {
            token_cb = [=](const std::string& token_text) {
                token_callback(token_text.c_str(), user_data);
            };
        }

        std::string result = engine->engine.transcribe(
            std::string(wav_path),
            cfg,
            &cpp_lang,
            cpp_forced,
            cpp_sys,
            segment_sec,
            cpp_past,
            token_cb
        );

        if (engine->engine.last_error_code() != EngineErrorCode::Ok) {
            return nullptr;
        }

        // Return recognized language if requested
        if (language_out && !cpp_lang.empty()) {
            char* out_lang = static_cast<char*>(malloc(cpp_lang.size() + 1));
            if (out_lang) {
                memcpy(out_lang, cpp_lang.c_str(), cpp_lang.size() + 1);
                *language_out = out_lang;
            }
        }

        // Return transcript text
        char* out_text = static_cast<char*>(malloc(result.size() + 1));
        if (!out_text) {
            // Cleanup language string if allocated
            if (language_out && *language_out) {
                free(*language_out);
                *language_out = nullptr;
            }
            return nullptr;
        }
        memcpy(out_text, result.c_str(), result.size() + 1);
        return out_text;
    } catch (const std::exception& e) {
        AILA_LOG_ERROR("[C-API] Transcribe failed: %s", e.what());
        if (language_out && *language_out) {
            free(*language_out);
            *language_out = nullptr;
        }
        return nullptr;
    } catch (...) {
        AILA_LOG_ERROR("[C-API] Transcribe failed: unknown exception");
        if (language_out && *language_out) {
            free(*language_out);
            *language_out = nullptr;
        }
        return nullptr;
    }
}

struct AilaTranscribeStream {
    AilaTranscribeStream(
        InferenceEngine* engine,
        const GenerationConfig& gen_config,
        const std::string& forced_language,
        const std::string& system_prompt
    ) : cpp_stream(engine, gen_config, forced_language, system_prompt) {}

    InferenceEngine::TranscribeStream cpp_stream;
};

AILA_API AilaTranscribeStream* aila_transcribe_stream_create(
    AilaEngine* engine,
    const AilaGenConfig* config,
    const char* forced_language,
    const char* system_prompt
) {
    if (!engine) return nullptr;

    try {
        engine->engine.clear_error();

        if (engine->engine.model_spec().family != ModelFamily::Qwen3ASR) {
            engine->engine.set_error(
                engine->engine.model_spec().family == ModelFamily::Yolo26
                    ? EngineErrorCode::ModelCapability : EngineErrorCode::RuntimeError,
                "Model does not support ASR");
            return nullptr;
        }

        GenerationConfig cfg = to_cpp_config(config);
        std::string cpp_forced = forced_language ? forced_language : "";
        std::string cpp_sys = system_prompt ? system_prompt : "";

        return new AilaTranscribeStream(&(engine->engine), cfg, cpp_forced, cpp_sys);
    } catch (const std::exception& e) {
        AILA_LOG_ERROR("[C-API] Create transcribe stream failed: %s", e.what());
        engine->engine.set_error(EngineErrorCode::RuntimeError, e.what());
        return nullptr;
    } catch (...) {
        AILA_LOG_ERROR("[C-API] Create transcribe stream failed: unknown exception");
        engine->engine.set_error(EngineErrorCode::RuntimeError, "Unknown exception in stream creation");
        return nullptr;
    }
}

AILA_API int aila_transcribe_stream_feed(
    AilaTranscribeStream* stream,
    const float* samples,
    int sample_count
) {
    if (!stream || !samples || sample_count <= 0) {
        return AILA_ERR_INVALID_ARGUMENT;
    }

    try {
        stream->cpp_stream.feed_audio(samples, static_cast<size_t>(sample_count));
        return AILA_OK;
    } catch (const std::exception& e) {
        AILA_LOG_ERROR("[C-API] Stream feed failed: %s", e.what());
        return AILA_ERR_RUNTIME;
    } catch (...) {
        AILA_LOG_ERROR("[C-API] Stream feed failed: unknown exception");
        return AILA_ERR_RUNTIME;
    }
}

AILA_API int aila_transcribe_stream_get_text(
    AilaTranscribeStream* stream,
    char** out_stable,
    char** out_partial
) {
    if (out_stable) *out_stable = nullptr;
    if (out_partial) *out_partial = nullptr;

    if (!stream) {
        return AILA_ERR_INVALID_ARGUMENT;
    }

    try {
        std::string stable;
        std::string partial;
        stream->cpp_stream.get_text(stable, partial);

        if (out_stable && !stable.empty()) {
            char* s = static_cast<char*>(malloc(stable.size() + 1));
            if (s) {
                memcpy(s, stable.c_str(), stable.size() + 1);
                *out_stable = s;
            }
        }

        if (out_partial && !partial.empty()) {
            char* p = static_cast<char*>(malloc(partial.size() + 1));
            if (p) {
                memcpy(p, partial.c_str(), partial.size() + 1);
                *out_partial = p;
            }
        }

        return AILA_OK;
    } catch (const std::exception& e) {
        AILA_LOG_ERROR("[C-API] Stream get text failed: %s", e.what());
        if (out_stable && *out_stable) { free(*out_stable); *out_stable = nullptr; }
        if (out_partial && *out_partial) { free(*out_partial); *out_partial = nullptr; }
        return AILA_ERR_RUNTIME;
    } catch (...) {
        AILA_LOG_ERROR("[C-API] Stream get text failed: unknown exception");
        if (out_stable && *out_stable) { free(*out_stable); *out_stable = nullptr; }
        if (out_partial && *out_partial) { free(*out_partial); *out_partial = nullptr; }
        return AILA_ERR_RUNTIME;
    }
}

AILA_API void aila_transcribe_stream_destroy(AilaTranscribeStream* stream) {
    if (stream) {
        delete stream;
    }
}


AILA_API int aila_synthesize_wav(
    AilaEngine* engine,
    const int* text_tokens,
    int text_tokens_len,
    const float* speaker_embedding,
    int speaker_embedding_len,
    const AilaGenConfig* config,
    float** out_samples,
    int* out_sample_count
) {
    if (!engine || !text_tokens || text_tokens_len <= 0 || !out_samples || !out_sample_count) {
        return AILA_ERR_INVALID_ARGUMENT;
    }

    try {
        GenerationConfig cpp_cfg = to_cpp_config(config);
        
        std::vector<int> tokens(text_tokens, text_tokens + text_tokens_len);
        std::vector<float> spk_emb;
        if (speaker_embedding && speaker_embedding_len > 0) {
            spk_emb.assign(speaker_embedding, speaker_embedding + speaker_embedding_len);
        }

        std::vector<float> samples;
        bool ok = engine->engine.synthesize_wav(tokens, spk_emb, cpp_cfg, samples);
        if (!ok) {
            return to_c_error_code(engine->engine.last_error_code());
        }

        float* c_arr = (float*)malloc(samples.size() * sizeof(float));
        if (!c_arr) {
            return AILA_ERR_RUNTIME;
        }
        std::copy(samples.begin(), samples.end(), c_arr);

        *out_samples = c_arr;
        *out_sample_count = static_cast<int>(samples.size());

        return AILA_OK;
    } catch (const std::exception& e) {
        AILA_LOG_ERROR("[C-API] Synthesis WAV failed: %s", e.what());
        return AILA_ERR_RUNTIME;
    } catch (...) {
        AILA_LOG_ERROR("[C-API] Synthesis WAV failed: unknown exception");
        return AILA_ERR_RUNTIME;
    }
}

AILA_API int aila_synthesize_text_to_wav(
    AilaEngine* engine,
    const char* text,
    const float* speaker_embedding,
    int speaker_embedding_len,
    const AilaGenConfig* config,
    float** out_samples,
    int* out_sample_count
) {
    if (!engine || !text || !out_samples || !out_sample_count) {
        return AILA_ERR_INVALID_ARGUMENT;
    }

    try {
        GenerationConfig cpp_cfg = to_cpp_config(config);
        
        std::vector<float> spk_emb;
        if (speaker_embedding && speaker_embedding_len > 0) {
            spk_emb.assign(speaker_embedding, speaker_embedding + speaker_embedding_len);
        }

        std::vector<float> samples;
        bool ok = engine->engine.synthesize_text_to_wav(text, spk_emb, cpp_cfg, samples);
        if (!ok) {
            return to_c_error_code(engine->engine.last_error_code());
        }

        float* c_arr = (float*)malloc(samples.size() * sizeof(float));
        if (!c_arr) {
            return AILA_ERR_RUNTIME;
        }
        std::copy(samples.begin(), samples.end(), c_arr);

        *out_samples = c_arr;
        *out_sample_count = static_cast<int>(samples.size());

        return AILA_OK;
    } catch (const std::exception& e) {
        AILA_LOG_ERROR("[C-API] Synthesis text to WAV failed: %s", e.what());
        return AILA_ERR_RUNTIME;
    } catch (...) {
        AILA_LOG_ERROR("[C-API] Synthesis text to WAV failed: unknown exception");
        return AILA_ERR_RUNTIME;
    }
}

AILA_API void aila_free_samples(float* samples) {
    if (samples) {
        free(samples);
    }
}

AILA_API int aila_decode_mimi_vocoder(
    AilaEngine* engine,
    const int32_t* codes,
    int n_frames,
    float** out_samples,
    int* out_sample_count
) {
    if (!engine || !codes || n_frames <= 0 || !out_samples || !out_sample_count) {
        return AILA_ERR_INVALID_ARGUMENT;
    }

    try {
        std::vector<int32_t> codes_vec(codes, codes + n_frames * 16);
        std::vector<float> samples;
        
        bool ok = engine->engine.decode_mimi_vocoder(codes_vec, n_frames, samples);
        if (!ok) {
            return to_c_error_code(engine->engine.last_error_code());
        }

        float* c_arr = (float*)malloc(samples.size() * sizeof(float));
        if (!c_arr) {
            return AILA_ERR_RUNTIME;
        }
        std::copy(samples.begin(), samples.end(), c_arr);

        *out_samples = c_arr;
        *out_sample_count = static_cast<int>(samples.size());

        return AILA_OK;
    } catch (const std::exception& e) {
        AILA_LOG_ERROR("[C-API] Decode Mimi Vocoder failed: %s", e.what());
        return AILA_ERR_RUNTIME;
    } catch (...) {
        AILA_LOG_ERROR("[C-API] Decode Mimi Vocoder failed: unknown exception");
        return AILA_ERR_RUNTIME;
    }
}

AILA_API int aila_synthesize(
    AilaEngine* engine,
    const char* text,
    const char* reference_audio_path,
    const char* speaker_name,
    const char* instruct_text,
    const char* language,
    const AilaGenConfig* config,
    const char* output_wav_path
) {
    return aila_synthesize_ex(
        engine, text, reference_audio_path, speaker_name, instruct_text,
        language, config, nullptr, output_wav_path
    );
}

AILA_API AilaTTSOptions aila_tts_options_default(void) {
    AilaTTSOptions opts;
    std::memset(&opts, 0, sizeof(opts));
    opts.struct_size = static_cast<uint32_t>(sizeof(AilaTTSOptions));
    opts.voice_clone_mode = AILA_VOICE_CLONE_AUTO;
    return opts;
}

static bool parse_tts_options(const AilaTTSOptions* in, std::string& out_ref_text, VoiceCloneMode& out_mode,
                              uint64_t& out_sampling_seed, bool& out_use_fixed_seed,
                              int& out_inference_timesteps, float& out_cfg_value,
                              int& out_max_patches) {
    out_ref_text.clear();
    out_mode = VoiceCloneMode::Auto;
    out_sampling_seed = 0;
    out_use_fixed_seed = false;
    out_inference_timesteps = 10;
    out_cfg_value = 2.0f;
    out_max_patches = 0;
    if (!in) {
        return true;
    }
    if (in->struct_size != 0 && in->struct_size < sizeof(uint32_t)) {
        return false;
    }
    uint32_t sz = in->struct_size == 0 ? static_cast<uint32_t>(sizeof(AilaTTSOptions)) : in->struct_size;

    if (sz >= offsetof(AilaTTSOptions, reference_text) + sizeof(in->reference_text)) {
        if (in->reference_text) {
            out_ref_text = in->reference_text;
        }
    }
    if (sz >= offsetof(AilaTTSOptions, voice_clone_mode) + sizeof(in->voice_clone_mode)) {
        switch (in->voice_clone_mode) {
            case AILA_VOICE_CLONE_ICL: out_mode = VoiceCloneMode::Icl; break;
            case AILA_VOICE_CLONE_XVECTOR_ONLY: out_mode = VoiceCloneMode::XVectorOnly; break;
            case AILA_VOICE_CLONE_AUTO: default: out_mode = VoiceCloneMode::Auto; break;
        }
    }
    if (sz >= offsetof(AilaTTSOptions, sampling_seed) + sizeof(in->sampling_seed)) {
        out_sampling_seed = in->sampling_seed;
    }
    if (sz >= offsetof(AilaTTSOptions, use_fixed_seed) + sizeof(in->use_fixed_seed)) {
        if (in->use_fixed_seed != 0 && in->use_fixed_seed != 1) {
            return false;
        }
        out_use_fixed_seed = in->use_fixed_seed != 0;
    }
    if (sz >= sizeof(AilaTTSOptions)) {
        for (int i = 0; i < 3; ++i) {
            if (in->reserved[i] != 0) {
                return false;
            }
        }
    }
    if (sz >= offsetof(AilaTTSOptions, inference_timesteps) + sizeof(in->inference_timesteps)) {
        if (in->inference_timesteps != 0) {
            if (in->inference_timesteps < 1 || in->inference_timesteps > 100) return false;
            out_inference_timesteps = in->inference_timesteps;
        }
    }
    if (sz >= offsetof(AilaTTSOptions, cfg_value) + sizeof(in->cfg_value)) {
        if (!(in->cfg_value >= 0.0f && in->cfg_value <= 10.0f)) return false;
        if (in->cfg_value != 0.0f) out_cfg_value = in->cfg_value;
    }
    if (sz >= offsetof(AilaTTSOptions, max_patches) + sizeof(in->max_patches)) {
        if (in->max_patches < 0 || in->max_patches > 2000) return false;
        out_max_patches = in->max_patches;
    }
    return true;
}

AILA_API int aila_synthesize_ex(
    AilaEngine* engine,
    const char* text,
    const char* reference_audio_path,
    const char* speaker_name,
    const char* instruct_text,
    const char* language,
    const AilaGenConfig* config,
    const AilaTTSOptions* options,
    const char* output_wav_path
) {
    if (!engine || !text || !output_wav_path) {
        return AILA_ERR_INVALID_ARGUMENT;
    }
    std::string ref_text;
    VoiceCloneMode mode = VoiceCloneMode::Auto;
    uint64_t sampling_seed = 0;
    bool use_fixed_seed = false;
    int inference_timesteps = 10;
    float cfg_value = 2.0f;
    int max_patches = 0;
    if (!parse_tts_options(options, ref_text, mode, sampling_seed, use_fixed_seed,
                           inference_timesteps, cfg_value, max_patches)) {
        return AILA_ERR_INVALID_ARGUMENT;
    }
    try {
        GenerationConfig cpp_cfg = to_cpp_config(config);
        cpp_cfg.use_fixed_seed = use_fixed_seed;
        cpp_cfg.sampling_seed = sampling_seed;
        cpp_cfg.vox_inference_timesteps = inference_timesteps;
        cpp_cfg.vox_cfg_value = cfg_value;
        cpp_cfg.vox_max_patches = max_patches;

        std::vector<float> samples;
        bool ok = engine->engine.synthesizeSpeech(
            std::string(text),
            reference_audio_path ? std::string(reference_audio_path) : std::string(),
            speaker_name ? std::string(speaker_name) : std::string(),
            instruct_text ? std::string(instruct_text) : std::string(),
            language ? std::string(language) : std::string(),
            cpp_cfg,
            samples,
            ref_text,
            mode
        );

        if (!ok) {
            return to_c_error_code(engine->engine.last_error_code());
        }

        if (!save_wav(std::string(output_wav_path), samples,
                      static_cast<unsigned int>(engine->engine.tts_sample_rate()))) {
            return AILA_ERR_RUNTIME;
        }

        return AILA_OK;
    } catch (const std::exception& e) {
        AILA_LOG_ERROR("[C-API] aila_synthesize failed: %s", e.what());
        return AILA_ERR_RUNTIME;
    } catch (...) {
        AILA_LOG_ERROR("[C-API] aila_synthesize failed: unknown exception");
        return AILA_ERR_RUNTIME;
    }
}

// ============================================================
// Streaming TTS API
struct AilaTTSStream {
    std::thread worker;
    std::shared_ptr<std::atomic<int>> status_code{std::make_shared<std::atomic<int>>(AILA_OK)};
    std::shared_ptr<std::string> error_message{std::make_shared<std::string>()};
    std::mutex mutex;
    bool done = false;
};

AILA_API AilaTTSStream* aila_synthesize_stream(
    AilaEngine* engine,
    const char* text,
    const char* reference_audio_path,
    const char* speaker_name,
    const char* instruct_text,
    const char* language,
    const AilaGenConfig* config,
    AilaAudioCallback callback,
    void* user_data
) {
    return aila_synthesize_stream_ex(
        engine, text, reference_audio_path, speaker_name, instruct_text,
        language, config, nullptr, callback, user_data
    );
}

AILA_API AilaTTSStream* aila_synthesize_stream_ex(
    AilaEngine* engine,
    const char* text,
    const char* reference_audio_path,
    const char* speaker_name,
    const char* instruct_text,
    const char* language,
    const AilaGenConfig* config,
    const AilaTTSOptions* options,
    AilaAudioCallback callback,
    void* user_data
) {
    if (!engine || !text || !callback) return nullptr;
    std::string ref_text;
    VoiceCloneMode mode = VoiceCloneMode::Auto;
    uint64_t sampling_seed = 0;
    bool use_fixed_seed = false;
    int inference_timesteps = 10;
    float cfg_value = 2.0f;
    int max_patches = 0;
    if (!parse_tts_options(options, ref_text, mode, sampling_seed, use_fixed_seed,
                           inference_timesteps, cfg_value, max_patches)) {
        engine->engine.set_error(EngineErrorCode::InvalidArgument, "Invalid AilaTTSOptions");
        return nullptr;
    }
    auto* stream = new AilaTTSStream();

    GenerationConfig cpp_cfg = to_cpp_config(config);
    cpp_cfg.use_fixed_seed = use_fixed_seed;
    cpp_cfg.sampling_seed = sampling_seed;
    cpp_cfg.vox_inference_timesteps = inference_timesteps;
    cpp_cfg.vox_cfg_value = cfg_value;
    cpp_cfg.vox_max_patches = max_patches;

    stream->worker = engine->engine.synthesizeSpeechStream(
        std::string(text),
        reference_audio_path ? std::string(reference_audio_path) : std::string(),
        speaker_name ? std::string(speaker_name) : std::string(),
        instruct_text ? std::string(instruct_text) : std::string(),
        language ? std::string(language) : std::string(),
        cpp_cfg,
        [callback, user_data](const float* samples, int count) {
            callback(samples, count, user_data);
        }, 4, ref_text, mode,
        stream->status_code, stream->error_message);

    if (engine->engine.last_error_code() != EngineErrorCode::Ok) {
        delete stream;
        return nullptr;
    }

    return stream;
}

AILA_API int aila_stream_wait(AilaTTSStream* stream) {
    if (!stream) return AILA_ERR_INVALID_ARGUMENT;
    if (stream->worker.joinable()) {
        stream->worker.join();
        stream->done = true;
    }
    int code = stream->status_code ? stream->status_code->load() : AILA_OK;
    return code;
}

AILA_API void aila_stream_destroy(AilaTTSStream* stream) {
    if (!stream) return;
    if (stream->worker.joinable()) stream->worker.join();
    delete stream;
}

AILA_API int aila_extract_speaker_embedding(
    AilaEngine* engine,
    const char* audio_path,
    float** out_embedding,
    int* out_embedding_dim
) {
    if (!engine || !audio_path || !out_embedding || !out_embedding_dim) {
        return AILA_ERR_INVALID_ARGUMENT;
    }

    try {
        std::vector<float> embedding;
        bool ok = engine->engine.extractSpeakerEmbedding(audio_path, embedding);
        if (!ok) {
            return to_c_error_code(engine->engine.last_error_code());
        }

        float* c_arr = (float*)malloc(embedding.size() * sizeof(float));
        if (!c_arr) {
            return AILA_ERR_RUNTIME;
        }
        std::copy(embedding.begin(), embedding.end(), c_arr);

        *out_embedding = c_arr;
        *out_embedding_dim = static_cast<int>(embedding.size());

        return AILA_OK;
    } catch (const std::exception& e) {
        AILA_LOG_ERROR("[C-API] Extract speaker embedding failed: %s", e.what());
        return AILA_ERR_RUNTIME;
    } catch (...) {
        AILA_LOG_ERROR("[C-API] Extract speaker embedding failed: unknown exception");
        return AILA_ERR_RUNTIME;
    }
}

AILA_API int aila_align(
    AilaEngine* engine,
    const float* audio_samples, int num_samples, int sample_rate,
    const char* text, const char* language,
    AilaAlignedWord** out_words, int* out_count
) {
    if (out_words) *out_words = nullptr;
    if (out_count) *out_count = 0;

    if (!engine || !audio_samples || num_samples <= 0 || !text || !language) {
        return AILA_ERR_INVALID_ARGUMENT;
    }
    if (!out_words || !out_count) {
        return AILA_ERR_INVALID_ARGUMENT;
    }

    try {
        std::vector<float> samples(audio_samples, audio_samples + num_samples);
        auto result = engine->engine.align(samples, sample_rate,
                                           std::string(text),
                                           std::string(language));

        if (engine->engine.last_error_code() != EngineErrorCode::Ok) {
            return AILA_ERR_RUNTIME;
        }

        int count = static_cast<int>(result.size());
        if (count == 0) {
            *out_count = 0;
            *out_words = nullptr;
            return 0;
        }

        auto* words = static_cast<AilaAlignedWord*>(malloc(count * sizeof(AilaAlignedWord)));
        if (!words) {
            return AILA_ERR_RUNTIME;
        }
        memset(words, 0, count * sizeof(AilaAlignedWord));

        for (int i = 0; i < count; ++i) {
            char* txt = static_cast<char*>(malloc(result[i].text.size() + 1));
            if (txt) {
                memcpy(txt, result[i].text.c_str(), result[i].text.size() + 1);
            }
            words[i].text = txt;
            words[i].start_ms = result[i].start_ms;
            words[i].end_ms = result[i].end_ms;
        }

        *out_words = words;
        *out_count = count;
        return 0;
    } catch (const std::exception& e) {
        AILA_LOG_ERROR("[C-API] Align failed: %s", e.what());
        return AILA_ERR_RUNTIME;
    } catch (...) {
        AILA_LOG_ERROR("[C-API] Align failed: unknown exception");
        return AILA_ERR_RUNTIME;
    }
}

AILA_API void aila_free_aligned_words(AilaAlignedWord* words, int count) {
    if (words) {
        for (int i = 0; i < count; ++i) {
            free(const_cast<char*>(words[i].text));
        }
        free(words);
    }
}

AILA_API int aila_align_words(
    AilaEngine* engine,
    const float* audio_samples, int num_samples, int sample_rate,
    const char* const* words, int num_words,
    AilaAlignedWord** out_words, int* out_count
) {
    if (out_words) *out_words = nullptr;
    if (out_count) *out_count = 0;

    if (!engine || !audio_samples || num_samples <= 0 || !words || num_words <= 0) {
        return AILA_ERR_INVALID_ARGUMENT;
    }
    if (!out_words || !out_count) {
        return AILA_ERR_INVALID_ARGUMENT;
    }

    try {
        std::vector<float> samples(audio_samples, audio_samples + num_samples);
        std::vector<std::string> word_list;
        word_list.reserve(num_words);
        for (int i = 0; i < num_words; ++i) {
            word_list.emplace_back(words[i] ? words[i] : "");
        }

        auto result = engine->engine.align_words(samples, sample_rate, word_list);

        if (engine->engine.last_error_code() != EngineErrorCode::Ok) {
            return AILA_ERR_RUNTIME;
        }

        int count = static_cast<int>(result.size());
        if (count == 0) {
            *out_count = 0;
            *out_words = nullptr;
            return 0;
        }

        auto* out = static_cast<AilaAlignedWord*>(malloc(count * sizeof(AilaAlignedWord)));
        if (!out) return AILA_ERR_RUNTIME;
        memset(out, 0, count * sizeof(AilaAlignedWord));

        for (int i = 0; i < count; ++i) {
            char* txt = static_cast<char*>(malloc(result[i].text.size() + 1));
            if (txt) memcpy(txt, result[i].text.c_str(), result[i].text.size() + 1);
            out[i].text = txt;
            out[i].start_ms = result[i].start_ms;
            out[i].end_ms = result[i].end_ms;
        }

        *out_words = out;
        *out_count = count;
        return 0;
    } catch (const std::exception& e) {
        AILA_LOG_ERROR("[C-API] align_words failed: %s", e.what());
        return AILA_ERR_RUNTIME;
    } catch (...) {
        AILA_LOG_ERROR("[C-API] align_words failed: unknown exception");
        return AILA_ERR_RUNTIME;
    }
}
