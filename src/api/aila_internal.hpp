#pragma once

#include "aila_api.h"

#include <string>

// Internal worker-only hooks into AilaLib's in-process InferenceEngine without
// widening the public AilaShared C ABI export table.
int aila_internal_generate_messages_stream_v2(
    AilaEngine* engine,
    const char* messages_json,
    const AilaGenConfigV2* config,
    AilaTokenCallback callback,
    void* user_data);

void aila_internal_last_generation_stats(
    AilaEngine* engine,
    int* prompt_tokens,
    int* generated_tokens,
    std::string* finish_reason);
