#pragma once

#include "engine/Engine.hpp"
#include "engine/EngineImpl.hpp"

// Internal test-only helper exposing InferenceEngine::Impl to white-box tests
// (such as Qwen4ExpGenerationTestAccess) without leaking private backend
// members into the public include/engine/Engine.hpp header.
struct EngineTestAccess {
    static InferenceEngine::Impl& impl(InferenceEngine& engine) {
        return *engine.impl_;
    }

    static const InferenceEngine::Impl& impl(const InferenceEngine& engine) {
        return *engine.impl_;
    }
};
