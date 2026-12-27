#pragma once

#include "engine/Engine.hpp"

#include "core/Context.hpp"
#include "models/IModelBackend.hpp"
#include "models/Qwen3Backend.hpp"
#include "models/Qwen35HybridBackend.hpp"
#include "models/DiffusionGemmaBnb4Backend.hpp"
#include "models/MuseGlimmerBackend.hpp"
#include "models/MistralLarge5Backend.hpp"
#include "models/Qwen4ExpBnb4Backend.hpp"
#include "models/Qwen4ExpMtpRuntime.hpp"
#include "models/DFlash2Runtime.hpp"
#include "generation/DiffusionGemmaGenerator.hpp"
#include "models/Qwen3ASRBackend.hpp"
#include "models/Qwen3TTSBackend.hpp"
#include "models/Qwen3ForceAlignerBackend.hpp"
#include "models/VoxCPM2Engine.hpp"
#include "vision/IVisionEncoder.hpp"
#include "vision/Qwen35VisionEncoder.hpp"
#include "vision/Gemma4VisionEncoder.hpp"
#include "vision/Yolo26Detector.hpp"
#include "audio/Qwen3ASRAudioEncoder.hpp"
#include "audio/AudioPreprocessor.hpp"
#include "audio/SpeakerEncoder.hpp"
#include "audio/MimiEncoder.hpp"
#include "utils/ForceAlignerPostProcess.hpp"
#include "audio/GpuSpeakerEncoder.hpp"
#include "lora/LoraLoader.hpp"
#include "lora/LoraConfig.hpp"
#include "utils/Tokenizer.hpp"
#include "utils/ModelConfig.hpp"
#include "utils/ModelSpec.hpp"
#include "utils/SafeTensors.hpp"
#include "chat/AssistantOutputParser.hpp"
#include "chat/ChatFormatter.hpp"
#include "chat/ChatJson.hpp"
#include "chat/ChatSessionState.hpp"
#include "chat/ChatStreamJson.hpp"
#include "chat/StructuredStreamParser.hpp"
#include "chat/ThinkingBudgetController.hpp"
#include "chat/ToolPolicy.hpp"
#include "base/Profiling.hpp"
#include "base/EnvUtils.hpp"
#include "utils/JsonParser.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <memory>
#include <random>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

struct InferenceEngine::Impl {
    // In-memory speaker embedding cache (keyed by audio file path).
    std::unordered_map<std::string, std::vector<float>> ref_cache_;
    // In-memory reference codes cache (keyed by audio file path).
    std::unordered_map<std::string, InferenceEngine::CachedRefCodes> ref_codes_cache_;
    // Optional persistent cache directory for speaker embeddings.
    std::string ref_cache_dir_;

    std::string model_dir_;
    std::string lora_dir_;
    std::string system_prompt_ = "You are a helpful assistant.";
    Qwen3Config config_;
    ModelSpec model_spec_;
    std::unique_ptr<Context> ctx_;
    std::unique_ptr<ModelWeights> weights_;
    std::unique_ptr<IModelBackend> backend_;
    std::unique_ptr<voxcpm2::Engine> voxcpm2_engine_;
    std::unique_ptr<Qwen4ExpMtpRuntime> mtp_;
    std::unique_ptr<Qwen4ExpMtpRuntime::State> mtp_state_;
    std::unique_ptr<aila::DFlash2Runtime> dflash2_;
    std::unique_ptr<aila::DFlash2DraftModel::State> dflash2_state_;
    bool dflash2_fallback_logged_ = false;
    Tensor token_input_staging_;
    std::unique_ptr<aila::vision::Yolo26Detector> detector_;
    std::unique_ptr<aila::vision::IVisionEncoder> vision_encoder_;
    std::unique_ptr<aila::audio::Qwen3ASRAudioEncoder> audio_encoder_;
    std::unique_ptr<aila::audio::MimiEncoder> mimi_encoder_;
    aila::chat::ChatFormatter chat_formatter_;
    Tokenizer tokenizer_;
    bool vision_backend_enabled_ = false;

    // Multi-turn conversation state
    ChatHistory history_;
    std::vector<Message> mm_history_;
    aila::chat::ChatSessionState chat_session_;
    // Exact token IDs currently stored in the KV cache.
    // This is the ground truth for incremental prefill.
    std::vector<int> cached_ids_;

    // Benchmark decode seed (token after prefill argmax)
    int benchmark_seed_token_ = -1;
    bool benchmark_seed_ready_ = false;
    EngineErrorCode last_error_code_ = EngineErrorCode::Ok;
    std::string last_error_message_;
    std::string last_generation_finish_reason_ = "stop";
    int last_generation_prompt_tokens_ = 0;
    int last_generation_generated_tokens_ = 0;
    std::string last_generation_template_name_;
    bool last_generation_forced_think_close_ = false;
    bool last_generation_think_close_truncated_ = false;
    bool generation_abort_requested_ = false;
    double last_transcribe_duration_s_ = 0.0;
    double last_transcribe_latency_ms_ = 0.0;
    int last_transcribe_tokens_ = 0;
};
