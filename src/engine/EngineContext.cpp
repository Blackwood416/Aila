#include "engine/EngineImpl.hpp"

InferenceEngine::InferenceEngine()
    : impl_(std::make_unique<Impl>()) {}

InferenceEngine::~InferenceEngine() = default;
InferenceEngine::InferenceEngine(InferenceEngine&&) noexcept = default;
InferenceEngine& InferenceEngine::operator=(InferenceEngine&&) noexcept = default;

void InferenceEngine::set_system_prompt(const std::string& prompt) { impl_->system_prompt_ = prompt; }
const std::string& InferenceEngine::system_prompt() const { return impl_->system_prompt_; }
int InferenceEngine::context_length() const { return static_cast<int>(impl_->cached_ids_.size()); }
const ChatHistory& InferenceEngine::history() const { return impl_->history_; }

Qwen3Config& InferenceEngine::config() { return impl_->config_; }
const Qwen3Config& InferenceEngine::config() const { return impl_->config_; }
const ModelSpec& InferenceEngine::model_spec() const { return impl_->model_spec_; }
Tokenizer& InferenceEngine::tokenizer() { return impl_->tokenizer_; }
const Tokenizer& InferenceEngine::tokenizer() const { return impl_->tokenizer_; }
bool InferenceEngine::vision_enabled() const {
    const auto* vis = impl_->backend_ ? impl_->backend_->AsVisionCapability() : nullptr;
    return vis != nullptr && vis->VisionEnabled();
}
int InferenceEngine::tts_sample_rate() const {
    return impl_->model_spec_.family == ModelFamily::VoxCPM2 ? 48000 : 24000;
}
void InferenceEngine::clear_error() {
    impl_->last_error_code_ = EngineErrorCode::Ok;
    impl_->last_error_message_.clear();
}
bool InferenceEngine::reject_yolo_capability(const char* operation) {
    if (impl_->model_spec_.family != ModelFamily::Yolo26) return false;
    set_error(EngineErrorCode::ModelCapability,
              std::string(operation) + " is not supported by a YOLO26 detection model");
    return true;
}
void InferenceEngine::set_error(EngineErrorCode code, const std::string& message) {
    impl_->last_error_code_ = code;
    impl_->last_error_message_ = message;
}
EngineErrorCode InferenceEngine::last_error_code() const { return impl_->last_error_code_; }
const std::string& InferenceEngine::last_error_message() const { return impl_->last_error_message_; }
int InferenceEngine::last_generation_prompt_tokens() const { return impl_->last_generation_prompt_tokens_; }
int InferenceEngine::last_generation_generated_tokens() const { return impl_->last_generation_generated_tokens_; }
const std::string& InferenceEngine::last_generation_finish_reason() const { return impl_->last_generation_finish_reason_; }
double InferenceEngine::last_transcribe_duration_s() const { return impl_->last_transcribe_duration_s_; }
double InferenceEngine::last_transcribe_latency_ms() const { return impl_->last_transcribe_latency_ms_; }
int InferenceEngine::last_transcribe_tokens() const { return impl_->last_transcribe_tokens_; }
const std::string& InferenceEngine::model_dir() const { return impl_->model_dir_; }
void InferenceEngine::setRefCacheDir(const std::string& dir) { impl_->ref_cache_dir_ = dir; }
const std::string& InferenceEngine::refCacheDir() const { return impl_->ref_cache_dir_; }
void InferenceEngine::clearRefCache() { impl_->ref_cache_.clear(); }

void InferenceEngine::reset_context() {
        impl_->history_.clear();
        impl_->mm_history_.clear();
        impl_->chat_session_.clear();
        impl_->cached_ids_.clear();
        impl_->benchmark_seed_ready_ = false;
        if (impl_->backend_) {
            impl_->backend_->reset();
            if (auto* spec = impl_->backend_->AsSpeculativeCapability()) {
                spec->LegacyResetState();
            }
        }
        AILA_LOG_INFO("[Context] Conversation reset");
    }

int InferenceEngine::max_context_length() const { return impl_->backend_ ? impl_->backend_->max_seq_len() : 0; }

size_t InferenceEngine::active_history_message_count() const {
        if (impl_->chat_session_.message_count_without_system() > 0) {
            return impl_->chat_session_.message_count_without_system();
        }
        if (!impl_->mm_history_.empty()) {
            size_t count = 0;
            for (const auto& msg : impl_->mm_history_) {
                if (msg.role != "system") ++count;
            }
            return count;
        }
        return impl_->history_.size();
    }

size_t InferenceEngine::active_history_turn_count() const {
        size_t count = 0;
        if (impl_->chat_session_.turn_count() > 0) {
            return impl_->chat_session_.turn_count();
        }
        if (!impl_->mm_history_.empty()) {
            for (const auto& msg : impl_->mm_history_) {
                if (msg.role == "user") ++count;
            }
            return count;
        }
        for (const auto& msg : impl_->history_.messages()) {
            if (msg.role == "user") ++count;
        }
        return count;
    }

int InferenceEngine::conversation_context_length() const {
        auto render_chat_request_len = [&](const aila::chat::ChatRequest& request) -> int {
            aila::chat::ChatFormatTextResult rendered;
            std::string error;
            if (!impl_->chat_formatter_.render_text(make_chat_format_input(request), false, rendered, &error)) {
                return -1;
            }
            return static_cast<int>(impl_->tokenizer_.encode(rendered.text).size());
        };

        if (impl_->chat_session_.message_count_without_system() > 0) {
            aila::chat::ChatRequest request = impl_->chat_session_.to_request_without_reasoning();
            int len = render_chat_request_len(request);
            if (len >= 0) {
                return len;
            }
            return context_length();
        }
        if (!impl_->mm_history_.empty()) {
            aila::chat::ChatRequest request =
                make_chat_request_from_legacy(impl_->mm_history_, GenerationConfig{});
            int len = render_chat_request_len(request);
            if (len >= 0) {
                return len;
            }
            return context_length();
        }
        if (!impl_->history_.empty()) {
            return static_cast<int>(
                impl_->tokenizer_.apply_chat_template(impl_->system_prompt_, impl_->history_).size());
        }
        return 0;
    }
