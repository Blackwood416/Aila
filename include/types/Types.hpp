
#pragma once
#include <cstdint>
#include <string>
#include <vector>
#include <functional>
#include <array>
#include <unordered_map>

// ============================================================
// RoPE / MRoPE configuration
// ============================================================
struct RopeSpec {
    float rope_theta = 1000000.0f;
    float partial_rotary_factor = 1.0f;
    bool mrope_interleaved = false;
    std::array<int, 3> mrope_section = {0, 0, 0};
};

// ============================================================
// Qwen3-0.6B Model Configuration
// ============================================================
enum class Qwen3TTSModelType {
    Base,
    CustomVoice,
    VoiceDesign
};

struct Qwen3Config {
    int hidden_size           = 1024;
    int num_attention_heads   = 16;     // Q heads
    int num_key_value_heads   = 8;      // KV heads (GQA, 2:1)
    int head_dim              = 128;
    int num_hidden_layers     = 28;
    int intermediate_size     = 3072;   // FFN
    int vocab_size            = 151936;
    int max_position_embeddings = 40960;
    float rope_theta          = 1000000.0f;
    float rms_norm_eps        = 1e-6f;
    bool tie_word_embeddings  = true;

    int bos_token_id = 151643;
    int eos_token_id = 151645;
    int im_start_id  = 151644;
    int im_end_id    = 151645;

    RopeSpec rope{};

    // TTS extensions
    int num_code_groups = 16;
    int text_hidden_size = 2048;

    // TTS model type (from top-level config.json)
    // Defaults to Base for backward compatibility with existing models
    Qwen3TTSModelType tts_model_type = Qwen3TTSModelType::Base;

    // CustomVoice / VoiceDesign speaker identity map
    // Keys: speaker name (e.g. "vivian"), Values: codec token id (e.g. 3065)
    std::unordered_map<std::string, int> spk_id;
    // Keys: speaker name, Values: dialect name (e.g. "sichuan_dialect")
    std::unordered_map<std::string, std::string> spk_is_dialect;
    // Keys: language name (e.g. "chinese"), Values: codec language token id
    std::unordered_map<std::string, int> codec_language_id;

    // Codec special token IDs (from talker_config, used in prefill)
    int codec_eos_token_id = 2150;
    int codec_think_id = 4202;
    int codec_nothink_id = 4203;
    int codec_think_bos_id = 4204;
    int codec_think_eos_id = 4205;
    int codec_pad_id = 4196;
    int codec_bos_id = 4197;

    // Text special token IDs (from top-level config, used for ChatML formatting)
    int tts_pad_token_id = 151671;
    int tts_bos_token_id = 151672;
    int tts_eos_token_id = 151673;

    int num_heads_per_kv_group() const { return num_attention_heads / num_key_value_heads; }
};

// ============================================================
// TTS Voice Cloning types (Issue #5)
// ============================================================
enum class VoiceCloneMode {
    Auto = 0,
    Icl = 1,
    XVectorOnly = 2,
};

struct TTSReferenceCodes {
    std::vector<int32_t> codes; // frame-major [frames, 16]
    int frames = 0;
    int codebooks = 16;
};

struct VoiceClonePrompt {
    VoiceCloneMode mode = VoiceCloneMode::Auto;
    std::vector<float> speaker_embedding;
    TTSReferenceCodes reference_codes;
    std::vector<int> reference_text_tokens;
    std::string reference_text;
    // Internal content-addressed key for the backend's bounded device cache.
    // Includes audio bytes, reference transcript, clone mode, and a recipe
    // version; never derived from a temporary path or mtime.
    std::string voice_cache_key;

    bool is_icl() const {
        if (mode == VoiceCloneMode::Icl) return true;
        if (mode == VoiceCloneMode::XVectorOnly) return false;
        // Auto: enabled when both reference codes and reference text tokens are provided
        return reference_codes.frames > 0 && !reference_text_tokens.empty();
    }
};

// ============================================================
// Generic chat/message types (OpenAI-style content parts)
// ============================================================
enum class ContentType {
    Text,
    Image,
    Video,
    Audio
};

struct ContentPart {
    ContentType type = ContentType::Text;
    std::string text;
    std::string uri;
    std::vector<uint8_t> binary_data;
    std::string media_format;
};

struct Message {
    std::string role;  // "system" | "user" | "assistant" | "tool"
    std::vector<ContentPart> content;
};

enum class ModelFamily {
    Qwen3Dense,
    Qwen35Hybrid,
    Qwen4Exp,
    Qwen3ASR,
    Qwen3TTS,
    Qwen3ForceAligner,  // NEW
    Yolo26,
    DiffusionGemma,
    MuseGlimmer,
    MistralLarge5,
    Dory2,
    VoxCPM2,
    Unknown
};

enum class PixelFormat {
    RGB8 = 0,
    BGR8 = 1,
    RGBA8 = 2,
    BGRA8 = 3,
};

struct ImageView {
    const uint8_t* data = nullptr;
    size_t size_bytes = 0;
    int width = 0;
    int height = 0;
    int row_stride = 0;
    PixelFormat format = PixelFormat::RGB8;
};

struct DetectionConfig {
    float confidence_threshold = 0.25f;
    int max_detections = 300;
};

struct Detection {
    float x1 = 0.0f;
    float y1 = 0.0f;
    float x2 = 0.0f;
    float y2 = 0.0f;
    float confidence = 0.0f;
    int class_id = -1;
    std::string class_name;
};

struct Yolo26Config {
    int format_version = 1;
    std::string task;
    std::string scale;
    int input_width = 640;
    int input_height = 640;
    int num_classes = 80;
    int reg_max = 1;
    bool end2end = true;
    std::string dtype = "float16";
    std::array<int, 3> strides = {8, 16, 32};
    std::vector<std::string> class_names;
    std::string topology_sha256;
};

struct Qwen35TextConfig {
    int hidden_size = 1024;
    int num_attention_heads = 8;
    int num_key_value_heads = 2;
    int head_dim = 256;
    int num_hidden_layers = 24;
    int intermediate_size = 3584;
    int vocab_size = 248320;
    int max_position_embeddings = 262144;
    float rms_norm_eps = 1e-6f;
    bool tie_word_embeddings = true;
    bool attn_output_gate = true;

    int linear_num_key_heads = 16;
    int linear_num_value_heads = 16;
    int linear_key_head_dim = 128;
    int linear_value_head_dim = 128;
    int linear_conv_kernel_dim = 4;

    int eos_token_id = 248044;
    RopeSpec rope{};
    std::vector<std::string> layer_types;
};

inline bool is_exact_qwen35_hybrid_0p8b_spec(const Qwen35TextConfig& cfg) {
    return cfg.hidden_size == 1024 &&
           cfg.num_attention_heads == 8 &&
           cfg.num_key_value_heads == 2 &&
           cfg.head_dim == 256 &&
           cfg.num_hidden_layers == 24 &&
           cfg.intermediate_size == 3584 &&
           cfg.linear_num_key_heads == 16 &&
           cfg.linear_num_value_heads == 16 &&
           cfg.linear_key_head_dim == 128 &&
           cfg.linear_value_head_dim == 128 &&
           cfg.linear_conv_kernel_dim == 4;
}

inline bool is_exact_qwen35_hybrid_4b_spec(const Qwen35TextConfig& cfg) {
    return cfg.hidden_size == 2560 &&
           cfg.num_attention_heads == 16 &&
           cfg.num_key_value_heads == 4 &&
           cfg.head_dim == 256 &&
           cfg.num_hidden_layers == 32 &&
           cfg.intermediate_size == 9216 &&
           cfg.linear_num_key_heads == 16 &&
           cfg.linear_num_value_heads == 32 &&
           cfg.linear_key_head_dim == 128 &&
           cfg.linear_value_head_dim == 128 &&
           cfg.linear_conv_kernel_dim == 4;
}

inline bool is_exact_qwen35_hybrid_9b_spec(const Qwen35TextConfig& cfg) {
    return cfg.hidden_size == 4096 &&
           cfg.num_attention_heads == 16 &&
           cfg.num_key_value_heads == 4 &&
           cfg.head_dim == 256 &&
           cfg.num_hidden_layers == 32 &&
           cfg.intermediate_size == 12288 &&
           cfg.linear_num_key_heads == 16 &&
           cfg.linear_num_value_heads == 32 &&
           cfg.linear_key_head_dim == 128 &&
           cfg.linear_value_head_dim == 128 &&
           cfg.linear_conv_kernel_dim == 4;
}

inline bool is_exact_qwen35_hybrid_27b_spec(const Qwen35TextConfig& cfg) {
    return cfg.hidden_size == 5120 &&
           cfg.num_attention_heads == 24 &&
           cfg.num_key_value_heads == 4 &&
           cfg.head_dim == 256 &&
           cfg.num_hidden_layers == 64 &&
           cfg.intermediate_size == 17408 &&
           cfg.linear_num_key_heads == 16 &&
           cfg.linear_num_value_heads == 48 &&
           cfg.linear_key_head_dim == 128 &&
           cfg.linear_value_head_dim == 128 &&
           cfg.linear_conv_kernel_dim == 4;
}

inline bool is_supported_qwen35_hybrid_text_spec(const Qwen35TextConfig& cfg) {
    return is_exact_qwen35_hybrid_0p8b_spec(cfg) ||
           is_exact_qwen35_hybrid_4b_spec(cfg) ||
           is_exact_qwen35_hybrid_9b_spec(cfg) ||
           is_exact_qwen35_hybrid_27b_spec(cfg);
}

// ============================================================
// Qwen4Exp (Qwen3.8-Flash-Next) Model Configuration
// ============================================================
struct Qwen4ExpTextConfig {
    int hidden_size = 2560;
    int num_attention_heads = 24;
    int num_key_value_heads = 2;
    int head_dim = 256;
    int num_hidden_layers = 48;
    int intermediate_size = 0;
    int vocab_size = 248320;
    int max_position_embeddings = 262144;
    float rms_norm_eps = 1e-6f;
    bool tie_word_embeddings = false;
    int bos_token_id = 248044;
    int eos_token_id = 248044;

    int full_attention_interval = 4;
    std::vector<std::string> layer_types;

    // GatedDeltaNet
    int linear_num_key_heads = 16;
    int linear_num_value_heads = 48;
    int linear_key_head_dim = 128;
    int linear_value_head_dim = 128;
    int linear_conv_kernel_dim = 4;

    // MoE
    int moe_intermediate_size = 640;
    int shared_expert_intermediate_size = 640;
    int num_experts = 512;
    int num_experts_per_tok = 10;
    bool norm_topk_prob = true;
    float router_aux_loss_coef = 0.001f;
    bool output_router_logits = false;
    std::string output_gate_type = "sigmoid";

    // Hyper-Connection
    int hc_count = 4;
    int hc_lowrank = 320;

    // PLE (Pattern-based Layer Embedding)
    std::vector<int> ple_layer_ids = {2};
    int ple_embed_dim = 2560;
    int ple_conv_kernel_size = 4;
    int ngram_size = 3;
    int heads_per_ngram = 8;
    int64_t ngram_vocab_size_base = 20000000;
    int make_ngram_vocab_size_divisible_by = 128;
    int split_ngram_parts = 128;

    // QSA Indexer
    int indexer_n_heads = 4;
    int indexer_kv_heads = 1;
    int indexer_head_dim = 128;
    int indexer_budget = 2048;
    int indexer_compress_ratio = 4;

    RopeSpec rope{};
};

inline bool is_exact_qwen4exp_text_spec(const Qwen4ExpTextConfig& cfg) {
    const bool is_80b =
        cfg.hidden_size == 2560 &&
        cfg.num_attention_heads == 24 &&
        cfg.num_key_value_heads == 2 &&
        cfg.head_dim == 256 &&
        cfg.num_hidden_layers == 48 &&
        cfg.hc_count == 4 &&
        cfg.hc_lowrank == 320 &&
        cfg.num_experts == 512 &&
        cfg.num_experts_per_tok == 10;
    const bool is_35b =
        cfg.hidden_size == 2048 &&
        cfg.num_attention_heads == 16 &&
        cfg.num_key_value_heads == 2 &&
        cfg.head_dim == 256 &&
        cfg.num_hidden_layers == 40 &&
        cfg.hc_count == 4 &&
        cfg.hc_lowrank == 256 &&
        cfg.num_experts == 256 &&
        cfg.num_experts_per_tok == 8;
    return is_80b || is_35b;
}

inline bool is_supported_qwen35_hybrid_0p8b_spec(const Qwen35TextConfig& cfg) {
    return is_exact_qwen35_hybrid_0p8b_spec(cfg);
}

// ============================================================
// DiffusionGemma (Gemma4 backbone + block diffusion)
// ============================================================
struct DiffusionGemmaRopeParams {
    std::string rope_type = "default";
    float rope_theta = 10000.0f;
    float partial_rotary_factor = 1.0f;
};

struct DiffusionGemmaTextConfig {
    int hidden_size = 2816;
    int num_attention_heads = 16;
    int num_key_value_heads = 8;
    int head_dim = 256;
    int global_head_dim = 512;
    int num_global_key_value_heads = 2;
    int num_hidden_layers = 30;
    int intermediate_size = 2112;
    int moe_intermediate_size = 704;
    int num_experts = 128;
    int top_k_experts = 8;
    int vocab_size = 262144;
    int max_position_embeddings = 262144;
    int sliding_window = 1024;
    float rms_norm_eps = 1e-6f;
    float final_logit_softcapping = 30.0f;
    bool tie_word_embeddings = true;
    bool attention_k_eq_v = true;
    int bos_token_id = 2;
    int eos_token_id = 1;
    std::vector<std::string> layer_types;
    DiffusionGemmaRopeParams rope_full;     // full_attention layers
    DiffusionGemmaRopeParams rope_sliding;  // sliding_attention layers

    bool is_sliding_layer(int layer_idx) const {
        if (layer_idx < 0 || static_cast<size_t>(layer_idx) >= layer_types.size()) {
            return true;
        }
        return layer_types[static_cast<size_t>(layer_idx)] == "sliding_attention";
    }
    int head_dim_for_layer(int layer_idx) const {
        return is_sliding_layer(layer_idx) ? head_dim : global_head_dim;
    }
    int kv_heads_for_layer(int layer_idx) const {
        return is_sliding_layer(layer_idx) ? num_key_value_heads : num_global_key_value_heads;
    }
};

struct DiffusionGemmaVisionConfig {
    bool enabled = false;
    int hidden_size = 1152;
    int intermediate_size = 4304;
    int num_attention_heads = 16;
    int num_key_value_heads = 16;
    int head_dim = 72;
    int num_hidden_layers = 27;
    int patch_size = 16;
    int pooling_kernel_size = 3;
    int position_embedding_size = 10240;
    float rms_norm_eps = 1e-6f;
};

struct DiffusionGemmaConfig {
    DiffusionGemmaTextConfig text{};
    DiffusionGemmaVisionConfig vision{};

    int canvas_length = 256;
    int image_token_id = -1;
    int boi_token_id = -1;
    int eoi_token_id = -1;

    // Diffusion generation defaults (generation_config.json)
    int max_denoising_steps = 48;
    float t_min = 0.4f;
    float t_max = 0.8f;
    float entropy_bound = 0.1f;
    float confidence_threshold = 0.005f;
    int stability_threshold = 1;
    int pad_token_id = 0;
    int default_max_new_tokens = 256;
    std::vector<int> eos_token_ids{1, 106, 50};
};

struct VisionConfig {
    bool enabled = false;
    int image_token_id = -1;
    int video_token_id = -1;
    int vision_start_token_id = -1;
    int vision_end_token_id = -1;

    int depth = 0;
    int hidden_size = 0;
    int out_hidden_size = 0;
    int intermediate_size = 0;
    int num_heads = 0;
    int patch_size = 0;
    int temporal_patch_size = 0;
    int spatial_merge_size = 0;
};

struct TensorQuantOverride {
    int bits = 0;
    int group_size = 0;
    std::string mode;
};

struct QuantizationConfig {
    std::string quant_method;
    bool load_in_4bit = false;
    bool load_in_8bit = false;
    std::string bnb_4bit_quant_type;
    std::string bnb_4bit_compute_dtype;
    std::string bnb_4bit_quant_storage;
    bool bnb_4bit_use_double_quant = false;
    int bits = 0;
    int group_size = 0;
    std::string mode;
    // Optional per-tensor MLX affine overrides (oQ mixed-precision checkpoints).
    std::vector<std::pair<std::string, TensorQuantOverride>> tensor_overrides;

    bool has_mixed_affine_overrides() const { return !tensor_overrides.empty(); }

    bool resolve_tensor_affine(const std::string& name, int* bits_out, int* group_size_out) const {
        std::string key = name;
        constexpr const char* kWeightSuffix = ".weight";
        if (key.size() > 7 && key.compare(key.size() - 7, 7, kWeightSuffix) == 0) {
            key.resize(key.size() - 7);
        }
        for (const auto& entry : tensor_overrides) {
            if (entry.first == key) {
                if (bits_out) *bits_out = entry.second.bits;
                if (group_size_out) *group_size_out = entry.second.group_size;
                return true;
            }
        }
        if (bits > 0 && group_size > 0) {
            if (bits_out) *bits_out = bits;
            if (group_size_out) *group_size_out = group_size;
            return true;
        }
        return false;
    }

    bool enabled() const {
        return !quant_method.empty() || load_in_4bit || load_in_8bit || bits > 0;
    }

    bool is_bitsandbytes_4bit() const {
        return quant_method == "bitsandbytes" && load_in_4bit;
    }

    bool is_mlx_affine() const {
        return quant_method == "mlx_affine" &&
               mode == "affine" &&
               (bits == 2 || bits == 3 || bits == 4 || bits == 5 || bits == 6 || bits == 8) &&
               group_size > 0;
    }

    bool is_mlx_4bit() const {
        return is_mlx_affine() && bits == 4;
    }

    bool is_mlx_8bit() const {
        return is_mlx_affine() && bits == 8;
    }

    bool is_mlx_mxfp4() const {
        return (quant_method == "mlx_mxfp4" || mode == "mxfp4") && bits == 4 && group_size == 32;
    }

    // compressed-tensors W4A16 pack-quantized INT4, symmetric group_size=128
    // (used by Qwen4-35B-A3B-AWQ-W4A16 for routed experts only).
    bool is_ct_pack_int4() const {
        return quant_method == "compressed_tensors_pack_int4" &&
               mode == "pack-quantized" && bits == 4 && group_size == 128;
    }
};

struct AudioEncoderConfig {
    int d_model = 896;
    int encoder_attention_heads = 14;
    int encoder_ffn_dim = 3584;
    int encoder_layers = 18;
    int output_dim = 1024;
    int num_mel_bins = 128;
    int downsample_hidden_size = 480;
    int n_window = 50;
    int n_window_infer = 800;
    int conv_chunksize = 500;
    int max_source_positions = 1500;
    int head_dim = 64;  // d_model / encoder_attention_heads
};

struct MuseGlimmerTextConfig {
    int hidden_size = 6656;
    int intermediate_size = 19968;
    int num_hidden_layers = 52;
    int num_attention_heads = 32;
    int num_key_value_heads = 2;
    int head_dim = 128;
    int vocab_size = 202048;
    int max_position_embeddings = 1048576;
    int sliding_window = 2048;
    float rms_norm_eps = 1e-5f;
    float post_norm_eps = 1e-8f;
    float qk_scale_factor = 3.87f; // already folded by 1/sqrt(head_dim)
    float rope_theta = 500000.0f;
    float output_multiplier = 1.0f;
    float final_logit_softcapping = 20.0f;
    bool tie_word_embeddings = false;
    int bos_token_id = 200000;
    std::vector<int> eos_token_ids;
    std::vector<std::string> layer_types;   // "sliding_attention" | "full_attention"
    std::vector<float> layer_rope_theta;    // 0.0f => NoPE

    bool is_sliding_layer(int layer_idx) const {
        if (layer_idx >= 0 && static_cast<size_t>(layer_idx) < layer_types.size()) {
            return layer_types[static_cast<size_t>(layer_idx)] == "sliding_attention";
        }
        return (layer_idx % 4) != 3;
    }

    float rope_theta_for_layer(int layer_idx) const {
        if (layer_idx >= 0 && static_cast<size_t>(layer_idx) < layer_rope_theta.size()) {
            return layer_rope_theta[static_cast<size_t>(layer_idx)];
        }
        return is_sliding_layer(layer_idx) ? rope_theta : 0.0f;
    }
};

struct MistralLarge5BlockSpec {
    int block_idx = 0;
    std::string mixer_type; // "linear_attention" | "full_attention"
    std::string ffn_type;   // "none" | "dense" | "moe"
    bool has_indexer = false;
};

struct MistralLarge5TextConfig {
    int hidden_size = 3072;
    int intermediate_size = 12288;
    int head_dim = 256;
    int num_hidden_layers = 40;
    int num_attention_heads = 16;
    int num_key_value_heads = 1;
    float rms_norm_eps = 1e-5f;
    int vocab_size = 262144;
    bool tie_word_embeddings = false;
    int max_position_embeddings = 1048576;
    std::string hybrid_layer_pattern;
    float activation_tanh_clamp_scale = 16.0f;
    bool unemb_logits_in_fp32 = true;
    int num_residual_streams = 3;
    float wide_residual_max_forget = 0.1f;

    // GDP linear attention
    int linear_num_key_heads = 24;
    int linear_num_value_heads = 24;
    int linear_key_head_dim = 128;
    int linear_value_head_dim = 64;
    int linear_conv_kernel_dim = 4;
    int linear_num_householder = 3;
    bool has_linear_decay_lower_bound = false;
    float linear_decay_lower_bound = -20.0f;

    // DSA sparse MQA + indexer
    int index_topk = 2048;
    int index_n_heads = 4;
    int index_head_dim = 128;
    float indexer_norm_eps = 1e-6f;

    // Shortcut Latent MoE
    int n_routed_experts = 512;
    int n_shared_experts = 1;
    int num_experts_per_tok = 10;
    float routed_scaling_factor = 3.16f;
    int moe_intermediate_size = 4096;
    int moe_latent_size = 768;
    std::string router_bias_space = "score"; // "score" | "logit"
    bool norm_topk_prob = true;

    int bos_token_id = 1;
    int eos_token_id = 2;

    std::vector<MistralLarge5BlockSpec> blocks;
};

struct Dory2TextConfig {
    int hidden_size = 3072;
    int intermediate_size = 12288;
    int head_dim = 128;
    int num_hidden_layers = 52;
    int num_attention_heads = 24;
    int num_key_value_heads = 8;
    float rms_norm_eps = 1e-5f;
    int vocab_size = 131072;
    bool tie_word_embeddings = false;
    int max_position_embeddings = 262144;

    // Gated DeltaProduct (linear attention) geometry.
    int linear_num_value_heads = 96;
    int linear_value_head_dim = 32;
    int linear_num_key_heads = 8;
    int linear_key_head_dim = 64;
    int linear_conv_kernel_dim = 4;
    int linear_num_householder = 3;

    // Looped (recurrent block) structure.
    int n_input_layers = 14;
    int n_recurrent_layers = 24;
    int n_output_layers = 14;
    int n_recurrent_loops = 4;
    int loop_conditioning_hidden_size = 256;
    int loop_conditioning_max_loops = 4;
    int loop_adapter_rank = 256;
    bool loop_input_mixing = true;
    std::string recurrent_kv_cache_mode = "per_loop";  // "per_loop" | "last_loop"
    std::string layer_pattern;  // 'M' GDP, '*' attention, '-' MLP (physical layers)

    int bos_token_id = 1;
    int eos_token_id = 11;
};

struct ModelSpec {
    ModelFamily family = ModelFamily::Qwen3Dense;
    std::string model_type;

    // Legacy/dense path
    Qwen3Config qwen3{};
    Qwen3Config code_predictor{};

    // Qwen3.5 path
    Qwen35TextConfig qwen35_text{};
    Qwen4ExpTextConfig qwen4exp_text{};
    VisionConfig vision{};

    // DiffusionGemma path
    DiffusionGemmaConfig diffusion_gemma{};

    // MuseGlimmer path (text-only)
    MuseGlimmerTextConfig muse_glimmer{};

    // MistralLarge5 / NemoChonk path (text-only)
    MistralLarge5TextConfig mistral_large5{};

    // Dory 2.0 path (text-only, looped)
    Dory2TextConfig dory2{};

    // Qwen3-ASR path
    AudioEncoderConfig audio{};
    int audio_token_id = -1;
    int audio_start_token_id = -1;
    int audio_end_token_id = -1;

    // Qwen3-ForceAligner path
    int classify_num = 0;           // classification head dimension (5000)
    int timestamp_token_id = -1;    // token ID for timestamp markers (151705)
    int timestamp_segment_time = 0; // ms per timestamp unit (80)

    // Model-level quantization metadata
    QuantizationConfig quantization{};

    // YOLO26 detection path
    Yolo26Config yolo26{};

    bool has_vision() const { return vision.enabled; }
    bool has_audio() const { return audio.d_model > 0; }
    bool is_quantized() const { return quantization.enabled(); }
    bool is_bitsandbytes_4bit() const { return quantization.is_bitsandbytes_4bit(); }
    bool is_mlx_affine() const { return quantization.is_mlx_affine(); }
    bool is_mixed_mlx_affine() const {
        return quantization.is_mlx_affine() && quantization.has_mixed_affine_overrides();
    }
    bool is_mlx_mxfp4() const { return quantization.is_mlx_mxfp4(); }
    bool is_ct_pack_int4() const { return quantization.is_ct_pack_int4(); }
};

enum class EngineErrorCode {
    Ok = 0,
    InvalidArgument = 1,
    TemplateError = 2,
    JsonParseError = 3,
    VisionNotEnabled = 4,
    ContextOverflow = 5,
    RuntimeError = 6,
    ModelCapability = 7,
};

// ============================================================
// Generation Parameters
// ============================================================
enum class SnapshotPolicy { None, ReusablePrefix };

struct ForwardOptions {
    SnapshotPolicy snapshot_policy = SnapshotPolicy::ReusablePrefix;
    bool need_logits = true;
    bool capture_snapshot = false; // Force a checkpoint at an explicit prefix boundary.
    int checkpoint_after = 0; // Tokens within this forward; zero disables the interior checkpoint.
    int prefill_remaining = -1; // Known prompt tokens after this slice; -1 for decode/unspecified.
    bool defer_decode_trim = false; // Caller will invoke TrimDecodeRuntimeBuffers after reading scratch buffers.
    bool decode_verification = false; // Explicit multi-token decode, not a new prompt slice.
    // Borrowed through Forward only. Pure input preparation may copy one known
    // future prompt chunk without advancing any session state.
    const int* next_prefill_tokens = nullptr;
    int next_prefill_count = 0;
    // Borrowed through Forward only. Set when the caller already holds the
    // input ids on the host, so a backend that gathers embedding rows from a
    // host mmap never has to read them back from the device.
    const int* host_token_ids = nullptr;
    // In Pipeline Parallelism L0 greedy decode, tail stage already publishes
    // host argmax IDs via last_l0_argmax_; callers that consume L0 argmax
    // directly can skip copying 496 KB..2 MB of tail logits back to Stage 0.
    bool skip_logits_d2d_if_l0_argmax = false;
    // When speculative decoding (MTP / DFlash2) runs on the PP tail stage,
    // keep verification logits on the tail GPU and skip copying them back to Stage 0.
    bool keep_logits_on_tail_stage = false;
};

struct GenerationConfig {
    int max_new_tokens      = 512;
    float temperature       = 0.6f;
    int top_k               = 20;
    float top_p             = 0.95f;
    bool do_sample          = true;
    uint64_t sampling_seed  = 42;   // used when use_fixed_seed=true
    bool use_fixed_seed     = false;
    int decode_chunk_size   = 12;   // greedy + non-streaming: tokens per host sync chunk
    int stream_chunk_size   = 4;    // greedy + streaming: tokens per flush chunk
    int thinking_budget_tokens = -1; // -1=disabled, 0=no-think, >0=max tokens inside <think>
    SnapshotPolicy snapshot_policy = SnapshotPolicy::ReusablePrefix;

    // Penalty parameters
    float repetition_penalty = 1.0f;   // > 1.0 penalizes repeated tokens multiplicatively
    float presence_penalty   = 0.0f;   // > 0.0 penalizes any token that has appeared
    float frequency_penalty  = 0.0f;   // > 0.0 penalizes based on how often token appeared
    // VoxCPM2 is a continuous flow-matching model rather than a token sampler.
    int vox_inference_timesteps = 10;
    float vox_cfg_value = 2.0f;
    int vox_max_patches = 0;           // 0 = automatic from target length

    bool has_penalties() const {
        return repetition_penalty != 1.0f || presence_penalty != 0.0f || frequency_penalty != 0.0f;
    }
    bool has_thinking_budget() const {
        return thinking_budget_tokens >= 0;
    }
};

// ============================================================
// Chat History for multi-turn conversation
// ============================================================
struct ChatMessage {
    std::string role;     // "system", "user", "assistant"
    std::string content;
};

class ChatHistory {
public:
    void add(const std::string& role, const std::string& content) {
        messages_.push_back({role, content});
    }

    void add_user(const std::string& content) { add("user", content); }
    void add_assistant(const std::string& content) { add("assistant", content); }

    void clear() { messages_.clear(); }

    bool empty() const { return messages_.empty(); }
    size_t size() const { return messages_.size(); }

    const std::vector<ChatMessage>& messages() const { return messages_; }

    // Remove oldest user+assistant pairs to fit within token budget.
    // Keeps at least the last pair. Returns number of messages removed.
    int truncate_oldest(int max_messages) {
        if (static_cast<int>(messages_.size()) <= max_messages || max_messages < 1) return 0;
        int to_remove = static_cast<int>(messages_.size()) - max_messages;
        // Always remove in pairs (user+assistant) to keep conversation coherent
        // Round up to even number
        to_remove = ((to_remove + 1) / 2) * 2;
        if (to_remove >= static_cast<int>(messages_.size())) {
            to_remove = static_cast<int>(messages_.size()) - 1; // keep at least 1
        }
        if (to_remove > 0) {
            messages_.erase(messages_.begin(), messages_.begin() + to_remove);
        }
        return to_remove;
    }

private:
    std::vector<ChatMessage> messages_;
};
