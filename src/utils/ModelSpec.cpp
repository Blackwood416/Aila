#include "ModelSpec.hpp"
#include "simdjson.h"
#include <algorithm>
#include <cctype>
#include <fstream>
#include <iterator>

namespace aila {
namespace modelspec {

namespace {

std::string read_text_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in.is_open()) return "";
    return std::string((std::istreambuf_iterator<char>(in)),
                       std::istreambuf_iterator<char>());
}

void set_error(std::string* err, const std::string& msg) {
    if (err) *err = msg;
}

bool read_int64(simdjson::dom::element root, const char* key, int64_t& out) {
    simdjson::dom::element v;
    if (root.at_key(key).get(v) != simdjson::SUCCESS) return false;
    int64_t x = 0;
    if (v.get_int64().get(x) != simdjson::SUCCESS) return false;
    out = x;
    return true;
}

bool read_int64(simdjson::dom::element root, const char* key, int& out) {
    simdjson::dom::element v;
    if (root.at_key(key).get(v) != simdjson::SUCCESS) return false;
    int64_t x = 0;
    if (v.get_int64().get(x) != simdjson::SUCCESS) return false;
    out = static_cast<int>(x);
    return true;
}

bool read_float(simdjson::dom::element root, const char* key, float& out) {
    simdjson::dom::element v;
    if (root.at_key(key).get(v) != simdjson::SUCCESS) return false;

    double x = 0.0;
    if (v.get_double().get(x) == simdjson::SUCCESS) {
        out = static_cast<float>(x);
        return true;
    }
    int64_t xi = 0;
    if (v.get_int64().get(xi) == simdjson::SUCCESS) {
        out = static_cast<float>(xi);
        return true;
    }
    return false;
}

bool read_bool(simdjson::dom::element root, const char* key, bool& out) {
    simdjson::dom::element v;
    if (root.at_key(key).get(v) != simdjson::SUCCESS) return false;
    bool b = false;
    if (v.get_bool().get(b) != simdjson::SUCCESS) return false;
    out = b;
    return true;
}

bool read_int64_array(simdjson::dom::element root, const char* key,
                      std::vector<int>& out) {
    out.clear();
    simdjson::dom::element v;
    if (root.at_key(key).get(v) != simdjson::SUCCESS) return false;
    if (v.get_array().error() == simdjson::SUCCESS) {
        for (auto x : v.get_array()) {
            int64_t val = 0;
            if (x.get_int64().get(val) != simdjson::SUCCESS) return false;
            out.push_back(static_cast<int>(val));
        }
        return true;
    }
    int64_t single = 0;
    if (v.get_int64().get(single) != simdjson::SUCCESS) return false;
    out.push_back(static_cast<int>(single));
    return true;
}

std::string read_string(simdjson::dom::element root, const char* key,
                        const std::string& fallback = "") {
    simdjson::dom::element v;
    if (root.at_key(key).get(v) != simdjson::SUCCESS) return fallback;
    std::string_view sv;
    if (v.get_string().get(sv) != simdjson::SUCCESS) return fallback;
    return std::string(sv);
}

void parse_quantization(simdjson::dom::element root, ModelSpec& spec) {
    spec.quantization = {};

    simdjson::dom::element quant_elem;
    bool has_quant = (root.at_key("quantization_config").get(quant_elem) == simdjson::SUCCESS);
    if (!has_quant) {
        has_quant = (root.at_key("quantization").get(quant_elem) == simdjson::SUCCESS);
    }
    if (!has_quant) {
        return;
    }

    auto& quant = spec.quantization;
    quant.quant_method = read_string(quant_elem, "quant_method");
    if (!read_bool(quant_elem, "load_in_4bit", quant.load_in_4bit)) {
        read_bool(quant_elem, "_load_in_4bit", quant.load_in_4bit);
    }
    if (!read_bool(quant_elem, "load_in_8bit", quant.load_in_8bit)) {
        read_bool(quant_elem, "_load_in_8bit", quant.load_in_8bit);
    }
    quant.bnb_4bit_quant_type = read_string(quant_elem, "bnb_4bit_quant_type");
    quant.bnb_4bit_compute_dtype = read_string(quant_elem, "bnb_4bit_compute_dtype");
    quant.bnb_4bit_quant_storage = read_string(quant_elem, "bnb_4bit_quant_storage");
    read_bool(quant_elem, "bnb_4bit_use_double_quant", quant.bnb_4bit_use_double_quant);

    read_int64(quant_elem, "bits", quant.bits);
    read_int64(quant_elem, "group_size", quant.group_size);
    quant.mode = read_string(quant_elem, "mode");

    // MLX checkpoints often omit quant_method and encode {bits, group_size, mode: "affine"}
    // under quantization / quantization_config.
    if (quant.quant_method.empty() && quant.bits > 0 && quant.group_size > 0) {
        if (quant.mode.empty()) {
            quant.mode = "affine";
        }
        if (quant.mode == "affine" &&
            (quant.bits == 2 || quant.bits == 3 || quant.bits == 4 ||
             quant.bits == 5 || quant.bits == 6 || quant.bits == 8)) {
            quant.quant_method = "mlx_affine";
            quant.load_in_4bit = (quant.bits == 4);
            quant.load_in_8bit = (quant.bits == 8);
        } else if (quant.mode == "mxfp4" && quant.bits == 4 && quant.group_size == 32) {
            quant.quant_method = "mlx_mxfp4";
            quant.load_in_4bit = true;
            quant.load_in_8bit = false;
        }
    }
}

void parse_qwen3_dense(simdjson::dom::element root, ModelSpec& spec) {
    spec.family = ModelFamily::Qwen3Dense;
    auto& cfg = spec.qwen3;

    read_int64(root, "hidden_size", cfg.hidden_size);
    read_int64(root, "num_attention_heads", cfg.num_attention_heads);
    read_int64(root, "num_key_value_heads", cfg.num_key_value_heads);
    read_int64(root, "head_dim", cfg.head_dim);
    read_int64(root, "num_hidden_layers", cfg.num_hidden_layers);
    read_int64(root, "intermediate_size", cfg.intermediate_size);
    read_int64(root, "vocab_size", cfg.vocab_size);
    read_int64(root, "max_position_embeddings", cfg.max_position_embeddings);
    read_float(root, "rope_theta", cfg.rope_theta);
    read_float(root, "rms_norm_eps", cfg.rms_norm_eps);
    read_bool(root, "tie_word_embeddings", cfg.tie_word_embeddings);
    read_int64(root, "bos_token_id", cfg.bos_token_id);
    read_int64(root, "eos_token_id", cfg.eos_token_id);

    if (cfg.num_key_value_heads <= 0) {
        cfg.num_key_value_heads = cfg.num_attention_heads;
    }
}

void parse_qwen35_text_config(simdjson::dom::element text_cfg_elem, Qwen35TextConfig& cfg) {
    read_int64(text_cfg_elem, "hidden_size", cfg.hidden_size);
    read_int64(text_cfg_elem, "num_attention_heads", cfg.num_attention_heads);
    read_int64(text_cfg_elem, "num_key_value_heads", cfg.num_key_value_heads);
    read_int64(text_cfg_elem, "head_dim", cfg.head_dim);
    read_int64(text_cfg_elem, "num_hidden_layers", cfg.num_hidden_layers);
    read_int64(text_cfg_elem, "intermediate_size", cfg.intermediate_size);
    read_int64(text_cfg_elem, "vocab_size", cfg.vocab_size);
    read_int64(text_cfg_elem, "max_position_embeddings", cfg.max_position_embeddings);
    read_float(text_cfg_elem, "rms_norm_eps", cfg.rms_norm_eps);
    read_bool(text_cfg_elem, "tie_word_embeddings", cfg.tie_word_embeddings);
    read_bool(text_cfg_elem, "attn_output_gate", cfg.attn_output_gate);
    read_int64(text_cfg_elem, "linear_num_key_heads", cfg.linear_num_key_heads);
    read_int64(text_cfg_elem, "linear_num_value_heads", cfg.linear_num_value_heads);
    read_int64(text_cfg_elem, "linear_key_head_dim", cfg.linear_key_head_dim);
    read_int64(text_cfg_elem, "linear_value_head_dim", cfg.linear_value_head_dim);
    read_int64(text_cfg_elem, "linear_conv_kernel_dim", cfg.linear_conv_kernel_dim);
    read_int64(text_cfg_elem, "eos_token_id", cfg.eos_token_id);

    simdjson::dom::element rope_elem;
    if (text_cfg_elem.at_key("rope_parameters").get(rope_elem) == simdjson::SUCCESS) {
        read_float(rope_elem, "rope_theta", cfg.rope.rope_theta);
        read_float(rope_elem, "partial_rotary_factor", cfg.rope.partial_rotary_factor);
        read_bool(rope_elem, "mrope_interleaved", cfg.rope.mrope_interleaved);
        simdjson::dom::element section_elem;
        if (rope_elem.at_key("mrope_section").get(section_elem) == simdjson::SUCCESS) {
            auto arr = section_elem.get_array();
            size_t idx = 0;
            for (auto x : arr) {
                if (idx >= cfg.rope.mrope_section.size()) break;
                int64_t v = 0;
                if (x.get_int64().get(v) == simdjson::SUCCESS) {
                    cfg.rope.mrope_section[idx] = static_cast<int>(v);
                }
                idx++;
            }
        }
    }

    cfg.layer_types.clear();
    simdjson::dom::element layer_types_elem;
    if (text_cfg_elem.at_key("layer_types").get(layer_types_elem) == simdjson::SUCCESS) {
        for (auto x : layer_types_elem.get_array()) {
            std::string_view sv;
            if (x.get_string().get(sv) == simdjson::SUCCESS) {
                cfg.layer_types.emplace_back(sv);
            }
        }
    }
}

void parse_qwen3_asr(simdjson::dom::element root, ModelSpec& spec) {
    spec.family = ModelFamily::Qwen3ASR;

    // Navigate into thinker_config
    simdjson::dom::element thinker;
    if (root.at_key("thinker_config").get(thinker) != simdjson::SUCCESS) {
        thinker = root; // fallback: try reading from root
    }

    // --- Audio config ---
    simdjson::dom::element audio_cfg_elem;
    if (thinker.at_key("audio_config").get(audio_cfg_elem) == simdjson::SUCCESS) {
        auto& ac = spec.audio;
        read_int64(audio_cfg_elem, "d_model", ac.d_model);
        read_int64(audio_cfg_elem, "encoder_attention_heads", ac.encoder_attention_heads);
        read_int64(audio_cfg_elem, "encoder_ffn_dim", ac.encoder_ffn_dim);
        read_int64(audio_cfg_elem, "encoder_layers", ac.encoder_layers);
        // encoder_layers might be stored as "num_hidden_layers"
        if (ac.encoder_layers <= 0) {
            read_int64(audio_cfg_elem, "num_hidden_layers", ac.encoder_layers);
        }
        read_int64(audio_cfg_elem, "output_dim", ac.output_dim);
        read_int64(audio_cfg_elem, "num_mel_bins", ac.num_mel_bins);
        read_int64(audio_cfg_elem, "downsample_hidden_size", ac.downsample_hidden_size);
        read_int64(audio_cfg_elem, "n_window", ac.n_window);
        read_int64(audio_cfg_elem, "n_window_infer", ac.n_window_infer);
        read_int64(audio_cfg_elem, "conv_chunksize", ac.conv_chunksize);
        read_int64(audio_cfg_elem, "max_source_positions", ac.max_source_positions);
        ac.head_dim = ac.d_model / ac.encoder_attention_heads;
    }

    // --- Audio token IDs ---
    read_int64(thinker, "audio_token_id", spec.audio_token_id);
    read_int64(thinker, "audio_start_token_id", spec.audio_start_token_id);
    read_int64(thinker, "audio_end_token_id", spec.audio_end_token_id);

    // --- Detect forced_aligner subtype ---
    // Check thinker_config.model_type first, fall back to classify_num > 0
    // (NF4 export rewrites model_type to "qwen3_asr_thinker" but keeps classify_num).
    {
        std::string thinker_type = read_string(thinker, "model_type");
        if (thinker_type == "qwen3_forced_aligner") {
            spec.family = ModelFamily::Qwen3ForceAligner;
        }
        read_int64(thinker, "classify_num", spec.classify_num);
        if (spec.classify_num > 0) {
            spec.family = ModelFamily::Qwen3ForceAligner;
        }
    }

    // --- Timestamp config (top-level, for forced_aligner) ---
    read_int64(root, "timestamp_token_id", spec.timestamp_token_id);
    read_int64(root, "timestamp_segment_time", spec.timestamp_segment_time);

    // --- Text config ---
    simdjson::dom::element text_cfg_elem;
    bool has_text_config = (thinker.at_key("text_config").get(text_cfg_elem) == simdjson::SUCCESS);
    auto& tc = spec.qwen3;

    // Read from text_config sub-object, or from thinker_config root if flat
    auto read_text_int = [&](const char* key, int& out) {
        if (has_text_config && read_int64(text_cfg_elem, key, out)) return;
        read_int64(thinker, key, out);
    };
    auto read_text_float = [&](const char* key, float& out) {
        if (has_text_config && read_float(text_cfg_elem, key, out)) return;
        read_float(thinker, key, out);
    };
    auto read_text_bool = [&](const char* key, bool& out) {
        if (has_text_config && read_bool(text_cfg_elem, key, out)) return;
        read_bool(thinker, key, out);
    };

    read_text_int("hidden_size", tc.hidden_size);
    read_text_int("num_attention_heads", tc.num_attention_heads);
    read_text_int("num_key_value_heads", tc.num_key_value_heads);
    read_text_int("head_dim", tc.head_dim);
    read_text_int("num_hidden_layers", tc.num_hidden_layers);
    read_text_int("intermediate_size", tc.intermediate_size);
    read_text_int("vocab_size", tc.vocab_size);
    read_text_int("max_position_embeddings", tc.max_position_embeddings);
    read_text_float("rope_theta", tc.rope_theta);
    read_text_float("rms_norm_eps", tc.rms_norm_eps);
    read_text_bool("tie_word_embeddings", tc.tie_word_embeddings);

    read_text_int("bos_token_id", tc.bos_token_id);
    read_text_int("eos_token_id", tc.eos_token_id);
    if (tc.eos_token_id <= 0) tc.eos_token_id = 151643;
    if (tc.bos_token_id <= 0) tc.bos_token_id = 151643;
    tc.im_start_id = 151644;
    tc.im_end_id = tc.eos_token_id;

    if (tc.num_key_value_heads <= 0) {
        tc.num_key_value_heads = tc.num_attention_heads;
    }

    // --- MRoPE config from text_config.rope_scaling ---
    {
        simdjson::dom::element rope_scaling_elem;
        simdjson::dom::element* rope_parent = &text_cfg_elem;
        if (!has_text_config) rope_parent = &thinker;
        if (rope_parent->at_key("rope_scaling").get(rope_scaling_elem) == simdjson::SUCCESS) {
            read_bool(rope_scaling_elem, "mrope_interleaved", tc.rope.mrope_interleaved);
            simdjson::dom::element section_elem;
            if (rope_scaling_elem.at_key("mrope_section").get(section_elem) == simdjson::SUCCESS) {
                auto arr = section_elem.get_array();
                size_t idx = 0;
                for (auto x : arr) {
                    if (idx >= tc.rope.mrope_section.size()) break;
                    int64_t v = 0;
                    if (x.get_int64().get(v) == simdjson::SUCCESS) {
                        tc.rope.mrope_section[idx] = static_cast<int>(v);
                    }
                    idx++;
                }
            }
        }
    }
}

void parse_qwen4exp_text_config(simdjson::dom::element text_cfg_elem, Qwen4ExpTextConfig& cfg) {
    read_int64(text_cfg_elem, "hidden_size", cfg.hidden_size);
    read_int64(text_cfg_elem, "num_attention_heads", cfg.num_attention_heads);
    read_int64(text_cfg_elem, "num_key_value_heads", cfg.num_key_value_heads);
    read_int64(text_cfg_elem, "head_dim", cfg.head_dim);
    read_int64(text_cfg_elem, "num_hidden_layers", cfg.num_hidden_layers);
    read_int64(text_cfg_elem, "intermediate_size", cfg.intermediate_size);
    read_int64(text_cfg_elem, "vocab_size", cfg.vocab_size);
    read_int64(text_cfg_elem, "max_position_embeddings", cfg.max_position_embeddings);
    read_float(text_cfg_elem, "rms_norm_eps", cfg.rms_norm_eps);
    read_bool(text_cfg_elem, "tie_word_embeddings", cfg.tie_word_embeddings);
    read_int64(text_cfg_elem, "bos_token_id", cfg.bos_token_id);
    read_int64(text_cfg_elem, "eos_token_id", cfg.eos_token_id);

    read_int64(text_cfg_elem, "full_attention_interval", cfg.full_attention_interval);

    read_int64(text_cfg_elem, "linear_num_key_heads", cfg.linear_num_key_heads);
    read_int64(text_cfg_elem, "linear_num_value_heads", cfg.linear_num_value_heads);
    read_int64(text_cfg_elem, "linear_key_head_dim", cfg.linear_key_head_dim);
    read_int64(text_cfg_elem, "linear_value_head_dim", cfg.linear_value_head_dim);
    read_int64(text_cfg_elem, "linear_conv_kernel_dim", cfg.linear_conv_kernel_dim);

    read_int64(text_cfg_elem, "moe_intermediate_size", cfg.moe_intermediate_size);
    read_int64(text_cfg_elem, "shared_expert_intermediate_size", cfg.shared_expert_intermediate_size);
    read_int64(text_cfg_elem, "num_experts", cfg.num_experts);
    read_int64(text_cfg_elem, "num_experts_per_tok", cfg.num_experts_per_tok);
    read_bool(text_cfg_elem, "norm_topk_prob", cfg.norm_topk_prob);
    read_float(text_cfg_elem, "router_aux_loss_coef", cfg.router_aux_loss_coef);
    read_bool(text_cfg_elem, "output_router_logits", cfg.output_router_logits);
    cfg.output_gate_type = read_string(text_cfg_elem, "output_gate_type", cfg.output_gate_type);

    read_int64(text_cfg_elem, "hc_count", cfg.hc_count);
    read_int64(text_cfg_elem, "hc_lowrank", cfg.hc_lowrank);

    read_int64_array(text_cfg_elem, "ple_layer_ids", cfg.ple_layer_ids);
    read_int64(text_cfg_elem, "ple_embed_dim", cfg.ple_embed_dim);
    read_int64(text_cfg_elem, "ple_conv_kernel_size", cfg.ple_conv_kernel_size);
    read_int64(text_cfg_elem, "ngram_size", cfg.ngram_size);
    read_int64(text_cfg_elem, "heads_per_ngram", cfg.heads_per_ngram);
    {
        int64_t base = 0;
        if (read_int64(text_cfg_elem, "ngram_vocab_size_base", base)) {
            cfg.ngram_vocab_size_base = base;
        }
    }
    read_int64(text_cfg_elem, "make_ngram_vocab_size_divisible_by", cfg.make_ngram_vocab_size_divisible_by);
    read_int64(text_cfg_elem, "split_ngram_parts", cfg.split_ngram_parts);

    read_int64(text_cfg_elem, "indexer_n_heads", cfg.indexer_n_heads);
    read_int64(text_cfg_elem, "indexer_kv_heads", cfg.indexer_kv_heads);
    read_int64(text_cfg_elem, "indexer_head_dim", cfg.indexer_head_dim);
    read_int64(text_cfg_elem, "indexer_budget", cfg.indexer_budget);
    read_int64(text_cfg_elem, "indexer_compress_ratio", cfg.indexer_compress_ratio);

    simdjson::dom::element rope_elem;
    if (text_cfg_elem.at_key("rope_parameters").get(rope_elem) == simdjson::SUCCESS) {
        read_float(rope_elem, "rope_theta", cfg.rope.rope_theta);
        read_float(rope_elem, "partial_rotary_factor", cfg.rope.partial_rotary_factor);
        read_bool(rope_elem, "mrope_interleaved", cfg.rope.mrope_interleaved);
        simdjson::dom::element section_elem;
        if (rope_elem.at_key("mrope_section").get(section_elem) == simdjson::SUCCESS) {
            auto arr = section_elem.get_array();
            size_t idx = 0;
            for (auto x : arr) {
                if (idx >= cfg.rope.mrope_section.size()) break;
                int64_t v = 0;
                if (x.get_int64().get(v) == simdjson::SUCCESS) {
                    cfg.rope.mrope_section[idx++] = static_cast<int>(v);
                }
            }
        }
    }

    simdjson::dom::element layer_types_elem;
    if (text_cfg_elem.at_key("layer_types").get(layer_types_elem) == simdjson::SUCCESS) {
        cfg.layer_types.clear();
        for (auto x : layer_types_elem.get_array()) {
            std::string_view sv;
            if (x.get_string().get(sv) == simdjson::SUCCESS) {
                cfg.layer_types.emplace_back(sv);
            }
        }
    }
}

void parse_qwen4exp(simdjson::dom::element root, ModelSpec& spec) {
    spec.family = ModelFamily::Qwen4Exp;
    auto& cfg = spec.qwen4exp_text;
    auto& vis = spec.vision;

    read_int64(root, "image_token_id", vis.image_token_id);
    read_int64(root, "video_token_id", vis.video_token_id);
    read_int64(root, "vision_start_token_id", vis.vision_start_token_id);
    read_int64(root, "vision_end_token_id", vis.vision_end_token_id);

    simdjson::dom::element text_cfg_elem;
    if (root.at_key("text_config").get(text_cfg_elem) == simdjson::SUCCESS) {
        parse_qwen4exp_text_config(text_cfg_elem, cfg);
    } else {
        parse_qwen4exp_text_config(root, cfg);
    }

    simdjson::dom::element vis_cfg_elem;
    if (root.at_key("vision_config").get(vis_cfg_elem) == simdjson::SUCCESS) {
        vis.enabled = true;
        read_int64(vis_cfg_elem, "depth", vis.depth);
        read_int64(vis_cfg_elem, "hidden_size", vis.hidden_size);
        read_int64(vis_cfg_elem, "out_hidden_size", vis.out_hidden_size);
        read_int64(vis_cfg_elem, "intermediate_size", vis.intermediate_size);
        read_int64(vis_cfg_elem, "num_heads", vis.num_heads);
        read_int64(vis_cfg_elem, "patch_size", vis.patch_size);
        read_int64(vis_cfg_elem, "temporal_patch_size", vis.temporal_patch_size);
        read_int64(vis_cfg_elem, "spatial_merge_size", vis.spatial_merge_size);
    }
}

void parse_qwen35(simdjson::dom::element root, ModelSpec& spec) {
    spec.family = ModelFamily::Qwen35Hybrid;
    auto& cfg = spec.qwen35_text;
    auto& vis = spec.vision;

    read_int64(root, "image_token_id", vis.image_token_id);
    read_int64(root, "video_token_id", vis.video_token_id);
    read_int64(root, "vision_start_token_id", vis.vision_start_token_id);
    read_int64(root, "vision_end_token_id", vis.vision_end_token_id);

    simdjson::dom::element text_cfg_elem;
    if (root.at_key("text_config").get(text_cfg_elem) == simdjson::SUCCESS) {
        parse_qwen35_text_config(text_cfg_elem, cfg);
    } else {
        parse_qwen35_text_config(root, cfg);
    }

    simdjson::dom::element vis_cfg_elem;
    if (root.at_key("vision_config").get(vis_cfg_elem) == simdjson::SUCCESS) {
        vis.enabled = true;
        read_int64(vis_cfg_elem, "depth", vis.depth);
        read_int64(vis_cfg_elem, "hidden_size", vis.hidden_size);
        read_int64(vis_cfg_elem, "out_hidden_size", vis.out_hidden_size);
        read_int64(vis_cfg_elem, "intermediate_size", vis.intermediate_size);
        read_int64(vis_cfg_elem, "num_heads", vis.num_heads);
        read_int64(vis_cfg_elem, "patch_size", vis.patch_size);
        read_int64(vis_cfg_elem, "temporal_patch_size", vis.temporal_patch_size);
        read_int64(vis_cfg_elem, "spatial_merge_size", vis.spatial_merge_size);
    }
}

void parse_qwen3_tts(simdjson::dom::element root, ModelSpec& spec) {
    spec.family = ModelFamily::Qwen3TTS;

    // Parse TTS model type from top-level config
    {
        std::string_view ttm_type;
        if (root.at_key("tts_model_type").get(ttm_type) == simdjson::SUCCESS) {
            if (ttm_type == "custom_voice") {
                spec.qwen3.tts_model_type = Qwen3TTSModelType::CustomVoice;
            } else if (ttm_type == "voice_design") {
                spec.qwen3.tts_model_type = Qwen3TTSModelType::VoiceDesign;
            }
            // "base" is already the default
        }
    }

    simdjson::dom::element talker;
    if (root.at_key("talker_config").get(talker) != simdjson::SUCCESS) {
        talker = root;
    }

    auto& tc = spec.qwen3;
    read_int64(talker, "hidden_size", tc.hidden_size);
    read_int64(talker, "num_attention_heads", tc.num_attention_heads);
    read_int64(talker, "num_key_value_heads", tc.num_key_value_heads);
    read_int64(talker, "head_dim", tc.head_dim);
    read_int64(talker, "num_hidden_layers", tc.num_hidden_layers);
    read_int64(talker, "intermediate_size", tc.intermediate_size);
    read_int64(talker, "vocab_size", tc.vocab_size);
    read_int64(talker, "max_position_embeddings", tc.max_position_embeddings);
    read_float(talker, "rope_theta", tc.rope_theta);
    read_float(talker, "rms_norm_eps", tc.rms_norm_eps);
    read_bool(talker, "tie_word_embeddings", tc.tie_word_embeddings);
    read_int64(talker, "num_code_groups", tc.num_code_groups);
    read_int64(talker, "codec_eos_token_id", tc.codec_eos_token_id);
    read_int64(talker, "codec_think_id", tc.codec_think_id);
    read_int64(talker, "codec_nothink_id", tc.codec_nothink_id);
    read_int64(talker, "codec_think_bos_id", tc.codec_think_bos_id);
    read_int64(talker, "codec_think_eos_id", tc.codec_think_eos_id);
    read_int64(talker, "codec_pad_id", tc.codec_pad_id);
    read_int64(talker, "codec_bos_id", tc.codec_bos_id);
    read_int64(talker, "text_hidden_size", tc.text_hidden_size);

    // Parse spk_id dictionary from talker_config
    {
        simdjson::dom::element spk_id_obj;
        if (talker.at_key("spk_id").get(spk_id_obj) == simdjson::SUCCESS) {
            auto obj = spk_id_obj.get_object();
            for (auto field : obj) {
                int64_t val = 0;
                if (field.value.get_int64().get(val) == simdjson::SUCCESS) {
                    spec.qwen3.spk_id[std::string(field.key.data(), field.key.size())] = static_cast<int>(val);
                }
            }
        }
    }

    // Parse spk_is_dialect dictionary from talker_config
    {
        simdjson::dom::element dialect_obj;
        if (talker.at_key("spk_is_dialect").get(dialect_obj) == simdjson::SUCCESS) {
            auto obj = dialect_obj.get_object();
            for (auto field : obj) {
                std::string_view val_sv;
                if (field.value.get_string().get(val_sv) == simdjson::SUCCESS) {
                    spec.qwen3.spk_is_dialect[std::string(field.key.data(), field.key.size())]
                        = std::string(val_sv.data(), val_sv.size());
                }
            }
        }
    }

    // Parse codec_language_id dictionary from talker_config
    {
        simdjson::dom::element lang_obj;
        if (talker.at_key("codec_language_id").get(lang_obj) == simdjson::SUCCESS) {
            auto obj = lang_obj.get_object();
            for (auto field : obj) {
                int64_t val = 0;
                if (field.value.get_int64().get(val) == simdjson::SUCCESS) {
                    spec.qwen3.codec_language_id[std::string(field.key.data(), field.key.size())] = static_cast<int>(val);
                }
            }
        }
    }

    if (tc.num_key_value_heads <= 0) {
        tc.num_key_value_heads = tc.num_attention_heads;
    }

    // Parse predictor config
    simdjson::dom::element predictor;
    if (talker.at_key("code_predictor_config").get(predictor) == simdjson::SUCCESS) {
        auto& pc = spec.code_predictor;
        read_int64(predictor, "hidden_size", pc.hidden_size);
        read_int64(predictor, "num_attention_heads", pc.num_attention_heads);
        read_int64(predictor, "num_key_value_heads", pc.num_key_value_heads);
        read_int64(predictor, "head_dim", pc.head_dim);
        read_int64(predictor, "num_hidden_layers", pc.num_hidden_layers);
        read_int64(predictor, "intermediate_size", pc.intermediate_size);
        read_int64(predictor, "vocab_size", pc.vocab_size);
        read_float(predictor, "rope_theta", pc.rope_theta);
        read_float(predictor, "rms_norm_eps", pc.rms_norm_eps);
        read_bool(predictor, "tie_word_embeddings", pc.tie_word_embeddings);
        read_int64(predictor, "num_code_groups", pc.num_code_groups);
        read_int64(predictor, "text_hidden_size", pc.text_hidden_size);
        if (pc.num_key_value_heads <= 0) {
            pc.num_key_value_heads = pc.num_attention_heads;
        }
    }

    // Parse MRoPE configuration
    {
        simdjson::dom::element rope_scaling_elem;
        if (talker.at_key("rope_scaling").get(rope_scaling_elem) == simdjson::SUCCESS) {
            read_bool(rope_scaling_elem, "mrope_interleaved", tc.rope.mrope_interleaved);
            simdjson::dom::element section_elem;
            if (rope_scaling_elem.at_key("mrope_section").get(section_elem) == simdjson::SUCCESS) {
                auto arr = section_elem.get_array();
                size_t idx = 0;
                for (auto x : arr) {
                    if (idx >= tc.rope.mrope_section.size()) break;
                    int64_t v = 0;
                    if (x.get_int64().get(v) == simdjson::SUCCESS) {
                        tc.rope.mrope_section[idx] = static_cast<int>(v);
                    }
                    idx++;
                }
            }
        }
    }

    // Parse TTS special token IDs from top-level config
    read_int64(root, "tts_pad_token_id", spec.qwen3.tts_pad_token_id);
    read_int64(root, "tts_bos_token_id", spec.qwen3.tts_bos_token_id);
    read_int64(root, "tts_eos_token_id", spec.qwen3.tts_eos_token_id);
}

bool parse_yolo26(simdjson::dom::element root, ModelSpec& spec,
                  std::string* error_message) {
    spec.family = ModelFamily::Yolo26;
    auto& cfg = spec.yolo26;
    read_int64(root, "format_version", cfg.format_version);
    cfg.task = read_string(root, "task");
    cfg.scale = read_string(root, "scale");
    read_int64(root, "input_width", cfg.input_width);
    read_int64(root, "input_height", cfg.input_height);
    read_int64(root, "num_classes", cfg.num_classes);
    read_int64(root, "reg_max", cfg.reg_max);
    read_bool(root, "end2end", cfg.end2end);
    cfg.dtype = read_string(root, "dtype", "float16");
    cfg.topology_sha256 = read_string(root, "topology_sha256");

    simdjson::dom::element strides_elem;
    if (root.at_key("strides").get(strides_elem) == simdjson::SUCCESS) {
        size_t index = 0;
        for (auto value : strides_elem.get_array()) {
            int64_t stride = 0;
            if (index >= cfg.strides.size() || value.get_int64().get(stride) != simdjson::SUCCESS) {
                set_error(error_message, "YOLO26 strides must contain exactly three integers");
                return false;
            }
            cfg.strides[index++] = static_cast<int>(stride);
        }
        if (index != cfg.strides.size()) {
            set_error(error_message, "YOLO26 strides must contain exactly three integers");
            return false;
        }
    }

    cfg.class_names.clear();
    simdjson::dom::element names_elem;
    if (root.at_key("class_names").get(names_elem) == simdjson::SUCCESS) {
        for (auto value : names_elem.get_array()) {
            std::string_view name;
            if (value.get_string().get(name) != simdjson::SUCCESS) {
                set_error(error_message, "YOLO26 class_names must be a string array");
                return false;
            }
            cfg.class_names.emplace_back(name);
        }
    }

    const bool scale_ok = cfg.scale == "n" || cfg.scale == "s" || cfg.scale == "m" ||
                          cfg.scale == "l" || cfg.scale == "x";
    const bool topology_hash_ok = cfg.topology_sha256.size() == 64 &&
        std::all_of(cfg.topology_sha256.begin(), cfg.topology_sha256.end(),
                    [](unsigned char value) { return std::isxdigit(value) != 0; });
    if (cfg.format_version != 1 || cfg.task != "detect" || !scale_ok || cfg.input_width != 640 ||
        cfg.input_height != 640 || cfg.num_classes <= 0 || cfg.reg_max != 1 ||
        !cfg.end2end || cfg.dtype != "float16" ||
        cfg.strides != std::array<int, 3>{8, 16, 32} ||
        static_cast<int>(cfg.class_names.size()) != cfg.num_classes || !topology_hash_ok) {
        set_error(error_message, "unsupported or malformed Aila YOLO26 config");
        return false;
    }
    return true;
}

void parse_diffusion_gemma(simdjson::dom::element root, ModelSpec& spec) {
    spec.family = ModelFamily::DiffusionGemma;
    auto& cfg = spec.diffusion_gemma;
    auto& tc = cfg.text;

    read_int64(root, "canvas_length", cfg.canvas_length);
    read_int64(root, "image_token_id", cfg.image_token_id);
    read_int64(root, "boi_token_id", cfg.boi_token_id);
    read_int64(root, "eoi_token_id", cfg.eoi_token_id);
    read_int64_array(root, "eos_token_id", cfg.eos_token_ids);

    simdjson::dom::element text_elem;
    if (root.at_key("text_config").get(text_elem) == simdjson::SUCCESS) {
        read_int64(text_elem, "hidden_size", tc.hidden_size);
        read_int64(text_elem, "num_attention_heads", tc.num_attention_heads);
        read_int64(text_elem, "num_key_value_heads", tc.num_key_value_heads);
        read_int64(text_elem, "head_dim", tc.head_dim);
        read_int64(text_elem, "global_head_dim", tc.global_head_dim);
        read_int64(text_elem, "num_global_key_value_heads",
                   tc.num_global_key_value_heads);
        read_int64(text_elem, "num_hidden_layers", tc.num_hidden_layers);
        read_int64(text_elem, "intermediate_size", tc.intermediate_size);
        read_int64(text_elem, "moe_intermediate_size", tc.moe_intermediate_size);
        read_int64(text_elem, "num_experts", tc.num_experts);
        read_int64(text_elem, "top_k_experts", tc.top_k_experts);
        read_int64(text_elem, "vocab_size", tc.vocab_size);
        read_int64(text_elem, "max_position_embeddings",
                   tc.max_position_embeddings);
        read_int64(text_elem, "sliding_window", tc.sliding_window);
        read_float(text_elem, "rms_norm_eps", tc.rms_norm_eps);
        read_float(text_elem, "final_logit_softcapping",
                   tc.final_logit_softcapping);
        read_bool(text_elem, "tie_word_embeddings", tc.tie_word_embeddings);
        read_bool(text_elem, "attention_k_eq_v", tc.attention_k_eq_v);
        read_int64(text_elem, "bos_token_id", tc.bos_token_id);
        read_int64(text_elem, "eos_token_id", tc.eos_token_id);

        simdjson::dom::element rope_elem;
        if (text_elem.at_key("rope_parameters").get(rope_elem) == simdjson::SUCCESS) {
            simdjson::dom::element sub;
            if (rope_elem.at_key("full_attention").get(sub) == simdjson::SUCCESS) {
                tc.rope_full.rope_type = read_string(sub, "rope_type", "proportional");
                read_float(sub, "rope_theta", tc.rope_full.rope_theta);
                read_float(sub, "partial_rotary_factor",
                           tc.rope_full.partial_rotary_factor);
            }
            if (rope_elem.at_key("sliding_attention").get(sub) == simdjson::SUCCESS) {
                tc.rope_sliding.rope_type = read_string(sub, "rope_type", "default");
                read_float(sub, "rope_theta", tc.rope_sliding.rope_theta);
                read_float(sub, "partial_rotary_factor",
                           tc.rope_sliding.partial_rotary_factor);
            }
        }

        tc.layer_types.clear();
        simdjson::dom::element layer_types_elem;
        if (text_elem.at_key("layer_types").get(layer_types_elem) == simdjson::SUCCESS) {
            for (auto x : layer_types_elem.get_array()) {
                std::string_view sv;
                if (x.get_string().get(sv) == simdjson::SUCCESS) {
                    tc.layer_types.emplace_back(sv);
                }
            }
        }
    }

    if (tc.layer_types.empty()) {
        // HF default: 5 sliding + 1 full pattern, last layer forced full.
        tc.layer_types.reserve(static_cast<size_t>(tc.num_hidden_layers));
        for (int i = 0; i < tc.num_hidden_layers; ++i) {
            tc.layer_types.push_back(((i + 1) % 6 == 0) ? "full_attention"
                                                         : "sliding_attention");
        }
        if (!tc.layer_types.empty()) {
            tc.layer_types.back() = "full_attention";
        }
    }

    if (tc.rope_full.rope_theta <= 0.0f) tc.rope_full.rope_theta = 1000000.0f;
    if (tc.rope_full.partial_rotary_factor <= 0.0f) tc.rope_full.partial_rotary_factor = 0.25f;
    if (tc.rope_sliding.rope_theta <= 0.0f) tc.rope_sliding.rope_theta = 10000.0f;

    simdjson::dom::element vis_elem;
    if (root.at_key("vision_config").get(vis_elem) == simdjson::SUCCESS) {
        auto& vc = cfg.vision;
        vc.enabled = true;
        read_int64(vis_elem, "hidden_size", vc.hidden_size);
        read_int64(vis_elem, "intermediate_size", vc.intermediate_size);
        read_int64(vis_elem, "num_attention_heads", vc.num_attention_heads);
        read_int64(vis_elem, "num_key_value_heads", vc.num_key_value_heads);
        read_int64(vis_elem, "head_dim", vc.head_dim);
        read_int64(vis_elem, "num_hidden_layers", vc.num_hidden_layers);
        read_int64(vis_elem, "patch_size", vc.patch_size);
        read_int64(vis_elem, "pooling_kernel_size", vc.pooling_kernel_size);
        read_int64(vis_elem, "position_embedding_size",
                   vc.position_embedding_size);
        read_float(vis_elem, "rms_norm_eps", vc.rms_norm_eps);

        spec.vision.enabled = true;
        spec.vision.image_token_id = static_cast<int>(cfg.image_token_id);
    }
}

void parse_diffusion_gemma_generation_config(const std::string& model_dir,
                                             ModelSpec& spec) {
    auto& cfg = spec.diffusion_gemma;
    const std::string text = read_text_file(model_dir + "/generation_config.json");
    if (text.empty()) return;

    try {
        simdjson::dom::parser parser;
        simdjson::dom::element root = parser.parse(text);

        read_int64(root, "max_denoising_steps", cfg.max_denoising_steps);
        read_float(root, "t_min", cfg.t_min);
        read_float(root, "t_max", cfg.t_max);
        read_float(root, "confidence_threshold", cfg.confidence_threshold);
        read_int64(root, "stability_threshold", cfg.stability_threshold);
        read_int64(root, "max_new_tokens", cfg.default_max_new_tokens);
        read_int64_array(root, "eos_token_id", cfg.eos_token_ids);

        simdjson::dom::element sampler_elem;
        if (root.at_key("sampler_config").get(sampler_elem) == simdjson::SUCCESS) {
            read_float(sampler_elem, "entropy_bound", cfg.entropy_bound);
        }
    } catch (const std::exception&) {
        // Non-fatal: generation config defaults remain.
    }
}

void parse_muse_glimmer_generation_config(const std::string& model_dir,
                                          ModelSpec& spec) {
    auto& cfg = spec.muse_glimmer;
    const std::string text = read_text_file(model_dir + "/generation_config.json");
    if (text.empty()) return;

    try {
        simdjson::dom::parser parser;
        simdjson::dom::element root = parser.parse(text);

        std::vector<int> generation_eos;
        if (!read_int64_array(root, "eos_token_id", generation_eos)) {
            return;
        }
        for (int id : generation_eos) {
            if (id < 0) continue;
            if (std::find(cfg.eos_token_ids.begin(), cfg.eos_token_ids.end(), id) ==
                cfg.eos_token_ids.end()) {
                cfg.eos_token_ids.push_back(id);
            }
        }
    } catch (const std::exception&) {
        // Non-fatal: config.json eos_token_id remains the stop set.
    }
}

void parse_muse_glimmer(simdjson::dom::element root, ModelSpec& spec) {
    spec.family = ModelFamily::MuseGlimmer;
    auto& cfg = spec.muse_glimmer;

    simdjson::dom::element tc = root;
    simdjson::dom::element text_elem;
    if (root.at_key("text_config").get(text_elem) == simdjson::SUCCESS &&
        text_elem.is_object()) {
        tc = text_elem;
    }

    read_int64(tc, "hidden_size", cfg.hidden_size);
    read_int64(tc, "intermediate_size", cfg.intermediate_size);
    read_int64(tc, "num_hidden_layers", cfg.num_hidden_layers);
    read_int64(tc, "num_attention_heads", cfg.num_attention_heads);
    read_int64(tc, "num_key_value_heads", cfg.num_key_value_heads);
    read_int64(tc, "head_dim", cfg.head_dim);
    read_int64(tc, "vocab_size", cfg.vocab_size);
    read_int64(tc, "max_position_embeddings", cfg.max_position_embeddings);
    read_int64(tc, "sliding_window", cfg.sliding_window);
    read_float(tc, "rms_norm_eps", cfg.rms_norm_eps);
    read_float(tc, "post_norm_eps", cfg.post_norm_eps);
    read_float(tc, "output_multiplier", cfg.output_multiplier);
    read_float(tc, "final_logit_softcapping", cfg.final_logit_softcapping);
    read_bool(tc, "attention_bias", cfg.attention_bias);
    read_bool(tc, "tie_word_embeddings", cfg.tie_word_embeddings);
    read_bool(tc, "gated_attention", cfg.gated_attention);
    read_int64(tc, "bos_token_id", cfg.bos_token_id);
    read_int64(tc, "eos_token_id", cfg.eos_token_id);
    read_int64(tc, "pad_token_id", cfg.pad_token_id);

    // Normalize qk_scale_factor across raw native (~43.78) vs pre-folded HF (~3.87)
    float explicit_scale_q = 0.0f;
    if (read_float(tc, "scale_query_by", explicit_scale_q) && explicit_scale_q > 0.0f) {
        cfg.qk_scale_factor = explicit_scale_q;
    } else if (read_float(tc, "qk_scale_factor", cfg.qk_scale_factor)) {
        const float sqrt_hd = std::sqrt(static_cast<float>(std::max(1, cfg.head_dim)));
        if (cfg.qk_scale_factor >= sqrt_hd) {
            cfg.qk_scale_factor /= sqrt_hd;
        }
    }

    read_float(tc, "rope_theta", cfg.rope_theta);
    simdjson::dom::element rp_elem;
    if (tc.at_key("rope_parameters").get(rp_elem) == simdjson::SUCCESS && rp_elem.is_object()) {
        read_float(rp_elem, "rope_theta", cfg.rope_theta);
    }

    cfg.eos_token_ids.clear();
    auto append_unique_eos = [&](int id) {
        if (id < 0) return;
        if (std::find(cfg.eos_token_ids.begin(), cfg.eos_token_ids.end(), id) == cfg.eos_token_ids.end()) {
            cfg.eos_token_ids.push_back(id);
        }
    };
    std::vector<int> top_eos, tc_eos;
    if (read_int64_array(root, "eos_token_id", top_eos)) {
        for (int id : top_eos) append_unique_eos(id);
    }
    if (read_int64_array(tc, "eos_token_id", tc_eos)) {
        for (int id : tc_eos) append_unique_eos(id);
    }

    cfg.layer_types.clear();
    simdjson::dom::element lt_elem;
    if (tc.at_key("layer_types").get(lt_elem) == simdjson::SUCCESS && lt_elem.is_array()) {
        for (auto item : lt_elem.get_array()) {
            std::string_view sv;
            if (item.get_string().get(sv) == simdjson::SUCCESS) {
                cfg.layer_types.emplace_back(sv);
            }
        }
    }
    if (static_cast<int>(cfg.layer_types.size()) != cfg.num_hidden_layers) {
        cfg.layer_types.clear();
        for (int i = 0; i < cfg.num_hidden_layers; ++i) {
            cfg.layer_types.push_back((i % 4 == 3) ? "full_attention" : "sliding_attention");
        }
    }

    cfg.layer_rope_theta.clear();
    simdjson::dom::element lrt_elem;
    if (tc.at_key("layer_rope_theta").get(lrt_elem) == simdjson::SUCCESS && lrt_elem.is_array()) {
        for (auto item : lrt_elem.get_array()) {
            double dv = 0.0;
            int64_t iv = 0;
            if (item.get_double().get(dv) == simdjson::SUCCESS) {
                cfg.layer_rope_theta.push_back(static_cast<float>(dv));
            } else if (item.get_int64().get(iv) == simdjson::SUCCESS) {
                cfg.layer_rope_theta.push_back(static_cast<float>(iv));
            }
        }
    }
    if (static_cast<int>(cfg.layer_rope_theta.size()) != cfg.num_hidden_layers) {
        cfg.layer_rope_theta.clear();
        for (int i = 0; i < cfg.num_hidden_layers; ++i) {
            cfg.layer_rope_theta.push_back(cfg.is_sliding_layer(i) ? cfg.rope_theta : 0.0f);
        }
    }

    simdjson::dom::element vis_elem;
    if (root.at_key("vision_config").get(vis_elem) == simdjson::SUCCESS &&
        vis_elem.is_object()) {
        auto& vc = spec.vision;
        vc.enabled = true;
        read_int64(vis_elem, "hidden_size", vc.hidden_size);
        read_int64(vis_elem, "intermediate_size", vc.intermediate_size);
        read_int64(vis_elem, "num_attention_heads", vc.num_heads);
        read_int64(vis_elem, "num_hidden_layers", vc.depth);
        read_int64(vis_elem, "patch_size", vc.patch_size);
        read_int64(vis_elem, "patch_temporal", vc.temporal_patch_size);
        read_int64(vis_elem, "merge_size", vc.spatial_merge_size);
        read_int64(vis_elem, "max_position_embeddings", vc.max_position_embeddings);
        read_int64(vis_elem, "pos_emb_height", vc.pos_emb_height);
        read_int64(vis_elem, "pos_emb_width", vc.pos_emb_width);
        read_int64(vis_elem, "video_compression_ratio", vc.video_compression_ratio);
        read_float(vis_elem, "layer_norm_eps", vc.layer_norm_eps);
        read_bool(vis_elem, "use_ij_pos_encoding", vc.use_ij_pos_encoding);

        simdjson::dom::element vis_rope_elem;
        if (vis_elem.at_key("rope_parameters").get(vis_rope_elem) == simdjson::SUCCESS &&
            vis_rope_elem.is_object()) {
            read_float(vis_rope_elem, "rope_theta", vc.rope_theta);
        }

        vc.layer_types.clear();
        simdjson::dom::element vlt_elem;
        if (vis_elem.at_key("layer_types").get(vlt_elem) == simdjson::SUCCESS &&
            vlt_elem.is_array()) {
            for (auto item : vlt_elem.get_array()) {
                std::string_view sv;
                if (item.get_string().get(sv) == simdjson::SUCCESS) {
                    vc.layer_types.emplace_back(sv);
                }
            }
        }
        if (vc.layer_types.empty() && vc.depth > 0) {
            vc.layer_types.reserve(static_cast<size_t>(vc.depth));
            for (int i = 0; i < vc.depth; ++i) {
                const bool full = (i + 1 == vc.depth) || ((i + 1) % 4 == 0);
                vc.layer_types.push_back(full ? "full_attention" : "window_attention");
            }
        }

        read_int64(root, "out_hidden_size", vc.out_hidden_size);
        read_int64(root, "projector_hidden_size", vc.projector_hidden_size);
        read_int64(root, "image_token_id", vc.image_token_id);
        read_int64(root, "video_token_id", vc.video_token_id);
    }
}

void parse_dory2(simdjson::dom::element root, ModelSpec& spec) {
    spec.family = ModelFamily::Dory2;
    auto& cfg = spec.dory2;

    read_int64(root, "hidden_size", cfg.hidden_size);
    read_int64(root, "intermediate_size", cfg.intermediate_size);
    read_int64(root, "head_dim", cfg.head_dim);
    read_int64(root, "num_hidden_layers", cfg.num_hidden_layers);
    read_int64(root, "num_attention_heads", cfg.num_attention_heads);
    read_int64(root, "num_key_value_heads", cfg.num_key_value_heads);
    read_float(root, "rms_norm_eps", cfg.rms_norm_eps);
    read_int64(root, "vocab_size", cfg.vocab_size);
    read_bool(root, "tie_word_embeddings", cfg.tie_word_embeddings);
    read_int64(root, "max_position_embeddings", cfg.max_position_embeddings);

    read_int64(root, "linear_num_value_heads", cfg.linear_num_value_heads);
    read_int64(root, "linear_value_head_dim", cfg.linear_value_head_dim);
    read_int64(root, "linear_num_key_heads", cfg.linear_num_key_heads);
    read_int64(root, "linear_key_head_dim", cfg.linear_key_head_dim);
    read_int64(root, "linear_conv_kernel_dim", cfg.linear_conv_kernel_dim);
    read_int64(root, "linear_num_householder", cfg.linear_num_householder);

    read_int64(root, "n_input_layers", cfg.n_input_layers);
    read_int64(root, "n_recurrent_layers", cfg.n_recurrent_layers);
    read_int64(root, "n_output_layers", cfg.n_output_layers);
    read_int64(root, "n_recurrent_loops", cfg.n_recurrent_loops);
    read_int64(root, "loop_conditioning_hidden_size", cfg.loop_conditioning_hidden_size);
    read_int64(root, "loop_conditioning_max_loops", cfg.loop_conditioning_max_loops);
    read_int64(root, "loop_adapter_rank", cfg.loop_adapter_rank);
    read_bool(root, "loop_input_mixing", cfg.loop_input_mixing);
    cfg.recurrent_kv_cache_mode =
        read_string(root, "recurrent_kv_cache_mode", cfg.recurrent_kv_cache_mode);

    read_int64(root, "bos_token_id", cfg.bos_token_id);
    read_int64(root, "eos_token_id", cfg.eos_token_id);

    std::vector<std::string> layer_types;
    for (const char* key : {"layer_types", "block_types"}) {
        simdjson::dom::element lt_elem;
        if (root.at_key(key).get(lt_elem) == simdjson::SUCCESS && lt_elem.is_array()) {
            for (auto item : lt_elem.get_array()) {
                std::string_view sv;
                if (item.get_string().get(sv) == simdjson::SUCCESS) layer_types.emplace_back(sv);
            }
            if (!layer_types.empty()) break;
        }
    }
    std::string pattern;
    pattern.reserve(layer_types.size());
    for (const auto& t : layer_types) {
        if (t == "linear_attention") pattern.push_back('M');
        else if (t == "full_attention") pattern.push_back('*');
        else if (t == "mlp") pattern.push_back('-');
        else pattern.push_back('?');
    }
    cfg.layer_pattern = pattern;
}

void parse_mistral_large5(simdjson::dom::element root, ModelSpec& spec) {
    spec.family = ModelFamily::MistralLarge5;
    auto& cfg = spec.mistral_large5;

    simdjson::dom::element tc = root;
    simdjson::dom::element text_elem;
    if (root.at_key("text_config").get(text_elem) == simdjson::SUCCESS &&
        text_elem.is_object()) {
        tc = text_elem;
    }

    read_int64(tc, "hidden_size", cfg.hidden_size);
    read_int64(tc, "intermediate_size", cfg.intermediate_size);
    read_int64(tc, "head_dim", cfg.head_dim);
    read_int64(tc, "num_hidden_layers", cfg.num_hidden_layers);
    read_int64(tc, "num_attention_heads", cfg.num_attention_heads);
    read_int64(tc, "num_key_value_heads", cfg.num_key_value_heads);
    read_float(tc, "rms_norm_eps", cfg.rms_norm_eps);
    read_int64(tc, "vocab_size", cfg.vocab_size);
    read_bool(tc, "tie_word_embeddings", cfg.tie_word_embeddings);
    read_int64(tc, "max_position_embeddings", cfg.max_position_embeddings);
    cfg.hybrid_layer_pattern = read_string(tc, "hybrid_layer_pattern", cfg.hybrid_layer_pattern);
    read_float(tc, "activation_tanh_clamp_scale", cfg.activation_tanh_clamp_scale);
    read_bool(tc, "unemb_logits_in_fp32", cfg.unemb_logits_in_fp32);
    read_int64(tc, "num_residual_streams", cfg.num_residual_streams);
    read_float(tc, "wide_residual_max_forget", cfg.wide_residual_max_forget);

    read_int64(tc, "linear_num_key_heads", cfg.linear_num_key_heads);
    read_int64(tc, "linear_num_value_heads", cfg.linear_num_value_heads);
    read_int64(tc, "linear_key_head_dim", cfg.linear_key_head_dim);
    read_int64(tc, "linear_value_head_dim", cfg.linear_value_head_dim);
    read_int64(tc, "linear_conv_kernel_dim", cfg.linear_conv_kernel_dim);
    read_int64(tc, "linear_num_householder", cfg.linear_num_householder);
    simdjson::dom::element lb_elem;
    if (tc.at_key("linear_decay_lower_bound").get(lb_elem) == simdjson::SUCCESS && !lb_elem.is_null()) {
        double dv = 0.0;
        int64_t iv = 0;
        if (lb_elem.get_double().get(dv) == simdjson::SUCCESS) {
            cfg.has_linear_decay_lower_bound = true;
            cfg.linear_decay_lower_bound = static_cast<float>(dv);
        } else if (lb_elem.get_int64().get(iv) == simdjson::SUCCESS) {
            cfg.has_linear_decay_lower_bound = true;
            cfg.linear_decay_lower_bound = static_cast<float>(iv);
        }
    }

    read_int64(tc, "index_topk", cfg.index_topk);
    read_int64(tc, "index_n_heads", cfg.index_n_heads);
    read_int64(tc, "index_head_dim", cfg.index_head_dim);
    read_float(tc, "indexer_norm_eps", cfg.indexer_norm_eps);

    read_int64(tc, "n_routed_experts", cfg.n_routed_experts);
    read_int64(tc, "n_shared_experts", cfg.n_shared_experts);
    read_int64(tc, "num_experts_per_tok", cfg.num_experts_per_tok);
    read_float(tc, "routed_scaling_factor", cfg.routed_scaling_factor);
    read_int64(tc, "moe_intermediate_size", cfg.moe_intermediate_size);
    read_int64(tc, "moe_latent_size", cfg.moe_latent_size);
    cfg.router_bias_space = read_string(tc, "router_bias_space", cfg.router_bias_space);
    read_bool(tc, "norm_topk_prob", cfg.norm_topk_prob);

    read_int64(root, "bos_token_id", cfg.bos_token_id);
    read_int64(tc, "bos_token_id", cfg.bos_token_id);
    read_int64(root, "eos_token_id", cfg.eos_token_id);
    read_int64(tc, "eos_token_id", cfg.eos_token_id);

    std::vector<std::string> layer_types;
    std::vector<std::string> ffn_types;
    std::vector<std::string> idx_pat;

    simdjson::dom::element lt_elem;
    if (tc.at_key("layer_types").get(lt_elem) == simdjson::SUCCESS && lt_elem.is_array()) {
        for (auto item : lt_elem.get_array()) {
            std::string_view sv;
            if (item.get_string().get(sv) == simdjson::SUCCESS) layer_types.emplace_back(sv);
        }
    }
    simdjson::dom::element ft_elem;
    if (tc.at_key("ffn_layer_types").get(ft_elem) == simdjson::SUCCESS && ft_elem.is_array()) {
        for (auto item : ft_elem.get_array()) {
            std::string_view sv;
            if (item.get_string().get(sv) == simdjson::SUCCESS) ffn_types.emplace_back(sv);
        }
    }
    if (layer_types.empty() || ffn_types.size() != layer_types.size()) {
        layer_types.clear();
        ffn_types.clear();
        for (char ch : cfg.hybrid_layer_pattern) {
            if (ch == 'M') {
                layer_types.emplace_back("linear_attention");
                ffn_types.emplace_back("none");
            } else if (ch == '*') {
                layer_types.emplace_back("full_attention");
                ffn_types.emplace_back("none");
            } else if (ch == '-' && !ffn_types.empty()) {
                ffn_types.back() = "dense";
            } else if (ch == 'E' && !ffn_types.empty()) {
                ffn_types.back() = "moe";
            }
        }
    }
    simdjson::dom::element ip_elem;
    if (tc.at_key("index_topk_pattern").get(ip_elem) == simdjson::SUCCESS && ip_elem.is_array()) {
        for (auto item : ip_elem.get_array()) {
            std::string_view sv;
            if (item.get_string().get(sv) == simdjson::SUCCESS) idx_pat.emplace_back(sv);
        }
    }

    cfg.blocks.clear();
    cfg.blocks.reserve(layer_types.size());
    for (size_t i = 0; i < layer_types.size(); ++i) {
        MistralLarge5BlockSpec b;
        b.block_idx = static_cast<int>(i);
        b.mixer_type = layer_types[i];
        b.ffn_type = (i < ffn_types.size()) ? ffn_types[i] : "none";
        b.has_indexer = (i < idx_pat.size()) ? (idx_pat[i] == "F") : (b.mixer_type == "full_attention");
        cfg.blocks.push_back(std::move(b));
    }
    cfg.num_hidden_layers = static_cast<int>(cfg.blocks.size());

    if (!spec.quantization.enabled()) {
        spec.quantization.quant_method = "mlx_mxfp4";
        spec.quantization.mode = "mxfp4";
        spec.quantization.bits = 4;
        spec.quantization.group_size = 32;
        spec.quantization.load_in_4bit = true;
    }
}

} // namespace

bool load_from_dir(const std::string& model_dir,
                   ModelSpec& spec,
                   std::string* error_message) {
    std::string path = model_dir + "/config.json";
    std::string text = read_text_file(path);
    if (text.empty()) {
        set_error(error_message, "config.json not found or empty: " + path);
        return false;
    }

    try {
        simdjson::dom::parser parser;
        simdjson::dom::element root = parser.parse(text);

        std::string_view architecture;
        if (root.at_key("architecture").get(architecture) == simdjson::SUCCESS &&
            architecture == "voxcpm2") {
            spec.model_type = "voxcpm2";
            spec.family = ModelFamily::VoxCPM2;
            parse_quantization(root, spec);
            return true;
        }

        spec.model_type = read_string(root, "model_type", "qwen3");
        parse_quantization(root, spec);
        if (spec.model_type == "yolo26") {
            if (!parse_yolo26(root, spec, error_message)) return false;
            const std::string manifest_text = read_text_file(model_dir + "/manifest.json");
            if (manifest_text.empty()) {
                set_error(error_message, "YOLO26 manifest.json not found or empty");
                return false;
            }
            simdjson::dom::parser manifest_parser;
            simdjson::dom::element manifest = manifest_parser.parse(manifest_text);
            int manifest_version = 0;
            int manifest_classes = 0;
            const std::string manifest_format = read_string(manifest, "format");
            const std::string manifest_scale = read_string(manifest, "scale");
            const std::string manifest_topology = read_string(manifest, "topology_sha256");
            read_int64(manifest, "format_version", manifest_version);
            read_int64(manifest, "num_classes", manifest_classes);
            if (manifest_format != "aila-yolo26-conversion" || manifest_version != 1 ||
                manifest_scale != spec.yolo26.scale || manifest_classes != spec.yolo26.num_classes ||
                manifest_topology != spec.yolo26.topology_sha256) {
                set_error(error_message, "YOLO26 manifest does not match config.json");
                return false;
            }
            return true;
        } else if (spec.model_type == "qwen3_asr") {
            parse_qwen3_asr(root, spec);
        } else if (spec.model_type == "qwen3_tts") {
            parse_qwen3_tts(root, spec);
        } else if (spec.model_type == "qwen4_exp" || spec.model_type == "qwen4_exp_text" ||
                   spec.model_type == "qwen4_moe" || spec.model_type == "qwen4_moe_text") {
            parse_qwen4exp(root, spec);
        } else if (spec.model_type == "qwen3_5" || spec.model_type == "qwen3_5_text") {
            parse_qwen35(root, spec);
        } else if (spec.model_type == "diffusion_gemma") {
            parse_diffusion_gemma(root, spec);
            parse_diffusion_gemma_generation_config(model_dir, spec);
        } else if (spec.model_type == "muse_glimmer" || spec.model_type == "muse_glimmer_text") {
            parse_muse_glimmer(root, spec);
            parse_muse_glimmer_generation_config(model_dir, spec);
        } else if (spec.model_type == "mistral_large5" || spec.model_type == "mistral_large5_text") {
            parse_mistral_large5(root, spec);
        } else if (spec.model_type == "dory2") {
            parse_dory2(root, spec);
        } else {
            parse_qwen3_dense(root, spec);
        }
        return true;
    } catch (const std::exception& e) {
        set_error(error_message, std::string("parse config.json failed: ") + e.what());
        return false;
    }
}

bool ValidateModelSpecForLoad(const ModelSpec& spec,
                              const ModelQuantValidationOptions& options,
                              std::string* error) {
    if (spec.family == ModelFamily::Unknown) {
        set_error(error, "unsupported model family: " + spec.model_type);
        return false;
    }

    if (!spec.is_quantized()) {
        switch (spec.family) {
            case ModelFamily::Qwen3Dense:
            case ModelFamily::Dory2:
            case ModelFamily::Qwen3ASR:
            case ModelFamily::Qwen3ForceAligner:
            case ModelFamily::Qwen3TTS:
            case ModelFamily::VoxCPM2:
            case ModelFamily::Yolo26:
                return true;
            case ModelFamily::Qwen35Hybrid:
                if (!is_supported_qwen35_hybrid_text_spec(spec.qwen35_text)) {
                    set_error(error, "Qwen3.5 hybrid currently supports only the exact supported hybrid specs");
                    return false;
                }
                return true;
            case ModelFamily::Qwen4Exp:
                set_error(error, "Qwen4Exp requires bitsandbytes 4-bit NF4 or MLX affine 4-bit (group_size=64) weights");
                return false;
            case ModelFamily::MuseGlimmer:
                set_error(error, "MuseGlimmer requires MLX affine 4-bit (group_size=64), bitsandbytes NF4, or aila_int4sym weights");
                return false;
            case ModelFamily::MistralLarge5:
                set_error(error, "MistralLarge5 requires MLX MXFP4 weights");
                return false;
            case ModelFamily::DiffusionGemma:
                set_error(error, "DiffusionGemma requires bitsandbytes 4-bit NF4 weights");
                return false;
            case ModelFamily::Unknown:
            default:
                set_error(error, "unsupported model family: " + spec.model_type);
                return false;
        }
    }

    const auto& quant = spec.quantization;

    if (spec.is_mlx_affine()) {
        if (quant.bits != 2 && quant.bits != 3 && quant.bits != 4 &&
            quant.bits != 5 && quant.bits != 6 && quant.bits != 8) {
            set_error(error, "MLX affine quantization supports only 2/3/4/5/6/8-bit weights");
            return false;
        }
        if (quant.group_size != 32 && quant.group_size != 64 && quant.group_size != 128) {
            set_error(error, "MLX affine quantization supports only group_size 32, 64, or 128");
            return false;
        }
        if (spec.family == ModelFamily::Qwen3Dense) {
            return true;
        }
        if (spec.family == ModelFamily::Qwen35Hybrid) {
            if (!is_supported_qwen35_hybrid_text_spec(spec.qwen35_text)) {
                set_error(error, "Qwen3.5 MLX affine currently supports only the exact supported hybrid specs");
                return false;
            }
            if (!options.allowQwen35LinearDelta) {
                set_error(error, "Qwen3.5 MLX affine requires AILA_Q35_LINEAR_DELTA=1");
                return false;
            }
            return true;
        }
        if (spec.family == ModelFamily::Qwen4Exp) {
            if (quant.bits != 4 || quant.group_size != 64) {
                set_error(error, "Qwen4Exp MLX affine currently supports only 4-bit group_size=64 weights");
                return false;
            }
            if (!is_exact_qwen4exp_text_spec(spec.qwen4exp_text)) {
                set_error(error, "Qwen4Exp MLX affine currently supports only the exact supported hybrid specs");
                return false;
            }
            return true;
        }
        if (spec.family == ModelFamily::MuseGlimmer) {
            if (quant.bits != 4 || quant.group_size != 64) {
                set_error(error, "MuseGlimmer MLX affine currently supports only 4-bit group_size=64 weights");
                return false;
            }
            return true;
        }
        if (spec.family == ModelFamily::Dory2) {
            if (quant.group_size != 64) {
                set_error(error, "Dory2 MLX affine currently supports only group_size=64 weights");
                return false;
            }
            return true;
        }
        set_error(error, "MLX affine quantization is currently supported only for Qwen3 dense, Qwen3.5 hybrid, Qwen4Exp, MuseGlimmer, and Dory2 models");
        return false;
    }

    if (spec.is_mlx_mxfp4()) {
        if (spec.family == ModelFamily::MistralLarge5) {
            return true;
        }
        set_error(error, "MLX MXFP4 quantization is currently supported only for MistralLarge5 models");
        return false;
    }

    if (quant.quant_method == "aila_int4sym") {
        if (spec.family == ModelFamily::MuseGlimmer) {
            return true;
        }
        set_error(error, "aila_int4sym quantization is currently supported only for MuseGlimmer models");
        return false;
    }

    if (!spec.is_bitsandbytes_4bit()) {
        set_error(error, "Only bitsandbytes 4-bit and MLX affine 2/3/4/5/6/8-bit checkpoints are supported in the quantized path");
        return false;
    }
    if (quant.bnb_4bit_quant_type != "nf4") {
        set_error(error, "Only bitsandbytes NF4 checkpoints are supported");
        return false;
    }
    if (!quant.bnb_4bit_quant_storage.empty() &&
        quant.bnb_4bit_quant_storage != "uint8") {
        set_error(error, "Only bitsandbytes uint8 packed storage is supported");
        return false;
    }
    const bool allow_bf16_compute =
        (spec.family == ModelFamily::DiffusionGemma ||
         spec.family == ModelFamily::Qwen4Exp ||
         spec.family == ModelFamily::Qwen35Hybrid ||
         spec.family == ModelFamily::MuseGlimmer) &&
        quant.bnb_4bit_compute_dtype == "bfloat16";
    if (quant.bnb_4bit_compute_dtype != "float16" && !allow_bf16_compute) {
        set_error(error, "On XPU, quantized bitsandbytes checkpoints must use bnb_4bit_compute_dtype=float16");
        return false;
    }

    if (spec.family == ModelFamily::Qwen3Dense ||
        spec.family == ModelFamily::Qwen3ASR ||
        spec.family == ModelFamily::Qwen3ForceAligner) {
        return true;
    }
    if (spec.family == ModelFamily::Qwen35Hybrid) {
        if (!is_supported_qwen35_hybrid_text_spec(spec.qwen35_text)) {
            set_error(error, "Qwen3.5 bitsandbytes v1 currently supports only the exact supported hybrid specs");
            return false;
        }
        if (!options.allowQwen35LinearDelta) {
            set_error(error, "Qwen3.5 bitsandbytes v1 requires AILA_Q35_LINEAR_DELTA=1");
            return false;
        }
        return true;
    }
    if (spec.family == ModelFamily::Qwen4Exp) {
        if (!is_exact_qwen4exp_text_spec(spec.qwen4exp_text)) {
            set_error(error, "Qwen4Exp bitsandbytes v1 currently supports only the exact supported hybrid specs");
            return false;
        }
        return true;
    }
    if (spec.family == ModelFamily::DiffusionGemma ||
        spec.family == ModelFamily::MuseGlimmer) {
        return true;
    }
    set_error(error, "bitsandbytes quantized inference is currently supported only for Qwen3 dense, Qwen3.5 hybrid, Qwen4Exp, MuseGlimmer, DiffusionGemma, Qwen3ASR, and Qwen3ForceAligner models");
    return false;
}

bool ValidateSharedModelSpec(const ModelSpec& spec,
                             ModelFamily expectedFamily,
                             bool denseWeights,
                             const ModelQuantValidationOptions& options,
                             std::string* error) {
    if (spec.family != expectedFamily) {
        const bool hybrid = expectedFamily == ModelFamily::Qwen35Hybrid;
        const bool qwen4exp = expectedFamily == ModelFamily::Qwen4Exp;
        const bool museGlimmer = expectedFamily == ModelFamily::MuseGlimmer;
        const bool mistralLarge5 = expectedFamily == ModelFamily::MistralLarge5;
        const bool dory2 = expectedFamily == ModelFamily::Dory2;
        const bool diffusionGemma = expectedFamily == ModelFamily::DiffusionGemma;
        set_error(error,
            denseWeights
                ? (hybrid ? "This shared-model loader requires unquantized Qwen3.5 Hybrid BF16"
                          : dory2 ? "This shared-model loader requires unquantized Dory2 BF16"
                          : "This shared-model loader requires unquantized Qwen3 BF16")
                : (hybrid ? "This shared-model loader requires Qwen3.5 Hybrid NF4 or MLX affine"
                          : qwen4exp ? "This shared-model loader requires Qwen4Exp NF4 or MLX 4-bit"
                          : museGlimmer ? "This shared-model loader requires MuseGlimmer MLX 4-bit (group_size=64), BNB NF4, or aila_int4sym"
                          : dory2 ? "This shared-model loader requires Dory2 MLX affine (group_size=64)"
                          : mistralLarge5 ? "This shared-model loader requires MistralLarge5 MXFP4"
                          : diffusionGemma ? "This shared-model loader requires DiffusionGemma NF4"
                          : "This shared-model loader requires Qwen3 NF4 or MLX affine"));
        return false;
    }
    if (denseWeights && spec.is_quantized()) {
        set_error(error,
            expectedFamily == ModelFamily::Qwen35Hybrid
                ? "This shared-model loader requires unquantized Qwen3.5 Hybrid BF16"
                : expectedFamily == ModelFamily::Dory2
                    ? "This shared-model loader requires unquantized Dory2 BF16"
                    : "This shared-model loader requires unquantized weights");
        return false;
    }
    if (!denseWeights && !spec.is_quantized()) {
        set_error(error,
            expectedFamily == ModelFamily::Qwen35Hybrid
                ? "This shared-model loader requires Qwen3.5 Hybrid NF4 or MLX affine"
                : expectedFamily == ModelFamily::Qwen4Exp
                    ? "This shared-model loader requires Qwen4Exp NF4 or MLX 4-bit"
                    : expectedFamily == ModelFamily::MuseGlimmer
                        ? "This shared-model loader requires MuseGlimmer MLX 4-bit (group_size=64), BNB NF4, or aila_int4sym"
                        : expectedFamily == ModelFamily::Dory2
                            ? "This shared-model loader requires Dory2 MLX affine (group_size=64)"
                            : expectedFamily == ModelFamily::MistralLarge5
                                ? "This shared-model loader requires MistralLarge5 MXFP4"
                                : expectedFamily == ModelFamily::DiffusionGemma
                                    ? "This shared-model loader requires DiffusionGemma NF4"
                                    : "This shared-model loader requires quantized weights");
        return false;
    }
    if (expectedFamily == ModelFamily::Qwen35Hybrid && !options.allowQwen35LinearDelta) {
        set_error(error, "Qwen3.5 shared sessions require AILA_Q35_LINEAR_DELTA=1");
        return false;
    }
    return ValidateModelSpecForLoad(spec, options, error);
}

bool ClassifyValidatedModelSpec(const ModelSpec& spec,
                                const ModelQuantValidationOptions& options,
                                QuantizationTier* tier,
                                std::string* detail) {
    std::string validationError;
    if (!ValidateModelSpecForLoad(spec, options, &validationError)) {
        if (tier) *tier = QuantizationTier::None;
        set_error(detail, validationError);
        return false;
    }

    QuantizationTier resolvedTier = QuantizationTier::Unquantized;
    if (spec.is_quantized()) {
        if (spec.is_bitsandbytes_4bit()) {
            resolvedTier = QuantizationTier::BnbNf4;
        } else if (spec.is_mlx_affine()) {
            resolvedTier = QuantizationTier::MlxAffine;
        } else if (spec.is_mlx_mxfp4()) {
            resolvedTier = QuantizationTier::MlxMxfp4;
        } else if (spec.quantization.quant_method == "aila_int4sym") {
            resolvedTier = QuantizationTier::AilaInt4Sym;
        } else {
            if (tier) *tier = QuantizationTier::None;
            set_error(detail, "unsupported quantization format");
            return false;
        }
    }

    if (tier) *tier = resolvedTier;
    if (detail) {
        switch (spec.family) {
            case ModelFamily::Qwen3Dense:
                if (resolvedTier == QuantizationTier::BnbNf4) {
                    *detail = "model_type=" + spec.model_type + ", bnb_nf4";
                } else if (resolvedTier == QuantizationTier::MlxAffine) {
                    *detail = "model_type=" + spec.model_type + ", mlx_affine_" +
                              std::to_string(spec.quantization.bits) + "bit";
                } else {
                    *detail = "model_type=" + spec.model_type + ", bf16";
                }
                break;
            case ModelFamily::Qwen35Hybrid:
                if (resolvedTier == QuantizationTier::BnbNf4) {
                    *detail = "model_type=" + spec.model_type + ", bnb_nf4" +
                              (spec.has_vision() ? ", vision" : "");
                } else if (resolvedTier == QuantizationTier::MlxAffine) {
                    *detail = "model_type=" + spec.model_type + ", mlx_affine_" +
                              std::to_string(spec.quantization.bits) + "bit" +
                              (spec.has_vision() ? ", vision" : "");
                } else {
                    *detail = "model_type=" + spec.model_type + ", bf16" +
                              (spec.has_vision() ? ", vision" : "");
                }
                break;
            case ModelFamily::Qwen4Exp:
                if (resolvedTier == QuantizationTier::BnbNf4) {
                    *detail = "model_type=" + spec.model_type + ", bnb_nf4" +
                              (spec.has_vision() ? ", vision" : "");
                } else {
                    *detail = "model_type=" + spec.model_type + ", mlx_affine_4bit";
                }
                break;
            case ModelFamily::MuseGlimmer:
                if (resolvedTier == QuantizationTier::AilaInt4Sym) {
                    *detail = "model_type=" + spec.model_type + ", aila_int4sym" +
                              (spec.has_vision() ? ", vision (opt-in via -Vision / AILA_MUSE_VISION=1)" : "");
                } else if (resolvedTier == QuantizationTier::BnbNf4) {
                    *detail = "model_type=" + spec.model_type + ", bnb_nf4" +
                              (spec.has_vision() ? ", vision (opt-in via -Vision / AILA_MUSE_VISION=1)" : "");
                } else {
                    *detail = "model_type=" + spec.model_type + ", mlx4_g64";
                }
                break;
            case ModelFamily::MistralLarge5:
                *detail = "model_type=" + spec.model_type + ", mxfp4";
                break;
            case ModelFamily::Dory2:
                if (resolvedTier == QuantizationTier::MlxAffine) {
                    *detail = "model_type=" + spec.model_type + ", mlx_affine_" +
                              std::to_string(spec.quantization.bits) + "bit";
                } else {
                    *detail = "model_type=" + spec.model_type + ", bf16";
                }
                break;
            case ModelFamily::DiffusionGemma:
                *detail = "model_type=" + spec.model_type + ", bnb_nf4" +
                          (spec.has_vision() ? ", vision" : "");
                break;
            case ModelFamily::Qwen3ASR:
            case ModelFamily::Qwen3ForceAligner:
                *detail = "model_type=" + spec.model_type +
                          (resolvedTier == QuantizationTier::BnbNf4 ? ", bnb_nf4" : "");
                break;
            case ModelFamily::Qwen3TTS:
            case ModelFamily::VoxCPM2:
                *detail = "model_type=" + spec.model_type;
                break;
            case ModelFamily::Yolo26:
                *detail = "yolo26";
                break;
            default:
                *detail = "model_type=" + spec.model_type;
                break;
        }
    }
    return true;
}

} // namespace modelspec
} // namespace aila

namespace aila {
namespace env {
int g_q35_prefill_step_override = -1;
bool g_kv_quant_override = false;
}
}
