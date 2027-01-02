#include "types/Types.hpp"
#include "utils/ModelSpec.hpp"

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

namespace fs = std::filesystem;

namespace {

void expect(bool condition, const std::string& msg) {
    if (!condition) {
        throw std::runtime_error("Test failure: " + msg);
    }
}

bool near(float a, float b, float eps = 1e-6f) {
    return std::fabs(a - b) <= eps;
}

std::string muse_glimmer_sample_config() {
    return R"({
  "architectures": [
    "MuseGlimmerForConditionalGeneration"
  ],
  "dtype": "bfloat16",
  "image_token_id": 200092,
  "video_token_id": 200091,
  "model_type": "muse_glimmer",
  "out_hidden_size": 6144,
  "projector_hidden_act": "gelu",
  "projector_hidden_size": 4096,
  "transformers_version": "5.15.0.dev0",
  "text_config": {
    "attention_bias": false,
    "attention_dropout": 0.0,
    "bos_token_id": 200000,
    "eos_token_id": 200001,
    "final_logit_softcapping": 20.0,
    "head_dim": 128,
    "hidden_activation": "silu",
    "hidden_size": 6656,
    "initializer_range": 0.02,
    "intermediate_size": 19968,
    "layer_rope_theta": [500000.0, 500000.0, 500000.0, 0, 500000.0, 500000.0, 500000.0, 0],
    "layer_types": [
      "sliding_attention",
      "sliding_attention",
      "sliding_attention",
      "full_attention",
      "sliding_attention",
      "sliding_attention",
      "sliding_attention",
      "full_attention"
    ],
    "max_position_embeddings": 1048576,
    "model_type": "muse_glimmer_text",
    "num_attention_heads": 32,
    "num_hidden_layers": 8,
    "num_key_value_heads": 2,
    "output_multiplier": 0.19611613513818404,
    "pad_token_id": 200018,
    "post_norm_eps": 1e-08,
    "qk_scale_factor": 3.87,
    "rms_norm_eps": 1e-05,
    "rope_parameters": {
      "rope_theta": 500000.0,
      "rope_type": "default"
    },
    "sliding_window": 2048,
    "tie_word_embeddings": false,
    "use_cache": true,
    "vocab_size": 202048
  },
  "vision_config": {
    "hidden_act": "gelu",
    "hidden_size": 1536,
    "intermediate_size": 8960,
    "layer_norm_eps": 1e-05,
    "max_position_embeddings": 1024,
    "merge_size": 2,
    "model_type": "muse_glimmer_vision",
    "num_attention_heads": 16,
    "num_hidden_layers": 50,
    "patch_size": 14,
    "patch_temporal": 2,
    "pos_emb_height": 32,
    "pos_emb_width": 32,
    "rope_parameters": {
      "rope_theta": 10000.0,
      "rope_type": "default"
    },
    "use_ij_pos_encoding": true,
    "video_compression_ratio": 4
  },
  "quantization_config": {
    "quant_method": "bitsandbytes",
    "load_in_4bit": true,
    "bnb_4bit_quant_type": "nf4",
    "bnb_4bit_use_double_quant": true,
    "bnb_4bit_compute_dtype": "bfloat16"
  }
})";
}

void test_synthetic_muse_glimmer_modelspec() {
    fs::path temp_dir = fs::temp_directory_path() / "aila_muse_glimmer_modelspec_test";
    fs::remove_all(temp_dir);
    fs::create_directories(temp_dir);

    {
        std::ofstream out(temp_dir / "config.json");
        out << muse_glimmer_sample_config();
    }
    {
        // generation_config.json carries the turn-end token <|eot|> (200008)
        // next to the scalar config.json eos_token_id (200001).
        std::ofstream out(temp_dir / "generation_config.json");
        out << R"({"bos_token_id": 200000, "eos_token_id": [200001, 200008], "pad_token_id": 200018})";
    }

    ModelSpec spec;
    std::string err;
    const bool ok = aila::modelspec::load_from_dir(temp_dir.string(), spec, &err);
    expect(ok, "failed to load config.json: " + err);
    expect(spec.family == ModelFamily::MuseGlimmer, "model family should be MuseGlimmer");
    expect(spec.model_type == "muse_glimmer", "model_type mismatch");

    const auto& cfg = spec.muse_glimmer;
    expect(cfg.hidden_size == 6656, "hidden_size mismatch");
    expect(cfg.intermediate_size == 19968, "intermediate_size mismatch");
    expect(cfg.num_attention_heads == 32, "num_attention_heads mismatch");
    expect(cfg.num_key_value_heads == 2, "num_key_value_heads mismatch");
    expect(cfg.head_dim == 128, "head_dim mismatch");
    expect(cfg.num_hidden_layers == 8, "num_hidden_layers mismatch");
    expect(cfg.vocab_size == 202048, "vocab_size mismatch");
    expect(cfg.max_position_embeddings == 1048576, "max_position_embeddings mismatch");
    expect(cfg.sliding_window == 2048, "sliding_window mismatch");
    expect(near(cfg.rope_theta, 500000.0f, 1.0f), "rope_theta mismatch");
    expect(near(cfg.rms_norm_eps, 1e-5f, 1e-9f), "rms_norm_eps mismatch");
    expect(near(cfg.post_norm_eps, 1e-8f, 1e-12f), "post_norm_eps mismatch");
    expect(near(cfg.qk_scale_factor, 3.87f, 1e-3f), "qk_scale_factor mismatch");
    expect(near(cfg.output_multiplier, 0.19611613513818404f, 1e-6f), "output_multiplier mismatch");
    expect(near(cfg.final_logit_softcapping, 20.0f, 1e-4f), "final_logit_softcapping mismatch");
    expect(cfg.attention_bias == false, "attention_bias mismatch");
    expect(cfg.tie_word_embeddings == false, "tie_word_embeddings mismatch");
    expect(cfg.bos_token_id == 200000, "bos_token_id mismatch");
    expect(cfg.eos_token_id == 200001, "eos_token_id mismatch");
    expect(cfg.pad_token_id == 200018, "pad_token_id mismatch");
    expect(cfg.eos_token_ids.size() == 2 && cfg.eos_token_ids[0] == 200001 && cfg.eos_token_ids[1] == 200008,
           "eos_token_ids should merge config.json and generation_config.json");
    expect(cfg.gated_attention == true, "gated_attention should be true");
    expect(cfg.qk_norm_weightless == true, "qk_norm_weightless should be true");
    expect(cfg.embed_norm_weightless == true, "embed_norm_weightless should be true");
    expect(cfg.layer_types.size() == 8, "layer_types size mismatch");
    expect(cfg.layer_rope_theta.size() == 8, "layer_rope_theta size mismatch");
    expect(cfg.is_sliding_layer(0) == true, "layer 0 should be sliding");
    expect(cfg.is_sliding_layer(3) == false, "layer 3 should be full");
    expect(cfg.has_rope_for_layer(0) == true, "sliding layer should have RoPE");
    expect(cfg.has_rope_for_layer(3) == false, "full layer should be NoPE");

    const auto& vc = spec.vision;
    expect(vc.enabled, "vision should be enabled");
    expect(vc.hidden_size == 1536, "vision hidden_size mismatch");
    expect(vc.intermediate_size == 8960, "vision intermediate_size mismatch");
    expect(vc.depth == 50, "vision depth mismatch");
    expect(vc.num_heads == 16, "vision num_heads mismatch");
    expect(vc.patch_size == 14, "vision patch_size mismatch");
    expect(vc.temporal_patch_size == 2, "vision temporal_patch_size mismatch");
    expect(vc.spatial_merge_size == 2, "vision spatial_merge_size mismatch");
    expect(vc.max_position_embeddings == 1024, "vision max_position_embeddings mismatch");
    expect(vc.pos_emb_height == 32, "vision pos_emb_height mismatch");
    expect(vc.pos_emb_width == 32, "vision pos_emb_width mismatch");
    expect(near(vc.layer_norm_eps, 1e-5f, 1e-9f), "vision layer_norm_eps mismatch");
    expect(near(vc.rope_theta, 10000.0f, 1.0f), "vision rope_theta mismatch");
    expect(vc.use_ij_pos_encoding == true, "vision use_ij_pos_encoding mismatch");
    expect(vc.video_compression_ratio == 4, "vision video_compression_ratio mismatch");
    expect(vc.out_hidden_size == 6144, "vision out_hidden_size mismatch");
    expect(vc.projector_hidden_size == 4096, "vision projector_hidden_size mismatch");
    expect(vc.image_token_id == 200092, "vision image_token_id mismatch");
    expect(vc.video_token_id == 200091, "vision video_token_id mismatch");
    // Default vision pattern (layer_types absent in fixture): window x3 + full, last layer full.
    expect(vc.layer_types.size() == 50, "vision default layer_types size mismatch");
    expect(vc.is_window_layer(0) == true, "vision layer 0 should be window");
    expect(vc.is_window_layer(3) == false, "vision layer 3 should be full");
    expect(vc.is_window_layer(49) == false, "vision last layer should be full");

    expect(spec.quantization.load_in_4bit == true, "load_in_4bit mismatch");
    expect(spec.quantization.bnb_4bit_quant_type == "nf4", "quant_type mismatch");
    expect(spec.quantization.bnb_4bit_use_double_quant == true, "use_double_quant mismatch");

    fs::remove_all(temp_dir);
    std::cout << "[MuseGlimmerModelSpecTests] Synthetic fixture passed.\n";
}

void test_real_muse_glimmer_modelspec_if_present() {
    const char* env_dir = std::getenv("AILA_MUSEGLIMMER_MODEL_DIR");
    if (!env_dir || !fs::exists(env_dir) || !fs::exists(fs::path(env_dir) / "config.json")) {
        std::cout << "[MuseGlimmerModelSpecTests] Real model directory not found, skipping.\n";
        return;
    }

    ModelSpec spec;
    std::string err;
    const bool ok = aila::modelspec::load_from_dir(env_dir, spec, &err);
    expect(ok, "failed to load real config.json: " + err);
    expect(spec.family == ModelFamily::MuseGlimmer, "real model family should be MuseGlimmer");
    expect(spec.model_type == "muse_glimmer", "real model_type mismatch");

    const auto& cfg = spec.muse_glimmer;
    expect(cfg.hidden_size == 6656, "real hidden_size mismatch");
    expect(cfg.num_attention_heads == 32, "real num_attention_heads mismatch");
    expect(cfg.num_key_value_heads == 2, "real num_key_value_heads mismatch");
    expect(cfg.head_dim == 128, "real head_dim mismatch");
    expect(cfg.num_hidden_layers == 52, "real num_hidden_layers mismatch");
    expect(cfg.layer_types.size() == 52, "real layer_types size mismatch");
    expect(cfg.layer_rope_theta.size() == 52, "real layer_rope_theta size mismatch");
    expect(cfg.is_sliding_layer(0) == true, "real layer 0 should be sliding");
    expect(cfg.is_sliding_layer(3) == false, "real layer 3 should be full");
    expect(cfg.has_rope_for_layer(3) == false, "real full layer should be NoPE");

    std::cout << "[MuseGlimmerModelSpecTests] Real Muse Glimmer config.json parsed successfully.\n";
}

} // namespace

int main() {
    try {
        test_synthetic_muse_glimmer_modelspec();
        test_real_muse_glimmer_modelspec_if_present();
        std::cout << "AilaMuseGlimmerModelSpecTests: ALL PASSED\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "AilaMuseGlimmerModelSpecTests FAILED: " << e.what() << "\n";
        return 1;
    }
}
