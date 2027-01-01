#include "../TestCommon.hpp"
#include "types/Types.hpp"
#include "utils/ModelSpec.hpp"
#include "ops/MlxAffineHostDequant.hpp"
#include "ops/MlxAffineHostQuant.hpp"

#include <algorithm>
#include <iostream>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <cmath>
#include <type_traits>
#include <vector>

namespace fs = std::filesystem;

namespace {

void expect(bool condition, const std::string& msg) {
    if (!condition) {
        throw std::runtime_error("Test failure: " + msg);
    }
}

std::string qwen4exp_sample_config() {
    return R"({
  "architectures": [
    "Qwen4ExpForConditionalGeneration"
  ],
  "image_token_id": 248056,
  "language_model_only": false,
  "model_type": "qwen4_exp",
  "text_config": {
    "attention_bias": false,
    "attention_dropout": 0.0,
    "bos_token_id": 248044,
    "dtype": "bfloat16",
    "eos_token_id": 248044,
    "full_attention_interval": 4,
    "hc_count": 4,
    "hc_lowrank": 320,
    "head_dim": 256,
    "heads_per_ngram": 8,
    "hidden_act": "silu",
    "hidden_size": 2560,
    "indexer_budget": 2048,
    "indexer_compress_ratio": 4,
    "indexer_head_dim": 128,
    "indexer_kv_heads": 1,
    "indexer_n_heads": 4,
    "initializer_range": 0.02,
    "layer_types": [
      "linear_attention",
      "linear_attention",
      "linear_attention",
      "full_attention"
    ],
    "linear_conv_kernel_dim": 4,
    "linear_key_head_dim": 128,
    "linear_num_key_heads": 16,
    "linear_num_value_heads": 48,
    "linear_value_head_dim": 128,
    "make_ngram_vocab_size_divisible_by": 128,
    "mamba_ssm_dtype": "float32",
    "max_position_embeddings": 262144,
    "model_type": "qwen4_exp_text",
    "moe_intermediate_size": 640,
    "ngram_size": 3,
    "ngram_vocab_size_base": 20000000,
    "num_attention_heads": 24,
    "num_experts": 512,
    "num_experts_per_tok": 10,
    "num_hidden_layers": 48,
    "num_key_value_heads": 2,
    "output_gate_type": "sigmoid",
    "output_router_logits": false,
    "partial_rotary_factor": 0.25,
    "ple_conv_kernel_size": 4,
    "ple_embed_dim": 2560,
    "ple_layer_ids": [
      2
    ],
    "rms_norm_eps": 1e-06,
    "rope_parameters": {
      "mrope_interleaved": true,
      "mrope_section": [
        11,
        11,
        10
      ],
      "partial_rotary_factor": 0.25,
      "rope_theta": 10000000,
      "rope_type": "default"
    },
    "router_aux_loss_coef": 0.001,
    "shared_expert_intermediate_size": 640,
    "split_ngram_parts": 128,
    "tie_word_embeddings": false,
    "vocab_size": 248320
  },
  "tie_word_embeddings": false,
  "video_token_id": 248057,
  "vision_config": {
    "depth": 27,
    "hidden_size": 1152,
    "out_hidden_size": 2560,
    "intermediate_size": 4304,
    "num_heads": 16,
    "patch_size": 16,
    "spatial_merge_size": 2,
    "temporal_patch_size": 2
  },
  "vision_end_token_id": 248054,
  "vision_start_token_id": 248053,
  "quantization_config": {
    "quant_method": "bitsandbytes",
    "load_in_4bit": true,
    "bnb_4bit_quant_type": "nf4",
    "bnb_4bit_use_double_quant": true,
    "bnb_4bit_compute_dtype": "bfloat16"
  }
})";
}

void test_synthetic_qwen4exp_modelspec() {
    aila::test::ScopedTempDir temp_dir("aila_qwen4exp_modelspec_test");

    {
        std::ofstream out(temp_dir.path() / "config.json");
        out << qwen4exp_sample_config();
    }

    ModelSpec spec;
    std::string err;
    bool ok = aila::modelspec::load_from_dir(temp_dir.path().string(), spec, &err);
    expect(ok, "failed to load config.json: " + err);
    expect(spec.family == ModelFamily::Qwen4Exp, "model family should be Qwen4Exp");
    expect(spec.model_type == "qwen4_exp", "model_type mismatch");

    const auto& cfg = spec.qwen4exp_text;
    expect(cfg.hidden_size == 2560, "hidden_size mismatch");
    expect(cfg.num_attention_heads == 24, "num_attention_heads mismatch");
    expect(cfg.num_key_value_heads == 2, "num_key_value_heads mismatch");
    expect(cfg.head_dim == 256, "head_dim mismatch");
    expect(cfg.num_hidden_layers == 48, "num_hidden_layers mismatch");
    expect(cfg.vocab_size == 248320, "vocab_size mismatch");
    expect(cfg.bos_token_id == 248044, "bos_token_id mismatch");
    expect(cfg.eos_token_id == 248044, "eos_token_id mismatch");

    // Hyper-Connection
    expect(cfg.hc_count == 4, "hc_count mismatch");
    expect(cfg.hc_lowrank == 320, "hc_lowrank mismatch");

    // GatedDeltaNet
    expect(cfg.linear_num_key_heads == 16, "linear_num_key_heads mismatch");
    expect(cfg.linear_num_value_heads == 48, "linear_num_value_heads mismatch");
    expect(cfg.linear_key_head_dim == 128, "linear_key_head_dim mismatch");
    expect(cfg.linear_value_head_dim == 128, "linear_value_head_dim mismatch");
    expect(cfg.linear_conv_kernel_dim == 4, "linear_conv_kernel_dim mismatch");

    // MoE
    expect(cfg.num_experts == 512, "num_experts mismatch");
    expect(cfg.num_experts_per_tok == 10, "num_experts_per_tok mismatch");
    expect(cfg.moe_intermediate_size == 640, "moe_intermediate_size mismatch");
    expect(cfg.shared_expert_intermediate_size == 640, "shared_expert_intermediate_size mismatch");
    expect(cfg.output_gate_type == "sigmoid", "output_gate_type mismatch");

    // PLE
    expect(cfg.ple_layer_ids.size() == 1 && cfg.ple_layer_ids[0] == 2, "ple_layer_ids mismatch");
    expect(cfg.ple_embed_dim == 2560, "ple_embed_dim mismatch");
    expect(cfg.ple_conv_kernel_size == 4, "ple_conv_kernel_size mismatch");
    expect(cfg.ngram_size == 3, "ngram_size mismatch");
    expect(cfg.heads_per_ngram == 8, "heads_per_ngram mismatch");
    expect(cfg.ngram_vocab_size_base == 20000000, "ngram_vocab_size_base mismatch");
    expect(cfg.make_ngram_vocab_size_divisible_by == 128, "make_ngram_vocab_size_divisible_by mismatch");
    expect(cfg.split_ngram_parts == 128, "split_ngram_parts mismatch");

    // Indexer
    expect(cfg.indexer_n_heads == 4, "indexer_n_heads mismatch");
    expect(cfg.indexer_kv_heads == 1, "indexer_kv_heads mismatch");
    expect(cfg.indexer_head_dim == 128, "indexer_head_dim mismatch");
    expect(cfg.indexer_budget == 2048, "indexer_budget mismatch");
    expect(cfg.indexer_compress_ratio == 4, "indexer_compress_ratio mismatch");

    // RoPE
    expect(cfg.rope.mrope_interleaved == true, "mrope_interleaved mismatch");
    expect(cfg.rope.mrope_section[0] == 11 && cfg.rope.mrope_section[1] == 11 && cfg.rope.mrope_section[2] == 10, "mrope_section mismatch");
    expect(std::abs(cfg.rope.rope_theta - 10000000.0f) < 1.0f, "rope_theta mismatch");
    expect(std::abs(cfg.rope.partial_rotary_factor - 0.25f) < 1e-6f, "partial_rotary_factor mismatch");

    // Vision
    expect(spec.vision.enabled == true, "vision should be enabled");
    expect(spec.vision.depth == 27, "vision depth mismatch");
    expect(spec.vision.hidden_size == 1152, "vision hidden_size mismatch");
    expect(spec.vision.out_hidden_size == 2560, "vision out_hidden_size mismatch");
    expect(spec.vision.intermediate_size == 4304, "vision intermediate_size mismatch");
    expect(spec.vision.num_heads == 16, "vision num_heads mismatch");

    // Quantization
    expect(spec.quantization.load_in_4bit == true, "load_in_4bit mismatch");
    expect(spec.quantization.bnb_4bit_quant_type == "nf4", "quant_type mismatch");
    expect(spec.quantization.bnb_4bit_compute_dtype == "bfloat16", "compute_dtype mismatch");
    expect(spec.quantization.bnb_4bit_use_double_quant == true, "use_double_quant mismatch");

    expect(is_exact_qwen4exp_text_spec(cfg), "is_exact_qwen4exp_text_spec should return true");

    std::cout << "[Qwen4ExpModelSpecTests] Synthetic fixture passed.\n";
}

std::string qwen4exp_awq_sample_config() {
    return R"({
  "architectures": ["Qwen4MoeForConditionalGeneration"],
  "image_token_id": 248056,
  "language_model_only": false,
  "model_type": "qwen4_moe",
  "quantization_config": {
    "quant_method": "compressed-tensors",
    "format": "pack-quantized",
    "config_groups": {
      "group_0": {
        "format": "pack-quantized",
        "targets": ["Linear"],
        "weights": {
          "num_bits": 4,
          "group_size": 128,
          "symmetric": true,
          "dynamic": false,
          "type": "int",
          "strategy": "group"
        }
      }
    }
  },
  "text_config": {
    "bos_token_id": 248044,
    "eos_token_id": 248044,
    "full_attention_interval": 4,
    "hc_count": 4,
    "hc_lowrank": 256,
    "head_dim": 256,
    "heads_per_ngram": 8,
    "hidden_size": 2048,
    "indexer_budget": 2048,
    "indexer_compress_ratio": 4,
    "indexer_head_dim": 128,
    "indexer_kv_heads": 1,
    "indexer_n_heads": 4,
    "layer_types": ["linear_attention","linear_attention","linear_attention","full_attention"],
    "linear_conv_kernel_dim": 4,
    "linear_key_head_dim": 128,
    "linear_num_key_heads": 16,
    "linear_num_value_heads": 32,
    "linear_value_head_dim": 128,
    "make_ngram_vocab_size_divisible_by": 512,
    "max_position_embeddings": 1048576,
    "model_type": "qwen4_moe_text",
    "moe_intermediate_size": 512,
    "ngram_size": 3,
    "ngram_vocab_size_base": 10000000,
    "num_attention_heads": 16,
    "num_experts": 256,
    "num_experts_per_tok": 8,
    "num_hidden_layers": 40,
    "num_key_value_heads": 2,
    "output_gate_type": "sigmoid",
    "ple_conv_kernel_size": 4,
    "ple_embed_dim": 2048,
    "ple_layer_ids": [2],
    "rms_norm_eps": 0.000001,
    "rope_parameters": {
      "mrope_interleaved": true,
      "mrope_section": [11,11,10],
      "partial_rotary_factor": 0.25,
      "rope_theta": 10000000.0,
      "rope_type": "default"
    },
    "shared_expert_intermediate_size": 512,
    "split_ngram_parts": 128,
    "tie_word_embeddings": false,
    "vocab_size": 248320
  },
  "tie_word_embeddings": false,
  "video_token_id": 248057,
  "vision_end_token_id": 248054,
  "vision_start_token_id": 248053
})";
}

void test_synthetic_qwen4exp_awq_modelspec() {
    aila::test::ScopedTempDir temp_dir("aila_qwen4exp_awq_modelspec_test");
    {
        std::ofstream out(temp_dir.path() / "config.json");
        out << qwen4exp_awq_sample_config();
    }
    ModelSpec spec;
    std::string err;
    expect(aila::modelspec::load_from_dir(temp_dir.path().string(), spec, &err),
           "failed to load AWQ config.json: " + err);
    expect(spec.family == ModelFamily::Qwen4Exp, "AWQ model family should be Qwen4Exp");
    expect(spec.model_type == "qwen4_moe", "AWQ model_type mismatch");
    expect(spec.is_quantized(), "AWQ checkpoint should be quantized");
    expect(spec.is_ct_pack_int4(), "AWQ checkpoint should be compressed-tensors pack int4");
    expect(!spec.is_mlx_affine() && !spec.is_bitsandbytes_4bit(),
           "AWQ checkpoint must not be classified as MLX/BNB");
    expect(spec.quantization.bits == 4, "AWQ bits mismatch");
    expect(spec.quantization.group_size == 128, "AWQ group_size mismatch");
    expect(spec.quantization.mode == "pack-quantized", "AWQ mode mismatch");
    expect(is_exact_qwen4exp_text_spec(spec.qwen4exp_text), "AWQ 35B spec should be exact");
    aila::modelspec::ModelQuantValidationOptions opts;
    std::string validation_error;
    expect(aila::modelspec::ValidateModelSpecForLoad(spec, opts, &validation_error),
           "AWQ validation failed: " + validation_error);
    aila::modelspec::QuantizationTier tier = aila::modelspec::QuantizationTier::None;
    std::string detail;
    expect(aila::modelspec::ClassifyValidatedModelSpec(spec, opts, &tier, &detail) &&
               tier == aila::modelspec::QuantizationTier::CtPackInt4 &&
               detail.find("compressed_tensors_pack_int4_g128") != std::string::npos,
           "AWQ classification/detail mismatch: " + detail);
    std::cout << "[Qwen4ExpModelSpecTests] Synthetic AWQ compressed-tensors fixture passed.\n";
}

void test_mlx_host_quant_helper() {
    constexpr int kRows = 3;
    constexpr int kCols = 128;
    std::vector<uint16_t> src(static_cast<size_t>(kRows) * kCols);
    for (int r = 0; r < kRows; ++r) {
        for (int c = 0; c < kCols; ++c) {
            const float v = std::sin(static_cast<float>(r * 31 + c) * 0.13f) * 1.7f +
                            static_cast<float>(c % 64) * 0.01f;
            src[static_cast<size_t>(r) * kCols + c] = aila::mlx_host::f32_to_bf16_bits(v);
        }
    }
    std::vector<uint8_t> packed(static_cast<size_t>(kRows) * kCols);
    std::vector<uint16_t> scales(static_cast<size_t>(kRows) * 2);
    std::vector<uint16_t> biases(static_cast<size_t>(kRows) * 2);
    aila::mlx_host::quantize_bf16_rows_to_mlx8_g64(
        src.data(), kRows, kCols, packed.data(), scales.data(), biases.data(), 2);
    float max_err = 0.0f;
    for (size_t i = 0; i < src.size(); ++i) {
        const int row = static_cast<int>(i / kCols);
        const int col = static_cast<int>(i % kCols);
        const int g = col / 64;
        const float ref = aila::mlx_host::bf16_bits_to_f32(src[i]);
        const float step = aila::mlx_host::bf16_bits_to_f32(
            scales[static_cast<size_t>(row) * 2 + g]);
        const float bias = aila::mlx_host::bf16_bits_to_f32(
            biases[static_cast<size_t>(row) * 2 + g]);
        const float out = bias + static_cast<float>(packed[i]) * step;
        max_err = std::max(max_err, std::abs(out - ref));
        expect(std::abs(out - ref) <= step * 0.5f + 1e-4f,
               "MLX8 host quantizer round-trip error exceeds half step");
    }
    expect(max_err < 0.02f, "MLX8 host quantizer error unexpectedly large");
    std::cout << "[Qwen4ExpModelSpecTests] MLX host quant helper passed.\n";
}

void test_synthetic_qwen4exp_oq4e_modelspec() {
    std::string cfg = qwen4exp_awq_sample_config();
    const size_t qpos = cfg.find("\"quantization_config\"");
    const size_t tpos = cfg.find("\"text_config\"");
    expect(qpos != std::string::npos && tpos != std::string::npos && qpos < tpos,
           "AWQ fixture layout changed");
    const std::string oq4e_quant = R"("quantization": {
    "group_size": 64,
    "bits": 4,
    "mode": "affine",
    "language_model.model.layers.0.mlp.shared_expert.down_proj": {
      "bits": 8, "group_size": 128, "mode": "affine"
    },
    "language_model.model.layers.0.self_attn.q_proj": {
      "bits": 8, "group_size": 64, "mode": "affine"
    },
    "language_model.lm_head": {
      "bits": 6, "group_size": 64, "mode": "affine"
    },
    "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards.0": {
      "bits": 4, "group_size": 32, "mode": "affine"
    }
  },
  )";
    cfg.replace(qpos, tpos - qpos, oq4e_quant);

    aila::test::ScopedTempDir temp_dir("aila_qwen4exp_oq4e_modelspec_test");
    {
        std::ofstream out(temp_dir.path() / "config.json");
        out << cfg;
    }
    ModelSpec spec;
    std::string err;
    expect(aila::modelspec::load_from_dir(temp_dir.path().string(), spec, &err),
           "failed to load oQ4e config.json: " + err);
    expect(spec.family == ModelFamily::Qwen4Exp, "oQ4e model family should be Qwen4Exp");
    expect(spec.is_mlx_affine(), "oQ4e should be MLX affine");
    expect(spec.is_mixed_mlx_affine(), "oQ4e should expose mixed MLX affine overrides");
    expect(spec.quantization.bits == 4 && spec.quantization.group_size == 64,
           "oQ4e default bits/group mismatch");
    expect(spec.quantization.tensor_overrides.size() == 4,
           "oQ4e override count mismatch");
    int bits = 0, gs = 0;
    expect(spec.quantization.resolve_tensor_affine(
               "language_model.model.layers.0.mlp.shared_expert.down_proj.weight", &bits, &gs) &&
               bits == 8 && gs == 128,
           "oQ4e shared_expert g128 override resolution failed");
    expect(spec.quantization.resolve_tensor_affine(
               "language_model.lm_head.weight", &bits, &gs) &&
               bits == 6 && gs == 64,
           "oQ4e lm_head 6-bit override resolution failed");
    expect(spec.quantization.resolve_tensor_affine(
               "language_model.model.layers.0.mlp.switch_mlp.gate_proj.weight", &bits, &gs) &&
               bits == 4 && gs == 64,
           "oQ4e default expert quantization resolution failed");
    aila::modelspec::ModelQuantValidationOptions opts;
    std::string validation_error;
    expect(aila::modelspec::ValidateModelSpecForLoad(spec, opts, &validation_error),
           "oQ4e validation failed: " + validation_error);
    aila::modelspec::QuantizationTier tier = aila::modelspec::QuantizationTier::None;
    std::string detail;
    expect(aila::modelspec::ClassifyValidatedModelSpec(spec, opts, &tier, &detail) &&
               tier == aila::modelspec::QuantizationTier::MlxAffine &&
               detail.find("mlx_affine_mixed") != std::string::npos,
           "oQ4e classification/detail mismatch: " + detail);
    std::cout << "[Qwen4ExpModelSpecTests] Synthetic oQ4e mixed MLX fixture passed.\n";
}

void test_mlx_host_dequant_helper() {
    int bits = 0;
    int gs = 0;
    int64_t in_f = 0;
    expect(!aila::mlx_host::resolve_affine_layout(512, 32, &bits, &gs, &in_f),
           "ambiguous MLX layout should fail without hints");
    expect(aila::mlx_host::resolve_affine_layout(512, 32, &bits, &gs, &in_f, 8, 64) &&
               bits == 8 && gs == 64 && in_f == 2048,
           "8-bit g64 resolution failed");
    expect(aila::mlx_host::resolve_affine_layout(16, 4, &bits, &gs, &in_f, 4, 32) &&
               bits == 4 && gs == 32 && in_f == 128,
           "4-bit g32 resolution failed");
    // 8-bit g64 row: codes 0,1,2,3 with scale 2, bias -1 -> -1,1,3,5
    const uint8_t w8[4] = {0, 1, 2, 3};
    const float s[1] = {2.0f};
    const float b[1] = {-1.0f};
    float out8[4] = {};
    aila::mlx_host::dequant_row<float, float>(w8, s, b, 4, 8, 4, out8);
    expect(out8[0] == -1.0f && out8[1] == 1.0f && out8[2] == 3.0f && out8[3] == 5.0f,
           "8-bit affine host dequant mismatch");
    // 4-bit g32 row: codes 0..7 in two bytes with scale 1, bias 0
    const uint8_t w4[4] = {0x10, 0x32, 0x54, 0x76}; // low-first nibbles: 0,1,2,3,4,5,6,7
    const float s4[1] = {1.0f};
    const float b4[1] = {0.0f};
    float out4[8] = {};
    aila::mlx_host::dequant_row<float, float>(w4, s4, b4, 8, 4, 8, out4);
    for (int i = 0; i < 8; ++i) {
        expect(out4[i] == static_cast<float>(i), "4-bit affine host dequant mismatch");
    }
    std::cout << "[Qwen4ExpModelSpecTests] MLX host dequant helper passed.\n";
}

static std::string resolve_qwen4exp_model_dir(const std::string& cli_model_dir = {}) {
    return aila::test::resolve_fixture_path(cli_model_dir, "AILA_QWEN4EXP_MODEL_DIR");
}

bool test_real_qwen4exp_modelspec_if_present(const std::string& cli_model_dir) {
    const std::string model_dir = resolve_qwen4exp_model_dir(cli_model_dir);
    if (model_dir.empty() || !fs::exists(model_dir) || !fs::exists(model_dir + "/config.json")) {
        std::cout << "[Qwen4ExpModelSpecTests] Real model directory not found, skipping real model spec test.\n";
        return false;
    }

    ModelSpec spec;
    std::string err;
    bool ok = aila::modelspec::load_from_dir(model_dir, spec, &err);
    expect(ok, "failed to load real config.json: " + err);
    expect(spec.family == ModelFamily::Qwen4Exp, "real model family should be Qwen4Exp");
    expect(spec.model_type == "qwen4_exp", "real model_type mismatch");

    const auto& cfg = spec.qwen4exp_text;
    expect(cfg.hidden_size == 2560, "real hidden_size mismatch");
    expect(cfg.num_attention_heads == 24, "real num_attention_heads mismatch");
    expect(cfg.num_key_value_heads == 2, "real num_key_value_heads mismatch");
    expect(cfg.head_dim == 256, "real head_dim mismatch");
    expect(cfg.num_hidden_layers == 48, "real num_hidden_layers mismatch");
    expect(cfg.hc_count == 4, "real hc_count mismatch");
    expect(cfg.hc_lowrank == 320, "real hc_lowrank mismatch");
    expect(cfg.num_experts == 512, "real num_experts mismatch");
    expect(cfg.num_experts_per_tok == 10, "real num_experts_per_tok mismatch");
    expect(cfg.layer_types.size() == 48, "real layer_types size mismatch");
    expect(cfg.output_gate_type == "sigmoid", "real output_gate_type mismatch");
    expect(is_exact_qwen4exp_text_spec(cfg), "real is_exact_qwen4exp_text_spec should be true");

    std::cout << "[Qwen4ExpModelSpecTests] Real Qwen4Exp config.json parsed successfully.\n";
    return true;
}

} // namespace

int main(int argc, char** argv) {
    std::string cli_model_dir;
    bool real_only = false;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--model" && i + 1 < argc) {
            cli_model_dir = argv[++i];
        } else if (arg == "--real-only") {
            real_only = true;
        }
    }

    try {
        if (real_only) {
            if (!test_real_qwen4exp_modelspec_if_present(cli_model_dir)) {
                return aila::test::kSkipReturnCode;
            }
        } else {
            test_synthetic_qwen4exp_modelspec();
            test_synthetic_qwen4exp_awq_modelspec();
            test_synthetic_qwen4exp_oq4e_modelspec();
            test_mlx_host_quant_helper();
            test_mlx_host_dequant_helper();
            (void)test_real_qwen4exp_modelspec_if_present(cli_model_dir);
        }
        std::cout << "AilaQwen4ExpModelSpecTests: ALL PASSED\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "AilaQwen4ExpModelSpecTests FAILED: " << e.what() << "\n";
        return 1;
    }
}
