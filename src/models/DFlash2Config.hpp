#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace aila {

enum class DFlash2Format : uint8_t {
    Sglang = 0,      // Flat config + dflash_config (e.g. RadixArk/Qwen4-35B-A3B-Dflash2)
    Speculators = 1, // Nested transformer_layer_config (e.g. vllm/Qwen3.5-4B-DFlash2)
};

struct DFlash2Config {
    DFlash2Format format = DFlash2Format::Sglang;
    int hidden_size = 0;
    int intermediate_size = 0;
    int num_hidden_layers = 0;
    int num_attention_heads = 0;
    int num_key_value_heads = 0;
    int head_dim = 0;
    int vocab_size = 0;
    float rms_norm_eps = 1e-6f;
    float rope_theta = 10000.0f;
    int block_size = 0;
    int mask_token_id = -1;
    int conv_kernel_size = 2;
    int conv_group_size = 16;
    int selector_rank = 256;
    int selector_top_k = 16;
    // 0-based target decoder layer indices AT ENTRY (capturing output of layer k-1).
    // - For sglang format: target_layer_ids[i] + 1 (e.g. [19,23,27,31,35] -> [20,24,28,32,36]).
    // - For speculators format: aux_hidden_state_layer_ids[i] (e.g. [2,10,17,24,29]).
    std::vector<int> capture_layer_indices;
    bool is_causal = true;
    int sliding_window = 0; // <= 0 means full/unlimited prefix attention
    float output_multiplier = 1.0f;
    float final_logit_softcapping = 0.0f; // <= 0 disables softcap
    // Native pre-quantized checkpoint metadata (e.g., Muse-Glimmer-1.5-30B-INT4-assistant).
    bool is_fractional_q4 = false;
    int quant_bits = 0;
    int quant_group_size = 0;

    int num_taps() const noexcept { return static_cast<int>(capture_layer_indices.size()); }
    int num_proposals() const noexcept { return block_size > 1 ? (block_size - 1) : 0; }
    int num_conv_groups() const noexcept {
        return conv_group_size > 0 ? (hidden_size / conv_group_size) : 0;
    }
    int conv_proj_out_dim() const noexcept {
        return 2 * conv_kernel_size * num_conv_groups();
    }
};

// Parse and strictly validate `<model_dir>/config.json`.
bool LoadDFlash2Config(const std::string& model_dir,
                       DFlash2Config& out_cfg,
                       std::string* error_message = nullptr);

// Validate draft config compatibility against a target model geometry.
bool ValidateDFlash2AgainstTarget(const DFlash2Config& cfg,
                                  int target_hidden_size,
                                  int target_vocab_size,
                                  int target_num_layers,
                                  std::string* error_message = nullptr);

} // namespace aila
