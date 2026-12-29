#pragma once

#include "models/audio/voxcpm2/VoxCPM2DiT.hpp"
#include "audio/VoxCPM2AudioVAE.hpp"
#include "models/audio/voxcpm2/VoxCPM2FSQ.hpp"
#include "models/audio/voxcpm2/VoxCPM2Layers.hpp"
#include "models/audio/voxcpm2/VoxCPM2LocEnc.hpp"
#include "utils/Tokenizer.hpp"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace voxcpm2 {

class Engine {
 public:
  struct SynthesisOptions {
    uint64_t seed = 42;
    int max_patches = 0;          // 0 = target_tokens*6+10, capped at 2000
    int min_len = 2;
    int inference_timesteps = 10;
    float cfg_value = 2.0f;
    // Optional streaming sink. It is called with the newly decoded 48 kHz
    // float PCM after each generated patch. Empty for normal synthesis.
    std::function<void(const float*, int)> on_audio;
  };

  bool load(Context& ctx, const std::string& model_dir, std::string* error = nullptr);

  // Zero-shot latent path used while bringing up and validating the LM/CFM
  // stack. Production synthesis uses the same core with the production RNG.
  bool generate_zero_shot_latent(Context& ctx, const std::string& text,
                                 int max_patches, int min_len,
                                 const std::vector<std::vector<float>>& noise_by_patch,
                                 std::vector<float>& latent_out,
                                 int& patches_out, std::string* error = nullptr,
                                 int inference_timesteps = 10,
                                 float cfg_value = 2.0f,
                                 const std::function<void(const std::vector<float>&, int)>& on_patch = {});

  // Reference cloning. use_prompt_text=false is reference-only cloning;
  // true is ultimate cloning (the same clip is the reference and prompt
  // continuation, with prompt_text equal to its transcript).
  // latent_out includes the 3 prompt context patches (when use_prompt_text),
  // exactly as needed for the AudioVAE decode tail.
  bool generate_clone_latent(Context& ctx, const std::string& target_text,
                             const std::string& prompt_text,
                             const std::vector<float>& reference_16k,
                             bool use_prompt_text,
                             int max_patches, int min_len,
                             const std::vector<std::vector<float>>& noise_by_patch,
                             std::vector<float>& latent_out,
                             int& generated_patches, int& context_patches,
                             std::string* error = nullptr,
                             int inference_timesteps = 10,
                             float cfg_value = 2.0f,
                             const std::function<void(const std::vector<float>&, int)>& on_patch = {});

  bool decode_latent(Context& ctx, const std::vector<float>& latent,
                     int latent_frames, std::vector<float>& pcm,
                     std::string* error = nullptr);

  // Encode 16 kHz mono reference/prompt audio. Padding to the 2560-sample
  // patch boundary follows the official reference (right) / prompt (left)
  // convention. Returns [patches, 4, 64] in row-major order.
  bool encode_reference(Context& ctx, const std::vector<float>& samples_16k,
                        bool pad_left, std::vector<float>& features,
                        int& patches, std::string* error = nullptr);

  // End-to-end 48 kHz synthesis. reference_wav may be empty (zero-shot).
  // If reference is present and ref_text is empty this is basic reference
  // cloning; with ref_text it is ultimate cloning. control is VoxCPM2's
  // inline parenthesized style description and is prefixed to the target.
  bool synthesize(Context& ctx, const std::string& text,
                  const std::string& reference_wav,
                  const std::string& ref_text,
                  const std::string& control,
                  uint64_t seed,
                  std::vector<float>& pcm,
                  int* out_patches = nullptr,
                  std::string* error = nullptr);
  bool synthesize(Context& ctx, const std::string& text,
                  const std::string& reference_wav,
                  const std::string& ref_text,
                  const std::string& control,
                  const SynthesisOptions& options,
                  std::vector<float>& pcm,
                  int* out_patches = nullptr,
                  std::string* error = nullptr);

  const Tokenizer& tokenizer() const { return tokenizer_; }
  std::vector<int> encode_text(const std::string& text) const;
  bool loaded() const { return loaded_; }
  bool dit_graph_ready() const { return dit_.graph_ready(); }

 private:
  struct RefCacheEntry {
    std::string key;
    int patches = 0;
    std::vector<float> features;  // [patches,4,64]
    std::vector<float> embeddings; // [patches,2048], values are BF16-rounded
  };
  bool get_reference_encoding(Context& ctx,
                              const std::vector<float>& samples_16k,
                              bool pad_left,
                              std::vector<float>& features,
                              std::vector<float>& embeddings,
                              int& patches,
                              std::string* error);

  bool loaded_ = false;
  ModelWeights weights_;
  Tokenizer tokenizer_;
  MiniCPM base_lm_;
  MiniCPM residual_lm_;
  KVCaches base_cache_;
  KVCaches residual_cache_;
  VoxCPMLocEnc feat_encoder_;
  ScalarQuantization fsq_;
  VoxCPMLocDiT dit_;
  AudioVAE vae_;
  LinearBias enc_to_lm_;
  LinearBias lm_to_dit_;
  LinearBias res_to_dit_;
  LinearBias fusion_concat_;
  LinearBias stop_proj_;
  LinearBias stop_head_;
  std::vector<float> rope_factors_;
  int max_seq_len_ = 8192;
  std::vector<RefCacheEntry> ref_cache_;
};

} // namespace voxcpm2
