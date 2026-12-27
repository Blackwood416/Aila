#pragma once

#include "core/Context.hpp"
#include "core/Tensor.hpp"
#include "utils/SafeTensors.hpp"

#include <string>
#include <vector>

namespace voxcpm2 {

// VoxCPM2 AudioVAE V2. The codec is intentionally FP32, matching the
// official model: its weights are not part of the BF16 LM checkpoint.
class AudioVAE {
 public:
  bool load(Context& ctx, const std::string& vae_safetensors,
            std::string* error = nullptr);

  // z: [64, latent_frames] FP32, output: [1, latent_frames*1920] FP32.
  void decode(Context& ctx, const Tensor& z, int latent_frames, Tensor& audio);

  // Mono 16 kHz audio, length must be a multiple of 640. Returns mu [64, N/640].
  void encode(Context& ctx, const Tensor& samples, int sample_count, Tensor& mu);

  int out_length(int latent_frames) const { return latent_frames * 1920; }

 private:
  ModelWeights weights_;
};

} // namespace voxcpm2
