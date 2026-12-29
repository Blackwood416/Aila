#pragma once

#include "models/audio/voxcpm2/VoxCPM2Layers.hpp"

namespace voxcpm2 {

// Local feature encoder: each 4-frame audio patch gets a learned special token
// prepended, passes through a 12-layer bidirectional MiniCPM, and the special
// position is returned as the patch embedding.
class VoxCPMLocEnc {
 public:
  void init(Context& ctx, ModelWeights& weights, const MiniCPMConfig& cfg);

  // input: [patches, 4, 64] BF16 contiguous.
  // out:   [patches, 1024] BF16.
  void forward(Context& ctx, const Tensor& input, int patches, Tensor& out);

  Tensor& embed_weight() { return embed_; }
  const Tensor& embed_weight() const { return embed_; }

 private:
  LinearBias in_proj_;
  MiniCPM encoder_;
  Tensor* special_ = nullptr;
  Tensor projected_;   // [patches*4, 1024]
  Tensor seq_;         // [patches*5, 1024]
  Tensor out5_;        // [5, 1024]
  Tensor embed_;       // [patches, 1024]
};

} // namespace voxcpm2
