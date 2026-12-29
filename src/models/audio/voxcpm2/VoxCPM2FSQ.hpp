#pragma once

#include "models/audio/voxcpm2/VoxCPM2Layers.hpp"

namespace voxcpm2 {

class ScalarQuantization {
 public:
  void init(Context& ctx, ModelWeights& weights);
  void forward(Context& ctx, const Tensor& input, Tensor& output, int rows);

 private:
  LinearBias in_proj_;
  LinearBias out_proj_;
  Tensor mid_;  // [rows, 512]
};

} // namespace voxcpm2
