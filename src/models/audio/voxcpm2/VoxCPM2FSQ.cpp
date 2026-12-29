#include "models/audio/voxcpm2/VoxCPM2FSQ.hpp"

namespace voxcpm2 {

void ScalarQuantization::init(Context& ctx, ModelWeights& weights) {
  in_proj_.init(ctx, weights, "fsq_layer.in_proj", 2048, 512, true);
  out_proj_.init(ctx, weights, "fsq_layer.out_proj", 512, 2048, true);
  mid_ = Tensor::allocate(ctx, {1, 512});
}

void ScalarQuantization::forward(Context& ctx, const Tensor& input,
                                 Tensor& output, int rows) {
  if (mid_.shape(0) < rows) {
    ctx.synchronize();
    mid_ = Tensor::allocate(ctx, {rows, 512});
  }
  in_proj_.forward(ctx, const_cast<Tensor&>(input), mid_, rows);
  fsq_tanh_round_bf16(ctx, mid_, rows * 512, 9.0f);
  out_proj_.forward(ctx, mid_, output, rows);
}

} // namespace voxcpm2
