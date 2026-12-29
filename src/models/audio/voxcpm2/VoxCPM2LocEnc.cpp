#include "models/audio/voxcpm2/VoxCPM2LocEnc.hpp"

#include <sycl/sycl.hpp>

using bf16 = sycl::ext::oneapi::bfloat16;

namespace voxcpm2 {

void VoxCPMLocEnc::init(Context& ctx, ModelWeights& weights,
                        const MiniCPMConfig& cfg) {
  in_proj_.init(ctx, weights, "feat_encoder.in_proj", 64, 1024, true);
  special_ = &weights.get("feat_encoder.special_token");
  encoder_.init(ctx, weights, "feat_encoder.encoder", cfg, false);
  projected_ = Tensor::allocate(ctx, {1, 1024});
  seq_ = Tensor::allocate(ctx, {1, 1024});
  out5_ = Tensor::allocate(ctx, {5, 1024});
}

void VoxCPMLocEnc::forward(Context& ctx, const Tensor& input, int patches,
                           Tensor& out) {
  if (patches <= 0) return;
  if (!projected_.valid() || projected_.shape(0) < static_cast<int64_t>(patches) * 4) {
    ctx.synchronize();
    projected_ = Tensor::allocate(ctx, {static_cast<int64_t>(patches) * 4, 1024});
    seq_ = Tensor::allocate(ctx, {static_cast<int64_t>(patches) * 5, 1024});
  }
  in_proj_.forward(ctx, const_cast<Tensor&>(input), projected_, patches * 4);
  auto* pp = projected_.data_as<bf16>();
  auto* sp = special_->data_as<bf16>();
  auto* qp = seq_.data_as<bf16>();
  const int total = patches * 5 * 1024;
  ctx.queue().submit([&](sycl::handler& h) {
    h.parallel_for(sycl::range<1>(static_cast<size_t>(total)), [=](sycl::id<1> id) {
      const int col = static_cast<int>(id[0] % 1024);
      const int row = static_cast<int>(id[0] / 1024);
      const int patch = row / 5;
      const int r = row % 5;
      bf16 v;
      if (r == 0) {
        v = sp[col];
      } else {
        v = pp[static_cast<size_t>(patch * 4 + (r - 1)) * 1024 + col];
      }
      qp[static_cast<size_t>(row) * 1024 + col] = v;
    });
  });
  for (int p = 0; p < patches; ++p) {
    auto in5 = Tensor::view(ctx, seq_.data_as<bf16>() + static_cast<size_t>(p) * 5 * 1024,
                            {5, 1024});
    encoder_.forward_full(ctx, in5, 5, false, out5_);
    auto dst = Tensor::view(ctx, out.data_as<bf16>() + static_cast<size_t>(p) * 1024,
                            {1, 1024});
    ops::copy_tensor(ctx, out5_, dst, 1024);
  }
}

} // namespace voxcpm2
