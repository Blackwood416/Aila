#include "audio/VoxCPM2AudioVAE.hpp"

#include "aurex/ops_conv_pool.hpp"

#include <sycl/sycl.hpp>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>

namespace voxcpm2 {

namespace {

void conv1d_f32(Context& ctx,
                const Tensor& input, const Tensor& weight, const Tensor& bias,
                Tensor& output,
                int in_ch, int out_ch, int in_len, int out_len,
                int kernel, int stride, int dilation, int groups, int left_pad) {
  auto in_v = aurex::TensorView::make_3d(
      const_cast<void*>(input.data()), 1, in_ch, in_len, aurex::DType::F32);
  auto w_v = aurex::TensorView::make_3d(
      const_cast<void*>(weight.data()), out_ch, in_ch / groups, kernel, aurex::DType::F32);
  auto b_v = aurex::TensorView::make_1d(
      const_cast<void*>(bias.data()), out_ch, aurex::DType::F32);
  auto y_v = aurex::TensorView::make_3d(
      output.data(), 1, out_ch, out_len, aurex::DType::F32);
  aurex::Conv1dParams p;
  p.stride = stride;
  p.pad_left = left_pad;
  p.pad_right = 0;
  p.dilation = dilation;
  p.groups = groups;
  p.act = aurex::ActKind::None;
  aurex::conv1d_f32(ctx.aurex(), in_v, w_v, &b_v, y_v, p);
}

void crop_columns_f32(Context& ctx, const Tensor& src, Tensor& dst,
                      int channels, int src_len, int dst_len) {
  const float* s = src.data_as<float>();
  float* d = dst.data_as<float>();
  const size_t total = static_cast<size_t>(channels) * dst_len;
  ctx.queue().parallel_for(sycl::range<1>(total), [=](sycl::id<1> id) {
    const int c = static_cast<int>(id[0] / dst_len);
    const int t = static_cast<int>(id[0] % dst_len);
    d[id[0]] = s[static_cast<size_t>(c) * src_len + t];
  });
}

void transpose_conv1d_f32(Context& ctx,
                          const Tensor& input, const Tensor& weight, const Tensor& bias,
                          Tensor& output,
                          int in_ch, int out_ch, int in_len, int out_len,
                          int kernel, int stride,
                          std::vector<Tensor>& retired) {
  // CausalTransposeConv1d is ConvTranspose1d(padding=0) followed by dropping
  // the final `stride` samples. Aurex must write the uncropped output, then we
  // retain only the first out_len = in_len * stride columns.
  const int raw_len = (in_len - 1) * stride + kernel;
  Tensor raw = Tensor::allocate(ctx, {out_ch, raw_len}, aila::DType::f32);
  auto in_v = aurex::TensorView::make_3d(
      const_cast<void*>(input.data()), 1, in_ch, in_len, aurex::DType::F32);
  auto w_v = aurex::TensorView::make_3d(
      const_cast<void*>(weight.data()), in_ch, out_ch, kernel, aurex::DType::F32);
  auto b_v = aurex::TensorView::make_1d(
      const_cast<void*>(bias.data()), out_ch, aurex::DType::F32);
  auto raw_v = aurex::TensorView::make_3d(
      raw.data(), 1, out_ch, raw_len, aurex::DType::F32);
  aurex::ConvTranspose1dParams p;
  p.stride = stride;
  p.pad = 0;
  p.output_pad = 0;
  p.dilation = 1;
  p.groups = 1;
  p.act = aurex::ActKind::None;
  aurex::conv_transpose1d_f32(ctx.aurex(), in_v, w_v, &b_v, raw_v, p);
  crop_columns_f32(ctx, raw, output, out_ch, raw_len, out_len);
  retired.push_back(std::move(raw));
}

void copy_f32(Context& ctx, const Tensor& src, Tensor& dst, int n) {
  const float* a = src.data_as<float>();
  float* b = dst.data_as<float>();
  ctx.queue().parallel_for(sycl::range<1>(static_cast<size_t>(n)),
                           [=](sycl::id<1> id) { b[id[0]] = a[id[0]]; });
}

void add_f32_inplace(Context& ctx, Tensor& dst, const Tensor& src, int n) {
  float* a = dst.data_as<float>();
  const float* b = src.data_as<float>();
  ctx.queue().parallel_for(sycl::range<1>(static_cast<size_t>(n)),
                           [=](sycl::id<1> id) {
                             a[id[0]] = a[id[0]] + b[id[0]];
                           });
}

void snake_f32(Context& ctx, Tensor& x, const Tensor& alpha, int channels, int len) {
  float* p = x.data_as<float>();
  const float* a = alpha.data_as<float>();
  const size_t total = static_cast<size_t>(channels) * len;
  ctx.queue().parallel_for(sycl::range<1>(total), [=](sycl::id<1> id) {
    const int c = static_cast<int>(id[0] / len);
    const float v = p[id[0]];
    const float av = a[c];
    const float s = sycl::sin(av * v);
    p[id[0]] = v + (1.0f / (av + 1e-9f)) * s * s;
  });
}

void scale_bias_channels_f32(Context& ctx, Tensor& x,
                            const Tensor& scale, const Tensor& bias,
                            int row, int channels, int len) {
  float* p = x.data_as<float>();
  const float* s = scale.data_as<float>() + static_cast<size_t>(row) * channels;
  const float* b = bias.data_as<float>() + static_cast<size_t>(row) * channels;
  const size_t total = static_cast<size_t>(channels) * len;
  ctx.queue().parallel_for(sycl::range<1>(total), [=](sycl::id<1> id) {
    const int c = static_cast<int>(id[0] / len);
    p[id[0]] = p[id[0]] * s[c] + b[c];
  });
}

void tanh_f32(Context& ctx, Tensor& x, int n) {
  float* p = x.data_as<float>();
  ctx.queue().parallel_for(sycl::range<1>(static_cast<size_t>(n)),
                           [=](sycl::id<1> id) { p[id[0]] = sycl::tanh(p[id[0]]); });
}

} // namespace

bool AudioVAE::load(Context& ctx, const std::string& vae_safetensors,
                    std::string* error) {
  try {
    weights_ = LoadSafetensors(vae_safetensors, ctx);
    if (error) error->clear();
    return true;
  } catch (const std::exception& e) {
    if (error) *error = e.what();
    return false;
  }
}

void AudioVAE::decode(Context& ctx, const Tensor& z, int latent_frames,
                      Tensor& audio) {
  if (latent_frames <= 0) throw std::runtime_error("voxcpm2: empty latent");
  // Start in [64, T] layout.
  Tensor x = Tensor::allocate(ctx, {64, latent_frames}, aila::DType::f32);
  std::vector<Tensor> retired;
  retired.reserve(128);
  // The decoder is a long chain of asynchronous kernels. Retiring every
  // intermediate until the whole decode finished made memory grow with the
  // output length (tens of GiB for a long utterance). Wait and retire after
  // each dependent block instead: this keeps the numerical path unchanged
  // while bounding the live set to the current block.
  auto release_retired = [&]() {
    ctx.synchronize();
    retired.clear();
  };
  copy_f32(ctx, z, x, 64 * latent_frames);

  // decoder.model.0: depthwise causal conv 64->64, k=7, left pad 6.
  {
    Tensor out = Tensor::allocate(ctx, {64, latent_frames}, aila::DType::f32);
    conv1d_f32(ctx, x, weights_.get("decoder.model.0.weight"),
               weights_.get("decoder.model.0.bias"), out,
               64, 64, latent_frames, latent_frames, 7, 1, 1, 64, 6);
    retired.push_back(std::move(x)); x = std::move(out);
    release_retired();
  }
  // decoder.model.1: 64->2048 pointwise.
  {
    Tensor out = Tensor::allocate(ctx, {2048, latent_frames}, aila::DType::f32);
    conv1d_f32(ctx, x, weights_.get("decoder.model.1.weight"),
               weights_.get("decoder.model.1.bias"), out,
               64, 2048, latent_frames, latent_frames, 1, 1, 1, 1, 0);
    retired.push_back(std::move(x)); x = std::move(out);
    release_retired();
  }

  const int rates[6] = {8, 6, 5, 2, 2, 2};
  int channels[7] = {2048, 1024, 512, 256, 128, 64, 32};
  int len = latent_frames;
  for (int stage = 0; stage < 6; ++stage) {
    const int idx = 2 + stage;
    const int in_ch = channels[stage];
    const int out_ch = channels[stage + 1];
    const int stride = rates[stage];
    const int new_len = len * stride;
    const std::string base = "decoder.model." + std::to_string(idx) + ".block.";

    // The 48 kHz decoder bucket is index 3 for boundaries 20k/30k/40k.
    scale_bias_channels_f32(ctx, x,
                            weights_.get("decoder.sr_cond_model." + std::to_string(idx) + ".scale_embed.weight"),
                            weights_.get("decoder.sr_cond_model." + std::to_string(idx) + ".bias_embed.weight"),
                            3, in_ch, len);
    snake_f32(ctx, x, weights_.get(base + "0.alpha"), in_ch, len);
    {
      Tensor out = Tensor::allocate(ctx, {out_ch, new_len}, aila::DType::f32);
      transpose_conv1d_f32(ctx, x, weights_.get(base + "1.weight"),
                           weights_.get(base + "1.bias"), out,
                           in_ch, out_ch, len, new_len, 2 * stride, stride, retired);
      retired.push_back(std::move(x)); x = std::move(out);
      len = new_len;
      release_retired();
    }
    for (int r = 0; r < 3; ++r) {
      const int dilation = (r == 0 ? 1 : (r == 1 ? 3 : 9));
      const std::string rb = base + std::to_string(2 + r) + ".block.";
      Tensor residual = Tensor::allocate(ctx, {out_ch, len}, aila::DType::f32);
      copy_f32(ctx, x, residual, out_ch * len);
      snake_f32(ctx, x, weights_.get(rb + "0.alpha"), out_ch, len);
      {
        Tensor out = Tensor::allocate(ctx, {out_ch, len}, aila::DType::f32);
        conv1d_f32(ctx, x, weights_.get(rb + "1.weight"), weights_.get(rb + "1.bias"),
                   out, out_ch, out_ch, len, len, 7, 1, dilation, out_ch, 6 * dilation);
        retired.push_back(std::move(x)); x = std::move(out);
        release_retired();
      }
      snake_f32(ctx, x, weights_.get(rb + "2.alpha"), out_ch, len);
      {
        Tensor out = Tensor::allocate(ctx, {out_ch, len}, aila::DType::f32);
        conv1d_f32(ctx, x, weights_.get(rb + "3.weight"), weights_.get(rb + "3.bias"),
                   out, out_ch, out_ch, len, len, 1, 1, 1, 1, 0);
        retired.push_back(std::move(x)); x = std::move(out);
        release_retired();
      }
      add_f32_inplace(ctx, x, residual, out_ch * len);
      retired.push_back(std::move(residual));
      release_retired();
    }
  }
  snake_f32(ctx, x, weights_.get("decoder.model.8.alpha"), 32, len);
  const int final_len = len;
  audio = Tensor::allocate(ctx, {1, final_len}, aila::DType::f32);
  conv1d_f32(ctx, x, weights_.get("decoder.model.9.weight"),
             weights_.get("decoder.model.9.bias"), audio,
             32, 1, len, final_len, 7, 1, 1, 1, 6);
  tanh_f32(ctx, audio, final_len);
  ctx.synchronize();  // x is a temporary input buffer freed on return
}

void AudioVAE::encode(Context& ctx, const Tensor& samples, int sample_count,
                      Tensor& mu) {
  if (sample_count <= 0 || sample_count % 640 != 0) {
    throw std::runtime_error("voxcpm2: AudioVAE input length must be a multiple of 640");
  }
  Tensor x = Tensor::allocate(ctx, {1, sample_count}, aila::DType::f32);
  std::vector<Tensor> retired;
  retired.reserve(128);
  copy_f32(ctx, samples, x, sample_count);

  // encoder.block.0: 1 -> 128, k=7, causal left pad 6.
  {
    Tensor out = Tensor::allocate(ctx, {128, sample_count}, aila::DType::f32);
    conv1d_f32(ctx, x, weights_.get("encoder.block.0.weight"),
               weights_.get("encoder.block.0.bias"), out,
               1, 128, sample_count, sample_count, 7, 1, 1, 1, 6);
    retired.push_back(std::move(x)); x = std::move(out);
  }
  const int strides[4] = {2, 5, 8, 8};
  int in_ch = 128;
  int len = sample_count;
  for (int stage = 0; stage < 4; ++stage) {
    const int out_ch = in_ch * 2;
    const int stride = strides[stage];
    const std::string base = "encoder.block." + std::to_string(stage + 1) + ".block.";
    for (int r = 0; r < 3; ++r) {
      const int dilation = (r == 0 ? 1 : (r == 1 ? 3 : 9));
      const std::string rb = base + std::to_string(r) + ".block.";
      Tensor residual = Tensor::allocate(ctx, {in_ch, len}, aila::DType::f32);
      copy_f32(ctx, x, residual, in_ch * len);
      snake_f32(ctx, x, weights_.get(rb + "0.alpha"), in_ch, len);
      {
        Tensor out = Tensor::allocate(ctx, {in_ch, len}, aila::DType::f32);
        conv1d_f32(ctx, x, weights_.get(rb + "1.weight"), weights_.get(rb + "1.bias"),
                   out, in_ch, in_ch, len, len, 7, 1, dilation, in_ch, 6 * dilation);
        retired.push_back(std::move(x)); x = std::move(out);
      }
      snake_f32(ctx, x, weights_.get(rb + "2.alpha"), in_ch, len);
      {
        Tensor out = Tensor::allocate(ctx, {in_ch, len}, aila::DType::f32);
        conv1d_f32(ctx, x, weights_.get(rb + "3.weight"), weights_.get(rb + "3.bias"),
                   out, in_ch, in_ch, len, len, 1, 1, 1, 1, 0);
        retired.push_back(std::move(x)); x = std::move(out);
      }
      add_f32_inplace(ctx, x, residual, in_ch * len);
      retired.push_back(std::move(residual));
    }
    snake_f32(ctx, x, weights_.get(base + "3.alpha"), in_ch, len);
    const int new_len = len / stride;
    {
      Tensor out = Tensor::allocate(ctx, {out_ch, new_len}, aila::DType::f32);
      const int p = (stride + 1) / 2;
      const int left = 2 * p - (stride % 2);
      conv1d_f32(ctx, x, weights_.get(base + "4.weight"), weights_.get(base + "4.bias"),
                 out, in_ch, out_ch, len, new_len, 2 * stride, stride, 1, 1, left);
      retired.push_back(std::move(x)); x = std::move(out);
    }
    in_ch = out_ch;
    len = new_len;
  }
  mu = Tensor::allocate(ctx, {64, len}, aila::DType::f32);
  conv1d_f32(ctx, x, weights_.get("encoder.fc_mu.weight"),
             weights_.get("encoder.fc_mu.bias"), mu,
             in_ch, 64, len, len, 3, 1, 1, 1, 2);
  ctx.synchronize();  // x is a temporary input buffer freed on return
}

} // namespace voxcpm2
