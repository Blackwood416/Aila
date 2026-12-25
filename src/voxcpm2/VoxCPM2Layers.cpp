#include "VoxCPM2Layers.hpp"

#include <cmath>
#include <stdexcept>

using bf16 = sycl::ext::oneapi::bfloat16;

namespace voxcpm2 {

namespace {

constexpr int kRopePairs = 64;

void fill_zero_f32(Context& ctx, Tensor& t, int n) {
  auto* p = t.data_as<float>();
  ctx.queue().parallel_for(sycl::range<1>(static_cast<size_t>(n)), [=](sycl::id<1> id) {
    p[id[0]] = 0.0f;
  });
}

void fill_block_diag_mask_f32(Context& ctx, Tensor& mask, int batch, int seq) {
  auto* p = mask.data_as<float>();
  const int rows = batch * seq;
  ctx.queue().parallel_for(sycl::range<1>(static_cast<size_t>(rows) * rows),
                           [=](sycl::id<1> id) {
    const int i = static_cast<int>(id[0] / rows);
    const int j = static_cast<int>(id[0] % rows);
    p[id[0]] = (i / seq == j / seq) ? 0.0f : -3.402823466e+38f;
  });
}

} // namespace

void LinearBias::init(Context& ctx, ModelWeights& weights, const std::string& prefix,
                      int in_features, int out_features, bool has_bias) {
  linear_.init(ctx, weights.get(prefix + ".weight"), in_features, out_features, false, true);
  quantized_ = false;
  bias_ = has_bias ? &weights.get(prefix + ".bias") : nullptr;
}

void LinearBias::init_quantized(Context& ctx, ModelWeights& nf4_weights,
                                const std::string& weight_name,
                                int in_features, int out_features) {
  Bnb4BitWeightRef ref;
  std::string error;
  if (!LoadBnb4BitWeightRef(ctx, nf4_weights, weight_name, ref, &error, in_features)) {
    throw std::runtime_error("VoxCPM2 NF4 ref failed: " + error);
  }
  if (!nf4_.init(ctx, ref, &error)) {
    throw std::runtime_error("VoxCPM2 NF4 init failed: " + error);
  }
  if (nf4_.in_features() != in_features || nf4_.out_features() != out_features) {
    throw std::runtime_error("VoxCPM2 NF4 shape mismatch: " + weight_name);
  }
  bias_ = nullptr;
  quantized_ = true;
}

void LinearBias::forward(Context& ctx, Tensor& input, Tensor& output, int rows) {
  if (quantized_) {
    nf4_.forward(ctx, nf4_scratch_, input, output, rows);
    return;
  }
  if (bias_) {
    linear_.forward_bias(ctx, input, *bias_, output, rows);
  } else {
    linear_.forward(ctx, input, output, rows);
  }
}

bool MiniCPM::init(Context& ctx, ModelWeights& weights, const std::string& prefix,
                   const MiniCPMConfig& cfg, bool with_embedding,
                   ModelWeights* nf4_weights) {
  cfg_ = cfg;
  if (with_embedding) {
    embed_ = &weights.get(prefix + ".embed_tokens.weight");
  } else {
    embed_ = nullptr;
  }
  final_norm_ = &weights.get(prefix + ".norm.weight");
  layers_.resize(static_cast<size_t>(cfg.num_layers));
  for (int i = 0; i < cfg.num_layers; ++i) {
    const std::string base = prefix + ".layers." + std::to_string(i);
    auto& l = layers_[static_cast<size_t>(i)];
    auto init_linear = [&](LinearBias& dst, const char* suffix, int in_f, int out_f) {
      const std::string short_name = base + suffix;
      if (nf4_weights && nf4_weights->has(short_name + ".weight")) {
        dst.init_quantized(ctx, *nf4_weights, short_name + ".weight", in_f, out_f);
      } else {
        dst.init(ctx, weights, short_name, in_f, out_f, false);
      }
    };
    init_linear(l.q, ".self_attn.q_proj", cfg.hidden_size, cfg.num_heads * cfg.head_dim);
    init_linear(l.k, ".self_attn.k_proj", cfg.hidden_size, cfg.num_kv_heads * cfg.head_dim);
    init_linear(l.v, ".self_attn.v_proj", cfg.hidden_size, cfg.num_kv_heads * cfg.head_dim);
    init_linear(l.o, ".self_attn.o_proj", cfg.num_heads * cfg.head_dim, cfg.hidden_size);
    init_linear(l.gate, ".mlp.gate_proj", cfg.hidden_size, cfg.intermediate_size);
    init_linear(l.up, ".mlp.up_proj", cfg.hidden_size, cfg.intermediate_size);
    init_linear(l.down, ".mlp.down_proj", cfg.intermediate_size, cfg.hidden_size);
    l.input_norm = &weights.get(base + ".input_layernorm.weight");
    l.post_norm = &weights.get(base + ".post_attention_layernorm.weight");
  }

  decode_scores_ = Tensor::allocate(
      ctx, {cfg.num_heads, static_cast<int64_t>(32768)}, aila::DType::f32);
  dummy_scores_ = Tensor::allocate(ctx, {1}, aila::DType::f32);
  full_scratch_ = MiniCPMScratch{};
  step_scratch_ = MiniCPMScratch{};
  if (cfg.use_rope) {
    rope_factors_ = cfg.rope_factors;
    if (static_cast<int>(rope_factors_.size()) < kRopePairs) {
      throw std::runtime_error("voxcpm2: MiniCPM requires the 64-entry LongRoPE factors");
    }
    rope_factors_dev_ = Tensor::allocate(ctx, {kRopePairs}, aila::DType::f32);
    ctx.memcpy_h2d(rope_factors_dev_.data(), rope_factors_.data(),
                   kRopePairs * sizeof(float));
  }
  loaded_ = true;
  return true;
}

void MiniCPM::init_caches(Context& ctx, KVCaches& caches, int max_seq_len) const {
  caches.layers = cfg_.num_layers;
  caches.kv_heads = cfg_.num_kv_heads;
  caches.head_dim = cfg_.head_dim;
  caches.capacity = max_seq_len;
  caches.k.clear();
  caches.v.clear();
  caches.k.reserve(static_cast<size_t>(cfg_.num_layers));
  caches.v.reserve(static_cast<size_t>(cfg_.num_layers));
  for (int i = 0; i < cfg_.num_layers; ++i) {
    caches.k.push_back(Tensor::allocate(
        ctx, {cfg_.num_kv_heads, max_seq_len, cfg_.head_dim}, aila::DType::bf16));
    caches.v.push_back(Tensor::allocate(
        ctx, {cfg_.num_kv_heads, max_seq_len, cfg_.head_dim}, aila::DType::bf16));
  }
}

void MiniCPM::ensure_scratch(Context& ctx, MiniCPMScratch& s, int rows) {
  if (s.rows == rows && s.hidden.valid()) return;
  if (s.hidden.valid()) ctx.synchronize();
  s = MiniCPMScratch{};
  s.rows = rows;
  s.hidden = Tensor::allocate(ctx, {rows, cfg_.hidden_size});
  s.normed = Tensor::allocate(ctx, {rows, cfg_.hidden_size});
  s.q = Tensor::allocate(ctx, {rows, cfg_.num_heads * cfg_.head_dim});
  s.k = Tensor::allocate(ctx, {rows, cfg_.num_kv_heads * cfg_.head_dim});
  s.v = Tensor::allocate(ctx, {rows, cfg_.num_kv_heads * cfg_.head_dim});
  s.attn = Tensor::allocate(ctx, {rows, cfg_.num_heads * cfg_.head_dim});
  s.proj = Tensor::allocate(ctx, {rows, cfg_.hidden_size});
  s.gate = Tensor::allocate(ctx, {rows, cfg_.intermediate_size});
  s.up = Tensor::allocate(ctx, {rows, cfg_.intermediate_size});
  s.merged = Tensor::allocate(ctx, {rows, cfg_.intermediate_size});
  if (rows > 1) {
    s.mask = Tensor::allocate(ctx, {rows, rows}, aila::DType::f32);
    fill_zero_f32(ctx, s.mask, rows * rows);
  }
}

void MiniCPM::run_layer_full(Context& ctx, int layer_index, MiniCPMScratch& s,
                             int rows, bool causal) {
  auto& l = layers_[static_cast<size_t>(layer_index)];
  const int H = cfg_.hidden_size;
  const int qdim = cfg_.num_heads * cfg_.head_dim;
  const int kdim = cfg_.num_kv_heads * cfg_.head_dim;
  const int FF = cfg_.intermediate_size;
  ops::rms_norm(ctx, s.hidden, *l.input_norm, cfg_.rms_eps, s.normed, rows, H);
  l.q.forward(ctx, s.normed, s.q, rows);
  l.k.forward(ctx, s.normed, s.k, rows);
  l.v.forward(ctx, s.normed, s.v, rows);
  if (cfg_.use_rope) {
    apply_long_rope(ctx, s.q, s.k, rows, 0, cfg_.num_heads, cfg_.num_kv_heads,
                    cfg_.head_dim, cfg_.rope_theta, rope_factors_dev_.data_as<float>());
  }
  if (causal) {
    ops::attention_prefill(ctx, s.q, s.k, s.v, s.attn, dummy_scores_,
                           rows, cfg_.num_heads, cfg_.num_kv_heads, cfg_.head_dim);
  } else {
    scale_bf16(ctx, s.q, rows * qdim,
               1.0f / std::sqrt(static_cast<float>(cfg_.head_dim)));
    ops::attention_prefill_masked(ctx, s.q, s.k, s.v, s.mask, s.attn,
                                  dummy_scores_, rows, rows, cfg_.num_heads,
                                  cfg_.num_kv_heads, cfg_.head_dim);
  }
  l.o.forward(ctx, s.attn, s.proj, rows);
  ops::residual_add(ctx, s.hidden, s.proj, rows * H);
  ops::rms_norm(ctx, s.hidden, *l.post_norm, cfg_.rms_eps, s.normed, rows, H);
  l.gate.forward(ctx, s.normed, s.gate, rows);
  l.up.forward(ctx, s.normed, s.up, rows);
  ops::swiglu(ctx, s.gate, s.up, s.merged, rows * FF);
  l.down.forward(ctx, s.merged, s.proj, rows);
  ops::residual_add(ctx, s.hidden, s.proj, rows * H);
}

void MiniCPM::forward_full_batched(Context& ctx, const Tensor& input,
                                   int batch, int seq, Tensor& output) {
  const int rows = batch * seq;
  ensure_scratch(ctx, full_scratch_, rows);
  ops::copy_tensor(ctx, const_cast<Tensor&>(input), full_scratch_.hidden,
                   rows * cfg_.hidden_size);
  fill_block_diag_mask_f32(ctx, full_scratch_.mask, batch, seq);
  for (int i = 0; i < cfg_.num_layers; ++i) {
    run_layer_full(ctx, i, full_scratch_, rows, false);
  }
  ops::rms_norm(ctx, full_scratch_.hidden, *final_norm_, cfg_.rms_eps,
                output, rows, cfg_.hidden_size);
}

void MiniCPM::forward_full(Context& ctx, const Tensor& input, int rows,
                           bool causal, Tensor& output) {
  ensure_scratch(ctx, full_scratch_, rows);
  ops::copy_tensor(ctx, const_cast<Tensor&>(input), full_scratch_.hidden, rows * cfg_.hidden_size);
  if (!causal) {
    fill_zero_f32(ctx, full_scratch_.mask, rows * rows);
  }
  for (int i = 0; i < cfg_.num_layers; ++i) {
    run_layer_full(ctx, i, full_scratch_, rows, causal);
  }
  ops::rms_norm(ctx, full_scratch_.hidden, *final_norm_, cfg_.rms_eps,
                output, rows, cfg_.hidden_size);
}

void MiniCPM::run_layer_prefill(Context& ctx, int layer_index, MiniCPMScratch& s,
                                int rows, KVCaches& caches, int start_pos) {
  auto& l = layers_[static_cast<size_t>(layer_index)];
  const int H = cfg_.hidden_size;
  const int qdim = cfg_.num_heads * cfg_.head_dim;
  const int kdim = cfg_.num_kv_heads * cfg_.head_dim;
  const int FF = cfg_.intermediate_size;
  ops::rms_norm(ctx, s.hidden, *l.input_norm, cfg_.rms_eps, s.normed, rows, H);
  l.q.forward(ctx, s.normed, s.q, rows);
  l.k.forward(ctx, s.normed, s.k, rows);
  l.v.forward(ctx, s.normed, s.v, rows);
  if (cfg_.use_rope) {
    apply_long_rope(ctx, s.q, s.k, rows, start_pos, cfg_.num_heads,
                    cfg_.num_kv_heads, cfg_.head_dim, cfg_.rope_theta,
                    rope_factors_dev_.data_as<float>());
  }
  ops::copy_to_cache(ctx, s.k, caches.k[static_cast<size_t>(layer_index)], rows,
                     start_pos, cfg_.num_kv_heads, cfg_.head_dim, caches.capacity);
  ops::copy_to_cache(ctx, s.v, caches.v[static_cast<size_t>(layer_index)], rows,
                     start_pos, cfg_.num_kv_heads, cfg_.head_dim, caches.capacity);
  if (start_pos == 0) {
    ops::attention_prefill(ctx, s.q, s.k, s.v, s.attn, dummy_scores_,
                           rows, cfg_.num_heads, cfg_.num_kv_heads, cfg_.head_dim);
  } else {
    ops::attention_prefill_cached(ctx, s.q, caches.k[static_cast<size_t>(layer_index)],
                                  caches.v[static_cast<size_t>(layer_index)], s.attn,
                                  dummy_scores_, rows, start_pos, cfg_.num_heads,
                                  cfg_.num_kv_heads, cfg_.head_dim, caches.capacity);
  }
  l.o.forward(ctx, s.attn, s.proj, rows);
  ops::residual_add(ctx, s.hidden, s.proj, rows * H);
  ops::rms_norm(ctx, s.hidden, *l.post_norm, cfg_.rms_eps, s.normed, rows, H);
  l.gate.forward(ctx, s.normed, s.gate, rows);
  l.up.forward(ctx, s.normed, s.up, rows);
  ops::swiglu(ctx, s.gate, s.up, s.merged, rows * FF);
  l.down.forward(ctx, s.merged, s.proj, rows);
  ops::residual_add(ctx, s.hidden, s.proj, rows * H);
}

void MiniCPM::prefill(Context& ctx, const Tensor& input, int rows,
                      KVCaches& caches, Tensor& output) {
  ensure_scratch(ctx, full_scratch_, rows);
  ops::copy_tensor(ctx, const_cast<Tensor&>(input), full_scratch_.hidden,
                   rows * cfg_.hidden_size);
  for (int i = 0; i < cfg_.num_layers; ++i) {
    run_layer_prefill(ctx, i, full_scratch_, rows, caches, 0);
  }
  ops::rms_norm(ctx, full_scratch_.hidden, *final_norm_, cfg_.rms_eps,
                output, rows, cfg_.hidden_size);
}

void MiniCPM::run_layer_step(Context& ctx, int layer_index, MiniCPMScratch& s,
                             KVCaches& caches, int position) {
  auto& l = layers_[static_cast<size_t>(layer_index)];
  const int H = cfg_.hidden_size;
  const int qdim = cfg_.num_heads * cfg_.head_dim;
  const int FF = cfg_.intermediate_size;
  ops::rms_norm(ctx, s.hidden, *l.input_norm, cfg_.rms_eps, s.normed, 1, H);
  l.q.forward(ctx, s.normed, s.q, 1);
  l.k.forward(ctx, s.normed, s.k, 1);
  l.v.forward(ctx, s.normed, s.v, 1);
  if (cfg_.use_rope) {
    apply_long_rope(ctx, s.q, s.k, 1, position, cfg_.num_heads,
                    cfg_.num_kv_heads, cfg_.head_dim, cfg_.rope_theta,
                    rope_factors_dev_.data_as<float>());
  }
  ops::copy_to_cache(ctx, s.k, caches.k[static_cast<size_t>(layer_index)], 1,
                     position, cfg_.num_kv_heads, cfg_.head_dim, caches.capacity);
  ops::copy_to_cache(ctx, s.v, caches.v[static_cast<size_t>(layer_index)], 1,
                     position, cfg_.num_kv_heads, cfg_.head_dim, caches.capacity);
  ops::attention_decode(ctx, s.q, caches.k[static_cast<size_t>(layer_index)],
                        caches.v[static_cast<size_t>(layer_index)], s.attn,
                        decode_scores_, cfg_.num_heads, cfg_.num_kv_heads,
                        cfg_.head_dim, position + 1);
  l.o.forward(ctx, s.attn, s.proj, 1);
  ops::residual_add(ctx, s.hidden, s.proj, H);
  ops::rms_norm(ctx, s.hidden, *l.post_norm, cfg_.rms_eps, s.normed, 1, H);
  l.gate.forward(ctx, s.normed, s.gate, 1);
  l.up.forward(ctx, s.normed, s.up, 1);
  ops::swiglu(ctx, s.gate, s.up, s.merged, FF);
  l.down.forward(ctx, s.merged, s.proj, 1);
  ops::residual_add(ctx, s.hidden, s.proj, H);
}

void MiniCPM::step(Context& ctx, const Tensor& input, int position,
                   KVCaches& caches, Tensor& output) {
  ensure_scratch(ctx, step_scratch_, 1);
  ops::copy_tensor(ctx, const_cast<Tensor&>(input), step_scratch_.hidden,
                   cfg_.hidden_size);
  for (int i = 0; i < cfg_.num_layers; ++i) {
    run_layer_step(ctx, i, step_scratch_, caches, position);
  }
  ops::rms_norm(ctx, step_scratch_.hidden, *final_norm_, cfg_.rms_eps,
                output, 1, cfg_.hidden_size);
}

} // namespace voxcpm2
