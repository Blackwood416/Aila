#include "VoxCPM2DiT.hpp"

#include <sycl/ext/oneapi/experimental/graph.hpp>

#include <cmath>
#include <iostream>
#include <stdexcept>

using bf16 = sycl::ext::oneapi::bfloat16;

namespace voxcpm2 {

namespace {

// Exact BF16 values produced by VoxCPM2's default 10-step schedule with
// sway_sampling_coef=1.0. Kept as host constants so both time embedding and
// Euler integration use the same rounded clock.
constexpr float kTSpan10[11] = {
    1.0f, 0.953125f, 0.91015625f, 0.8515625f, 0.7890625f, 0.70703125f,
    0.609375f, 0.4921875f, 0.349609375f, 0.1884765625f, 0.0f,
};

float log_10000_over_511() {
  return std::log(10000.0f) / 511.0f;
}

} // namespace

void VoxCPMLocDiT::init(Context& ctx, ModelWeights& weights,
                        const MiniCPMConfig& decoder_cfg,
                        ModelWeights* nf4_weights) {
  const std::string p = "feat_decoder.estimator";
  decoder_.init(ctx, weights, p + ".decoder", decoder_cfg, false, nf4_weights);
  in_proj_.init(ctx, weights, p + ".in_proj", 64, 1024, true);
  cond_proj_.init(ctx, weights, p + ".cond_proj", 64, 1024, true);
  out_proj_.init(ctx, weights, p + ".out_proj", 1024, 64, true);
  time_linear_1_.init(ctx, weights, p + ".time_mlp.linear_1", 1024, 1024, true);
  time_linear_2_.init(ctx, weights, p + ".time_mlp.linear_2", 1024, 1024, true);
  delta_linear_1_.init(ctx, weights, p + ".delta_time_mlp.linear_1", 1024, 1024, true);
  delta_linear_2_.init(ctx, weights, p + ".delta_time_mlp.linear_2", 1024, 1024, true);
  x_tokens_ = Tensor::allocate(ctx, {4, 64});
  cond_proj_buf_ = Tensor::allocate(ctx, {4, 1024});
  x_proj_buf_ = Tensor::allocate(ctx, {4, 1024});
  seq_ = Tensor::allocate(ctx, {11, 1024});
  hidden_ = Tensor::allocate(ctx, {11, 1024});
  out_tokens_ = Tensor::allocate(ctx, {4, 1024});
  out_proj_buf_ = Tensor::allocate(ctx, {4, 64});
  direction_ = Tensor::allocate(ctx, {64, 4});
  positive_ = Tensor::allocate(ctx, {64, 4});
  seq_pair_ = Tensor::allocate(ctx, {22, 1024});
  hidden_pair_ = Tensor::allocate(ctx, {22, 1024});
  build_time_table(ctx, 10);
}

void VoxCPMLocDiT::build_time_table_into(Context& ctx, int timesteps,
                                         Tensor& table, std::vector<float>& span) {
  if (timesteps < 1 || timesteps > 100) {
    throw std::runtime_error("voxcpm2: CFM timesteps must be in 1..100");
  }
  const int rows = timesteps + 1;
  if (timesteps == 10) {
    span.assign(kTSpan10, kTSpan10 + 11);
  } else {
    span.resize(static_cast<size_t>(rows));
    for (int r = 0; r < rows; ++r) {
      const float x = 1.0f - static_cast<float>(r) / static_cast<float>(timesteps);
      span[static_cast<size_t>(r)] =
          x + (std::cos(3.14159265358979323846f * 0.5f * x) - 1.0f + x);
    }
  }
  constexpr int kHidden = 1024;
  std::vector<bf16> sin_time(static_cast<size_t>(rows) * kHidden);
  std::vector<bf16> sin_dt(static_cast<size_t>(rows) * kHidden);
  const float inv = log_10000_over_511();
  for (int r = 0; r < rows; ++r) {
    const float tv = span[static_cast<size_t>(r)];
    for (int i = 0; i < kHidden / 2; ++i) {
      const float e = std::exp(-static_cast<float>(i) * inv);
      const float angle = 1000.0f * tv * e;
      sin_time[static_cast<size_t>(r) * kHidden + i] = bf16(std::sin(angle));
      sin_time[static_cast<size_t>(r) * kHidden + 512 + i] = bf16(std::cos(angle));
      sin_dt[static_cast<size_t>(r) * kHidden + i] = bf16(0.0f);
      sin_dt[static_cast<size_t>(r) * kHidden + 512 + i] = bf16(1.0f);
    }
  }
  Tensor time_in = Tensor::allocate(ctx, {rows, kHidden});
  Tensor dt_in = Tensor::allocate(ctx, {rows, kHidden});
  ctx.memcpy_h2d(time_in.data(), sin_time.data(), sin_time.size() * sizeof(bf16));
  ctx.memcpy_h2d(dt_in.data(), sin_dt.data(), sin_dt.size() * sizeof(bf16));
  Tensor t1 = Tensor::allocate(ctx, {rows, kHidden});
  Tensor t2 = Tensor::allocate(ctx, {rows, kHidden});
  Tensor d1 = Tensor::allocate(ctx, {rows, kHidden});
  Tensor d2 = Tensor::allocate(ctx, {rows, kHidden});
  time_linear_1_.forward(ctx, time_in, t1, rows);
  silu_bf16_inplace(ctx, t1, rows * kHidden);
  time_linear_2_.forward(ctx, t1, t2, rows);
  delta_linear_1_.forward(ctx, dt_in, d1, rows);
  silu_bf16_inplace(ctx, d1, rows * kHidden);
  delta_linear_2_.forward(ctx, d1, d2, rows);
  table = Tensor::allocate(ctx, {rows, kHidden});
  combine_two_bf16(ctx, table, t2, d2, rows * kHidden);
  ctx.synchronize();  // temporary time/delta buffers are freed on return
}

void VoxCPMLocDiT::build_time_table(Context& ctx, int timesteps) {
  build_time_table_into(ctx, timesteps, time_table_, t_span_);
}

void VoxCPMLocDiT::estimate(Context& ctx, const Tensor& mu, const Tensor& cond,
                            const Tensor& x, int timestep_index, Tensor& out) {
  transpose_2d_bf16(ctx, const_cast<Tensor&>(x), x_tokens_, 64, 4);
  in_proj_.forward(ctx, x_tokens_, x_proj_buf_, 4);
  transpose_2d_bf16(ctx, const_cast<Tensor&>(cond), x_tokens_, 64, 4);
  cond_proj_.forward(ctx, x_tokens_, cond_proj_buf_, 4);

  auto time_row = Tensor::view(ctx, (dynamic_steps_ > 0 ? dynamic_time_table_ : time_table_).data_as<bf16>() +
                                          static_cast<size_t>(timestep_index) * 1024,
                                {1, 1024});
  pack_dit_sequence_bf16(ctx, seq_, mu, time_row, cond_proj_buf_, x_proj_buf_);
  decoder_.forward_full(ctx, seq_, 11, false, hidden_);

  auto slice = Tensor::view(ctx, hidden_.data_as<bf16>() + 7ULL * 1024, {4, 1024});
  out_proj_.forward(ctx, slice, out_proj_buf_, 4);
  transpose_2d_bf16(ctx, out_proj_buf_, out, 4, 64);
}

void VoxCPMLocDiT::estimate_pair(Context& ctx, const Tensor& mu, const Tensor& cond,
                                 const Tensor& x, int timestep_index,
                                 Tensor& positive_out, Tensor& negative_out) {
  transpose_2d_bf16(ctx, const_cast<Tensor&>(x), x_tokens_, 64, 4);
  in_proj_.forward(ctx, x_tokens_, x_proj_buf_, 4);
  transpose_2d_bf16(ctx, const_cast<Tensor&>(cond), x_tokens_, 64, 4);
  cond_proj_.forward(ctx, x_tokens_, cond_proj_buf_, 4);
  auto time_row = Tensor::view(ctx, (dynamic_steps_ > 0 ? dynamic_time_table_ : time_table_).data_as<bf16>() +
                                          static_cast<size_t>(timestep_index) * 1024,
                                {1, 1024});
  pack_dit_sequence_pair_bf16(ctx, seq_pair_, mu, time_row, cond_proj_buf_, x_proj_buf_);
  decoder_.forward_full_batched(ctx, seq_pair_, 2, 11, hidden_pair_);

  auto pos_rows = Tensor::view(ctx, hidden_pair_.data_as<bf16>() + 7ULL * 1024,
                               {4, 1024});
  out_proj_.forward(ctx, pos_rows, out_proj_buf_, 4);
  transpose_2d_bf16(ctx, out_proj_buf_, positive_out, 4, 64);
  auto neg_rows = Tensor::view(ctx, hidden_pair_.data_as<bf16>() + 18ULL * 1024,
                               {4, 1024});
  out_proj_.forward(ctx, neg_rows, out_proj_buf_, 4);
  transpose_2d_bf16(ctx, out_proj_buf_, negative_out, 4, 64);
}

struct VoxCPMLocDiT::GraphState {
  using ExecGraph = sycl::ext::oneapi::experimental::command_graph<
      sycl::ext::oneapi::experimental::graph_state::executable>;
  std::unique_ptr<ExecGraph> exec;
};

void VoxCPMLocDiT::sample_eager(Context& ctx, const Tensor& mu, const Tensor& cond,
                                const Tensor& noise, Tensor& out, float cfg_value,
                                int timesteps) {
  const std::vector<float>& span = dynamic_steps_ > 0 ? dynamic_t_span_ : t_span_;
  ops::copy_tensor(ctx, const_cast<Tensor&>(noise), out, 64 * 4);
  float t = span[0];
  float dt = span[0] - span[1];
  const int zero_init_steps = std::max(1, static_cast<int>((timesteps + 1) * 0.04));
  for (int step = 1; step <= timesteps; ++step) {
    if (step > zero_init_steps) {
      estimate_pair(ctx, mu, cond, out, step - 1, positive_, direction_);
      cfg_zero_star_bf16(ctx, positive_, direction_, direction_, cfg_value, 64 * 4);
      euler_update_bf16(ctx, out, direction_, dt, 64 * 4);
    }
    t = t - dt;
    if (step < timesteps) {
      dt = t - span[static_cast<size_t>(step + 1)];
    }
  }
}

void VoxCPMLocDiT::sample(Context& ctx, const Tensor& mu, const Tensor& cond,
                          const Tensor& noise, Tensor& out, int timesteps,
                          float cfg_value) {
  if (timesteps == 10) {
    dynamic_steps_ = 0;
    if (graph_ready_ && cfg_value == 2.0f) {
      ops::copy_tensor(ctx, const_cast<Tensor&>(mu), graph_mu_, 2048);
      ops::copy_tensor(ctx, const_cast<Tensor&>(cond), graph_cond_, 64 * 4);
      ops::copy_tensor(ctx, const_cast<Tensor&>(noise), graph_noise_, 64 * 4);
      ctx.queue().ext_oneapi_graph(*graph_state_->exec);
      ops::copy_tensor(ctx, graph_out_, out, 64 * 4);
      return;
    }
    sample_eager(ctx, mu, cond, noise, out, cfg_value, timesteps);
    return;
  }
  if (dynamic_steps_ != timesteps) {
    build_time_table_into(ctx, timesteps, dynamic_time_table_, dynamic_t_span_);
    dynamic_steps_ = timesteps;
  }
  sample_eager(ctx, mu, cond, noise, out, cfg_value, timesteps);
}

bool VoxCPMLocDiT::enable_graph(Context& ctx, std::string* error) {
  if (graph_ready_) return true;
  try {
    using namespace sycl::ext::oneapi::experimental;
    graph_mu_ = Tensor::allocate(ctx, {2048});
    graph_cond_ = Tensor::allocate(ctx, {64, 4});
    graph_noise_ = Tensor::allocate(ctx, {64, 4});
    graph_out_ = Tensor::allocate(ctx, {64, 4});
    fill_zero_bf16(ctx, graph_mu_, 2048);
    fill_zero_bf16(ctx, graph_cond_, 64 * 4);
    fill_zero_bf16(ctx, graph_noise_, 64 * 4);
    // Warm up kernel bundles and lazy scratch before recording.
    dynamic_steps_ = 0;
    sample_eager(ctx, graph_mu_, graph_cond_, graph_noise_, graph_out_, 2.0f, 10);
    sample_eager(ctx, graph_mu_, graph_cond_, graph_noise_, graph_out_, 2.0f, 10);
    ctx.synchronize();

    command_graph<graph_state::modifiable> graph(ctx.queue());
    graph.begin_recording(ctx.queue());
    sample_eager(ctx, graph_mu_, graph_cond_, graph_noise_, graph_out_, 2.0f, 10);
    graph.end_recording();
    ctx.synchronize();
    auto state = std::make_shared<GraphState>();
    state->exec = std::make_unique<GraphState::ExecGraph>(graph.finalize());
    graph_state_ = std::move(state);
    graph_ready_ = true;
    if (error) error->clear();
    return true;
  } catch (const std::exception& e) {
    graph_ready_ = false;
    if (error) *error = e.what();
    return false;
  }
}

} // namespace voxcpm2
