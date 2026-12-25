#pragma once

#include "VoxCPM2Layers.hpp"
#include "VoxCPM2Ops.hpp"

#include <vector>
#include <memory>
#include <string>

namespace voxcpm2 {

// Local diffusion transformer for one patch (4 latent frames, 64 channels).
// The CFG pair shares x/t/cond/dt; the second branch's mu is zero, matching
// official VoxCPM2 2.0.3. The combined direction uses Zero-Star scaling.
class VoxCPMLocDiT {
 public:
  void init(Context& ctx, ModelWeights& weights,
            const MiniCPMConfig& decoder_cfg,
            ModelWeights* nf4_weights = nullptr);

  // mu: [2048] BF16 = concat(lm_to_dit, res_to_dit).
  // cond: [64,4] BF16 (the previous patch's latent).
  // noise: [64,4] BF16 initial diffusion noise.
  // out: [64,4] BF16 sampled latent patch.
  void sample(Context& ctx, const Tensor& mu, const Tensor& cond,
              const Tensor& noise, Tensor& out, int timesteps = 10,
              float cfg_value = 2.0f);
  bool enable_graph(Context& ctx, std::string* error = nullptr);
  bool graph_ready() const { return graph_ready_; }

  // Internal-stage entry point used by the numerical parity tests.
  void estimate(Context& ctx, const Tensor& mu, const Tensor& cond,
                const Tensor& x, int timestep_index, Tensor& out);
  void estimate_pair(Context& ctx, const Tensor& mu, const Tensor& cond,
                     const Tensor& x, int timestep_index,
                     Tensor& positive_out, Tensor& negative_out);
  const Tensor& time_table() const { return time_table_; }
  const std::vector<float>& t_span() const { return t_span_; }

 private:
  void sample_eager(Context& ctx, const Tensor& mu, const Tensor& cond,
                    const Tensor& noise, Tensor& out, float cfg_value,
                    int timesteps);
  void build_time_table(Context& ctx, int timesteps);
  void build_time_table_into(Context& ctx, int timesteps, Tensor& table,
                             std::vector<float>& span);

  MiniCPM decoder_;
  LinearBias in_proj_;
  LinearBias cond_proj_;
  LinearBias out_proj_;
  LinearBias time_linear_1_;
  LinearBias time_linear_2_;
  LinearBias delta_linear_1_;
  LinearBias delta_linear_2_;
  Tensor time_table_;      // [timesteps+1, 1024]
  std::vector<float> t_span_;
  Tensor dynamic_time_table_;
  std::vector<float> dynamic_t_span_;
  int dynamic_steps_ = 0;
  Tensor x_tokens_;        // [4,64]
  Tensor cond_proj_buf_;   // [4,1024]
  Tensor x_proj_buf_;      // [4,1024]
  Tensor seq_;             // [11,1024]
  Tensor hidden_;          // [11,1024]
  Tensor out_tokens_;      // [4,1024]
  Tensor out_proj_buf_;    // [4,64]
  Tensor direction_;       // [64,4]
  Tensor positive_;        // [64,4]
  Tensor seq_pair_;        // [22,1024]
  Tensor hidden_pair_;     // [22,1024]
  Tensor graph_mu_;
  Tensor graph_cond_;
  Tensor graph_noise_;
  Tensor graph_out_;
  struct GraphState;
  std::shared_ptr<GraphState> graph_state_;
  bool graph_ready_ = false;
};

} // namespace voxcpm2
