#pragma once

#include "core/Context.hpp"
#include "core/Tensor.hpp"
#include "ops/Bnb4BitLinear.hpp"
#include "ops/Ops.hpp"
#include "utils/SafeTensors.hpp"
#include "VoxCPM2Ops.hpp"

#include <memory>
#include <string>
#include <vector>

namespace voxcpm2 {

struct MiniCPMConfig {
  int num_layers = 0;
  int hidden_size = 0;
  int intermediate_size = 0;
  int num_heads = 0;
  int num_kv_heads = 0;
  int head_dim = 0;
  float rms_eps = 1e-5f;
  float rope_theta = 10000.0f;
  bool use_rope = true;
  bool use_mup = false;
  float scale_depth = 1.0f;
  std::vector<float> rope_factors;
};

class LinearBias {
 public:
  void init(Context& ctx, ModelWeights& weights, const std::string& prefix,
            int in_features, int out_features, bool has_bias);
  void init_quantized(Context& ctx, ModelWeights& nf4_weights,
                      const std::string& weight_name,
                      int in_features, int out_features);
  void forward(Context& ctx, Tensor& input, Tensor& output, int rows);

 private:
  Linear linear_;
  Bnb4BitLinear nf4_;
  Bnb4BitLinearScratch nf4_scratch_;
  bool quantized_ = false;
  Tensor* bias_ = nullptr;
};

struct MiniCPMLayer {
  LinearBias q, k, v, o;
  LinearBias gate, up, down;
  Tensor* input_norm = nullptr;
  Tensor* post_norm = nullptr;
};

struct KVCaches {
  int layers = 0;
  int kv_heads = 0;
  int head_dim = 0;
  int capacity = 0;
  std::vector<Tensor> k;
  std::vector<Tensor> v;
};

// Scratch for one forward invocation shape. Kept per capacity so the decode
// path never reallocates scratch after the first request.
struct MiniCPMScratch {
  int rows = 0;
  Tensor hidden;
  Tensor normed;
  Tensor q;
  Tensor k;
  Tensor v;
  Tensor attn;
  Tensor proj;
  Tensor gate;
  Tensor up;
  Tensor merged;
  Tensor mask;
};

class MiniCPM {
 public:
  bool init(Context& ctx, ModelWeights& weights, const std::string& prefix,
            const MiniCPMConfig& cfg, bool with_embedding,
            ModelWeights* nf4_weights = nullptr);
  void init_caches(Context& ctx, KVCaches& caches, int max_seq_len) const;

  // Full non-cached pass (LocEnc / DiT). Causal or all-to-all attention.
  void forward_full(Context& ctx, const Tensor& input, int rows,
                    bool causal, Tensor& output);

  // Independent batch of bidirectional sequences packed as [batch*seq, H].
  void forward_full_batched(Context& ctx, const Tensor& input,
                            int batch, int seq, Tensor& output);

  // Causal prefill from position 0, storing K/V into caches.
  void prefill(Context& ctx, const Tensor& input, int rows,
               KVCaches& caches, Tensor& output);

  // One-token cached decode step. input is [1, hidden].
  void step(Context& ctx, const Tensor& input, int position,
            KVCaches& caches, Tensor& output);

  const MiniCPMConfig& config() const { return cfg_; }
  Tensor* embed_weight() const { return embed_; }
  int hidden_size() const { return cfg_.hidden_size; }

 private:
  void ensure_scratch(Context& ctx, MiniCPMScratch& s, int rows);
  void run_layer_full(Context& ctx, int layer_index, MiniCPMScratch& s,
                      int rows, bool causal);
  void run_layer_prefill(Context& ctx, int layer_index, MiniCPMScratch& s,
                         int rows, KVCaches& caches, int start_pos);
  void run_layer_step(Context& ctx, int layer_index, MiniCPMScratch& s,
                      KVCaches& caches, int position);

  MiniCPMConfig cfg_;
  bool loaded_ = false;
  std::vector<MiniCPMLayer> layers_;
  Tensor* final_norm_ = nullptr;
  Tensor* embed_ = nullptr;
  std::vector<float> rope_factors_;
  Tensor rope_factors_dev_;
  MiniCPMScratch full_scratch_;
  MiniCPMScratch step_scratch_;
  Tensor decode_scores_;
  Tensor dummy_scores_;
};

} // namespace voxcpm2
