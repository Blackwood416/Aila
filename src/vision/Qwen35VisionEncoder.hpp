#pragma once

#include "engine/Types.hpp"
#include "utils/SafeTensors.hpp"
#include "../ops/Bnb4BitLinear.hpp"
#include "../ops/Ops.hpp"
#include <string>
#include <vector>
#include <deque>
#include <cstdint>
#include "IVisionEncoder.hpp"

class Context;

namespace aila {
namespace vision {

class Qwen35VisionEncoder : public IVisionEncoder {
public:
    ~Qwen35VisionEncoder() override;

    bool load(Context& ctx,
              ModelWeights& weights,
              const ModelSpec& spec,
              const std::string& model_dir,
              std::string* error_message) override;

    bool ready() const override { return loaded_; }
    int out_hidden_size() const override { return out_hidden_size_; }

    bool encode_image(const std::string& uri,
                      VisionEncodeResult& out,
                      std::string* error_message) override;
    bool encode_image(const ContentPart& part,
                      VisionEncodeResult& out,
                      std::string* error_message) override;
    bool warmup(std::string* error_message) override;

private:
    struct VisionLinear {
        bool is_nf4 = false;
        int out_features = 0;
        Linear dense;
        Bnb4BitLinear bnb4;

        void init_dense(Context& ctx, Tensor& weight, int in_f, int out_f) {
            is_nf4 = false;
            out_features = out_f;
            bnb4 = Bnb4BitLinear();
            dense = Linear();
            dense.init(ctx, weight, in_f, out_f);
        }

        bool init_nf4(Context& ctx, const Bnb4BitWeightRef& ref, std::string* err) {
            dense = Linear();
            bnb4 = Bnb4BitLinear();
            if (!bnb4.init(ctx, ref, err)) {
                return false;
            }
            bnb4.set_allow_async_dequant(true);
            bnb4.set_direct_prefill_io(true);
            is_nf4 = true;
            out_features = bnb4.out_features();
            return true;
        }

        void forward(Context& ctx, Tensor& in, Tensor& out, int rows, Bnb4BitLinearScratch& scratch) {
            if (is_nf4) {
                bnb4.forward(ctx, scratch, in, out, rows);
            } else {
                dense.forward(ctx, in, out, rows);
            }
        }

        void forward_bias(Context& ctx, Tensor& in, Tensor& bias, Tensor& out, int rows,
                          Bnb4BitLinearScratch& scratch) {
            if (is_nf4) {
                bnb4.forward(ctx, scratch, in, out, rows);
                ops::bias_add_inplace(ctx, out, bias, rows, out_features);
            } else {
                dense.forward_bias(ctx, in, bias, out, rows);
            }
        }

        void forward_bias_gelu_tanh(Context& ctx, Tensor& in, Tensor& bias, Tensor& out, int rows,
                                    Bnb4BitLinearScratch& scratch) {
            if (is_nf4) {
                bnb4.forward(ctx, scratch, in, out, rows);
                ops::bias_add_inplace(ctx, out, bias, rows, out_features);
                ops::gelu_tanh_inplace(ctx, out, rows * out_features);
            } else {
                dense.forward_bias_gelu_tanh(ctx, in, bias, out, rows);
            }
        }
    };

    struct BlockWeights {
        Tensor* ln1_weight = nullptr;
        Tensor* ln1_bias = nullptr;
        VisionLinear qkv;
        Tensor* qkv_bias = nullptr;
        VisionLinear proj;
        Tensor* proj_bias = nullptr;
        Tensor* ln2_weight = nullptr;
        Tensor* ln2_bias = nullptr;
        VisionLinear fc1;
        Tensor* fc1_bias = nullptr;
        VisionLinear fc2;
        Tensor* fc2_bias = nullptr;
    };

    struct RuntimeBuffers {
        Tensor image_rgb;      // u8 [bytes]
        Tensor patch_rows;     // bf16 [patch_cap, patch_dim]
        Tensor hidden_a;       // bf16 [patch_cap, hidden]
        Tensor hidden_b;       // bf16 [patch_cap, hidden]
        Tensor normed;         // bf16 [patch_cap, hidden]
        Tensor qkv;            // bf16 [patch_cap, 3 * hidden]
        Tensor q;              // bf16 [patch_cap, hidden]
        Tensor k;              // bf16 [patch_cap, hidden]
        Tensor v;              // bf16 [patch_cap, hidden]
        Tensor attn_out;       // bf16 [patch_cap, hidden]
        Tensor ffn;            // bf16 [patch_cap, intermediate]
        Tensor merger_normed;  // bf16 [out_cap, merger_in_dim]
        Tensor merger_hidden;  // bf16 [out_cap, merger_fc1_out]
        Tensor merger_out;     // bf16 [out_cap, out_hidden]
    };

    bool loaded_ = false;
    bool release_transient_buffers_ = false;
    Context* ctx_ = nullptr;

    int depth_ = 0;
    int hidden_size_ = 0;
    int intermediate_size_ = 0;
    int out_hidden_size_ = 0;
    int num_heads_ = 0;
    int head_dim_ = 0;
    int patch_size_ = 16;
    int merge_size_ = 2;

    int min_tokens_ = 1;
    int max_tokens_ = 1024;
    int min_pixels_ = 256 * 256;
    int max_pixels_ = 1024 * 1024;

    float image_mean_[3] = {0.5f, 0.5f, 0.5f};
    float image_std_[3] = {0.5f, 0.5f, 0.5f};

    Tensor* patch_weight_ = nullptr;
    Tensor* patch_bias_ = nullptr;
    Linear patch_proj_;
    Tensor* pos_embed_ = nullptr;
    int pos_embed_len_ = 0;

    std::vector<BlockWeights> blocks_;

    Tensor* merger_norm_weight_ = nullptr;
    Tensor* merger_norm_bias_ = nullptr;
    VisionLinear merger_fc1_;
    Tensor* merger_fc1_bias_ = nullptr;
    int merger_fc1_out_ = 0;
    VisionLinear merger_fc2_;
    Tensor* merger_fc2_bias_ = nullptr;

    RuntimeBuffers buf_;
    Bnb4BitLinearScratch bnb_scratch_;
    Tensor empty_tensor_;
    std::deque<Tensor> owned_weights_;

    int image_bytes_capacity_ = 0;
    int patch_capacity_ = 0;
    int out_token_capacity_ = 0;

    std::vector<int> pos_y_host_;
    std::vector<int> pos_x_host_;
    int* pos_y_device_ = nullptr;
    int* pos_x_device_ = nullptr;
    int pos_capacity_ = 0;

    static bool read_image_rgb_from_memory(const uint8_t* data,
                                           size_t size,
                                           int& width,
                                           int& height,
                                           std::vector<uint8_t>& rgb,
                                           std::string* error_message);

    static bool read_image_rgb(const std::string& uri,
                               int& width,
                               int& height,
                               std::vector<uint8_t>& rgb,
                               std::string* error_message);

    static void resize_rgb_bicubic(const std::vector<uint8_t>& src,
                                   int src_w,
                                   int src_h,
                                   int dst_w,
                                   int dst_h,
                                   std::vector<uint8_t>& dst);

    static void choose_target_size(int src_w,
                                   int src_h,
                                   int align,
                                   int min_pixels,
                                   int max_pixels,
                                   int& out_w,
                                   int& out_h);

    Tensor* get_tensor(ModelWeights& weights,
                       const std::string& name,
                       std::string* error_message,
                       bool required = true);
    Tensor* ensure_bf16_weight(Context& ctx,
                               ModelWeights& weights,
                               const std::string& name,
                               std::string* error_message,
                               bool required = true);
    bool prepare_patch_weight(Context& ctx,
                              ModelWeights& weights,
                              std::string* error_message);

    void ensure_runtime_buffers(int image_bytes,
                                int num_patches,
                                int out_tokens,
                                int merger_in_dim);
    void ensure_position_buffers(int num_patches);
    void release_runtime_buffers();
    void fill_merge_block_positions(int grid_w, int grid_h);

    bool encode_rgb_image(const std::string& uri,
                          int src_w,
                          int src_h,
                          const std::vector<uint8_t>& src_rgb,
                          double decode_ms,
                          bool profile,
                          VisionEncodeResult& out,
                          std::string* error_message);
    bool read_preprocessor(const std::string& model_dir, std::string* error_message);
};

} // namespace vision
} // namespace aila
