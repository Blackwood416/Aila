#pragma once

#include "../core/Context.hpp"
#include "../core/Tensor.hpp"
#include "LoraRuntime.hpp"
#include "../utils/SafeTensors.hpp"

#include <string>
#include <vector>

class MlxAffineLinear {
public:
    MlxAffineLinear() = default;
    MlxAffineLinear(MlxAffineLinear&& other) noexcept
        : weight_(std::move(other.weight_)),
          owned_packed_weight_(std::move(other.owned_packed_weight_)),
          owned_scales_(std::move(other.owned_scales_)),
          owned_biases_(std::move(other.owned_biases_)),
          in_features_(other.in_features_),
          out_features_(other.out_features_),
          bits_(other.bits_),
          group_size_(other.group_size_),
          lora_(std::move(other.lora_)) {
        fixup_owned_ptrs(other);
    }
    MlxAffineLinear& operator=(MlxAffineLinear&& other) noexcept {
        if (this != &other) {
            weight_ = std::move(other.weight_);
            owned_packed_weight_ = std::move(other.owned_packed_weight_);
            owned_scales_ = std::move(other.owned_scales_);
            owned_biases_ = std::move(other.owned_biases_);
            in_features_ = other.in_features_;
            out_features_ = other.out_features_;
            bits_ = other.bits_;
            group_size_ = other.group_size_;
            lora_ = std::move(other.lora_);
            fixup_owned_ptrs(other);
        }
        return *this;
    }
    MlxAffineLinear(const MlxAffineLinear&) = delete;
    MlxAffineLinear& operator=(const MlxAffineLinear&) = delete;

    bool init(Context& ctx, const MlxAffineWeightRef& weight,
              std::string* error_message = nullptr);

    bool init_fused_rows(Context& ctx,
                         const MlxAffineLinear& first,
                         const MlxAffineLinear& second,
                         std::string* error_message = nullptr);
    bool init_fused_rows(Context& ctx,
                         const MlxAffineLinear& first,
                         const MlxAffineLinear& second,
                         const MlxAffineLinear& third,
                         std::string* error_message = nullptr);
    bool init_fused_rows(Context& ctx,
                         const MlxAffineLinear& first,
                         const MlxAffineLinear& second,
                         const MlxAffineLinear& third,
                         const MlxAffineLinear& fourth,
                         std::string* error_message = nullptr);

    void forward(Context& ctx, Tensor& input, Tensor& output, int seq_len) const;
    void ForwardDecodeRows(Context& ctx, Tensor& input, Tensor& output, int rows) const;
    void embedding_lookup(Context& ctx, const int* token_ids_device,
                          int count, Tensor& output) const;

    static bool try_forward_decode_gate_up_swiglu(Context& ctx,
                                                  const MlxAffineLinear& fused_gate_up,
                                                  Tensor& input,
                                                  Tensor& output,
                                                  int ff_dim,
                                                  int rows = 1);

    bool valid() const { return weight_.valid(); }
    bool supports_decode_graph() const { return weight_.valid() && !lora_.Active(); }

    void set_lora(std::vector<LoraAttachment>&& attachments) {
        lora_.Set(std::move(attachments));
    }
    void clear_lora() noexcept { lora_.Clear(); }
    bool has_lora() const noexcept { return lora_.Active(); }

    int in_features() const { return in_features_; }
    int out_features() const { return out_features_; }
    int bits() const { return bits_; }
    int group_size() const { return group_size_; }

    const Tensor* packed_weight_tensor() const { return weight_.packed_weight; }
    const Tensor* scales_tensor() const { return weight_.scales; }
    const Tensor* biases_tensor() const { return weight_.biases; }

private:
    void fixup_owned_ptrs(MlxAffineLinear& other) noexcept {
        if (weight_.packed_weight == &other.owned_packed_weight_) {
            weight_.packed_weight = &owned_packed_weight_;
        }
        if (weight_.scales == &other.owned_scales_) {
            weight_.scales = &owned_scales_;
        }
        if (weight_.biases == &other.owned_biases_) {
            weight_.biases = &owned_biases_;
        }
        other.weight_.packed_weight = nullptr;
        other.weight_.scales = nullptr;
        other.weight_.biases = nullptr;
        other.in_features_ = 0;
        other.out_features_ = 0;
        other.bits_ = 0;
        other.group_size_ = 0;
    }

    bool init_fused_rows_impl(Context& ctx,
                              const std::vector<const MlxAffineLinear*>& sources,
                              std::string* error_message);

    MlxAffineWeightRef weight_{};
    Tensor owned_packed_weight_;
    Tensor owned_scales_;
    Tensor owned_biases_;
    int in_features_ = 0;
    int out_features_ = 0;
    int bits_ = 0;
    int group_size_ = 0;
    LoraBypass lora_;
};
