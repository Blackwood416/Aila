#pragma once

#include "../core/Context.hpp"
#include "../core/Tensor.hpp"

#include <cstddef>
#include <vector>

struct LoraAttachment {
    Tensor lora_a;         // (r, in_features) bf16 GPU
    Tensor lora_b;         // (output_rows, r) bf16 GPU
    float scaling = 1.0f;
    int output_offset = 0; // starting row offset in the output tensor
    int output_rows = 0;   // number of output rows this attachment covers
};

// Shared low-rank dynamic LoRA bypass owned by linear projection primitives
// (Linear, Bnb4BitLinear, MlxAffineLinear). Zero runtime overhead when empty.
class LoraBypass {
public:
    LoraBypass() = default;
    LoraBypass(LoraBypass&&) noexcept = default;
    LoraBypass& operator=(LoraBypass&&) noexcept = default;
    LoraBypass(const LoraBypass&) = delete;
    LoraBypass& operator=(const LoraBypass&) = delete;

    void Set(std::vector<LoraAttachment>&& attachments) {
        attachments_ = std::move(attachments);
    }

    // Validating setter that enforces rank/shape/range bounds against the host projection.
    void SetValidated(std::vector<LoraAttachment>&& attachments,
                      int in_features, int out_features);

    void Clear() noexcept {
        attachments_.clear();
        scratch_ = Tensor{};
    }

    bool Active() const noexcept { return !attachments_.empty(); }
    const std::vector<LoraAttachment>& Attachments() const noexcept { return attachments_; }

    // Accumulates y[row, offset : offset+rows] += ((x[row] @ A^T) @ B^T) * scale
    // across `rows` rows (rows >= 1) with explicit input/output row strides.
    void Apply(Context& ctx, const Tensor& input, Tensor& output,
               int rows, int in_features, int out_features) const;

private:
    float* EnsureScratch(Context& ctx, size_t count) const;

    std::vector<LoraAttachment> attachments_;
    mutable Tensor scratch_;
};
