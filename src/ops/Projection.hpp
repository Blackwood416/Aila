#pragma once

#include "Bnb4BitLinear.hpp"
#include "MlxAffineLinear.hpp"
#include "Ops.hpp"
#include "../core/ExecutionPolicy.hpp"

#include <string>
#include <variant>
#include <vector>

struct ProjectionScratch {
    Bnb4BitLinearScratch bnb4;
};

// Deep-module projection seam unifying BF16 (Linear) and NF4 (Bnb4BitLinear)
// adapters behind a narrow, zero-vtable, move-only value interface.
class Projection {
public:
    Projection() = default;
    Projection(Projection&&) noexcept = default;
    Projection& operator=(Projection&&) noexcept = default;
    Projection(const Projection&) = delete;
    Projection& operator=(const Projection&) = delete;

    // Initialize BF16 dense adapter.
    // weight: [out_features, in_features] if preprocessed == false,
    //         [in_features, out_features] if preprocessed == true.
    bool InitBf16(Context& ctx, Tensor& weight, int in_features, int out_features,
                  bool preprocessed = false, bool prepare_gemv = true);

    // Initialize BNB NF4 quantized adapter.
    bool InitNf4(Context& ctx, const Bnb4BitWeightRef& weight,
                 std::string* error_message = nullptr);

    // Initialize MLX affine 4-bit / 8-bit quantized adapter.
    bool InitMlxAffine(Context& ctx, const MlxAffineWeightRef& weight,
                       std::string* error_message = nullptr);

    // Horizontally fuse 2..4 MLX affine projections sharing the same input dimension.
    bool InitMlxAffineFusedRows(Context& ctx,
                                const Projection& first,
                                const Projection& second,
                                std::string* error_message = nullptr);
    bool InitMlxAffineFusedRows(Context& ctx,
                                const Projection& first,
                                const Projection& second,
                                const Projection& third,
                                std::string* error_message = nullptr);
    bool InitMlxAffineFusedRows(Context& ctx,
                                const Projection& first,
                                const Projection& second,
                                const Projection& third,
                                const Projection& fourth,
                                std::string* error_message = nullptr);

    // Horizontally fuse 2..4 NF4 projections sharing the same input dimension.
    bool InitNf4FusedRows(Context& ctx,
                          const Projection& first,
                          const Projection& second,
                          std::string* error_message = nullptr);
    bool InitNf4FusedRows(Context& ctx,
                          const Projection& first,
                          const Projection& second,
                          const Projection& third,
                          std::string* error_message = nullptr);
    bool InitNf4FusedRows(Context& ctx,
                          const Projection& first,
                          const Projection& second,
                          const Projection& third,
                          const Projection& fourth,
                          std::string* error_message = nullptr);

    // Standard projection forward (prefill GEMM or single-token decode GEMV).
    void Forward(Context& ctx, ProjectionScratch& scratch,
                 Tensor& input, Tensor& output, int seq_len);

    // Multi-row independent decode (rows = 1..4) sharing weight loads while
    // preserving single-row decode arithmetic.
    void ForwardDecodeRows(Context& ctx, ProjectionScratch& scratch,
                           Tensor& input, Tensor& output, int rows);

    // Attempt fused Gate+Up projection + SwiGLU activation directly into
    // output [rows, ff_dim].
    // - NF4: dispatches fused decode kernel for rows = 1..4.
    // - BF16: dispatches Aurex horizontal-fused swiglu_gemm_packed_bf16 for
    //         preprocessed [K, 2*ff_dim] weights when rows >= 128.
    // Returns false without submitting work if unsupported for the given shape.
    bool TryForwardSwiGLU(Context& ctx, Tensor& input, Tensor& output,
                          int ff_dim, int rows);

    // Projection with additive bias.
    void ForwardBias(Context& ctx, ProjectionScratch& scratch,
                     Tensor& input, Tensor& bias, Tensor& output, int seq_len);

    // BF16 projection with FP32 output (e.g. large-vocab heads).
    void ForwardF32(Context& ctx, Tensor& input, Tensor& output, int seq_len);

    // Unified LoRA management across BF16 (Linear), NF4 (Bnb4BitLinear), and MLX (MlxAffineLinear).
    void SetLora(std::vector<LoraAttachment>&& attachments);
    void ClearLora() noexcept;
    bool HasLora() const noexcept;
    bool SupportsDecodeGraph() const noexcept;

    // NF4 execution hints (no-op on BF16).
    void SetAllowDenseXmx(bool value);
    void SetForceDenseXmx(bool value);
    void SetAllowAsyncDequant(bool value);
    void SetDirectPrefillIo(bool value);
    bool CompactAbsmaxToBf16(Context& ctx);

    // Apply model-scoped execution policy to the active BF16/NF4 adapter.
    void ApplyPolicy(const aila::ExecutionPolicy& policy);

    bool Valid() const { return !std::holds_alternative<std::monostate>(impl_); }
    bool IsBf16() const { return std::holds_alternative<Linear>(impl_); }
    bool IsNf4() const { return std::holds_alternative<Bnb4BitLinear>(impl_); }
    bool IsMlxAffine() const { return std::holds_alternative<MlxAffineLinear>(impl_); }

    int InFeatures() const;
    int OutFeatures() const;

    // Escape hatches for model-specific fastpaths (e.g. BF16 0.8B JM decode).
    Linear* AsBf16() { return std::get_if<Linear>(&impl_); }
    const Linear* AsBf16() const { return std::get_if<Linear>(&impl_); }
    Bnb4BitLinear* AsNf4() { return std::get_if<Bnb4BitLinear>(&impl_); }
    const Bnb4BitLinear* AsNf4() const { return std::get_if<Bnb4BitLinear>(&impl_); }
    MlxAffineLinear* AsMlxAffine() { return std::get_if<MlxAffineLinear>(&impl_); }
    const MlxAffineLinear* AsMlxAffine() const { return std::get_if<MlxAffineLinear>(&impl_); }

private:
    std::variant<std::monostate, Linear, Bnb4BitLinear, MlxAffineLinear> impl_;
};
