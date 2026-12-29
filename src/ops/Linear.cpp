#include "Ops.hpp"
#include "core/AurexBridge.hpp"
#include "core/ExecutionPolicy.hpp"
#include "base/Profiling.hpp"
#include <sycl/sycl.hpp>
#include <cstdint>
#include <stdexcept>

using bf16 = sycl::ext::oneapi::bfloat16;

namespace {

aurex::TensorView linear_weight_view(Tensor* weight, bool preprocessed,
                                     int in_features, int out_features) {
    if (!weight || !weight->valid()) {
        throw std::runtime_error("Linear: weight tensor is invalid");
    }
    if (preprocessed) {
        return aurex::TensorView::make_2d(
            weight->data(), in_features, out_features,
            aurex::DType::BF16, aurex::BLayout::RowMajor);
    }
    return aurex::TensorView::make_2d(
        weight->data(), out_features, in_features,
        aurex::DType::BF16, aurex::BLayout::ColMajorNT);
}

void run_bias_f32_epilogue(Context& ctx, const void* bias_ptr,
                           aila::DType bias_dtype,
                           bf16* out_ptr, int seq_len, int out_features,
                           bool gelu_tanh) {
    const size_t total = static_cast<size_t>(seq_len) * static_cast<size_t>(out_features);
    if (total == 0) return;
    const bool is_f32_bias = (bias_dtype == aila::DType::f32);
    ctx.queue().parallel_for(
        sycl::range<1>(total),
        [=](sycl::id<1> idx) {
            const int col = static_cast<int>(idx[0] % static_cast<size_t>(out_features));
            const float b = is_f32_bias
                                ? static_cast<const float*>(bias_ptr)[col]
                                : static_cast<float>(static_cast<const bf16*>(bias_ptr)[col]);
            float v = static_cast<float>(out_ptr[idx[0]]) + b;
            if (gelu_tanh) {
                constexpr float kSqrt2OverPi = 0.7978845608028654f;
                const float inner = kSqrt2OverPi * (v + 0.044715f * v * v * v);
                v = 0.5f * v * (1.0f + sycl::tanh(inner));
            }
            out_ptr[idx[0]] = bf16(v);
        });
}

void run_bf16_matmul_f32(Context& ctx, const bf16* a_ptr, const bf16* w_ptr,
                         float* c_ptr, int m_dim, int n_dim, int k_dim,
                         bool preprocessed) {
    const size_t total = static_cast<size_t>(m_dim) * static_cast<size_t>(n_dim);
    if (total == 0) return;
    constexpr size_t kWg = 128;
    const size_t padded = ((total + kWg - 1) / kWg) * kWg;
    ctx.queue().parallel_for(
        sycl::nd_range<1>(sycl::range<1>(padded), sycl::range<1>(kWg)),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const size_t idx = it.get_global_linear_id();
            if (idx >= total) return;
            const int row = static_cast<int>(idx / static_cast<size_t>(n_dim));
            const int col = static_cast<int>(idx % static_cast<size_t>(n_dim));
            const bf16* a_row = a_ptr + static_cast<size_t>(row) * k_dim;
            float acc = 0.0f;
            if (preprocessed) {
                for (int k = 0; k < k_dim; ++k) {
                    acc = sycl::fma(static_cast<float>(a_row[k]),
                                    static_cast<float>(w_ptr[static_cast<size_t>(k) * n_dim + col]),
                                    acc);
                }
            } else {
                const bf16* w_row = w_ptr + static_cast<size_t>(col) * k_dim;
                for (int k = 0; k < k_dim; ++k) {
                    acc = sycl::fma(static_cast<float>(a_row[k]),
                                    static_cast<float>(w_row[k]),
                                    acc);
                }
            }
            c_ptr[idx] = acc;
        });
}

} // namespace

// ============================================================
// Linear 层实现 (Aurex GEMM / Native GEMV)
// ============================================================

void Linear::init(Context& ctx, Tensor& weight, int in_features,
                  int out_features, bool preprocessed, bool prepare_gemv) {
    weight_ = &weight;
    in_features_ = in_features;
    out_features_ = out_features;
    preprocessed_ = preprocessed;
    enable_bf16_gemv_ = aila::ExecutionPolicy::Resolve().bf16_gemv;
    gemv_weight_ = Tensor{};

    // Pre-transpose weight to [M, K] for native GEMV kernel (contiguous access).
    // The standard "preprocessed" weight is [K, M] row-major; unpreprocessed
    // weights are already [M, K] row-major (NT) and need no transposed copy.
    if (preprocessed && prepare_gemv && in_features > 0 && out_features > 0) {
        gemv_weight_ = Tensor::allocate(ctx, {out_features, in_features});
        ops::transpose(ctx, weight, gemv_weight_);
        ctx.synchronize();
    }
}

void Linear::forward_f32(Context& ctx, Tensor& input, Tensor& output,
                         int seq_len) {
    if (!weight_ || !weight_->valid() || !input.valid() || !output.valid()) {
        throw std::runtime_error("Linear::forward_f32: invalid tensor");
    }
    if (lora_.Active()) {
        throw std::runtime_error("Linear::forward_f32 does not support dynamic LoRA");
    }
    if (seq_len <= 0) return;
    run_bf16_matmul_f32(ctx, input.data_as<bf16>(), weight_->data_as<bf16>(),
                        output.data_as<float>(), seq_len, out_features_,
                        in_features_, preprocessed_);
}

void Linear::ForwardDecodeRows(Context& ctx, Tensor& input, Tensor& output, int rows) {
    if (rows <= 0) return;
    if (rows == 1) {
        forward(ctx, input, output, 1);
        return;
    }
    if (rows <= 4 && (in_features_ % 8 == 0) &&
        enable_bf16_gemv_ &&
        input.dtype() == aila::DType::bf16 &&
        output.dtype() == aila::DType::bf16 &&
        input.numel() >= static_cast<int64_t>(rows) * in_features_ &&
        output.numel() >= static_cast<int64_t>(rows) * out_features_) {
        Tensor* gemv_w = nullptr;
        if (gemv_weight_.valid()) {
            gemv_w = &gemv_weight_;
        } else if (!preprocessed_ && weight_ && weight_->valid() &&
                   weight_->dtype() == aila::DType::bf16 &&
                   weight_->ndim() == 2 &&
                   weight_->shape(0) == out_features_ &&
                   weight_->shape(1) == in_features_) {
            gemv_w = weight_;
        }
        if (gemv_w) {
            const auto w_view = aurex::TensorView::make_2d(
                gemv_w->data(), out_features_, in_features_,
                aurex::DType::BF16, aurex::BLayout::ColMajorNT);
            const auto x_view = aurex::TensorView::make_2d(
                input.data(), rows, in_features_, aurex::DType::BF16);
            const auto y_view = aurex::TensorView::make_2d(
                output.data(), rows, out_features_, aurex::DType::BF16);
            aurex::gemv_bf16(ctx.aurex(), w_view, x_view, y_view);
            if (lora_.Active()) {
                lora_.Apply(ctx, input, output, rows, in_features_, out_features_);
            }
            return;
        }
    }
    forward(ctx, input, output, rows);
}

void Linear::forward(Context& ctx, Tensor& input, Tensor& output, int seq_len) {
    if (seq_len <= 0) return;
    // Fast path: Aurex bf16 GEMV kernel for single-token decode.
    if (seq_len == 1 && (in_features_ % 8 == 0) &&
        enable_bf16_gemv_ &&
        input.dtype() == aila::DType::bf16 &&
        output.dtype() == aila::DType::bf16) {
        Tensor* gemv_w = nullptr;
        if (gemv_weight_.valid()) {
            gemv_w = &gemv_weight_;
        } else if (!preprocessed_ && weight_ && weight_->valid() &&
                   weight_->dtype() == aila::DType::bf16 &&
                   weight_->ndim() == 2 &&
                   weight_->shape(0) == out_features_ &&
                   weight_->shape(1) == in_features_) {
            gemv_w = weight_;
        }
        if (gemv_w) {
            const auto w_view = aurex::TensorView::make_2d(
                gemv_w->data(), out_features_, in_features_,
                aurex::DType::BF16, aurex::BLayout::ColMajorNT);
            const auto x_view = aurex::TensorView::make_1d(
                input.data(), in_features_, aurex::DType::BF16);
            const auto y_view = aurex::TensorView::make_1d(
                output.data(), out_features_, aurex::DType::BF16);
            aurex::gemv_bf16(ctx.aurex(), w_view, x_view, y_view);
            if (lora_.Active()) {
                lora_.Apply(ctx, input, output, 1, in_features_, out_features_);
            }
            return;
        }
    }

    const auto a_view = aurex::TensorView::make_2d(
        input.data(), seq_len, in_features_, aurex::DType::BF16);
    const auto b_view = linear_weight_view(
        weight_, preprocessed_, in_features_, out_features_);
    const auto c_view = aurex::TensorView::make_2d(
        output.data(), seq_len, out_features_, aurex::DType::BF16);

    if (preprocessed_) {
        aurex::gemm_bf16(ctx.aurex(), a_view, b_view, c_view);
    } else {
        aurex::gemm_bf16_nt(ctx.aurex(), a_view, b_view, c_view);
    }
    if (lora_.Active()) {
        lora_.Apply(ctx, input, output, seq_len, in_features_, out_features_);
    }
}

void Linear::forward_bias(Context& ctx, Tensor& input, Tensor& bias,
                          Tensor& output, int seq_len) {
    if (seq_len <= 0) return;
    // Fast path: Aurex bf16 GEMV + bias for single-token decode
    if (seq_len == 1 && enable_bf16_gemv_ &&
        bias.dtype() == aila::DType::bf16) {
        Tensor* gemv_w = gemv_weight_.valid()
                             ? &gemv_weight_
                             : ((!preprocessed_ && weight_ && weight_->valid() &&
                                 weight_->dtype() == aila::DType::bf16)
                                    ? weight_
                                    : nullptr);
        if (gemv_w) {
            const auto w_view = aurex::TensorView::make_2d(
                gemv_w->data(), out_features_, in_features_,
                aurex::DType::BF16, aurex::BLayout::ColMajorNT);
            const auto x_view = aurex::TensorView::make_1d(
                input.data(), in_features_, aurex::DType::BF16);
            const auto y_view = aurex::TensorView::make_1d(
                output.data(), out_features_, aurex::DType::BF16);
            aurex::gemv_bf16(ctx.aurex(), w_view, x_view, y_view);
            if (lora_.Active()) {
                lora_.Apply(ctx, input, output, 1, in_features_, out_features_);
            }
            const auto y2d = aurex::TensorView::make_2d(
                output.data(), 1, out_features_, aurex::DType::BF16);
            const auto b_view = aurex::TensorView::make_1d(
                bias.data(), out_features_, aurex::DType::BF16);
            aurex::bias_add_bf16(ctx.aurex(), y2d, b_view, y2d);
            return;
        }
    }

    const auto a_view = aurex::TensorView::make_2d(
        input.data(), seq_len, in_features_, aurex::DType::BF16);
    const auto b_view = linear_weight_view(
        weight_, preprocessed_, in_features_, out_features_);
    const auto c_view = aurex::TensorView::make_2d(
        output.data(), seq_len, out_features_, aurex::DType::BF16);

    if (bias.dtype() == aila::DType::bf16) {
        const auto bias_view = aurex::TensorView::make_1d(
            bias.data(), out_features_, aurex::DType::BF16);
        aurex::gemm_bf16_ext(ctx.aurex(), a_view, b_view, c_view,
                             aurex::EpilogueKind::Bias, &bias_view, nullptr,
                             1.0f, /*trans_b=*/!preprocessed_);
        if (lora_.Active()) {
            lora_.Apply(ctx, input, output, seq_len, in_features_, out_features_);
        }
    } else {
        aurex::gemm_bf16_ext(ctx.aurex(), a_view, b_view, c_view,
                             aurex::EpilogueKind::None, nullptr, nullptr,
                             1.0f, /*trans_b=*/!preprocessed_);
        if (lora_.Active()) {
            lora_.Apply(ctx, input, output, seq_len, in_features_, out_features_);
        }
        run_bias_f32_epilogue(ctx, bias.data(), bias.dtype(),
                              output.data_as<bf16>(), seq_len, out_features_, false);
    }
}

void Linear::forward_bias_gelu_tanh(Context& ctx, Tensor& input, Tensor& bias,
                                    Tensor& output, int seq_len) {
    if (seq_len <= 0) return;
    const auto a_view = aurex::TensorView::make_2d(
        input.data(), seq_len, in_features_, aurex::DType::BF16);
    const auto b_view = linear_weight_view(
        weight_, preprocessed_, in_features_, out_features_);
    const auto c_view = aurex::TensorView::make_2d(
        output.data(), seq_len, out_features_, aurex::DType::BF16);

    if (bias.dtype() == aila::DType::bf16 && !lora_.Active()) {
        const auto bias_view = aurex::TensorView::make_1d(
            bias.data(), out_features_, aurex::DType::BF16);
        aurex::gemm_bf16_ext(ctx.aurex(), a_view, b_view, c_view,
                             aurex::EpilogueKind::BiasGELU, &bias_view, nullptr,
                             1.0f, /*trans_b=*/!preprocessed_);
    } else {
        aurex::gemm_bf16_ext(ctx.aurex(), a_view, b_view, c_view,
                             aurex::EpilogueKind::None, nullptr, nullptr,
                             1.0f, /*trans_b=*/!preprocessed_);
        if (lora_.Active()) {
            lora_.Apply(ctx, input, output, seq_len, in_features_, out_features_);
        }
        run_bias_f32_epilogue(ctx, bias.data(), bias.dtype(),
                              output.data_as<bf16>(), seq_len, out_features_, true);
    }
}
