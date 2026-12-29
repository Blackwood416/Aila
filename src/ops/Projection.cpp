#include "Projection.hpp"
#include "core/AurexBridge.hpp"

#include <stdexcept>

namespace {

// Verified in WP-1.1: Aurex swiglu_gemm_packed_bf16 dispatches GRF256 Fast /
// 256x128 kernels at seq_len >= 128; below 128 it falls back to TailKernel
// which is slower than GEMM + split_gate_up + swiglu.
constexpr int kBf16FusedSwigluMinSeqLen = 128;

} // namespace

bool Projection::InitBf16(Context& ctx, Tensor& weight, int in_features, int out_features,
                          bool preprocessed, bool prepare_gemv) {
    if (!weight.valid() || in_features <= 0 || out_features <= 0) {
        return false;
    }
    auto& linear = impl_.emplace<Linear>();
    linear.init(ctx, weight, in_features, out_features, preprocessed, prepare_gemv);
    return true;
}

bool Projection::InitNf4(Context& ctx, const Bnb4BitWeightRef& weight,
                         std::string* error_message) {
    Bnb4BitLinear bnb;
    if (!bnb.init(ctx, weight, error_message)) {
        impl_.emplace<std::monostate>();
        return false;
    }
    impl_ = std::move(bnb);
    return true;
}

bool Projection::InitMlxAffine(Context& ctx, const MlxAffineWeightRef& weight,
                               std::string* error_message) {
    MlxAffineLinear mlx;
    if (!mlx.init(ctx, weight, error_message)) {
        impl_.emplace<std::monostate>();
        return false;
    }
    impl_ = std::move(mlx);
    return true;
}

bool Projection::InitMlxAffineFusedRows(Context& ctx,
                                        const Projection& first,
                                        const Projection& second,
                                        std::string* error_message) {
    const auto* f = first.AsMlxAffine();
    const auto* s = second.AsMlxAffine();
    if (!f || !s) {
        if (error_message) *error_message = "Projection::InitMlxAffineFusedRows requires MLX affine source projections";
        return false;
    }
    MlxAffineLinear mlx;
    if (!mlx.init_fused_rows(ctx, *f, *s, error_message)) {
        impl_.emplace<std::monostate>();
        return false;
    }
    impl_ = std::move(mlx);
    return true;
}

bool Projection::InitMlxAffineFusedRows(Context& ctx,
                                        const Projection& first,
                                        const Projection& second,
                                        const Projection& third,
                                        std::string* error_message) {
    const auto* f = first.AsMlxAffine();
    const auto* s = second.AsMlxAffine();
    const auto* t = third.AsMlxAffine();
    if (!f || !s || !t) {
        if (error_message) *error_message = "Projection::InitMlxAffineFusedRows requires MLX affine source projections";
        return false;
    }
    MlxAffineLinear mlx;
    if (!mlx.init_fused_rows(ctx, *f, *s, *t, error_message)) {
        impl_.emplace<std::monostate>();
        return false;
    }
    impl_ = std::move(mlx);
    return true;
}

bool Projection::InitMlxAffineFusedRows(Context& ctx,
                                        const Projection& first,
                                        const Projection& second,
                                        const Projection& third,
                                        const Projection& fourth,
                                        std::string* error_message) {
    const auto* f = first.AsMlxAffine();
    const auto* s = second.AsMlxAffine();
    const auto* t = third.AsMlxAffine();
    const auto* q = fourth.AsMlxAffine();
    if (!f || !s || !t || !q) {
        if (error_message) *error_message = "Projection::InitMlxAffineFusedRows requires MLX affine source projections";
        return false;
    }
    MlxAffineLinear mlx;
    if (!mlx.init_fused_rows(ctx, *f, *s, *t, *q, error_message)) {
        impl_.emplace<std::monostate>();
        return false;
    }
    impl_ = std::move(mlx);
    return true;
}

bool Projection::InitNf4FusedRows(Context& ctx,
                                  const Projection& first,
                                  const Projection& second,
                                  std::string* error_message) {
    const auto* f = first.AsNf4();
    const auto* s = second.AsNf4();
    if (!f || !s) {
        if (error_message) *error_message = "Projection::InitNf4FusedRows requires NF4 source projections";
        return false;
    }
    Bnb4BitLinear bnb;
    if (!bnb.init_fused_rows(ctx, *f, *s, error_message)) {
        impl_.emplace<std::monostate>();
        return false;
    }
    impl_ = std::move(bnb);
    return true;
}

bool Projection::InitNf4FusedRows(Context& ctx,
                                  const Projection& first,
                                  const Projection& second,
                                  const Projection& third,
                                  std::string* error_message) {
    const auto* f = first.AsNf4();
    const auto* s = second.AsNf4();
    const auto* t = third.AsNf4();
    if (!f || !s || !t) {
        if (error_message) *error_message = "Projection::InitNf4FusedRows requires NF4 source projections";
        return false;
    }
    Bnb4BitLinear bnb;
    if (!bnb.init_fused_rows(ctx, *f, *s, *t, error_message)) {
        impl_.emplace<std::monostate>();
        return false;
    }
    impl_ = std::move(bnb);
    return true;
}

bool Projection::InitNf4FusedRows(Context& ctx,
                                  const Projection& first,
                                  const Projection& second,
                                  const Projection& third,
                                  const Projection& fourth,
                                  std::string* error_message) {
    const auto* f = first.AsNf4();
    const auto* s = second.AsNf4();
    const auto* t = third.AsNf4();
    const auto* q = fourth.AsNf4();
    if (!f || !s || !t || !q) {
        if (error_message) *error_message = "Projection::InitNf4FusedRows requires NF4 source projections";
        return false;
    }
    Bnb4BitLinear bnb;
    if (!bnb.init_fused_rows(ctx, *f, *s, *t, *q, error_message)) {
        impl_.emplace<std::monostate>();
        return false;
    }
    impl_ = std::move(bnb);
    return true;
}

void Projection::Forward(Context& ctx, ProjectionScratch& scratch,
                         Tensor& input, Tensor& output, int seq_len) {
    if (auto* linear = std::get_if<Linear>(&impl_)) {
        linear->forward(ctx, input, output, seq_len);
    } else if (auto* bnb = std::get_if<Bnb4BitLinear>(&impl_)) {
        bnb->forward(ctx, scratch.bnb4, input, output, seq_len);
    } else if (auto* mlx = std::get_if<MlxAffineLinear>(&impl_)) {
        mlx->forward(ctx, input, output, seq_len);
    } else {
        throw std::runtime_error("Projection::Forward called on uninitialized Projection");
    }
}

void Projection::ForwardDecodeRows(Context& ctx, ProjectionScratch& scratch,
                                   Tensor& input, Tensor& output, int rows) {
    if (auto* linear = std::get_if<Linear>(&impl_)) {
        linear->ForwardDecodeRows(ctx, input, output, rows);
    } else if (auto* bnb = std::get_if<Bnb4BitLinear>(&impl_)) {
        bnb->ForwardDecodeRows(ctx, scratch.bnb4, input, output, rows);
    } else if (auto* mlx = std::get_if<MlxAffineLinear>(&impl_)) {
        mlx->ForwardDecodeRows(ctx, input, output, rows);
    } else {
        throw std::runtime_error("Projection::ForwardDecodeRows called on uninitialized Projection");
    }
}

bool Projection::TryForwardSwiGLU(Context& ctx, Tensor& input, Tensor& output,
                                  int ff_dim, int rows) {
    if (rows <= 0 || ff_dim <= 0 || HasLora()) return false;

    if (auto* bnb = std::get_if<Bnb4BitLinear>(&impl_)) {
        if (rows <= 4) {
            return Bnb4BitLinear::try_forward_decode_gate_up_swiglu(
                ctx, *bnb, input, output, ff_dim, rows);
        }
        return Bnb4BitLinear::try_forward_prefill_gate_up_swiglu(
            ctx, *bnb, input, output, ff_dim, rows);
    }

    if (auto* mlx = std::get_if<MlxAffineLinear>(&impl_)) {
        if (rows <= 4) {
            return MlxAffineLinear::try_forward_decode_gate_up_swiglu(
                ctx, *mlx, input, output, ff_dim, rows);
        }
        return false;
    }

    if (auto* linear = std::get_if<Linear>(&impl_)) {
        if (rows >= kBf16FusedSwigluMinSeqLen &&
            linear->preprocessed() &&
            linear->weight() &&
            linear->weight()->valid() &&
            linear->out_features() == 2 * ff_dim &&
            input.dtype() == aila::DType::bf16 &&
            output.dtype() == aila::DType::bf16) {
            const int in_f = linear->in_features();
            const auto a_view = aurex::TensorView::make_2d(
                input.data(), rows, in_f, aurex::DType::BF16);
            const auto w_view = aurex::TensorView::make_2d(
                linear->weight()->data(), in_f, 2 * ff_dim, aurex::DType::BF16);
            const auto out_view = aurex::TensorView::make_2d(
                output.data(), rows, ff_dim, aurex::DType::BF16);
            aurex::swiglu_gemm_packed_bf16(ctx.aurex(), a_view, w_view, out_view);
            return true;
        }
        return false;
    }

    return false;
}

void Projection::ForwardBias(Context& ctx, ProjectionScratch& scratch,
                             Tensor& input, Tensor& bias, Tensor& output, int seq_len) {
    if (auto* linear = std::get_if<Linear>(&impl_)) {
        linear->forward_bias(ctx, input, bias, output, seq_len);
    } else if (auto* bnb = std::get_if<Bnb4BitLinear>(&impl_)) {
        bnb->forward(ctx, scratch.bnb4, input, output, seq_len);
        if (seq_len > 0 && bias.dtype() == aila::DType::bf16) {
            const auto y2d = aurex::TensorView::make_2d(
                output.data(), seq_len, bnb->out_features(), aurex::DType::BF16);
            const auto b1d = aurex::TensorView::make_1d(
                bias.data(), bnb->out_features(), aurex::DType::BF16);
            aurex::bias_add_bf16(ctx.aurex(), y2d, b1d, y2d);
        }
    } else if (auto* mlx = std::get_if<MlxAffineLinear>(&impl_)) {
        mlx->forward(ctx, input, output, seq_len);
        if (seq_len > 0 && bias.dtype() == aila::DType::bf16) {
            const auto y2d = aurex::TensorView::make_2d(
                output.data(), seq_len, mlx->out_features(), aurex::DType::BF16);
            const auto b1d = aurex::TensorView::make_1d(
                bias.data(), mlx->out_features(), aurex::DType::BF16);
            aurex::bias_add_bf16(ctx.aurex(), y2d, b1d, y2d);
        }
    } else {
        throw std::runtime_error("Projection::ForwardBias called on uninitialized Projection");
    }
}

void Projection::ForwardF32(Context& ctx, Tensor& input, Tensor& output, int seq_len) {
    if (auto* linear = std::get_if<Linear>(&impl_)) {
        linear->forward_f32(ctx, input, output, seq_len);
    } else {
        throw std::runtime_error("Projection::ForwardF32 is only supported for BF16 projections");
    }
}

void Projection::SetLora(std::vector<LoraAttachment>&& attachments) {
    if (auto* linear = std::get_if<Linear>(&impl_)) {
        linear->set_lora(std::move(attachments));
    } else if (auto* bnb = std::get_if<Bnb4BitLinear>(&impl_)) {
        bnb->set_lora(std::move(attachments));
    } else if (auto* mlx = std::get_if<MlxAffineLinear>(&impl_)) {
        mlx->set_lora(std::move(attachments));
    }
}

void Projection::ClearLora() noexcept {
    if (auto* linear = std::get_if<Linear>(&impl_)) {
        linear->clear_lora();
    } else if (auto* bnb = std::get_if<Bnb4BitLinear>(&impl_)) {
        bnb->clear_lora();
    } else if (auto* mlx = std::get_if<MlxAffineLinear>(&impl_)) {
        mlx->clear_lora();
    }
}

bool Projection::HasLora() const noexcept {
    if (const auto* linear = std::get_if<Linear>(&impl_)) {
        return linear->has_lora();
    }
    if (const auto* bnb = std::get_if<Bnb4BitLinear>(&impl_)) {
        return bnb->has_lora();
    }
    if (const auto* mlx = std::get_if<MlxAffineLinear>(&impl_)) {
        return mlx->has_lora();
    }
    return false;
}

bool Projection::SupportsDecodeGraph() const noexcept {
    if (const auto* linear = std::get_if<Linear>(&impl_)) {
        return linear->supports_decode_graph();
    }
    if (const auto* bnb = std::get_if<Bnb4BitLinear>(&impl_)) {
        return bnb->supports_decode_graph();
    }
    if (const auto* mlx = std::get_if<MlxAffineLinear>(&impl_)) {
        return mlx->supports_decode_graph();
    }
    return false;
}

void Projection::SetAllowDenseXmx(bool value) {
    if (auto* bnb = std::get_if<Bnb4BitLinear>(&impl_)) {
        bnb->set_allow_dense_xmx(value);
    }
}

void Projection::SetForceDenseXmx(bool value) {
    if (auto* bnb = std::get_if<Bnb4BitLinear>(&impl_)) {
        bnb->set_force_dense_xmx(value);
    }
}

void Projection::SetAllowAsyncDequant(bool value) {
    if (auto* bnb = std::get_if<Bnb4BitLinear>(&impl_)) {
        bnb->set_allow_async_dequant(value);
    }
}

void Projection::SetDirectPrefillIo(bool value) {
    if (auto* bnb = std::get_if<Bnb4BitLinear>(&impl_)) {
        bnb->set_direct_prefill_io(value);
    }
}

bool Projection::CompactAbsmaxToBf16(Context& ctx) {
    if (auto* bnb = std::get_if<Bnb4BitLinear>(&impl_)) {
        return bnb->compact_absmax_to_bf16(ctx);
    }
    return false;
}

void Projection::ApplyPolicy(const aila::ExecutionPolicy& policy) {
    if (auto* linear = std::get_if<Linear>(&impl_)) {
        linear->set_enable_bf16_gemv(policy.bf16_gemv);
    } else if (auto* bnb = std::get_if<Bnb4BitLinear>(&impl_)) {
        bnb->apply_policy(policy);
    }
}

int Projection::InFeatures() const {
    if (const auto* linear = std::get_if<Linear>(&impl_)) {
        return linear->in_features();
    }
    if (const auto* bnb = std::get_if<Bnb4BitLinear>(&impl_)) {
        return bnb->in_features();
    }
    if (const auto* mlx = std::get_if<MlxAffineLinear>(&impl_)) {
        return mlx->in_features();
    }
    return 0;
}

int Projection::OutFeatures() const {
    if (const auto* linear = std::get_if<Linear>(&impl_)) {
        return linear->out_features();
    }
    if (const auto* bnb = std::get_if<Bnb4BitLinear>(&impl_)) {
        return bnb->out_features();
    }
    if (const auto* mlx = std::get_if<MlxAffineLinear>(&impl_)) {
        return mlx->out_features();
    }
    return 0;
}
