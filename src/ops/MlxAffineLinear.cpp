#include "MlxAffineLinear.hpp"
#include "core/AurexBridge.hpp"

#include <aurex/aurex.hpp>
#include <stdexcept>

namespace {

void set_error(std::string* err, const std::string& msg) {
    if (err) *err = msg;
}

} // namespace

bool MlxAffineLinear::init(Context& /*ctx*/, const MlxAffineWeightRef& weight,
                           std::string* error_message) {
    if (!weight.valid()) {
        set_error(error_message, "MlxAffineLinear::init: invalid MlxAffineWeightRef");
        return false;
    }
    if (weight.packed_weight->dtype() != aila::DType::u32) {
        set_error(error_message, "MlxAffineLinear::init: packed_weight must be U32");
        return false;
    }
    if (weight.scales->dtype() != weight.biases->dtype() ||
        (weight.scales->dtype() != aila::DType::bf16 &&
         weight.scales->dtype() != aila::DType::f32 &&
         !(weight.scales->dtype() == aila::DType::f16 && weight.bits == 8))) {
        set_error(error_message,
                  "MlxAffineLinear::init: scales/biases must share BF16, F32, or (8-bit) F16");
        return false;
    }
    owned_packed_weight_ = Tensor{};
    owned_scales_ = Tensor{};
    owned_biases_ = Tensor{};
    weight_ = weight;
    in_features_ = static_cast<int>(weight.in_features);
    out_features_ = static_cast<int>(weight.out_features);
    bits_ = weight.bits;
    group_size_ = weight.group_size;
    return true;
}

bool MlxAffineLinear::init_fused_rows(Context& ctx,
                                      const MlxAffineLinear& first,
                                      const MlxAffineLinear& second,
                                      std::string* error_message) {
    return init_fused_rows_impl(ctx, {&first, &second}, error_message);
}

bool MlxAffineLinear::init_fused_rows(Context& ctx,
                                      const MlxAffineLinear& first,
                                      const MlxAffineLinear& second,
                                      const MlxAffineLinear& third,
                                      std::string* error_message) {
    return init_fused_rows_impl(ctx, {&first, &second, &third}, error_message);
}

bool MlxAffineLinear::init_fused_rows(Context& ctx,
                                      const MlxAffineLinear& first,
                                      const MlxAffineLinear& second,
                                      const MlxAffineLinear& third,
                                      const MlxAffineLinear& fourth,
                                      std::string* error_message) {
    return init_fused_rows_impl(ctx, {&first, &second, &third, &fourth}, error_message);
}

bool MlxAffineLinear::init_fused_rows_impl(Context& ctx,
                                           const std::vector<const MlxAffineLinear*>& sources,
                                           std::string* error_message) {
    if (sources.size() < 2) {
        set_error(error_message, "MlxAffineLinear::init_fused_rows requires at least 2 sources");
        return false;
    }
    const MlxAffineLinear* ref = sources.front();
    if (!ref || !ref->valid()) {
        set_error(error_message, "MlxAffineLinear::init_fused_rows: invalid first source");
        return false;
    }
    const int in_f = ref->in_features_;
    const int bits = ref->bits_;
    const int gs = ref->group_size_;
    const aila::DType param_dt = ref->scales_tensor()->dtype();
    const int64_t packed_cols = ref->packed_weight_tensor()->shape(1);
    const int64_t group_cols = ref->scales_tensor()->shape(1);

    int64_t total_out = 0;
    for (const auto* s : sources) {
        if (!s || !s->valid()) {
            set_error(error_message, "MlxAffineLinear::init_fused_rows: invalid source");
            return false;
        }
        if (s->in_features_ != in_f || s->bits_ != bits || s->group_size_ != gs ||
            s->scales_tensor()->dtype() != param_dt ||
            s->packed_weight_tensor()->shape(1) != packed_cols ||
            s->scales_tensor()->shape(1) != group_cols) {
            set_error(error_message, "MlxAffineLinear::init_fused_rows: incompatible source specs");
            return false;
        }
        total_out += s->out_features_;
    }

    Tensor fused_w = Tensor::allocate(ctx, {total_out, packed_cols}, aila::DType::u32);
    Tensor fused_s = Tensor::allocate(ctx, {total_out, group_cols}, param_dt);
    Tensor fused_b = Tensor::allocate(ctx, {total_out, group_cols}, param_dt);

    size_t w_byte_off = 0;
    size_t p_byte_off = 0;
    auto& q = ctx.queue();
    for (const auto* s : sources) {
        const size_t wb = s->packed_weight_tensor()->size_bytes();
        const size_t pb = s->scales_tensor()->size_bytes();
        q.memcpy(static_cast<uint8_t*>(fused_w.data()) + w_byte_off,
                 s->packed_weight_tensor()->data(), wb);
        q.memcpy(static_cast<uint8_t*>(fused_s.data()) + p_byte_off,
                 s->scales_tensor()->data(), pb);
        q.memcpy(static_cast<uint8_t*>(fused_b.data()) + p_byte_off,
                 s->biases_tensor()->data(), pb);
        w_byte_off += wb;
        p_byte_off += pb;
    }
    ctx.synchronize();

    owned_packed_weight_ = std::move(fused_w);
    owned_scales_ = std::move(fused_s);
    owned_biases_ = std::move(fused_b);

    weight_ = {};
    weight_.name = ref->weight_.name + "+fused";
    weight_.packed_weight = &owned_packed_weight_;
    weight_.scales = &owned_scales_;
    weight_.biases = &owned_biases_;
    weight_.bits = bits;
    weight_.group_size = gs;
    weight_.out_features = total_out;
    weight_.in_features = in_f;

    in_features_ = in_f;
    out_features_ = static_cast<int>(total_out);
    bits_ = bits;
    group_size_ = gs;
    return true;
}

void MlxAffineLinear::forward(Context& ctx, Tensor& input, Tensor& output, int seq_len) const {
    if (!valid()) {
        throw std::runtime_error("MlxAffineLinear::forward called on uninitialized layer");
    }
    if (seq_len <= 0) return;

    const auto w_v = aila::aurex_bridge::to_tensor_view(*weight_.packed_weight);
    const auto s_v = aila::aurex_bridge::to_tensor_view(*weight_.scales);
    const auto b_v = aila::aurex_bridge::to_tensor_view(*weight_.biases);
    const auto x_v = aurex::TensorView::make_2d(
        input.data(), seq_len, in_features_, aurex::DType::BF16);
    const auto y_v = aurex::TensorView::make_2d(
        output.data(), seq_len, out_features_, aurex::DType::BF16);

    if (seq_len <= 4) {
        aurex::gemv_mlx_affine_bf16(ctx.aurex(), w_v, s_v, b_v, x_v, y_v, bits_, group_size_);
    } else {
        aurex::gemm_mlx_affine_bf16(ctx.aurex(), x_v, w_v, s_v, b_v, y_v, bits_, group_size_);
    }
    if (lora_.Active()) {
        lora_.Apply(ctx, input, output, seq_len, in_features_, out_features_);
    }
}

void MlxAffineLinear::ForwardDecodeRows(Context& ctx, Tensor& input, Tensor& output, int rows) const {
    if (!valid()) {
        throw std::runtime_error("MlxAffineLinear::ForwardDecodeRows called on uninitialized layer");
    }
    if (rows < 1 || rows > 4) {
        throw std::invalid_argument("MlxAffineLinear::ForwardDecodeRows requires rows in [1, 4]");
    }
    const auto w_v = aila::aurex_bridge::to_tensor_view(*weight_.packed_weight);
    const auto s_v = aila::aurex_bridge::to_tensor_view(*weight_.scales);
    const auto b_v = aila::aurex_bridge::to_tensor_view(*weight_.biases);
    const auto x_v = aurex::TensorView::make_2d(
        input.data(), rows, in_features_, aurex::DType::BF16);
    const auto y_v = aurex::TensorView::make_2d(
        output.data(), rows, out_features_, aurex::DType::BF16);
    aurex::gemv_mlx_affine_bf16(ctx.aurex(), w_v, s_v, b_v, x_v, y_v, bits_, group_size_);
    if (lora_.Active()) {
        lora_.Apply(ctx, input, output, rows, in_features_, out_features_);
    }
}

void MlxAffineLinear::embedding_lookup(Context& ctx, const int* token_ids_device,
                                       int count, Tensor& output) const {
    if (!valid()) {
        throw std::runtime_error("MlxAffineLinear::embedding_lookup called on uninitialized table");
    }
    if (count <= 0) return;
    const auto w_v = aila::aurex_bridge::to_tensor_view(*weight_.packed_weight);
    const auto s_v = aila::aurex_bridge::to_tensor_view(*weight_.scales);
    const auto b_v = aila::aurex_bridge::to_tensor_view(*weight_.biases);
    const auto ids_v = aurex::TensorView::make_1d(
        const_cast<int*>(token_ids_device), count, aurex::DType::I32);
    const auto out_v = aurex::TensorView::make_2d(
        output.data(), count, in_features_, aurex::DType::BF16);
    aurex::embedding_lookup_mlx_affine_bf16(ctx.aurex(), w_v, s_v, b_v, ids_v, out_v,
                                            bits_, group_size_);
}

bool MlxAffineLinear::try_forward_decode_gate_up_swiglu(Context& ctx,
                                                        const MlxAffineLinear& fused_gate_up,
                                                        Tensor& input,
                                                        Tensor& output,
                                                        int ff_dim,
                                                        int rows) {
    if (!fused_gate_up.valid() || fused_gate_up.has_lora() || rows < 1 || rows > 16 || ff_dim <= 0 ||
        fused_gate_up.out_features_ != 2 * ff_dim) {
        return false;
    }
    const bool single_pass_gemv = (rows <= 4) || (rows == 7) || (rows == 8);
    if (single_pass_gemv) {
        if (fused_gate_up.group_size_ != 64 || (fused_gate_up.in_features_ % 256) != 0) {
            return false;
        }
        const auto w_v = aila::aurex_bridge::to_tensor_view(*fused_gate_up.weight_.packed_weight);
        const auto s_v = aila::aurex_bridge::to_tensor_view(*fused_gate_up.weight_.scales);
        const auto b_v = aila::aurex_bridge::to_tensor_view(*fused_gate_up.weight_.biases);
        const auto x_v = aurex::TensorView::make_2d(
            input.data(), rows, fused_gate_up.in_features_, aurex::DType::BF16);
        const auto y_v = aurex::TensorView::make_2d(
            output.data(), rows, ff_dim, aurex::DType::BF16);
        aurex::gemv_mlx_affine_gate_up_swiglu_bf16(
            ctx.aurex(), w_v, s_v, b_v, x_v, y_v,
            fused_gate_up.bits_, fused_gate_up.group_size_);
        return true;
    }
    if (fused_gate_up.group_size_ != 64 ||
        (fused_gate_up.in_features_ % 64) != 0 ||
        (ff_dim % 64) != 0) {
        return false;
    }
    const auto w_v = aila::aurex_bridge::to_tensor_view(*fused_gate_up.weight_.packed_weight);
    const auto s_v = aila::aurex_bridge::to_tensor_view(*fused_gate_up.weight_.scales);
    const auto b_v = aila::aurex_bridge::to_tensor_view(*fused_gate_up.weight_.biases);
    const auto x_v = aurex::TensorView::make_2d(
        input.data(), rows, fused_gate_up.in_features_, aurex::DType::BF16);
    const auto y_v = aurex::TensorView::make_2d(
        output.data(), rows, ff_dim, aurex::DType::BF16);
    aurex::gemm_mlx_affine_gate_up_swiglu_bf16(
        ctx.aurex(), x_v, w_v, s_v, b_v, y_v,
        fused_gate_up.bits_, fused_gate_up.group_size_);
    return true;
}
