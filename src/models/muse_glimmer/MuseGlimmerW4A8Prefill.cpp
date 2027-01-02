#include "MuseGlimmerW4A8Prefill.hpp"

#include "../../base/EnvUtils.hpp"

#include <aurex/ops.hpp>
#include <sycl/sycl.hpp>

#include <cstddef>
#include <cstdint>

namespace aila::muse {

struct W4A8Scratch::Impl {
    bool has_queue = false;
    sycl::queue q{};
    int8_t* src_s8 = nullptr;
    std::size_t src_s8_cap = 0;
    float* row_scales = nullptr;
    std::size_t row_scales_cap = 0;

    bool last_q_valid = false;
    const void* last_q_src_ptr = nullptr;
    int last_q_rows = 0;
    int last_q_in_features = 0;

    ~Impl() {
        release();
    }

    void release() noexcept {
        last_q_valid = false;
        last_q_src_ptr = nullptr;
        last_q_rows = 0;
        last_q_in_features = 0;
        if (!has_queue) {
            return;
        }
        try {
            if (src_s8 || row_scales) {
                q.wait();
            }
        } catch (...) {}
        if (src_s8) {
            sycl::free(src_s8, q);
            src_s8 = nullptr;
            src_s8_cap = 0;
        }
        if (row_scales) {
            sycl::free(row_scales, q);
            row_scales = nullptr;
            row_scales_cap = 0;
        }
        has_queue = false;
    }

    void ensure(sycl::queue& queue, std::size_t s8_bytes, std::size_t scale_elems) {
        if (has_queue && q != queue) {
            release();
        }
        if (!has_queue) {
            q = queue;
            has_queue = true;
        }
        if (s8_bytes <= src_s8_cap && scale_elems <= row_scales_cap) {
            return;
        }
        // Wait before freeing USM buffers that earlier queued kernels may still read.
        q.wait();
        if (s8_bytes > src_s8_cap) {
            last_q_valid = false;
            if (src_s8) {
                sycl::free(src_s8, q);
                src_s8 = nullptr;
                src_s8_cap = 0;
            }
            src_s8 = sycl::aligned_alloc_device<int8_t>(64, s8_bytes, q);
            src_s8_cap = s8_bytes;
        }
        if (scale_elems > row_scales_cap) {
            last_q_valid = false;
            if (row_scales) {
                sycl::free(row_scales, q);
                row_scales = nullptr;
                row_scales_cap = 0;
            }
            row_scales = sycl::aligned_alloc_device<float>(64, scale_elems, q);
            row_scales_cap = scale_elems;
        }
    }

    void quantize_or_reuse(Context& ctx, const Tensor& in_bf16, int rows, int in_features,
                           bool reuse_quantized_src) {
        const std::size_t s8_bytes =
            static_cast<std::size_t>(rows) * static_cast<std::size_t>(in_features);
        const std::size_t scale_elems = static_cast<std::size_t>(rows);
        ensure(ctx.queue(), s8_bytes, scale_elems);

        const bool can_reuse =
            reuse_quantized_src &&
            last_q_valid &&
            last_q_src_ptr == in_bf16.data() &&
            last_q_rows == rows &&
            last_q_in_features == in_features;
        if (!can_reuse) {
            const auto src_v = aurex::TensorView::make_2d(
                const_cast<void*>(in_bf16.data()), rows, in_features, aurex::DType::BF16);
            const auto dst_v = aurex::TensorView::make_2d(
                src_s8, rows, in_features, aurex::DType::I8);
            const auto sc_v = aurex::TensorView::make_1d(
                row_scales, rows, aurex::DType::F32);
            aurex::quantize_bf16_to_s8_per_row(ctx.aurex(), src_v, dst_v, sc_v);
            last_q_valid = true;
            last_q_src_ptr = in_bf16.data();
            last_q_rows = rows;
            last_q_in_features = in_features;
        }
    }
};

W4A8Scratch::W4A8Scratch() : impl_(std::make_unique<Impl>()) {}
W4A8Scratch::~W4A8Scratch() = default;
W4A8Scratch::W4A8Scratch(W4A8Scratch&&) noexcept = default;
W4A8Scratch& W4A8Scratch::operator=(W4A8Scratch&&) noexcept = default;

void W4A8Scratch::reset() noexcept {
    if (impl_) {
        impl_->release();
    }
}

void W4A8Scratch::invalidate_quant_cache() noexcept {
    if (impl_) {
        impl_->last_q_valid = false;
    }
}

bool w4a8_int4sym_prefill_enabled() noexcept {
    static const bool s_en = aila::env::read_flag("AILA_MUSE_W4A8_PREFILL", true);
    return s_en;
}

bool w4a8_fuse_norm_quant_enabled() noexcept {
    static const bool s_en = aila::env::read_flag("AILA_MUSE_FUSE_NORM_QUANT", true);
    return s_en;
}

int w4a8_int4sym_swiglu_min_rows(int fallback_min_rows) noexcept {
    static const int s_min = aila::env::read_int_raw("AILA_MUSE_W4A8_SWIGLU_MIN_M", 33);
    return (s_min > 0) ? s_min : fallback_min_rows;
}

bool prepare_w4a8_quant_buffers(
    Context& ctx,
    W4A8Scratch& scratch,
    int rows,
    int in_features,
    int8_t*& out_s8,
    float*& out_scales) {
    out_s8 = nullptr;
    out_scales = nullptr;
    if (!w4a8_int4sym_prefill_enabled() || !w4a8_fuse_norm_quant_enabled()) return false;
    if (rows <= 0 || in_features <= 0 || (in_features % 64) != 0) return false;
    auto* st = scratch.impl();
    if (!st) return false;
    const std::size_t s8_bytes =
        static_cast<std::size_t>(rows) * static_cast<std::size_t>(in_features);
    st->ensure(ctx.queue(), s8_bytes, static_cast<std::size_t>(rows));
    out_s8 = st->src_s8;
    out_scales = st->row_scales;
    return out_s8 != nullptr && out_scales != nullptr;
}

void mark_w4a8_quantized(
    W4A8Scratch& scratch,
    const void* src_ptr,
    int rows,
    int in_features) noexcept {
    if (auto* st = scratch.impl()) {
        st->last_q_valid = true;
        st->last_q_src_ptr = src_ptr;
        st->last_q_rows = rows;
        st->last_q_in_features = in_features;
    }
}

namespace {

bool is_eligible_common(const Tensor& in_bf16,
                        const Tensor& w_packed,
                        const Tensor& scales,
                        const Tensor& out_bf16,
                        int rows,
                        int out_features,
                        int in_features,
                        int group_size,
                        int min_rows) noexcept {
    if (!w4a8_int4sym_prefill_enabled()) return false;
    if (rows < min_rows || out_features <= 0 || in_features <= 0) return false;
    if (group_size != 64 || (in_features % 64) != 0) return false;
    if (!in_bf16.valid() || !w_packed.valid() || !scales.valid() || !out_bf16.valid()) return false;
    if (in_bf16.dtype() != aila::DType::bf16 || out_bf16.dtype() != aila::DType::bf16) return false;
    if (w_packed.dtype() != aila::DType::u8) return false;
    if (scales.dtype() != aila::DType::bf16 && scales.dtype() != aila::DType::f32) return false;
    return true;
}

} // namespace

bool try_w4a8_int4sym_gemm(
    Context& ctx,
    W4A8Scratch& scratch,
    const Tensor& in_bf16,
    const Tensor& w_packed,
    const Tensor& scales,
    Tensor& out_bf16,
    int rows,
    int out_features,
    int in_features,
    int group_size,
    bool reuse_quantized_src,
    int min_rows) {
    if (!is_eligible_common(in_bf16, w_packed, scales, out_bf16,
                            rows, out_features, in_features, group_size, min_rows)) {
        return false;
    }
    auto* st = scratch.impl();
    if (!st) return false;

    st->quantize_or_reuse(ctx, in_bf16, rows, in_features, reuse_quantized_src);

    const auto a_v = aurex::TensorView::make_2d(
        st->src_s8, rows, in_features, aurex::DType::I8);
    const auto as_v = aurex::TensorView::make_1d(
        st->row_scales, rows, aurex::DType::F32);
    const auto w_v = aurex::TensorView::make_2d(
        const_cast<void*>(w_packed.data()), out_features, in_features / 2, aurex::DType::U8);
    const auto s_v = aurex::TensorView::make_2d(
        const_cast<void*>(scales.data()), out_features, in_features / 64,
        scales.dtype() == aila::DType::bf16 ? aurex::DType::BF16 : aurex::DType::F32);
    const auto c_v = aurex::TensorView::make_2d(
        out_bf16.data(), rows, out_features, aurex::DType::BF16);

    aurex::gemm_w4a8_int4_bf16(ctx.aurex(), a_v, as_v, w_v, s_v, c_v, 64, /*s4_ba=*/false);
    return true;
}

bool try_w4a8_int4sym_gate_up_swiglu(
    Context& ctx,
    W4A8Scratch& scratch,
    const Tensor& in_bf16,
    const Tensor& w_gate_up_packed,
    const Tensor& scales_gate_up,
    Tensor& out_bf16,
    int rows,
    int ff_dim,
    int in_features,
    int group_size,
    bool reuse_quantized_src,
    int min_rows) {
    if (!is_eligible_common(in_bf16, w_gate_up_packed, scales_gate_up, out_bf16,
                            rows, ff_dim, in_features, group_size,
                            w4a8_int4sym_swiglu_min_rows(min_rows))) {
        return false;
    }
    auto* st = scratch.impl();
    if (!st) return false;

    st->quantize_or_reuse(ctx, in_bf16, rows, in_features, reuse_quantized_src);

    const auto a_v = aurex::TensorView::make_2d(
        st->src_s8, rows, in_features, aurex::DType::I8);
    const auto as_v = aurex::TensorView::make_1d(
        st->row_scales, rows, aurex::DType::F32);
    const auto w_v = aurex::TensorView::make_2d(
        const_cast<void*>(w_gate_up_packed.data()), 2 * ff_dim, in_features / 2, aurex::DType::U8);
    const auto s_v = aurex::TensorView::make_2d(
        const_cast<void*>(scales_gate_up.data()), 2 * ff_dim, in_features / 64,
        scales_gate_up.dtype() == aila::DType::bf16 ? aurex::DType::BF16 : aurex::DType::F32);
    const auto out_v = aurex::TensorView::make_2d(
        out_bf16.data(), rows, ff_dim, aurex::DType::BF16);

    aurex::gemm_w4a8_int4_gate_up_swiglu_bf16(
        ctx.aurex(), a_v, as_v, w_v, s_v, out_v, 64, /*s4_ba=*/false);
    return true;
}

} // namespace aila::muse
