#pragma once

#include "core/Context.hpp"
#include "core/Tensor.hpp"

#include <aurex/aurex.hpp>

#include <stdexcept>
#include <string>

namespace aila::aurex_bridge {

inline aurex::DType to_aurex_dtype(aila::DType dt) {
    switch (dt) {
        case aila::DType::f32: return aurex::DType::F32;
        case aila::DType::bf16: return aurex::DType::BF16;
        case aila::DType::f16: return aurex::DType::F16;
        case aila::DType::s8: return aurex::DType::I8;
        case aila::DType::u8: return aurex::DType::U8;
        case aila::DType::s32: return aurex::DType::I32;
        default:
            throw std::invalid_argument(
                "aila::aurex_bridge: unsupported aila::DType: " +
                std::to_string(static_cast<int>(dt)));
    }
}

inline aurex::TensorView to_tensor_view(Tensor& t,
                                        aurex::BLayout layout = aurex::BLayout::RowMajor) {
    if (!t.valid()) {
        throw std::invalid_argument("aila::aurex_bridge: invalid Tensor");
    }
    const aurex::DType dt = to_aurex_dtype(t.dtype());
    switch (t.ndim()) {
        case 1:
            return aurex::TensorView::make_1d(t.data(), t.shape(0), dt);
        case 2:
            return aurex::TensorView::make_2d(t.data(), t.shape(0), t.shape(1), dt, layout);
        case 3:
            return aurex::TensorView::make_3d(t.data(), t.shape(0), t.shape(1), t.shape(2), dt);
        case 4:
            return aurex::TensorView::make_4d(t.data(), t.shape(0), t.shape(1), t.shape(2), t.shape(3), dt);
        default:
            throw std::invalid_argument(
                "aila::aurex_bridge: Tensor ndim must be 1..4, got " +
                std::to_string(t.ndim()));
    }
}

inline aurex::TensorView make_2d_view(void* ptr, int64_t rows, int64_t cols,
                                      aila::DType dt,
                                      aurex::BLayout layout = aurex::BLayout::RowMajor) {
    return aurex::TensorView::make_2d(ptr, rows, cols, to_aurex_dtype(dt), layout);
}

inline aurex::TensorView make_1d_view(void* ptr, int64_t n,
                                      aila::DType dt) {
    return aurex::TensorView::make_1d(ptr, n, to_aurex_dtype(dt));
}

} // namespace aila::aurex_bridge
