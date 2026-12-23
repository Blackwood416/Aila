#pragma once

#include "Context.hpp"
#include <sycl/sycl.hpp>
#include <cstdint>
#include <vector>
#include <numeric>
#include <stdexcept>
#include <cassert>

namespace aila {
enum class DType : uint8_t {
    undef = 0,
    f32,
    bf16,
    f16,
    s8,
    u8,
    f8_e4m3,
    f8_e5m2,
    s32,
    u32,
    f64
};
}

// ============================================================
// 轻量级 GPU Tensor
// ============================================================
class Tensor {
public:
    Tensor() = default;

    // 在 GPU 上分配新 tensor
    static Tensor allocate(Context& ctx,
                           const std::vector<int64_t>& shape,
                           aila::DType dtype = aila::DType::bf16) {
        Tensor t;
        t.shape_ = shape;
        t.dtype_ = dtype;
        t.ctx_ = &ctx;
        t.owns_memory_ = true;
        size_t bytes = t.size_bytes();
        t.data_ptr_ = ctx.alloc_device(bytes);
        return t;
    }

    // 在 pinned host USM 上分配新 tensor（device-accessible，释放走 host_budget_）
    static Tensor allocate_host(Context& ctx,
                                const std::vector<int64_t>& shape,
                                aila::DType dtype = aila::DType::bf16) {
        Tensor t;
        t.shape_ = shape;
        t.dtype_ = dtype;
        t.ctx_ = &ctx;
        t.owns_memory_ = true;
        size_t bytes = t.size_bytes();
        t.data_ptr_ = ctx.alloc_host(bytes);
        return t;
    }

    // 从已有 USM 指针创建 view（不拥有内存）
    static Tensor view(Context& ctx, void* ptr,
                       const std::vector<int64_t>& shape,
                       aila::DType dtype = aila::DType::bf16) {
        Tensor t;
        t.shape_ = shape;
        t.dtype_ = dtype;
        t.ctx_ = &ctx;
        t.owns_memory_ = false;
        t.data_ptr_ = ptr;
        return t;
    }

    ~Tensor() {
        if (owns_memory_ && data_ptr_ && ctx_) {
            ctx_->free_device(data_ptr_);
            data_ptr_ = nullptr;
        }
    }

    // Move semantics
    Tensor(Tensor&& other) noexcept {
        *this = std::move(other);
    }

    Tensor& operator=(Tensor&& other) noexcept {
        if (this != &other) {
            if (owns_memory_ && data_ptr_ && ctx_) {
                ctx_->free_device(data_ptr_);
            }
            shape_ = std::move(other.shape_);
            dtype_ = other.dtype_;
            data_ptr_ = other.data_ptr_;
            ctx_ = other.ctx_;
            owns_memory_ = other.owns_memory_;

            other.data_ptr_ = nullptr;
            other.ctx_ = nullptr;
            other.owns_memory_ = false;
        }
        return *this;
    }

    // No copy
    Tensor(const Tensor&) = delete;
    Tensor& operator=(const Tensor&) = delete;

    // ------- Accessors -------

    void* data() { return data_ptr_; }
    const void* data() const { return data_ptr_; }

    template<typename T>
    T* data_as() { return static_cast<T*>(data_ptr_); }
    template<typename T>
    const T* data_as() const { return static_cast<const T*>(data_ptr_); }

    const std::vector<int64_t>& shape() const { return shape_; }
    int64_t shape(int dim) const { return shape_[dim]; }
    int ndim() const { return static_cast<int>(shape_.size()); }
    aila::DType dtype() const { return dtype_; }
    Context* context() const { return ctx_; }
    bool valid() const { return data_ptr_ != nullptr; }

    int64_t numel() const {
        if (shape_.empty()) return 0;
        return std::accumulate(shape_.begin(), shape_.end(), (int64_t)1, std::multiplies<int64_t>());
    }

    size_t element_size() const {
        switch (dtype_) {
            case aila::DType::f32: return 4;
            case aila::DType::bf16:
            case aila::DType::f16: return 2;
            case aila::DType::s8:
            case aila::DType::u8:
            case aila::DType::f8_e4m3:
            case aila::DType::f8_e5m2: return 1;
            case aila::DType::s32:
            case aila::DType::u32: return 4;
            case aila::DType::f64: return 8;
            default: return 0;
        }
    }

    size_t size_bytes() const {
        return numel() * element_size();
    }

    // 零拷贝 reshape（返回新 Tensor view）
    Tensor reshape_view(const std::vector<int64_t>& new_shape) {
        // 验证元素数量一致
        int64_t new_numel = std::accumulate(new_shape.begin(), new_shape.end(),
                                            (int64_t)1, std::multiplies<int64_t>());
        assert(new_numel == numel());
        return Tensor::view(*ctx_, data_ptr_, new_shape, dtype_);
    }

private:
    std::vector<int64_t> shape_;
    aila::DType dtype_ = aila::DType::bf16;
    void* data_ptr_ = nullptr;
    Context* ctx_ = nullptr;
    bool owns_memory_ = false;
};
