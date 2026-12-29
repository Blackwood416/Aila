#include "LoraRuntime.hpp"

#include <sycl/sycl.hpp>
#include <stdexcept>
#include <string>

using bf16 = sycl::ext::oneapi::bfloat16;

void LoraBypass::SetValidated(std::vector<LoraAttachment>&& attachments,
                              int in_features, int out_features) {
    for (size_t idx = 0; idx < attachments.size(); ++idx) {
        const auto& att = attachments[idx];
        if (!att.lora_a.valid() || !att.lora_b.valid()) {
            throw std::invalid_argument("LoraBypass: attachment has invalid lora_a or lora_b tensor");
        }
        if (att.lora_a.ndim() != 2 || att.lora_b.ndim() != 2) {
            throw std::invalid_argument("LoraBypass: lora_a and lora_b must be 2D tensors");
        }
        const int64_t r = att.lora_a.shape(0);
        const int64_t a_in = att.lora_a.shape(1);
        const int64_t b_out = att.lora_b.shape(0);
        const int64_t b_r = att.lora_b.shape(1);
        if (r <= 0 || b_r != r) {
            throw std::invalid_argument("LoraBypass: invalid or mismatched LoRA rank");
        }
        if (in_features > 0 && a_in != in_features) {
            throw std::invalid_argument(
                "LoraBypass: lora_a in_features (" + std::to_string(a_in) +
                ") != projection in_features (" + std::to_string(in_features) + ")");
        }
        if (att.output_rows <= 0 || b_out != att.output_rows) {
            throw std::invalid_argument("LoraBypass: lora_b output rows mismatch");
        }
        if (att.output_offset < 0 ||
            (out_features > 0 && att.output_offset + att.output_rows > out_features)) {
            throw std::invalid_argument("LoraBypass: attachment slice exceeds projection out_features");
        }
    }
    attachments_ = std::move(attachments);
}

float* LoraBypass::EnsureScratch(Context& ctx, size_t count) const {
    if (!scratch_.valid() || static_cast<size_t>(scratch_.numel()) < count) {
        // Retain previous scratch until prior kernels drain before reallocating.
        if (scratch_.valid()) {
            ctx.synchronize();
        }
        scratch_ = Tensor::allocate(ctx, {static_cast<int64_t>(count)}, aila::DType::f32);
    }
    return scratch_.data_as<float>();
}

void LoraBypass::Apply(Context& ctx, const Tensor& input, Tensor& output,
                       int rows, int in_features, int out_features) const {
    if (attachments_.empty() || rows <= 0 || in_features <= 0 || out_features <= 0) {
        return;
    }

    const bf16* in_ptr = static_cast<const bf16*>(input.data());
    bf16* out_ptr = static_cast<bf16*>(output.data());
    const size_t in_stride = static_cast<size_t>(in_features);
    const size_t out_stride = static_cast<size_t>(out_features);
    const size_t num_rows = static_cast<size_t>(rows);

    for (const auto& att : attachments_) {
        if (!att.lora_a.valid() || !att.lora_b.valid() || att.output_rows <= 0) {
            continue;
        }
        const bf16* a_ptr = static_cast<const bf16*>(att.lora_a.data());
        const bf16* b_ptr = static_cast<const bf16*>(att.lora_b.data());
        const int r = static_cast<int>(att.lora_a.shape(0));
        if (r <= 0) continue;
        const size_t rank = static_cast<size_t>(r);
        const size_t slice_rows = static_cast<size_t>(att.output_rows);
        const size_t slice_offset = static_cast<size_t>(att.output_offset);
        const float scale = att.scaling;

        float* inter_ptr = EnsureScratch(ctx, num_rows * rank);

        if (rows == 1) {
            // Single-row decode: SG16 cooperative dot product per rank coordinate
            // so A770 EUs stay saturated instead of launching only `r` scalar items.
            constexpr size_t kSg = 16;
            const size_t global_a = rank * kSg;
            ctx.queue().parallel_for(
                sycl::nd_range<1>(sycl::range<1>(global_a), sycl::range<1>(kSg)),
                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                    const size_t k = it.get_group_linear_id();
                    const size_t lane = it.get_local_linear_id();
                    const bf16* a_row = a_ptr + k * in_stride;
                    float partial = 0.0f;
                    for (size_t j = lane; j < in_stride; j += kSg) {
                        partial += static_cast<float>(a_row[j]) * static_cast<float>(in_ptr[j]);
                    }
                    const float total = sycl::reduce_over_group(
                        it.get_sub_group(), partial, sycl::plus<float>());
                    if (lane == 0) {
                        inter_ptr[k] = total;
                    }
                });

            constexpr size_t kWgB = 128;
            const size_t padded_b = ((slice_rows + kWgB - 1) / kWgB) * kWgB;
            ctx.queue().parallel_for(
                sycl::nd_range<1>(sycl::range<1>(padded_b), sycl::range<1>(kWgB)),
                [=](sycl::nd_item<1> it) {
                    const size_t i = it.get_global_linear_id();
                    if (i >= slice_rows) return;
                    const bf16* b_row = b_ptr + i * rank;
                    float acc = 0.0f;
                    for (size_t k = 0; k < rank; ++k) {
                        acc += static_cast<float>(b_row[k]) * inter_ptr[k];
                    }
                    const size_t out_idx = slice_offset + i;
                    out_ptr[out_idx] = bf16(static_cast<float>(out_ptr[out_idx]) + acc * scale);
                });
        } else {
            // Multi-row decode (2..4) and prefill: 64-bit indexing + explicit out_features stride.
            constexpr size_t kSg = 16;
            const size_t pairs_a = num_rows * rank;
            ctx.queue().parallel_for(
                sycl::nd_range<1>(sycl::range<1>(pairs_a * kSg), sycl::range<1>(kSg)),
                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                    const size_t grp = it.get_group_linear_id();
                    const size_t b = grp / rank;
                    const size_t k = grp % rank;
                    const size_t lane = it.get_local_linear_id();
                    const bf16* a_row = a_ptr + k * in_stride;
                    const bf16* x_row = in_ptr + b * in_stride;
                    float partial = 0.0f;
                    for (size_t j = lane; j < in_stride; j += kSg) {
                        partial += static_cast<float>(a_row[j]) * static_cast<float>(x_row[j]);
                    }
                    const float total = sycl::reduce_over_group(
                        it.get_sub_group(), partial, sycl::plus<float>());
                    if (lane == 0) {
                        inter_ptr[b * rank + k] = total;
                    }
                });

            constexpr size_t kWgB = 128;
            const size_t total_b = num_rows * slice_rows;
            const size_t padded_b = ((total_b + kWgB - 1) / kWgB) * kWgB;
            ctx.queue().parallel_for(
                sycl::nd_range<1>(sycl::range<1>(padded_b), sycl::range<1>(kWgB)),
                [=](sycl::nd_item<1> it) {
                    const size_t idx = it.get_global_linear_id();
                    if (idx >= total_b) return;
                    const size_t b = idx / slice_rows;
                    const size_t i = idx % slice_rows;
                    const bf16* b_row = b_ptr + i * rank;
                    const float* inter_row = inter_ptr + b * rank;
                    float acc = 0.0f;
                    for (size_t k = 0; k < rank; ++k) {
                        acc += static_cast<float>(b_row[k]) * inter_row[k];
                    }
                    const size_t out_idx = b * out_stride + slice_offset + i;
                    out_ptr[out_idx] = bf16(static_cast<float>(out_ptr[out_idx]) + acc * scale);
                });
        }
    }
}
