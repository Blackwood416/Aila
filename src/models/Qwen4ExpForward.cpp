#include "Qwen4ExpBnb4Backend.hpp"
#include "Qwen4ExpBackendInternal.hpp"
#include "../core/AurexBridge.hpp"
#include "../ops/CpuTilePool.hpp"
#include "../memory/SessionMemory.hpp"
#include "../ops/QsaIndexerOps.hpp"
#include "../ops/DFlash2Ops.hpp"
#include "../ops/Qwen4ExpAttentionPair.hpp"
#include "models/Qwen4ExpHotsetPolicy.hpp"
#include "models/Qwen4ExpMoeCopyQueue.hpp"
#include "../utils/EnvUtils.hpp"
#include "../utils/DxgiMemory.hpp"
#include "../profile/Profiling.hpp"
#include <sycl/sycl.hpp>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <optional>
#include <stdexcept>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace fs = std::filesystem;
using bf16 = sycl::ext::oneapi::bfloat16;

using namespace aila::q4e_detail;

namespace {

void apply_silu_div4(Context& ctx, Tensor& buf, size_t count) {
    if ((count % 8) == 0) {
        using vec8 = sycl::vec<bf16, 8>;
        vec8* ptr8 = reinterpret_cast<vec8*>(buf.data());
        size_t count8 = count / 8;
        ctx.queue().submit([&](sycl::handler& cgh) {
            cgh.parallel_for(sycl::range<1>(count8), [=](sycl::id<1> idx) {
                vec8 v_in = ptr8[idx];
                vec8 v_out;
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    float v = static_cast<float>(v_in[k]) * 0.25f;
                    float s = 1.0f / (1.0f + sycl::native::exp(-v));
                    v_out[k] = bf16(v * s);
                }
                ptr8[idx] = v_out;
            });
        });
        return;
    }
    bf16* ptr = static_cast<bf16*>(buf.data());
    ctx.queue().submit([&](sycl::handler& cgh) {
        cgh.parallel_for(sycl::range<1>(count), [=](sycl::id<1> idx) {
            float v = static_cast<float>(ptr[idx]) * 0.25f;
            float s = 1.0f / (1.0f + sycl::native::exp(-v));
            ptr[idx] = bf16(v * s);
        });
    });
}

void apply_sigmoid(Context& ctx, Tensor& buf, size_t count) {
    if ((count % 8) == 0) {
        using vec8 = sycl::vec<bf16, 8>;
        vec8* ptr8 = reinterpret_cast<vec8*>(buf.data());
        size_t count8 = count / 8;
        ctx.queue().submit([&](sycl::handler& cgh) {
            cgh.parallel_for(sycl::range<1>(count8), [=](sycl::id<1> idx) {
                vec8 v_in = ptr8[idx];
                vec8 v_out;
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    float v = static_cast<float>(v_in[k]);
                    float s = 1.0f / (1.0f + sycl::native::exp(-v));
                    v_out[k] = bf16(s);
                }
                ptr8[idx] = v_out;
            });
        });
        return;
    }
    bf16* ptr = static_cast<bf16*>(buf.data());
    ctx.queue().submit([&](sycl::handler& cgh) {
        cgh.parallel_for(sycl::range<1>(count), [=](sycl::id<1> idx) {
            float v = static_cast<float>(ptr[idx]);
            float s = 1.0f / (1.0f + sycl::native::exp(-v));
            ptr[idx] = bf16(s);
        });
    });
}

void apply_two_sigmoid_div4(Context& ctx, Tensor& in_buf, Tensor& out_f32, size_t count) {
    const bf16* in_ptr = static_cast<const bf16*>(in_buf.data());
    float* out_ptr = static_cast<float*>(out_f32.data());
    ctx.queue().submit([&](sycl::handler& cgh) {
        cgh.parallel_for(sycl::range<1>(count), [=](sycl::id<1> idx) {
            float v = static_cast<float>(in_ptr[idx]) * 0.25f;
            float s = 1.0f / (1.0f + sycl::native::exp(-v));
            out_ptr[idx] = 2.0f * s;
        });
    });
}

void add_shared_expert_to_y(Context& ctx, Tensor& y, Tensor& shared_out, Tensor& shared_gate, int rows, int hidden_size) {
    bf16* y_ptr = static_cast<bf16*>(y.data());
    const bf16* s_ptr = static_cast<const bf16*>(shared_out.data());
    const bf16* g_ptr = static_cast<const bf16*>(shared_gate.data());

    if ((hidden_size % 8) == 0) {
        using vec8 = sycl::vec<bf16, 8>;
        const int dim8 = hidden_size / 8;
        constexpr int wg = 64;
        const size_t num_wgs_per_row = (dim8 + wg - 1) / wg;

        if (rows == 1) {
            ctx.queue().submit([&](sycl::handler& cgh) {
                cgh.parallel_for(
                    sycl::nd_range<1>(sycl::range<1>(num_wgs_per_row * wg), sycl::range<1>(wg)),
                    [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                        const size_t d8 = item.get_global_id(0);
                        if (d8 < static_cast<size_t>(dim8)) {
                            const float g_val = static_cast<float>(g_ptr[0]);
                            const float gate_act = 1.0f / (1.0f + sycl::native::exp(-g_val));
                            const size_t elem_offset = d8 * 8;
                            const vec8 s_vec = *reinterpret_cast<const vec8*>(s_ptr + elem_offset);
                            vec8 y_vec = *reinterpret_cast<const vec8*>(y_ptr + elem_offset);
#pragma unroll
                            for (int v = 0; v < 8; ++v) {
                                float s_val = static_cast<float>(s_vec[v]);
                                float y_val = static_cast<float>(y_vec[v]);
                                y_vec[v] = bf16(y_val + gate_act * s_val);
                            }
                            *reinterpret_cast<vec8*>(y_ptr + elem_offset) = y_vec;
                        }
                    });
            });
            return;
        }

        ctx.queue().submit([&](sycl::handler& cgh) {
            cgh.parallel_for(
                sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(rows), num_wgs_per_row * wg),
                                  sycl::range<2>(1, wg)),
                [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(16)]] {
                    const size_t r = item.get_group(0);
                    const size_t d8 = item.get_global_id(1);
                    if (d8 < static_cast<size_t>(dim8)) {
                        const float g_val = static_cast<float>(g_ptr[r]);
                        const float gate_act = 1.0f / (1.0f + sycl::native::exp(-g_val));
                        const size_t elem_offset = r * hidden_size + d8 * 8;
                        const vec8 s_vec = *reinterpret_cast<const vec8*>(s_ptr + elem_offset);
                        vec8 y_vec = *reinterpret_cast<const vec8*>(y_ptr + elem_offset);
#pragma unroll
                        for (int v = 0; v < 8; ++v) {
                            float s_val = static_cast<float>(s_vec[v]);
                            float y_val = static_cast<float>(y_vec[v]);
                            y_vec[v] = bf16(y_val + gate_act * s_val);
                        }
                        *reinterpret_cast<vec8*>(y_ptr + elem_offset) = y_vec;
                    }
                });
        });
        return;
    }

    const size_t total = static_cast<size_t>(rows) * hidden_size;
    ctx.queue().submit([&](sycl::handler& cgh) {
        cgh.parallel_for(sycl::range<1>(total), [=](sycl::id<1> idx) {
            size_t r = idx[0] / hidden_size;
            float g_val = static_cast<float>(g_ptr[r]);
            float gate_act = 1.0f / (1.0f + sycl::native::exp(-g_val));
            float s_val = static_cast<float>(s_ptr[idx[0]]);
            float y_val = static_cast<float>(y_ptr[idx[0]]);
            y_ptr[idx[0]] = bf16(y_val + gate_act * s_val);
        });
    });
}

void dump_hidden_row(Context& ctx, const std::string& path, const Tensor& hidden4, int row_idx, int hidden_dim = 10240) {
    std::vector<bf16> host_buf(hidden_dim);
    const bf16* src = static_cast<const bf16*>(hidden4.data()) + static_cast<size_t>(row_idx) * hidden_dim;
    ctx.memcpy_d2h(host_buf.data(), src, hidden_dim * sizeof(bf16));
    std::ofstream os(path, std::ios::binary);
    if (os) {
        os.write(reinterpret_cast<const char*>(host_buf.data()), hidden_dim * sizeof(bf16));
    }
}

} // namespace

// ============================================================================
// Forward Implementation
// ============================================================================

void Qwen4ExpBnb4Backend::GatherEmbedRowsToPinned(int count) const {
    const size_t row_bytes = static_cast<size_t>(hidden_size_) * sizeof(bf16);
    if (embed_mlx_host_.valid()) {
        const int64_t vocab_rows = embed_mlx_host_.vocab;
        const int words_per_row = hidden_size_ / 8;
        const int groups_per_row = hidden_size_ / 64;
        auto* dst_all = reinterpret_cast<bf16*>(embed_host_rows_);
        for (int t = 0; t < count; ++t) {
            const int id = embed_host_ids_[t];
            if (id < 0 || id >= vocab_rows) {
                throw std::runtime_error("Qwen4ExpBnb4Backend: token id " + std::to_string(id) + " outside the MLX embedding table");
            }
            const uint32_t* w_row = embed_mlx_host_.weight + static_cast<size_t>(id) * words_per_row;
            const bf16* s_row = embed_mlx_host_.scales + static_cast<size_t>(id) * groups_per_row;
            const bf16* b_row = embed_mlx_host_.biases + static_cast<size_t>(id) * groups_per_row;
            bf16* dst = dst_all + static_cast<size_t>(t) * hidden_size_;
            for (int g = 0; g < groups_per_row; ++g) {
                const float sc = static_cast<float>(s_row[g]);
                const float bi = static_cast<float>(b_row[g]);
                for (int w = 0; w < 8; ++w) {
                    const uint32_t word = w_row[g * 8 + w];
                    const int base = g * 64 + w * 8;
                    for (int j = 0; j < 8; ++j) {
                        const uint32_t q = (word >> (4 * j)) & 0xFu;
                        dst[base + j] = bf16(static_cast<float>(q) * sc + bi);
                    }
                }
            }
        }
        return;
    }
    const int64_t rows = embed_host_.shape[0];
    for (int t = 0; t < count; ++t) {
        const int id = embed_host_ids_[t];
        if (id < 0 || id >= rows) {
            throw std::runtime_error("Qwen4ExpBnb4Backend: token id " + std::to_string(id) + " outside the embedding table");
        }
        std::memcpy(embed_host_rows_ + static_cast<size_t>(t) * row_bytes,
                    embed_host_.ptr + static_cast<size_t>(id) * row_bytes, row_bytes);
    }
}

void Qwen4ExpBnb4Backend::EmbedTokens(
    Context& ctx, const int* tokenIdsDevice, int count,
    const int* tokenIdsHost, const Session* session, int start_pos) {
    const bool has_overrides =
        session != nullptr &&
        !session->embeddingOverridePositions_.empty() &&
        session->embeddingOverrideHiddenSize_ == hidden_size_;
    const size_t row_bytes = static_cast<size_t>(hidden_size_) * sizeof(bf16);

    if (!embed_host_.valid() && !embed_mlx_host_.valid()) {
        if (tokenIdsHost) {
            // The resident lookup kernel still reads packed device ids, so a
            // host-id caller gets its ids uploaded asynchronously instead of
            // synchronously; waiting on the previous upload keeps this pinned
            // block safe to rewrite without draining the compute queue.
            if (embed_h2d_event_ != sycl::event{}) embed_h2d_event_.wait_and_throw();
            std::copy_n(tokenIdsHost, count, embed_host_ids_);
            embed_h2d_event_ = ctx.memcpy_h2d_async(
                const_cast<int*>(tokenIdsDevice), embed_host_ids_,
                static_cast<size_t>(count) * sizeof(int));
        }
        ops::embedding_lookup(ctx, *embed_weight_, tokenIdsDevice, count, buf_.x, hidden_size_);
        if (has_overrides) {
            bf16* hidden_ptr = static_cast<bf16*>(buf_.x.data());
            const auto& positions = session->embeddingOverridePositions_;
            const auto& values = session->embeddingOverrideValues_;
            size_t i = 0;
            while (i < positions.size()) {
                const int pos = positions[i];
                if (pos < start_pos || pos >= start_pos + count) {
                    ++i;
                    continue;
                }
                size_t run_end = i + 1;
                while (run_end < positions.size() &&
                       positions[run_end] == positions[run_end - 1] + 1 &&
                       positions[run_end] < start_pos + count) {
                    ++run_end;
                }
                const int local_row = pos - start_pos;
                const size_t run_rows = run_end - i;
                const bf16* src = values.data() + i * static_cast<size_t>(hidden_size_);
                bf16* dst = hidden_ptr + static_cast<size_t>(local_row) * static_cast<size_t>(hidden_size_);
                ctx.memcpy_h2d(dst, src, run_rows * row_bytes);
                i = run_end;
            }
        }
        return;
    }
    if (tokenIdsHost) {
        // Host ids reach the gather directly. The previous forward's row upload
        // may still be reading the pinned rows, and waiting on that copy is a
        // fraction of the queue drain a blocking readback would cost.
        if (embed_h2d_event_ != sycl::event{}) embed_h2d_event_.wait_and_throw();
        std::copy_n(tokenIdsHost, count, embed_host_ids_);
    } else {
        // The blocking readback also drains the previous h2d, so the pinned
        // rows can be reused.
        ctx.memcpy_d2h(
            embed_host_ids_, tokenIdsDevice,
            static_cast<size_t>(count) * sizeof(int));
    }
    GatherEmbedRowsToPinned(count);
    if (has_overrides) {
        const auto& positions = session->embeddingOverridePositions_;
        const auto& values = session->embeddingOverrideValues_;
        for (size_t i = 0; i < positions.size(); ++i) {
            const int pos = positions[i];
            if (pos < start_pos || pos >= start_pos + count) continue;
            const int local_row = pos - start_pos;
            const bf16* src = values.data() + i * static_cast<size_t>(hidden_size_);
            std::memcpy(embed_host_rows_ + static_cast<size_t>(local_row) * row_bytes,
                        src, row_bytes);
        }
    }
    embed_h2d_event_ = ctx.memcpy_h2d_async(buf_.x.data(), embed_host_rows_,
                                            static_cast<size_t>(count) * row_bytes);
}

sycl::event Qwen4ExpBnb4Backend::ForwardLmHead(
    Context& ctx, Tensor& input, Tensor& output, int rows) {
    if (lmHeadMlxEnabled_) {
        if (rows <= 4) {
            lm_head_mlx_.ForwardDecodeRows(ctx, input, output, rows);
        } else {
            lm_head_mlx_.forward(ctx, input, output, rows);
        }
        ++lmHeadQ8ForwardCount_;
        lmHeadQ8RowCount_ += static_cast<uint64_t>(rows);
        return sycl::event{};
    }
    if (lmHeadNf4Enabled_) {
        const auto w_v = aurex::TensorView::make_2d(
            lm_head_nf4_weight_.data(), cfg_.vocab_size, hidden_size_ / 2, aurex::DType::U8);
        const auto s_v = aurex::TensorView::make_2d(
            lm_head_nf4_absmax_.data(), cfg_.vocab_size, hidden_size_ / 64,
            lm_head_nf4_absmax_.dtype() == aila::DType::bf16 ? aurex::DType::BF16 : aurex::DType::F32);
        const auto x_v = (rows == 1)
            ? aurex::TensorView::make_1d(input.data(), hidden_size_, aurex::DType::BF16)
            : aurex::TensorView::make_2d(input.data(), rows, hidden_size_, aurex::DType::BF16);
        const auto y_v = (rows == 1)
            ? aurex::TensorView::make_1d(output.data(), cfg_.vocab_size, aurex::DType::BF16)
            : aurex::TensorView::make_2d(output.data(), rows, cfg_.vocab_size, aurex::DType::BF16);
        if (rows <= 4) {
            aurex::gemv_nf4_bf16(ctx.aurex(), w_v, s_v, x_v, y_v, 64, nullptr);
        } else if (rows <= 16) {
            for (int off = 0; off < rows; off += 4) {
                const int chunk = std::min(4, rows - off);
                const auto xc = (chunk == 1)
                    ? aurex::TensorView::make_1d(input.data_as<bf16>() + static_cast<size_t>(off) * hidden_size_, hidden_size_, aurex::DType::BF16)
                    : aurex::TensorView::make_2d(input.data_as<bf16>() + static_cast<size_t>(off) * hidden_size_, chunk, hidden_size_, aurex::DType::BF16);
                const auto yc = (chunk == 1)
                    ? aurex::TensorView::make_1d(output.data_as<bf16>() + static_cast<size_t>(off) * cfg_.vocab_size, cfg_.vocab_size, aurex::DType::BF16)
                    : aurex::TensorView::make_2d(output.data_as<bf16>() + static_cast<size_t>(off) * cfg_.vocab_size, chunk, cfg_.vocab_size, aurex::DType::BF16);
                aurex::gemv_nf4_bf16(ctx.aurex(), w_v, s_v, xc, yc, 64, nullptr);
            }
        } else {
            aurex::gemm_nf4_bf16(ctx.aurex(), x_v, w_v, s_v, y_v, 64, nullptr);
        }
        ++lmHeadQ8ForwardCount_;
        lmHeadQ8RowCount_ += static_cast<uint64_t>(rows);
        return sycl::event{};
    }
    if (lmHeadQ8Enabled_) {
        const auto w_v = aurex::TensorView::make_2d(
            lm_head_q8_weight_.data(), cfg_.vocab_size, hidden_size_, aurex::DType::I8);
        const auto s_v = aurex::TensorView::make_2d(
            lm_head_q8_scale_.data(), cfg_.vocab_size, hidden_size_ / 64,
            lm_head_q8_scale_.dtype() == aila::DType::bf16 ? aurex::DType::BF16 : aurex::DType::F32);
        const auto x_v = aurex::TensorView::make_2d(
            input.data(), rows, hidden_size_, aurex::DType::BF16);
        const auto y_v = aurex::TensorView::make_2d(
            output.data(), rows, cfg_.vocab_size, aurex::DType::BF16);
        if (rows <= 4) {
            aurex::gemv_w8a16_bf16(ctx.aurex(), w_v, s_v, x_v, y_v, 64);
        } else if (rows <= 16) {
            for (int off = 0; off < rows; off += 4) {
                const int chunk = std::min(4, rows - off);
                const auto xc = aurex::TensorView::make_2d(
                    input.data_as<bf16>() + static_cast<size_t>(off) * hidden_size_,
                    chunk, hidden_size_, aurex::DType::BF16);
                const auto yc = aurex::TensorView::make_2d(
                    output.data_as<bf16>() + static_cast<size_t>(off) * cfg_.vocab_size,
                    chunk, cfg_.vocab_size, aurex::DType::BF16);
                aurex::gemv_w8a16_bf16(ctx.aurex(), w_v, s_v, xc, yc, 64);
            }
        } else {
            aurex::gemm_w8a16_bf16(ctx.aurex(), x_v, w_v, s_v, y_v, 64);
        }
        ++lmHeadQ8ForwardCount_;
        lmHeadQ8RowCount_ += static_cast<uint64_t>(rows);
        if (lmHeadQ8ForwardCount_ == 1)
            AILA_LOG_DEBUG("[Q4E LM Head Q8] actual_enabled=1 backend=aurex_w8a16 rows=%d hidden=%d vocab=%d weight_block=64",
                rows, hidden_size_, cfg_.vocab_size);
        return sycl::event{};
    }
    if (verify_rows_alignment_ && rows > 1) {
        // Verify-path alignment: one head GEMV per row so the window matches
        // sequential B1 logits exactly.
        for (int r = 0; r < rows; ++r) {
            auto x_row = Tensor::view(ctx, input.data_as<bf16>() + size_t(r) * hidden_size_,
                                      {1, hidden_size_});
            auto y_row = Tensor::view(ctx, output.data_as<bf16>() + size_t(r) * cfg_.vocab_size,
                                      {1, cfg_.vocab_size});
            lm_head_.forward(ctx, x_row, y_row, 1);
        }
        return sycl::event{};
    }
    lm_head_.forward(ctx, input, output, rows);
    return sycl::event{};
}

void Qwen4ExpBnb4Backend::DenseLinear(
    Context& ctx, Linear& linear, Tensor* raw_weight,
    Tensor& input, Tensor& output, int count, int out_features, int in_features) {
    static const bool s_native_gemv = aila::env::read_flag("AILA_Q4E_DENSE_GEMV", true);
    if ((count == 1 || ((verify_decode_kernels_ || verify_rows_alignment_) && count >= 2 && count <= 4)) &&
        s_native_gemv && raw_weight && !component_profile_active_for_test_) {
        ops::bf16_gemv_bf16(ctx, *raw_weight, input.data_as<bf16>(), output.data_as<bf16>(),
                            out_features, in_features, count);
        return;
    }
    const int component = component_profile_active_for_test_ && count == 2 && in_features == hidden_size_
        ? (out_features == cfg_.num_experts ? 3 : out_features == 1 ? 4 : -1) : -1;
    if (component >= 0) ctx.synchronize();
    const auto begin = component >= 0 ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    linear.forward(ctx, input, output, count);
    if (component >= 0) {
        ctx.synchronize();
        component_profile_ms_for_test_[component] += std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count();
    }
}

Qwen4ExpBnb4Backend::DecodePendingMlpResidual::~DecodePendingMlpResidual() noexcept {
    // On a host exception, enqueue the residual while its buffers still exist.
    // A failed device queue cannot promise materialization, just as on the old path.
    try { Materialize(); } catch (...) {}
}

void Qwen4ExpBnb4Backend::DecodePendingMlpResidual::Defer() {
    if (pending) throw std::logic_error("MLP residual already pending");
    pending = true;
    ++deferred;
}

void Qwen4ExpBnb4Backend::DecodePendingMlpResidual::Materialize() {
    if (!pending) return;
    ops::hc_inject_add(ctx, hidden, y, inject, rows, hiddenSize, 4);
    pending = false;
    ++materialized;
}

void Qwen4ExpBnb4Backend::DecodePendingMlpResidual::ConsumeNorm(
    const float* normWeight, float eps, bf16* normalized) {
    if (!pending) throw std::logic_error("No pending MLP residual to normalize");
    if (!ops::try_hc_decode_inject_add_and_grouped_rms_norm(ctx, hidden, y, inject,
        normWeight, eps, normalized, hiddenSize, plusOne, rows)) {
        // Clear residual ownership after its submit, before the norm submit can
        // throw. The non-vec path keeps both original kernels unchanged.
        Materialize();
        ops::grouped_rms_norm(ctx, hidden, normWeight, eps, normalized, rows, 4, hiddenSize, plusOne);
        return;
    }
    // Clear immediately after norm submission, before subsequent HC submissions
    // can throw. Unwinding must never inject a successfully consumed residual twice.
    pending = false;
    ++consumedNorm;
}

void Qwen4ExpBnb4Backend::DecodePendingMlpResidual::MarkConsumed() {
    if (!pending) throw std::logic_error("No pending MLP residual to mark consumed");
    // Same discipline as ConsumeNorm: clear immediately after the fused
    // submission that consumed the residual (the relocated in-place update is
    // part of that submission's dependency chain, not of this host call).
    pending = false;
    ++consumedNorm;
}

std::optional<sycl::event> Qwen4ExpBnb4Backend::RunHyperConnectionCombined(
    Context& ctx, Qwen4ExpHyperConnectionLayer& hc, int count, bool with_inject,
    const bf16* pending_y, const float* pending_inj, DecodePendingMlpResidual* pending_mlp) {
    const int hc_dim = 4 * hidden_size_;
    const int lowrank = cfg_.hc_lowrank;
    static const bool s_fused_hc = aila::env::read_flag("AILA_Q4E_HC_FUSED", true);

    static const bool s_small_rows_hc = aila::env::read_flag("AILA_Q4E_SMALL_ROWS_HC", false);
    static const int s_hc_down_wg = [] {
        const int value = aila::env::read_int_raw("AILA_Q4E_HC_DECODE_DOWN_WG", 256);
        return value == 64 || value == 128 ? value : 256;
    }();
    static const bool s_hc_up_streams = aila::env::read_flag("AILA_Q4E_HC_DECODE_UP_STREAMS", false);
    const int hc_down_wg = decodeHcReferenceForTest_ ? 256 : s_hc_down_wg;
    const bool hc_up_streams = !decodeHcReferenceForTest_ && s_hc_up_streams;
    const bool hc_plus_one = !is_mlx_;
    const bool hc_weights_ready = hc.mlx4
        ? (hc.mix_down_mlx.packed_weight_tensor() != nullptr && hc.mix_up_mlx.packed_weight_tensor() != nullptr)
        : (hc.w8a16
            ? (hc.mix_down_q8_w.valid() && hc.mix_down_q8_s.valid() &&
               hc.mix_up_q8_w.valid() && hc.mix_up_q8_s.valid())
            : (hc.mix_down_w != nullptr && hc.mix_up_w != nullptr));
    const bool decode_hc_shape_ok =
        (count == 1 || ((s_small_rows_hc || verify_rows_alignment_ || verify_decode_kernels_) && count >= 2 && count <= 4)) &&
        s_fused_hc && hc_weights_ready && (!with_inject || hc.inject_w);

    const bool hc_esimd_dims_ok =
        (hidden_size_ == 2560 && lowrank == 320) ||
        (hidden_size_ == 2048 && lowrank == 256);
    if (!decodeHcReferenceForTest_ && decode_hc_shape_ok &&
        hc_esimd_dims_ok && hc_down_wg == 256 && !hc_up_streams) {
        if (pending_mlp && pending_mlp->pending) {
            aurex::hc_inject_add_grouped_rms_norm_bf16(
                ctx.aurex(), pending_mlp->hidden, pending_mlp->y, pending_mlp->inject,
                hc.hc_norm_weight->data_as<float>(), buf_.hc_N.data_as<bf16>(),
                cfg_.rms_norm_eps, count, 4, hidden_size_, hc_plus_one);
            pending_mlp->MarkConsumed();
        } else if (pending_y && pending_inj) {
            aurex::hc_inject_add_grouped_rms_norm_bf16(
                ctx.aurex(), static_cast<bf16*>(buf_.hidden4.data()), pending_y, pending_inj,
                hc.hc_norm_weight->data_as<float>(), buf_.hc_N.data_as<bf16>(),
                cfg_.rms_norm_eps, count, 4, hidden_size_, hc_plus_one);
        } else {
            aurex::hc_inject_add_grouped_rms_norm_bf16(
                ctx.aurex(), static_cast<bf16*>(buf_.hidden4.data()), nullptr, nullptr,
                hc.hc_norm_weight->data_as<float>(), buf_.hc_N.data_as<bf16>(),
                cfg_.rms_norm_eps, count, 4, hidden_size_, hc_plus_one);
        }
        if (hc.mlx4) {
            aurex::hc_decode_down_inject_mlx4_bf16(
                ctx.aurex(), static_cast<const bf16*>(buf_.hc_N.data()),
                hc.mix_down_mlx.packed_weight_tensor()->data(),
                hc.mix_down_mlx.scales_tensor()->data_as<bf16>(),
                hc.mix_down_mlx.biases_tensor()->data_as<bf16>(),
                with_inject ? hc.inject_w->data_as<bf16>() : nullptr,
                static_cast<bf16*>(buf_.hc_mix_down.data()),
                with_inject ? static_cast<float*>(buf_.hc_inject_f32.data()) : nullptr,
                lowrank, hidden_size_, 4, count);
            auto hc_up_ev = aurex::hc_decode_up_mix_mlx4_bf16(
                ctx.aurex(), static_cast<const bf16*>(buf_.hc_mix_down.data()),
                hc.mix_up_mlx.packed_weight_tensor()->data(),
                hc.mix_up_mlx.scales_tensor()->data_as<bf16>(),
                hc.mix_up_mlx.biases_tensor()->data_as<bf16>(),
                static_cast<const bf16*>(buf_.hc_N.data()),
                static_cast<bf16*>(buf_.x.data()),
                lowrank, hidden_size_, 4, count);
            if (count == 1) return hc_up_ev;
            return std::nullopt;
        }
        if (hc.w8a16) {
            const aurex::DType sd_dt = (hc.mix_down_q8_s.dtype() == aila::DType::bf16)
                ? aurex::DType::BF16 : aurex::DType::F32;
            const aurex::DType su_dt = (hc.mix_up_q8_s.dtype() == aila::DType::bf16)
                ? aurex::DType::BF16 : aurex::DType::F32;
            aurex::hc_decode_down_inject_w8a16_bf16(
                ctx.aurex(), static_cast<const bf16*>(buf_.hc_N.data()),
                hc.mix_down_q8_w.data_as<int8_t>(), hc.mix_down_q8_s.data(), sd_dt,
                with_inject ? hc.inject_w->data_as<bf16>() : nullptr,
                static_cast<bf16*>(buf_.hc_mix_down.data()),
                with_inject ? static_cast<float*>(buf_.hc_inject_f32.data()) : nullptr,
                lowrank, hidden_size_, 4, count);
            auto hc_up_ev = aurex::hc_decode_up_mix_w8a16_bf16(
                ctx.aurex(), static_cast<const bf16*>(buf_.hc_mix_down.data()),
                hc.mix_up_q8_w.data_as<int8_t>(), hc.mix_up_q8_s.data(), su_dt,
                static_cast<const bf16*>(buf_.hc_N.data()),
                static_cast<bf16*>(buf_.x.data()),
                lowrank, hidden_size_, 4, count);
            if (count == 1) return hc_up_ev;
            return std::nullopt;
        }
        aurex::hc_decode_down_inject_bf16(
            ctx.aurex(), static_cast<const bf16*>(buf_.hc_N.data()),
            hc.mix_down_w->data_as<bf16>(),
            with_inject ? hc.inject_w->data_as<bf16>() : nullptr,
            static_cast<bf16*>(buf_.hc_mix_down.data()),
            with_inject ? static_cast<float*>(buf_.hc_inject_f32.data()) : nullptr,
            lowrank, hidden_size_, 4, count);
        auto hc_up_ev = aurex::hc_decode_up_mix_bf16(
            ctx.aurex(), static_cast<const bf16*>(buf_.hc_mix_down.data()),
            hc.mix_up_w->data_as<bf16>(),
            static_cast<const bf16*>(buf_.hc_N.data()),
            static_cast<bf16*>(buf_.x.data()),
            lowrank, hidden_size_, 4, count);
        if (count == 1) return hc_up_ev;
        return std::nullopt;
    }

    if (pending_mlp && pending_mlp->pending) {
        pending_mlp->ConsumeNorm(hc.hc_norm_weight->data_as<float>(), cfg_.rms_norm_eps,
            buf_.hc_N.data_as<bf16>());
    } else if (pending_y && pending_inj) {
        // The vec8 decode form is the same inject-add plus grouped RMSNorm in
        // one submission, and it keeps the updated row in private storage
        // instead of re-reading H for the output pass. A rejected shape falls
        // back to the reference op below, unchanged.
        const bool vec_done = (count >= 1 && count <= 4) &&
            ops::try_hc_decode_inject_add_and_grouped_rms_norm(
                ctx, static_cast<bf16*>(buf_.hidden4.data()),
                pending_y, pending_inj,
                static_cast<const float*>(hc.hc_norm_weight->data()),
                cfg_.rms_norm_eps, static_cast<bf16*>(buf_.hc_N.data()),
                hidden_size_, hc_plus_one, count);
        if (!vec_done) {
            ops::hc_inject_add_and_grouped_rms_norm(
                ctx, static_cast<bf16*>(buf_.hidden4.data()),
                pending_y, pending_inj,
                static_cast<const float*>(hc.hc_norm_weight->data()),
                cfg_.rms_norm_eps, static_cast<bf16*>(buf_.hc_N.data()),
                count, 4, hidden_size_, hc_plus_one);
        }
    } else {
        ops::grouped_rms_norm(
            ctx, static_cast<const bf16*>(buf_.hidden4.data()),
            static_cast<const float*>(hc.hc_norm_weight->data()),
            cfg_.rms_norm_eps, static_cast<bf16*>(buf_.hc_N.data()),
            count, 4, hidden_size_, hc_plus_one);
    }

    if ((s_small_rows_hc || verify_rows_alignment_ || verify_decode_kernels_) && s_fused_hc &&
        count >= 2 && count <= 4 &&
        hc.mix_down_w && hc.mix_up_w && (!with_inject || hc.inject_w)) {
        ops::hc_decode_down_inject_rows(ctx, buf_.hc_N.data_as<bf16>(),
            hc.mix_down_w->data_as<bf16>(), with_inject ? hc.inject_w->data_as<bf16>() : nullptr,
            buf_.hc_mix_down.data_as<bf16>(), buf_.hc_inject_f32.data_as<float>(),
            lowrank, hidden_size_, 4, count, hc_down_wg);
        ops::hc_decode_up_mix_rows(ctx, buf_.hc_mix_down.data_as<bf16>(), hc.mix_up_w->data_as<bf16>(),
            buf_.hc_N.data_as<bf16>(), buf_.x.data_as<bf16>(), lowrank, hidden_size_, 4, count, hc_up_streams);
        return std::nullopt;
    }
    if (count == 1 && s_fused_hc && hc.mix_down_w && hc.mix_up_w && (!with_inject || hc.inject_w)) {
        ops::hc_decode_down_inject(ctx, static_cast<const bf16*>(buf_.hc_N.data()),
                                   hc.mix_down_w->data_as<bf16>(),
                                   with_inject ? hc.inject_w->data_as<bf16>() : nullptr,
                                   static_cast<bf16*>(buf_.hc_mix_down.data()),
                                   static_cast<float*>(buf_.hc_inject_f32.data()),
                                   lowrank, hidden_size_, 4, hc_down_wg);
        // The up-mix is the last submission and writes buf_.x (the activation
        // the decode CPU complement copies out); hand its event back so the
        // copy queue can depend on the kernel directly instead of a barrier.
        auto hc_up_event =
            ops::hc_decode_up_mix(ctx, static_cast<const bf16*>(buf_.hc_mix_down.data()),
                                     hc.mix_up_w->data_as<bf16>(),
                                     static_cast<const bf16*>(buf_.hc_N.data()),
                                     static_cast<bf16*>(buf_.x.data()),
                                     lowrank, hidden_size_, 4, hc_up_streams);
        return hc_up_event;
    }

    if (hc.mlx4) {
        if (count <= 4) {
            hc.mix_down_mlx.ForwardDecodeRows(ctx, buf_.hc_N, buf_.hc_mix_down, count);
        } else {
            hc.mix_down_mlx.forward(ctx, buf_.hc_N, buf_.hc_mix_down, count);
        }
        apply_silu_div4(ctx, buf_.hc_mix_down, static_cast<size_t>(count) * lowrank);
        if (count <= 4) {
            hc.mix_up_mlx.ForwardDecodeRows(ctx, buf_.hc_mix_down, buf_.hc_mix_up, count);
        } else {
            hc.mix_up_mlx.forward(ctx, buf_.hc_mix_down, buf_.hc_mix_up, count);
        }
    } else if (hc.w8a16) {
        const auto n_v = aurex::TensorView::make_2d(buf_.hc_N.data(), count, hc_dim, aurex::DType::BF16);
        const auto md_v = aurex::TensorView::make_2d(buf_.hc_mix_down.data(), count, lowrank, aurex::DType::BF16);
        const auto mu_v = aurex::TensorView::make_2d(buf_.hc_mix_up.data(), count, hc_dim, aurex::DType::BF16);
        const auto wd_v = aurex::TensorView::make_2d(hc.mix_down_q8_w.data(), lowrank, hc_dim, aurex::DType::I8);
        const auto sd_v = aurex::TensorView::make_2d(
            hc.mix_down_q8_s.data(), lowrank, hc_dim / 64,
            hc.mix_down_q8_s.dtype() == aila::DType::bf16 ? aurex::DType::BF16 : aurex::DType::F32);
        const auto wu_v = aurex::TensorView::make_2d(hc.mix_up_q8_w.data(), hc_dim, lowrank, aurex::DType::I8);
        const auto su_v = aurex::TensorView::make_2d(
            hc.mix_up_q8_s.data(), hc_dim, lowrank / 64,
            hc.mix_up_q8_s.dtype() == aila::DType::bf16 ? aurex::DType::BF16 : aurex::DType::F32);
        if (count <= 4) {
            aurex::gemv_w8a16_bf16(ctx.aurex(), wd_v, sd_v, n_v, md_v, 64);
        } else {
            aurex::gemm_w8a16_bf16(ctx.aurex(), n_v, wd_v, sd_v, md_v, 64);
        }
        apply_silu_div4(ctx, buf_.hc_mix_down, static_cast<size_t>(count) * lowrank);
        if (count <= 4) {
            aurex::gemv_w8a16_bf16(ctx.aurex(), wu_v, su_v, md_v, mu_v, 64);
        } else {
            aurex::gemm_w8a16_bf16(ctx.aurex(), md_v, wu_v, su_v, mu_v, 64);
        }
    } else {
        DenseLinear(ctx, hc.input_mix_weight_down, hc.mix_down_w, buf_.hc_N, buf_.hc_mix_down,
                    count, lowrank, hc_dim);
        apply_silu_div4(ctx, buf_.hc_mix_down, static_cast<size_t>(count) * lowrank);

        DenseLinear(ctx, hc.input_mix_weight_up, hc.mix_up_w, buf_.hc_mix_down, buf_.hc_mix_up,
                    count, hc_dim, lowrank);
    }
    static const bool s_hc_fused_sigmoid =
        aila::env::read_flag("AILA_Q4E_HC_FUSED_SIGMOID", true);
    if (!s_hc_fused_sigmoid) {
        apply_sigmoid(ctx, buf_.hc_mix_up, static_cast<size_t>(count) * hc_dim);
    }

    ops::hc_mix_reduce(ctx, static_cast<const bf16*>(buf_.hc_N.data()),
                       static_cast<const bf16*>(buf_.hc_mix_up.data()),
                       static_cast<bf16*>(buf_.x.data()),
                       count, hidden_size_, 4, s_hc_fused_sigmoid);

    if (with_inject) {
        DenseLinear(ctx, hc.block_inject_weight, hc.inject_w, buf_.hc_N, buf_.hc_inject_buf,
                    count, 4, hc_dim);
        apply_two_sigmoid_div4(ctx, buf_.hc_inject_buf, buf_.hc_inject_f32, static_cast<size_t>(count) * 4);
    }
    return std::nullopt;
}

std::optional<sycl::event> Qwen4ExpBnb4Backend::RunHyperConnection(
    Context& ctx, Qwen4ExpHyperConnectionLayer& hc, int count, bool with_inject) {
    return RunHyperConnectionCombined(ctx, hc, count, with_inject, nullptr, nullptr);
}

Tensor& Qwen4ExpBnb4Backend::ForwardImpl(
    Context& ctx, Session& session,
    const int* tokenIdsDevice, int count, bool lastTokenOnly,
    const ForwardOptions& options, bool run_pp_relay) {
    ValidateSession(session);
    last_l0_argmax_rows_ = 0;
    if (count <= 0) return buf_.logits;
    session.EnsureKvHostCapacity(ctx, session.CurrentLength() + count);
    ValidateGdnHeadPath(session, count);
    if (count == 1 && session.graph_gdn_state_enabled_) {
        int linear_rows = 0;
        int device_authority_rows = 0;
        bool any_host_authority_unsynced = false;
        for (const auto& cache : session.layerCaches_) {
            if (cache.linear_conv_head_dev == nullptr) continue;
            ++linear_rows;
            device_authority_rows += cache.linear_conv_head_device_authority ? 1 : 0;
            any_host_authority_unsynced |=
                !cache.linear_conv_head_device_authority &&
                !cache.linear_conv_head_device_synced;
        }
        if (device_authority_rows == 0 && any_host_authority_unsynced) {
            PrepareGdnGraphState(ctx, session);
        }
    }
    static const int s_cold_split_num =
        std::clamp(aila::env::read_int_raw("AILA_Q4E_COLD_SPLIT_NUM", 0), 0, 256);
    static const bool s_direct_arena_stage =
        aila::env::read_flag("AILA_Q4E_STAGE_DIRECT_ARENA", true);
    // The split is a token-level share, not a per-layer floor. Reset it once
    // per forward; prefill and multi-row verify never consume it.
    cold_split_credit_ = 0;
    cold_split_num_ = s_cold_split_num;
    direct_arena_stage_ = s_direct_arena_stage;
    cold_split_this_forward_ = false;
    static const bool profile_components = aila::env::read_flag("AILA_Q4E_PROFILE_COMPONENTS", false);
    component_profile_active_for_test_ = profile_components && options.decode_verification && count == 2;
    component_profile_ms_for_test_.fill(0);
    if (options.decode_verification && options.prefill_remaining >= 0)
        throw std::invalid_argument("Decode verification cannot be a prefill slice");

    int start_pos = session.currentLength_;
    int cached_len = start_pos + count;
    if (cached_len > max_seq_len_) {
        throw std::runtime_error("Qwen4ExpBnb4Backend: context length " +
                                 std::to_string(cached_len) + " exceeds max_seq_len " +
                                 std::to_string(max_seq_len_));
    }

    const int checkpoint_after = options.snapshot_policy == SnapshotPolicy::ReusablePrefix
        ? options.checkpoint_after : 0;
    if (checkpoint_after < 0 || (checkpoint_after > 0 &&
        !CanCaptureInteriorCheckpoint(session, count, checkpoint_after))) {
        throw std::invalid_argument("Qwen4ExpBnb4Backend: interior checkpoint requires short dense prefill, two multi-token sides and two slots");
    }
    if (run_pp_relay && is_pipeline_head() && lastTokenOnly && !options.decode_verification &&
        checkpoint_after == 0 && !options.capture_snapshot) {
        int micro_chunk = aila::env::read_int_raw("AILA_PP_PREFILL_MICRO_CHUNK", -1);
        if (micro_chunk < 0) {
            bool has_cold_experts = host_arena_.ResidentExperts() > 0;
            for (const auto& peer : pp_peers_) {
                if (peer.backend && peer.backend->host_arena().ResidentExperts() > 0) {
                    has_cold_experts = true;
                    break;
                }
            }
            if (has_cold_experts) {
                // Splitting a host-cold-expert model re-stages cold experts on
                // every chunk (Probe D: +5%..+52% TTFT on Qwen3.8), so keep one
                // chunk even when the resident-only Wave 3A table would split.
                micro_chunk = 0;
            } else {
                // Adaptive XMX-friendly micro-chunk schedule calibrated on Dual-A770:
                //   <=3072: single chunk (pipelining overhead outweighs overlap at small pp)
                //   <=4096: 2048 (2 chunks, best at pp=4096)
                //   <=12288: 3072 (3-4 chunks, best at pp=6144/8192/12288)
                //   >12288: 4096 (keeps >=128 tok/expert for LargeTile XMX at 16K+)
                if (count <= 3072) micro_chunk = 0;
                else if (count <= 4096) micro_chunk = 2048;
                else if (count <= 12288) micro_chunk = 3072;
                else micro_chunk = 4096;
            }
        }
        if (micro_chunk > 0 && count > micro_chunk) {
            return ForwardPrefillPipelined(ctx, session, tokenIdsDevice, count, options, micro_chunk);
        }
    }
    if (count == 1 && lastTokenOnly && !dflash2_capture_.aux_hidden_concat_dev && TryForwardL0DecodeStage(ctx, session, tokenIdsDevice, options, 1)) {
        ++consecutive_b1_decode_steps_;
        return lastTokenLogits_;
    }
    if (count >= 2 && count <= 4 && !lastTokenOnly && options.decode_verification &&
        TryForwardL0DecodeStage(ctx, session, tokenIdsDevice, options, count)) {
        consecutive_b1_decode_steps_ = 0;
        return lastTokenLogits_;
    }
    last_forward_was_l0_ = false;
    if (count == 1 && !options.decode_verification && options.prefill_remaining < 0 && options.need_logits) {
        ++consecutive_b1_decode_steps_;
    } else {
        consecutive_b1_decode_steps_ = 0;
    }
    ensure_runtime_buffers(ctx, count);
    if (moe_compact_tile_ && count > 4) ctx.queue().memset(buf_.moe_compact_invalid.data(),0,sizeof(int));
    StateSnapshot* interior = checkpoint_after > 0
        ? &ReserveSnapshot(session, start_pos + checkpoint_after) : nullptr;
    Bnb4BitLinear::PrefillDispatchStats prefill_stats_t0{};
    if (count > 1) {
        prefill_stats_t0 = Bnb4BitLinear::get_prefill_dispatch_stats();
    }

    if (count > 1 || start_pos == 0) {
        session.consecutive_no_miss_layers_ = 0;
    }

    const int* ple_ids_ptr = nullptr;
    bool reuse_ple = false;
    bf16* hidden4_ptr = static_cast<bf16*>(buf_.hidden4.data());
    const int h_size = hidden_size_;
    const size_t hc_hidden_stride = static_cast<size_t>(4) * static_cast<size_t>(h_size);
    if (stage_cfg_.is_first_stage()) {
    // 1. Embedding lookup + optional vision embedding override
    EmbedTokens(ctx, tokenIdsDevice, count, options.host_token_ids, &session, start_pos);

    // P0: Early PLE prepare pipeline (pure prepare + async DMA to double-buffered staging)
    ple_ids_ptr = embed_host_ids_;
    if (!embed_host_.valid() && !embed_mlx_host_.valid()) {
        // The host ids were already copied into the pinned block by EmbedTokens;
        // only a device-id caller has to read them back.
        if (options.host_token_ids) {
            std::copy_n(options.host_token_ids, count, embed_host_ids_);
        } else {
            ctx.memcpy_d2h(embed_host_ids_, tokenIdsDevice, static_cast<size_t>(count) * sizeof(int));
        }
    }
    static const bool ple_lookahead = aila::env::read_flag("AILA_Q4E_PLE_ASYNC", true);
    reuse_ple = ple_lookahead && options.prefill_remaining >= 0 &&
        PleTicketEpochMatches(session, ple_next_ticket_) &&
        ple_next_ticket_.start_pos == start_pos && ple_next_ticket_.prev_tokens_in == session.ple_state_.prev_tokens &&
        ple_.MatchesInput(ple_next_ticket_, ple_ids_ptr, count);
    if (reuse_ple) ple_ticket_ = ple_next_ticket_;
    else ple_ticket_ = ple_.prepare(ctx, session.ple_state_, ple_ids_ptr, count,
                                    &session, session.generation(), start_pos,
                                    session.ple_ticket_epoch());
    ple_next_ticket_.valid = false;
    if (ple_lookahead && options.prefill_remaining > 0 && options.next_prefill_count > 0) {
        if (!options.next_prefill_tokens || options.next_prefill_count > options.prefill_remaining ||
            options.next_prefill_count > max_seq_len_ - cached_len)
            throw std::invalid_argument("Invalid Qwen4Exp PLE lookahead chunk");
        // N-gram lookup depends only on the known tokens and two-token history.
        // The existing worker and other staging slot prepare it while this
        // chunk runs; recurrent state is committed only by the actual forward.
        Qwen4ExpPleState future;
        future.prev_tokens = ple_ticket_.prev_tokens_next;
        ple_next_ticket_ = ple_.prepare(ctx, future, options.next_prefill_tokens,
            options.next_prefill_count, &session, session.generation(), cached_len,
            session.ple_ticket_epoch());
    }

    // Vision embedding overrides (if any) were already merged into buf_.x inside EmbedTokens.

    // Repeat embedding 4x into hidden4: [count, 4 * hidden_size_]
    const bf16* embed_ptr = static_cast<const bf16*>(buf_.x.data());

    if (count == 1 && (h_size % 8 == 0)) {
        using vec8 = sycl::vec<bf16, 8>;
        const int dim8 = h_size / 8;
        constexpr int wg = 256;
        const size_t num_wgs = (dim8 + wg - 1) / wg;
        ctx.queue().submit([&](sycl::handler& cgh) {
            cgh.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(num_wgs * wg), sycl::range<1>(wg)),
                [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                    const int i = static_cast<int>(item.get_global_id(0));
                    if (i < dim8) {
                        const vec8 val = *reinterpret_cast<const vec8*>(embed_ptr + i * 8);
#pragma unroll
                        for (int s = 0; s < 4; ++s) {
                            *reinterpret_cast<vec8*>(hidden4_ptr + s * h_size + i * 8) = val;
                        }
                    }
                });
        });
    } else if (h_size % 8 == 0) {
        using vec8 = sycl::vec<bf16, 8>;
        const int dim8 = h_size / 8;
        constexpr int wg = 256;
        ctx.queue().submit([&](sycl::handler& cgh) {
            cgh.parallel_for(
                sycl::nd_range<2>(sycl::range<2>(count, wg), sycl::range<2>(1, wg)),
                [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(16)]] {
                    const size_t t = item.get_group(0);
                    const int lid = static_cast<int>(item.get_local_id(1));
                    const size_t t_embed_base = t * h_size;
                    const size_t t_hidden_base = t * hc_hidden_stride;
                    for (int i = lid; i < dim8; i += wg) {
                        const vec8 val = *reinterpret_cast<const vec8*>(embed_ptr + t_embed_base + i * 8);
#pragma unroll
                        for (int s = 0; s < 4; ++s) {
                            *reinterpret_cast<vec8*>(hidden4_ptr + t_hidden_base + s * h_size + i * 8) = val;
                        }
                    }
                });
        });
    } else {
        ctx.queue().submit([&](sycl::handler& cgh) {
            cgh.parallel_for(sycl::range<1>(static_cast<size_t>(count) * h_size), [=](sycl::id<1> idx) {
                size_t t = idx[0] / h_size;
                size_t d = idx[0] % h_size;
                bf16 val = embed_ptr[idx[0]];
                for (int s = 0; s < 4; ++s) {
                    hidden4_ptr[t * hc_hidden_stride + s * h_size + d] = val;
                }
            });
        });
    }
    } // end is_first_stage()

    constexpr int kMaxTopK = 16; // moe_decode_* kernels capture at most 16 slots
    const int top_k = cfg_.num_experts_per_tok;
    if (top_k > kMaxTopK) {
        throw std::runtime_error("Qwen4ExpBnb4Backend: num_experts_per_tok exceeds 16");
    }
    // Experimental tiny-prefill/verification route. Keep it opt-in until full
    // model numerics and state semantics are accepted for each supported shape.
    static const bool s_small_rows_decode = aila::env::read_flag("AILA_Q4E_SMALL_ROWS_DECODE", false);
    static const bool s_verify_small_rows = aila::env::read_flag("AILA_Q4E_VERIFY_SMALL_ROWS", false);
    static const bool s_verify_decode_kernels =
        aila::env::read_flag("AILA_Q4E_VERIFY_DECODE_KERNELS", true);
    const bool verify_rows_alignment = s_verify_small_rows && options.decode_verification &&
        count >= 2 && count <= 4;
    // AILA_Q4E_VERIFY_DECODE_KERNELS keeps verify_rows_alignment_ off on purpose:
    // the window then runs the multi-row decode-row projections and the fused
    // two-launch hyper-connection while the LM head keeps its single-launch
    // multi-row kernel instead of one GEMV per row.
    const bool verify_decode_kernels = options.decode_verification && s_verify_decode_kernels &&
        count >= 2 && count <= 4 && !verify_rows_alignment;
    const bool small_rows_decode =
        (s_small_rows_decode || verify_rows_alignment || verify_decode_kernels) &&
        count >= 2 && count <= 4;
    // Scope the verify-path alignment to this forward; the in-order submission
    // means the flag only affects kernels queued here.
    struct VerifyRowsAlignScope {
        Qwen4ExpBnb4Backend& self;
        bool prev;
        VerifyRowsAlignScope(Qwen4ExpBnb4Backend& s, bool v, bool decode)
            : self(s), prev(s.verify_rows_alignment_) {
            self.verify_rows_alignment_ = v;
            self.verify_decode_kernels_ = decode;
            self.ple_.set_rows_decode(v || decode);
        }
        ~VerifyRowsAlignScope() {
            self.verify_rows_alignment_ = prev;
            self.verify_decode_kernels_ = false;
            self.ple_.set_rows_decode(prev);
        }
    } verifyRowsAlignScope{*this, verify_rows_alignment, verify_decode_kernels};
    auto project_prefill = [&](Projection& projection, Tensor& input, Tensor& output) {
        if (small_rows_decode) projection.ForwardDecodeRows(ctx, linear_scratch_, input, output, count);
        else projection.Forward(ctx, linear_scratch_, input, output, count);
    };
    // Verify-path alignment: a raw-weight BF16 GEMV per row so router/shared
    // gate projections in a 2..4 row window match sequential B1 decode. Inert
    // (single GEMM) unless AILA_Q4E_VERIFY_SMALL_ROWS is on.
    auto dense_rows = [&](Linear& linear, Tensor* raw_weight, Tensor& input, Tensor& output,
                          int out_features, int in_features) {
        if (!verify_rows_alignment_) {
            DenseLinear(ctx, linear, raw_weight, input, output, count, out_features, in_features);
            return;
        }
        for (int r = 0; r < count; ++r) {
            auto in_row = Tensor::view(ctx, input.data_as<bf16>() + size_t(r) * in_features, {1, in_features});
            auto out_row = Tensor::view(ctx, output.data_as<bf16>() + size_t(r) * out_features, {1, out_features});
            DenseLinear(ctx, linear, raw_weight, in_row, out_row, 1, out_features, in_features);
        }
    };
    static const std::string s_dump_dir = aila::env::read_string("AILA_DEBUG_Q4E_DUMP_DIR", "");
    static const bool s_profile = aila::env::read_flag("AILA_PROFILE_Q4E_DECODE", false);
    static const bool s_work_summary = aila::env::read_flag("AILA_Q4E_WORK_SUMMARY", false);
    using prof_clock = std::chrono::steady_clock;
    auto prof_ms = [](prof_clock::time_point a, prof_clock::time_point b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };
    const auto prof_t0 = prof_clock::now();
    static const bool s_trace_markers = aila::env::read_flag("AILA_Q4E_TRACE_MARKERS", false);
    double prof_router_sync_ms = 0.0;
    double prof_acquire_ms = 0.0;
    // P7 route-replay probe: counters only, env-gated, default off. Measures
    // how much of a token's cold set equals the previous token's route for the
    // same layer (input to a speculative CPU precompute design).
    static const bool s_route_replay_count = aila::env::read_flag("AILA_Q4E_ROUTE_REPLAY_COUNT", false);
    static std::array<std::array<int, 16>, 64> s_route_prev{};
    static std::array<uint8_t, 64> s_route_prev_valid{};
    uint64_t rr_slots = 0, rr_overlap = 0, rr_cold = 0, rr_cold_prev = 0;
    const auto adaptive_stats0 = adaptive_cache_.Stats();
    aila::HeteroExecutionStats cold_stats0 = expert_executor_.stats();

    // AILA_PROFILE_Q4E_STAGES serializes after every stage; use for relative cost only.
    static const bool s_stages = aila::env::read_flag("AILA_PROFILE_Q4E_STAGES", false);
    enum { kStagePle, kStageHc, kStageLinearAttn, kStageFullAttn, kStageRouter,
           kStageExperts, kStageShared, kStageHead, kStageCount };
    double stage_ms[kStageCount] = {};
    auto stage_t = prof_clock::now();
    const bool is_prefill = !options.decode_verification && (options.prefill_remaining >= 0 || count > 1);
    if (!is_prefill && expert_executor_.cpu_overlap_enabled() &&
        ops::cpu::TilePoolPinningEnabled() &&
        (ops::cpu::CpuCorePartitionInfo().partitioned || ops::cpu::PhysicalCoreCount() >= 6)) {
        static thread_local bool s_host_pinned = false;
        if (!s_host_pinned) {
            ops::cpu::PinCurrentThreadToNonWorkerCoresForPlan(
                expert_executor_.cpu_core_partition());
            s_host_pinned = true;
            AILA_LOG_DEBUG("[Q4E HostThreadPin] pinned_non_worker_cores=1 worker_threads=%d physical_cores=%d p_cores=%d",
                          ops::cpu::ConfiguredTilePoolThreads(), ops::cpu::PhysicalCoreCount(),
                          ops::cpu::PerformanceCoreCount());
        }
    }
    cold_split_this_forward_ = cold_split_num_ > 0 && direct_arena_stage_ &&
        count == 1 && !is_prefill && copy_q_ != nullptr;
    static const bool s_decode_pending_mlp = aila::env::read_flag("AILA_Q4E_DECODE_PENDING_MLP_RESIDUAL", true);
    const bool decode_pending_mlp = !decodeHcReferenceForTest_ && s_decode_pending_mlp &&
        (count == 1 || (options.decode_verification && count >= 2 && count <= 4)) &&
        !is_prefill && !interior;
    DecodePendingMlpResidual pending_mlp(ctx, buf_.hidden4.data_as<bf16>(),
        buf_.y.data_as<bf16>(), buf_.hc_inject_f32.data_as<float>(), hidden_size_, count, !is_mlx_);
    static const bool s_moe_front_fused = aila::env::read_flag("AILA_Q4E_MOE_FRONT_FUSED", true);
    static const bool s_front_native_gemv = aila::env::read_flag("AILA_Q4E_DENSE_GEMV", true);
    // D1 layer-boundary decode pipeline defaults.
    static const bool s_cpu_route_early = aila::env::read_flag("AILA_Q4E_CPU_ROUTE_EARLY", true);
    static const bool s_stagein_hoist = aila::env::read_flag("AILA_Q4E_STAGEIN_HOIST", true);
    static const bool s_stagein_after_route =
        aila::env::read_flag("AILA_Q4E_STAGEIN_AFTER_ROUTE", false);
    // Decode-only: read back the route launch's execution status before the
    // shared expert is submitted, so the two submissions do not share the
    // route kernel's in-flight release point.
    static const bool s_join_release = aila::env::read_flag("AILA_Q4E_JOIN_RELEASE", true);
    static const bool s_fuse_shared = aila::env::read_flag("AILA_Q4E_MOE_SHARED_FUSED", true);
    auto stage = [&](int s) {
        if (!s_stages && !s_work_summary) return;
        if (s_stages) ctx.synchronize();
        const auto now = prof_clock::now();
        stage_ms[s] += prof_ms(stage_t, now);
        stage_t = now;
    };

    // --- R1 instrumentation (B6) ------------------------------------------------
    // (a) Host-side submit intervals for the sub-steps that previously only
    //     existed inside the unprinted "MoE-front/shared" residual. Pure
    //     steady_clock deltas around submission blocks; no queue interaction.
    const bool host_split = s_work_summary;
    double host_moe_front_ms = 0.0;
    double host_topk_submit_ms = 0.0;
    double host_shared_submit_ms = 0.0;
    double host_shared_add_ms = 0.0;
    double host_hc_inject_ms = 0.0;
    auto hsplit_begin = [&]() { return host_split ? prof_clock::now() : prof_clock::time_point{}; };
    auto hsplit_add = [&](double& acc, prof_clock::time_point t0) {
        if (host_split) acc += prof_ms(t0, prof_clock::now());
    };
    // (b) Optional queue-span device timing. The gate adds one in-order barrier
    //     per phase boundary and a single wait at the end of Forward, so it must
    //     stay off (default) for any throughput receipt. It is only usable when
    //     the queue was created with sycl::property::queue::enable_profiling
    //     (Context.hpp:32-35, engine gate AILA_PROFILE_Q4E_COLD_DEVICE); the
    //     shared-model worker owns a non-profiling Context (inference/Model.cpp
    //     DeviceState), so there the fields print 0 after a one-time warning.
    static const bool s_decode_stage_events = aila::env::read_flag("AILA_Q4E_DECODE_STAGE_EVENTS", false);
    const bool dev_trace_wanted = s_decode_stage_events && s_work_summary;
    bool dev_trace = false;
    if (dev_trace_wanted) {
        dev_trace = ctx.queue().has_property<sycl::property::queue::enable_profiling>();
        if (!dev_trace) {
            static bool warned = false;
            if (!warned) {
                warned = true;
                AILA_LOG_WARN("[Q4E DecodeStageEvents] gate on but queue profiling is off; "
                              "dev_*_ms stay 0 (queue property fixed in Context.hpp:32-35)");
            }
        }
    }
    // Round 2 (R1 C2): kDevMisc is kept as the "unclassified" slot but no
    // marker credits it anymore; the former misc markers now land in
    // kDevInter (layer boundary), kDevPle (PLE block) and kDevPreRouter
    // (post StageResidentInput flag tail). kDevStageIn splits the
    // MLP-HC -> pre-router window at the resident-input handoff.
    // misc_dev_ms must print ~0: non-zero means a marker lost its bucket.
    enum { kDevMisc, kDevHc, kDevLinear, kDevFull, kDevRouter, kDevShared,
           kDevExperts, kDevResid, kDevHead,
           kDevInter, kDevPle, kDevStageIn, kDevPreRouter, kDevCount };
    double dev_ms[kDevCount] = {};
    struct DevMark { sycl::event ev; int bucket; };
    std::vector<DevMark> dev_marks;
    auto dev_mark = [&](int bucket) {
        if (!dev_trace) return;
        dev_marks.push_back(DevMark{ctx.queue().ext_oneapi_submit_barrier(), bucket});
    };
    dev_mark(kDevMisc);  // pre-loop anchor (mark[0] is never credited)
    // ----------------------------------------------------------------------------

    // D1: a stash from a previous forward call is never valid.
    d1_stash_valid = false;
    d1_stash_layer = -1;
    d1_stash_cpu_count = -1;
    deferred_cpu_join_pending_ = false;
    deferred_cpu_merge_event_ = sycl::event{};
    auto complete_deferred_cpu_join = [&]() {
        if (!deferred_cpu_join_pending_) return;
        const auto t_join0 = (s_stages || s_work_summary) ? prof_clock::now() : prof_clock::time_point{};
        if (expert_executor_.HasPendingArenaColdRows()) {
            expert_executor_.JoinDeferredArenaColdRows(deferred_cpu_merge_event_);
        } else {
            (void)expert_executor_.JoinResidentCold(resident_down_.data_as<float>(), nullptr);
            expert_executor_.FinishResidentCpuRead(deferred_cpu_merge_event_);
        }
        deferred_cpu_join_pending_ = false;
        deferred_cpu_merge_event_ = sycl::event{};
        if (s_stages || s_work_summary) {
            const auto now = prof_clock::now();
            stage_ms[kStageRouter] += prof_ms(stage_t, t_join0);
            stage_ms[kStageExperts] += prof_ms(t_join0, now);
            stage_t = now;
        }
    };
    struct DeferredCpuJoinGuard {
        Qwen4ExpBnb4Backend& self;
        ~DeferredCpuJoinGuard() noexcept {
            if (self.deferred_cpu_join_pending_) {
                self.expert_executor_.AbortResidentCold();
                self.deferred_cpu_join_pending_ = false;
                self.deferred_cpu_merge_event_ = sycl::event{};
            }
        }
    } deferredJoinGuard{*this};

    // Block-native QSA decode attends 512 selected blocks plus the 4-token
    // tail, so a single token past the 2,051-token dense budget no longer needs
    // the deferred CPU join drained at every full-attention layer boundary.
    static const bool s_qsa_block_native = aila::env::read_flag("AILA_QSA_BLOCK_NATIVE", true);

    // 2. 48 Transformer Layers
    for (int L = stage_layer_begin(); L < stage_layer_end(); ++L) {
        auto& layer = layers_[L];
        auto& cache = session.layerCaches_[L];
        if (!s_dump_dir.empty() || s_stages || dev_trace ||
            (!layer.is_linear && (start_pos + count) > 2051 &&
             (!s_qsa_block_native || count > 4 || verify_rows_alignment_))) {
            complete_deferred_cpu_join();
        }
        // Round 2: layer boundary = queue idle from the previous layer's last
        // marker through this loop header (dump checks, host bookkeeping).
        dev_mark(kDevInter);

        // 2.0. PLE on Layer 1 (Epilogue Residual Fused via P0 PleTicket)
        if (L == 1) {
            // PLE reads the residual stack before this layer's HC norm.
            pending_mlp.Materialize();
            if (!PleTicketEpochMatches(session, ple_ticket_) ||
                ple_ticket_.start_pos != start_pos) {
                ple_ticket_ = ple_.prepare(ctx, session.ple_state_, ple_ids_ptr, count,
                                           &session, session.generation(), start_pos,
                                           session.ple_ticket_epoch());
            }
            ple_.consume(ctx, ple_ticket_, session.ple_state_,
                         hidden4_ptr, nullptr, hidden4_ptr, checkpoint_after,
                         interior ? &interior->ple_snapshot : nullptr,
                         buf_.phase_scratch.valid() ? buf_.phase_scratch.data() : nullptr,
                         buf_.phase_scratch.valid() ? buf_.phase_scratch.size_bytes() : 0);
            ple_.commit(ple_ticket_, session.ple_state_);
        }

        stage(kStagePle);
        // Round 2: PLE-only window (pending_mlp.Materialize + ple prepare/
        // consume at L==1; ~empty on the other 47 layers).
        dev_mark(kDevPle);

        // 2.1. Attn Hyper-Connection
        if (verification_hidden_in_for_test_ &&
            count <= verification_stage_rows_for_test_) {
            pending_mlp.Materialize();
            ctx.queue().memcpy(
                verification_hidden_in_for_test_ + size_t(L) * verification_stage_rows_for_test_ * hc_hidden_stride,
                buf_.hidden4.data(), size_t(count) * hc_hidden_stride * sizeof(bf16));
        }
        if (pending_mlp.pending)
            RunHyperConnectionCombined(ctx, layer.attn_hc, count, true, nullptr, nullptr, &pending_mlp);
        else
            RunHyperConnection(ctx, layer.attn_hc, count, true);
        if (dflash2_capture_.aux_hidden_concat_dev &&
            dflash2_capture_.capture_layer_indices &&
            dflash2_capture_.aux_row_offset >= 0 &&
            dflash2_capture_.aux_row_offset < count &&
            (count - dflash2_capture_.aux_row_offset) <= dflash2_capture_.aux_max_rows) {
            const int cap_off = dflash2_capture_.aux_row_offset;
            const int cap_rows = count - cap_off;
            const auto& caps = *dflash2_capture_.capture_layer_indices;
            for (int tap_idx = 0; tap_idx < static_cast<int>(caps.size()); ++tap_idx) {
                if (caps[static_cast<size_t>(tap_idx)] == L) {
                    ::ops::dflash2_scatter_tap_bf16(
                        ctx, buf_.x.data_as<bf16>() + static_cast<size_t>(cap_off) * static_cast<size_t>(hidden_size_),
                        dflash2_capture_.aux_hidden_concat_dev,
                        cap_rows, hidden_size_,
                        static_cast<int>(caps.size()), tap_idx);
                    break;
                }
            }
        }
        if (verification_attn_in_for_test_ && count <= verification_stage_rows_for_test_) {
            ctx.queue().memcpy(
                verification_attn_in_for_test_ + size_t(L) * verification_stage_rows_for_test_ * hidden_size_,
                buf_.x.data(), size_t(count) * hidden_size_ * sizeof(bf16));
        }
        stage(kStageHc);
        dev_mark(kDevHc);

        // Attention tiles advance this layer's state before routing the whole window.
        RunAttentionWindow(ctx, session, L, count, start_pos, interior, checkpoint_after, !is_prefill);
        if (verification_attn_raw_for_test_ && count <= verification_stage_rows_for_test_) {
            ctx.queue().memcpy(
                verification_attn_raw_for_test_ + size_t(L) * verification_stage_rows_for_test_ * static_cast<size_t>(full_q_dim_),
                buf_.attn_out.data(), size_t(count) * static_cast<size_t>(full_q_dim_) * sizeof(bf16));
        }
        if (verification_attn_out_for_test_ && count <= verification_stage_rows_for_test_) {
            ctx.queue().memcpy(
                verification_attn_out_for_test_ + size_t(L) * verification_stage_rows_for_test_ * hidden_size_,
                buf_.y.data(), size_t(count) * hidden_size_ * sizeof(bf16));
        }

        stage(layer.is_linear ? kStageLinearAttn : kStageFullAttn);
        dev_mark(layer.is_linear ? kDevLinear : kDevFull);

        // 2.3. Attn Residual Add & 2.4. MLP Hyper-Connection (P1 Fused)
        static const bool s_fuse_attn_mlp_gr = aila::env::read_flag("AILA_Q4E_FUSE_ATTN_MLP_GR", true);
        std::optional<sycl::event> mlp_hc_ev;
        if (s_fuse_attn_mlp_gr) {
            mlp_hc_ev = RunHyperConnectionCombined(ctx, layer.mlp_hc, count, true,
                                                   static_cast<const bf16*>(buf_.y.data()),
                                                   static_cast<const float*>(buf_.hc_inject_f32.data()));
        } else {
            ops::hc_inject_add(ctx, static_cast<bf16*>(buf_.hidden4.data()),
                               static_cast<const bf16*>(buf_.y.data()),
                               static_cast<const float*>(buf_.hc_inject_f32.data()),
                               count, hidden_size_, 4);
            mlp_hc_ev = RunHyperConnection(ctx, layer.mlp_hc, count, true);
        }
        stage(kStageHc);
        dev_mark(kDevHc);

        const bool moe_front_fused = s_moe_front_fused && s_front_native_gemv && moeFrontFusedGpu_ &&
            !decodeHcReferenceForTest_ && !gpuNf4Q8ReferenceForTest_ &&
            (count == 1 || (options.decode_verification && count >= 2 && count <= 4)) && !is_prefill &&
            (hidden_size_ % 64) == 0 && (cfg_.num_experts == 512 || cfg_.num_experts == 256) &&
            layer.router_w && layer.shared_expert_gate_w &&
            layer.router_w->dtype() == aila::DType::bf16 &&
            layer.shared_expert_gate_w->dtype() == aila::DType::bf16 &&
            layer.router_w->numel() == int64_t(cfg_.num_experts) * hidden_size_ && layer.shared_expert_gate_w->numel() == hidden_size_;
        const bool fused_x_stagein = moe_front_fused && expert_executor_.cpu_overlap_enabled() &&
            expert_executor_.x_host_ptr() != nullptr && count <= expert_executor_.max_cpu_tokens();
        const bool stagein_hoisted = !fused_x_stagein && s_stagein_hoist &&
            (count == 1 || (options.decode_verification && count >= 2 && count <= 4)) &&
            count <= expert_executor_.max_cpu_tokens() &&
            expert_executor_.cpu_overlap_enabled();
        verify_x_already_staged_ = fused_x_stagein || stagein_hoisted;
        const bool stagein_after_route = !fused_x_stagein && s_stagein_after_route && !s_stagein_hoist &&
            count == 1 && !is_prefill &&
            expert_executor_.cpu_overlap_enabled() && copy_q_ &&
            aila::q4e::moe_copy_via_copyq();
        static bool stagein_after_route_logged = false;
        if (stagein_after_route && !stagein_after_route_logged) {
            AILA_LOG_DEBUG("[Q4E StageInAfterRoute] enabled=1 count=1 copy_q_gate=1");
            stagein_after_route_logged = true;
        }
        if (stagein_hoisted) {
            complete_deferred_cpu_join();
            expert_executor_.StageResidentInput(buf_.x.data_as<bf16>(), count,
                mlp_hc_ev ? &*mlp_hc_ev : nullptr);
        }

        // 2.5. MoE Computation
        if (!fused_x_stagein && !stagein_after_route && !stagein_hoisted && count == 1 && expert_executor_.cpu_overlap_enabled()) {
            complete_deferred_cpu_join();
            expert_executor_.StageResidentInput(buf_.x.data_as<bf16>(), count,
                mlp_hc_ev ? &*mlp_hc_ev : nullptr);
        }
        dev_mark(kDevStageIn);
        dev_mark(kDevPreRouter);
        const auto t_moe_front = hsplit_begin();
        if (moe_front_fused) {
            aurex::moe_front_fused_bf16(
                ctx.aurex(), layer.router_w->data_as<bf16>(), layer.shared_expert_gate_w->data_as<bf16>(),
                buf_.x.data_as<bf16>(), buf_.router_scores.data_as<bf16>(), buf_.shared_gate_buf.data_as<bf16>(),
                fused_x_stagein ? expert_executor_.x_host_ptr() : nullptr,
                hidden_size_, cfg_.num_experts, count);
            if (!moeFrontFusedLogged_) {
                AILA_LOG_DEBUG("[Q4E MoE Front Fused] actual_enabled=1 hidden=%d experts=%d shared_gate=1 q8_input=0 launches_saved_per_layer=1",
                    hidden_size_, cfg_.num_experts);
                moeFrontFusedLogged_ = true;
            }
        } else {
            dense_rows(layer.router_gate, layer.router_w, buf_.x, buf_.router_scores,
                       cfg_.num_experts, hidden_size_);
        }
        hsplit_add(host_moe_front_ms, t_moe_front);
        if (verification_router_inputs_for_test_ && options.decode_verification && count == 2)
            ctx.queue().memcpy(verification_router_inputs_for_test_ + size_t(L) * 2 * hidden_size_,
                buf_.x.data(), size_t(2) * hidden_size_ * sizeof(bf16));
        if (verification_router_x_for_test_ && count <= verification_stage_rows_for_test_) {
            ctx.queue().memcpy(
                verification_router_x_for_test_ + size_t(L) * verification_stage_rows_for_test_ * hidden_size_,
                buf_.x.data(), size_t(count) * hidden_size_ * sizeof(bf16));
        }
        // Top-k writes straight into pinned host memory; the event wait is the only readback.
        const auto t_topk = hsplit_begin();
        std::chrono::steady_clock::time_point t_route_split{};
        if (s_profile && L == stage_layer_begin()) t_route_split = std::chrono::steady_clock::now();
        sycl::event actual_route_event =
            (!decodeHcReferenceForTest_ && !gpuNf4Q8ReferenceForTest_ &&
             cfg_.num_experts == 512 && top_k >= 1 && top_k <= 16)
            ? aurex::router_softmax_topk512_bf16(
                  ctx.aurex(), static_cast<const bf16*>(buf_.router_scores.data()),
                  router_host_ids_, router_host_weights_, count, top_k, true)
            : ((!decodeHcReferenceForTest_ && !gpuNf4Q8ReferenceForTest_ &&
                cfg_.num_experts == 256 && top_k >= 1 && top_k <= 16)
               ? aurex::router_softmax_topk256_bf16(
                     ctx.aurex(), static_cast<const bf16*>(buf_.router_scores.data()),
                     router_host_ids_, router_host_weights_, count, top_k, true)
               : ops::router_softmax_topk_device(
                     ctx, static_cast<const bf16*>(buf_.router_scores.data()), nullptr,
                     router_host_ids_, router_host_weights_,
                     count, cfg_.num_experts, top_k, true));
        if (s_profile && L == stage_layer_begin()) {
            const auto t_after_topk = std::chrono::steady_clock::now();
            AILA_LOG_DEBUG(
                "[Q4E RouteSplit] count=%d topk_submit_us=%.1f classify_submit_us=0 (no epoch)",
                count,
                std::chrono::duration<double, std::micro>(t_after_topk - t_route_split).count());
        }
        hsplit_add(host_topk_submit_ms, t_topk);
        dev_mark(kDevRouter);
        auto bind_actual_route = [&] {
            if (s_route_replay_count && count == 1 && L >= 0 && L < 64 &&
                adaptive_cache_.IsAllocated()) {
                int cold = 0, cold_prev = 0, overlap = 0;
                for (int k = 0; k < top_k; ++k) {
                    const int e = router_host_ids_[k];
                    const bool is_cold = adaptive_cache_.GetSlot(L, e) < 0;
                    bool in_prev = false;
                    if (s_route_prev_valid[L]) {
                        for (int j = 0; j < top_k; ++j) {
                            if (s_route_prev[L][j] == e) { in_prev = true; break; }
                        }
                    }
                    if (is_cold) ++cold;
                    if (in_prev) { ++overlap; if (is_cold) ++cold_prev; }
                }
                rr_slots += static_cast<uint64_t>(top_k);
                rr_cold += static_cast<uint64_t>(cold);
                rr_cold_prev += static_cast<uint64_t>(cold_prev);
                rr_overlap += static_cast<uint64_t>(overlap);
                for (int k = 0; k < top_k; ++k) s_route_prev[L][k] = router_host_ids_[k];
                s_route_prev_valid[L] = 1;
            }
        };
        auto wait_actual_route = [&] {
            const auto begin = prof_clock::now();
            if (L == stage_layer_begin() && adaptive_cache_.HasPendingSwaps()) {
                adaptive_cache_.CompletePendingSwaps();
            }
            actual_route_event.wait_and_throw();
            if (fused_x_stagein) {
                expert_executor_.MarkComputeQueueSyncedAfterRoute();
            }
            bind_actual_route();
            const auto end = prof_clock::now();
            prof_router_sync_ms += prof_ms(begin, end);
        };

        // Shared expert only depends on x: submit it before waiting on route_event so the GPU runs it
        // concurrently while the host fills missed routed experts and sets up dispatch.
        static const bool s_route_before_shared = aila::env::read_flag("AILA_Q4E_ROUTE_BEFORE_SHARED", false);
        const bool route_early_cold =
            s_route_before_shared && s_cpu_route_early && count == 1 && !is_prefill &&
            !options.decode_verification && !decodeHcReferenceForTest_ &&
            cfg_.num_experts_per_tok <= 16 && expert_executor_.cpu_overlap_enabled() &&
            adaptive_cache_.IsAllocated() && host_arena_.NumLayers() > 0;
        auto after_route = [&] {
            wait_actual_route();
            if (stagein_after_route)
                expert_executor_.StageResidentInput(buf_.x.data_as<bf16>(), count,
                    mlp_hc_ev ? &*mlp_hc_ev : nullptr);
            if (!(s_cpu_route_early && count == 1 && !is_prefill &&
                  !options.decode_verification && !decodeHcReferenceForTest_ &&
                  cfg_.num_experts_per_tok <= 16 && expert_executor_.cpu_overlap_enabled() &&
                  adaptive_cache_.IsAllocated() && host_arena_.NumLayers() > 0)) return;
            int miss_n = 0;
            std::array<int, 16> miss_ids{}, miss_ranks{};
            for (int k = 0; k < top_k; ++k) {
                const int e = router_host_ids_[k];
                if (adaptive_cache_.GetSlot(L, e) < 0) {
                    miss_ids[miss_n] = e;
                    miss_ranks[miss_n] = k;
                    ++miss_n;
                }
            }
            int cpu_n = 0;
            if (miss_n > 0)
                cpu_n = expert_executor_.StartArenaCold(host_arena_, L, miss_ids.data(),
                    miss_ranks.data(), miss_n, fused_x_stagein ? nullptr : buf_.x.data_as<bf16>());
            d1_stash_layer = L;
            d1_stash_cpu_count = cpu_n;
            for (int c = 0; c < cpu_n; ++c) {
                d1_stash_ids[c] = miss_ids[c];
                d1_stash_ranks[c] = miss_ranks[c];
            }
            d1_stash_valid = true;
        };
        if (route_early_cold) {
            complete_deferred_cpu_join();
            after_route();
        }

        const auto t_shared = hsplit_begin();
        if (!moe_front_fused)
            dense_rows(layer.shared_expert_gate, layer.shared_expert_gate_w, buf_.x, buf_.shared_gate_buf,
                       1, hidden_size_);
        if (count == 1 || ((verify_decode_kernels_ || verify_rows_alignment_) && count >= 2 && count <= 4)) {
            bool fused_ok = layer.shared_gate_up_proj.TryForwardSwiGLU(
                ctx, buf_.x, buf_.shared_inter_buf, cfg_.shared_expert_intermediate_size, count);
            if (!fused_ok) {
                layer.shared_gate_up_proj.ForwardDecodeRows(ctx, linear_scratch_, buf_.x, buf_.shared_gate_up_buf, count);
                ops::moe_silu_gate_up_mul_flat(ctx, static_cast<const bf16*>(buf_.shared_gate_up_buf.data()),
                                               static_cast<bf16*>(buf_.shared_inter_buf.data()), count, cfg_.shared_expert_intermediate_size);
            }
            layer.shared_down_proj.ForwardDecodeRows(ctx, linear_scratch_, buf_.shared_inter_buf, buf_.shared_out_buf, count);
        } else if (verify_rows_alignment_) {
            for (int r = 0; r < count; ++r) {
                auto x_row = Tensor::view(ctx, buf_.x.data_as<bf16>() + size_t(r) * hidden_size_, {1, hidden_size_});
                auto gu_row = Tensor::view(ctx, buf_.shared_gate_up_buf.data_as<bf16>() + size_t(r) * cfg_.shared_expert_intermediate_size,
                                           {1, cfg_.shared_expert_intermediate_size});
                auto si_row = Tensor::view(ctx, buf_.shared_inter_buf.data_as<bf16>() + size_t(r) * cfg_.shared_expert_intermediate_size,
                                           {1, cfg_.shared_expert_intermediate_size});
                auto so_row = Tensor::view(ctx, buf_.shared_out_buf.data_as<bf16>() + size_t(r) * hidden_size_, {1, hidden_size_});
                bool fused_ok = layer.shared_gate_up_proj.TryForwardSwiGLU(
                    ctx, x_row, si_row, cfg_.shared_expert_intermediate_size, 1);
                if (!fused_ok) {
                    layer.shared_gate_up_proj.ForwardDecodeRows(ctx, linear_scratch_, x_row, gu_row, 1);
                    ops::moe_silu_gate_up_mul_flat(ctx, static_cast<const bf16*>(gu_row.data()),
                                                   static_cast<bf16*>(si_row.data()), 1, cfg_.shared_expert_intermediate_size);
                }
                layer.shared_down_proj.ForwardDecodeRows(ctx, linear_scratch_, si_row, so_row, 1);
            }
        } else {
            project_prefill(layer.shared_gate_up_proj, buf_.x, buf_.shared_gate_up_buf);
            ops::moe_silu_gate_up_mul_flat(ctx, static_cast<const bf16*>(buf_.shared_gate_up_buf.data()),
                                           static_cast<bf16*>(buf_.shared_inter_buf.data()), count, cfg_.shared_expert_intermediate_size);
            project_prefill(layer.shared_down_proj, buf_.shared_inter_buf, buf_.shared_out_buf);
        }
        hsplit_add(host_shared_submit_ms, t_shared);
        dev_mark(kDevShared);

        if (!route_early_cold) {
            complete_deferred_cpu_join();
            after_route();
        }
        stage(kStageRouter);
        if (adaptive_cache_.IsAllocated()) {
            const uint64_t misses_before_moe = static_cast<uint64_t>(adaptive_cache_.Stats().cache_misses);
            if (count > 4) {
                RunAdaptivePrefill(ctx, L, s_fuse_shared, count);
            } else {
                RunResidentDecode(ctx, L, s_fuse_shared, count, options.decode_verification);
            }
            const uint64_t misses_after_moe = static_cast<uint64_t>(adaptive_cache_.Stats().cache_misses);
            if (misses_after_moe > misses_before_moe) {
                session.consecutive_no_miss_layers_ = 0;
            } else {
                session.consecutive_no_miss_layers_++;
            }
        } else {
            throw std::runtime_error("Qwen4Exp: adaptive expert cache is not allocated.");
        }
        stage(kStageExperts);
        dev_mark(kDevExperts);

        const auto t_shared_add = hsplit_begin();
        if (!s_fuse_shared) {
            add_shared_expert_to_y(ctx, buf_.y, buf_.shared_out_buf, buf_.shared_gate_buf,
                                   count, hidden_size_);
        }
        hsplit_add(host_shared_add_ms, t_shared_add);

        // 2.6. MLP Residual Add
        const auto t_hc_inject = hsplit_begin();
        if (decode_pending_mlp) {
            pending_mlp.Defer();
            // Per-layer observers and serial stage profiling require a complete
            // hidden stack here. Ordinary decode consumes it in the next norm.
            if (!s_dump_dir.empty() || s_stages) pending_mlp.Materialize();
        } else {
            ops::hc_inject_add(ctx, static_cast<bf16*>(buf_.hidden4.data()),
                               static_cast<const bf16*>(buf_.y.data()),
                               static_cast<const float*>(buf_.hc_inject_f32.data()),
                               count, hidden_size_, 4);
        }
        hsplit_add(host_hc_inject_ms, t_hc_inject);
        stage(kStageShared);
        dev_mark(kDevResid);

        if (!s_dump_dir.empty()) {
            std::string dump_path = s_dump_dir + "/layer_" + std::to_string(L) + ".bin";
            dump_hidden_row(ctx, dump_path, buf_.hidden4, count - 1, 4 * hidden_size_);
        }
    }

    if (s_route_replay_count && count > 1) s_route_prev_valid.fill(0);
    if (s_route_replay_count && count == 1 && rr_slots > 0) {
        AILA_LOG_INFO("[Q4E RouteReplay] pos=%d slots=%llu overlap=%llu cold=%llu cold_from_prev=%llu overlap_rate=%.3f cold_cover=%.3f",
            start_pos, (unsigned long long)rr_slots, (unsigned long long)rr_overlap,
            (unsigned long long)rr_cold, (unsigned long long)rr_cold_prev,
            rr_slots ? double(rr_overlap) / double(rr_slots) : 0.0,
            rr_cold ? double(rr_cold_prev) / double(rr_cold) : 0.0);
    }

    bool run_adaptive_swap_now = false;
    int adaptive_max_swaps = 4;
    const bool end_of_prefill = is_prefill && (options.need_logits || (options.prefill_remaining == 1 && options.next_prefill_count == 1)) && count > 4;
    if (adaptive_cache_.IsAllocated() && cold_epoch_enabled_) {
        static const int s_adaptive_swap_freq = aila::env::read_int_raw("AILA_Q4E_ADAPTIVE_SWAP_FREQ", 8);
        static const int s_max_swaps = aila::env::read_int_raw("AILA_Q4E_MAX_SWAPS", 4);
        static const int s_swap_min_pos = aila::env::read_int_raw("AILA_Q4E_ADAPTIVE_SWAP_MIN_POS", 48);
        adaptive_max_swaps = s_max_swaps;
        if (end_of_prefill) {
            run_adaptive_swap_now = true;
            adaptive_max_swaps = std::min(16, std::max(s_max_swaps, 16));
        } else if (!interior && (count == 1 || options.decode_verification) &&
                   s_adaptive_swap_freq > 0 && cached_len >= s_swap_min_pos) {
            if (count == 1) {
                if (cached_len % s_adaptive_swap_freq == 0) {
                    run_adaptive_swap_now = true;
                }
            } else {
                static int s_last_swap_bucket = -1;
                const int prev_bucket = start_pos / s_adaptive_swap_freq;
                const int curr_bucket = cached_len / s_adaptive_swap_freq;
                if (curr_bucket < s_last_swap_bucket) {
                    s_last_swap_bucket = -1;
                }
                if (curr_bucket > prev_bucket && curr_bucket != s_last_swap_bucket) {
                    s_last_swap_bucket = curr_bucket;
                    run_adaptive_swap_now = true;
                }
            }
        }
    }
    if ((run_adaptive_swap_now && !defer_adaptive_swap_to_caller_) || !options.need_logits || !s_dump_dir.empty()) {
        complete_deferred_cpu_join();
    }
    if (run_adaptive_swap_now) {
        if (defer_adaptive_swap_to_caller_) {
            pending_adaptive_swap_ = true;
            pending_adaptive_max_swaps_ = adaptive_max_swaps;
        } else {
            static const int s_max_per_layer = std::max(1, aila::env::read_int_raw("AILA_Q4E_MAX_SWAPS_PER_LAYER", 2));
            auto swap_plans = adaptive_cache_.PlanSwaps(s_max_per_layer, adaptive_max_swaps);
            if (!swap_plans.empty()) {
                sycl::queue& dma_q = copy_q_ ? *copy_q_ : ctx.queue();
                if (copy_q_) {
                    adaptive_cache_.BeginSwapsAsync(host_arena_, dma_q, swap_plans, direct_arena_stage_);
                    if (!s_dump_dir.empty()) adaptive_cache_.CompletePendingSwaps();
                } else {
                    adaptive_cache_.ExecuteSwapsAsync(host_arena_, dma_q, swap_plans, direct_arena_stage_);
                }
            }
            static const bool s_adaptive_swap_decay =
                aila::env::read_flag("AILA_Q4E_ADAPTIVE_SWAP_DECAY", true);
            if (s_adaptive_swap_decay) {
                adaptive_cache_.Decay(end_of_prefill ? 0.50f : 0.85f);
            }
        }
    }

    if (options.need_logits && stage_cfg_.is_last_stage()) {
        // 3. Final Hyper-Connection Mixer
        if (pending_mlp.pending)
            RunHyperConnectionCombined(ctx, mixer_, count, false, nullptr, nullptr, &pending_mlp);
        else
            RunHyperConnection(ctx, mixer_, count, false);

        if (!s_dump_dir.empty()) {
            std::string mixer_path = s_dump_dir + "/mixer.bin";
            dump_hidden_row(ctx, mixer_path, buf_.x, count - 1, hidden_size_);
        }

        // 4. LM Head (Compute for last token)
        if (lastTokenOnly) {
            const bf16* last_x = static_cast<const bf16*>(buf_.x.data()) + static_cast<size_t>(count - 1) * hidden_size_;
            Tensor x_last_view = Tensor::view(ctx, const_cast<bf16*>(last_x), {1, hidden_size_});
            (void)ForwardLmHead(ctx, x_last_view, buf_.logits, 1);
            lastTokenLogits_ = Tensor::view(ctx, buf_.logits.data(), {1, static_cast<int64_t>(cfg_.vocab_size)}, buf_.logits.dtype());
        } else {
            if (buf_.logits.shape(0) < count) {
                buf_.logits = Tensor::allocate(ctx, {count, cfg_.vocab_size}, aila::DType::bf16);
            }
            (void)ForwardLmHead(ctx, buf_.x, buf_.logits, count);
            lastTokenLogits_ = Tensor::view(ctx, buf_.logits.data(), {count, static_cast<int64_t>(cfg_.vocab_size)}, buf_.logits.dtype());
        }

        complete_deferred_cpu_join();
        stage(kStageHead);
        dev_mark(kDevHead);

        if (!s_dump_dir.empty()) {
            std::string logits_path = s_dump_dir + "/logits.bin";
            dump_hidden_row(ctx, logits_path, buf_.logits, 0, cfg_.vocab_size);
        }
    }
    complete_deferred_cpu_join();

    // No-logits forwards must also leave a materialized stack before snapshot,
    // state publication or return. This is a no-op after the final mixer.
    pending_mlp.Materialize();
    if (!options.decode_verification && !is_prefill && count > 1 && count <= 4) {
        CommitStreamedIndexerTail(ctx, session, start_pos, start_pos + count);
    }
    if (moe_compact_tile_ && count > 4) {
        int invalid=0;ctx.memcpy_d2h(&invalid,buf_.moe_compact_invalid.data(),sizeof(invalid));
        if(invalid)throw std::runtime_error("Compact MoE Q36 contribution is nonfinite or exceeds 2^20; window not committed");
    }
    if (interior) {
        const int position = start_pos + checkpoint_after;
        const int ratio = std::max(1, cfg_.indexer_compress_ratio);
        for (size_t i = 0; i < layers_.size(); ++i) {
            if (!owns_layer(static_cast<int>(i))) continue;
            if (!layers_[i].is_linear) {
                interior->layers[i].num_compressed_blocks =
                    std::min(session.layerCaches_[i].num_compressed_blocks, position / ratio);
            }
        }
        ctx.synchronize();
        interior->length = position;
    }
    if (options.snapshot_policy == SnapshotPolicy::ReusablePrefix) {
        static const bool s_skip_redundant_end_snapshot =
            aila::env::read_flag("AILA_Q4E_SKIP_REDUNDANT_END_SNAPSHOT", true);
        static const bool s_decode_stride_snapshot =
            aila::env::read_flag("AILA_Q4E_DECODE_STRIDE_SNAPSHOT", false);
        const bool is_unforced_decode_step =
            (count == 1 && !options.capture_snapshot && options.prefill_remaining < 0);
        if ((!is_unforced_decode_step || s_decode_stride_snapshot) &&
            !(s_skip_redundant_end_snapshot && interior != nullptr && count > 64 && !options.capture_snapshot)) {
            CaptureSnapshot(ctx, session, cached_len, count, options.capture_snapshot);
        }
    }
    session.currentLength_ = cached_len;
    if (options.prefill_remaining == 0 && !options.defer_decode_trim) TrimDecodeRuntimeBuffers(ctx);

    if (expert_histogram_enabled_ && count > 1) {
        for (int b = 0; b < 6; ++b) {
            const auto& bin = expert_histogram_[b];
            AILA_LOG_INFO("[Q4E ExpertHistogram] cumulative bucket=%d requests=%llu acts=%llu hits=%llu misses=%llu",
                b, static_cast<unsigned long long>(bin[0]), static_cast<unsigned long long>(bin[1]),
                static_cast<unsigned long long>(bin[2]), static_cast<unsigned long long>(bin[3]));
        }
        AILA_LOG_INFO("[Q4E GroupedXMX] cumulative tiles=%llu acts=%llu",
            static_cast<unsigned long long>(grouped_xmx_tiles_), static_cast<unsigned long long>(grouped_xmx_acts_));
    }
    if (dev_trace && !dev_marks.empty()) {
        dev_marks.back().ev.wait_and_throw();
        for (size_t i = 1; i < dev_marks.size(); ++i) {
            const auto t_prev = dev_marks[i - 1].ev.get_profiling_info<sycl::info::event_profiling::command_end>();
            const auto t_cur = dev_marks[i].ev.get_profiling_info<sycl::info::event_profiling::command_start>();
            if (t_cur > t_prev) dev_ms[dev_marks[i].bucket] += static_cast<double>(t_cur - t_prev) * 1e-6;
        }
    }
    if (s_work_summary) {
        const auto& a = adaptive_cache_.Stats();
        const auto& c = expert_executor_.stats();
        // These are coordinator/CPU intervals, never an additive GPU profile.
        // This summary itself adds no queue wait; the dev_events arm above is
        // the only gated synchronization.
        const double submitted_ms_now = prof_ms(prof_t0, prof_clock::now());
        const double stage_sum_ms = stage_ms[kStagePle] + stage_ms[kStageHc] + stage_ms[kStageLinearAttn] +
            stage_ms[kStageFullAttn] + stage_ms[kStageRouter] + stage_ms[kStageExperts] +
            stage_ms[kStageShared] + stage_ms[kStageHead];
        const double router_other_ms = std::max(0.0, stage_ms[kStageRouter] - prof_router_sync_ms -
            host_moe_front_ms - host_topk_submit_ms - host_shared_submit_ms);
        const double shared_other_ms = std::max(0.0, stage_ms[kStageShared] - host_shared_add_ms - host_hc_inject_ms);
        // HC submit split (AILA_Q4E_HC_SUBMIT_TIMING): steady_clock deltas
        // around the HC decode submit calls, windowed to this forward. All
        // zeros when the gate is off (the ops never read a clock then).
        const ops::HcSubmitTiming hc_submit = ops::HcSubmitTimingTakeWindow();
        auto hc_sub_us = [](const ops::HcSubmitTimingStage& s) {
            return static_cast<double>(s.total_ns) * 1e-3;
        };
        auto hc_sub_min_us = [](const ops::HcSubmitTimingStage& s) {
            return static_cast<double>(s.min_ns) * 1e-3;
        };
        auto hc_sub_max_us = [](const ops::HcSubmitTimingStage& s) {
            return static_cast<double>(s.max_ns) * 1e-3;
        };
        // Per-gap-bucket mean HC submit cost: the mean of the submits whose
        // preceding inter-submit gap fell into the bucket (0 with no samples).
        auto hc_gap_mean_us = [](const ops::HcGapBucket& b) {
            return b.count ? static_cast<double>(b.submit_total_ns) /
                                 static_cast<double>(b.count) * 1e-3
                           : 0.0;
        };
        // Staging DMA shape for this forward. `copies` is the number of H2D calls
        // the direct-arena path actually issued after collapsing runs of adjacent
        // arena slots, so staged/copies is the average experts per transfer.
        if (aila::env::read_flag("AILA_Q4E_PREFILL_EXPERT_TIMING", false)) {
            const uint64_t staged_now = a.cold_experts_staged - adaptive_stats0.cold_experts_staged;
            const uint64_t copies_now = a.staging_copies_merged - adaptive_stats0.staging_copies_merged;
            AILA_LOG_INFO("[Q4E StageShape] pos=%d count=%d staged=%llu copies=%llu "
                          "experts_per_copy=%.2f mb=%.1f banks=%d slots=%d",
                          start_pos, count, (unsigned long long)staged_now,
                          (unsigned long long)copies_now,
                          copies_now ? static_cast<double>(staged_now) /
                                           static_cast<double>(copies_now)
                                     : 0.0,
                          (a.cold_bytes_transferred - adaptive_stats0.cold_bytes_transferred) /
                              1048576.0,
                          adaptive_cache_.StagingBanks(),
                          adaptive_cache_.StagingSlotsPerBuffer());
        }
        // The HC submit/gap block leads the message: the line is truncated at
        // ~1025 chars, and hc_submit_down/up n/min/max must survive the cut.
        AILA_LOG_INFO("[Q4E AdaptiveWork] pos=%d count=%d ple_reused=%d "
            "hc_submit_norm_us=%.3f hc_submit_norm_n=%llu hc_submit_norm_min_us=%.3f hc_submit_norm_max_us=%.3f "
            "hc_submit_normfb_us=%.3f hc_submit_normfb_n=%llu hc_submit_normfb_min_us=%.3f hc_submit_normfb_max_us=%.3f "
            "hc_submit_down_us=%.3f hc_submit_down_n=%llu hc_submit_down_min_us=%.3f hc_submit_down_max_us=%.3f "
            "hc_submit_up_us=%.3f hc_submit_up_n=%llu hc_submit_up_min_us=%.3f hc_submit_up_max_us=%.3f "
            "hc_gap_b0_n=%llu hc_gap_b0_us=%.3f hc_gap_b1_n=%llu hc_gap_b1_us=%.3f "
            "hc_gap_b2_n=%llu hc_gap_b2_us=%.3f hc_gap_b3_n=%llu hc_gap_b3_us=%.3f hc_gap_max_us=%.3f "
            "submitted_ms=%.3f router_wait_ms=%.3f "
            "ple_host_ms=%.3f hc_host_ms=%.3f linear_host_ms=%.3f full_host_ms=%.3f "
            "experts_host_ms=%.3f head_host_ms=%.3f fill_ms=%.3f bank_wait_ms=%.3f swap_ms=%.3f "
            "cpu_compute_ms=%.3f cpu_join_ms=%.3f cpu_tasks=%llu hits=%llu misses=%llu staged=%llu h2d_mb=%.3f "
            "moe_front_ms=%.3f topk_submit_ms=%.3f shared_submit_ms=%.3f shared_add_ms=%.3f hc_inject_ms=%.3f "
            "router_other_ms=%.3f shared_other_ms=%.3f tail_ms=%.3f dev_events=%d "
            "misc_dev_ms=%.3f hc_dev_ms=%.3f linear_dev_ms=%.3f full_dev_ms=%.3f router_dev_ms=%.3f "
            "shared_dev_ms=%.3f experts_dev_ms=%.3f resid_dev_ms=%.3f head_dev_ms=%.3f "
            "inter_dev_ms=%.3f ple_dev_ms=%.3f stagein_dev_ms=%.3f prerouter_dev_ms=%.3f",
            start_pos,count,int(reuse_ple),
            hc_sub_us(hc_submit.norm_pending), (unsigned long long)hc_submit.norm_pending.count,
            hc_sub_min_us(hc_submit.norm_pending), hc_sub_max_us(hc_submit.norm_pending),
            hc_sub_us(hc_submit.norm_fallback), (unsigned long long)hc_submit.norm_fallback.count,
            hc_sub_min_us(hc_submit.norm_fallback), hc_sub_max_us(hc_submit.norm_fallback),
            hc_sub_us(hc_submit.down), (unsigned long long)hc_submit.down.count,
            hc_sub_min_us(hc_submit.down), hc_sub_max_us(hc_submit.down),
            hc_sub_us(hc_submit.up), (unsigned long long)hc_submit.up.count,
            hc_sub_min_us(hc_submit.up), hc_sub_max_us(hc_submit.up),
            (unsigned long long)hc_submit.gap_b0.count, hc_gap_mean_us(hc_submit.gap_b0),
            (unsigned long long)hc_submit.gap_b1.count, hc_gap_mean_us(hc_submit.gap_b1),
            (unsigned long long)hc_submit.gap_b2.count, hc_gap_mean_us(hc_submit.gap_b2),
            (unsigned long long)hc_submit.gap_b3.count, hc_gap_mean_us(hc_submit.gap_b3),
            static_cast<double>(hc_submit.gap_max_ns) * 1e-3,
            submitted_ms_now,prof_router_sync_ms,
            stage_ms[kStagePle],stage_ms[kStageHc],stage_ms[kStageLinearAttn],stage_ms[kStageFullAttn],
            stage_ms[kStageExperts],stage_ms[kStageHead],
            (a.staging_fill_ns-adaptive_stats0.staging_fill_ns)*1e-6,
            (a.staging_wait_ns-adaptive_stats0.staging_wait_ns)*1e-6,
            (a.swap_host_ns-adaptive_stats0.swap_host_ns)*1e-6,
            (c.cpu_compute_ns-cold_stats0.cpu_compute_ns)*1e-6,
            (c.cpu_join_wait_ns-cold_stats0.cpu_join_wait_ns)*1e-6,
            (unsigned long long)(c.cpu_tasks_completed-cold_stats0.cpu_tasks_completed),
            (unsigned long long)(a.cache_hits-adaptive_stats0.cache_hits),
            (unsigned long long)(a.cache_misses-adaptive_stats0.cache_misses),
            (unsigned long long)(a.cold_experts_staged-adaptive_stats0.cold_experts_staged),
            (a.cold_bytes_transferred-adaptive_stats0.cold_bytes_transferred)/1048576.0,
            host_moe_front_ms, host_topk_submit_ms, host_shared_submit_ms, host_shared_add_ms, host_hc_inject_ms,
            router_other_ms, shared_other_ms, submitted_ms_now - stage_sum_ms, int(dev_trace),
            dev_ms[kDevMisc], dev_ms[kDevHc], dev_ms[kDevLinear], dev_ms[kDevFull], dev_ms[kDevRouter],
            dev_ms[kDevShared], dev_ms[kDevExperts], dev_ms[kDevResid], dev_ms[kDevHead],
            dev_ms[kDevInter], dev_ms[kDevPle], dev_ms[kDevStageIn], dev_ms[kDevPreRouter]);
        // Dedicated HC submit/gap line, printed only with
        // AILA_Q4E_HC_SUBMIT_TIMING=1. It is short enough that none of its
        // fields can be cut by the logger's ~1025 char cap; the same values
        // also lead the [Q4E AdaptiveWork] line above.
        static const bool s_hc_submit_line =
            aila::env::read_int_raw("AILA_Q4E_HC_SUBMIT_TIMING", 0) != 0;
        if (s_hc_submit_line) {
            AILA_LOG_INFO("[Q4E HcSubmit] pos=%d count=%d hc_host_ms=%.3f "
                "hc_submit_norm_us=%.3f hc_submit_norm_n=%llu hc_submit_norm_min_us=%.3f hc_submit_norm_max_us=%.3f "
                "hc_submit_normfb_us=%.3f hc_submit_normfb_n=%llu hc_submit_normfb_min_us=%.3f hc_submit_normfb_max_us=%.3f "
                "hc_submit_down_us=%.3f hc_submit_down_n=%llu hc_submit_down_min_us=%.3f hc_submit_down_max_us=%.3f "
                "hc_submit_up_us=%.3f hc_submit_up_n=%llu hc_submit_up_min_us=%.3f hc_submit_up_max_us=%.3f "
                "hc_gap_b0_n=%llu hc_gap_b0_us=%.3f hc_gap_b1_n=%llu hc_gap_b1_us=%.3f "
                "hc_gap_b2_n=%llu hc_gap_b2_us=%.3f hc_gap_b3_n=%llu hc_gap_b3_us=%.3f hc_gap_max_us=%.3f",
                start_pos, count, stage_ms[kStageHc],
                hc_sub_us(hc_submit.norm_pending), (unsigned long long)hc_submit.norm_pending.count,
                hc_sub_min_us(hc_submit.norm_pending), hc_sub_max_us(hc_submit.norm_pending),
                hc_sub_us(hc_submit.norm_fallback), (unsigned long long)hc_submit.norm_fallback.count,
                hc_sub_min_us(hc_submit.norm_fallback), hc_sub_max_us(hc_submit.norm_fallback),
                hc_sub_us(hc_submit.down), (unsigned long long)hc_submit.down.count,
                hc_sub_min_us(hc_submit.down), hc_sub_max_us(hc_submit.down),
                hc_sub_us(hc_submit.up), (unsigned long long)hc_submit.up.count,
                hc_sub_min_us(hc_submit.up), hc_sub_max_us(hc_submit.up),
                (unsigned long long)hc_submit.gap_b0.count, hc_gap_mean_us(hc_submit.gap_b0),
                (unsigned long long)hc_submit.gap_b1.count, hc_gap_mean_us(hc_submit.gap_b1),
                (unsigned long long)hc_submit.gap_b2.count, hc_gap_mean_us(hc_submit.gap_b2),
                (unsigned long long)hc_submit.gap_b3.count, hc_gap_mean_us(hc_submit.gap_b3),
                static_cast<double>(hc_submit.gap_max_ns) * 1e-3);
        }
    }
    if (component_profile_active_for_test_) {
        const auto& p = component_profile_ms_for_test_;
        AILA_LOG_INFO("[Q4E Components] pos=%d count=%d linear_in=%.4f gdn=%.4f linear_out=%.4f router=%.4f shared_gate=%.4f ms serialized=1",
            start_pos,count,p[0],p[1],p[2],p[3],p[4]);
        component_profile_active_for_test_=false;
    }
    if (s_profile) {
        ctx.synchronize();
        const auto& as = adaptive_cache_.Stats();
        AILA_LOG_INFO("[Q4E Adaptive Profile] pos=%d count=%d total=%.2fms router_sync=%.2fms hits=%llu misses=%llu staged=%llu DMA=%.1fMB logits=%d",
                      start_pos, count, prof_ms(prof_t0, prof_clock::now()),
                      prof_router_sync_ms,
                      (unsigned long long)as.cache_hits,
                      (unsigned long long)as.cache_misses,
                      (unsigned long long)as.cold_experts_staged,
                      (as.warm_bytes_transferred + as.cold_bytes_transferred + as.swap_bytes_transferred) / (1024.0 * 1024.0),
                      options.need_logits ? 1 : 0);
        if (count > 1) {
            auto dstats = Bnb4BitLinear::get_prefill_dispatch_stats();
            AILA_LOG_INFO("[Q4E Prefill Dispatch] linear calls: fused_gemm=%llu on_demand=%llu sync_waits=%llu direct_io=%llu",
                          static_cast<unsigned long long>(dstats.fused_gemm),
                          static_cast<unsigned long long>(dstats.on_demand_dequant),
                          static_cast<unsigned long long>(dstats.sync_wait),
                          static_cast<unsigned long long>(dstats.direct_io));
        }
        if (s_stages) {
            AILA_LOG_INFO("[Q4E Stages] ple=%.2f hc=%.2f linear_attn=%.2f full_attn=%.2f router=%.2f "
                          "experts=%.2f (acquire=%.2f) shared=%.2f head=%.2f ms",
                          stage_ms[kStagePle], stage_ms[kStageHc], stage_ms[kStageLinearAttn],
                          stage_ms[kStageFullAttn], stage_ms[kStageRouter], stage_ms[kStageExperts],
                          prof_acquire_ms, stage_ms[kStageShared], stage_ms[kStageHead]);
        }
    }
    static const bool s_log_dispatch = aila::env::read_flag("AILA_Q4E_LOG_DISPATCH", false);
    if (s_log_dispatch && count > 1) {
        const auto prefill_stats_t1 = Bnb4BitLinear::get_prefill_dispatch_stats();
        const uint64_t d_fused = prefill_stats_t1.fused_gemm - prefill_stats_t0.fused_gemm;
        const uint64_t d_dequant = prefill_stats_t1.on_demand_dequant - prefill_stats_t0.on_demand_dequant;
        const uint64_t d_sync = prefill_stats_t1.sync_wait - prefill_stats_t0.sync_wait;
        AILA_LOG_INFO("[Q4E Prefill] dispatch delta: fused_gemm=+%llu, on_demand_dequant=+%llu, sync_wait=+%llu",
                      static_cast<unsigned long long>(d_fused),
                      static_cast<unsigned long long>(d_dequant),
                      static_cast<unsigned long long>(d_sync));
    }
    // Pipeline Parallelism Head relay: transfer materialized hidden4 [count, 4*H] across follower stages
    if (run_pp_relay && is_pipeline_head()) {
        if (session.peer_sessions_.size() != pp_peers_.size()) {
            throw std::runtime_error("Qwen4Exp PP: peer session count mismatch");
        }
        Context* cur_ctx = &ctx;
        void* cur_hidden4 = buf_.hidden4.data();
        const size_t h4_bytes = StageHidden4Bytes(count);

        for (size_t p = 0; p < pp_peers_.size(); ++p) {
            auto& peer = pp_peers_[p];
            auto& peer_sess = *session.peer_sessions_[p];
            peer.backend->EnsureStageHidden4Capacity(*peer.ctx, count);

            aila::multigpu::TransferMeta meta{};
            meta.rows = count;
            meta.start_pos = start_pos;
            meta.hidden_bytes = h4_bytes;
            meta.sequence_id = static_cast<uint64_t>(start_pos);

            pp_transport_->Send(static_cast<int>(p), 0u, *cur_ctx,
                                cur_hidden4, h4_bytes, nullptr, 0, meta);
            (void)pp_transport_->Recv(static_cast<int>(p), 0u, *peer.ctx,
                                      peer.backend->StageHidden4Data(), h4_bytes, nullptr, 0);

            ForwardOptions peer_opts = options;
            peer_opts.host_token_ids = nullptr;
            peer_opts.next_prefill_tokens = nullptr;
            peer_opts.next_prefill_count = 0;
            peer_opts.need_logits = options.need_logits && peer.backend->pipeline_stage_config().is_last_stage();

            (void)peer.backend->ForwardFollowerStage(*peer.ctx, peer_sess, count, lastTokenOnly, peer_opts);
            cur_ctx = peer.ctx.get();
            cur_hidden4 = peer.backend->StageHidden4Data();
        }

        if (options.need_logits) {
            auto& tail = pp_peers_.back();
            const int logit_rows = lastTokenOnly ? 1 : count;
            if (options.keep_logits_on_tail_stage) {
                lastTokenLogits_ = Tensor::view(
                    *tail.ctx, tail.backend->lastTokenLogits_.data(),
                    {logit_rows, static_cast<int64_t>(cfg_.vocab_size)},
                    tail.backend->lastTokenLogits_.dtype());
            } else {
                if (!buf_.logits.valid() || buf_.logits.shape(0) < logit_rows) {
                    buf_.logits = Tensor::allocate(ctx, {logit_rows, cfg_.vocab_size}, aila::DType::bf16);
                }
                const size_t logit_bytes = static_cast<size_t>(logit_rows) * static_cast<size_t>(cfg_.vocab_size) * sizeof(bf16);
                pp_transport_->CopyDeviceToDevice(
                    *tail.ctx, tail.backend->lastTokenLogits_.data(),
                    ctx, buf_.logits.data(), logit_bytes);
                lastTokenLogits_ = Tensor::view(
                    ctx, buf_.logits.data(),
                    {logit_rows, static_cast<int64_t>(cfg_.vocab_size)}, buf_.logits.dtype());
            }
        }
    }
    return options.need_logits ? lastTokenLogits_ : unusedLogits_;
}

Tensor& Qwen4ExpBnb4Backend::ForwardPrefillPipelined(
    Context& ctx, Session& session,
    const int* tokenIdsDevice, int count,
    const ForwardOptions& options, int micro_chunk) {
    if (session.peer_sessions_.size() != pp_peers_.size()) {
        throw std::runtime_error("Qwen4Exp PP: peer session count mismatch");
    }
    const int num_chunks = (count + micro_chunk - 1) / micro_chunk;
    const int base_start_pos = session.currentLength_;
    ensure_runtime_buffers(ctx, micro_chunk);
    for (size_t p = 0; p < pp_peers_.size(); ++p) {
        pp_peers_[p].backend->EnsureStageHidden4Capacity(*pp_peers_[p].ctx, micro_chunk);
    }

    pp_transport_->ResetAbort();
    const bool pp_prof = aila::env::read_flag("AILA_PP_PROFILE", false);
    const auto pp_t0 = std::chrono::steady_clock::now();
    auto pp_ms = [&]() -> double {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - pp_t0).count();
    };

    auto make_chunk_opts = [&](int chunk_idx, int offset, int chunk_len, bool is_head, bool is_last) {
        ForwardOptions co = options;
        const bool is_final_chunk = (chunk_idx == num_chunks - 1);
        const int tail_after_chunk = count - (offset + chunk_len);
        co.host_token_ids = (is_head && options.host_token_ids) ? (options.host_token_ids + offset) : nullptr;
        co.next_prefill_tokens = (is_head && is_final_chunk) ? options.next_prefill_tokens : nullptr;
        co.next_prefill_count = (is_head && is_final_chunk) ? options.next_prefill_count : 0;
        co.need_logits = is_final_chunk && options.need_logits;
        co.prefill_remaining = (options.prefill_remaining >= 0)
            ? (options.prefill_remaining + tail_after_chunk)
            : (is_final_chunk ? options.prefill_remaining : tail_after_chunk);
        co.defer_decode_trim = is_final_chunk ? options.defer_decode_trim : true;
        co.snapshot_policy = is_final_chunk ? options.snapshot_policy : SnapshotPolicy::None;
        co.checkpoint_after = 0;
        co.capture_snapshot = false;
        return co;
    };

    auto slice_dflash2_capture = [&](const DFlash2CaptureHook& base, int offset, int chunk_len) -> DFlash2CaptureHook {
        DFlash2CaptureHook out{};
        if (!base.aux_hidden_concat_dev || !base.capture_layer_indices || base.capture_layer_indices->empty()) {
            return out;
        }
        const int total_cap_off = std::max(0, base.aux_row_offset);
        const int cap_abs_begin = std::max(offset, total_cap_off);
        const int chunk_end = offset + chunk_len;
        if (cap_abs_begin >= chunk_end) {
            return out;
        }
        const int dst_row_base = cap_abs_begin - total_cap_off;
        if (dst_row_base >= base.aux_max_rows) {
            return out;
        }
        const size_t row_stride = base.capture_layer_indices->size() * static_cast<size_t>(hidden_size_);
        out.capture_layer_indices = base.capture_layer_indices;
        out.aux_hidden_concat_dev = base.aux_hidden_concat_dev + static_cast<size_t>(dst_row_base) * row_stride;
        out.aux_max_rows = base.aux_max_rows - dst_row_base;
        out.aux_row_offset = cap_abs_begin - offset;
        return out;
    };

    const DFlash2CaptureHook head_saved_df2 = dflash2_capture_;
    std::vector<DFlash2CaptureHook> peer_saved_df2(pp_peers_.size());
    for (size_t p = 0; p < pp_peers_.size(); ++p) {
        peer_saved_df2[p] = pp_peers_[p].backend->dflash2_capture_;
    }
    struct RestoreDf2Guard {
        Qwen4ExpBnb4Backend* head;
        DFlash2CaptureHook head_cap;
        std::vector<DFlash2CaptureHook>* peer_caps;
        ~RestoreDf2Guard() {
            head->dflash2_capture_ = head_cap;
            for (size_t p = 0; p < head->pp_peers_.size() && p < peer_caps->size(); ++p) {
                head->pp_peers_[p].backend->dflash2_capture_ = (*peer_caps)[p];
            }
        }
    } restore_df2_guard{this, head_saved_df2, &peer_saved_df2};

    // Launch concurrent follower stage workers (double-buffered across slots 0 and 1).
    for (size_t p = 0; p < pp_peers_.size(); ++p) {
        auto& peer = pp_peers_[p];
        auto* peer_sess = session.peer_sessions_[p].get();
        const bool is_last = peer.backend->pipeline_stage_config().is_last_stage();
        const DFlash2CaptureHook saved_p_df2 = peer_saved_df2[p];
        peer.worker->Submit([&, p, peer_sess, is_last, saved_p_df2]() {
            auto& st = pp_peers_[p];
            try {
                for (int c = 0; c < num_chunks; ++c) {
                    const int offset = c * micro_chunk;
                    const int chunk_len = std::min(micro_chunk, count - offset);
                    const uint32_t slot = static_cast<uint32_t>(c & 1);
                    const size_t h4_bytes = StageHidden4Bytes(chunk_len);
                    const double tr0 = pp_prof ? pp_ms() : 0.0;
                    const auto meta = pp_transport_->Recv(
                        static_cast<int>(p), slot, *st.ctx,
                        st.backend->StageHidden4Data(), h4_bytes, nullptr, 0);
                    const double tf0 = pp_prof ? pp_ms() : 0.0;
                    ForwardOptions popts = make_chunk_opts(c, offset, chunk_len, false, is_last);
                    st.backend->dflash2_capture_ = slice_dflash2_capture(saved_p_df2, offset, chunk_len);
                    (void)st.backend->ForwardFollowerStage(*st.ctx, *peer_sess, chunk_len, true, popts);
                    if (pp_prof) {
                        st.ctx->synchronize();
                        const double tf1 = pp_ms();
                        AILA_LOG_INFO("[PP-Prof] Stage%zu chunk=%d/%d len=%d recv=[%.1f->%.1f]ms fwd=[%.1f->%.1f]ms (dur=%.1fms)",
                                      p + 1, c, num_chunks, chunk_len, tr0, tf0, tf0, tf1, tf1 - tf0);
                    }
                    if (p + 1 < pp_peers_.size()) {
                        pp_transport_->Send(
                            static_cast<int>(p + 1), slot, *st.ctx,
                            st.backend->StageHidden4Data(), h4_bytes, nullptr, 0, meta);
                    } else if (pp_tail_hidden4_hook_) {
                        pp_tail_hidden4_hook_(offset, chunk_len, c == num_chunks - 1);
                    }
                }
            } catch (...) {
                pp_transport_->Abort("ForwardPrefillPipelined error");
                throw;
            }
        });
    }

    // Run Stage 0 micro-chunks on caller thread, overlapping Stage 0(c+1) with Stage 1(c).
    std::exception_ptr first_error;
    try {
        for (int c = 0; c < num_chunks; ++c) {
            const int offset = c * micro_chunk;
            const int chunk_len = std::min(micro_chunk, count - offset);
            const uint32_t slot = static_cast<uint32_t>(c & 1);
            const size_t h4_bytes = StageHidden4Bytes(chunk_len);
            const double ts0 = pp_prof ? pp_ms() : 0.0;
            ForwardOptions c0_opts = make_chunk_opts(c, offset, chunk_len, true, false);
            const int* dev_ids_c = tokenIdsDevice ? (tokenIdsDevice + offset) : nullptr;
            dflash2_capture_ = slice_dflash2_capture(head_saved_df2, offset, chunk_len);
            (void)ForwardImpl(ctx, session, dev_ids_c, chunk_len, true, c0_opts, /*run_pp_relay=*/false);
            const double tsend0 = pp_prof ? pp_ms() : 0.0;

            aila::multigpu::TransferMeta meta{};
            meta.rows = chunk_len;
            meta.start_pos = base_start_pos + offset;
            meta.hidden_bytes = h4_bytes;
            meta.sequence_id = static_cast<uint64_t>(base_start_pos + offset);
            pp_transport_->Send(0, slot, ctx, buf_.hidden4.data(), h4_bytes, nullptr, 0, meta);
            if (pp_prof) {
                const double tsend1 = pp_ms();
                AILA_LOG_INFO("[PP-Prof] Stage0 chunk=%d/%d len=%d fwd_submit=[%.1f->%.1f]ms send_sync=[%.1f->%.1f]ms (total=%.1fms)",
                              c, num_chunks, chunk_len, ts0, tsend0, tsend0, tsend1, tsend1 - ts0);
            }
        }
    } catch (...) {
        first_error = std::current_exception();
        pp_transport_->Abort("ForwardPrefillPipelined error");
    }

    for (auto& peer : pp_peers_) {
        std::exception_ptr perr = peer.worker->Wait();
        if (!first_error && perr) first_error = perr;
    }
    if (first_error) {
        pp_transport_->ResetAbort();
        std::rethrow_exception(first_error);
    }

    if (options.need_logits) {
        auto& tail = pp_peers_.back();
        if (options.keep_logits_on_tail_stage) {
            lastTokenLogits_ = Tensor::view(
                *tail.ctx, tail.backend->lastTokenLogits_.data(),
                {1, static_cast<int64_t>(cfg_.vocab_size)},
                tail.backend->lastTokenLogits_.dtype());
        } else {
            if (!buf_.logits.valid() || buf_.logits.shape(0) < 1) {
                buf_.logits = Tensor::allocate(ctx, {1, cfg_.vocab_size}, aila::DType::bf16);
            }
            const size_t logit_bytes = static_cast<size_t>(cfg_.vocab_size) * sizeof(bf16);
            pp_transport_->CopyDeviceToDevice(
                *tail.ctx, tail.backend->lastTokenLogits_.data(),
                ctx, buf_.logits.data(), logit_bytes);
            lastTokenLogits_ = Tensor::view(
                ctx, buf_.logits.data(),
                {1, static_cast<int64_t>(cfg_.vocab_size)}, buf_.logits.dtype());
        }
    }
    return options.need_logits ? lastTokenLogits_ : unusedLogits_;
}

Tensor& Qwen4ExpBnb4Backend::ForwardFollowerStage(
    Context& ctx, Session& session, int count, bool lastTokenOnly,
    const ForwardOptions& options) {
    return ForwardImpl(ctx, session, nullptr, count, lastTokenOnly, options, /*run_pp_relay=*/false);
}

Tensor& Qwen4ExpBnb4Backend::Forward(
    Context& ctx, Session& session, const int* tokenIdsDevice, int count,
    const ForwardOptions& options) {
    return ForwardImpl(ctx, session, tokenIdsDevice, count, true, options);
}

Tensor& Qwen4ExpBnb4Backend::ForwardLegacyLogits(
    Context& ctx, Session& session, const int* tokenIdsDevice, int count) {
    return ForwardImpl(ctx, session, tokenIdsDevice, count, false, {});
}

Tensor& Qwen4ExpBnb4Backend::forward(
    Context& ctx, const int* token_ids_device, int seq_len) {
    return Forward(ctx, DefaultSession(ctx), token_ids_device, seq_len);
}

Tensor& Qwen4ExpBnb4Backend::forward(
    Context& ctx, const int* token_ids_device, int seq_len, const ForwardOptions& options) {
    return Forward(ctx, DefaultSession(ctx), token_ids_device, seq_len, options);
}
