#include "MuseGlimmerVisionEncoder.hpp"

#include "base/EnvUtils.hpp"
#include "base/Profiling.hpp"
#include "vision/ImageDecode.hpp"
#include "simdjson.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#if defined(_WIN32)
#include <windows.h>
#endif

namespace aila {
namespace vision {

namespace {

void set_error(std::string* err, const std::string& msg) {
    if (err) *err = msg;
}

std::string read_text_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in.is_open()) return "";
    return std::string((std::istreambuf_iterator<char>(in)),
                       std::istreambuf_iterator<char>());
}

// ---------------------------------------------------------------------------
// Device kernels (plain SYCL parallel_for; ESIMD kernels live in Aurex)
// ---------------------------------------------------------------------------

// Exact (erf) GELU, matching ACT2FN["gelu"] used by the vision MLP and adapter.
void gelu_exact_inplace(Context& ctx, Tensor& x, int n) {
    if (n <= 0) return;
    bf16* ptr = x.data_as<bf16>();
    ctx.queue().parallel_for(sycl::range<1>(static_cast<size_t>(n)), [=](sycl::id<1> id) {
        const float v = static_cast<float>(ptr[id[0]]);
        const float g = 0.5f * v * (1.0f + sycl::erf(v * 0.7071067811865475f));
        ptr[id[0]] = bf16(g);
    });
}

// Axial 2D RoPE applied to a [rows, heads * head_dim] tensor in place.
// The first half of each head holds [w-axis freqs (n_freq), h-axis freqs (n_freq)] and the
// second half repeats it; rotate_half pairs dim j with dim j + head_dim / 2.
void axial_rope_inplace(Context& ctx,
                        Tensor& x,
                        int rows,
                        int heads,
                        int head_dim,
                        const int* pos_w_device,
                        const int* pos_h_device,
                        float theta) {
    if (rows <= 0 || heads <= 0 || head_dim <= 0) return;
    const int half = head_dim / 2;
    const int n_freq = head_dim / 4;
    const float inv_log_theta = -std::log(theta);
    bf16* ptr = x.data_as<bf16>();
    const int hidden = heads * head_dim;
    ctx.queue().parallel_for(
        sycl::range<1>(static_cast<size_t>(rows) * static_cast<size_t>(heads)),
        [=](sycl::id<1> id) {
            const int row = static_cast<int>(id[0] / static_cast<size_t>(heads));
            const int head = static_cast<int>(id[0] % static_cast<size_t>(heads));
            bf16* base = ptr + static_cast<size_t>(row) * hidden + static_cast<size_t>(head) * head_dim;
            const float pw = static_cast<float>(pos_w_device[row]);
            const float ph = static_cast<float>(pos_h_device[row]);
            for (int j = 0; j < half; ++j) {
                const int freq_idx = j % n_freq;
                const float pos = (j < n_freq) ? pw : ph;
                // inv_freq = theta ^ (-2 * freq_idx / (head_dim / 2))
                const float exponent = inv_log_theta * static_cast<float>(2 * freq_idx) /
                                       static_cast<float>(head_dim / 2);
                const float angle = pos * sycl::exp(exponent);
                const float c = sycl::cos(angle);
                const float s = sycl::sin(angle);
                const float x0 = static_cast<float>(base[j]);
                const float x1 = static_cast<float>(base[j + half]);
                base[j] = bf16(x0 * c - x1 * s);
                base[j + half] = bf16(x1 * c + x0 * s);
            }
        });
}

// Non-causal multi-head attention over per-token segments (window or full image).
// One 16-lane subgroup per (token, head); online softmax (running max/sum) tiles over
// keys in registers, so work is O(L * head_dim) per (token, head) and no [L, L] score
// matrix is ever materialized. Deterministic: fixed tile order and subgroup reductions.
template <int HeadDim>
struct SegmentAttentionKernel {
    static constexpr int kLanes = 16;
    static constexpr int kWG = 128;
    static constexpr int kSGPerWG = kWG / kLanes;
    static constexpr int kPerLane = (HeadDim + kLanes - 1) / kLanes;
    static constexpr int kTile = 16;
    // Finite sentinel instead of -inf: fast-math flags make INFINITY UB on device.
    static constexpr float kNegMax = 3.402823466e38f;

    const bf16* q;
    const bf16* k;
    const bf16* v;
    bf16* out;
    int rows;
    int heads;
    int hidden;
    const int* seg_start;
    const int* seg_end;
    float scale;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int qh = static_cast<int>(it.get_group(0)) * kSGPerWG +
                       static_cast<int>(sg.get_group_linear_id());
        if (qh >= rows * heads) return;
        const int row = qh / heads;
        const int head = qh % heads;
        const int begin = seg_start[row];
        const int end = seg_end[row];
        bf16* o_row = out + static_cast<size_t>(row) * hidden + static_cast<size_t>(head) * HeadDim;
        if (end <= begin) {
#pragma unroll
            for (int i = 0; i < kPerLane; ++i) {
                const int d = lane + i * kLanes;
                if (d < HeadDim) o_row[d] = bf16(0.0f);
            }
            return;
        }
        const bf16* q_row = q + static_cast<size_t>(row) * hidden + static_cast<size_t>(head) * HeadDim;
        float q_reg[kPerLane];
        float acc[kPerLane];
#pragma unroll
        for (int i = 0; i < kPerLane; ++i) {
            const int d = lane + i * kLanes;
            q_reg[i] = (d < HeadDim) ? static_cast<float>(q_row[d]) : 0.0f;
            acc[i] = 0.0f;
        }
        float m = -kNegMax;
        float l = 0.0f;
        for (int kb = begin; kb < end; kb += kTile) {
            const int kend = sycl::min(kb + kTile, end);
            float scores[kTile];
            float tile_max = -kNegMax;
#pragma unroll
            for (int u = 0; u < kTile; ++u) {
                const int kp = kb + u;
                if (kp < kend) {
                    const bf16* k_row =
                        k + static_cast<size_t>(kp) * hidden + static_cast<size_t>(head) * HeadDim;
                    float partial = 0.0f;
#pragma unroll
                    for (int i = 0; i < kPerLane; ++i) {
                        const int d = lane + i * kLanes;
                        if (d < HeadDim) {
                            partial = sycl::fma(q_reg[i], static_cast<float>(k_row[d]), partial);
                        }
                    }
                    const float dot =
                        sycl::reduce_over_group(sg, partial, sycl::plus<float>{}) * scale;
                    scores[u] = dot;
                    tile_max = sycl::fmax(tile_max, dot);
                } else {
                    scores[u] = -kNegMax;
                }
            }
            const float m_new = sycl::fmax(m, tile_max);
            const float alpha =
                (m > -kNegMax) ? sycl::exp(m - m_new) : 0.0f;
            l *= alpha;
#pragma unroll
            for (int i = 0; i < kPerLane; ++i) acc[i] *= alpha;
#pragma unroll
            for (int u = 0; u < kTile; ++u) {
                const int kp = kb + u;
                if (kp < kend) {
                    const float p = sycl::exp(scores[u] - m_new);
                    l += p;
                    const bf16* v_row =
                        v + static_cast<size_t>(kp) * hidden + static_cast<size_t>(head) * HeadDim;
#pragma unroll
                    for (int i = 0; i < kPerLane; ++i) {
                        const int d = lane + i * kLanes;
                        if (d < HeadDim) {
                            acc[i] = sycl::fma(p, static_cast<float>(v_row[d]), acc[i]);
                        }
                    }
                }
            }
            m = m_new;
        }
        const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
#pragma unroll
        for (int i = 0; i < kPerLane; ++i) {
            const int d = lane + i * kLanes;
            if (d < HeadDim) o_row[d] = bf16(acc[i] * inv_l);
        }
    }
};

// Runtime head_dim fallback (supports head_dim <= 256; dispatch specializes common sizes).
struct SegmentAttentionGenericKernel {
    static constexpr int kLanes = 16;
    static constexpr int kWG = 128;
    static constexpr int kSGPerWG = kWG / kLanes;
    static constexpr int kTile = 32;
    static constexpr int kMaxPerLane = 16;
    static constexpr float kNegMax = 3.402823466e38f;

    const bf16* q;
    const bf16* k;
    const bf16* v;
    bf16* out;
    int rows;
    int heads;
    int head_dim;
    int hidden;
    const int* seg_start;
    const int* seg_end;
    float scale;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int qh = static_cast<int>(it.get_group(0)) * kSGPerWG +
                       static_cast<int>(sg.get_group_linear_id());
        if (qh >= rows * heads) return;
        const int row = qh / heads;
        const int head = qh % heads;
        const int begin = seg_start[row];
        const int end = seg_end[row];
        bf16* o_row = out + static_cast<size_t>(row) * hidden + static_cast<size_t>(head) * head_dim;
        const int per_lane = (head_dim + kLanes - 1) / kLanes;
        if (end <= begin) {
            for (int d = lane; d < head_dim; d += kLanes) o_row[d] = bf16(0.0f);
            return;
        }
        const bf16* q_row = q + static_cast<size_t>(row) * hidden + static_cast<size_t>(head) * head_dim;
        float q_reg[kMaxPerLane];
        float acc[kMaxPerLane];
        for (int i = 0; i < per_lane; ++i) {
            const int d = lane + i * kLanes;
            q_reg[i] = (d < head_dim) ? static_cast<float>(q_row[d]) : 0.0f;
            acc[i] = 0.0f;
        }
        float m = -kNegMax;
        float l = 0.0f;
        for (int kb = begin; kb < end; kb += kTile) {
            const int kend = sycl::min(kb + kTile, end);
            float scores[kTile];
            float tile_max = -kNegMax;
            for (int u = 0; u < kTile; ++u) {
                const int kp = kb + u;
                if (kp < kend) {
                    const bf16* k_row =
                        k + static_cast<size_t>(kp) * hidden + static_cast<size_t>(head) * head_dim;
                    float partial = 0.0f;
                    for (int i = 0; i < per_lane; ++i) {
                        const int d = lane + i * kLanes;
                        if (d < head_dim) {
                            partial = sycl::fma(q_reg[i], static_cast<float>(k_row[d]), partial);
                        }
                    }
                    const float dot =
                        sycl::reduce_over_group(sg, partial, sycl::plus<float>{}) * scale;
                    scores[u] = dot;
                    tile_max = sycl::fmax(tile_max, dot);
                } else {
                    scores[u] = -kNegMax;
                }
            }
            const float m_new = sycl::fmax(m, tile_max);
            const float alpha =
                (m > -kNegMax) ? sycl::exp(m - m_new) : 0.0f;
            l *= alpha;
            for (int i = 0; i < per_lane; ++i) acc[i] *= alpha;
            for (int u = 0; u < kTile; ++u) {
                const int kp = kb + u;
                if (kp < kend) {
                    const float p = sycl::exp(scores[u] - m_new);
                    l += p;
                    const bf16* v_row =
                        v + static_cast<size_t>(kp) * hidden + static_cast<size_t>(head) * head_dim;
                    for (int i = 0; i < per_lane; ++i) {
                        const int d = lane + i * kLanes;
                        if (d < head_dim) {
                            acc[i] = sycl::fma(p, static_cast<float>(v_row[d]), acc[i]);
                        }
                    }
                }
            }
            m = m_new;
        }
        const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        for (int d = lane; d < head_dim; d += kLanes) o_row[d] = bf16(acc[(d - lane) / kLanes] * inv_l);
    }
};

template <int HeadDim>
void launch_segment_attention(Context& ctx,
                              const bf16* q,
                              const bf16* k,
                              const bf16* v,
                              bf16* out,
                              int rows,
                              int heads,
                              int hidden,
                              const int* seg_start,
                              const int* seg_end,
                              float scale) {
    using K = SegmentAttentionKernel<HeadDim>;
    const size_t total_qh = static_cast<size_t>(rows) * static_cast<size_t>(heads);
    const size_t groups = (total_qh + K::kSGPerWG - 1) / K::kSGPerWG;
    ctx.queue().parallel_for(
        sycl::nd_range<1>(groups * K::kWG, K::kWG),
        K{q, k, v, out, rows, heads, hidden, seg_start, seg_end, scale});
}

void segment_attention(Context& ctx,
                       Tensor& q,
                       Tensor& k,
                       Tensor& v,
                       Tensor& out,
                       int rows,
                       int heads,
                       int head_dim,
                       const int* seg_start_device,
                       const int* seg_end_device,
                       float scale) {
    if (rows <= 0 || heads <= 0 || head_dim <= 0) return;
    const bf16* q_ptr = q.data_as<bf16>();
    const bf16* k_ptr = k.data_as<bf16>();
    const bf16* v_ptr = v.data_as<bf16>();
    bf16* o_ptr = out.data_as<bf16>();
    const int hidden = heads * head_dim;
    auto dispatch = [&](auto tag) {
        launch_segment_attention<decltype(tag)::value>(ctx, q_ptr, k_ptr, v_ptr, o_ptr, rows, heads,
                                                       hidden, seg_start_device, seg_end_device,
                                                       scale);
    };
    switch (head_dim) {
        case 16: dispatch(std::integral_constant<int, 16>{}); break;
        case 32: dispatch(std::integral_constant<int, 32>{}); break;
        case 64: dispatch(std::integral_constant<int, 64>{}); break;
        case 96: dispatch(std::integral_constant<int, 96>{}); break;
        case 128: dispatch(std::integral_constant<int, 128>{}); break;
        case 256: dispatch(std::integral_constant<int, 256>{}); break;
        default: {
            using K = SegmentAttentionGenericKernel;
            const size_t total_qh = static_cast<size_t>(rows) * static_cast<size_t>(heads);
            const size_t groups = (total_qh + K::kSGPerWG - 1) / K::kSGPerWG;
            ctx.queue().parallel_for(
                sycl::nd_range<1>(groups * K::kWG, K::kWG),
                K{q_ptr, k_ptr, v_ptr, o_ptr, rows, heads, head_dim, hidden,
                  seg_start_device, seg_end_device, scale});
            break;
        }
    }
}

void gather_rows(Context& ctx,
                 Tensor& src,
                 Tensor& dst,
                 const int* index_device,
                 int rows,
                 int cols) {
    if (rows <= 0 || cols <= 0) return;
    const bf16* s_ptr = src.data_as<bf16>();
    bf16* d_ptr = dst.data_as<bf16>();
    ctx.queue().parallel_for(sycl::range<2>(rows, cols), [=](sycl::id<2> id) {
        const int r = static_cast<int>(id[0]);
        const int c = static_cast<int>(id[1]);
        d_ptr[static_cast<size_t>(r) * cols + c] =
            s_ptr[static_cast<size_t>(index_device[r]) * cols + c];
    });
}

// Pixel shuffle: out[e, d * merge^2 + k] = src[perm[e * merge^2 + k], d].
void merge_pixel_shuffle(Context& ctx,
                         Tensor& src,
                         Tensor& dst,
                         const int* perm_device,
                         int out_tokens,
                         int dim,
                         int merge) {
    const int factor = merge * merge;
    if (out_tokens <= 0 || dim <= 0) return;
    const bf16* s_ptr = src.data_as<bf16>();
    bf16* d_ptr = dst.data_as<bf16>();
    ctx.queue().parallel_for(sycl::range<2>(out_tokens, dim), [=](sycl::id<2> id) {
        const int e = static_cast<int>(id[0]);
        const int d = static_cast<int>(id[1]);
        for (int k = 0; k < factor; ++k) {
            const int token = perm_device[e * factor + k];
            d_ptr[static_cast<size_t>(e) * dim * factor + static_cast<size_t>(d) * factor + k] =
                s_ptr[static_cast<size_t>(token) * dim + d];
        }
    });
}

// F32 -> BF16 cast for weights stored as f32.
void cast_f32_to_bf16(Context& ctx, const float* src, bf16* dst, int64_t n) {
    if (n <= 0) return;
    ctx.queue().parallel_for(sycl::range<1>(static_cast<size_t>(n)), [=](sycl::id<1> id) {
        dst[id[0]] = bf16(src[id[0]]);
    });
}

// ---------------------------------------------------------------------------
// Host helpers: resize / normalize / patchify / plan
// ---------------------------------------------------------------------------

// Lanczos-3 (a = 3) kernel, PIL filter semantics.
inline double lanczos3_kernel(double x) {
    if (x <= -3.0 || x >= 3.0) return 0.0;
    if (x == 0.0) return 1.0;
    const double pix = 3.14159265358979323846 * x;
    return (std::sin(pix) / pix) * (std::sin(pix / 3.0) / (pix / 3.0));
}

struct ResampleTaps {
    int start = 0;
    std::vector<double> weights;
};

// PIL-style normalized taps: downscale widens the filter by src/dst (antialias),
// upscale keeps filterscale = 1; support is clipped to the valid source range and
// the weights renormalized over the surviving taps.
void build_lanczos_taps(int src_len, int dst_len, std::vector<ResampleTaps>& taps) {
    const double scale = static_cast<double>(src_len) / static_cast<double>(dst_len);
    const double filter_scale = scale < 1.0 ? 1.0 : scale;
    const double support = 3.0 * filter_scale;
    taps.assign(static_cast<size_t>(dst_len), ResampleTaps{});
    for (int i = 0; i < dst_len; ++i) {
        const double center = (static_cast<double>(i) + 0.5) * scale;
        int xmin = static_cast<int>(std::floor(center - support + 0.5));
        int xmax = static_cast<int>(std::floor(center + support + 0.5)) + 1;
        xmin = std::max(xmin, 0);
        xmax = std::min(xmax, src_len);
        ResampleTaps& t = taps[static_cast<size_t>(i)];
        t.start = xmin;
        if (xmax <= xmin) continue;
        t.weights.resize(static_cast<size_t>(xmax - xmin), 0.0);
        double wsum = 0.0;
        for (int x = xmin; x < xmax; ++x) {
            const double w = lanczos3_kernel((static_cast<double>(x) - center + 0.5) / filter_scale);
            t.weights[static_cast<size_t>(x - xmin)] = w;
            wsum += w;
        }
        if (wsum != 0.0) {
            for (double& w : t.weights) w /= wsum;
        }
    }
}

// Aspect-preserving smart_resize adapted to the square-canvas policy: pick the
// integer block grid closest to the image aspect ratio, shrinking both axes to fit
// the square block budget S_max = floor(sqrt(max_tokens)) (so the padded canvas
// never exceeds max_tokens merged tokens). Tie-break prefers the first candidate
// (floor h, floor w), matching the previous rectangular smart_resize on square inputs.
bool compute_letterbox(int width,
                       int height,
                       int align,
                       int max_tokens,
                       MuseGlimmerImageGrid& grid) {
    if (width <= 0 || height <= 0 || align <= 0 || max_tokens <= 0) return false;
    const int s_max = std::max(1, static_cast<int>(std::floor(std::sqrt(static_cast<double>(max_tokens)))));
    const double ideal_w = static_cast<double>(width) / static_cast<double>(align);
    const double ideal_h = static_cast<double>(height) / static_cast<double>(align);
    const double max_dim = std::max(ideal_w, ideal_h);
    const double scale = max_dim > static_cast<double>(s_max)
                             ? static_cast<double>(s_max) / max_dim
                             : 1.0;
    const double iw = std::max(1e-6, ideal_w * scale);
    const double ih = std::max(1e-6, ideal_h * scale);
    const int ws[2] = {static_cast<int>(std::floor(iw)), static_cast<int>(std::ceil(iw))};
    const int hs[2] = {static_cast<int>(std::floor(ih)), static_cast<int>(std::ceil(ih))};
    double best_diff = 1e300;
    int best_w = 0;
    int best_h = 0;
    for (int a = 0; a < 2; ++a) {
        for (int b = 0; b < 2; ++b) {
            const int bw = ws[b];
            const int bh = hs[a];
            if (bw < 1 || bh < 1 || bw > s_max || bh > s_max) continue;
            const double diff = std::fabs(static_cast<double>(bh) / bw -
                                          static_cast<double>(height) / width);
            if (diff < best_diff) {
                best_diff = diff;
                best_w = bw;
                best_h = bh;
            }
        }
    }
    if (best_w == 0) {
        best_w = std::min(s_max, std::max(1, static_cast<int>(std::lround(iw))));
        best_h = std::min(s_max, std::max(1, static_cast<int>(std::lround(ih))));
    }
    const int canvas_blocks = std::max(best_w, best_h);
    grid.canvas_w = canvas_blocks * align;
    grid.canvas_h = grid.canvas_w;
    grid.content_w = best_w * align;
    grid.content_h = best_h * align;
    grid.offset_x = ((canvas_blocks - best_w) / 2) * align;
    grid.offset_y = ((canvas_blocks - best_h) / 2) * align;
    grid.grid = canvas_blocks;
    grid.tokens = canvas_blocks * canvas_blocks;
    return true;
}

} // namespace

void resize_rgb_lanczos3(const uint8_t* src,
                         int src_w,
                         int src_h,
                         int dst_w,
                         int dst_h,
                         std::vector<uint8_t>& dst) {
    if (!src || src_w <= 0 || src_h <= 0 || dst_w <= 0 || dst_h <= 0) {
        dst.clear();
        return;
    }
    dst.assign(static_cast<size_t>(dst_w) * dst_h * 3, 0);
    if (src_w == dst_w && src_h == dst_h) {
        std::memcpy(dst.data(), src, dst.size());
        return;
    }
    std::vector<ResampleTaps> xtaps;
    std::vector<ResampleTaps> ytaps;
    build_lanczos_taps(src_w, dst_w, xtaps);
    build_lanczos_taps(src_h, dst_h, ytaps);
    // Horizontal pass into float RGB, then vertical pass + round/clamp to uint8.
    std::vector<double> tmp(static_cast<size_t>(src_h) * dst_w * 3, 0.0);
    for (int y = 0; y < src_h; ++y) {
        const uint8_t* srow = src + static_cast<size_t>(y) * src_w * 3;
        double* drow = &tmp[static_cast<size_t>(y) * dst_w * 3];
        for (int x = 0; x < dst_w; ++x) {
            const ResampleTaps& t = xtaps[static_cast<size_t>(x)];
            double acc0 = 0.0, acc1 = 0.0, acc2 = 0.0;
            for (size_t k = 0; k < t.weights.size(); ++k) {
                const double w = t.weights[k];
                const uint8_t* p = srow + (static_cast<size_t>(t.start) + k) * 3;
                acc0 += w * p[0];
                acc1 += w * p[1];
                acc2 += w * p[2];
            }
            drow[static_cast<size_t>(x) * 3 + 0] = acc0;
            drow[static_cast<size_t>(x) * 3 + 1] = acc1;
            drow[static_cast<size_t>(x) * 3 + 2] = acc2;
        }
    }
    for (int y = 0; y < dst_h; ++y) {
        const ResampleTaps& t = ytaps[static_cast<size_t>(y)];
        uint8_t* drow = &dst[static_cast<size_t>(y) * dst_w * 3];
        for (int x = 0; x < dst_w; ++x) {
            double acc0 = 0.0, acc1 = 0.0, acc2 = 0.0;
            for (size_t k = 0; k < t.weights.size(); ++k) {
                const double w = t.weights[k];
                const double* p =
                    &tmp[(static_cast<size_t>(t.start) + k) * dst_w * 3 + static_cast<size_t>(x) * 3];
                acc0 += w * p[0];
                acc1 += w * p[1];
                acc2 += w * p[2];
            }
            const double out[3] = {acc0, acc1, acc2};
            for (int c = 0; c < 3; ++c) {
                const double v = std::min(255.0, std::max(0.0, std::round(out[c])));
                drow[static_cast<size_t>(x) * 3 + c] = static_cast<uint8_t>(v);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Lifecycle
// ---------------------------------------------------------------------------

MuseGlimmerVisionEncoder::MuseGlimmerVisionEncoder() = default;

MuseGlimmerVisionEncoder::~MuseGlimmerVisionEncoder() {
    release();
}

void MuseGlimmerVisionEncoder::release() {
    // Drain submitted GPU work before releasing USM allocations and cached plan state.
    if (ctx_) {
        try {
            ctx_->synchronize();
        } catch (...) {
        }
    }
    cached_plan_ = Plan{};
    cached_w_ = -1;
    cached_h_ = -1;
    loaded_ = false;
    layers_.clear();
    for (int s = 0; s < 2; ++s) {
        dyn_slots_[s] = DynamicLayerSlot{};
    }
    if (dyn_host_slab_) {
        if (dyn_host_pinned_ && ctx_) {
            ctx_->free_host(dyn_host_slab_);
        } else {
            std::free(dyn_host_slab_);
        }
        dyn_host_slab_ = nullptr;
        dyn_host_bytes_ = 0;
        dyn_host_pinned_ = false;
    }
    dynamic_layers_ = false;
    pos_table_host_.clear();
    owned_weights_.clear();
    patch_proj_ = Linear();
    adapter_fc1_ = Linear();
    adapter_fc2_ = Linear();
    projection_ = Linear();
    ln_pre_weight_ = nullptr;
    ln_pre_bias_ = nullptr;
    ln_post_weight_ = nullptr;
    ln_post_bias_ = nullptr;
    ctx_ = nullptr;
}

bool MuseGlimmerVisionEncoder::is_window_layer(int layer_idx) const {
    if (layer_idx < 0 || static_cast<size_t>(layer_idx) >= layers_.size()) return false;
    return layers_[static_cast<size_t>(layer_idx)].window;
}

int MuseGlimmerVisionEncoder::num_image_tokens(int width, int height) const {
    MuseGlimmerImageGrid grid;
    if (!image_grid(width, height, &grid)) return 0;
    return grid.tokens;
}

bool MuseGlimmerVisionEncoder::image_grid(int width, int height, MuseGlimmerImageGrid* out) const {
    if (!out || width <= 0 || height <= 0 || patch_size_ <= 0 || merge_size_ <= 0) return false;
    const int align = patch_size_ * merge_size_;
    return compute_letterbox(width, height, align, max_image_tokens_, *out);
}

// ---------------------------------------------------------------------------
// Weight loading
// ---------------------------------------------------------------------------

Tensor* MuseGlimmerVisionEncoder::ensure_bf16(ModelWeights& weights,
                                              const std::string& name,
                                              std::string* error_message) {
    auto locate = [&](bool upload) -> Tensor* {
        if (weights.has(name)) return &weights.get(name);
        if (weights.has_host(name)) {
            if (!upload) return nullptr;
            return &weights.upload(name);
        }
        return nullptr;
    };
    Tensor* src = locate(true);
    if (!src) {
        set_error(error_message, "Missing vision tensor: " + name);
        return nullptr;
    }
    if (src->dtype() == aila::DType::bf16) return src;
    if (src->dtype() != aila::DType::f32) {
        set_error(error_message, "Unsupported dtype for vision tensor " + name + " (expected bf16/f32)");
        return nullptr;
    }
    owned_weights_.emplace_back(Tensor::allocate(*ctx_, src->shape(), aila::DType::bf16));
    Tensor& dst = owned_weights_.back();
    const int64_t n = src->numel();
    cast_f32_to_bf16(*ctx_, src->data_as<float>(), dst.data_as<bf16>(), n);
    return &dst;
}

bool MuseGlimmerVisionEncoder::load_tensor(ModelWeights& weights,
                                           const std::string& name,
                                           Tensor** out,
                                           int64_t expected_numel,
                                           std::string* error_message) {
    Tensor* t = ensure_bf16(weights, name, error_message);
    if (!t) return false;
    if (expected_numel > 0 && t->numel() != expected_numel) {
        std::ostringstream oss;
        oss << "Vision tensor shape mismatch: " << name << " has " << t->numel()
            << " elements, expected " << expected_numel;
        set_error(error_message, oss.str());
        return false;
    }
    *out = t;
    return true;
}

bool MuseGlimmerVisionEncoder::init_linear(ModelWeights& weights,
                                           const std::string& name,
                                           int in_features,
                                           int out_features,
                                           Linear& dst,
                                           std::string* error_message) {
    Tensor* w = ensure_bf16(weights, name, error_message);
    if (!w) return false;
    const int64_t expected = static_cast<int64_t>(in_features) * out_features;
    if (w->numel() != expected) {
        std::ostringstream oss;
        oss << "Vision linear shape mismatch: " << name << " has " << w->numel()
            << " elements, expected " << expected << " (" << out_features << "x" << in_features << ")";
        set_error(error_message, oss.str());
        return false;
    }
    dst = Linear();
    dst.init(*ctx_, *w, in_features, out_features);
    return true;
}

bool MuseGlimmerVisionEncoder::read_pos_table(ModelWeights& weights,
                                              const std::string& name,
                                              int64_t expected_rows,
                                              std::string* error_message) {
    Tensor* t = ensure_bf16(weights, name, error_message);
    if (!t) return false;
    const int64_t rows = hidden_size_ > 0 ? t->numel() / hidden_size_ : 0;
    if (rows != expected_rows) {
        std::ostringstream oss;
        oss << "Vision position embedding table mismatch: " << name << " has " << rows
            << " rows, expected " << expected_rows;
        set_error(error_message, oss.str());
        return false;
    }
    pos_table_host_.assign(static_cast<size_t>(t->numel()), 0.0f);
    if (t->numel() > 0) {
        std::vector<bf16> host(static_cast<size_t>(t->numel()));
        ctx_->memcpy_d2h(host.data(), t->data(), host.size() * sizeof(bf16));
        ctx_->synchronize();
        for (size_t i = 0; i < host.size(); ++i) {
            pos_table_host_[i] = static_cast<float>(host[i]);
        }
    }
    return true;
}

bool MuseGlimmerVisionEncoder::read_preprocessor(const std::string& model_dir) {
    const std::string text = read_text_file(model_dir + "/processor_config.json");
    if (text.empty()) return false;
    try {
        simdjson::dom::parser parser;
        simdjson::dom::element root = parser.parse(text);
        simdjson::dom::element ip;
        if (root.at_key("image_processor").get(ip) != simdjson::SUCCESS) return false;
        simdjson::dom::element arr;
        if (ip.at_key("image_mean").get(arr) == simdjson::SUCCESS) {
            int i = 0;
            for (auto v : arr.get_array()) {
                double d = 0.0;
                if (v.get_double().get(d) == simdjson::SUCCESS && i < 3) image_mean_[i++] = static_cast<float>(d);
            }
        }
        if (ip.at_key("image_std").get(arr) == simdjson::SUCCESS) {
            int i = 0;
            for (auto v : arr.get_array()) {
                double d = 0.0;
                if (v.get_double().get(d) == simdjson::SUCCESS && i < 3) image_std_[i++] = static_cast<float>(d);
            }
        }
        int64_t max_tokens = 0;
        if (ip.at_key("max_image_tokens").get(max_tokens) == simdjson::SUCCESS && max_tokens > 0) {
            max_image_tokens_ = static_cast<int>(max_tokens);
        }
        for (int c = 0; c < 3; ++c) {
            if (image_std_[c] == 0.0f) image_std_[c] = 1.0f;
        }
        return true;
    } catch (const std::exception&) {
        return false;
    }
}

// Fail early when the checkpoint config asks for an activation or resampler this
// encoder does not implement (GELU is hardwired; preprocessing is Lanczos-3).
bool MuseGlimmerVisionEncoder::validate_model_config(const std::string& model_dir,
                                                     std::string* error_message) const {
    const std::string cfg_text = read_text_file(model_dir + "/config.json");
    if (cfg_text.empty()) {
        set_error(error_message, "MuseGlimmerVisionEncoder: cannot read config.json in " + model_dir);
        return false;
    }
    try {
        simdjson::dom::parser parser;
        simdjson::dom::element root = parser.parse(cfg_text);
        simdjson::dom::element vc;
        if (root.at_key("vision_config").get(vc) != simdjson::SUCCESS) {
            set_error(error_message, "MuseGlimmerVisionEncoder: config.json has no vision_config");
            return false;
        }
        std::string_view hidden_act;
        if (vc.at_key("hidden_act").get_string().get(hidden_act) != simdjson::SUCCESS) {
            set_error(error_message, "MuseGlimmerVisionEncoder: vision_config.hidden_act is missing (only gelu supported)");
            return false;
        }
        if (hidden_act != "gelu") {
            set_error(error_message, "MuseGlimmerVisionEncoder: unsupported vision_config.hidden_act '" +
                                         std::string(hidden_act) + "' (only exact gelu is implemented)");
            return false;
        }
        std::string_view projector_act;
        if (root.at_key("projector_hidden_act").get_string().get(projector_act) != simdjson::SUCCESS) {
            set_error(error_message, "MuseGlimmerVisionEncoder: projector_hidden_act is missing (only gelu supported)");
            return false;
        }
        if (projector_act != "gelu") {
            set_error(error_message, "MuseGlimmerVisionEncoder: unsupported projector_hidden_act '" +
                                         std::string(projector_act) + "' (only exact gelu is implemented)");
            return false;
        }
    } catch (const std::exception&) {
        set_error(error_message, "MuseGlimmerVisionEncoder: invalid config.json");
        return false;
    }
    const std::string proc_text = read_text_file(model_dir + "/processor_config.json");
    if (!proc_text.empty()) {
        try {
            simdjson::dom::parser parser;
            simdjson::dom::element root = parser.parse(proc_text);
            simdjson::dom::element ip;
            if (root.at_key("image_processor").get(ip) == simdjson::SUCCESS) {
                int64_t resample = 0;
                if (ip.at_key("resample").get_int64().get(resample) == simdjson::SUCCESS && resample != 1) {
                    set_error(error_message, "MuseGlimmerVisionEncoder: processor_config.json resample=" +
                                                 std::to_string(resample) +
                                                 " is unsupported (only 1 = PIL LANCZOS)");
                    return false;
                }
            }
        } catch (const std::exception&) {
            set_error(error_message, "MuseGlimmerVisionEncoder: invalid processor_config.json");
            return false;
        }
    }
    return true;
}

bool MuseGlimmerVisionEncoder::load(Context& ctx,
                                    ModelWeights& weights,
                                    const ModelSpec& spec,
                                    const std::string& model_dir,
                                    std::string* error_message) {
    release();
    ctx_ = &ctx;

    if (!spec.vision.enabled) {
        set_error(error_message, "MuseGlimmerVisionEncoder: vision_config is missing");
        return false;
    }
    if (!validate_model_config(model_dir, error_message)) return false;
    const VisionConfig& vc = spec.vision;
    depth_ = vc.depth;
    hidden_size_ = vc.hidden_size;
    intermediate_size_ = vc.intermediate_size;
    num_heads_ = vc.num_heads;
    patch_size_ = vc.patch_size;
    patch_temporal_ = vc.temporal_patch_size > 0 ? vc.temporal_patch_size : 1;
    merge_size_ = std::max(1, vc.spatial_merge_size);
    pos_emb_height_ = vc.pos_emb_height > 0 ? vc.pos_emb_height : 32;
    pos_emb_width_ = vc.pos_emb_width > 0 ? vc.pos_emb_width : 32;
    projector_hidden_ = vc.projector_hidden_size;
    layer_norm_eps_ = vc.layer_norm_eps;
    rope_theta_ = vc.rope_theta > 0.0f ? vc.rope_theta : 10000.0f;
    text_rms_norm_eps_ = spec.muse_glimmer.rms_norm_eps;
    max_image_tokens_ = 4096;
    image_mean_[0] = image_mean_[1] = image_mean_[2] = 0.5f;
    image_std_[0] = image_std_[1] = image_std_[2] = 0.5f;
    read_preprocessor(model_dir);

    if (depth_ <= 0 || hidden_size_ <= 0 || intermediate_size_ <= 0 || num_heads_ <= 0 ||
        patch_size_ <= 0 || projector_hidden_ <= 0) {
        set_error(error_message, "MuseGlimmerVisionEncoder: invalid vision config dimensions");
        return false;
    }
    if (hidden_size_ % num_heads_ != 0 || (hidden_size_ / num_heads_) % 4 != 0) {
        set_error(error_message, "MuseGlimmerVisionEncoder: hidden_size / num_heads must be divisible by 4");
        return false;
    }
    head_dim_ = hidden_size_ / num_heads_;
    patch_dim_ = patch_temporal_ * 3 * patch_size_ * patch_size_;
    vision_out_hidden_ = hidden_size_ * merge_size_ * merge_size_;
    if (pos_emb_height_ != pos_emb_width_) {
        set_error(error_message, "MuseGlimmerVisionEncoder: non-square position grid is unsupported (HF FIXME)");
        return false;
    }

    // patch embedder: Linear(vision_input_dim -> hidden, no bias) + bilinear pos table.
    Tensor* patch_w = ensure_bf16(weights, "model.vision_tower.patch_embedder.patch_embedding.weight", error_message);
    if (!patch_w) return false;
    if (patch_w->numel() != static_cast<int64_t>(hidden_size_) * patch_dim_) {
        std::ostringstream oss;
        oss << "patch_embedding.weight has " << patch_w->numel() << " elements, expected "
            << static_cast<int64_t>(hidden_size_) * patch_dim_ << " (hidden x temporal*3*patch^2)";
        set_error(error_message, oss.str());
        return false;
    }
    patch_proj_ = Linear();
    patch_proj_.init(ctx, *patch_w, patch_dim_, hidden_size_);
    if (!read_pos_table(weights, "model.vision_tower.patch_embedder.position_embedding_table.weight",
                        static_cast<int64_t>(pos_emb_height_) * pos_emb_width_, error_message)) {
        return false;
    }

    if (!load_tensor(weights, "model.vision_tower.ln_pre.weight", &ln_pre_weight_, hidden_size_, error_message) ||
        !load_tensor(weights, "model.vision_tower.ln_pre.bias", &ln_pre_bias_, hidden_size_, error_message) ||
        !load_tensor(weights, "model.vision_tower.ln_post.weight", &ln_post_weight_, hidden_size_, error_message) ||
        !load_tensor(weights, "model.vision_tower.ln_post.bias", &ln_post_bias_, hidden_size_, error_message)) {
        return false;
    }

    dynamic_layers_ = aila::env::read_flag("AILA_MUSE_VISION_DYNAMIC", false);
    layers_.resize(static_cast<size_t>(depth_));
    if (dynamic_layers_) {
        struct DynamicLoadCleanup {
            MuseGlimmerVisionEncoder* self = nullptr;
            bool committed = false;
            ~DynamicLoadCleanup() {
                if (!committed && self) self->release();
            }
        } dyn_cleanup{this, false};
        // Compute total BF16 byte size for all 6 linear matrices across depth_ layers.
        const size_t qkv_proj_bytes = static_cast<size_t>(hidden_size_) * hidden_size_ * sizeof(bf16);
        const size_t fc_bytes = static_cast<size_t>(hidden_size_) * intermediate_size_ * sizeof(bf16);
        const size_t per_layer_bytes = 4u * qkv_proj_bytes + 2u * fc_bytes;
        dyn_host_bytes_ = static_cast<size_t>(depth_) * per_layer_bytes;
        try {
            dyn_host_slab_ = ctx.alloc_host(dyn_host_bytes_);
            dyn_host_pinned_ = (dyn_host_slab_ != nullptr);
        } catch (...) {
            dyn_host_slab_ = nullptr;
            dyn_host_pinned_ = false;
        }
        if (!dyn_host_slab_) {
            dyn_host_slab_ = std::malloc(dyn_host_bytes_);
            dyn_host_pinned_ = false;
        }
        if (!dyn_host_slab_) {
            set_error(error_message, "MuseGlimmerVisionEncoder: failed to allocate host slab for dynamic streaming");
            return false;
        }

        // Allocate 2 ping-pong GPU slots (~140 MiB total instead of ~3.5 GiB).
        for (int s = 0; s < 2; ++s) {
            auto& sl = dyn_slots_[s];
            sl.q_w = Tensor::allocate(ctx, {hidden_size_, hidden_size_}, aila::DType::bf16);
            sl.k_w = Tensor::allocate(ctx, {hidden_size_, hidden_size_}, aila::DType::bf16);
            sl.v_w = Tensor::allocate(ctx, {hidden_size_, hidden_size_}, aila::DType::bf16);
            sl.proj_w = Tensor::allocate(ctx, {hidden_size_, hidden_size_}, aila::DType::bf16);
            sl.fc1_w = Tensor::allocate(ctx, {intermediate_size_, hidden_size_}, aila::DType::bf16);
            sl.fc2_w = Tensor::allocate(ctx, {hidden_size_, intermediate_size_}, aila::DType::bf16);
            sl.q_proj.init(ctx, sl.q_w, hidden_size_, hidden_size_);
            sl.k_proj.init(ctx, sl.k_w, hidden_size_, hidden_size_);
            sl.v_proj.init(ctx, sl.v_w, hidden_size_, hidden_size_);
            sl.proj.init(ctx, sl.proj_w, hidden_size_, hidden_size_);
            sl.fc1.init(ctx, sl.fc1_w, hidden_size_, intermediate_size_);
            sl.fc2.init(ctx, sl.fc2_w, intermediate_size_, hidden_size_);
        }

        size_t off = 0;
        auto stage_host_linear = [&](const std::string& name, int in_f, int out_f,
                                     DynamicLinearRef& ref) -> bool {
            const int64_t expected = static_cast<int64_t>(in_f) * out_f;
            const size_t nbytes = static_cast<size_t>(expected) * sizeof(bf16);
            if (off + nbytes > dyn_host_bytes_) {
                set_error(error_message, "Vision dynamic host slab overflow for " + name);
                return false;
            }
            uint8_t* dst = static_cast<uint8_t*>(dyn_host_slab_) + off;
            if (weights.has_host(name)) {
                auto hv = weights.host_view(name);
                if (!hv.ptr || static_cast<int64_t>(hv.numel()) != expected) {
                    set_error(error_message, "Vision dynamic shape mismatch for " + name);
                    return false;
                }
                if (hv.dtype == DT_BF16) {
                    std::memcpy(dst, hv.ptr, nbytes);
                } else if (hv.dtype == DT_F32) {
                    const float* fp = reinterpret_cast<const float*>(hv.ptr);
                    bf16* bp = reinterpret_cast<bf16*>(dst);
                    for (int64_t k = 0; k < expected; ++k) bp[k] = bf16(fp[k]);
                } else {
                    set_error(error_message, "Unsupported dtype for dynamic vision tensor " + name);
                    return false;
                }
            } else if (weights.has(name)) {
                Tensor& t = weights.get(name);
                if (t.numel() != expected) {
                    set_error(error_message, "Vision dynamic shape mismatch for " + name);
                    return false;
                }
                if (t.dtype() == aila::DType::bf16) {
                    ctx.memcpy_d2h(dst, t.data(), nbytes);
                    ctx.synchronize();
                } else if (t.dtype() == aila::DType::f32) {
                    std::vector<float> tmp(static_cast<size_t>(expected));
                    ctx.memcpy_d2h(tmp.data(), t.data(), tmp.size() * sizeof(float));
                    ctx.synchronize();
                    bf16* bp = reinterpret_cast<bf16*>(dst);
                    for (int64_t k = 0; k < expected; ++k) bp[k] = bf16(tmp[static_cast<size_t>(k)]);
                } else {
                    set_error(error_message, "Unsupported dtype for dynamic vision tensor " + name);
                    return false;
                }
                weights.erase(name);
            } else {
                set_error(error_message, "Missing vision tensor: " + name);
                return false;
            }
            ref = DynamicLinearRef{off, nbytes, in_f, out_f};
            off += nbytes;
            return true;
        };

        for (int i = 0; i < depth_; ++i) {
            LayerWeights& lw = layers_[static_cast<size_t>(i)];
            const std::string p = "model.vision_tower.layers." + std::to_string(i) + ".";
            lw.window = vc.is_window_layer(i);
            if (!load_tensor(weights, p + "norm1.weight", &lw.norm1_weight, hidden_size_, error_message) ||
                !load_tensor(weights, p + "norm1.bias", &lw.norm1_bias, hidden_size_, error_message) ||
                !load_tensor(weights, p + "norm2.weight", &lw.norm2_weight, hidden_size_, error_message) ||
                !load_tensor(weights, p + "norm2.bias", &lw.norm2_bias, hidden_size_, error_message) ||
                !load_tensor(weights, p + "attn.q_proj.bias", &lw.q_bias, hidden_size_, error_message) ||
                !load_tensor(weights, p + "attn.k_proj.bias", &lw.k_bias, hidden_size_, error_message) ||
                !load_tensor(weights, p + "attn.v_proj.bias", &lw.v_bias, hidden_size_, error_message) ||
                !load_tensor(weights, p + "attn.proj.bias", &lw.proj_bias, hidden_size_, error_message) ||
                !load_tensor(weights, p + "mlp.fc1.bias", &lw.fc1_bias, intermediate_size_, error_message) ||
                !load_tensor(weights, p + "mlp.fc2.bias", &lw.fc2_bias, hidden_size_, error_message)) {
                return false;
            }
            if (!stage_host_linear(p + "attn.q_proj.weight", hidden_size_, hidden_size_, lw.dyn_q) ||
                !stage_host_linear(p + "attn.k_proj.weight", hidden_size_, hidden_size_, lw.dyn_k) ||
                !stage_host_linear(p + "attn.v_proj.weight", hidden_size_, hidden_size_, lw.dyn_v) ||
                !stage_host_linear(p + "attn.proj.weight", hidden_size_, hidden_size_, lw.dyn_proj) ||
                !stage_host_linear(p + "mlp.fc1.weight", hidden_size_, intermediate_size_, lw.dyn_fc1) ||
                !stage_host_linear(p + "mlp.fc2.weight", intermediate_size_, hidden_size_, lw.dyn_fc2)) {
                return false;
            }
        }
        dyn_cleanup.committed = true;
        AILA_LOG_INFO("[Vision] Dynamic 2-slot streaming enabled: %d layers kept on host (%.1f MiB, pinned=%d), VRAM saved ~%.1f MiB",
                      depth_, static_cast<double>(dyn_host_bytes_) / (1024.0 * 1024.0),
                      dyn_host_pinned_ ? 1 : 0,
                      static_cast<double>(dyn_host_bytes_ - 2u * per_layer_bytes) / (1024.0 * 1024.0));
    } else {
        for (int i = 0; i < depth_; ++i) {
            LayerWeights& lw = layers_[static_cast<size_t>(i)];
            const std::string p = "model.vision_tower.layers." + std::to_string(i) + ".";
            lw.window = vc.is_window_layer(i);
            if (!load_tensor(weights, p + "norm1.weight", &lw.norm1_weight, hidden_size_, error_message) ||
                !load_tensor(weights, p + "norm1.bias", &lw.norm1_bias, hidden_size_, error_message) ||
                !load_tensor(weights, p + "norm2.weight", &lw.norm2_weight, hidden_size_, error_message) ||
                !load_tensor(weights, p + "norm2.bias", &lw.norm2_bias, hidden_size_, error_message) ||
                !load_tensor(weights, p + "attn.q_proj.bias", &lw.q_bias, hidden_size_, error_message) ||
                !load_tensor(weights, p + "attn.k_proj.bias", &lw.k_bias, hidden_size_, error_message) ||
                !load_tensor(weights, p + "attn.v_proj.bias", &lw.v_bias, hidden_size_, error_message) ||
                !load_tensor(weights, p + "attn.proj.bias", &lw.proj_bias, hidden_size_, error_message) ||
                !load_tensor(weights, p + "mlp.fc1.bias", &lw.fc1_bias, intermediate_size_, error_message) ||
                !load_tensor(weights, p + "mlp.fc2.bias", &lw.fc2_bias, hidden_size_, error_message)) {
                return false;
            }
            if (!init_linear(weights, p + "attn.q_proj.weight", hidden_size_, hidden_size_, lw.q_proj, error_message) ||
                !init_linear(weights, p + "attn.k_proj.weight", hidden_size_, hidden_size_, lw.k_proj, error_message) ||
                !init_linear(weights, p + "attn.v_proj.weight", hidden_size_, hidden_size_, lw.v_proj, error_message) ||
                !init_linear(weights, p + "attn.proj.weight", hidden_size_, hidden_size_, lw.proj, error_message) ||
                !init_linear(weights, p + "mlp.fc1.weight", hidden_size_, intermediate_size_, lw.fc1, error_message) ||
                !init_linear(weights, p + "mlp.fc2.weight", intermediate_size_, hidden_size_, lw.fc2, error_message)) {
                return false;
            }
        }
    }

    if (!init_linear(weights, "model.vision_adapter.fc1.weight", vision_out_hidden_, projector_hidden_,
                     adapter_fc1_, error_message) ||
        !init_linear(weights, "model.vision_adapter.fc2.weight", projector_hidden_, projector_hidden_,
                     adapter_fc2_, error_message)) {
        return false;
    }
    Tensor* proj_w = ensure_bf16(weights, "model.vision_projection.weight", error_message);
    if (!proj_w) return false;
    if (proj_w->numel() % projector_hidden_ != 0) {
        set_error(error_message, "vision_projection.weight has incompatible shape");
        return false;
    }
    out_hidden_size_ = static_cast<int>(proj_w->numel() / projector_hidden_);
    if (out_hidden_size_ != spec.muse_glimmer.hidden_size) {
        std::ostringstream oss;
        oss << "MuseGlimmerVisionEncoder: vision_projection rows (" << out_hidden_size_
            << ") differ from text_config.hidden_size (" << spec.muse_glimmer.hidden_size << ")";
        AILA_LOG_WARN("[Vision] %s", oss.str().c_str());
    }
    if (head_dim_ > 256) {
        set_error(error_message, "MuseGlimmerVisionEncoder: head_dim exceeds kernel limit (256)");
        return false;
    }
    projection_ = Linear();
    projection_.init(ctx, *proj_w, projector_hidden_, out_hidden_size_);

    ctx.synchronize();
    loaded_ = true;
    return true;
}

// ---------------------------------------------------------------------------
// Plan (window order, RoPE coordinates, segments, interpolated pos embeddings)
// ---------------------------------------------------------------------------

bool MuseGlimmerVisionEncoder::build_plan(int width, int height, Plan& plan, std::string* error_message) const {
    const int align = patch_size_ * merge_size_;
    MuseGlimmerImageGrid grid;
    if (!compute_letterbox(width, height, align, max_image_tokens_, grid)) {
        set_error(error_message, "invalid letterbox geometry for image");
        return false;
    }
    plan.target_w = grid.canvas_w;
    plan.target_h = grid.canvas_h;
    plan.content_w = grid.content_w;
    plan.content_h = grid.content_h;
    plan.offset_x = grid.offset_x;
    plan.offset_y = grid.offset_y;
    plan.grid_h = plan.target_h / patch_size_;
    plan.grid_w = plan.target_w / patch_size_;
    if (plan.grid_h <= 0 || plan.grid_w <= 0) {
        set_error(error_message, "invalid patch grid after resize");
        return false;
    }
    if (plan.grid_h % merge_size_ != 0 || plan.grid_w % merge_size_ != 0) {
        set_error(error_message, "patch grid is not divisible by merge_size");
        return false;
    }
    if (plan.grid_h != plan.grid_w) {
        set_error(error_message, "non-square patch grid is unsupported by the HF vision code");
        return false;
    }
    plan.patch_tokens = plan.grid_h * plan.grid_w;
    plan.merged_h = plan.grid_h / merge_size_;
    plan.merged_w = plan.grid_w / merge_size_;
    plan.out_tokens = plan.merged_h * plan.merged_w;

    // Window reorder (get_vision_window_index with spatial_merge_size = 1).
    const int win = pos_emb_height_;
    const int pad_h = win - plan.grid_h % win;
    const int pad_w = win - plan.grid_w % win;
    const int n_win_h = (plan.grid_h + pad_h) / win;
    const int n_win_w = (plan.grid_w + pad_w) / win;
    plan.window_index.clear();
    plan.window_index.reserve(static_cast<size_t>(plan.patch_tokens));
    plan.win_seg_start.assign(static_cast<size_t>(plan.patch_tokens), 0);
    plan.win_seg_end.assign(static_cast<size_t>(plan.patch_tokens), 0);
    std::vector<std::pair<int, int>> segments;
    for (int wh = 0; wh < n_win_h; ++wh) {
        for (int ww = 0; ww < n_win_w; ++ww) {
            const int start = static_cast<int>(plan.window_index.size());
            for (int i = 0; i < win; ++i) {
                const int h = wh * win + i;
                if (h >= plan.grid_h) continue;
                for (int j = 0; j < win; ++j) {
                    const int w = ww * win + j;
                    if (w >= plan.grid_w) continue;
                    plan.window_index.push_back(h * plan.grid_w + w);
                }
            }
            const int end = static_cast<int>(plan.window_index.size());
            if (end > start) segments.emplace_back(start, end);
        }
    }
    if (static_cast<int>(plan.window_index.size()) != plan.patch_tokens) {
        set_error(error_message, "window plan produced an incomplete token order");
        return false;
    }
    for (const auto& seg : segments) {
        for (int k = seg.first; k < seg.second; ++k) {
            plan.win_seg_start[static_cast<size_t>(k)] = seg.first;
            plan.win_seg_end[static_cast<size_t>(k)] = seg.second;
        }
    }
    plan.inverse_index.assign(static_cast<size_t>(plan.patch_tokens), 0);
    for (int k = 0; k < plan.patch_tokens; ++k) {
        plan.inverse_index[static_cast<size_t>(plan.window_index[static_cast<size_t>(k)])] = k;
    }

    // Axial RoPE positions in window order: (h, w) -> (w + 1, h + 1).
    plan.pos_w.resize(static_cast<size_t>(plan.patch_tokens));
    plan.pos_h.resize(static_cast<size_t>(plan.patch_tokens));
    for (int k = 0; k < plan.patch_tokens; ++k) {
        const int token = plan.window_index[static_cast<size_t>(k)];
        const int h = token / plan.grid_w;
        const int w = token % plan.grid_w;
        plan.pos_w[static_cast<size_t>(k)] = w + 1;
        plan.pos_h[static_cast<size_t>(k)] = h + 1;
    }

    // Bilinear position-table resampling (get_vision_interpolation_indices_and_weights,
    // align_corners=False, padding="zeros"). HF passes grid_thw[:, [0, 2, 1]], so the helper
    // decodes the raster patch index over (heights=grid_w, widths=grid_h); with square grids
    // this is row = h, col = w and the table index is row_tap * side + col_tap.
    const int side = pos_emb_height_;
    const int heights = plan.grid_w;
    const int widths = plan.grid_h;
    plan.pos_embed.assign(static_cast<size_t>(plan.patch_tokens) * hidden_size_, bf16(0.0f));
    std::vector<float> pos_acc(static_cast<size_t>(hidden_size_), 0.0f);
    auto axis_taps = [side](int index, int size, int taps[2], float wts[2]) {
        const float src = (static_cast<float>(index) + 0.5f) * static_cast<float>(side) /
                              static_cast<float>(size) - 0.5f;
        const float fl = std::floor(src);
        const int base = static_cast<int>(fl);
        for (int o = 0; o < 2; ++o) {
            const int raw = base + o;
            taps[o] = std::min(std::max(raw, 0), side - 1);
            float w = 1.0f - std::fabs(src - fl - static_cast<float>(o));
            if (w < 0.0f) w = 0.0f;
            if (raw < 0 || raw > side - 1) w = 0.0f;
            wts[o] = w;
        }
    };
    for (int p = 0; p < plan.patch_tokens; ++p) {
        const int row = p / widths;
        const int col = p % widths;
        int r_taps[2], c_taps[2];
        float r_w[2], c_w[2];
        axis_taps(row, heights, r_taps, r_w);
        axis_taps(col, widths, c_taps, c_w);
        std::fill(pos_acc.begin(), pos_acc.end(), 0.0f);
        for (int i = 0; i < 2; ++i) {
            for (int j = 0; j < 2; ++j) {
                const float w = r_w[i] * c_w[j];
                if (w == 0.0f) continue;
                const int table_row = r_taps[i] * side + c_taps[j];
                const float* src = &pos_table_host_[static_cast<size_t>(table_row) * hidden_size_];
                for (int d = 0; d < hidden_size_; ++d) pos_acc[static_cast<size_t>(d)] += w * src[d];
            }
        }
        bf16* dst = &plan.pos_embed[static_cast<size_t>(p) * hidden_size_];
        for (int d = 0; d < hidden_size_; ++d) dst[d] = bf16(pos_acc[static_cast<size_t>(d)]);
    }
    return true;
}

const MuseGlimmerVisionEncoder::Plan* MuseGlimmerVisionEncoder::plan_for(int width,
                                                                          int height,
                                                                          std::string* error_message) {
    if (cached_plan_.out_tokens > 0 && cached_w_ == width && cached_h_ == height) {
        return &cached_plan_;
    }
    Plan plan;
    if (!build_plan(width, height, plan, error_message)) {
        cached_plan_ = Plan{};
        cached_w_ = -1;
        cached_h_ = -1;
        return nullptr;
    }
    cached_plan_ = std::move(plan);
    cached_w_ = width;
    cached_h_ = height;
    return &cached_plan_;
}

// ---------------------------------------------------------------------------
// Forward
// ---------------------------------------------------------------------------

void MuseGlimmerVisionEncoder::capture_tensor(Context& ctx, Tensor& src, std::vector<float>& dst) {
    const int64_t n = src.numel();
    dst.assign(static_cast<size_t>(n), 0.0f);
    if (n <= 0) return;
    std::vector<bf16> host(static_cast<size_t>(n));
    ctx.memcpy_d2h(host.data(), src.data(), host.size() * sizeof(bf16));
    ctx.synchronize();
    for (size_t i = 0; i < host.size(); ++i) dst[i] = static_cast<float>(host[i]);
}

bool MuseGlimmerVisionEncoder::forward(const uint8_t* rgb,
                                       int width,
                                       int height,
                                       std::vector<bf16>& out,
                                       int* out_tokens,
                                       int* grid_h,
                                       int* grid_w,
                                       std::string* error_message) {
    return forward_impl(rgb, width, height, out, out_tokens, grid_h, grid_w, nullptr, error_message);
}

bool MuseGlimmerVisionEncoder::forward(const uint8_t* rgb,
                                       int width,
                                       int height,
                                       std::vector<bf16>& out,
                                       int* out_tokens,
                                       int* grid_h,
                                       int* grid_w,
                                       MuseGlimmerVisionCapture* capture,
                                       std::string* error_message) {
    return forward_impl(rgb, width, height, out, out_tokens, grid_h, grid_w, capture, error_message);
}

bool MuseGlimmerVisionEncoder::forward_impl(const uint8_t* rgb,
                                           int width,
                                           int height,
                                           std::vector<bf16>& out,
                                           int* out_tokens,
                                           int* grid_h,
                                           int* grid_w,
                                           MuseGlimmerVisionCapture* capture,
                                           std::string* error_message) {
    if (!loaded_ || !ctx_) {
        set_error(error_message, "MuseGlimmerVisionEncoder is not loaded");
        return false;
    }
    if (!rgb || width <= 0 || height <= 0) {
        set_error(error_message, "MuseGlimmerVisionEncoder: empty image");
        return false;
    }
    Context& ctx = *ctx_;

    const Plan* plan_ptr = plan_for(width, height, error_message);
    if (!plan_ptr) return false;
    const Plan& plan = *plan_ptr;
    const int n = plan.patch_tokens;

    // ---- host preprocessing: Lanczos-3 resize, square letterbox padding, normalize, patchify ----
    std::vector<uint8_t> resized;
    const uint8_t* pixels = rgb;
    const int content_w = plan.content_w;
    const int content_h = plan.content_h;
    if (content_w != width || content_h != height) {
        resize_rgb_lanczos3(rgb, width, height, content_w, content_h, resized);
        pixels = resized.data();
    }
    std::vector<bf16> patch_rows_host(static_cast<size_t>(n) * patch_dim_);
    for (int ph = 0; ph < plan.grid_h; ++ph) {
        for (int pw = 0; pw < plan.grid_w; ++pw) {
            bf16* dst = &patch_rows_host[(static_cast<size_t>(ph) * plan.grid_w + pw) * patch_dim_];
            int pos = 0;
            for (int t = 0; t < patch_temporal_; ++t) {
                for (int c = 0; c < 3; ++c) {
                    for (int y = 0; y < patch_size_; ++y) {
                        const int sy = ph * patch_size_ + y - plan.offset_y;
                        for (int x = 0; x < patch_size_; ++x) {
                            const int sx = pw * patch_size_ + x - plan.offset_x;
                            if (sx >= 0 && sx < content_w && sy >= 0 && sy < content_h) {
                                const uint8_t v = pixels[(static_cast<size_t>(sy) * content_w + sx) * 3 + c];
                                const float f =
                                    (static_cast<float>(v) / 255.0f - image_mean_[c]) / image_std_[c];
                                dst[pos++] = bf16(f);
                            } else {
                                // Letterbox padding: normalized 0.0 (mean pixel 127.5).
                                dst[pos++] = bf16(0.0f);
                            }
                        }
                    }
                }
            }
        }
    }

    // ---- device buffers ----
    const int hidden = hidden_size_;
    const int inter = intermediate_size_;
    Tensor patch_in = Tensor::allocate(ctx, {n, patch_dim_}, aila::DType::bf16);
    Tensor h_a = Tensor::allocate(ctx, {n, hidden}, aila::DType::bf16);
    Tensor h_b = Tensor::allocate(ctx, {n, hidden}, aila::DType::bf16);
    Tensor normed = Tensor::allocate(ctx, {n, hidden}, aila::DType::bf16);
    Tensor q = Tensor::allocate(ctx, {n, hidden}, aila::DType::bf16);
    Tensor k = Tensor::allocate(ctx, {n, hidden}, aila::DType::bf16);
    Tensor v = Tensor::allocate(ctx, {n, hidden}, aila::DType::bf16);
    Tensor attn = Tensor::allocate(ctx, {n, hidden}, aila::DType::bf16);
    Tensor ffn = Tensor::allocate(ctx, {n, inter}, aila::DType::bf16);
    Tensor pos_dev = Tensor::allocate(ctx, {n, hidden}, aila::DType::bf16);
    Tensor state = Tensor::allocate(ctx, {n, hidden}, aila::DType::bf16);
    Tensor state_next = Tensor::allocate(ctx, {n, hidden}, aila::DType::bf16);
    Tensor merged = Tensor::allocate(ctx, {plan.out_tokens, vision_out_hidden_}, aila::DType::bf16);
    Tensor adapter1 = Tensor::allocate(ctx, {plan.out_tokens, projector_hidden_}, aila::DType::bf16);
    Tensor adapter2 = Tensor::allocate(ctx, {plan.out_tokens, projector_hidden_}, aila::DType::bf16);
    Tensor projected = Tensor::allocate(ctx, {plan.out_tokens, out_hidden_size_}, aila::DType::bf16);
    Tensor final_out = Tensor::allocate(ctx, {plan.out_tokens, out_hidden_size_}, aila::DType::bf16);

    auto make_int_tensor = [&](const std::vector<int>& host) -> Tensor {
        Tensor t = Tensor::allocate(ctx, {static_cast<int64_t>(host.size())}, aila::DType::s32);
        if (!host.empty()) {
            ctx.memcpy_h2d(t.data(), host.data(), host.size() * sizeof(int));
        }
        return t;
    };
    const std::vector<int> full_seg_start(static_cast<size_t>(n), 0);
    const std::vector<int> full_seg_end(static_cast<size_t>(n), n);
    Tensor window_index_dev = make_int_tensor(plan.window_index);
    Tensor inverse_index_dev = make_int_tensor(plan.inverse_index);
    Tensor pos_w_dev = make_int_tensor(plan.pos_w);
    Tensor pos_h_dev = make_int_tensor(plan.pos_h);
    Tensor win_seg_start_dev = make_int_tensor(plan.win_seg_start);
    Tensor win_seg_end_dev = make_int_tensor(plan.win_seg_end);
    Tensor full_seg_start_dev = make_int_tensor(full_seg_start);
    Tensor full_seg_end_dev = make_int_tensor(full_seg_end);

    // Pixel-shuffle permutation into merge_size^2 blocks (raster order).
    std::vector<int> perm_host;
    perm_host.reserve(static_cast<size_t>(plan.out_tokens) * merge_size_ * merge_size_);
    for (int bh = 0; bh < plan.merged_h; ++bh) {
        for (int bw = 0; bw < plan.merged_w; ++bw) {
            for (int i = 0; i < merge_size_; ++i) {
                for (int j = 0; j < merge_size_; ++j) {
                    perm_host.push_back((bh * merge_size_ + i) * plan.grid_w + (bw * merge_size_ + j));
                }
            }
        }
    }
    Tensor perm_dev = make_int_tensor(perm_host);

    ctx.memcpy_h2d(patch_in.data(), patch_rows_host.data(), patch_rows_host.size() * sizeof(bf16));
    ctx.memcpy_h2d(pos_dev.data(), plan.pos_embed.data(), plan.pos_embed.size() * sizeof(bf16));

    const bool capture_on = capture && capture->enabled;
    if (capture_on) {
        // Diagnostic-only capture: bound the host mirror to 64M floats (256 MB) so a
        // max-size real image (depth * n * hidden ~ 5 GB fp32) does not pre-reserve
        // gigabytes; vector growth handles the remainder when capture is enabled.
        constexpr size_t kMaxCaptureReserveFloats = 64u * 1024u * 1024u;
        capture->patch_tokens = n;
        capture->out_tokens = plan.out_tokens;
        capture->layer_out.clear();
        const size_t layer_floats = static_cast<size_t>(depth_) * static_cast<size_t>(n) *
                                    static_cast<size_t>(hidden);
        capture->layer_out.reserve(std::min(layer_floats, kMaxCaptureReserveFloats));
    }

    // ---- patch embedder: Linear + bilinear position embedding ----
    patch_proj_.forward(ctx, patch_in, h_a, n);
    ops::residual_add(ctx, h_a, pos_dev, n * hidden);
    if (capture_on) capture_tensor(ctx, h_a, capture->patch_embed);

    ops::layer_norm(ctx, h_a, *ln_pre_weight_, *ln_pre_bias_, layer_norm_eps_, normed, n, hidden);
    if (capture_on) capture_tensor(ctx, normed, capture->ln_pre);

    // Move into window order for every layer (HF keeps the window order through the stack).
    gather_rows(ctx, normed, state, static_cast<const int*>(window_index_dev.data()), n, hidden);

    const int* seg_start_dev = static_cast<const int*>(win_seg_start_dev.data());
    const int* seg_end_dev = static_cast<const int*>(win_seg_end_dev.data());
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim_));

    auto load_dyn_slot = [&](int layer_idx, int slot_idx) {
        const LayerWeights& src = layers_[static_cast<size_t>(layer_idx)];
        DynamicLayerSlot& sl = dyn_slots_[slot_idx];
        const uint8_t* base = static_cast<const uint8_t*>(dyn_host_slab_);
        (void)ctx.memcpy_h2d_async(sl.q_w.data(), base + src.dyn_q.byte_offset, src.dyn_q.byte_size);
        (void)ctx.memcpy_h2d_async(sl.k_w.data(), base + src.dyn_k.byte_offset, src.dyn_k.byte_size);
        (void)ctx.memcpy_h2d_async(sl.v_w.data(), base + src.dyn_v.byte_offset, src.dyn_v.byte_size);
        (void)ctx.memcpy_h2d_async(sl.proj_w.data(), base + src.dyn_proj.byte_offset, src.dyn_proj.byte_size);
        (void)ctx.memcpy_h2d_async(sl.fc1_w.data(), base + src.dyn_fc1.byte_offset, src.dyn_fc1.byte_size);
        (void)ctx.memcpy_h2d_async(sl.fc2_w.data(), base + src.dyn_fc2.byte_offset, src.dyn_fc2.byte_size);
    };

    for (int i = 0; i < depth_; ++i) {
        LayerWeights& lw = layers_[static_cast<size_t>(i)];
        DynamicLayerSlot* ds = nullptr;
        if (dynamic_layers_) {
            const int slot = i & 1;
            load_dyn_slot(i, slot);
            ds = &dyn_slots_[slot];
        }
        Linear& q_lin = ds ? ds->q_proj : lw.q_proj;
        Linear& k_lin = ds ? ds->k_proj : lw.k_proj;
        Linear& v_lin = ds ? ds->v_proj : lw.v_proj;
        Linear& p_lin = ds ? ds->proj : lw.proj;
        Linear& f1_lin = ds ? ds->fc1 : lw.fc1;
        Linear& f2_lin = ds ? ds->fc2 : lw.fc2;

        ops::layer_norm(ctx, state, *lw.norm1_weight, *lw.norm1_bias, layer_norm_eps_, normed, n, hidden);
        q_lin.forward(ctx, normed, q, n);
        ops::bias_add_inplace(ctx, q, *lw.q_bias, n, hidden);
        k_lin.forward(ctx, normed, k, n);
        ops::bias_add_inplace(ctx, k, *lw.k_bias, n, hidden);
        v_lin.forward(ctx, normed, v, n);
        ops::bias_add_inplace(ctx, v, *lw.v_bias, n, hidden);

        axial_rope_inplace(ctx, q, n, num_heads_, head_dim_,
                           static_cast<const int*>(pos_w_dev.data()),
                           static_cast<const int*>(pos_h_dev.data()), rope_theta_);
        axial_rope_inplace(ctx, k, n, num_heads_, head_dim_,
                           static_cast<const int*>(pos_w_dev.data()),
                           static_cast<const int*>(pos_h_dev.data()), rope_theta_);

        const int* use_start = lw.window ? seg_start_dev : static_cast<const int*>(full_seg_start_dev.data());
        const int* use_end = lw.window ? seg_end_dev : static_cast<const int*>(full_seg_end_dev.data());
        segment_attention(ctx, q, k, v, attn, n, num_heads_, head_dim_, use_start, use_end, attn_scale);

        p_lin.forward(ctx, attn, state_next, n);
        ops::bias_add_inplace(ctx, state_next, *lw.proj_bias, n, hidden);
        ops::residual_add(ctx, state, state_next, n * hidden);

        ops::layer_norm(ctx, state, *lw.norm2_weight, *lw.norm2_bias, layer_norm_eps_, normed, n, hidden);
        f1_lin.forward(ctx, normed, ffn, n);
        ops::bias_add_inplace(ctx, ffn, *lw.fc1_bias, n, inter);
        gelu_exact_inplace(ctx, ffn, n * inter);
        f2_lin.forward(ctx, ffn, state_next, n);
        ops::bias_add_inplace(ctx, state_next, *lw.fc2_bias, n, hidden);
        ops::residual_add(ctx, state, state_next, n * hidden);

        if (capture_on) {
            std::vector<float> layer_win;
            capture_tensor(ctx, state, layer_win);
            capture->layer_out.resize(capture->layer_out.size() + static_cast<size_t>(n) * hidden);
            float* dst = capture->layer_out.data() + (capture->layer_out.size() - static_cast<size_t>(n) * hidden);
            for (int token = 0; token < n; ++token) {
                // state holds window order; inverse_index maps raster token -> window slot.
                const float* src =
                    &layer_win[static_cast<size_t>(plan.inverse_index[static_cast<size_t>(token)]) * hidden];
                std::memcpy(dst + static_cast<size_t>(token) * hidden, src,
                            static_cast<size_t>(hidden) * sizeof(float));
            }
        }
    }

    // Back to raster order, final LayerNorm, pixel shuffle.
    gather_rows(ctx, state, h_a, static_cast<const int*>(inverse_index_dev.data()), n, hidden);
    ops::layer_norm(ctx, h_a, *ln_post_weight_, *ln_post_bias_, layer_norm_eps_, normed, n, hidden);
    if (capture_on) capture_tensor(ctx, normed, capture->ln_post);

    merge_pixel_shuffle(ctx, normed, merged, static_cast<const int*>(perm_dev.data()),
                        plan.out_tokens, hidden, merge_size_);
    if (capture_on) capture_tensor(ctx, merged, capture->merged);

    // Adapter (gelu -> linear -> gelu) and projection (no biases), then weightless RMSNorm.
    const int t = plan.out_tokens;
    adapter_fc1_.forward(ctx, merged, adapter1, t);
    gelu_exact_inplace(ctx, adapter1, t * projector_hidden_);
    if (capture_on) capture_tensor(ctx, adapter1, capture->adapter_fc1_gelu);
    adapter_fc2_.forward(ctx, adapter1, adapter2, t);
    gelu_exact_inplace(ctx, adapter2, t * projector_hidden_);
    if (capture_on) capture_tensor(ctx, adapter2, capture->adapter_fc2_gelu);
    projection_.forward(ctx, adapter2, projected, t);
    if (capture_on) capture_tensor(ctx, projected, capture->projection);
    ops::rms_norm_unweighted(ctx, projected, text_rms_norm_eps_, final_out, t, out_hidden_size_);
    if (capture_on) capture_tensor(ctx, final_out, capture->final_out);

    out.resize(static_cast<size_t>(t) * out_hidden_size_);
    ctx.memcpy_d2h(out.data(), final_out.data(), out.size() * sizeof(bf16));
    ctx.synchronize();

    if (out_tokens) *out_tokens = t;
    if (grid_h) *grid_h = plan.merged_h;
    if (grid_w) *grid_w = plan.merged_w;
    return true;
}

bool MuseGlimmerVisionEncoder::encode_image(const std::string& uri,
                                            VisionEncodeResult& out,
                                            std::string* error_message) {
    if (!loaded_ || !ctx_) {
        set_error(error_message, "MuseGlimmerVisionEncoder is not loaded");
        return false;
    }
    int width = 0;
    int height = 0;
    std::vector<uint8_t> rgb;
    if (!aila::vision::read_image_rgb(uri, width, height, rgb, error_message)) {
        return false;
    }
    std::vector<bf16> emb;
    int tokens = 0, gh = 0, gw = 0;
    if (!forward(rgb.data(), width, height, emb, &tokens, &gh, &gw, error_message)) {
        return false;
    }
    out.token_count = tokens;
    out.llm_grid_t = 1;
    out.llm_grid_h = gh;
    out.llm_grid_w = gw;
    out.embeddings = std::move(emb);
    return true;
}

bool MuseGlimmerVisionEncoder::encode_image(const ContentPart& part,
                                            VisionEncodeResult& out,
                                            std::string* error_message) {
    if (!loaded_ || !ctx_) {
        set_error(error_message, "MuseGlimmerVisionEncoder is not loaded");
        return false;
    }
    int width = 0;
    int height = 0;
    std::vector<uint8_t> rgb;
    if (!part.binary_data.empty()) {
        if (!aila::vision::read_image_rgb_from_memory(
                part.binary_data.data(), part.binary_data.size(),
                width, height, rgb, error_message)) {
            return false;
        }
    } else if (!aila::vision::read_image_rgb(part.uri, width, height, rgb, error_message)) {
        return false;
    }
    std::vector<bf16> emb;
    int tokens = 0, gh = 0, gw = 0;
    if (!forward(rgb.data(), width, height, emb, &tokens, &gh, &gw, error_message)) {
        return false;
    }
    out.token_count = tokens;
    out.llm_grid_t = 1;
    out.llm_grid_h = gh;
    out.llm_grid_w = gw;
    out.embeddings = std::move(emb);
    return true;
}

bool MuseGlimmerVisionEncoder::warmup(std::string* error_message) {
    if (!loaded_ || !ctx_) {
        set_error(error_message, "MuseGlimmerVisionEncoder is not loaded");
        return false;
    }
    constexpr int kSide = 256;
    std::vector<uint8_t> rgb(static_cast<size_t>(kSide) * kSide * 3, 128u);
    std::vector<bf16> emb;
    int tokens = 0, gh = 0, gw = 0;
    return forward(rgb.data(), kSide, kSide, emb, &tokens, &gh, &gw, error_message);
}

} // namespace vision
} // namespace aila
