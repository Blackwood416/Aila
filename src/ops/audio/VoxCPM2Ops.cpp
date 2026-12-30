#include "ops/audio/VoxCPM2Ops.hpp"

#include <sycl/sycl.hpp>
#include <cmath>
#include <stdexcept>

using bf16 = sycl::ext::oneapi::bfloat16;

namespace voxcpm2 {

void apply_long_rope(Context& ctx,
                     Tensor& q, Tensor& k,
                     int rows, int start_pos,
                     int num_heads_q, int num_kv_heads, int head_dim,
                     float theta,
                     const float* factors) {
  if (rows <= 0) return;
  const int half = head_dim / 2;
  auto* qp = q.data_as<bf16>();
  auto* kp = k.data_as<bf16>();
  const float scale = 1.0f;
  const size_t q_total = static_cast<size_t>(rows) * num_heads_q * half;
  const size_t k_total = static_cast<size_t>(rows) * num_kv_heads * half;
  ctx.queue().submit([&](sycl::handler& h) {
    h.parallel_for(sycl::range<1>(q_total), [=](sycl::id<1> idx) {
      const size_t i = idx[0];
      const int d = static_cast<int>(i % half);
      const size_t rest = i / half;
      const int head = static_cast<int>(rest % num_heads_q);
      const int row = static_cast<int>(rest / num_heads_q);
      const int pos = start_pos + row;
      const float inv_freq =
          1.0f / std::pow(theta, (2.0f * static_cast<float>(d)) /
                                     static_cast<float>(head_dim));
      const float angle = static_cast<float>(pos) / factors[d] * inv_freq;
      const float c = std::cos(angle) * scale;
      const float s = std::sin(angle) * scale;
      bf16* rowp = qp + (static_cast<size_t>(row) * num_heads_q + head) * head_dim;
      const float x1 = static_cast<float>(rowp[d]);
      const float x2 = static_cast<float>(rowp[d + half]);
      rowp[d] = bf16(x1 * c - x2 * s);
      rowp[d + half] = bf16(x2 * c + x1 * s);
    });
  });
  ctx.queue().submit([&](sycl::handler& h) {
    h.parallel_for(sycl::range<1>(k_total), [=](sycl::id<1> idx) {
      const size_t i = idx[0];
      const int d = static_cast<int>(i % half);
      const size_t rest = i / half;
      const int head = static_cast<int>(rest % num_kv_heads);
      const int row = static_cast<int>(rest / num_kv_heads);
      const int pos = start_pos + row;
      const float inv_freq =
          1.0f / std::pow(theta, (2.0f * static_cast<float>(d)) /
                                     static_cast<float>(head_dim));
      const float angle = static_cast<float>(pos) / factors[d] * inv_freq;
      const float c = std::cos(angle) * scale;
      const float s = std::sin(angle) * scale;
      bf16* rowp = kp + (static_cast<size_t>(row) * num_kv_heads + head) * head_dim;
      const float x1 = static_cast<float>(rowp[d]);
      const float x2 = static_cast<float>(rowp[d + half]);
      rowp[d] = bf16(x1 * c - x2 * s);
      rowp[d + half] = bf16(x2 * c + x1 * s);
    });
  });
}

void silu_bf16_inplace(Context& ctx, Tensor& x, int n) {
  if (n <= 0) return;
  auto* p = x.data_as<bf16>();
  ctx.queue().parallel_for(sycl::range<1>(static_cast<size_t>(n)), [=](sycl::id<1> id) {
    const float v = static_cast<float>(p[id[0]]);
    p[id[0]] = bf16(v / (1.0f + sycl::exp(-v)));
  });
}

void combine_by_row_mask_bf16(Context& ctx, Tensor& out,
                               const Tensor& a, const Tensor& b,
                               const Tensor& mask_a, const Tensor& mask_b,
                               int rows, int cols) {
  const int* ma = mask_a.data_as<int>();
  const int* mb = mask_b.data_as<int>();
  const bf16* ap = a.data_as<bf16>();
  const bf16* bp = b.data_as<bf16>();
  bf16* op = out.data_as<bf16>();
  const size_t total = static_cast<size_t>(rows) * cols;
  ctx.queue().parallel_for(sycl::range<1>(total), [=](sycl::id<1> id) {
    const int r = static_cast<int>(id[0] / cols);
    const int c = static_cast<int>(id[0] % cols);
    const float av = ma[r] ? static_cast<float>(ap[static_cast<size_t>(r) * cols + c]) : 0.0f;
    const float bv = mb[r] ? static_cast<float>(bp[static_cast<size_t>(r) * cols + c]) : 0.0f;
    op[id[0]] = bf16(av + bv);
  });
}

void multiply_by_row_mask_bf16(Context& ctx, Tensor& out,
                               const Tensor& x, const Tensor& mask,
                               int rows, int cols) {
  const int* m = mask.data_as<int>();
  const bf16* xp = x.data_as<bf16>();
  bf16* op = out.data_as<bf16>();
  const size_t total = static_cast<size_t>(rows) * cols;
  ctx.queue().parallel_for(sycl::range<1>(total), [=](sycl::id<1> id) {
    const int r = static_cast<int>(id[0] / cols);
    const int c = static_cast<int>(id[0] % cols);
    const float v = m[r] ? static_cast<float>(xp[static_cast<size_t>(r) * cols + c]) : 0.0f;
    op[id[0]] = bf16(v);
  });
}

void concat_columns_bf16(Context& ctx, Tensor& out,
                         const Tensor& a, const Tensor& b,
                         int rows, int a_cols, int b_cols) {
  const bf16* ap = a.data_as<bf16>();
  const bf16* bp = b.data_as<bf16>();
  bf16* op = out.data_as<bf16>();
  const int cols = a_cols + b_cols;
  const size_t total = static_cast<size_t>(rows) * cols;
  ctx.queue().parallel_for(sycl::range<1>(total), [=](sycl::id<1> id) {
    const int r = static_cast<int>(id[0] / cols);
    const int c = static_cast<int>(id[0] % cols);
    op[id[0]] = c < a_cols ? ap[static_cast<size_t>(r) * a_cols + c]
                           : bp[static_cast<size_t>(r) * b_cols + c - a_cols];
  });
}

void combine_two_bf16(Context& ctx, Tensor& out,
                      const Tensor& a, const Tensor& b, int n) {
  const bf16* ap = a.data_as<bf16>();
  const bf16* bp = b.data_as<bf16>();
  bf16* op = out.data_as<bf16>();
  ctx.queue().parallel_for(sycl::range<1>(static_cast<size_t>(n)), [=](sycl::id<1> id) {
    op[id[0]] = bf16(static_cast<float>(ap[id[0]]) + static_cast<float>(bp[id[0]]));
  });
}

void fsq_tanh_round_bf16(Context& ctx, Tensor& x, int n, float scale) {
  if (n <= 0) return;
  auto* p = x.data_as<bf16>();
  ctx.queue().parallel_for(sycl::range<1>(static_cast<size_t>(n)), [=](sycl::id<1> id) {
    const bf16 t = bf16(sycl::tanh(static_cast<float>(p[id[0]])));
    const bf16 scaled = bf16(static_cast<float>(t) * scale);
    const float rounded = sycl::rint(static_cast<float>(scaled));
    p[id[0]] = bf16(rounded / scale);
  });
}

void scale_bf16(Context& ctx, Tensor& x, int n, float scale) {
  if (n <= 0) return;
  auto* p = x.data_as<bf16>();
  ctx.queue().parallel_for(sycl::range<1>(static_cast<size_t>(n)), [=](sycl::id<1> id) {
    p[id[0]] = bf16(static_cast<float>(p[id[0]]) * scale);
  });
}

void transpose_2d_bf16(Context& ctx, Tensor& in, Tensor& out, int rows, int cols) {
  const bf16* src = in.data_as<bf16>();
  bf16* dst = out.data_as<bf16>();
  const size_t total = static_cast<size_t>(rows) * cols;
  ctx.queue().parallel_for(sycl::range<1>(total), [=](sycl::id<1> id) {
    const int r = static_cast<int>(id[0] / cols);
    const int c = static_cast<int>(id[0] % cols);
    dst[static_cast<size_t>(c) * rows + r] = src[id[0]];
  });
}

void euler_update_bf16(Context& ctx, Tensor& x, const Tensor& direction, float dt, int n) {
  bf16* xp = x.data_as<bf16>();
  const bf16* dp = direction.data_as<bf16>();
  ctx.queue().parallel_for(sycl::range<1>(static_cast<size_t>(n)), [=](sycl::id<1> id) {
    xp[id[0]] = bf16(static_cast<float>(xp[id[0]]) -
                     dt * static_cast<float>(dp[id[0]]));
  });
}

void pack_dit_sequence_bf16(Context& ctx, Tensor& out,
                            const Tensor& mu, const Tensor& t,
                            const Tensor& cond, const Tensor& x) {
  constexpr int kHidden = 1024;
  constexpr int kTotal = 11 * kHidden;
  const bf16* mp = mu.data_as<bf16>();
  const bf16* tp = t.data_as<bf16>();
  const bf16* cp = cond.data_as<bf16>();
  const bf16* xp = x.data_as<bf16>();
  bf16* op = out.data_as<bf16>();
  ctx.queue().parallel_for(sycl::range<1>(static_cast<size_t>(kTotal)), [=](sycl::id<1> id) {
    const int row = static_cast<int>(id[0] / kHidden);
    const int col = static_cast<int>(id[0] % kHidden);
    bf16 v;
    if (row < 2) {
      v = mp[static_cast<size_t>(row) * kHidden + col];
    } else if (row == 2) {
      v = tp[col];
    } else if (row < 7) {
      v = cp[static_cast<size_t>(row - 3) * kHidden + col];
    } else {
      v = xp[static_cast<size_t>(row - 7) * kHidden + col];
    }
    op[id[0]] = v;
  });
}

void pack_dit_sequence_pair_bf16(Context& ctx, Tensor& out,
                                 const Tensor& mu, const Tensor& t,
                                 const Tensor& cond, const Tensor& x) {
  constexpr int kHidden = 1024;
  constexpr int kRows = 22;
  const bf16* mp = mu.data_as<bf16>();
  const bf16* tp = t.data_as<bf16>();
  const bf16* cp = cond.data_as<bf16>();
  const bf16* xp = x.data_as<bf16>();
  bf16* op = out.data_as<bf16>();
  ctx.queue().parallel_for(sycl::range<1>(static_cast<size_t>(kRows) * kHidden),
                           [=](sycl::id<1> id) {
    const int row = static_cast<int>(id[0] / kHidden);
    const int col = static_cast<int>(id[0] % kHidden);
    const int branch = row / 11;
    const int r = row % 11;
    bf16 v;
    if (r < 2) {
      v = branch == 0 ? mp[static_cast<size_t>(r) * kHidden + col] : bf16(0.0f);
    } else if (r == 2) {
      v = tp[col];
    } else if (r < 7) {
      v = cp[static_cast<size_t>(r - 3) * kHidden + col];
    } else {
      v = xp[static_cast<size_t>(r - 7) * kHidden + col];
    }
    op[id[0]] = v;
  });
}

void fill_zero_bf16(Context& ctx, Tensor& x, int n) {
  auto* p = x.data_as<bf16>();
  ctx.queue().parallel_for(sycl::range<1>(static_cast<size_t>(n)), [=](sycl::id<1> id) {
    p[id[0]] = bf16(0.0f);
  });
}

void cfg_zero_star_bf16(Context& ctx, const Tensor& pos, const Tensor& neg,
                        Tensor& out, float cfg, int n) {
  if (n <= 0) return;
  const bf16* pp = pos.data_as<bf16>();
  const bf16* np = neg.data_as<bf16>();
  bf16* op = out.data_as<bf16>();
  constexpr int kWg = 256;
  ctx.queue().submit([&](sycl::handler& h) {
    sycl::local_accessor<float, 1> dots(sycl::range<1>(kWg), h);
    sycl::local_accessor<float, 1> norms(sycl::range<1>(kWg), h);
    h.parallel_for(sycl::nd_range<1>(kWg, kWg), [=](sycl::nd_item<1> it) {
      const int lid = static_cast<int>(it.get_local_linear_id());
      float dot_acc = 0.0f;
      float norm_acc = 0.0f;
      for (int i = lid; i < n; i += kWg) {
        const float p = static_cast<float>(pp[i]);
        const float q = static_cast<float>(np[i]);
        dot_acc += p * q;
        norm_acc += q * q;
      }
      dots[lid] = dot_acc;
      norms[lid] = norm_acc;
      for (int stride = kWg / 2; stride > 0; stride >>= 1) {
        sycl::group_barrier(it.get_group());
        if (lid < stride) {
          dots[lid] += dots[lid + stride];
          norms[lid] += norms[lid + stride];
        }
      }
      sycl::group_barrier(it.get_group());
      const float st = dots[0] / (norms[0] + 1e-8f);
      for (int i = lid; i < n; i += kWg) {
        const float p = static_cast<float>(pp[i]);
        const float q = static_cast<float>(np[i]);
        const float guided = q * st + cfg * (p - q * st);
        op[i] = bf16(guided);
      }
    });
  });
}

} // namespace voxcpm2
