#include "DFlash2L0Ops.hpp"
#include <sycl/ext/intel/esimd.hpp>
#include "DFlash2Ops.hpp"
#include <cmath>
#include <limits>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace ops {

namespace {

constexpr int kTopkChunkSize = 1024;

inline void l0_check(ze_result_t r, const char* what) {
    if (r != ZE_RESULT_SUCCESS) {
        std::ostringstream oss;
        oss << "DFlash2L0Ops: " << what << " failed (ze_result=0x" << std::hex << r << ")";
        throw std::runtime_error(oss.str());
    }
}

struct CachedL0Kernel {
    sycl::kernel_bundle<sycl::bundle_state::executable> bundle;
    sycl::kernel sk;
    ze_kernel_handle_t zk = nullptr;
};

struct KernelCacheKey {
    ze_context_handle_t zctx = nullptr;
    ze_device_handle_t zdev = nullptr;
    std::string name;
    bool operator==(const KernelCacheKey& o) const {
        return zctx == o.zctx && zdev == o.zdev && name == o.name;
    }
};

struct KernelCacheHash {
    size_t operator()(const KernelCacheKey& k) const {
        size_t h = std::hash<void*>{}(k.zctx);
        h ^= std::hash<void*>{}(k.zdev) + 0x9e3779b9 + (h << 6) + (h >> 2);
        h ^= std::hash<std::string>{}(k.name) + 0x9e3779b9 + (h << 6) + (h >> 2);
        return h;
    }
};

template <typename KernelT>
ze_kernel_handle_t get_or_load_l0_kernel(aurex::Context& actx, const char* name, uint32_t expected_args) {
    static std::mutex s_mu;
    static std::unordered_map<KernelCacheKey, std::unique_ptr<CachedL0Kernel>, KernelCacheHash> s_cache;
    KernelCacheKey key{actx.ze_context(), actx.ze_device(), name};
    std::lock_guard<std::mutex> lock(s_mu);
    auto it = s_cache.find(key);
    if (it != s_cache.end()) return it->second->zk;

    auto kid = sycl::get_kernel_id<KernelT>();
    auto bundle = sycl::get_kernel_bundle<sycl::bundle_state::executable>(
        actx.sycl_context(), {actx.sycl_device()}, {kid});
    auto sk = bundle.get_kernel(kid);
    ze_kernel_handle_t zk = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(sk);
    if (!zk) {
        throw std::runtime_error(std::string("DFlash2L0Ops: failed to extract ze_kernel for ") + name);
    }
    ze_kernel_properties_t props{ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES};
    l0_check(zeKernelGetProperties(zk, &props), "zeKernelGetProperties");
    if (props.numKernelArgs != expected_args) {
        std::ostringstream oss;
        oss << "DFlash2L0Ops: kernel ABI mismatch for " << name
            << ": got " << props.numKernelArgs << " args, expected " << expected_args;
        throw std::runtime_error(oss.str());
    }
    auto entry = std::make_unique<CachedL0Kernel>(CachedL0Kernel{std::move(bundle), std::move(sk), zk});
    auto* raw = entry.get();
    s_cache.emplace(std::move(key), std::move(entry));
    return raw->zk;
}

// --- 1. RMSNorm BF16 (WG=128, subgroup-16 reduction, 1 WG per row) ---
struct DFlash2RmsNormL0Kernel {
    const bf16* x;
    const bf16* w;
    bf16* out;
    int rows;
    int H;
    float eps;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> item) const {
        auto grp = item.get_group();
        auto sg = item.get_sub_group();
        auto smem_ptr = sycl::ext::oneapi::group_local_memory_for_overwrite<float[8]>(grp);
        float* smem = &((*smem_ptr)[0]);

        const int row = static_cast<int>(item.get_group(0));
        if (row >= rows) return;
        const int lid = static_cast<int>(item.get_local_id(0));
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());

        const bf16* xr = x + static_cast<size_t>(row) * static_cast<size_t>(H);
        bf16* yr = out + static_cast<size_t>(row) * static_cast<size_t>(H);

        float sum_sq = 0.0f;
        for (int d = lid; d < H; d += 128) {
            const float v = static_cast<float>(xr[d]);
            sum_sq = sycl::fma(v, v, sum_sq);
        }
        const float sg_sum = sycl::reduce_over_group(sg, sum_sq, sycl::plus<float>{});
        if (lane == 0) smem[sg_id] = sg_sum;
        sycl::group_barrier(grp);
        float total = (lid < 8) ? smem[lid] : 0.0f;
        if (sg_id == 0) {
            total = sycl::reduce_over_group(sg, total, sycl::plus<float>{});
            if (lane == 0) smem[0] = sycl::rsqrt(total / static_cast<float>(H) + eps);
        }
        sycl::group_barrier(grp);
        const float inv_rms = smem[0];
        for (int d = lid; d < H; d += 128) {
            yr[d] = bf16(static_cast<float>(xr[d]) * inv_rms * static_cast<float>(w[d]));
        }
    }
};

// --- 2. Fused Residual Add + RMSNorm BF16 (WG=128, subgroup-16) ---
struct DFlash2AddRmsNormL0Kernel {
    bf16* h_inout;
    const bf16* delta;
    const bf16* w;
    bf16* norm_out;
    int rows;
    int H;
    float eps;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> item) const {
        auto grp = item.get_group();
        auto sg = item.get_sub_group();
        auto smem_ptr = sycl::ext::oneapi::group_local_memory_for_overwrite<float[8]>(grp);
        float* smem = &((*smem_ptr)[0]);

        const int row = static_cast<int>(item.get_group(0));
        if (row >= rows) return;
        const int lid = static_cast<int>(item.get_local_id(0));
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());

        bf16* hr = h_inout + static_cast<size_t>(row) * static_cast<size_t>(H);
        const bf16* dr = delta + static_cast<size_t>(row) * static_cast<size_t>(H);
        bf16* nr = norm_out + static_cast<size_t>(row) * static_cast<size_t>(H);

        float sum_sq = 0.0f;
        for (int d = lid; d < H; d += 128) {
            const bf16 hv = bf16(static_cast<float>(hr[d]) + static_cast<float>(dr[d]));
            hr[d] = hv;
            const float vf = static_cast<float>(hv);
            sum_sq = sycl::fma(vf, vf, sum_sq);
        }
        const float sg_sum = sycl::reduce_over_group(sg, sum_sq, sycl::plus<float>{});
        if (lane == 0) smem[sg_id] = sg_sum;
        sycl::group_barrier(grp);
        float total = (lid < 8) ? smem[lid] : 0.0f;
        if (sg_id == 0) {
            total = sycl::reduce_over_group(sg, total, sycl::plus<float>{});
            if (lane == 0) smem[0] = sycl::rsqrt(total / static_cast<float>(H) + eps);
        }
        sycl::group_barrier(grp);
        const float inv_rms = smem[0];
        for (int d = lid; d < H; d += 128) {
            nr[d] = bf16(static_cast<float>(hr[d]) * inv_rms * static_cast<float>(w[d]));
        }
    }
};

// --- 3. Grouped Causal Dynamic Depthwise Conv ---
struct DFlash2GroupedConvL0Kernel {
    const bf16* hidden;
    const bf16* delta;
    const bf16* base;
    bf16* out;
    int rows;
    int H;
    int block_size;
    int taps;
    int group_size;
    int side;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> item) const {
        const size_t total = static_cast<size_t>(rows) * static_cast<size_t>(H);
        const size_t idx = item.get_global_id(0);
        if (idx >= total) return;
        const int num_groups = H / group_size;
        const int row = static_cast<int>(idx / static_cast<size_t>(H));
        const int col = static_cast<int>(idx % static_cast<size_t>(H));
        const int g = col / group_size;
        const int pos = row % block_size;

        const size_t delta_side_base =
            (static_cast<size_t>(row) * 2u + static_cast<size_t>(side)) *
            static_cast<size_t>(taps) * static_cast<size_t>(num_groups);
        const size_t base_side_offset =
            static_cast<size_t>(side) * static_cast<size_t>(taps) * static_cast<size_t>(H);

        float acc = 0.0f;
        for (int tap = 0; tap < taps; ++tap) {
            const float b = static_cast<float>(
                base[base_side_offset + static_cast<size_t>(tap) * static_cast<size_t>(H) + col]);
            const float d = static_cast<float>(
                delta[delta_side_base + static_cast<size_t>(tap) * static_cast<size_t>(num_groups) + g]);
            const float coef = b + d;
            if (tap == 0) {
                acc = sycl::fma(coef, static_cast<float>(hidden[idx]), acc);
            } else if (pos >= tap) {
                const float x_prev = static_cast<float>(
                    hidden[static_cast<size_t>(row - tap) * static_cast<size_t>(H) + col]);
                acc = sycl::fma(coef, x_prev, acc);
            }
        }
        out[idx] = bf16(acc);
    }
};

// --- 4. Per-head RMSNorm + 1D NeoX RoPE reading *d_prefix_len ---
struct DFlash2HeadRmsNormRopeCtrlL0Kernel {
    const bf16* src;
    const bf16* norm_weight;
    bf16* dst;
    const int32_t* d_prefix_len;
    int rows;
    int num_heads;
    int head_dim;
    float rope_theta;
    float eps;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> item) const {
        auto grp = item.get_group();
        auto sg = item.get_sub_group();
        auto smem_ptr = sycl::ext::oneapi::group_local_memory_for_overwrite<float[8]>(grp);
        float* smem = &((*smem_ptr)[0]);

        const size_t group = item.get_group(0);
        const int lid = static_cast<int>(item.get_local_id(0));
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int row = static_cast<int>(group / static_cast<size_t>(num_heads));
        if (row >= rows) return;
        const int start_pos = d_prefix_len[0];
        const int pos = start_pos + row;
        const int half = head_dim / 2;

        const bf16* x_row = src + group * static_cast<size_t>(head_dim);
        bf16* y_row = dst + group * static_cast<size_t>(head_dim);

        float sum_sq = 0.0f;
        for (int d = lid; d < head_dim; d += 128) {
            const float v = static_cast<float>(x_row[d]);
            sum_sq = sycl::fma(v, v, sum_sq);
        }
        const float sg_sum = sycl::reduce_over_group(sg, sum_sq, sycl::plus<float>{});
        if (lane == 0) smem[sg_id] = sg_sum;
        sycl::group_barrier(grp);
        float total = (lid < 8) ? smem[lid] : 0.0f;
        if (sg_id == 0) {
            total = sycl::reduce_over_group(sg, total, sycl::plus<float>{});
            if (lane == 0) smem[0] = sycl::rsqrt(total / static_cast<float>(head_dim) + eps);
        }
        sycl::group_barrier(grp);
        const float inv_rms = smem[0];
        const float log_theta = sycl::log(rope_theta);

        for (int i = lid; i < half; i += 128) {
            const float n0 = static_cast<float>(bf16(
                static_cast<float>(x_row[i]) * inv_rms * static_cast<float>(norm_weight[i])));
            const float n1 = static_cast<float>(bf16(
                static_cast<float>(x_row[i + half]) * inv_rms * static_cast<float>(norm_weight[i + half])));
            const float inv_freq = sycl::exp(-log_theta * (2.0f * static_cast<float>(i) / static_cast<float>(head_dim)));
            const float angle = static_cast<float>(pos) * inv_freq;
            const float c = sycl::cos(angle);
            const float s = sycl::sin(angle);
            y_row[i] = bf16(n0 * c - n1 * s);
            y_row[i + half] = bf16(n1 * c + n0 * s);
        }
    }
};

// --- 5. GQA Block Attention reading *d_prefix_len (fast subgroup-16 reduction!) ---
struct DFlash2BlockAttentionCtrlL0Kernel {
    const bf16* q;
    const bf16* k_cur;
    const bf16* v_cur;
    const bf16* k_cache;
    const bf16* v_cache;
    bf16* out;
    const int32_t* d_prefix_len;
    int block_size;
    int kv_capacity;
    int num_heads;
    int num_kv_heads;
    int head_dim;
    int is_causal;
    int sliding_window;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> item) const {
        auto grp = item.get_group();
        auto sg = item.get_sub_group();
        auto smem_ptr = sycl::ext::oneapi::group_local_memory_for_overwrite<float[8]>(grp);
        float* smem = &((*smem_ptr)[0]);

        const size_t group = item.get_group(0);
        const int lid = static_cast<int>(item.get_local_id(0));
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());

        const int q_idx = static_cast<int>(group / static_cast<size_t>(num_heads));
        const int h = static_cast<int>(group % static_cast<size_t>(num_heads));
        const int gqa_rep = num_heads / num_kv_heads;
        const int kh = h / gqa_rep;
        const int prefix_len = d_prefix_len[0];
        const int q_pos = prefix_len + q_idx;
        const float scale = sycl::rsqrt(static_cast<float>(head_dim));

        const bf16* q_ptr = q + group * static_cast<size_t>(head_dim);
        bf16* out_ptr = out + group * static_cast<size_t>(head_dim);

        float q0 = (lid < head_dim) ? static_cast<float>(q_ptr[lid]) : 0.0f;
        float q1 = (lid + 128 < head_dim) ? static_cast<float>(q_ptr[lid + 128]) : 0.0f;
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        float m_val = -1e30f;
        float l_val = 0.0f;

        int kv_start = 0;
        if (sliding_window > 0) {
            const int win_min = q_pos - sliding_window + 1;
            if (win_min > kv_start) kv_start = win_min;
        }
        const int block_end = is_causal ? (q_idx + 1) : block_size;
        const int prefix_count = (prefix_len > kv_start) ? (prefix_len - kv_start) : 0;
        const int total_steps = prefix_count + block_end;

        for (int step = 0; step < total_steps; ++step) {
            const bf16* k_ptr = nullptr;
            const bf16* v_ptr = nullptr;
            if (step < prefix_count) {
                const int kv_pos = kv_start + step;
                const int slot = kv_pos % kv_capacity;
                const size_t off = (static_cast<size_t>(slot) * static_cast<size_t>(num_kv_heads) + kh) *
                                   static_cast<size_t>(head_dim);
                k_ptr = k_cache + off;
                v_ptr = v_cache + off;
            } else {
                const int b_idx = step - prefix_count;
                const size_t off = (static_cast<size_t>(b_idx) * static_cast<size_t>(num_kv_heads) + kh) *
                                   static_cast<size_t>(head_dim);
                k_ptr = k_cur + off;
                v_ptr = v_cur + off;
            }

            float dot = 0.0f;
            if (lid < head_dim) dot = sycl::fma(q0, static_cast<float>(k_ptr[lid]), dot);
            if (lid + 128 < head_dim) dot = sycl::fma(q1, static_cast<float>(k_ptr[lid + 128]), dot);
            const float sg_dot = sycl::reduce_over_group(sg, dot, sycl::plus<float>{});
            if (lane == 0) smem[sg_id] = sg_dot;
            sycl::group_barrier(grp);
            // Every thread reads the 8 subgroup partials directly (only 1 barrier per KV token instead of 8!)
            float total_dot = smem[0] + smem[1] + smem[2] + smem[3] +
                              smem[4] + smem[5] + smem[6] + smem[7];
            const float score = total_dot * scale;
            const float new_m = sycl::fmax(m_val, score);
            const float exp_old = sycl::exp(m_val - new_m);
            const float exp_cur = sycl::exp(score - new_m);
            l_val = l_val * exp_old + exp_cur;
            if (lid < head_dim) {
                acc0 = acc0 * exp_old + exp_cur * static_cast<float>(v_ptr[lid]);
            }
            if (lid + 128 < head_dim) {
                acc1 = acc1 * exp_old + exp_cur * static_cast<float>(v_ptr[lid + 128]);
            }
            m_val = new_m;
            sycl::group_barrier(grp);
        }

        const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
        if (lid < head_dim) out_ptr[lid] = bf16(acc0 * inv_l);
        if (lid + 128 < head_dim) out_ptr[lid + 128] = bf16(acc1 * inv_l);
    }
};

// --- 6 & 7. Row-wise Top-K Stage 1 & Stage 2 ---
constexpr int kL0TopkChunkSize = 4096;

struct DFlash2TopKStage1L0Kernel {
    const bf16* logits;
    float* scratch_vals;
    int32_t* scratch_ids;
    int rows;
    int vocab_size;
    int k;
    int num_chunks;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> item) const {
        auto grp = item.get_group();
        auto sg = item.get_sub_group();
        auto sm_val_ptr = sycl::ext::oneapi::group_local_memory_for_overwrite<float[16]>(grp);
        auto sm_id_ptr = sycl::ext::oneapi::group_local_memory_for_overwrite<int32_t[16]>(grp);
        auto sm_win_ptr = sycl::ext::oneapi::group_local_memory_for_overwrite<int32_t[2]>(grp);
        float* sm_val = &((*sm_val_ptr)[0]);
        int32_t* sm_id = &((*sm_id_ptr)[0]);
        int32_t* sm_win = &((*sm_win_ptr)[0]);

        const int group = static_cast<int>(item.get_group(0));
        const int row = group / num_chunks;
        if (row >= rows) return;
        const int chunk = group % num_chunks;
        const int lid = static_cast<int>(item.get_local_id(0));
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int base_col = chunk * kL0TopkChunkSize;
        const bf16* row_logits = logits + static_cast<size_t>(row) * static_cast<size_t>(vocab_size);

        constexpr int kPerThread = kL0TopkChunkSize / 256;
        float v[kPerThread];
        int32_t id[kPerThread];
#pragma unroll
        for (int j = 0; j < kPerThread; ++j) {
            const int col = base_col + lid + j * 256;
            if (col < vocab_size) {
                v[j] = static_cast<float>(row_logits[col]);
                id[j] = col;
            } else {
                v[j] = -3.4e38f;
                id[j] = vocab_size;
            }
        }

        const size_t out_off = (static_cast<size_t>(row) * static_cast<size_t>(num_chunks) +
                                static_cast<size_t>(chunk)) * static_cast<size_t>(k);

        for (int t = 0; t < k; ++t) {
            float best_v = -3.4e38f;
            int32_t best_id = vocab_size;
#pragma unroll
            for (int j = 0; j < kPerThread; ++j) {
                if (v[j] > best_v || (v[j] == best_v && id[j] < best_id)) {
                    best_v = v[j];
                    best_id = id[j];
                }
            }
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                const float ov = sycl::permute_group_by_xor(sg, best_v, off);
                const int32_t oi = sycl::permute_group_by_xor(sg, best_id, off);
                if (ov > best_v || (ov == best_v && oi < best_id)) {
                    best_v = ov;
                    best_id = oi;
                }
            }
            if (lane == 0) {
                sm_val[sg_id] = best_v;
                sm_id[sg_id] = best_id;
            }
            sycl::group_barrier(grp);
            if (sg_id == 0) {
                float sv = sm_val[lane];
                int32_t si = sm_id[lane];
#pragma unroll
                for (int off = 8; off > 0; off >>= 1) {
                    const float ov = sycl::permute_group_by_xor(sg, sv, off);
                    const int32_t oi = sycl::permute_group_by_xor(sg, si, off);
                    if (ov > sv || (ov == sv && oi < si)) {
                        sv = ov;
                        si = oi;
                    }
                }
                if (lane == 0) {
                    sm_win[t & 1] = si;
                    scratch_vals[out_off + t] = sv;
                    scratch_ids[out_off + t] = si;
                }
            }
            sycl::group_barrier(grp);
            const int32_t win_id = sm_win[t & 1];
#pragma unroll
            for (int j = 0; j < kPerThread; ++j) {
                if (id[j] == win_id) {
                    v[j] = -3.4e38f;
                }
            }
        }
    }
};

struct DFlash2TopKStage2L0Kernel {
    float* scratch_vals;
    int32_t* scratch_ids;
    int32_t* out_ids_dev;
    float* out_vals_dev;
    int rows;
    int vocab_size;
    int k;
    int num_chunks;
    float output_multiplier;
    float softcap;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> item) const {
        auto grp = item.get_group();
        auto sg = item.get_sub_group();
        auto sm_val_ptr = sycl::ext::oneapi::group_local_memory_for_overwrite<float[16]>(grp);
        auto sm_id_ptr = sycl::ext::oneapi::group_local_memory_for_overwrite<int32_t[16]>(grp);
        auto sm_win_ptr = sycl::ext::oneapi::group_local_memory_for_overwrite<int32_t[2]>(grp);
        float* sm_val = &((*sm_val_ptr)[0]);
        int32_t* sm_id = &((*sm_id_ptr)[0]);
        int32_t* sm_win = &((*sm_win_ptr)[0]);

        const int row = static_cast<int>(item.get_group(0));
        if (row >= rows) return;
        const int lid = static_cast<int>(item.get_local_id(0));
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int n_cand = num_chunks * k;
        float* rv = scratch_vals + static_cast<size_t>(row) * static_cast<size_t>(n_cand);
        int32_t* ri = scratch_ids + static_cast<size_t>(row) * static_cast<size_t>(n_cand);

        for (int t = 0; t < k; ++t) {
            float best_v = -3.4e38f;
            int32_t best_id = vocab_size;
            int best_pos = -1;
            for (int idx = lid; idx < n_cand; idx += 256) {
                const float cv = rv[idx];
                const int32_t ci = ri[idx];
                if (cv > best_v || (cv == best_v && ci < best_id)) {
                    best_v = cv;
                    best_id = ci;
                    best_pos = idx;
                }
            }
            float sg_v = best_v;
            int32_t sg_i = best_id;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                const float ov = sycl::permute_group_by_xor(sg, sg_v, off);
                const int32_t oi = sycl::permute_group_by_xor(sg, sg_i, off);
                if (ov > sg_v || (ov == sg_v && oi < sg_i)) {
                    sg_v = ov;
                    sg_i = oi;
                }
            }
            if (lane == 0) {
                sm_val[sg_id] = sg_v;
                sm_id[sg_id] = sg_i;
            }
            sycl::group_barrier(grp);
            if (sg_id == 0) {
                float sv = sm_val[lane];
                int32_t si = sm_id[lane];
#pragma unroll
                for (int off = 8; off > 0; off >>= 1) {
                    const float ov = sycl::permute_group_by_xor(sg, sv, off);
                    const int32_t oi = sycl::permute_group_by_xor(sg, si, off);
                    if (ov > sv || (ov == sv && oi < si)) {
                        sv = ov;
                        si = oi;
                    }
                }
                if (lane == 0) {
                    sm_win[t & 1] = si;
                    float x = sv * output_multiplier;
                    if (softcap > 0.0f) {
                        x = sycl::tanh(x / softcap) * softcap;
                    }
                    out_ids_dev[static_cast<size_t>(row) * static_cast<size_t>(k) + t] = si;
                    out_vals_dev[static_cast<size_t>(row) * static_cast<size_t>(k) + t] = x;
                }
            }
            sycl::group_barrier(grp);
            const int32_t win_id = sm_win[t & 1];
            if (best_pos >= 0 && best_id == win_id) {
                rv[best_pos] = -3.4e38f;
            }
            sycl::group_barrier(grp);
        }
    }
};


// --- 8. Elementwise SwiGLU (silu(gate) * up) ---
struct DFlash2SwiGluL0Kernel {
    const bf16* gate;
    const bf16* up;
    bf16* out;
    int total;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> item) const {
        const int idx = static_cast<int>(item.get_global_id(0));
        if (idx >= total) return;
        const float g = static_cast<float>(gate[idx]);
        const float u = static_cast<float>(up[idx]);
        const float silu = g / (1.0f + sycl::exp(-g));
        out[idx] = bf16(silu * u);
    }
};


// --- 9. Single-pass ESIMD 7-row / 8-row W8A16 (I8, gs=64, K%256==0) LM Head ---
namespace esimd = sycl::ext::intel::esimd;
template <typename T, int N>
using df2_esimd_simd = sycl::ext::intel::esimd::simd<T, N>;

constexpr int kDf2LmHeadW8WG = 64;

template <bool ScaleBf16, int StaticRows>
struct DFlash2LmHeadW8A16EsimdKernel {
    const int8_t* W_q;
    const void* scales;
    const bf16* X;
    bf16* Y;
    int N;
    int K;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const int n = static_cast<int>(it.get_global_linear_id());
        if (n >= N) return;

        const int num_groups = K >> 6;
        const int8_t* w_row = W_q + static_cast<size_t>(n) * static_cast<size_t>(K);
        const size_t s_off = static_cast<size_t>(n) * static_cast<size_t>(num_groups);

        constexpr esimd::properties props_w64{
            esimd::alignment<64>,
            esimd::cache_hint_L1<esimd::cache_hint::streaming>,
            esimd::cache_hint_L2<esimd::cache_hint::uncached>};
        constexpr esimd::properties props_x64{
            esimd::alignment<64>,
            esimd::cache_hint_L1<esimd::cache_hint::cached>,
            esimd::cache_hint_L2<esimd::cache_hint::cached>};
        constexpr esimd::properties props_s16{
            esimd::alignment<16>,
            esimd::cache_hint_L1<esimd::cache_hint::streaming>,
            esimd::cache_hint_L2<esimd::cache_hint::cached>};
        constexpr esimd::properties props_s8{
            esimd::alignment<8>,
            esimd::cache_hint_L1<esimd::cache_hint::streaming>,
            esimd::cache_hint_L2<esimd::cache_hint::cached>};

        df2_esimd_simd<float, 32> acc[StaticRows];
#pragma unroll
        for (int r = 0; r < StaticRows; ++r) acc[r] = 0.0f;

        auto load_w256 = [&](int k) SYCL_ESIMD_FUNCTION -> df2_esimd_simd<int8_t, 256> {
            auto u = esimd::block_load<uint32_t, 64>(
                reinterpret_cast<const uint32_t*>(w_row + k), props_w64);
            return u.template bit_cast_view<int8_t>().read();
        };
        auto load_s4 = [&](int g) SYCL_ESIMD_FUNCTION -> df2_esimd_simd<float, 4> {
            if constexpr (ScaleBf16) {
                return esimd::convert<float>(esimd::block_load<bf16, 4>(
                    static_cast<const bf16*>(scales) + s_off + g, props_s8));
            } else {
                return esimd::block_load<float, 4>(
                    static_cast<const float*>(scales) + s_off + g, props_s16);
            }
        };

        auto process_256 = [&](df2_esimd_simd<int8_t, 256>& w256, int k_base,
                               const df2_esimd_simd<float, 4>& sc4) SYCL_ESIMD_FUNCTION {
#pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                const int k = k_base + (sub << 6);
                const float s0 = sc4[sub];
                df2_esimd_simd<float, 32> w_lo = esimd::convert<float>(w256.template select<32, 1>(sub * 64).read()) * s0;
                df2_esimd_simd<float, 32> w_hi = esimd::convert<float>(w256.template select<32, 1>(sub * 64 + 32).read()) * s0;
                // Stream X one row at a time from L1 cache to keep GRF footprint < 64 registers (zero spill!)
#pragma unroll
                for (int r = 0; r < StaticRows; ++r) {
                    df2_esimd_simd<bf16, 64> xr = esimd::block_load<bf16, 64>(
                        X + static_cast<size_t>(r) * static_cast<size_t>(K) + k, props_x64);
                    df2_esimd_simd<float, 32> xl = esimd::convert<float>(xr.template select<32, 1>(0).read());
                    df2_esimd_simd<float, 32> xh = esimd::convert<float>(xr.template select<32, 1>(32).read());
                    acc[r] += w_lo * xl;
                    acc[r] += w_hi * xh;
                }
            }
        };

        const int n256 = K >> 8;
        df2_esimd_simd<int8_t, 256> w_cur = load_w256(0);
        df2_esimd_simd<float, 4> s_cur = load_s4(0);
        for (int b = 0; b < n256 - 1; ++b) {
            df2_esimd_simd<int8_t, 256> w_nxt = load_w256((b + 1) << 8);
            df2_esimd_simd<float, 4> s_nxt = load_s4((b + 1) << 2);
            process_256(w_cur, b << 8, s_cur);
            w_cur = w_nxt;
            s_cur = s_nxt;
        }
        process_256(w_cur, (n256 - 1) << 8, s_cur);

#pragma unroll
        for (int r = 0; r < StaticRows; ++r) {
            df2_esimd_simd<float, 16> s16 = acc[r].template select<16, 1>(0) + acc[r].template select<16, 1>(16);
            df2_esimd_simd<float, 8> s8 = s16.template select<8, 1>(0) + s16.template select<8, 1>(8);
            df2_esimd_simd<float, 4> s4 = s8.template select<4, 1>(0) + s8.template select<4, 1>(4);
            df2_esimd_simd<float, 2> s2 = s4.template select<2, 1>(0) + s4.template select<2, 1>(2);
            Y[static_cast<size_t>(r) * static_cast<size_t>(N) + n] = bf16(s2[0] + s2[1]);
        }
    }
};


// --- 9b. Single-pass ESIMD 8-row NF4 (std map, gs=64, K%256==0) GEMV & Gate+Up+SwiGLU ---
inline constexpr float kDf2Nf4Map[16] = {
    -1.0f, -0.6961928009986877f, -0.5250730514526367f, -0.39491748809814453f,
    -0.28444138169288635f, -0.18477343022823334f, -0.09105003625154495f, 0.0f,
    0.07958029955625534f, 0.16093020141124725f, 0.24611230194568634f, 0.33791524171829224f,
    0.44070982933044434f, 0.5626170039176941f, 0.7229568362236023f, 1.0f,
};
constexpr int kDf2Nf4LutBytes = 1024;

SYCL_ESIMD_FUNCTION inline float df2_reduce_simd32(df2_esimd_simd<float, 32> v) {
    df2_esimd_simd<float, 16> s16 = v.template select<16, 1>(0) + v.template select<16, 1>(16);
    df2_esimd_simd<float, 8>  s8  = s16.template select<8, 1>(0) + s16.template select<8, 1>(8);
    df2_esimd_simd<float, 4>  s4  = s8.template select<4, 1>(0) + s8.template select<4, 1>(4);
    return (s4[0] + s4[1]) + (s4[2] + s4[3]);
}

template <int RowsPerWG, int KSplit, bool ScaleBf16>
struct DFlash2Nf4GemvR8EsimdKernel {
    const uint8_t* W_packed;
    const void* scales;
    const bf16* X;
    bf16* Y;
    int N;
    int K;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr int kStaticRows = 8;
        constexpr int kWgThreads = RowsPerWG * KSplit;
        constexpr int kSlmBytes = kDf2Nf4LutBytes + (KSplit > 1 ? kWgThreads * kStaticRows * 4 : 0);
        esimd::slm_init<kSlmBytes>();

        const int lid = static_cast<int>(it.get_local_linear_id());
        for (int b = lid; b < 256; b += kWgThreads) {
            const uint16_t u0 = sycl::bit_cast<uint16_t>(sycl::half(kDf2Nf4Map[(b >> 4) & 0xF]));
            const uint16_t u1 = sycl::bit_cast<uint16_t>(sycl::half(kDf2Nf4Map[b & 0xF]));
            esimd::slm_scalar_store<uint32_t>(
                b * 4, static_cast<uint32_t>(u0) | (static_cast<uint32_t>(u1) << 16));
        }
        esimd::barrier();

        const int local_row = lid / KSplit;
        const int k_tid = lid % KSplit;
        const int n = static_cast<int>(it.get_group(0)) * RowsPerWG + local_row;
        const bool valid_row = (n < N);
        if constexpr (KSplit == 1) {
            if (!valid_row) return;
        }

        const int half_k = K >> 1;
        const int num_groups = K >> 6;
        const uint8_t* w_row = W_packed + static_cast<size_t>(n) * static_cast<size_t>(half_k);
        const size_t s_off = static_cast<size_t>(n) * static_cast<size_t>(num_groups);

        constexpr esimd::properties props_w64{
            esimd::alignment<64>,
            esimd::cache_hint_L1<esimd::cache_hint::streaming>,
            esimd::cache_hint_L2<esimd::cache_hint::uncached>};
        constexpr esimd::properties props_x64{
            esimd::alignment<64>,
            esimd::cache_hint_L1<esimd::cache_hint::cached>,
            esimd::cache_hint_L2<esimd::cache_hint::cached>};
        constexpr esimd::properties props_s{
            esimd::alignment<8>,
            esimd::cache_hint_L1<esimd::cache_hint::cached>,
            esimd::cache_hint_L2<esimd::cache_hint::cached>};

        auto load_w128 = [&](int k) SYCL_ESIMD_FUNCTION -> df2_esimd_simd<uint8_t, 128> {
            auto u = esimd::block_load<uint32_t, 32>(
                reinterpret_cast<const uint32_t*>(w_row + (k >> 1)), props_w64);
            return u.template bit_cast_view<uint8_t>().read();
        };
        auto load_s4 = [&](int g) SYCL_ESIMD_FUNCTION -> df2_esimd_simd<float, 4> {
            if constexpr (ScaleBf16) {
                return esimd::convert<float>(esimd::block_load<bf16, 4>(
                    static_cast<const bf16*>(scales) + s_off + g, props_s));
            } else {
                return esimd::block_load<float, 4>(
                    static_cast<const float*>(scales) + s_off + g, props_s);
            }
        };

        df2_esimd_simd<float, 32> acc[kStaticRows];
#pragma unroll
        for (int r = 0; r < kStaticRows; ++r) acc[r] = 0.0f;

        auto process_256 = [&](df2_esimd_simd<uint8_t, 128>& wb, int k_base,
                               const df2_esimd_simd<float, 4>& sc4) SYCL_ESIMD_FUNCTION {
#pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                const int k = k_base + (sub << 6);
                const float sc = sc4[sub];
                df2_esimd_simd<uint32_t, 32> off =
                    esimd::convert<uint32_t>(wb.template select<32, 1>(sub * 32).read()) << 2;
                df2_esimd_simd<uint32_t, 32> pairs = esimd::slm_gather<uint32_t, 32>(off);
                auto w_h64 = pairs.template bit_cast_view<sycl::half>();
                df2_esimd_simd<float, 32> w_lo = esimd::convert<float>(w_h64.template select<32, 1>(0).read()) * sc;
                df2_esimd_simd<float, 32> w_hi = esimd::convert<float>(w_h64.template select<32, 1>(32).read()) * sc;
#pragma unroll
                for (int r = 0; r < kStaticRows; ++r) {
                    df2_esimd_simd<bf16, 64> x64 = esimd::block_load<bf16, 64>(
                        X + static_cast<size_t>(r) * static_cast<size_t>(K) + k, props_x64);
                    df2_esimd_simd<float, 32> x_lo = esimd::convert<float>(x64.template select<32, 1>(0).read());
                    df2_esimd_simd<float, 32> x_hi = esimd::convert<float>(x64.template select<32, 1>(32).read());
                    acc[r] += w_lo * x_lo;
                    acc[r] += w_hi * x_hi;
                }
            }
        };

        const int total_blks = K >> 8;
        const int b_per_t = (total_blks + KSplit - 1) / KSplit;
        const int b_start = k_tid * b_per_t;
        const int b_end = (b_start + b_per_t < total_blks) ? (b_start + b_per_t) : total_blks;

        if (valid_row && b_start < b_end) {
            auto w_cur = load_w128(b_start << 8);
            auto s_cur = load_s4(b_start << 2);
            for (int b = b_start; b < b_end - 1; ++b) {
                auto w_nxt = load_w128((b + 1) << 8);
                auto s_nxt = load_s4((b + 1) << 2);
                process_256(w_cur, b << 8, s_cur);
                w_cur = w_nxt;
                s_cur = s_nxt;
            }
            process_256(w_cur, (b_end - 1) << 8, s_cur);
        }

        float sums[kStaticRows];
#pragma unroll
        for (int r = 0; r < kStaticRows; ++r) {
            sums[r] = df2_reduce_simd32(acc[r]);
        }

        if constexpr (KSplit == 1) {
#pragma unroll
            for (int r = 0; r < kStaticRows; ++r) {
                Y[static_cast<size_t>(r) * static_cast<size_t>(N) + n] = bf16(sums[r]);
            }
        } else {
#pragma unroll
            for (int r = 0; r < kStaticRows; ++r) {
                esimd::slm_scalar_store<float>(kDf2Nf4LutBytes + (lid * kStaticRows + r) * 4, sums[r]);
            }
            esimd::barrier();
            if (valid_row && k_tid == 0) {
#pragma unroll
                for (int r = 0; r < kStaticRows; ++r) {
                    float total = sums[r];
#pragma unroll
                    for (int t = 1; t < KSplit; ++t) {
                        total += esimd::slm_scalar_load<float>(
                            kDf2Nf4LutBytes + ((local_row * KSplit + t) * kStaticRows + r) * 4);
                    }
                    Y[static_cast<size_t>(r) * static_cast<size_t>(N) + n] = bf16(total);
                }
            }
        }
    }
};

template <int RowsPerWG, bool ScaleBf16>
struct DFlash2Nf4GateUpSwiGluR8EsimdKernel {
    const uint8_t* W_packed;
    const void* scales;
    const bf16* X;
    bf16* Y;
    int ff_dim;
    int K;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr int kStaticRows = 8;
        esimd::slm_init<kDf2Nf4LutBytes>();

        const int lid = static_cast<int>(it.get_local_linear_id());
        for (int b = lid; b < 256; b += RowsPerWG) {
            const uint16_t u0 = sycl::bit_cast<uint16_t>(sycl::half(kDf2Nf4Map[(b >> 4) & 0xF]));
            const uint16_t u1 = sycl::bit_cast<uint16_t>(sycl::half(kDf2Nf4Map[b & 0xF]));
            esimd::slm_scalar_store<uint32_t>(
                b * 4, static_cast<uint32_t>(u0) | (static_cast<uint32_t>(u1) << 16));
        }
        esimd::barrier();

        const int n = static_cast<int>(it.get_group(0)) * RowsPerWG + lid;
        if (n >= ff_dim) return;

        const int half_k = K >> 1;
        const int num_groups = K >> 6;
        const int total_blks = K >> 8;

        constexpr esimd::properties props_w64{
            esimd::alignment<64>,
            esimd::cache_hint_L1<esimd::cache_hint::streaming>,
            esimd::cache_hint_L2<esimd::cache_hint::uncached>};
        constexpr esimd::properties props_x64{
            esimd::alignment<64>,
            esimd::cache_hint_L1<esimd::cache_hint::cached>,
            esimd::cache_hint_L2<esimd::cache_hint::cached>};
        constexpr esimd::properties props_s{
            esimd::alignment<8>,
            esimd::cache_hint_L1<esimd::cache_hint::cached>,
            esimd::cache_hint_L2<esimd::cache_hint::cached>};

        float g_sums[kStaticRows];
        float u_sums[kStaticRows];

        #pragma nounroll
        for (int pass = 0; pass < 2; ++pass) {
            const int row_idx = n + pass * ff_dim;
            const uint8_t* w_row = W_packed + static_cast<size_t>(row_idx) * static_cast<size_t>(half_k);
            const size_t s_off = static_cast<size_t>(row_idx) * static_cast<size_t>(num_groups);
            auto load_w128 = [&](int k) SYCL_ESIMD_FUNCTION -> df2_esimd_simd<uint8_t, 128> {
                auto u = esimd::block_load<uint32_t, 32>(
                    reinterpret_cast<const uint32_t*>(w_row + (k >> 1)), props_w64);
                return u.template bit_cast_view<uint8_t>().read();
            };
            auto load_s4 = [&](int g) SYCL_ESIMD_FUNCTION -> df2_esimd_simd<float, 4> {
                if constexpr (ScaleBf16) {
                    return esimd::convert<float>(esimd::block_load<bf16, 4>(
                        static_cast<const bf16*>(scales) + s_off + g, props_s));
                } else {
                    return esimd::block_load<float, 4>(
                        static_cast<const float*>(scales) + s_off + g, props_s);
                }
            };
            df2_esimd_simd<float, 32> acc[kStaticRows];
#pragma unroll
            for (int r = 0; r < kStaticRows; ++r) acc[r] = 0.0f;

            auto process_256 = [&](df2_esimd_simd<uint8_t, 128>& wb, int k_base,
                                   const df2_esimd_simd<float, 4>& sc4) SYCL_ESIMD_FUNCTION {
#pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    const int k = k_base + (sub << 6);
                    const float sc = sc4[sub];
                    df2_esimd_simd<uint32_t, 32> off =
                        esimd::convert<uint32_t>(wb.template select<32, 1>(sub * 32).read()) << 2;
                    df2_esimd_simd<uint32_t, 32> pairs = esimd::slm_gather<uint32_t, 32>(off);
                    auto w_h64 = pairs.template bit_cast_view<sycl::half>();
                    df2_esimd_simd<float, 32> w_lo = esimd::convert<float>(w_h64.template select<32, 1>(0).read()) * sc;
                    df2_esimd_simd<float, 32> w_hi = esimd::convert<float>(w_h64.template select<32, 1>(32).read()) * sc;
#pragma unroll
                    for (int r = 0; r < kStaticRows; ++r) {
                        df2_esimd_simd<bf16, 64> x64 = esimd::block_load<bf16, 64>(
                            X + static_cast<size_t>(r) * static_cast<size_t>(K) + k, props_x64);
                        df2_esimd_simd<float, 32> x_lo = esimd::convert<float>(x64.template select<32, 1>(0).read());
                        df2_esimd_simd<float, 32> x_hi = esimd::convert<float>(x64.template select<32, 1>(32).read());
                        acc[r] += w_lo * x_lo;
                        acc[r] += w_hi * x_hi;
                    }
                }
            };

            auto w_cur = load_w128(0);
            auto s_cur = load_s4(0);
            for (int b = 0; b < total_blks - 1; ++b) {
                auto w_nxt = load_w128((b + 1) << 8);
                auto s_nxt = load_s4((b + 1) << 2);
                process_256(w_cur, b << 8, s_cur);
                w_cur = w_nxt;
                s_cur = s_nxt;
            }
            process_256(w_cur, (total_blks - 1) << 8, s_cur);

            if (pass == 0) {
#pragma unroll
                for (int r = 0; r < kStaticRows; ++r) g_sums[r] = df2_reduce_simd32(acc[r]);
            } else {
#pragma unroll
                for (int r = 0; r < kStaticRows; ++r) u_sums[r] = df2_reduce_simd32(acc[r]);
            }
        }

        df2_esimd_simd<float, 8> gv, uv;
#pragma unroll
        for (int r = 0; r < kStaticRows; ++r) {
            gv[r] = g_sums[r];
            uv[r] = u_sums[r];
        }
        df2_esimd_simd<float, 8> outv = (gv / (1.0f + esimd::exp(-gv))) * uv;
#pragma unroll
        for (int r = 0; r < kStaticRows; ++r) {
            Y[static_cast<size_t>(r) * static_cast<size_t>(ff_dim) + n] = bf16(outv[r]);
        }
    }
};

template <int RowsPerWG, int KSplit, bool ScaleBf16>
void launch_nf4_gemv_r8_esimd_l0(aurex::Context& actx, ze_command_list_handle_t cl,
                                 const uint8_t* W_packed, const void* scales,
                                 const bf16* X, bf16* Y, int N, int K, const char* name) {
    constexpr uint32_t kWg = static_cast<uint32_t>(RowsPerWG * KSplit);
    if (false) {
        actx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(kWg), sycl::range<1>(kWg)),
            DFlash2Nf4GemvR8EsimdKernel<RowsPerWG, KSplit, ScaleBf16>{nullptr, nullptr, nullptr, nullptr, 0, 0});
    }
    ze_kernel_handle_t zk = get_or_load_l0_kernel<DFlash2Nf4GemvR8EsimdKernel<RowsPerWG, KSplit, ScaleBf16>>(actx, name, 6);
    l0_check(zeKernelSetArgumentValue(zk, 0, sizeof(W_packed), &W_packed), "df2_nf4r8 arg0");
    l0_check(zeKernelSetArgumentValue(zk, 1, sizeof(scales), &scales), "df2_nf4r8 arg1");
    l0_check(zeKernelSetArgumentValue(zk, 2, sizeof(X), &X), "df2_nf4r8 arg2");
    l0_check(zeKernelSetArgumentValue(zk, 3, sizeof(Y), &Y), "df2_nf4r8 arg3");
    l0_check(zeKernelSetArgumentValue(zk, 4, sizeof(N), &N), "df2_nf4r8 arg4");
    l0_check(zeKernelSetArgumentValue(zk, 5, sizeof(K), &K), "df2_nf4r8 arg5");
    l0_check(zeKernelSetGroupSize(zk, kWg, 1, 1), "df2_nf4r8 setGroupSize");
    const uint32_t wgs = static_cast<uint32_t>((N + RowsPerWG - 1) / RowsPerWG);
    ze_group_count_t d{wgs, 1, 1};
    l0_check(zeCommandListAppendLaunchKernel(cl, zk, &d, nullptr, 0, nullptr), "df2_nf4r8 launch");
}

template <int RowsPerWG, bool ScaleBf16>
void launch_nf4_gu_r8_esimd_l0(aurex::Context& actx, ze_command_list_handle_t cl,
                               const uint8_t* W_packed, const void* scales,
                               const bf16* X, bf16* Y, int ff_dim, int K, const char* name) {
    constexpr uint32_t kWg = static_cast<uint32_t>(RowsPerWG);
    if (false) {
        actx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(kWg), sycl::range<1>(kWg)),
            DFlash2Nf4GateUpSwiGluR8EsimdKernel<RowsPerWG, ScaleBf16>{nullptr, nullptr, nullptr, nullptr, 0, 0});
    }
    ze_kernel_handle_t zk = get_or_load_l0_kernel<DFlash2Nf4GateUpSwiGluR8EsimdKernel<RowsPerWG, ScaleBf16>>(actx, name, 6);
    l0_check(zeKernelSetArgumentValue(zk, 0, sizeof(W_packed), &W_packed), "df2_nf4gur8 arg0");
    l0_check(zeKernelSetArgumentValue(zk, 1, sizeof(scales), &scales), "df2_nf4gur8 arg1");
    l0_check(zeKernelSetArgumentValue(zk, 2, sizeof(X), &X), "df2_nf4gur8 arg2");
    l0_check(zeKernelSetArgumentValue(zk, 3, sizeof(Y), &Y), "df2_nf4gur8 arg3");
    l0_check(zeKernelSetArgumentValue(zk, 4, sizeof(ff_dim), &ff_dim), "df2_nf4gur8 arg4");
    l0_check(zeKernelSetArgumentValue(zk, 5, sizeof(K), &K), "df2_nf4gur8 arg5");
    l0_check(zeKernelSetGroupSize(zk, kWg, 1, 1), "df2_nf4gur8 setGroupSize");
    const uint32_t wgs = static_cast<uint32_t>((ff_dim + RowsPerWG - 1) / RowsPerWG);
    ze_group_count_t d{wgs, 1, 1};
    l0_check(zeCommandListAppendLaunchKernel(cl, zk, &d, nullptr, 0, nullptr), "df2_nf4gur8 launch");
}

template <bool ScaleBf16, int StaticRows>
void launch_lmhead_w8_esimd_l0(aurex::Context& actx, ze_command_list_handle_t cl,
                               const int8_t* wp, const void* sp,
                               const bf16* xp, bf16* yp, int N, int K, const char* name) {
    if (false) {
        actx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(kDf2LmHeadW8WG), sycl::range<1>(kDf2LmHeadW8WG)),
            DFlash2LmHeadW8A16EsimdKernel<ScaleBf16, StaticRows>{nullptr, nullptr, nullptr, nullptr, 0, 0});
    }
    ze_kernel_handle_t zk = get_or_load_l0_kernel<DFlash2LmHeadW8A16EsimdKernel<ScaleBf16, StaticRows>>(actx, name, 6);
    l0_check(zeKernelSetArgumentValue(zk, 0, sizeof(wp), &wp), "df2_lmw8 arg0");
    l0_check(zeKernelSetArgumentValue(zk, 1, sizeof(sp), &sp), "df2_lmw8 arg1");
    l0_check(zeKernelSetArgumentValue(zk, 2, sizeof(xp), &xp), "df2_lmw8 arg2");
    l0_check(zeKernelSetArgumentValue(zk, 3, sizeof(yp), &yp), "df2_lmw8 arg3");
    l0_check(zeKernelSetArgumentValue(zk, 4, sizeof(N), &N), "df2_lmw8 arg4");
    l0_check(zeKernelSetArgumentValue(zk, 5, sizeof(K), &K), "df2_lmw8 arg5");
    l0_check(zeKernelSetGroupSize(zk, kDf2LmHeadW8WG, 1, 1), "df2_lmw8 setGroupSize");
    const uint32_t wgs = static_cast<uint32_t>((N + kDf2LmHeadW8WG - 1) / kDf2LmHeadW8WG);
    ze_group_count_t d{wgs, 1, 1};
    l0_check(zeCommandListAppendLaunchKernel(cl, zk, &d, nullptr, 0, nullptr), "df2_lmw8 launch");
}


// --- 10. Zero-Barrier Subgroup-16 Split-K FlashDecoding (HeadDim = 128 or 256) ---
constexpr int kDf2AttnSplitKWgSgs = 8; // 8 subgroups x 16 lanes = 128 threads/WG

template <int HeadDim, int QTile = 1>
struct DFlash2BlockAttnSplitKStage1Kernel {
    const bf16* q;
    const bf16* k_cur;
    const bf16* v_cur;
    const bf16* k_cache;
    const bf16* v_cache;
    const int32_t* d_prefix_len;
    float* partial_o;
    float* partial_m;
    float* partial_l;
    int block_size;
    int kv_capacity;
    int num_heads;
    int num_kv_heads;
    int is_causal;
    int sliding_window;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> item) const {
        constexpr int kElems = HeadDim / 16;
        auto sg = item.get_sub_group();
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int global_sg = static_cast<int>(item.get_group(0)) * kDf2AttnSplitKWgSgs + sg_id;
        const int q_tiles = (block_size + QTile - 1) / QTile;
        const int total_qth = q_tiles * num_heads;
        if (global_sg >= total_qth * kDFlash2AttnSplitK) return;

        // Map consecutive subgroups within the same WG (8 subgroups/WG) to GQA heads
        // sharing the SAME (qt_idx, kv_head, split) so all subgroups read the exact
        // same KV cache lines in lockstep (L1 hit), while each subgroup reuses every
        // loaded K/V vector across QTile consecutive query rows (QTile x less traffic).
        const int gqa_rep = num_heads / num_kv_heads;
        const int gqa_idx = global_sg % gqa_rep;
        const int rest0 = global_sg / gqa_rep;
        const int split = rest0 % kDFlash2AttnSplitK;
        const int rest1 = rest0 / kDFlash2AttnSplitK;
        const int kh = rest1 % num_kv_heads;
        const int qt_idx = rest1 / num_kv_heads;
        const int h = kh * gqa_rep + gqa_idx;
        const int q_base = qt_idx * QTile;
        const int qt_rem = block_size - q_base;
        const int qt_count = (qt_rem < QTile) ? qt_rem : QTile;
        const int prefix_len = d_prefix_len[0];

        int win_start[QTile];
        int block_end[QTile];
#pragma unroll
        for (int t = 0; t < QTile; ++t) {
            const int qi = (t < qt_count) ? (q_base + t) : (q_base + qt_count - 1);
            const int q_pos = prefix_len + qi;
            int ws = 0;
            if (sliding_window > 0) {
                const int win_min = q_pos - sliding_window + 1;
                if (win_min > ws) ws = win_min;
            }
            win_start[t] = ws;
            block_end[t] = is_causal ? (qi + 1) : block_size;
        }
        const int kv_start = win_start[0];
        const int win_start_max = win_start[QTile - 1];
        const int prefix_count = (prefix_len > kv_start) ? (prefix_len - kv_start) : 0;
        const int max_block_end = block_end[QTile - 1];
        const int total_steps = prefix_count + max_block_end;

        const int chunk = (total_steps + kDFlash2AttnSplitK - 1) / kDFlash2AttnSplitK;
        const int s_beg = split * chunk;
        const int s_end = (s_beg + chunk < total_steps) ? (s_beg + chunk) : total_steps;

        if (s_beg >= s_end) {
            if (lane == 0) {
#pragma unroll
                for (int t = 0; t < QTile; ++t) {
                    if (t < qt_count) {
                        const int qh = (q_base + t) * num_heads + h;
                        const size_t ml_idx = static_cast<size_t>(qh) * kDFlash2AttnSplitK + static_cast<size_t>(split);
                        partial_m[ml_idx] = -1e30f;
                        partial_l[ml_idx] = 0.0f;
                    }
                }
            }
            return;
        }

        constexpr float kLog2E = 1.4426950408889634f;
        const float scale_log2e = sycl::rsqrt(static_cast<float>(HeadDim)) * kLog2E;
        const int d_lane = lane * kElems;
        float q_reg[QTile][kElems];
        float acc[QTile][kElems];
        float m_val[QTile];
        float l_val[QTile];
#pragma unroll
        for (int t = 0; t < QTile; ++t) {
            m_val[t] = -1e30f; // stored in log2 space; converted back to ln at end
            l_val[t] = 0.0f;
            if (t < qt_count) {
                const int qh = (q_base + t) * num_heads + h;
                const bf16* q_ptr = q + static_cast<size_t>(qh) * HeadDim;
                const auto qv = *reinterpret_cast<const sycl::vec<bf16, kElems>*>(q_ptr + d_lane);
#pragma unroll
                for (int e = 0; e < kElems; ++e) {
                    q_reg[t][e] = static_cast<float>(qv[e]) * scale_log2e;
                    acc[t][e] = 0.0f;
                }
            } else {
#pragma unroll
                for (int e = 0; e < kElems; ++e) {
                    q_reg[t][e] = 0.0f;
                    acc[t][e] = 0.0f;
                }
            }
        }

        const size_t kv_stride = static_cast<size_t>(num_kv_heads) * static_cast<size_t>(HeadDim);
        const size_t kh_off = static_cast<size_t>(kh) * static_cast<size_t>(HeadDim) + static_cast<size_t>(d_lane);

        const int prefix_end = (s_end < prefix_count) ? s_end : prefix_count;
        if (s_beg < prefix_end) {
            int kv_pos = kv_start + s_beg;
            int slot = kv_pos % kv_capacity;
            size_t kv_off = static_cast<size_t>(slot) * kv_stride + kh_off;
            const size_t kv_wrap_off = static_cast<size_t>(kv_capacity) * kv_stride;
            for (int step = s_beg; step < prefix_end; ++step) {
                const auto kv = *reinterpret_cast<const sycl::vec<bf16, kElems>*>(k_cache + kv_off);
                float kf[kElems];
#pragma unroll
                for (int e = 0; e < kElems; ++e) kf[e] = static_cast<float>(kv[e]);
                float dot[QTile];
#pragma unroll
                for (int t = 0; t < QTile; ++t) {
                    float d = 0.0f;
#pragma unroll
                    for (int e = 0; e < kElems; ++e) d = sycl::fma(q_reg[t][e], kf[e], d);
                    dot[t] = d;
                }
                const auto vv = *reinterpret_cast<const sycl::vec<bf16, kElems>*>(v_cache + kv_off);
                float vf[kElems];
#pragma unroll
                for (int e = 0; e < kElems; ++e) vf[e] = static_cast<float>(vv[e]);

                if (kv_pos >= win_start_max) {
#pragma unroll
                    for (int t = 0; t < QTile; ++t) {
                        const float score2 = sycl::reduce_over_group(sg, dot[t], sycl::plus<float>{});
                        if (score2 > m_val[t]) {
                            const float exp_old = (m_val[t] <= -1e20f) ? 0.0f : sycl::native::exp2(m_val[t] - score2);
                            l_val[t] = l_val[t] * exp_old + 1.0f;
#pragma unroll
                            for (int e = 0; e < kElems; ++e) acc[t][e] = sycl::fma(acc[t][e], exp_old, vf[e]);
                            m_val[t] = score2;
                        } else {
                            const float exp_cur = sycl::native::exp2(score2 - m_val[t]);
                            l_val[t] += exp_cur;
#pragma unroll
                            for (int e = 0; e < kElems; ++e) acc[t][e] = sycl::fma(exp_cur, vf[e], acc[t][e]);
                        }
                    }
                } else {
#pragma unroll
                    for (int t = 0; t < QTile; ++t) {
                        const float score2 = sycl::reduce_over_group(sg, dot[t], sycl::plus<float>{});
                        if (kv_pos >= win_start[t]) {
                            if (score2 > m_val[t]) {
                                const float exp_old = (m_val[t] <= -1e20f) ? 0.0f : sycl::native::exp2(m_val[t] - score2);
                                l_val[t] = l_val[t] * exp_old + 1.0f;
#pragma unroll
                                for (int e = 0; e < kElems; ++e) acc[t][e] = sycl::fma(acc[t][e], exp_old, vf[e]);
                                m_val[t] = score2;
                            } else {
                                const float exp_cur = sycl::native::exp2(score2 - m_val[t]);
                                l_val[t] += exp_cur;
#pragma unroll
                                for (int e = 0; e < kElems; ++e) acc[t][e] = sycl::fma(exp_cur, vf[e], acc[t][e]);
                            }
                        }
                    }
                }
                ++kv_pos;
                kv_off += kv_stride;
                if (++slot == kv_capacity) {
                    slot = 0;
                    kv_off -= kv_wrap_off;
                }
            }
        }

        const int cur_beg = (s_beg > prefix_count) ? (s_beg - prefix_count) : 0;
        const int cur_end = (s_end > prefix_count) ? (s_end - prefix_count) : 0;
        if (cur_beg < cur_end) {
            size_t cur_off = static_cast<size_t>(cur_beg) * kv_stride + kh_off;
            for (int b_idx = cur_beg; b_idx < cur_end; ++b_idx) {
                const auto kv = *reinterpret_cast<const sycl::vec<bf16, kElems>*>(k_cur + cur_off);
                float kf[kElems];
#pragma unroll
                for (int e = 0; e < kElems; ++e) kf[e] = static_cast<float>(kv[e]);
                float dot[QTile];
#pragma unroll
                for (int t = 0; t < QTile; ++t) {
                    float d = 0.0f;
#pragma unroll
                    for (int e = 0; e < kElems; ++e) d = sycl::fma(q_reg[t][e], kf[e], d);
                    dot[t] = d;
                }
                const auto vv = *reinterpret_cast<const sycl::vec<bf16, kElems>*>(v_cur + cur_off);
                float vf[kElems];
#pragma unroll
                for (int e = 0; e < kElems; ++e) vf[e] = static_cast<float>(vv[e]);
#pragma unroll
                for (int t = 0; t < QTile; ++t) {
                    const float score2 = sycl::reduce_over_group(sg, dot[t], sycl::plus<float>{});
                    if (!is_causal || b_idx < block_end[t]) {
                        if (score2 > m_val[t]) {
                            const float exp_old = (m_val[t] <= -1e20f) ? 0.0f : sycl::native::exp2(m_val[t] - score2);
                            l_val[t] = l_val[t] * exp_old + 1.0f;
#pragma unroll
                            for (int e = 0; e < kElems; ++e) acc[t][e] = sycl::fma(acc[t][e], exp_old, vf[e]);
                            m_val[t] = score2;
                        } else {
                            const float exp_cur = sycl::native::exp2(score2 - m_val[t]);
                            l_val[t] += exp_cur;
#pragma unroll
                            for (int e = 0; e < kElems; ++e) acc[t][e] = sycl::fma(exp_cur, vf[e], acc[t][e]);
                        }
                    }
                }
                cur_off += kv_stride;
            }
        }

#pragma unroll
        for (int t = 0; t < QTile; ++t) {
            if (t >= qt_count) continue;
            float mv = m_val[t];
            if (mv > -1e20f) mv *= 0.6931471805599453f; // convert log2 max back to natural-log for Stage2
            const int qh = (q_base + t) * num_heads + h;
            const size_t ml_idx = static_cast<size_t>(qh) * kDFlash2AttnSplitK + static_cast<size_t>(split);
            if (lane == 0) {
                partial_m[ml_idx] = mv;
                partial_l[ml_idx] = l_val[t];
            }
            float* po = partial_o + ml_idx * static_cast<size_t>(HeadDim);
            sycl::vec<float, kElems> out_v;
#pragma unroll
            for (int e = 0; e < kElems; ++e) out_v[e] = acc[t][e];
            *reinterpret_cast<sycl::vec<float, kElems>*>(po + d_lane) = out_v;
        }
    }
};

template <int HeadDim>
struct DFlash2BlockAttnSplitKStage2Kernel {
    const float* partial_o;
    const float* partial_m;
    const float* partial_l;
    bf16* out;
    int total_qh;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> item) const {
        constexpr int kElems = HeadDim / 16;
        auto sg = item.get_sub_group();
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int qh = static_cast<int>(item.get_group(0)) * kDf2AttnSplitKWgSgs + sg_id;
        if (qh >= total_qh) return;

        const size_t base_ml = static_cast<size_t>(qh) * kDFlash2AttnSplitK;
        const float m_s = partial_m[base_ml + lane];
        const float l_s = partial_l[base_ml + lane];
        const float g_max = sycl::reduce_over_group(sg, (l_s > 0.0f) ? m_s : -1e30f, sycl::maximum<float>{});
        const float my_alpha = (l_s > 0.0f) ? sycl::exp(m_s - g_max) : 0.0f;
        const float g_l = sycl::reduce_over_group(sg, l_s * my_alpha, sycl::plus<float>{});
        const float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;

        const int d_lane = lane * kElems;
        float out_acc[kElems];
#pragma unroll
        for (int e = 0; e < kElems; ++e) out_acc[e] = 0.0f;

        for (int s = 0; s < kDFlash2AttnSplitK; ++s) {
            const float a = sycl::select_from_group(sg, my_alpha, s);
            if (a == 0.0f) continue;
            const float* po = partial_o + (base_ml + static_cast<size_t>(s)) * static_cast<size_t>(HeadDim);
            const auto pv = *reinterpret_cast<const sycl::vec<float, kElems>*>(po + d_lane);
#pragma unroll
            for (int e = 0; e < kElems; ++e) {
                out_acc[e] = sycl::fma(a, pv[e], out_acc[e]);
            }
        }

        bf16* out_ptr = out + static_cast<size_t>(qh) * static_cast<size_t>(HeadDim);
        sycl::vec<bf16, kElems> ov;
#pragma unroll
        for (int e = 0; e < kElems; ++e) {
            ov[e] = bf16(out_acc[e] * inv_l);
        }
        *reinterpret_cast<sycl::vec<bf16, kElems>*>(out_ptr + d_lane) = ov;
    }
};

template <int HeadDim, int QTile = 1>
void launch_block_attn_splitk_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    const bf16* q, const bf16* k_cur, const bf16* v_cur,
    const bf16* k_cache, const bf16* v_cache, bf16* out,
    const int32_t* d_prefix_len,
    float* partial_o, float* partial_m, float* partial_l,
    int block_size, int kv_capacity, int num_heads, int num_kv_heads,
    int is_causal, int sliding_window,
    const char* name1, const char* name2) {
    if (false) {
        actx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(128), sycl::range<1>(128)),
            DFlash2BlockAttnSplitKStage1Kernel<HeadDim, QTile>{
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                nullptr, nullptr, nullptr, 0, 0, 0, 0, 0, 0});
        actx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(128), sycl::range<1>(128)),
            DFlash2BlockAttnSplitKStage2Kernel<HeadDim>{
                nullptr, nullptr, nullptr, nullptr, 0});
    }
    const int total_qh = block_size * num_heads;
    const int q_tiles = (block_size + QTile - 1) / QTile;
    const int total_qth = q_tiles * num_heads;
    ze_kernel_handle_t zk1 = get_or_load_l0_kernel<DFlash2BlockAttnSplitKStage1Kernel<HeadDim, QTile>>(actx, name1, 15);
    l0_check(zeKernelSetArgumentValue(zk1, 0, sizeof(q), &q), "df2_sk1 arg0");
    l0_check(zeKernelSetArgumentValue(zk1, 1, sizeof(k_cur), &k_cur), "df2_sk1 arg1");
    l0_check(zeKernelSetArgumentValue(zk1, 2, sizeof(v_cur), &v_cur), "df2_sk1 arg2");
    l0_check(zeKernelSetArgumentValue(zk1, 3, sizeof(k_cache), &k_cache), "df2_sk1 arg3");
    l0_check(zeKernelSetArgumentValue(zk1, 4, sizeof(v_cache), &v_cache), "df2_sk1 arg4");
    l0_check(zeKernelSetArgumentValue(zk1, 5, sizeof(d_prefix_len), &d_prefix_len), "df2_sk1 arg5");
    l0_check(zeKernelSetArgumentValue(zk1, 6, sizeof(partial_o), &partial_o), "df2_sk1 arg6");
    l0_check(zeKernelSetArgumentValue(zk1, 7, sizeof(partial_m), &partial_m), "df2_sk1 arg7");
    l0_check(zeKernelSetArgumentValue(zk1, 8, sizeof(partial_l), &partial_l), "df2_sk1 arg8");
    l0_check(zeKernelSetArgumentValue(zk1, 9, sizeof(block_size), &block_size), "df2_sk1 arg9");
    l0_check(zeKernelSetArgumentValue(zk1, 10, sizeof(kv_capacity), &kv_capacity), "df2_sk1 arg10");
    l0_check(zeKernelSetArgumentValue(zk1, 11, sizeof(num_heads), &num_heads), "df2_sk1 arg11");
    l0_check(zeKernelSetArgumentValue(zk1, 12, sizeof(num_kv_heads), &num_kv_heads), "df2_sk1 arg12");
    l0_check(zeKernelSetArgumentValue(zk1, 13, sizeof(is_causal), &is_causal), "df2_sk1 arg13");
    l0_check(zeKernelSetArgumentValue(zk1, 14, sizeof(sliding_window), &sliding_window), "df2_sk1 arg14");
    l0_check(zeKernelSetGroupSize(zk1, 128, 1, 1), "df2_sk1 setGroupSize");
    const uint32_t wgs1 = static_cast<uint32_t>((total_qth * kDFlash2AttnSplitK + kDf2AttnSplitKWgSgs - 1) / kDf2AttnSplitKWgSgs);
    ze_group_count_t d1{wgs1, 1, 1};
    l0_check(zeCommandListAppendLaunchKernel(cl, zk1, &d1, nullptr, 0, nullptr), "df2_sk1 launch");

    l0_check(zeCommandListAppendBarrier(cl, nullptr, 0, nullptr), "df2_sk barrier");

    ze_kernel_handle_t zk2 = get_or_load_l0_kernel<DFlash2BlockAttnSplitKStage2Kernel<HeadDim>>(actx, name2, 5);
    l0_check(zeKernelSetArgumentValue(zk2, 0, sizeof(partial_o), &partial_o), "df2_sk2 arg0");
    l0_check(zeKernelSetArgumentValue(zk2, 1, sizeof(partial_m), &partial_m), "df2_sk2 arg1");
    l0_check(zeKernelSetArgumentValue(zk2, 2, sizeof(partial_l), &partial_l), "df2_sk2 arg2");
    l0_check(zeKernelSetArgumentValue(zk2, 3, sizeof(out), &out), "df2_sk2 arg3");
    l0_check(zeKernelSetArgumentValue(zk2, 4, sizeof(total_qh), &total_qh), "df2_sk2 arg4");
    l0_check(zeKernelSetGroupSize(zk2, 128, 1, 1), "df2_sk2 setGroupSize");
    const uint32_t wgs2 = static_cast<uint32_t>((total_qh + kDf2AttnSplitKWgSgs - 1) / kDf2AttnSplitKWgSgs);
    ze_group_count_t d2{wgs2, 1, 1};
    l0_check(zeCommandListAppendLaunchKernel(cl, zk2, &d2, nullptr, 0, nullptr), "df2_sk2 launch");
}

} // namespace

void append_dflash2_rmsnorm_bf16_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    const bf16* x, const bf16* w, bf16* out,
    int rows, int hidden_size, float eps) {
    if (false) {
        actx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(128), sycl::range<1>(128)),
            DFlash2RmsNormL0Kernel{nullptr, nullptr, nullptr, 0, 0, 0.0f});
    }
    ze_kernel_handle_t zk = get_or_load_l0_kernel<DFlash2RmsNormL0Kernel>(actx, "dflash2_rmsnorm_bf16", 6);
    l0_check(zeKernelSetArgumentValue(zk, 0, sizeof(x), &x), "df2_rms arg0");
    l0_check(zeKernelSetArgumentValue(zk, 1, sizeof(w), &w), "df2_rms arg1");
    l0_check(zeKernelSetArgumentValue(zk, 2, sizeof(out), &out), "df2_rms arg2");
    l0_check(zeKernelSetArgumentValue(zk, 3, sizeof(rows), &rows), "df2_rms arg3");
    l0_check(zeKernelSetArgumentValue(zk, 4, sizeof(hidden_size), &hidden_size), "df2_rms arg4");
    l0_check(zeKernelSetArgumentValue(zk, 5, sizeof(eps), &eps), "df2_rms arg5");
    l0_check(zeKernelSetGroupSize(zk, 128, 1, 1), "df2_rms setGroupSize");
    ze_group_count_t d{static_cast<uint32_t>(rows), 1, 1};
    l0_check(zeCommandListAppendLaunchKernel(cl, zk, &d, nullptr, 0, nullptr), "df2_rms launch");
}

void append_dflash2_add_rmsnorm_bf16_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    bf16* h_inout, const bf16* delta, const bf16* w, bf16* norm_out,
    int rows, int hidden_size, float eps) {
    if (false) {
        actx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(128), sycl::range<1>(128)),
            DFlash2AddRmsNormL0Kernel{nullptr, nullptr, nullptr, nullptr, 0, 0, 0.0f});
    }
    ze_kernel_handle_t zk = get_or_load_l0_kernel<DFlash2AddRmsNormL0Kernel>(actx, "dflash2_add_rmsnorm_bf16", 7);
    l0_check(zeKernelSetArgumentValue(zk, 0, sizeof(h_inout), &h_inout), "df2_addrms arg0");
    l0_check(zeKernelSetArgumentValue(zk, 1, sizeof(delta), &delta), "df2_addrms arg1");
    l0_check(zeKernelSetArgumentValue(zk, 2, sizeof(w), &w), "df2_addrms arg2");
    l0_check(zeKernelSetArgumentValue(zk, 3, sizeof(norm_out), &norm_out), "df2_addrms arg3");
    l0_check(zeKernelSetArgumentValue(zk, 4, sizeof(rows), &rows), "df2_addrms arg4");
    l0_check(zeKernelSetArgumentValue(zk, 5, sizeof(hidden_size), &hidden_size), "df2_addrms arg5");
    l0_check(zeKernelSetArgumentValue(zk, 6, sizeof(eps), &eps), "df2_addrms arg6");
    l0_check(zeKernelSetGroupSize(zk, 128, 1, 1), "df2_addrms setGroupSize");
    ze_group_count_t d{static_cast<uint32_t>(rows), 1, 1};
    l0_check(zeCommandListAppendLaunchKernel(cl, zk, &d, nullptr, 0, nullptr), "df2_addrms launch");
}

void append_dflash2_grouped_conv_bf16_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    const bf16* hidden, const bf16* delta, const bf16* base, bf16* out,
    int rows, int hidden_size, int block_size, int taps, int group_size, int side) {
    if (false) {
        actx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(256), sycl::range<1>(256)),
            DFlash2GroupedConvL0Kernel{nullptr, nullptr, nullptr, nullptr, 0, 0, 0, 0, 0, 0});
    }
    ze_kernel_handle_t zk = get_or_load_l0_kernel<DFlash2GroupedConvL0Kernel>(actx, "dflash2_grouped_conv_bf16", 10);
    l0_check(zeKernelSetArgumentValue(zk, 0, sizeof(hidden), &hidden), "df2_conv arg0");
    l0_check(zeKernelSetArgumentValue(zk, 1, sizeof(delta), &delta), "df2_conv arg1");
    l0_check(zeKernelSetArgumentValue(zk, 2, sizeof(base), &base), "df2_conv arg2");
    l0_check(zeKernelSetArgumentValue(zk, 3, sizeof(out), &out), "df2_conv arg3");
    l0_check(zeKernelSetArgumentValue(zk, 4, sizeof(rows), &rows), "df2_conv arg4");
    l0_check(zeKernelSetArgumentValue(zk, 5, sizeof(hidden_size), &hidden_size), "df2_conv arg5");
    l0_check(zeKernelSetArgumentValue(zk, 6, sizeof(block_size), &block_size), "df2_conv arg6");
    l0_check(zeKernelSetArgumentValue(zk, 7, sizeof(taps), &taps), "df2_conv arg7");
    l0_check(zeKernelSetArgumentValue(zk, 8, sizeof(group_size), &group_size), "df2_conv arg8");
    l0_check(zeKernelSetArgumentValue(zk, 9, sizeof(side), &side), "df2_conv arg9");
    l0_check(zeKernelSetGroupSize(zk, 256, 1, 1), "df2_conv setGroupSize");
    const uint32_t wgs = static_cast<uint32_t>((static_cast<size_t>(rows) * static_cast<size_t>(hidden_size) + 255u) / 256u);
    ze_group_count_t d{wgs, 1, 1};
    l0_check(zeCommandListAppendLaunchKernel(cl, zk, &d, nullptr, 0, nullptr), "df2_conv launch");
}

void append_dflash2_head_rmsnorm_rope_ctrl_bf16_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    const bf16* src, const bf16* norm_weight, bf16* dst,
    const int32_t* d_prefix_len,
    int rows, int num_heads, int head_dim, float rope_theta, float eps) {
    if (false) {
        actx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(128), sycl::range<1>(128)),
            DFlash2HeadRmsNormRopeCtrlL0Kernel{nullptr, nullptr, nullptr, nullptr, 0, 0, 0, 0.0f, 0.0f});
    }
    ze_kernel_handle_t zk = get_or_load_l0_kernel<DFlash2HeadRmsNormRopeCtrlL0Kernel>(
        actx, "dflash2_head_rmsnorm_rope_ctrl_bf16", 9);
    l0_check(zeKernelSetArgumentValue(zk, 0, sizeof(src), &src), "df2_rope arg0");
    l0_check(zeKernelSetArgumentValue(zk, 1, sizeof(norm_weight), &norm_weight), "df2_rope arg1");
    l0_check(zeKernelSetArgumentValue(zk, 2, sizeof(dst), &dst), "df2_rope arg2");
    l0_check(zeKernelSetArgumentValue(zk, 3, sizeof(d_prefix_len), &d_prefix_len), "df2_rope arg3");
    l0_check(zeKernelSetArgumentValue(zk, 4, sizeof(rows), &rows), "df2_rope arg4");
    l0_check(zeKernelSetArgumentValue(zk, 5, sizeof(num_heads), &num_heads), "df2_rope arg5");
    l0_check(zeKernelSetArgumentValue(zk, 6, sizeof(head_dim), &head_dim), "df2_rope arg6");
    l0_check(zeKernelSetArgumentValue(zk, 7, sizeof(rope_theta), &rope_theta), "df2_rope arg7");
    l0_check(zeKernelSetArgumentValue(zk, 8, sizeof(eps), &eps), "df2_rope arg8");
    l0_check(zeKernelSetGroupSize(zk, 128, 1, 1), "df2_rope setGroupSize");
    ze_group_count_t d{static_cast<uint32_t>(rows * num_heads), 1, 1};
    l0_check(zeCommandListAppendLaunchKernel(cl, zk, &d, nullptr, 0, nullptr), "df2_rope launch");
}

void append_dflash2_block_attention_ctrl_bf16_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    const bf16* q, const bf16* k_cur, const bf16* v_cur,
    const bf16* k_cache, const bf16* v_cache, bf16* out,
    const int32_t* d_prefix_len,
    int block_size, int kv_capacity, int num_heads, int num_kv_heads,
    int head_dim, int is_causal, int sliding_window) {
    if (false) {
        actx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(128), sycl::range<1>(128)),
            DFlash2BlockAttentionCtrlL0Kernel{nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                              nullptr, 0, 0, 0, 0, 0, 0, 0});
    }
    ze_kernel_handle_t zk = get_or_load_l0_kernel<DFlash2BlockAttentionCtrlL0Kernel>(
        actx, "dflash2_block_attention_ctrl_bf16", 14);
    l0_check(zeKernelSetArgumentValue(zk, 0, sizeof(q), &q), "df2_attn arg0");
    l0_check(zeKernelSetArgumentValue(zk, 1, sizeof(k_cur), &k_cur), "df2_attn arg1");
    l0_check(zeKernelSetArgumentValue(zk, 2, sizeof(v_cur), &v_cur), "df2_attn arg2");
    l0_check(zeKernelSetArgumentValue(zk, 3, sizeof(k_cache), &k_cache), "df2_attn arg3");
    l0_check(zeKernelSetArgumentValue(zk, 4, sizeof(v_cache), &v_cache), "df2_attn arg4");
    l0_check(zeKernelSetArgumentValue(zk, 5, sizeof(out), &out), "df2_attn arg5");
    l0_check(zeKernelSetArgumentValue(zk, 6, sizeof(d_prefix_len), &d_prefix_len), "df2_attn arg6");
    l0_check(zeKernelSetArgumentValue(zk, 7, sizeof(block_size), &block_size), "df2_attn arg7");
    l0_check(zeKernelSetArgumentValue(zk, 8, sizeof(kv_capacity), &kv_capacity), "df2_attn arg8");
    l0_check(zeKernelSetArgumentValue(zk, 9, sizeof(num_heads), &num_heads), "df2_attn arg9");
    l0_check(zeKernelSetArgumentValue(zk, 10, sizeof(num_kv_heads), &num_kv_heads), "df2_attn arg10");
    l0_check(zeKernelSetArgumentValue(zk, 11, sizeof(head_dim), &head_dim), "df2_attn arg11");
    l0_check(zeKernelSetArgumentValue(zk, 12, sizeof(is_causal), &is_causal), "df2_attn arg12");
    l0_check(zeKernelSetArgumentValue(zk, 13, sizeof(sliding_window), &sliding_window), "df2_attn arg13");
    l0_check(zeKernelSetGroupSize(zk, 128, 1, 1), "df2_attn setGroupSize");
    ze_group_count_t d{static_cast<uint32_t>(block_size * num_heads), 1, 1};
    l0_check(zeCommandListAppendLaunchKernel(cl, zk, &d, nullptr, 0, nullptr), "df2_attn launch");
}

void append_dflash2_row_topk_bf16_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    const bf16* logits, int rows, int vocab_size, int k,
    float output_multiplier, float softcap,
    float* scratch_vals, int32_t* scratch_ids,
    int32_t* out_ids_dev, float* out_vals_dev) {
    if (false) {
        actx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(256), sycl::range<1>(256)),
            DFlash2TopKStage1L0Kernel{nullptr, nullptr, nullptr, 0, 0, 0, 0});
        actx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(256), sycl::range<1>(256)),
            DFlash2TopKStage2L0Kernel{nullptr, nullptr, nullptr, nullptr, 0, 0, 0, 0, 0.0f, 0.0f});
    }
    const int num_chunks = (vocab_size + kL0TopkChunkSize - 1) / kL0TopkChunkSize;
    ze_kernel_handle_t zk1 = get_or_load_l0_kernel<DFlash2TopKStage1L0Kernel>(
        actx, "dflash2_topk_stage1_bf16", 7);
    l0_check(zeKernelSetArgumentValue(zk1, 0, sizeof(logits), &logits), "df2_tk1 arg0");
    l0_check(zeKernelSetArgumentValue(zk1, 1, sizeof(scratch_vals), &scratch_vals), "df2_tk1 arg1");
    l0_check(zeKernelSetArgumentValue(zk1, 2, sizeof(scratch_ids), &scratch_ids), "df2_tk1 arg2");
    l0_check(zeKernelSetArgumentValue(zk1, 3, sizeof(rows), &rows), "df2_tk1 arg3");
    l0_check(zeKernelSetArgumentValue(zk1, 4, sizeof(vocab_size), &vocab_size), "df2_tk1 arg4");
    l0_check(zeKernelSetArgumentValue(zk1, 5, sizeof(k), &k), "df2_tk1 arg5");
    l0_check(zeKernelSetArgumentValue(zk1, 6, sizeof(num_chunks), &num_chunks), "df2_tk1 arg6");
    l0_check(zeKernelSetGroupSize(zk1, 256, 1, 1), "df2_tk1 setGroupSize");
    ze_group_count_t d1{static_cast<uint32_t>(rows * num_chunks), 1, 1};
    l0_check(zeCommandListAppendLaunchKernel(cl, zk1, &d1, nullptr, 0, nullptr), "df2_tk1 launch");

    l0_check(zeCommandListAppendBarrier(cl, nullptr, 0, nullptr), "df2_tk barrier");

    ze_kernel_handle_t zk2 = get_or_load_l0_kernel<DFlash2TopKStage2L0Kernel>(
        actx, "dflash2_topk_stage2_bf16", 10);
    l0_check(zeKernelSetArgumentValue(zk2, 0, sizeof(scratch_vals), &scratch_vals), "df2_tk2 arg0");
    l0_check(zeKernelSetArgumentValue(zk2, 1, sizeof(scratch_ids), &scratch_ids), "df2_tk2 arg1");
    l0_check(zeKernelSetArgumentValue(zk2, 2, sizeof(out_ids_dev), &out_ids_dev), "df2_tk2 arg2");
    l0_check(zeKernelSetArgumentValue(zk2, 3, sizeof(out_vals_dev), &out_vals_dev), "df2_tk2 arg3");
    l0_check(zeKernelSetArgumentValue(zk2, 4, sizeof(rows), &rows), "df2_tk2 arg4");
    l0_check(zeKernelSetArgumentValue(zk2, 5, sizeof(vocab_size), &vocab_size), "df2_tk2 arg5");
    l0_check(zeKernelSetArgumentValue(zk2, 6, sizeof(k), &k), "df2_tk2 arg6");
    l0_check(zeKernelSetArgumentValue(zk2, 7, sizeof(num_chunks), &num_chunks), "df2_tk2 arg7");
    l0_check(zeKernelSetArgumentValue(zk2, 8, sizeof(output_multiplier), &output_multiplier), "df2_tk2 arg8");
    l0_check(zeKernelSetArgumentValue(zk2, 9, sizeof(softcap), &softcap), "df2_tk2 arg9");
    l0_check(zeKernelSetGroupSize(zk2, 256, 1, 1), "df2_tk2 setGroupSize");
    ze_group_count_t d2{static_cast<uint32_t>(rows), 1, 1};
    l0_check(zeCommandListAppendLaunchKernel(cl, zk2, &d2, nullptr, 0, nullptr), "df2_tk2 launch");
}


void append_dflash2_swiglu_bf16_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    const bf16* gate, const bf16* up, bf16* out, int total) {
    if (total <= 0) return;
    if (false) {
        actx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(256), sycl::range<1>(256)),
            DFlash2SwiGluL0Kernel{nullptr, nullptr, nullptr, 0});
    }
    ze_kernel_handle_t zk = get_or_load_l0_kernel<DFlash2SwiGluL0Kernel>(
        actx, "dflash2_swiglu_bf16", 4);
    l0_check(zeKernelSetArgumentValue(zk, 0, sizeof(gate), &gate), "df2_swiglu arg0");
    l0_check(zeKernelSetArgumentValue(zk, 1, sizeof(up), &up), "df2_swiglu arg1");
    l0_check(zeKernelSetArgumentValue(zk, 2, sizeof(out), &out), "df2_swiglu arg2");
    l0_check(zeKernelSetArgumentValue(zk, 3, sizeof(total), &total), "df2_swiglu arg3");
    l0_check(zeKernelSetGroupSize(zk, 256, 1, 1), "df2_swiglu setGroupSize");
    const uint32_t wgs = static_cast<uint32_t>((total + 255) / 256);
    ze_group_count_t d{wgs, 1, 1};
    l0_check(zeCommandListAppendLaunchKernel(cl, zk, &d, nullptr, 0, nullptr), "df2_swiglu launch");
}



bool append_dflash2_nf4_gemv_r8_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    const uint8_t* W_packed, const void* scales, bool scale_is_bf16,
    const bf16* X, bf16* Y, int rows, int N, int K, int group_size) {
    if (rows != 8 || group_size != 64 || (K & 255) != 0 || N <= 0 || K <= 0) return false;
    if (((reinterpret_cast<uintptr_t>(W_packed) & 63u) != 0) ||
        ((reinterpret_cast<uintptr_t>(X) & 63u) != 0)) return false;
    if (N >= 4096) {
        if (scale_is_bf16) launch_nf4_gemv_r8_esimd_l0<64, 1, true>(actx, cl, W_packed, scales, X, Y, N, K, "df2_nf4r8_64x1_bf16");
        else               launch_nf4_gemv_r8_esimd_l0<64, 1, false>(actx, cl, W_packed, scales, X, Y, N, K, "df2_nf4r8_64x1_f32");
    } else if (N >= 1024 && K >= 512) {
        if (scale_is_bf16) launch_nf4_gemv_r8_esimd_l0<32, 2, true>(actx, cl, W_packed, scales, X, Y, N, K, "df2_nf4r8_32x2_bf16");
        else               launch_nf4_gemv_r8_esimd_l0<32, 2, false>(actx, cl, W_packed, scales, X, Y, N, K, "df2_nf4r8_32x2_f32");
    } else if (K >= 1024) {
        if (scale_is_bf16) launch_nf4_gemv_r8_esimd_l0<8, 4, true>(actx, cl, W_packed, scales, X, Y, N, K, "df2_nf4r8_8x4_bf16");
        else               launch_nf4_gemv_r8_esimd_l0<8, 4, false>(actx, cl, W_packed, scales, X, Y, N, K, "df2_nf4r8_8x4_f32");
    } else {
        if (scale_is_bf16) launch_nf4_gemv_r8_esimd_l0<64, 1, true>(actx, cl, W_packed, scales, X, Y, N, K, "df2_nf4r8_64x1_bf16");
        else               launch_nf4_gemv_r8_esimd_l0<64, 1, false>(actx, cl, W_packed, scales, X, Y, N, K, "df2_nf4r8_64x1_f32");
    }
    return true;
}

bool append_dflash2_nf4_gate_up_swiglu_r8_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    const uint8_t* W_packed, const void* scales, bool scale_is_bf16,
    const bf16* X, bf16* Y, int rows, int ff_dim, int K, int group_size) {
    if (rows != 8 || group_size != 64 || (K & 255) != 0 || ff_dim <= 0 || K <= 0) return false;
    if (((reinterpret_cast<uintptr_t>(W_packed) & 63u) != 0) ||
        ((reinterpret_cast<uintptr_t>(X) & 63u) != 0)) return false;
    if (scale_is_bf16) launch_nf4_gu_r8_esimd_l0<64, true>(actx, cl, W_packed, scales, X, Y, ff_dim, K, "df2_nf4gur8_64_bf16");
    else               launch_nf4_gu_r8_esimd_l0<64, false>(actx, cl, W_packed, scales, X, Y, ff_dim, K, "df2_nf4gur8_64_f32");
    return true;
}

bool append_dflash2_lmhead_w8a16_fast_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    const void* W_q_i8, const void* scales, bool scale_is_bf16,
    const bf16* X, bf16* Y, int rows, int N, int K, int group_size) {
    if (group_size != 64 || (K & 255) != 0 || N < 512) return false;
    if (rows != 7 && rows != 8 && rows != 15) return false;
    const auto* wp = static_cast<const int8_t*>(W_q_i8);
    if (rows == 7) {
        if (scale_is_bf16) launch_lmhead_w8_esimd_l0<true, 7>(actx, cl, wp, scales, X, Y, N, K, "df2_lmw8_sbf16_r7");
        else               launch_lmhead_w8_esimd_l0<false, 7>(actx, cl, wp, scales, X, Y, N, K, "df2_lmw8_sf32_r7");
        return true;
    }
    if (rows == 8) {
        if (scale_is_bf16) launch_lmhead_w8_esimd_l0<true, 8>(actx, cl, wp, scales, X, Y, N, K, "df2_lmw8_sbf16_r8");
        else               launch_lmhead_w8_esimd_l0<false, 8>(actx, cl, wp, scales, X, Y, N, K, "df2_lmw8_sf32_r8");
        return true;
    }
    // rows == 15 -> 8 + 7 (2 passes instead of 4)
    if (scale_is_bf16) {
        launch_lmhead_w8_esimd_l0<true, 8>(actx, cl, wp, scales, X, Y, N, K, "df2_lmw8_sbf16_r8");
        launch_lmhead_w8_esimd_l0<true, 7>(actx, cl, wp, scales, X + static_cast<size_t>(8) * K, Y + static_cast<size_t>(8) * N, N, K, "df2_lmw8_sbf16_r7");
    } else {
        launch_lmhead_w8_esimd_l0<false, 8>(actx, cl, wp, scales, X, Y, N, K, "df2_lmw8_sf32_r8");
        launch_lmhead_w8_esimd_l0<false, 7>(actx, cl, wp, scales, X + static_cast<size_t>(8) * K, Y + static_cast<size_t>(8) * N, N, K, "df2_lmw8_sf32_r7");
    }
    return true;
}


void append_dflash2_block_attention_splitk_ctrl_bf16_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    const bf16* q, const bf16* k_cur, const bf16* v_cur,
    const bf16* k_cache, const bf16* v_cache, bf16* out,
    const int32_t* d_prefix_len,
    float* partial_o, float* partial_m, float* partial_l,
    int block_size, int kv_capacity, int num_heads, int num_kv_heads,
    int head_dim, int is_causal, int sliding_window) {
    if (partial_o && partial_m && partial_l) {
        if (head_dim == 128) {
            if (block_size >= 4) {
                launch_block_attn_splitk_l0<128, 4>(
                    actx, cl, q, k_cur, v_cur, k_cache, v_cache, out, d_prefix_len,
                    partial_o, partial_m, partial_l,
                    block_size, kv_capacity, num_heads, num_kv_heads, is_causal, sliding_window,
                    "df2_attn_sk1_d128_q4", "df2_attn_sk2_d128");
            } else {
                launch_block_attn_splitk_l0<128, 1>(
                    actx, cl, q, k_cur, v_cur, k_cache, v_cache, out, d_prefix_len,
                    partial_o, partial_m, partial_l,
                    block_size, kv_capacity, num_heads, num_kv_heads, is_causal, sliding_window,
                    "df2_attn_sk1_d128", "df2_attn_sk2_d128");
            }
            return;
        }
        if (head_dim == 256) {
            if (block_size >= 2) {
                launch_block_attn_splitk_l0<256, 2>(
                    actx, cl, q, k_cur, v_cur, k_cache, v_cache, out, d_prefix_len,
                    partial_o, partial_m, partial_l,
                    block_size, kv_capacity, num_heads, num_kv_heads, is_causal, sliding_window,
                    "df2_attn_sk1_d256_q2", "df2_attn_sk2_d256");
            } else {
                launch_block_attn_splitk_l0<256, 1>(
                    actx, cl, q, k_cur, v_cur, k_cache, v_cache, out, d_prefix_len,
                    partial_o, partial_m, partial_l,
                    block_size, kv_capacity, num_heads, num_kv_heads, is_causal, sliding_window,
                    "df2_attn_sk1_d256", "df2_attn_sk2_d256");
            }
            return;
        }
    }
    append_dflash2_block_attention_ctrl_bf16_l0(
        actx, cl, q, k_cur, v_cur, k_cache, v_cache, out, d_prefix_len,
        block_size, kv_capacity, num_heads, num_kv_heads, head_dim, is_causal, sliding_window);
}

void dflash2_block_attention_splitk_sycl(
    sycl::queue& q,
    const bf16* q_buf, const bf16* k_cur, const bf16* v_cur,
    const bf16* k_cache, const bf16* v_cache, bf16* out,
    const int32_t* d_prefix_len,
    float* partial_o, float* partial_m, float* partial_l,
    int block_size, int kv_capacity, int num_heads, int num_kv_heads,
    int is_causal, int sliding_window) {
    constexpr int kHeadDim = 128;
    constexpr int kQTile = 4;
    const int total_qh = block_size * num_heads;
    const int q_tiles = (block_size + kQTile - 1) / kQTile;
    const int total_qth = q_tiles * num_heads;
    const size_t wgs1 = static_cast<size_t>((total_qth * kDFlash2AttnSplitK + kDf2AttnSplitKWgSgs - 1) / kDf2AttnSplitKWgSgs);
    const size_t wgs2 = static_cast<size_t>((total_qh + kDf2AttnSplitKWgSgs - 1) / kDf2AttnSplitKWgSgs);
    q.parallel_for(
        sycl::nd_range<1>(sycl::range<1>(wgs1 * 128u), sycl::range<1>(128u)),
        DFlash2BlockAttnSplitKStage1Kernel<kHeadDim, kQTile>{
            q_buf, k_cur, v_cur, k_cache, v_cache, d_prefix_len,
            partial_o, partial_m, partial_l,
            block_size, kv_capacity, num_heads, num_kv_heads, is_causal, sliding_window});
    q.parallel_for(
        sycl::nd_range<1>(sycl::range<1>(wgs2 * 128u), sycl::range<1>(128u)),
        DFlash2BlockAttnSplitKStage2Kernel<kHeadDim>{
            partial_o, partial_m, partial_l, out, total_qh});
}

namespace {

template <int HeadDim, int QTile>
struct DFlash2BlockAttnSplitKBatchStage1Kernel {
    const bf16* q_all;
    const bf16* k_cur_all;
    const bf16* v_cur_all;
    DFlash2BatchAttnSlots slots;
    const int32_t* d_prefix_lens;
    float* partial_o_all;
    float* partial_m_all;
    float* partial_l_all;
    int block_size;
    int num_heads;
    int num_kv_heads;
    int is_causal;
    int sliding_window;
    int q_ld;
    int kv_ld;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<2> item) const {
        constexpr int kElems = HeadDim / 16;
        auto sg = item.get_sub_group();
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int s = static_cast<int>(item.get_group(0));
        const int global_sg = static_cast<int>(item.get_group(1)) * kDf2AttnSplitKWgSgs + sg_id;
        const int q_tiles = (block_size + QTile - 1) / QTile;
        const int total_qth = q_tiles * num_heads;
        if (global_sg >= total_qth * kDFlash2AttnSplitK) return;

        const size_t q_row_stride = static_cast<size_t>(q_ld > 0 ? q_ld : (num_heads * HeadDim));
        const size_t kv_row_stride = static_cast<size_t>(kv_ld > 0 ? kv_ld : (num_kv_heads * HeadDim));
        const size_t blk_q_off = static_cast<size_t>(s * block_size) * static_cast<size_t>(num_heads);
        const bf16* q = q_all + static_cast<size_t>(s * block_size) * q_row_stride;
        const bf16* k_cur = k_cur_all + static_cast<size_t>(s * block_size) * kv_row_stride;
        const bf16* v_cur = v_cur_all + static_cast<size_t>(s * block_size) * kv_row_stride;
        const bf16* k_cache = slots.k_cache[s];
        const bf16* v_cache = slots.v_cache[s];
        const int kv_capacity = slots.kv_capacity[s];
        float* partial_o = partial_o_all + blk_q_off * kDFlash2AttnSplitK * HeadDim;
        float* partial_m = partial_m_all + blk_q_off * kDFlash2AttnSplitK;
        float* partial_l = partial_l_all + blk_q_off * kDFlash2AttnSplitK;

        const int gqa_rep = num_heads / num_kv_heads;
        const int gqa_idx = global_sg % gqa_rep;
        const int rest0 = global_sg / gqa_rep;
        const int split = rest0 % kDFlash2AttnSplitK;
        const int rest1 = rest0 / kDFlash2AttnSplitK;
        const int kh = rest1 % num_kv_heads;
        const int qt_idx = rest1 / num_kv_heads;
        const int h = kh * gqa_rep + gqa_idx;
        const int q_base = qt_idx * QTile;
        const int qt_rem = block_size - q_base;
        const int qt_count = (qt_rem < QTile) ? qt_rem : QTile;
        const int prefix_len = d_prefix_lens[s];

        int win_start[QTile];
        int block_end[QTile];
#pragma unroll
        for (int t = 0; t < QTile; ++t) {
            const int qi = (t < qt_count) ? (q_base + t) : (q_base + qt_count - 1);
            const int q_pos = prefix_len + qi;
            int ws = 0;
            if (sliding_window > 0) {
                const int win_min = q_pos - sliding_window + 1;
                if (win_min > ws) ws = win_min;
            }
            win_start[t] = ws;
            block_end[t] = is_causal ? (qi + 1) : block_size;
        }
        const int kv_start = win_start[0];
        const int win_start_max = win_start[QTile - 1];
        const int prefix_count = (prefix_len > kv_start) ? (prefix_len - kv_start) : 0;
        const int max_block_end = block_end[QTile - 1];
        const int total_steps = prefix_count + max_block_end;

        const int chunk = (total_steps + kDFlash2AttnSplitK - 1) / kDFlash2AttnSplitK;
        const int s_beg = split * chunk;
        const int s_end = (s_beg + chunk < total_steps) ? (s_beg + chunk) : total_steps;

        if (s_beg >= s_end) {
            if (lane == 0) {
#pragma unroll
                for (int t = 0; t < QTile; ++t) {
                    if (t < qt_count) {
                        const int qh = (q_base + t) * num_heads + h;
                        const size_t ml_idx = static_cast<size_t>(qh) * kDFlash2AttnSplitK + static_cast<size_t>(split);
                        partial_m[ml_idx] = -1e30f;
                        partial_l[ml_idx] = 0.0f;
                    }
                }
            }
            return;
        }

        constexpr float kLog2E = 1.4426950408889634f;
        const float scale_log2e = sycl::rsqrt(static_cast<float>(HeadDim)) * kLog2E;
        const int d_lane = lane * kElems;
        float q_reg[QTile][kElems];
        float acc[QTile][kElems];
        float m_val[QTile];
        float l_val[QTile];
#pragma unroll
        for (int t = 0; t < QTile; ++t) {
            m_val[t] = -1e30f;
            l_val[t] = 0.0f;
            if (t < qt_count) {
                const auto qv = *reinterpret_cast<const sycl::vec<bf16, kElems>*>(
                    q + static_cast<size_t>(q_base + t) * q_row_stride + static_cast<size_t>(h) * HeadDim + d_lane);
#pragma unroll
                for (int e = 0; e < kElems; ++e) {
                    q_reg[t][e] = static_cast<float>(qv[e]) * scale_log2e;
                    acc[t][e] = 0.0f;
                }
            } else {
#pragma unroll
                for (int e = 0; e < kElems; ++e) { q_reg[t][e] = 0.0f; acc[t][e] = 0.0f; }
            }
        }

        const size_t kv_stride = static_cast<size_t>(num_kv_heads) * static_cast<size_t>(HeadDim);
        const size_t kh_off = static_cast<size_t>(kh) * static_cast<size_t>(HeadDim) + static_cast<size_t>(d_lane);
        const int prefix_end = (s_end < prefix_count) ? s_end : prefix_count;
        if (s_beg < prefix_end) {
            int kv_pos = kv_start + s_beg;
            int slot = kv_pos % kv_capacity;
            size_t kv_off = static_cast<size_t>(slot) * kv_stride + kh_off;
            const size_t kv_wrap_off = static_cast<size_t>(kv_capacity) * kv_stride;
            for (int step = s_beg; step < prefix_end; ++step) {
                const auto kv = *reinterpret_cast<const sycl::vec<bf16, kElems>*>(k_cache + kv_off);
                float kf[kElems];
#pragma unroll
                for (int e = 0; e < kElems; ++e) kf[e] = static_cast<float>(kv[e]);
                float dot[QTile];
#pragma unroll
                for (int t = 0; t < QTile; ++t) {
                    float d = 0.0f;
#pragma unroll
                    for (int e = 0; e < kElems; ++e) d = sycl::fma(q_reg[t][e], kf[e], d);
                    dot[t] = d;
                }
                const auto vv = *reinterpret_cast<const sycl::vec<bf16, kElems>*>(v_cache + kv_off);
                float vf[kElems];
#pragma unroll
                for (int e = 0; e < kElems; ++e) vf[e] = static_cast<float>(vv[e]);
                if (kv_pos >= win_start_max) {
#pragma unroll
                    for (int t = 0; t < QTile; ++t) {
                        const float score2 = sycl::reduce_over_group(sg, dot[t], sycl::plus<float>{});
                        if (score2 > m_val[t]) {
                            const float exp_old = (m_val[t] <= -1e20f) ? 0.0f : sycl::native::exp2(m_val[t] - score2);
                            l_val[t] = l_val[t] * exp_old + 1.0f;
#pragma unroll
                            for (int e = 0; e < kElems; ++e) acc[t][e] = sycl::fma(acc[t][e], exp_old, vf[e]);
                            m_val[t] = score2;
                        } else {
                            const float exp_cur = sycl::native::exp2(score2 - m_val[t]);
                            l_val[t] += exp_cur;
#pragma unroll
                            for (int e = 0; e < kElems; ++e) acc[t][e] = sycl::fma(exp_cur, vf[e], acc[t][e]);
                        }
                    }
                } else {
#pragma unroll
                    for (int t = 0; t < QTile; ++t) {
                        const float score2 = sycl::reduce_over_group(sg, dot[t], sycl::plus<float>{});
                        if (kv_pos >= win_start[t]) {
                            if (score2 > m_val[t]) {
                                const float exp_old = (m_val[t] <= -1e20f) ? 0.0f : sycl::native::exp2(m_val[t] - score2);
                                l_val[t] = l_val[t] * exp_old + 1.0f;
#pragma unroll
                                for (int e = 0; e < kElems; ++e) acc[t][e] = sycl::fma(acc[t][e], exp_old, vf[e]);
                                m_val[t] = score2;
                            } else {
                                const float exp_cur = sycl::native::exp2(score2 - m_val[t]);
                                l_val[t] += exp_cur;
#pragma unroll
                                for (int e = 0; e < kElems; ++e) acc[t][e] = sycl::fma(exp_cur, vf[e], acc[t][e]);
                            }
                        }
                    }
                }
                ++kv_pos;
                kv_off += kv_stride;
                if (++slot == kv_capacity) { slot = 0; kv_off -= kv_wrap_off; }
            }
        }
        const int cur_beg = (s_beg > prefix_count) ? (s_beg - prefix_count) : 0;
        const int cur_end = (s_end > prefix_count) ? (s_end - prefix_count) : 0;
        if (cur_beg < cur_end) {
            size_t cur_off = static_cast<size_t>(cur_beg) * kv_row_stride + kh_off;
            for (int b_idx = cur_beg; b_idx < cur_end; ++b_idx) {
                const auto kv = *reinterpret_cast<const sycl::vec<bf16, kElems>*>(k_cur + cur_off);
                float kf[kElems];
#pragma unroll
                for (int e = 0; e < kElems; ++e) kf[e] = static_cast<float>(kv[e]);
                float dot[QTile];
#pragma unroll
                for (int t = 0; t < QTile; ++t) {
                    float d = 0.0f;
#pragma unroll
                    for (int e = 0; e < kElems; ++e) d = sycl::fma(q_reg[t][e], kf[e], d);
                    dot[t] = d;
                }
                const auto vv = *reinterpret_cast<const sycl::vec<bf16, kElems>*>(v_cur + cur_off);
                float vf[kElems];
#pragma unroll
                for (int e = 0; e < kElems; ++e) vf[e] = static_cast<float>(vv[e]);
#pragma unroll
                for (int t = 0; t < QTile; ++t) {
                    const float score2 = sycl::reduce_over_group(sg, dot[t], sycl::plus<float>{});
                    if (!is_causal || b_idx < block_end[t]) {
                        if (score2 > m_val[t]) {
                            const float exp_old = (m_val[t] <= -1e20f) ? 0.0f : sycl::native::exp2(m_val[t] - score2);
                            l_val[t] = l_val[t] * exp_old + 1.0f;
#pragma unroll
                            for (int e = 0; e < kElems; ++e) acc[t][e] = sycl::fma(acc[t][e], exp_old, vf[e]);
                            m_val[t] = score2;
                        } else {
                            const float exp_cur = sycl::native::exp2(score2 - m_val[t]);
                            l_val[t] += exp_cur;
#pragma unroll
                            for (int e = 0; e < kElems; ++e) acc[t][e] = sycl::fma(exp_cur, vf[e], acc[t][e]);
                        }
                    }
                }
                cur_off += kv_row_stride;
            }
        }
#pragma unroll
        for (int t = 0; t < QTile; ++t) {
            if (t >= qt_count) continue;
            float mv = m_val[t];
            if (mv > -1e20f) mv *= 0.6931471805599453f;
            const int qh = (q_base + t) * num_heads + h;
            const size_t ml_idx = static_cast<size_t>(qh) * kDFlash2AttnSplitK + static_cast<size_t>(split);
            if (lane == 0) {
                partial_m[ml_idx] = mv;
                partial_l[ml_idx] = l_val[t];
            }
            float* po = partial_o + ml_idx * static_cast<size_t>(HeadDim);
            sycl::vec<float, kElems> out_v;
#pragma unroll
            for (int e = 0; e < kElems; ++e) out_v[e] = acc[t][e];
            *reinterpret_cast<sycl::vec<float, kElems>*>(po + d_lane) = out_v;
        }
    }
};

} // namespace

void dflash2_block_attention_splitk_batch_sycl(
    sycl::queue& q,
    const bf16* q_all, const bf16* k_cur_all, const bf16* v_cur_all,
    const DFlash2BatchAttnSlots& slots, bf16* out_all,
    const int32_t* d_prefix_lens,
    float* partial_o, float* partial_m, float* partial_l,
    int c, int block_size, int num_heads, int num_kv_heads,
    int is_causal, int sliding_window,
    int q_ld, int kv_ld) {
    constexpr int kHeadDim = 128;
    constexpr int kQTile = 4;
    const int total_qh = c * block_size * num_heads;
    const int q_tiles = (block_size + kQTile - 1) / kQTile;
    const int total_qth = q_tiles * num_heads;
    const size_t wgs1 = static_cast<size_t>((total_qth * kDFlash2AttnSplitK + kDf2AttnSplitKWgSgs - 1) / kDf2AttnSplitKWgSgs);
    const size_t wgs2 = static_cast<size_t>((total_qh + kDf2AttnSplitKWgSgs - 1) / kDf2AttnSplitKWgSgs);
    q.parallel_for(
        sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(c), wgs1 * 128u),
                          sycl::range<2>(1, 128u)),
        DFlash2BlockAttnSplitKBatchStage1Kernel<kHeadDim, kQTile>{
            q_all, k_cur_all, v_cur_all, slots, d_prefix_lens,
            partial_o, partial_m, partial_l,
            block_size, num_heads, num_kv_heads, is_causal, sliding_window, q_ld, kv_ld});
    q.parallel_for(
        sycl::nd_range<1>(sycl::range<1>(wgs2 * 128u), sycl::range<1>(128u)),
        DFlash2BlockAttnSplitKStage2Kernel<kHeadDim>{
            partial_o, partial_m, partial_l, out_all, total_qh});
}


// --- Write context K (with RMSNorm + RoPE) and V into ring KV cache reading *d_start_pos ---
struct DFlash2WriteCtxKvCtrlL0Kernel {
    const bf16* k_in;
    const bf16* v_in;
    const bf16* k_norm_weight;
    bf16* k_cache;
    bf16* v_cache;
    const int32_t* d_start_pos;
    int rows;
    int num_kv_heads;
    int head_dim;
    int kv_capacity;
    float rope_theta;
    float eps;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> item) const {
        auto grp = item.get_group();
        auto sg = item.get_sub_group();
        auto smem_ptr = sycl::ext::oneapi::group_local_memory_for_overwrite<float[8]>(grp);
        float* smem = &((*smem_ptr)[0]);

        const size_t group = item.get_group(0);
        const int lid = static_cast<int>(item.get_local_id(0));
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int row = static_cast<int>(group / static_cast<size_t>(num_kv_heads));
        if (row >= rows) return;
        const int kh = static_cast<int>(group % static_cast<size_t>(num_kv_heads));
        const int pos = d_start_pos[0] + row;
        const int slot = pos % kv_capacity;
        const int half = head_dim / 2;

        const bf16* k_src = k_in + group * static_cast<size_t>(head_dim);
        const bf16* v_src = v_in + group * static_cast<size_t>(head_dim);
        const size_t dst_head_offset =
            (static_cast<size_t>(slot) * static_cast<size_t>(num_kv_heads) +
             static_cast<size_t>(kh)) *
            static_cast<size_t>(head_dim);
        bf16* k_dst = k_cache + dst_head_offset;
        bf16* v_dst = v_cache + dst_head_offset;

        float sum_sq = 0.0f;
        for (int d = lid; d < head_dim; d += 128) {
            const float kv = static_cast<float>(k_src[d]);
            sum_sq = sycl::fma(kv, kv, sum_sq);
            v_dst[d] = v_src[d];
        }
        const float sg_sum = sycl::reduce_over_group(sg, sum_sq, sycl::plus<float>{});
        if (lane == 0) smem[sg_id] = sg_sum;
        sycl::group_barrier(grp);
        float total = (lid < 8) ? smem[lid] : 0.0f;
        if (sg_id == 0) {
            total = sycl::reduce_over_group(sg, total, sycl::plus<float>{});
            if (lane == 0) smem[0] = sycl::rsqrt(total / static_cast<float>(head_dim) + eps);
        }
        sycl::group_barrier(grp);
        const float inv_rms = smem[0];
        const float log_theta = sycl::log(rope_theta);

        for (int i = lid; i < half; i += 128) {
            const float n0 = static_cast<float>(bf16(
                static_cast<float>(k_src[i]) * inv_rms * static_cast<float>(k_norm_weight[i])));
            const float n1 = static_cast<float>(bf16(
                static_cast<float>(k_src[i + half]) * inv_rms * static_cast<float>(k_norm_weight[i + half])));
            const float inv_freq = sycl::exp(-log_theta * (2.0f * static_cast<float>(i) / static_cast<float>(head_dim)));
            const float angle = static_cast<float>(pos) * inv_freq;
            const float c = sycl::cos(angle);
            const float s = sycl::sin(angle);
            k_dst[i] = bf16(n0 * c - n1 * s);
            k_dst[i + half] = bf16(n1 * c + n0 * s);
        }
    }
};

void append_dflash2_write_ctx_kv_ctrl_bf16_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    const bf16* k_in, const bf16* v_in, const bf16* k_norm_weight,
    bf16* k_cache, bf16* v_cache,
    const int32_t* d_start_pos,
    int rows, int num_kv_heads, int head_dim, int kv_capacity,
    float rope_theta, float eps) {
    if (rows <= 0 || num_kv_heads <= 0) return;
    if (false) {
        actx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(128), sycl::range<1>(128)),
            DFlash2WriteCtxKvCtrlL0Kernel{nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                          0, 0, 0, 1, 10000.0f, 1e-6f});
    }
    ze_kernel_handle_t zk = get_or_load_l0_kernel<DFlash2WriteCtxKvCtrlL0Kernel>(
        actx, "dflash2_write_ctx_kv_ctrl_bf16", 12);
    l0_check(zeKernelSetArgumentValue(zk, 0, sizeof(k_in), &k_in), "df2_ctxkv arg0");
    l0_check(zeKernelSetArgumentValue(zk, 1, sizeof(v_in), &v_in), "df2_ctxkv arg1");
    l0_check(zeKernelSetArgumentValue(zk, 2, sizeof(k_norm_weight), &k_norm_weight), "df2_ctxkv arg2");
    l0_check(zeKernelSetArgumentValue(zk, 3, sizeof(k_cache), &k_cache), "df2_ctxkv arg3");
    l0_check(zeKernelSetArgumentValue(zk, 4, sizeof(v_cache), &v_cache), "df2_ctxkv arg4");
    l0_check(zeKernelSetArgumentValue(zk, 5, sizeof(d_start_pos), &d_start_pos), "df2_ctxkv arg5");
    l0_check(zeKernelSetArgumentValue(zk, 6, sizeof(rows), &rows), "df2_ctxkv arg6");
    l0_check(zeKernelSetArgumentValue(zk, 7, sizeof(num_kv_heads), &num_kv_heads), "df2_ctxkv arg7");
    l0_check(zeKernelSetArgumentValue(zk, 8, sizeof(head_dim), &head_dim), "df2_ctxkv arg8");
    l0_check(zeKernelSetArgumentValue(zk, 9, sizeof(kv_capacity), &kv_capacity), "df2_ctxkv arg9");
    l0_check(zeKernelSetArgumentValue(zk, 10, sizeof(rope_theta), &rope_theta), "df2_ctxkv arg10");
    l0_check(zeKernelSetArgumentValue(zk, 11, sizeof(eps), &eps), "df2_ctxkv arg11");
    l0_check(zeKernelSetGroupSize(zk, 128, 1, 1), "df2_ctxkv setGroupSize");
    ze_group_count_t d{static_cast<uint32_t>(rows * num_kv_heads), 1, 1};
    l0_check(zeCommandListAppendLaunchKernel(cl, zk, &d, nullptr, 0, nullptr), "df2_ctxkv launch");
}

} // namespace ops
