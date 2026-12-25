#include "MuseGlimmerL0Ops.hpp"

#include <sycl/ext/oneapi/group_local_memory.hpp>

#include <algorithm>
#include <cmath>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace ops {

namespace {

inline void mg_l0_check(ze_result_t r, const char* what) {
    if (r != ZE_RESULT_SUCCESS) {
        std::ostringstream oss;
        oss << "MuseGlimmerL0Ops: " << what << " failed (ze_result=0x" << std::hex << r << ")";
        throw std::runtime_error(oss.str());
    }
}

struct CachedMgKernel {
    sycl::kernel_bundle<sycl::bundle_state::executable> bundle;
    sycl::kernel sk;
    ze_kernel_handle_t zk = nullptr;
};

struct MgKernelKey {
    ze_context_handle_t zctx = nullptr;
    std::string name;
    bool operator==(const MgKernelKey& o) const { return zctx == o.zctx && name == o.name; }
};

struct MgKernelHash {
    size_t operator()(const MgKernelKey& k) const {
        return std::hash<void*>{}(k.zctx) ^ (std::hash<std::string>{}(k.name) << 1);
    }
};

template <typename KernelT>
ze_kernel_handle_t get_or_load_mg_kernel(aurex::Context& actx, const char* name, uint32_t expected_args) {
    static std::mutex s_mu;
    static std::unordered_map<MgKernelKey, std::unique_ptr<CachedMgKernel>, MgKernelHash> s_cache;
    MgKernelKey key{actx.ze_context(), name};
    std::lock_guard<std::mutex> lock(s_mu);
    auto it = s_cache.find(key);
    if (it != s_cache.end()) return it->second->zk;

    auto kid = sycl::get_kernel_id<KernelT>();
    auto bundle = sycl::get_kernel_bundle<sycl::bundle_state::executable>(
        actx.sycl_context(), {actx.sycl_device()}, {kid});
    auto sk = bundle.get_kernel(kid);
    ze_kernel_handle_t zk = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(sk);
    if (!zk) {
        throw std::runtime_error(std::string("MuseGlimmerL0Ops: failed to extract ze_kernel for ") + name);
    }
    ze_kernel_properties_t props{ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES};
    mg_l0_check(zeKernelGetProperties(zk, &props), "zeKernelGetProperties");
    if (props.numKernelArgs != expected_args) {
        std::ostringstream oss;
        oss << "MuseGlimmerL0Ops: ABI mismatch for " << name
            << ": got " << props.numKernelArgs << " args, expected " << expected_args;
        throw std::runtime_error(oss.str());
    }
    auto entry = std::make_unique<CachedMgKernel>(CachedMgKernel{std::move(bundle), std::move(sk), zk});
    auto* raw = entry.get();
    s_cache.emplace(std::move(key), std::move(entry));
    return raw->zk;
}

// --- 1. Tap Capture Kernel ---
struct MgTapCaptureKernel {
    const bf16* src;
    bf16* dst;
    int total_vec;
    int h_vec;
    int tap_stride_vec;
    int tap_off_vec;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> item) const {
        const int i = static_cast<int>(item.get_global_id(0));
        if (i >= total_vec) return;
        const int r = i / h_vec;
        const int c = i - r * h_vec;
        const auto* sv = reinterpret_cast<const sycl::vec<bf16, 8>*>(src);
        auto* dv = reinterpret_cast<sycl::vec<bf16, 8>*>(dst);
        dv[r * tap_stride_vec + tap_off_vec + c] = sv[i];
    }
};

// --- 2. QK-Norm + Precomputed-InvFreq RoPE + KV Cache Write (device d_start_pos) ---
struct MgQkNormRopeKvWriteCtrlKernel {
    const bf16* src;
    bf16* q_dst;
    bf16* g_dst;
    bf16* kc_dst;
    bf16* vc_dst;
    const float* inv_freq; // nullptr => NoPE
    const int32_t* d_start_pos;
    int seq_len;
    int kv_cap;
    int num_heads;
    int num_kv_heads;
    int head_dim;
    float rms_norm_eps;
    float qk_scale_factor;
    int is_sliding;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> item) const {
        constexpr int kSg = 16;
        const int gid = static_cast<int>(item.get_group(0));
        const int lane = static_cast<int>(item.get_local_id(0));
        const int qk_heads_per_tok = num_heads + num_kv_heads;
        if (gid >= seq_len * qk_heads_per_tok) return;

        const int s = gid / qk_heads_per_tok;
        const int h_local = gid - s * qk_heads_per_tok;
        const int pos = (*d_start_pos) + s;
        const int slot = is_sliding ? (pos % kv_cap) : pos;

        const int q_dim = num_heads * head_dim;
        const int kv_dim = num_kv_heads * head_dim;
        const int qkvg_stride = 2 * q_dim + 2 * kv_dim;
        const int half_dim = head_dim / 2;
        const float inv_hd = 1.0f / static_cast<float>(head_dim);
        const bf16* row = src + static_cast<size_t>(s) * static_cast<size_t>(qkvg_stride);

        if (h_local < num_heads) {
            const int h = h_local;
            const bf16* q_in = row + h * head_dim;
            const bf16* g_in = row + q_dim + h * head_dim;
            bf16* q_o = q_dst + static_cast<size_t>(s) * q_dim + h * head_dim;
            bf16* g_o = g_dst + static_cast<size_t>(s) * q_dim + h * head_dim;

            float local_sq = 0.0f;
            for (int d = lane; d < head_dim; d += kSg) {
                const float qv = static_cast<float>(q_in[d]);
                local_sq = sycl::fma(qv, qv, local_sq);
                g_o[d] = g_in[d];
            }
            const float sum_sq = sycl::reduce_over_group(item.get_sub_group(), local_sq, sycl::plus<float>{});
            const float scale = sycl::rsqrt(sum_sq * inv_hd + rms_norm_eps) * qk_scale_factor;

            if (inv_freq) {
                const float fpos = static_cast<float>(pos);
                for (int d = lane; d < half_dim; d += kSg) {
                    const float x0 = static_cast<float>(q_in[d]) * scale;
                    const float x1 = static_cast<float>(q_in[d + half_dim]) * scale;
                    const float ang = fpos * inv_freq[d];
                    const float c = sycl::cos(ang);
                    const float sn = sycl::sin(ang);
                    q_o[d] = bf16(x0 * c - x1 * sn);
                    q_o[d + half_dim] = bf16(x0 * sn + x1 * c);
                }
            } else {
                for (int d = lane; d < head_dim; d += kSg) {
                    q_o[d] = bf16(static_cast<float>(q_in[d]) * scale);
                }
            }
        } else {
            const int hk = h_local - num_heads;
            const bf16* k_in = row + 2 * q_dim + hk * head_dim;
            const bf16* v_in = row + 2 * q_dim + kv_dim + hk * head_dim;
            bf16* k_o = kc_dst + (static_cast<size_t>(hk) * kv_cap + slot) * head_dim;
            bf16* v_o = vc_dst + (static_cast<size_t>(hk) * kv_cap + slot) * head_dim;

            float local_sq = 0.0f;
            for (int d = lane; d < head_dim; d += kSg) {
                const float kv = static_cast<float>(k_in[d]);
                local_sq = sycl::fma(kv, kv, local_sq);
                v_o[d] = v_in[d];
            }
            const float sum_sq = sycl::reduce_over_group(item.get_sub_group(), local_sq, sycl::plus<float>{});
            const float scale = sycl::rsqrt(sum_sq * inv_hd + rms_norm_eps);

            if (inv_freq) {
                const float fpos = static_cast<float>(pos);
                for (int d = lane; d < half_dim; d += kSg) {
                    const float x0 = static_cast<float>(k_in[d]) * scale;
                    const float x1 = static_cast<float>(k_in[d + half_dim]) * scale;
                    const float ang = fpos * inv_freq[d];
                    const float c = sycl::cos(ang);
                    const float sn = sycl::sin(ang);
                    k_o[d] = bf16(x0 * c - x1 * sn);
                    k_o[d + half_dim] = bf16(x0 * sn + x1 * c);
                }
            } else {
                for (int d = lane; d < head_dim; d += kSg) {
                    k_o[d] = bf16(static_cast<float>(k_in[d]) * scale);
                }
            }
        }
    }
};

// --- 3a. GQA 16:1 Shared-KV SLM-Tiled Attention (head_dim=128, gqa=16, WG=256=16 SGs) ---
struct MgAttnGqa16CtrlKernel {
    const bf16* q_ptr;
    const bf16* g_ptr;
    const bf16* kc_ptr;
    const bf16* vc_ptr;
    bf16* o_ptr;
    const int32_t* d_start_pos;
    int seq_len;
    int kv_cap;
    int num_heads;
    int num_kv_heads;
    int sliding_window;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> item) const {
        constexpr int kSg = 16;
        constexpr int kTileT = 8;
        auto grp = item.get_group();
        auto sg = item.get_sub_group();
        auto sm_k = sycl::ext::oneapi::group_local_memory_for_overwrite<bf16[kTileT * 128]>(grp);
        auto sm_v = sycl::ext::oneapi::group_local_memory_for_overwrite<bf16[kTileT * 128]>(grp);

        const int gid = static_cast<int>(item.get_group(0));
        const int lid = static_cast<int>(item.get_local_id(0));
        const int sg_id = lid / kSg; // 0..15 => Q head within GQA group
        const int lane = lid % kSg;

        const int s = gid / num_kv_heads;
        if (s >= seq_len) return;
        const int hk = gid - s * num_kv_heads;
        const int h = hk * 16 + sg_id;
        const int q_dim = num_heads * 128;
        const int q_pos = (*d_start_pos) + s;
        const bool is_sliding = (sliding_window > 0);
        const int t_begin = is_sliding ? std::max(0, q_pos - sliding_window + 1) : 0;
        const int t_end = q_pos + 1;
        constexpr float kAttnScale = 0.08838834764831845f; // 1 / sqrt(128)

        const bf16* q_vec = q_ptr + static_cast<size_t>(s) * q_dim + h * 128;
        float qr[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            qr[i] = static_cast<float>(q_vec[lane + i * kSg]) * kAttnScale;
        }
        const bf16* k_head = kc_ptr + static_cast<size_t>(hk) * kv_cap * 128;
        const bf16* v_head = vc_ptr + static_cast<size_t>(hk) * kv_cap * 128;

        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float m_cur = -1e30f;
        float l_cur = 0.0f;

        // Cooperatively load kTileT=8 KV tokens (1024 bf16 each) using 256 threads x 4 bf16/thread.
        const int t_row = lid >> 5;       // 0..7
        const int d_vec4 = (lid & 31) << 2; // 0..124 step 4

        for (int t0 = t_begin; t0 < t_end; t0 += kTileT) {
            const int tile_n = std::min(kTileT, t_end - t0);
            if (t_row < tile_n) {
                const int t = t0 + t_row;
                const int slot = is_sliding ? (t % kv_cap) : t;
                const auto* kp = reinterpret_cast<const sycl::vec<bf16, 4>*>(k_head + static_cast<size_t>(slot) * 128 + d_vec4);
                const auto* vp = reinterpret_cast<const sycl::vec<bf16, 4>*>(v_head + static_cast<size_t>(slot) * 128 + d_vec4);
                *reinterpret_cast<sycl::vec<bf16, 4>*>(&(*sm_k)[t_row * 128 + d_vec4]) = *kp;
                *reinterpret_cast<sycl::vec<bf16, 4>*>(&(*sm_v)[t_row * 128 + d_vec4]) = *vp;
            }
            sycl::group_barrier(grp);

            for (int j = 0; j < tile_n; ++j) {
                const bf16* kv = &(*sm_k)[j * 128];
                const bf16* vv = &(*sm_v)[j * 128];
                float dot_part = 0.0f;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    dot_part = sycl::fma(qr[i], static_cast<float>(kv[lane + i * kSg]), dot_part);
                }
                const float score = sycl::reduce_over_group(sg, dot_part, sycl::plus<float>{});
                const float m_new = sycl::max(m_cur, score);
                const float alpha = (l_cur > 0.0f) ? sycl::exp(m_cur - m_new) : 0.0f;
                const float p = sycl::exp(score - m_new);
                l_cur = l_cur * alpha + p;
                m_cur = m_new;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    acc[i] = sycl::fma(p, static_cast<float>(vv[lane + i * kSg]), acc[i] * alpha);
                }
            }
            sycl::group_barrier(grp);
        }

        const float inv_l = (l_cur > 0.0f) ? (1.0f / l_cur) : 0.0f;
        const bf16* g_vec = g_ptr + static_cast<size_t>(s) * q_dim + h * 128;
        bf16* o_vec = o_ptr + static_cast<size_t>(s) * q_dim + h * 128;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int d = lane + i * kSg;
            const float gv = static_cast<float>(g_vec[d]);
            const float sig = 1.0f / (1.0f + sycl::exp(-gv));
            o_vec[d] = bf16((acc[i] * inv_l) * sig);
        }
    }
};

// --- 3b. Split-K 8-SG Decode Attention (head_dim=128, seq_len<=7, device d_start_pos) ---
struct MgAttnSplitK8CtrlKernel {
    const bf16* q_ptr;
    const bf16* g_ptr;
    const bf16* kc_ptr;
    const bf16* vc_ptr;
    bf16* o_ptr;
    const int32_t* d_start_pos;
    int kv_cap;
    int num_heads;
    int num_kv_heads;
    int sliding_window;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> item) const {
        constexpr int kSg = 16;
        constexpr int kSgs = 8;
        auto grp = item.get_group();
        auto sg = item.get_sub_group();
        auto sm_m = sycl::ext::oneapi::group_local_memory_for_overwrite<float[kSgs]>(grp);
        auto sm_l = sycl::ext::oneapi::group_local_memory_for_overwrite<float[kSgs]>(grp);
        auto sm_o = sycl::ext::oneapi::group_local_memory_for_overwrite<float[kSgs * 128]>(grp);

        const int qh = static_cast<int>(item.get_group(0));
        const int lid = static_cast<int>(item.get_local_id(0));
        const int sg_id = lid / kSg;
        const int lane = lid % kSg;
        const int s = qh / num_heads;
        const int h = qh - s * num_heads;
        const int gqa_group = num_heads / num_kv_heads;
        const int hk = h / gqa_group;
        const int q_dim = num_heads * 128;
        const int q_pos = (*d_start_pos) + s;
        const bool is_sliding = (sliding_window > 0);
        const int t_begin = is_sliding ? std::max(0, q_pos - sliding_window + 1) : 0;
        const int t_end = q_pos + 1;
        constexpr float kAttnScale = 0.08838834764831845f;

        const bf16* q_vec = q_ptr + static_cast<size_t>(s) * q_dim + h * 128;
        float qr[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            qr[i] = static_cast<float>(q_vec[lane + i * kSg]) * kAttnScale;
        }
        const bf16* k_head = kc_ptr + static_cast<size_t>(hk) * kv_cap * 128;
        const bf16* v_head = vc_ptr + static_cast<size_t>(hk) * kv_cap * 128;

        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float m_cur = -1e30f;
        float l_cur = 0.0f;

        for (int t = t_begin + sg_id; t < t_end; t += kSgs) {
            const int slot = is_sliding ? (t % kv_cap) : t;
            const bf16* k_vec = k_head + static_cast<size_t>(slot) * 128;
            const bf16* v_vec = v_head + static_cast<size_t>(slot) * 128;
            float dot_part = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                dot_part = sycl::fma(qr[i], static_cast<float>(k_vec[lane + i * kSg]), dot_part);
            }
            const float score = sycl::reduce_over_group(sg, dot_part, sycl::plus<float>{});
            const float m_new = sycl::max(m_cur, score);
            const float alpha = (l_cur > 0.0f) ? sycl::exp(m_cur - m_new) : 0.0f;
            const float p = sycl::exp(score - m_new);
            l_cur = l_cur * alpha + p;
            m_cur = m_new;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc[i] = sycl::fma(p, static_cast<float>(v_vec[lane + i * kSg]), acc[i] * alpha);
            }
        }

        if (lane == 0) {
            (*sm_m)[sg_id] = m_cur;
            (*sm_l)[sg_id] = l_cur;
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            (*sm_o)[sg_id * 128 + lane + i * kSg] = acc[i];
        }
        sycl::group_barrier(grp);

        if (sg_id == 0) {
            float m_glob = -1e30f;
            for (int g = 0; g < kSgs; ++g) {
                if ((*sm_l)[g] > 0.0f && (*sm_m)[g] > m_glob) m_glob = (*sm_m)[g];
            }
            float l_glob = 0.0f;
            float out_r[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            for (int g = 0; g < kSgs; ++g) {
                if ((*sm_l)[g] > 0.0f) {
                    const float w = sycl::exp((*sm_m)[g] - m_glob);
                    l_glob += (*sm_l)[g] * w;
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        out_r[i] += (*sm_o)[g * 128 + lane + i * kSg] * w;
                    }
                }
            }
            const float inv_l = (l_glob > 0.0f) ? (1.0f / l_glob) : 0.0f;
            const bf16* g_vec = g_ptr + static_cast<size_t>(s) * q_dim + h * 128;
            bf16* o_vec = o_ptr + static_cast<size_t>(s) * q_dim + h * 128;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int d = lane + i * kSg;
                const float gv = static_cast<float>(g_vec[d]);
                const float sig = 1.0f / (1.0f + sycl::exp(-gv));
                o_vec[d] = bf16((out_r[i] * inv_l) * sig);
            }
        }
    }
};

// --- 4. Vectorized Softcap Kernel ---
struct MgScaleSoftcapVec8Kernel {
    bf16* ptr;
    float mult;
    float inv_cap;
    float cap;
    int n_vec;
    int n_total;
    int use_cap;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> item) const {
        const int i = static_cast<int>(item.get_global_id(0));
        if (i < n_vec) {
            auto* vptr = reinterpret_cast<sycl::vec<bf16, 8>*>(ptr);
            sycl::vec<float, 8> vf = vptr[i].template convert<float>() * mult;
            if (use_cap) {
#pragma unroll
                for (int k = 0; k < 8; ++k) vf[k] = sycl::tanh(vf[k] * inv_cap) * cap;
            }
            vptr[i] = vf.template convert<bf16>();
            return;
        }
        if (i == n_vec) {
            for (int j = n_vec * 8; j < n_total; ++j) {
                float x = static_cast<float>(ptr[j]) * mult;
                if (use_cap) x = sycl::tanh(x * inv_cap) * cap;
                ptr[j] = bf16(x);
            }
        }
    }
};

} // namespace

void append_muse_glimmer_tap_capture_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    const bf16* src_hidden, bf16* aux_concat,
    int rows, int H, int num_taps, int tap_idx) {
    if (rows <= 0 || H <= 0 || (H & 7) != 0) {
        throw std::invalid_argument("append_muse_glimmer_tap_capture_l0: invalid geometry");
    }
    const int h_vec = H >> 3;
    const int total_vec = rows * h_vec;
    const int tap_stride_vec = num_taps * h_vec;
    const int tap_off_vec = tap_idx * h_vec;
    if (false) {
        actx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(128), sycl::range<1>(128)),
            MgTapCaptureKernel{nullptr, nullptr, 0, 1, 1, 0});
    }
    ze_kernel_handle_t zk = get_or_load_mg_kernel<MgTapCaptureKernel>(actx, "mg_tap_capture", 6);
    mg_l0_check(zeKernelSetArgumentValue(zk, 0, sizeof(src_hidden), &src_hidden), "tap arg0");
    mg_l0_check(zeKernelSetArgumentValue(zk, 1, sizeof(aux_concat), &aux_concat), "tap arg1");
    mg_l0_check(zeKernelSetArgumentValue(zk, 2, sizeof(total_vec), &total_vec), "tap arg2");
    mg_l0_check(zeKernelSetArgumentValue(zk, 3, sizeof(h_vec), &h_vec), "tap arg3");
    mg_l0_check(zeKernelSetArgumentValue(zk, 4, sizeof(tap_stride_vec), &tap_stride_vec), "tap arg4");
    mg_l0_check(zeKernelSetArgumentValue(zk, 5, sizeof(tap_off_vec), &tap_off_vec), "tap arg5");
    constexpr uint32_t wg = 128;
    const uint32_t wgs = static_cast<uint32_t>((total_vec + wg - 1) / wg);
    mg_l0_check(zeKernelSetGroupSize(zk, wg, 1, 1), "setGroupSize(tap)");
    ze_group_count_t d{wgs, 1, 1};
    mg_l0_check(zeCommandListAppendLaunchKernel(cl, zk, &d, nullptr, 0, nullptr), "append(tap)");
}

void append_muse_glimmer_qk_norm_rope_kv_write_ctrl_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    const bf16* qkvg, bf16* q_out, bf16* gate_out,
    bf16* k_cache, bf16* v_cache,
    const float* inv_freq_dev,
    const int32_t* d_start_pos,
    int seq_len, int kv_cap,
    int num_heads, int num_kv_heads, int head_dim,
    float rms_norm_eps, float qk_scale_factor,
    int is_sliding) {
    if (seq_len <= 0) return;
    if (false) {
        actx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(16), sycl::range<1>(16)),
            MgQkNormRopeKvWriteCtrlKernel{nullptr, nullptr, nullptr, nullptr, nullptr,
                                          nullptr, nullptr, 0, 0, 0, 0, 0, 0.0f, 0.0f, 0});
    }
    ze_kernel_handle_t zk = get_or_load_mg_kernel<MgQkNormRopeKvWriteCtrlKernel>(actx, "mg_qk_rope_kv_ctrl", 15);
    mg_l0_check(zeKernelSetArgumentValue(zk, 0, sizeof(qkvg), &qkvg), "qk arg0");
    mg_l0_check(zeKernelSetArgumentValue(zk, 1, sizeof(q_out), &q_out), "qk arg1");
    mg_l0_check(zeKernelSetArgumentValue(zk, 2, sizeof(gate_out), &gate_out), "qk arg2");
    mg_l0_check(zeKernelSetArgumentValue(zk, 3, sizeof(k_cache), &k_cache), "qk arg3");
    mg_l0_check(zeKernelSetArgumentValue(zk, 4, sizeof(v_cache), &v_cache), "qk arg4");
    mg_l0_check(zeKernelSetArgumentValue(zk, 5, sizeof(inv_freq_dev), &inv_freq_dev), "qk arg5");
    mg_l0_check(zeKernelSetArgumentValue(zk, 6, sizeof(d_start_pos), &d_start_pos), "qk arg6");
    mg_l0_check(zeKernelSetArgumentValue(zk, 7, sizeof(seq_len), &seq_len), "qk arg7");
    mg_l0_check(zeKernelSetArgumentValue(zk, 8, sizeof(kv_cap), &kv_cap), "qk arg8");
    mg_l0_check(zeKernelSetArgumentValue(zk, 9, sizeof(num_heads), &num_heads), "qk arg9");
    mg_l0_check(zeKernelSetArgumentValue(zk, 10, sizeof(num_kv_heads), &num_kv_heads), "qk arg10");
    mg_l0_check(zeKernelSetArgumentValue(zk, 11, sizeof(head_dim), &head_dim), "qk arg11");
    mg_l0_check(zeKernelSetArgumentValue(zk, 12, sizeof(rms_norm_eps), &rms_norm_eps), "qk arg12");
    mg_l0_check(zeKernelSetArgumentValue(zk, 13, sizeof(qk_scale_factor), &qk_scale_factor), "qk arg13");
    mg_l0_check(zeKernelSetArgumentValue(zk, 14, sizeof(is_sliding), &is_sliding), "qk arg14");
    const uint32_t wgs = static_cast<uint32_t>(seq_len * (num_heads + num_kv_heads));
    mg_l0_check(zeKernelSetGroupSize(zk, 16, 1, 1), "setGroupSize(qk)");
    ze_group_count_t d{wgs, 1, 1};
    mg_l0_check(zeCommandListAppendLaunchKernel(cl, zk, &d, nullptr, 0, nullptr), "append(qk)");
}

void append_muse_glimmer_attention_ctrl_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    const bf16* q, const bf16* gate,
    const bf16* k_cache, const bf16* v_cache, bf16* out,
    const int32_t* d_start_pos,
    int seq_len, int kv_cap,
    int num_heads, int num_kv_heads, int head_dim,
    int sliding_window) {
    if (seq_len <= 0) return;
    if (head_dim != 128) {
        throw std::invalid_argument("append_muse_glimmer_attention_ctrl_l0: requires head_dim == 128");
    }
    const int gqa = num_heads / num_kv_heads;
    if (gqa == 16 && seq_len >= 8) {
        if (false) {
            actx.sycl_queue().parallel_for(
                sycl::nd_range<1>(sycl::range<1>(256), sycl::range<1>(256)),
                MgAttnGqa16CtrlKernel{nullptr, nullptr, nullptr, nullptr, nullptr,
                                      nullptr, 0, 0, 0, 0, 0});
        }
        ze_kernel_handle_t zk = get_or_load_mg_kernel<MgAttnGqa16CtrlKernel>(actx, "mg_attn_gqa16_ctrl", 11);
        mg_l0_check(zeKernelSetArgumentValue(zk, 0, sizeof(q), &q), "a16 arg0");
        mg_l0_check(zeKernelSetArgumentValue(zk, 1, sizeof(gate), &gate), "a16 arg1");
        mg_l0_check(zeKernelSetArgumentValue(zk, 2, sizeof(k_cache), &k_cache), "a16 arg2");
        mg_l0_check(zeKernelSetArgumentValue(zk, 3, sizeof(v_cache), &v_cache), "a16 arg3");
        mg_l0_check(zeKernelSetArgumentValue(zk, 4, sizeof(out), &out), "a16 arg4");
        mg_l0_check(zeKernelSetArgumentValue(zk, 5, sizeof(d_start_pos), &d_start_pos), "a16 arg5");
        mg_l0_check(zeKernelSetArgumentValue(zk, 6, sizeof(seq_len), &seq_len), "a16 arg6");
        mg_l0_check(zeKernelSetArgumentValue(zk, 7, sizeof(kv_cap), &kv_cap), "a16 arg7");
        mg_l0_check(zeKernelSetArgumentValue(zk, 8, sizeof(num_heads), &num_heads), "a16 arg8");
        mg_l0_check(zeKernelSetArgumentValue(zk, 9, sizeof(num_kv_heads), &num_kv_heads), "a16 arg9");
        mg_l0_check(zeKernelSetArgumentValue(zk, 10, sizeof(sliding_window), &sliding_window), "a16 arg10");
        const uint32_t wgs = static_cast<uint32_t>(seq_len * num_kv_heads);
        mg_l0_check(zeKernelSetGroupSize(zk, 256, 1, 1), "setGroupSize(a16)");
        ze_group_count_t d{wgs, 1, 1};
        mg_l0_check(zeCommandListAppendLaunchKernel(cl, zk, &d, nullptr, 0, nullptr), "append(a16)");
        return;
    }

    if (false) {
        actx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(128), sycl::range<1>(128)),
            MgAttnSplitK8CtrlKernel{nullptr, nullptr, nullptr, nullptr, nullptr,
                                    nullptr, 0, 0, 0, 0});
    }
    ze_kernel_handle_t zk = get_or_load_mg_kernel<MgAttnSplitK8CtrlKernel>(actx, "mg_attn_sk8_ctrl", 10);
    mg_l0_check(zeKernelSetArgumentValue(zk, 0, sizeof(q), &q), "a8 arg0");
    mg_l0_check(zeKernelSetArgumentValue(zk, 1, sizeof(gate), &gate), "a8 arg1");
    mg_l0_check(zeKernelSetArgumentValue(zk, 2, sizeof(k_cache), &k_cache), "a8 arg2");
    mg_l0_check(zeKernelSetArgumentValue(zk, 3, sizeof(v_cache), &v_cache), "a8 arg3");
    mg_l0_check(zeKernelSetArgumentValue(zk, 4, sizeof(out), &out), "a8 arg4");
    mg_l0_check(zeKernelSetArgumentValue(zk, 5, sizeof(d_start_pos), &d_start_pos), "a8 arg5");
    mg_l0_check(zeKernelSetArgumentValue(zk, 6, sizeof(kv_cap), &kv_cap), "a8 arg6");
    mg_l0_check(zeKernelSetArgumentValue(zk, 7, sizeof(num_heads), &num_heads), "a8 arg7");
    mg_l0_check(zeKernelSetArgumentValue(zk, 8, sizeof(num_kv_heads), &num_kv_heads), "a8 arg8");
    mg_l0_check(zeKernelSetArgumentValue(zk, 9, sizeof(sliding_window), &sliding_window), "a8 arg9");
    const uint32_t wgs = static_cast<uint32_t>(seq_len * num_heads);
    mg_l0_check(zeKernelSetGroupSize(zk, 128, 1, 1), "setGroupSize(a8)");
    ze_group_count_t d{wgs, 1, 1};
    mg_l0_check(zeCommandListAppendLaunchKernel(cl, zk, &d, nullptr, 0, nullptr), "append(a8)");
}

void append_muse_glimmer_scale_softcap_bf16_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    bf16* logits_bf16, float output_multiplier, float softcap, int n) {
    if (n <= 0 || (output_multiplier == 1.0f && softcap <= 0.0f)) return;
    const int n_vec = n >> 3;
    const float inv_cap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;
    const int use_cap = (softcap > 0.0f) ? 1 : 0;
    if (false) {
        actx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(256), sycl::range<1>(256)),
            MgScaleSoftcapVec8Kernel{nullptr, 1.0f, 0.0f, 0.0f, 0, 0, 0});
    }
    ze_kernel_handle_t zk = get_or_load_mg_kernel<MgScaleSoftcapVec8Kernel>(actx, "mg_softcap_v8", 7);
    mg_l0_check(zeKernelSetArgumentValue(zk, 0, sizeof(logits_bf16), &logits_bf16), "sc arg0");
    mg_l0_check(zeKernelSetArgumentValue(zk, 1, sizeof(output_multiplier), &output_multiplier), "sc arg1");
    mg_l0_check(zeKernelSetArgumentValue(zk, 2, sizeof(inv_cap), &inv_cap), "sc arg2");
    mg_l0_check(zeKernelSetArgumentValue(zk, 3, sizeof(softcap), &softcap), "sc arg3");
    mg_l0_check(zeKernelSetArgumentValue(zk, 4, sizeof(n_vec), &n_vec), "sc arg4");
    mg_l0_check(zeKernelSetArgumentValue(zk, 5, sizeof(n), &n), "sc arg5");
    mg_l0_check(zeKernelSetArgumentValue(zk, 6, sizeof(use_cap), &use_cap), "sc arg6");
    constexpr uint32_t wg = 256;
    const uint32_t total_items = static_cast<uint32_t>(n_vec + 1);
    const uint32_t wgs = (total_items + wg - 1) / wg;
    mg_l0_check(zeKernelSetGroupSize(zk, wg, 1, 1), "setGroupSize(sc)");
    ze_group_count_t d{wgs, 1, 1};
    mg_l0_check(zeCommandListAppendLaunchKernel(cl, zk, &d, nullptr, 0, nullptr), "append(sc)");
}

} // namespace ops
