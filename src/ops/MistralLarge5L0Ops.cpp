#include "MistralLarge5L0Ops.hpp"

#include <sycl/ext/oneapi/group_local_memory.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace ops {

namespace {

inline void ml5_l0_check(ze_result_t r, const char* what) {
    if (r != ZE_RESULT_SUCCESS) {
        std::ostringstream oss;
        oss << "MistralLarge5L0Ops: " << what << " failed (ze_result=0x" << std::hex << r << ")";
        throw std::runtime_error(oss.str());
    }
}

struct CachedMl5Kernel {
    sycl::kernel_bundle<sycl::bundle_state::executable> bundle;
    sycl::kernel sk;
    ze_kernel_handle_t zk = nullptr;
};

struct Ml5KernelKey {
    ze_context_handle_t zctx = nullptr;
    std::string name;
    bool operator==(const Ml5KernelKey& o) const { return zctx == o.zctx && name == o.name; }
};

struct Ml5KernelHash {
    size_t operator()(const Ml5KernelKey& k) const {
        return std::hash<void*>{}(k.zctx) ^ (std::hash<std::string>{}(k.name) << 1);
    }
};

template <typename KernelT>
ze_kernel_handle_t get_or_load_ml5_kernel(aurex::Context& actx, const char* name, uint32_t expected_args) {
    static std::mutex s_mu;
    static std::unordered_map<Ml5KernelKey, std::unique_ptr<CachedMl5Kernel>, Ml5KernelHash> s_cache;
    Ml5KernelKey key{actx.ze_context(), name};
    std::lock_guard<std::mutex> lock(s_mu);
    auto it = s_cache.find(key);
    if (it != s_cache.end()) return it->second->zk;

    auto kid = sycl::get_kernel_id<KernelT>();
    auto bundle = sycl::get_kernel_bundle<sycl::bundle_state::executable>(
        actx.sycl_context(), {actx.sycl_device()}, {kid});
    auto sk = bundle.get_kernel(kid);
    ze_kernel_handle_t zk = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(sk);
    if (!zk) {
        throw std::runtime_error(std::string("MistralLarge5L0Ops: failed to extract ze_kernel for ") + name);
    }
    ze_kernel_properties_t props{ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES};
    ml5_l0_check(zeKernelGetProperties(zk, &props), "zeKernelGetProperties");
    if (props.numKernelArgs != expected_args) {
        std::ostringstream oss;
        oss << "MistralLarge5L0Ops: ABI mismatch for " << name
            << ": got " << props.numKernelArgs << " args, expected " << expected_args;
        throw std::runtime_error(oss.str());
    }
    auto entry = std::make_unique<CachedMl5Kernel>(CachedMl5Kernel{std::move(bundle), std::move(sk), zk});
    auto* raw = entry.get();
    s_cache.emplace(std::move(key), std::move(entry));
    return raw->zk;
}

inline float ml5_sigmoid_f32(float x) {
    return 1.0f / (1.0f + sycl::exp(-x));
}

inline float ml5_silu_f32(float x) {
    return x / (1.0f + sycl::exp(-x));
}

inline float ml5_softplus_f32(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return sycl::exp(x);
    return sycl::log1p(sycl::exp(x));
}

inline float ml5_tanh_safe_f32(float x) {
    if (x > 20.0f) return 1.0f;
    if (x < -20.0f) return -1.0f;
    const float ax = sycl::fabs(x);
    const float e = sycl::exp(-2.0f * ax);
    const float t = (1.0f - e) / (1.0f + e);
    return (x >= 0.0f) ? t : -t;
}

inline float ml5_u32_as_f32(uint32_t u) noexcept {
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

inline float ml5_bf16_pair_dot_f32(uint32_t xv, uint32_t wv) noexcept {
    const float x0 = ml5_u32_as_f32(xv << 16);
    const float x1 = ml5_u32_as_f32(xv & 0xFFFF0000u);
    const float w0 = ml5_u32_as_f32(wv << 16);
    const float w1 = ml5_u32_as_f32(wv & 0xFFFF0000u);
    return x0 * w0 + x1 * w1;
}

inline uint32_t ml5_float_to_ordered_u32(float f) noexcept {
    if (f == 0.0f) f = 0.0f;
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(uint32_t));
    const uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

// --- 1. Wide Residual Init (T=1) ---
struct Ml5WideResInitKernel {
    const bf16* src;
    bf16* dst;
    int num_streams;
    int hidden;
    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        const int idx = static_cast<int>(it.get_global_linear_id());
        if (idx >= num_streams * hidden) return;
        const int d = idx % hidden;
        dst[idx] = src[d];
    }
};

// --- 2. Wide Read RMSNorm (T=1, S <= 8) ---
struct Ml5WideReadRmsNormKernel {
    const bf16* st;
    const bf16* rl;
    const bf16* nw;
    bf16* out;
    int num_streams;
    int hidden;
    float eps;
    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        constexpr int kWg = 256;
        constexpr int kSgs = kWg / 16;
        auto& smem = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[kSgs]>(it.get_group());
        const int lid = static_cast<int>(it.get_local_id(0));
        auto sg = it.get_sub_group();
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());

        float factors[8];
        for (int s = 0; s < num_streams; ++s) {
            factors[s] = static_cast<float>(bf16(ml5_sigmoid_f32(static_cast<float>(rl[s]))));
        }
        float sum_sq = 0.0f;
        for (int d = lid; d < hidden; d += kWg) {
            float acc = 0.0f;
            for (int s = 0; s < num_streams; ++s) {
                acc += static_cast<float>(st[s * hidden + d]) * factors[s];
            }
            const bf16 mix_b = bf16(acc);
            out[d] = mix_b;
            const float m = static_cast<float>(mix_b);
            sum_sq += m * m;
        }
        const float sg_sum = sycl::reduce_over_group(sg, sum_sq, sycl::plus<float>());
        if (lane == 0) smem[sg_id] = sg_sum;
        it.barrier(sycl::access::fence_space::local_space);
        if (sg_id == 0) {
            const float v = (lane < kSgs) ? smem[lane] : 0.0f;
            const float total_sq = sycl::reduce_over_group(sg, v, sycl::plus<float>());
            if (lane == 0) smem[0] = sycl::rsqrt(total_sq / static_cast<float>(hidden) + eps);
        }
        it.barrier(sycl::access::fence_space::local_space);
        const float inv = smem[0];
        for (int d = lid; d < hidden; d += kWg) {
            out[d] = bf16(static_cast<float>(out[d]) * inv * static_cast<float>(nw[d]));
        }
    }
};

// --- 3. Wide Write Inplace (T=1) ---
struct Ml5WideWriteInplaceKernel {
    bf16* st;
    const bf16* upd;
    const bf16* wl;
    const bf16* rl;
    int num_streams;
    int hidden;
    float max_forget;
    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        const int idx = static_cast<int>(it.get_global_linear_id());
        if (idx >= num_streams * hidden) return;
        const int s = idx / hidden;
        const int d = idx - s * hidden;
        const float w = 2.0f * ml5_sigmoid_f32(static_cast<float>(wl[s]));
        const float ret = 1.0f - max_forget * ml5_sigmoid_f32(-static_cast<float>(rl[s]));
        const float cur = static_cast<float>(st[idx]);
        const float u = static_cast<float>(upd[d]);
        st[idx] = bf16(cur * ret + u * w);
    }
};

// --- 4. Fused Add + Wide Write Inplace (T=1) ---
struct Ml5AddWideWriteInplaceKernel {
    bf16* st;
    const bf16* a;
    const bf16* b;
    const bf16* wl;
    const bf16* rl;
    int num_streams;
    int hidden;
    float max_forget;
    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        const int idx = static_cast<int>(it.get_global_linear_id());
        if (idx >= num_streams * hidden) return;
        const int s = idx / hidden;
        const int d = idx - s * hidden;
        const float w = 2.0f * ml5_sigmoid_f32(static_cast<float>(wl[s]));
        const float ret = 1.0f - max_forget * ml5_sigmoid_f32(-static_cast<float>(rl[s]));
        const float cur = static_cast<float>(st[idx]);
        const bf16 upd_b = bf16(static_cast<float>(a[d]) + static_cast<float>(b[d]));
        st[idx] = bf16(cur * ret + static_cast<float>(upd_b) * w);
    }
};

// --- 4b. Fused Wide Write (+ Optional Add) + Single/Dual Wide Read RMSNorm (T=1) ---
template <bool FuseAdd, bool DualRead>
struct Ml5WideWriteReadRmsNormKernel {
    bf16* st;
    const bf16* a;
    const bf16* b;
    const bf16* wl;
    const bf16* retl;
    const bf16* rl0;
    const bf16* nw0;
    bf16* out0;
    const bf16* rl1;
    const bf16* nw1;
    bf16* out1;
    int num_streams;
    int hidden;
    float max_forget;
    float eps;
    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        constexpr int kWg = 256;
        constexpr int kSgs = kWg / 16;
        auto& smem = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[DualRead ? (2 * kSgs) : kSgs]>(it.get_group());
        const int lid = static_cast<int>(it.get_local_id(0));
        auto sg = it.get_sub_group();
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());

        float wf[8], retf[8], rf0[8], rf1[8];
        for (int s = 0; s < num_streams; ++s) {
            wf[s] = 2.0f * ml5_sigmoid_f32(static_cast<float>(wl[s]));
            retf[s] = 1.0f - max_forget * ml5_sigmoid_f32(-static_cast<float>(retl[s]));
            rf0[s] = static_cast<float>(bf16(ml5_sigmoid_f32(static_cast<float>(rl0[s]))));
            if constexpr (DualRead) {
                rf1[s] = static_cast<float>(bf16(ml5_sigmoid_f32(static_cast<float>(rl1[s]))));
            }
        }
        float sq0 = 0.0f;
        float sq1 = 0.0f;
        for (int d = lid; d < hidden; d += kWg) {
            const float u = FuseAdd
                ? static_cast<float>(bf16(static_cast<float>(a[d]) + static_cast<float>(b[d])))
                : static_cast<float>(a[d]);
            float acc0 = 0.0f;
            float acc1 = 0.0f;
            for (int s = 0; s < num_streams; ++s) {
                const int idx = s * hidden + d;
                const bf16 new_st = bf16(static_cast<float>(st[idx]) * retf[s] + u * wf[s]);
                st[idx] = new_st;
                const float nsf = static_cast<float>(new_st);
                acc0 += nsf * rf0[s];
                if constexpr (DualRead) acc1 += nsf * rf1[s];
            }
            const bf16 m0b = bf16(acc0);
            out0[d] = m0b;
            const float m0 = static_cast<float>(m0b);
            sq0 += m0 * m0;
            if constexpr (DualRead) {
                const bf16 m1b = bf16(acc1);
                out1[d] = m1b;
                const float m1 = static_cast<float>(m1b);
                sq1 += m1 * m1;
            }
        }
        const float sg0 = sycl::reduce_over_group(sg, sq0, sycl::plus<float>());
        if (lane == 0) smem[sg_id] = sg0;
        if constexpr (DualRead) {
            const float sg1 = sycl::reduce_over_group(sg, sq1, sycl::plus<float>());
            if (lane == 0) smem[kSgs + sg_id] = sg1;
        }
        it.barrier(sycl::access::fence_space::local_space);
        if (sg_id == 0) {
            const float v0 = (lane < kSgs) ? smem[lane] : 0.0f;
            const float t0 = sycl::reduce_over_group(sg, v0, sycl::plus<float>());
            if (lane == 0) smem[0] = sycl::rsqrt(t0 / static_cast<float>(hidden) + eps);
            if constexpr (DualRead) {
                const float v1 = (lane < kSgs) ? smem[kSgs + lane] : 0.0f;
                const float t1 = sycl::reduce_over_group(sg, v1, sycl::plus<float>());
                if (lane == 0) smem[kSgs] = sycl::rsqrt(t1 / static_cast<float>(hidden) + eps);
            }
        }
        it.barrier(sycl::access::fence_space::local_space);
        const float inv0 = smem[0];
        const float inv1 = DualRead ? smem[kSgs] : 0.0f;
        for (int d = lid; d < hidden; d += kWg) {
            out0[d] = bf16(static_cast<float>(out0[d]) * inv0 * static_cast<float>(nw0[d]));
            if constexpr (DualRead) {
                out1[d] = bf16(static_cast<float>(out1[d]) * inv1 * static_cast<float>(nw1[d]));
            }
        }
    }
};

// Separate explicit-arg wrappers so L0 numKernelArgs matches the exact active parameter list.
struct Ml5WwRnKernel {
    bf16* st; const bf16* upd; const bf16* wl; const bf16* retl;
    const bf16* rl0; const bf16* nw0; bf16* out0;
    int num_streams; int hidden; float max_forget; float eps;
    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        Ml5WideWriteReadRmsNormKernel<false, false>{
            st, upd, nullptr, wl, retl, rl0, nw0, out0, nullptr, nullptr, nullptr,
            num_streams, hidden, max_forget, eps}(it);
    }
};
struct Ml5AwwRnKernel {
    bf16* st; const bf16* a; const bf16* b; const bf16* wl; const bf16* retl;
    const bf16* rl0; const bf16* nw0; bf16* out0;
    int num_streams; int hidden; float max_forget; float eps;
    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        Ml5WideWriteReadRmsNormKernel<true, false>{
            st, a, b, wl, retl, rl0, nw0, out0, nullptr, nullptr, nullptr,
            num_streams, hidden, max_forget, eps}(it);
    }
};
struct Ml5WwDrnKernel {
    bf16* st; const bf16* upd; const bf16* wl; const bf16* retl;
    const bf16* rl0; const bf16* nw0; bf16* out0;
    const bf16* rl1; const bf16* nw1; bf16* out1;
    int num_streams; int hidden; float max_forget; float eps;
    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        Ml5WideWriteReadRmsNormKernel<false, true>{
            st, upd, nullptr, wl, retl, rl0, nw0, out0, rl1, nw1, out1,
            num_streams, hidden, max_forget, eps}(it);
    }
};
struct Ml5AwwDrnKernel {
    bf16* st; const bf16* a; const bf16* b; const bf16* wl; const bf16* retl;
    const bf16* rl0; const bf16* nw0; bf16* out0;
    const bf16* rl1; const bf16* nw1; bf16* out1;
    int num_streams; int hidden; float max_forget; float eps;
    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        Ml5WideWriteReadRmsNormKernel<true, true>{
            st, a, b, wl, retl, rl0, nw0, out0, rl1, nw1, out1,
            num_streams, hidden, max_forget, eps}(it);
    }
};

// --- 5. Clamped ReLU2 BF16 ---
struct Ml5ClampedRelu2Kernel {
    const bf16* src;
    bf16* dst;
    int numel;
    float clamp_scale;
    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        const int idx = static_cast<int>(it.get_global_linear_id());
        if (idx >= numel) return;
        const float xf = static_cast<float>(src[idx]);
        if (!(xf > 0.0f)) {
            dst[idx] = bf16(0.0f);
            return;
        }
        const bf16 c = bf16(clamp_scale * ml5_tanh_safe_f32(xf / clamp_scale));
        const float r = static_cast<float>(c);
        dst[idx] = (r > 0.0f) ? bf16(r * r) : bf16(0.0f);
    }
};

// --- 6. BF16 Linear Projection (T=1, 1 row/WG x 8 SGs, 128-bit vec loads when in_dim % 8 == 0) ---
template <bool OutF32>
struct Ml5LinearBf16WKernel {
    const bf16* x;
    const bf16* w;
    void* y;
    int in_dim;
    int out_dim;
    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        constexpr int kSgsPerWg = 8;
        auto& smem = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[kSgsPerWg]>(it.get_group());
        const int n = static_cast<int>(it.get_group(0));
        if (n >= out_dim) return;
        auto sg = it.get_sub_group();
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int tid = sg_id * 16 + lane;
        const bf16* wr = w + static_cast<size_t>(n) * in_dim;
        float acc = 0.0f;
        if ((in_dim & 7) == 0) {
            const int n_vec = in_dim >> 3;
            const auto* xv = reinterpret_cast<const sycl::vec<uint32_t, 4>*>(x);
            const auto* wv = reinterpret_cast<const sycl::vec<uint32_t, 4>*>(wr);
            for (int i = tid; i < n_vec; i += (kSgsPerWg * 16)) {
                const auto ax = xv[i];
                const auto aw = wv[i];
                acc += ml5_bf16_pair_dot_f32(ax[0], aw[0]) +
                       ml5_bf16_pair_dot_f32(ax[1], aw[1]) +
                       ml5_bf16_pair_dot_f32(ax[2], aw[2]) +
                       ml5_bf16_pair_dot_f32(ax[3], aw[3]);
            }
        } else {
            for (int k = tid; k < in_dim; k += (kSgsPerWg * 16)) {
                acc += static_cast<float>(x[k]) * static_cast<float>(wr[k]);
            }
        }
        const float sg_sum = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
        if (lane == 0) smem[sg_id] = sg_sum;
        it.barrier(sycl::access::fence_space::local_space);
        if (sg_id == 0) {
            const float v = (lane < kSgsPerWg) ? smem[lane] : 0.0f;
            const float sum = sycl::reduce_over_group(sg, v, sycl::plus<float>());
            if (lane == 0) {
                if constexpr (OutF32) static_cast<float*>(y)[n] = sum;
                else static_cast<bf16*>(y)[n] = bf16(sum);
            }
        }
    }
};

// --- 7. MoE Router Sigmoid + Bias + TopK (T=1, E <= 1024, top_k <= 32) ---
struct Ml5MoeRouterTopkKernel {
    const float* lp;
    const float* bp;
    int32_t* id_out;
    float* w_out;
    int num_experts;
    int top_k;
    float routed_scale;
    int bias_on_logits;
    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        constexpr int kWg = 256;
        constexpr int kSgs = kWg / 16;
        auto& s_keys = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[1024]>(it.get_group());
        auto& s_scores = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[1024]>(it.get_group());
        auto& smem_k = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[kSgs]>(it.get_group());
        auto& smem_e = *sycl::ext::oneapi::group_local_memory_for_overwrite<int[kSgs]>(it.get_group());
        auto& smem_win = *sycl::ext::oneapi::group_local_memory_for_overwrite<int[1]>(it.get_group());
        const int lid = static_cast<int>(it.get_local_id(0));
        auto sg = it.get_sub_group();
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());

        if (num_experts <= 512) {
            // Fast 256-thread all-register path (<= 2 experts/thread, zero SLM key scans).
            const int e0 = lid;
            const int e1 = lid + kWg;
            float k0 = -1e38f, k1 = -1e38f;
            if (e0 < num_experts) {
                const float lg = lp[e0];
                const float sc = ml5_sigmoid_f32(lg);
                s_scores[e0] = sc;
                k0 = bias_on_logits ? (lg + bp[e0]) : (sc + bp[e0]);
            }
            if (e1 < num_experts) {
                const float lg = lp[e1];
                const float sc = ml5_sigmoid_f32(lg);
                s_scores[e1] = sc;
                k1 = bias_on_logits ? (lg + bp[e1]) : (sc + bp[e1]);
            }
            float w_sum = 0.0f;
            for (int k = 0; k < top_k; ++k) {
                float best_k = k0;
                int best_e = (k0 > -1e37f) ? e0 : 0x7FFFFFFF;
                if (k1 > best_k) {
                    best_k = k1;
                    best_e = e1;
                }
                const float sg_max = sycl::reduce_over_group(sg, best_k, sycl::maximum<float>());
                const int sg_cand = (best_k == sg_max) ? best_e : 0x7FFFFFFF;
                const int sg_win = sycl::reduce_over_group(sg, sg_cand, sycl::minimum<int>());
                if (lane == 0) {
                    smem_k[sg_id] = sg_max;
                    smem_e[sg_id] = sg_win;
                }
                it.barrier(sycl::access::fence_space::local_space);
                if (sg_id == 0) {
                    const float mk = smem_k[lane];
                    const int me = smem_e[lane];
                    const float g_max = sycl::reduce_over_group(sg, mk, sycl::maximum<float>());
                    const int g_cand = (mk == g_max) ? me : 0x7FFFFFFF;
                    int win_e = sycl::reduce_over_group(sg, g_cand, sycl::minimum<int>());
                    if (win_e == 0x7FFFFFFF) win_e = 0;
                    if (lane == 0) {
                        smem_win[0] = win_e;
                        id_out[k] = win_e;
                        const float sc = s_scores[win_e];
                        w_out[k] = sc;
                        w_sum += sc;
                    }
                }
                it.barrier(sycl::access::fence_space::local_space);
                const int win_e = smem_win[0];
                if (e0 == win_e) k0 = -1e38f;
                if (e1 == win_e) k1 = -1e38f;
            }
            if (sg_id == 0 && lane == 0) {
                const float inv_s = (w_sum > 0.0f) ? (routed_scale / w_sum) : 0.0f;
                for (int k = 0; k < top_k; ++k) w_out[k] *= inv_s;
            }
            return;
        }

        for (int e = lid; e < num_experts; e += kWg) {
            const float lg = lp[e];
            const float sc = ml5_sigmoid_f32(lg);
            s_scores[e] = sc;
            s_keys[e] = bias_on_logits ? (lg + bp[e]) : (sc + bp[e]);
        }
        it.barrier(sycl::access::fence_space::local_space);
        if (sg_id == 0) {
            float w_sum = 0.0f;
            for (int k = 0; k < top_k; ++k) {
                float best_k = -1e30f;
                int best_e = 0x7FFFFFFF;
                for (int e = lane; e < num_experts; e += 16) {
                    const float kv = s_keys[e];
                    if (kv > best_k) {
                        best_k = kv;
                        best_e = e;
                    }
                }
                const float max_k = sycl::reduce_over_group(sg, best_k, sycl::maximum<float>());
                const int cand_e = (best_k == max_k) ? best_e : 0x7FFFFFFF;
                int win_e = sycl::reduce_over_group(sg, cand_e, sycl::minimum<int>());
                if (win_e == 0x7FFFFFFF) win_e = 0;
                if (lane == 0) {
                    s_keys[win_e] = -1e38f;
                    id_out[k] = win_e;
                    const float sc = s_scores[win_e];
                    w_out[k] = sc;
                    w_sum += sc;
                }
                sycl::group_barrier(sg);
            }
            if (lane == 0) {
                const float inv_s = (w_sum > 0.0f) ? (routed_scale / w_sum) : 0.0f;
                for (int k = 0; k < top_k; ++k) w_out[k] *= inv_s;
            }
        }
    }
};

// --- 8. 3-in-1 Fused Q+K+V Conv1d + SiLU (T=1, K <= 8) ---
struct Ml5GdpQkvConv1dSiluKernel {
    const bf16* qkvg;
    const bf16* qw;
    const bf16* kw;
    const bf16* vw;
    bf16* q_st;
    bf16* k_st;
    bf16* v_st;
    bf16* q_out;
    bf16* k_out;
    bf16* v_out;
    int q_dim;
    int k_dim;
    int v_dim;
    int K;
    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        const int gid = static_cast<int>(it.get_global_linear_id());
        const int total = q_dim + k_dim + v_dim;
        if (gid >= total) return;

        int c = 0;
        int C = 0;
        const bf16* w = nullptr;
        bf16* st = nullptr;
        bf16* out = nullptr;
        if (gid < q_dim) {
            c = gid; C = q_dim; w = qw; st = q_st; out = q_out;
        } else if (gid < q_dim + k_dim) {
            c = gid - q_dim; C = k_dim; w = kw; st = k_st; out = k_out;
        } else {
            c = gid - q_dim - k_dim; C = v_dim; w = vw; st = v_st; out = v_out;
        }
        const int hist = K - 1;
        const float xt = static_cast<float>(qkvg[gid]);
        float acc = 0.0f;
        float ring[8];
        for (int j = 0; j < hist; ++j) {
            const float rv = static_cast<float>(st[static_cast<size_t>(j) * C + c]);
            ring[j] = rv;
            acc += rv * static_cast<float>(w[static_cast<size_t>(c) * K + j]);
        }
        acc += xt * static_cast<float>(w[static_cast<size_t>(c) * K + hist]);
        out[c] = bf16(ml5_silu_f32(acc));
        for (int j = 0; j < hist - 1; ++j) {
            st[static_cast<size_t>(j) * C + c] = bf16(ring[j + 1]);
        }
        st[static_cast<size_t>(hist - 1) * C + c] = bf16(xt);
    }
};

// --- 9. GDP Householder Recurrent Scan (T=1) ---
struct Ml5GdpScanKernel {
    const bf16* qp;
    const bf16* kp;
    const bf16* vp;
    const float* decay_p;
    const float* beta_p;
    const bf16* ap;
    const bf16* dtp;
    float* state;
    bf16* out;
    int H;
    int nh;
    int kd;
    int vd;
    int has_decay_lb;
    float decay_lb;
    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        constexpr int kSgsPerWg = 8;
        auto sg = it.get_sub_group();
        const int sg_global = static_cast<int>(it.get_group(0)) * kSgsPerWg +
                              static_cast<int>(sg.get_group_linear_id());
        if (sg_global >= H * vd) return;
        const int h = sg_global / vd;
        const int v_idx = sg_global - h * vd;
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int kd_per_lane = kd / 16;
        const float q_scale = sycl::rsqrt(static_cast<float>(kd));

        float s_reg[16];
        float* s_row = state + (static_cast<size_t>(h) * vd + v_idx) * kd;
        const float neg_exp_a = -sycl::exp(static_cast<float>(ap[h]));
        const float dtb = static_cast<float>(dtp[h]);
        float g = neg_exp_a * ml5_softplus_f32(decay_p[h] + dtb);
        if (has_decay_lb && g < decay_lb) g = decay_lb;
        const float exp_g = sycl::exp(g);

        if ((kd & 63) == 0) {
            const int n_vec = kd >> 6; // 16 lanes * float4 = 64 floats
            auto* s_vec = reinterpret_cast<sycl::vec<float, 4>*>(s_row);
            for (int j = 0; j < n_vec; ++j) {
                const auto sv = s_vec[j * 16 + lane];
                s_reg[j * 4 + 0] = sv[0] * exp_g;
                s_reg[j * 4 + 1] = sv[1] * exp_g;
                s_reg[j * 4 + 2] = sv[2] * exp_g;
                s_reg[j * 4 + 3] = sv[3] * exp_g;
            }
            for (int u = 0; u < nh; ++u) {
                const auto* ku_vec = reinterpret_cast<const sycl::vec<uint32_t, 2>*>(
                    kp + (static_cast<size_t>(h) * nh + u) * kd);
                float k_reg[16];
                float k_sq = 0.0f;
                for (int j = 0; j < n_vec; ++j) {
                    const auto kv2 = ku_vec[j * 16 + lane];
                    const float k0 = ml5_u32_as_f32(kv2[0] << 16);
                    const float k1 = ml5_u32_as_f32(kv2[0] & 0xFFFF0000u);
                    const float k2 = ml5_u32_as_f32(kv2[1] << 16);
                    const float k3 = ml5_u32_as_f32(kv2[1] & 0xFFFF0000u);
                    k_reg[j * 4 + 0] = k0; k_reg[j * 4 + 1] = k1;
                    k_reg[j * 4 + 2] = k2; k_reg[j * 4 + 3] = k3;
                    k_sq += k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3;
                }
                const float k_inv = sycl::rsqrt(sycl::reduce_over_group(sg, k_sq, sycl::plus<float>()) + 1e-12f);
                float pred_part = 0.0f;
                for (int j = 0; j < kd_per_lane; ++j) {
                    k_reg[j] *= k_inv;
                    pred_part += s_reg[j] * k_reg[j];
                }
                const float pred = sycl::reduce_over_group(sg, pred_part, sycl::plus<float>());
                const bf16* vu_ptr = vp + (static_cast<size_t>(h) * nh + u) * vd;
                const float vu = static_cast<float>(vu_ptr[v_idx]);
                const float br = beta_p[static_cast<size_t>(h) * nh + u];
                const float delta = (vu - pred) * ml5_sigmoid_f32(br);
                for (int j = 0; j < kd_per_lane; ++j) s_reg[j] += delta * k_reg[j];
            }
            const auto* q_vec = reinterpret_cast<const sycl::vec<uint32_t, 2>*>(
                qp + static_cast<size_t>(h) * kd);
            float q_reg[16];
            float q_sq = 0.0f;
            for (int j = 0; j < n_vec; ++j) {
                const auto qv2 = q_vec[j * 16 + lane];
                const float q0 = ml5_u32_as_f32(qv2[0] << 16);
                const float q1 = ml5_u32_as_f32(qv2[0] & 0xFFFF0000u);
                const float q2 = ml5_u32_as_f32(qv2[1] << 16);
                const float q3 = ml5_u32_as_f32(qv2[1] & 0xFFFF0000u);
                q_reg[j * 4 + 0] = q0; q_reg[j * 4 + 1] = q1;
                q_reg[j * 4 + 2] = q2; q_reg[j * 4 + 3] = q3;
                q_sq += q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3;
            }
            const float q_inv = sycl::rsqrt(sycl::reduce_over_group(sg, q_sq, sycl::plus<float>()) + 1e-12f);
            float o_part = 0.0f;
            for (int j = 0; j < kd_per_lane; ++j) o_part += s_reg[j] * (q_reg[j] * q_inv);
            const float o_val = sycl::reduce_over_group(sg, o_part, sycl::plus<float>()) * q_scale;
            if (lane == 0) out[static_cast<size_t>(h) * vd + v_idx] = bf16(o_val);
            for (int j = 0; j < n_vec; ++j) {
                s_vec[j * 16 + lane] = sycl::vec<float, 4>{
                    s_reg[j * 4 + 0], s_reg[j * 4 + 1], s_reg[j * 4 + 2], s_reg[j * 4 + 3]};
            }
            return;
        }

        for (int j = 0; j < kd_per_lane; ++j) s_reg[j] = s_row[j * 16 + lane] * exp_g;

        for (int u = 0; u < nh; ++u) {
            const bf16* ku_ptr = kp + (static_cast<size_t>(h) * nh + u) * kd;
            float k_reg[16];
            float k_sq = 0.0f;
            for (int j = 0; j < kd_per_lane; ++j) {
                const float kv = static_cast<float>(ku_ptr[j * 16 + lane]);
                k_reg[j] = kv;
                k_sq += kv * kv;
            }
            const float k_inv = sycl::rsqrt(sycl::reduce_over_group(sg, k_sq, sycl::plus<float>()) + 1e-12f);
            float pred_part = 0.0f;
            for (int j = 0; j < kd_per_lane; ++j) {
                k_reg[j] *= k_inv;
                pred_part += s_reg[j] * k_reg[j];
            }
            const float pred = sycl::reduce_over_group(sg, pred_part, sycl::plus<float>());
            const bf16* vu_ptr = vp + (static_cast<size_t>(h) * nh + u) * vd;
            const float vu = static_cast<float>(vu_ptr[v_idx]);
            const float br = beta_p[static_cast<size_t>(h) * nh + u];
            const float delta = (vu - pred) * ml5_sigmoid_f32(br);
            for (int j = 0; j < kd_per_lane; ++j) s_reg[j] += delta * k_reg[j];
        }

        const bf16* q_ptr = qp + static_cast<size_t>(h) * kd;
        float q_reg[16];
        float q_sq = 0.0f;
        for (int j = 0; j < kd_per_lane; ++j) {
            const float qv = static_cast<float>(q_ptr[j * 16 + lane]);
            q_reg[j] = qv;
            q_sq += qv * qv;
        }
        const float q_inv = sycl::rsqrt(sycl::reduce_over_group(sg, q_sq, sycl::plus<float>()) + 1e-12f);
        float o_part = 0.0f;
        for (int j = 0; j < kd_per_lane; ++j) o_part += s_reg[j] * (q_reg[j] * q_inv);
        const float o_val = sycl::reduce_over_group(sg, o_part, sycl::plus<float>()) * q_scale;
        if (lane == 0) out[static_cast<size_t>(h) * vd + v_idx] = bf16(o_val);
        for (int j = 0; j < kd_per_lane; ++j) s_row[j * 16 + lane] = s_reg[j];
    }
};

// --- 10. RMSNormGated (T=1) ---
struct Ml5RmsNormGatedKernel {
    const bf16* op;
    const bf16* gp;
    const bf16* wp;
    bf16* out;
    int H;
    int vd;
    float eps;
    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        constexpr int kSgsPerWg = 8;
        auto sg = it.get_sub_group();
        const int h = static_cast<int>(it.get_group(0)) * kSgsPerWg +
                      static_cast<int>(sg.get_group_linear_id());
        if (h >= H) return;
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const size_t base = static_cast<size_t>(h) * vd;
        float sum_sq = 0.0f;
        for (int i = lane; i < vd; i += 16) {
            const float xf = static_cast<float>(op[base + i]) * ml5_silu_f32(static_cast<float>(gp[base + i]));
            sum_sq += xf * xf;
        }
        const float inv = sycl::rsqrt(sycl::reduce_over_group(sg, sum_sq, sycl::plus<float>()) /
                                      static_cast<float>(vd) + eps);
        for (int i = lane; i < vd; i += 16) {
            const float xf = static_cast<float>(op[base + i]) * ml5_silu_f32(static_cast<float>(gp[base + i]));
            out[base + i] = bf16(xf * inv * static_cast<float>(wp[base + i]));
        }
    }
};

// --- 10b. Fused GDP Householder Scan + Gated Group RMSNorm (T=1, 1 WG per head, kSgs=32) ---
struct Ml5GdpScanGatedNormKernel {
    const bf16* qp;
    const bf16* kp;
    const bf16* vp;
    const float* decay_p;
    const float* beta_p;
    const bf16* ap;
    const bf16* dtp;
    const bf16* gate_p;
    const bf16* onw_p;
    float* state;
    bf16* out_norm;
    int H;
    int nh;
    int kd;
    int vd;
    int has_decay_lb;
    float decay_lb;
    float eps;
    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        constexpr int kSgs = 32;
        auto& smem_xf = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[128]>(it.get_group());
        const int h = static_cast<int>(it.get_group(0));
        if (h >= H) return;
        auto sg = it.get_sub_group();
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int kd_per_lane = kd / 16;
        const float q_scale = sycl::rsqrt(static_cast<float>(kd));
        const float neg_exp_a = -sycl::exp(static_cast<float>(ap[h]));
        const float dtb = static_cast<float>(dtp[h]);
        float g = neg_exp_a * ml5_softplus_f32(decay_p[h] + dtb);
        if (has_decay_lb && g < decay_lb) g = decay_lb;
        const float exp_g = sycl::exp(g);

        const int rows_per_sg = (vd + kSgs - 1) / kSgs; // 2 for vd=64, 1 for vd=32
        const size_t base_v = static_cast<size_t>(h) * vd;
        const bool fast64 = ((kd & 63) == 0);
        const int n_vec = kd >> 6;

        // Pre-compute row count handled by this SG (max 4 when vd=128, kSgs=32).
        int v_idxs[4];
        int active_rows = 0;
        for (int r = 0; r < rows_per_sg; ++r) {
            const int vi = sg_id + r * kSgs;
            if (vi < vd) v_idxs[active_rows++] = vi;
        }

        if (active_rows > 0) {
            float s_reg[4][16];
            for (int r = 0; r < active_rows; ++r) {
                float* s_row = state + (static_cast<size_t>(h) * vd + v_idxs[r]) * kd;
                if (fast64) {
                    auto* s_vec = reinterpret_cast<const sycl::vec<float, 4>*>(s_row);
                    for (int j = 0; j < n_vec; ++j) {
                        const auto sv = s_vec[j * 16 + lane];
                        s_reg[r][j * 4 + 0] = sv[0] * exp_g;
                        s_reg[r][j * 4 + 1] = sv[1] * exp_g;
                        s_reg[r][j * 4 + 2] = sv[2] * exp_g;
                        s_reg[r][j * 4 + 3] = sv[3] * exp_g;
                    }
                } else {
                    for (int j = 0; j < kd_per_lane; ++j) s_reg[r][j] = s_row[j * 16 + lane] * exp_g;
                }
            }

            // Share each k_u load & L2 normalization across all active_rows in this SG!
            for (int u = 0; u < nh; ++u) {
                float k_reg[16];
                float k_sq = 0.0f;
                const bf16* ku_ptr = kp + (static_cast<size_t>(h) * nh + u) * kd;
                if (fast64) {
                    const auto* ku_vec = reinterpret_cast<const sycl::vec<uint32_t, 2>*>(ku_ptr);
                    for (int j = 0; j < n_vec; ++j) {
                        const auto kv2 = ku_vec[j * 16 + lane];
                        const float k0 = ml5_u32_as_f32(kv2[0] << 16);
                        const float k1 = ml5_u32_as_f32(kv2[0] & 0xFFFF0000u);
                        const float k2 = ml5_u32_as_f32(kv2[1] << 16);
                        const float k3 = ml5_u32_as_f32(kv2[1] & 0xFFFF0000u);
                        k_reg[j * 4 + 0] = k0; k_reg[j * 4 + 1] = k1;
                        k_reg[j * 4 + 2] = k2; k_reg[j * 4 + 3] = k3;
                        k_sq += k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3;
                    }
                } else {
                    for (int j = 0; j < kd_per_lane; ++j) {
                        const float kv = static_cast<float>(ku_ptr[j * 16 + lane]);
                        k_reg[j] = kv;
                        k_sq += kv * kv;
                    }
                }
                const float k_inv = sycl::rsqrt(sycl::reduce_over_group(sg, k_sq, sycl::plus<float>()) + 1e-12f);
                for (int j = 0; j < kd_per_lane; ++j) k_reg[j] *= k_inv;
                const bf16* vu_ptr = vp + (static_cast<size_t>(h) * nh + u) * vd;
                const float beta_sig = ml5_sigmoid_f32(beta_p[static_cast<size_t>(h) * nh + u]);
                for (int r = 0; r < active_rows; ++r) {
                    float pred_part = 0.0f;
                    for (int j = 0; j < kd_per_lane; ++j) pred_part += s_reg[r][j] * k_reg[j];
                    const float pred = sycl::reduce_over_group(sg, pred_part, sycl::plus<float>());
                    const float delta = (static_cast<float>(vu_ptr[v_idxs[r]]) - pred) * beta_sig;
                    for (int j = 0; j < kd_per_lane; ++j) s_reg[r][j] += delta * k_reg[j];
                }
            }

            // Share q load & L2 normalization across all active_rows in this SG!
            float q_reg[16];
            float q_sq = 0.0f;
            const bf16* q_ptr = qp + static_cast<size_t>(h) * kd;
            if (fast64) {
                const auto* q_vec = reinterpret_cast<const sycl::vec<uint32_t, 2>*>(q_ptr);
                for (int j = 0; j < n_vec; ++j) {
                    const auto qv2 = q_vec[j * 16 + lane];
                    const float q0 = ml5_u32_as_f32(qv2[0] << 16);
                    const float q1 = ml5_u32_as_f32(qv2[0] & 0xFFFF0000u);
                    const float q2 = ml5_u32_as_f32(qv2[1] << 16);
                    const float q3 = ml5_u32_as_f32(qv2[1] & 0xFFFF0000u);
                    q_reg[j * 4 + 0] = q0; q_reg[j * 4 + 1] = q1;
                    q_reg[j * 4 + 2] = q2; q_reg[j * 4 + 3] = q3;
                    q_sq += q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3;
                }
            } else {
                for (int j = 0; j < kd_per_lane; ++j) {
                    const float qv = static_cast<float>(q_ptr[j * 16 + lane]);
                    q_reg[j] = qv;
                    q_sq += qv * qv;
                }
            }
            const float q_inv = sycl::rsqrt(sycl::reduce_over_group(sg, q_sq, sycl::plus<float>()) + 1e-12f);
            for (int j = 0; j < kd_per_lane; ++j) q_reg[j] *= q_inv;

            for (int r = 0; r < active_rows; ++r) {
                const int vi = v_idxs[r];
                float o_part = 0.0f;
                for (int j = 0; j < kd_per_lane; ++j) o_part += s_reg[r][j] * q_reg[j];
                const float o_val = sycl::reduce_over_group(sg, o_part, sycl::plus<float>()) * q_scale;
                if (lane == 0) {
                    const float ob = static_cast<float>(bf16(o_val));
                    smem_xf[vi] = ob * ml5_silu_f32(static_cast<float>(gate_p[base_v + vi]));
                }
                float* s_row = state + (static_cast<size_t>(h) * vd + vi) * kd;
                if (fast64) {
                    auto* s_vec = reinterpret_cast<sycl::vec<float, 4>*>(s_row);
                    for (int j = 0; j < n_vec; ++j) {
                        s_vec[j * 16 + lane] = sycl::vec<float, 4>{
                            s_reg[r][j * 4 + 0], s_reg[r][j * 4 + 1],
                            s_reg[r][j * 4 + 2], s_reg[r][j * 4 + 3]};
                    }
                } else {
                    for (int j = 0; j < kd_per_lane; ++j) s_row[j * 16 + lane] = s_reg[r][j];
                }
            }
        }
        it.barrier(sycl::access::fence_space::local_space);
        if (sg_id == 0) {
            float sum_sq = 0.0f;
            for (int i = lane; i < vd; i += 16) {
                const float xf = smem_xf[i];
                sum_sq += xf * xf;
            }
            const float inv = sycl::rsqrt(sycl::reduce_over_group(sg, sum_sq, sycl::plus<float>()) /
                                          static_cast<float>(vd) + eps);
            for (int i = lane; i < vd; i += 16) {
                out_norm[base_v + i] = bf16(smem_xf[i] * inv * static_cast<float>(onw_p[base_v + i]));
            }
        }
    }
};

// --- 11. LayerNorm BF16 (T=1) ---
struct Ml5LayerNormKernel {
    const bf16* xp;
    const bf16* wp;
    const bf16* bp;
    bf16* out;
    int dim;
    float eps;
    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        constexpr int kWg = 256;
        constexpr int kSgs = kWg / 16;
        auto& smem = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[2 * kSgs]>(it.get_group());
        const int lid = static_cast<int>(it.get_local_id(0));
        auto sg = it.get_sub_group();
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());

        float s1 = 0.0f;
        for (int d = lid; d < dim; d += kWg) s1 += static_cast<float>(xp[d]);
        const float sg_s1 = sycl::reduce_over_group(sg, s1, sycl::plus<float>());
        if (lane == 0) smem[sg_id] = sg_s1;
        it.barrier(sycl::access::fence_space::local_space);
        if (sg_id == 0) {
            const float tot = sycl::reduce_over_group(sg, (lane < kSgs) ? smem[lane] : 0.0f, sycl::plus<float>());
            if (lane == 0) smem[0] = tot / static_cast<float>(dim);
        }
        it.barrier(sycl::access::fence_space::local_space);
        const float mean = smem[0];

        float s2 = 0.0f;
        for (int d = lid; d < dim; d += kWg) {
            const float diff = static_cast<float>(xp[d]) - mean;
            s2 += diff * diff;
        }
        const float sg_s2 = sycl::reduce_over_group(sg, s2, sycl::plus<float>());
        if (lane == 0) smem[kSgs + sg_id] = sg_s2;
        it.barrier(sycl::access::fence_space::local_space);
        if (sg_id == 0) {
            const float tot = sycl::reduce_over_group(sg, (lane < kSgs) ? smem[kSgs + lane] : 0.0f, sycl::plus<float>());
            if (lane == 0) smem[kSgs] = sycl::rsqrt(tot / static_cast<float>(dim) + eps);
        }
        it.barrier(sycl::access::fence_space::local_space);
        const float inv = smem[kSgs];
        for (int d = lid; d < dim; d += kWg) {
            const float v = (static_cast<float>(xp[d]) - mean) * inv;
            out[d] = bf16(v * static_cast<float>(wp[d]) + static_cast<float>(bp[d]));
        }
    }
};

// --- 12. Indirect DSA Indexer Key Write (T=1) ---
struct Ml5DsaIdxKWriteCtrlKernel {
    const bf16* k_new;
    bf16* k_cache;
    const int32_t* d_kv_pos;
    int hd;
    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        const int d = static_cast<int>(it.get_global_linear_id());
        if (d >= hd) return;
        const int pos = *d_kv_pos;
        k_cache[static_cast<size_t>(pos) * hd + d] = k_new[d];
    }
};

// --- 13. Indirect DSA KV Write (T=1) ---
struct Ml5DsaKvWriteCtrlKernel {
    const bf16* kn;
    const bf16* vn;
    bf16* kc;
    bf16* vc;
    const int32_t* d_kv_pos;
    int nkv;
    int hd;
    int max_seq_len;
    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        const int gid = static_cast<int>(it.get_global_linear_id());
        if (gid >= nkv * hd) return;
        const int kh = gid / hd;
        const int d = gid - kh * hd;
        const int pos = *d_kv_pos;
        const size_t dst = (static_cast<size_t>(kh) * max_seq_len + pos) * hd + d;
        kc[dst] = kn[gid];
        vc[dst] = vn[gid];
    }
};

// --- 14. Indirect DSA NoPE Dense MQA 16-SG Split-K Vectorized Attention (T=1) ---
struct Ml5DsaAttnSplitK8CtrlKernel {
    const bf16* qp;
    const bf16* kc;
    const bf16* vc;
    bf16* out;
    const int32_t* d_kv_pos;
    int nh;
    int nkv;
    int hd;
    int max_seq_len;
    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        constexpr int kSgs = 16;
        auto& smem_m = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[kSgs]>(it.get_group());
        auto& smem_l = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[kSgs]>(it.get_group());
        auto& smem_o = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[kSgs * 256]>(it.get_group());
        const int h = static_cast<int>(it.get_group(0));
        const int heads_per_kv = nh / nkv;
        const int kh = h / heads_per_kv;
        auto sg = it.get_sub_group();
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int d_per_lane = hd / 16;
        const float scale = sycl::rsqrt(static_cast<float>(hd));
        const int kv_len = (*d_kv_pos) + 1;

        const bf16* q_row = qp + static_cast<size_t>(h) * hd;
        const bf16* k_base = kc + static_cast<size_t>(kh) * max_seq_len * hd;
        const bf16* v_base = vc + static_cast<size_t>(kh) * max_seq_len * hd;

        if ((hd & 127) == 0) {
            const int n_vec = hd >> 7; // 16 lanes * uint4 (8 bf16) = 128 bf16
            const auto* q_vec = reinterpret_cast<const sycl::vec<uint32_t, 4>*>(q_row);
            float q_reg[16];
            float o_reg[16];
            for (int j = 0; j < n_vec; ++j) {
                const auto qv = q_vec[j * 16 + lane];
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    q_reg[j * 8 + w * 2 + 0] = ml5_u32_as_f32(qv[w] << 16) * scale;
                    q_reg[j * 8 + w * 2 + 1] = ml5_u32_as_f32(qv[w] & 0xFFFF0000u) * scale;
                    o_reg[j * 8 + w * 2 + 0] = 0.0f;
                    o_reg[j * 8 + w * 2 + 1] = 0.0f;
                }
            }
            float m_i = -1e30f;
            float l_i = 0.0f;
            for (int s = sg_id; s < kv_len; s += kSgs) {
                const auto* k_vec = reinterpret_cast<const sycl::vec<uint32_t, 4>*>(k_base + static_cast<size_t>(s) * hd);
                const auto* v_vec = reinterpret_cast<const sycl::vec<uint32_t, 4>*>(v_base + static_cast<size_t>(s) * hd);
                float dot_part = 0.0f;
                sycl::vec<uint32_t, 4> vv_buf[2];
                for (int j = 0; j < n_vec; ++j) {
                    const auto kv = k_vec[j * 16 + lane];
                    vv_buf[j] = v_vec[j * 16 + lane];
#pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        dot_part += q_reg[j * 8 + w * 2 + 0] * ml5_u32_as_f32(kv[w] << 16);
                        dot_part += q_reg[j * 8 + w * 2 + 1] * ml5_u32_as_f32(kv[w] & 0xFFFF0000u);
                    }
                }
                const float score = sycl::reduce_over_group(sg, dot_part, sycl::plus<float>());
                const float m_new = sycl::fmax(m_i, score);
                const float alpha = (l_i == 0.0f) ? 0.0f : sycl::exp(m_i - m_new);
                const float p = sycl::exp(score - m_new);
                l_i = l_i * alpha + p;
                for (int j = 0; j < n_vec; ++j) {
                    const auto vv = vv_buf[j];
#pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        o_reg[j * 8 + w * 2 + 0] = o_reg[j * 8 + w * 2 + 0] * alpha + p * ml5_u32_as_f32(vv[w] << 16);
                        o_reg[j * 8 + w * 2 + 1] = o_reg[j * 8 + w * 2 + 1] * alpha + p * ml5_u32_as_f32(vv[w] & 0xFFFF0000u);
                    }
                }
                m_i = m_new;
            }
            if (lane == 0) {
                smem_m[sg_id] = m_i;
                smem_l[sg_id] = l_i;
            }
            for (int j = 0; j < n_vec; ++j) {
                const int d_base = j * 128 + lane * 8;
#pragma unroll
                for (int w = 0; w < 8; ++w) {
                    smem_o[sg_id * 256 + d_base + w] = o_reg[j * 8 + w];
                }
            }
            it.barrier(sycl::access::fence_space::local_space);

            if (sg_id == 0) {
                float m_tot = -1e30f;
                for (int u = 0; u < kSgs; ++u) {
                    if (smem_l[u] > 0.0f && smem_m[u] > m_tot) m_tot = smem_m[u];
                }
                float l_tot = 0.0f;
                float w_u[kSgs];
                for (int u = 0; u < kSgs; ++u) {
                    w_u[u] = (smem_l[u] > 0.0f) ? sycl::exp(smem_m[u] - m_tot) : 0.0f;
                    l_tot += smem_l[u] * w_u[u];
                }
                const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
                bf16* o_dst = out + static_cast<size_t>(h) * hd;
                for (int j = 0; j < n_vec; ++j) {
                    const int d_base = j * 128 + lane * 8;
#pragma unroll
                    for (int w = 0; w < 8; ++w) {
                        const int d = d_base + w;
                        float acc = 0.0f;
                        for (int u = 0; u < kSgs; ++u) acc += smem_o[u * 256 + d] * w_u[u];
                        o_dst[d] = bf16(acc * inv_l);
                    }
                }
            }
            return;
        }

        float q_reg[16];
        float o_reg[16];
        for (int j = 0; j < d_per_lane; ++j) {
            q_reg[j] = static_cast<float>(q_row[j * 16 + lane]) * scale;
            o_reg[j] = 0.0f;
        }
        float m_i = -1e30f;
        float l_i = 0.0f;

        for (int s = sg_id; s < kv_len; s += kSgs) {
            const bf16* k_row = k_base + static_cast<size_t>(s) * hd;
            const bf16* v_row = v_base + static_cast<size_t>(s) * hd;
            float dot_part = 0.0f;
            for (int j = 0; j < d_per_lane; ++j) {
                dot_part += q_reg[j] * static_cast<float>(k_row[j * 16 + lane]);
            }
            const float score = sycl::reduce_over_group(sg, dot_part, sycl::plus<float>());
            const float m_new = sycl::fmax(m_i, score);
            const float alpha = (l_i == 0.0f) ? 0.0f : sycl::exp(m_i - m_new);
            const float p = sycl::exp(score - m_new);
            l_i = l_i * alpha + p;
            for (int j = 0; j < d_per_lane; ++j) {
                o_reg[j] = o_reg[j] * alpha + p * static_cast<float>(v_row[j * 16 + lane]);
            }
            m_i = m_new;
        }
        if (lane == 0) {
            smem_m[sg_id] = m_i;
            smem_l[sg_id] = l_i;
        }
        for (int j = 0; j < d_per_lane; ++j) {
            smem_o[sg_id * 256 + j * 16 + lane] = o_reg[j];
        }
        it.barrier(sycl::access::fence_space::local_space);

        if (sg_id == 0) {
            float m_tot = -1e30f;
            for (int u = 0; u < kSgs; ++u) {
                if (smem_l[u] > 0.0f && smem_m[u] > m_tot) m_tot = smem_m[u];
            }
            float l_tot = 0.0f;
            float w_u[kSgs];
            for (int u = 0; u < kSgs; ++u) {
                w_u[u] = (smem_l[u] > 0.0f) ? sycl::exp(smem_m[u] - m_tot) : 0.0f;
                l_tot += smem_l[u] * w_u[u];
            }
            const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
            bf16* o_dst = out + static_cast<size_t>(h) * hd;
            for (int j = 0; j < d_per_lane; ++j) {
                const int d = j * 16 + lane;
                float acc = 0.0f;
                for (int u = 0; u < kSgs; ++u) acc += smem_o[u * 256 + d] * w_u[u];
                o_dst[d] = bf16(acc * inv_l);
            }
        }
    }
};

// --- 14b. Indirect DSA Indexer Score (T=1, 16-SG uint4 vectorized) ---
struct Ml5DsaIdxScoreCtrlKernel {
    const bf16* q_idx;
    const bf16* k_cache;
    const float* weights_idx;
    float* scores_out;
    const int32_t* d_kv_pos;
    int n_heads;
    int head_dim;
    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        constexpr int kSgs = 16;
        auto& smem_q = *sycl::ext::oneapi::group_local_memory_for_overwrite<bf16[1024]>(it.get_group());
        auto& smem_w = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[8]>(it.get_group());
        const int lid = static_cast<int>(it.get_local_id(0));
        auto sg = it.get_sub_group();
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int kv_len = (*d_kv_pos) + 1;
        const int nh_hd = n_heads * head_dim;
        const float w_scale = sycl::rsqrt(static_cast<float>(head_dim) * static_cast<float>(n_heads));
        const bool fast = ((head_dim & 127) == 0) && (n_heads <= 8) && (head_dim <= 256) && (nh_hd <= 1024);

        if (fast) {
            for (int i = lid; i < nh_hd; i += (kSgs * 16)) smem_q[i] = q_idx[i];
            if (lid < n_heads) smem_w[lid] = weights_idx[lid] * w_scale;
            it.barrier(sycl::access::fence_space::local_space);
            const int n_vec = head_dim >> 7;
            for (int s = sg_id; s < kv_len; s += kSgs) {
                const auto* k_vec = reinterpret_cast<const sycl::vec<uint32_t, 4>*>(
                    k_cache + static_cast<size_t>(s) * head_dim);
                sycl::vec<uint32_t, 4> kv_buf[2];
                for (int j = 0; j < n_vec; ++j) kv_buf[j] = k_vec[j * 16 + lane];
                float acc = 0.0f;
                for (int h = 0; h < n_heads; ++h) {
                    const auto* q_vec = reinterpret_cast<const sycl::vec<uint32_t, 4>*>(&smem_q[h * head_dim]);
                    float dot = 0.0f;
                    for (int j = 0; j < n_vec; ++j) {
                        const auto qv = q_vec[j * 16 + lane];
                        const auto kv = kv_buf[j];
#pragma unroll
                        for (int w = 0; w < 4; ++w) {
                            dot += ml5_u32_as_f32(qv[w] << 16) * ml5_u32_as_f32(kv[w] << 16) +
                                   ml5_u32_as_f32(qv[w] & 0xFFFF0000u) * ml5_u32_as_f32(kv[w] & 0xFFFF0000u);
                        }
                    }
                    const float dsum = sycl::reduce_over_group(sg, dot, sycl::plus<float>());
                    if (dsum > 0.0f) acc += dsum * smem_w[h];
                }
                if (lane == 0) scores_out[s] = acc;
            }
            return;
        }
        for (int s = sg_id; s < kv_len; s += kSgs) {
            const bf16* ks = k_cache + static_cast<size_t>(s) * head_dim;
            float acc = 0.0f;
            for (int h = 0; h < n_heads; ++h) {
                const bf16* qh = q_idx + static_cast<size_t>(h) * head_dim;
                float dot = 0.0f;
                for (int d = lane; d < head_dim; d += 16) {
                    dot += static_cast<float>(qh[d]) * static_cast<float>(ks[d]);
                }
                const float dsum = sycl::reduce_over_group(sg, dot, sycl::plus<float>());
                if (dsum > 0.0f) acc += dsum * weights_idx[h] * w_scale;
            }
            if (lane == 0) scores_out[s] = acc;
        }
    }
};

// --- 14c. Indirect DSA Exact 4-Pass 8-bit Radix-Histogram Top-K (T=1, 1 WG = 256 threads) ---
struct Ml5DsaIdxTopkCtrlKernel {
    const float* scores;
    int32_t* dst;
    const int32_t* d_kv_pos;
    int index_topk;
    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        constexpr int kWg = 256;
        constexpr int kSgs = kWg / 16;
        auto& smem_hist = *sycl::ext::oneapi::group_local_memory_for_overwrite<uint32_t[256]>(it.get_group());
        auto& smem_state = *sycl::ext::oneapi::group_local_memory_for_overwrite<uint32_t[4]>(it.get_group());
        const int lid = static_cast<int>(it.get_local_id(0));
        auto sg = it.get_sub_group();
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int valid = (*d_kv_pos) + 1;

        if (valid <= index_topk) {
            for (int i = lid; i < index_topk; i += kWg) dst[i] = (i < valid) ? i : -1;
            return;
        }

        uint32_t prefix = 0u;
        uint32_t prefix_mask = 0u;
        uint32_t gt_count = 0u;
        for (int pass = 0; pass < 4; ++pass) {
            const uint32_t shift = static_cast<uint32_t>(24 - pass * 8);
            smem_hist[lid] = 0u;
            it.barrier(sycl::access::fence_space::local_space);
            for (int s = lid; s < valid; s += kWg) {
                const uint32_t key = ml5_float_to_ordered_u32(scores[s]);
                if ((key & prefix_mask) == prefix) {
                    const uint32_t bin = (key >> shift) & 0xFFu;
                    sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed,
                                     sycl::memory_scope::work_group,
                                     sycl::access::address_space::local_space>(smem_hist[bin]).fetch_add(1u);
                }
            }
            it.barrier(sycl::access::fence_space::local_space);
            if (lid == 0) {
                const uint32_t need = static_cast<uint32_t>(index_topk) - gt_count;
                uint32_t running = 0u;
                uint32_t win_b = 0u;
                for (int b = 255; b >= 0; --b) {
                    const uint32_t c = smem_hist[b];
                    if (running + c >= need) { win_b = static_cast<uint32_t>(b); break; }
                    running += c;
                }
                smem_state[0] = prefix | (win_b << shift);
                smem_state[1] = gt_count + running;
                smem_state[2] = 0u;
            }
            it.barrier(sycl::access::fence_space::local_space);
            prefix = smem_state[0];
            gt_count = smem_state[1];
            prefix_mask |= (0xFFu << shift);
        }

        const uint32_t thresh = prefix;
        const uint32_t eq_need = static_cast<uint32_t>(index_topk) - gt_count;
        for (int s = lid; s < valid; s += kWg) {
            if (ml5_float_to_ordered_u32(scores[s]) > thresh) {
                const uint32_t pos = sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed,
                    sycl::memory_scope::work_group,
                    sycl::access::address_space::local_space>(smem_state[2]).fetch_add(1u);
                if (pos < static_cast<uint32_t>(index_topk)) dst[pos] = s;
            }
        }

        uint32_t eq_taken = 0u;
        for (int base = 0; base < valid; base += kWg) {
            if (eq_taken >= eq_need) break;
            const int s = base + lid;
            const uint32_t is_eq = (s < valid && ml5_float_to_ordered_u32(scores[s]) == thresh) ? 1u : 0u;
            const uint32_t sg_ex = sycl::exclusive_scan_over_group(sg, is_eq, sycl::plus<uint32_t>());
            const uint32_t sg_tot = sycl::reduce_over_group(sg, is_eq, sycl::plus<uint32_t>());
            if (lane == 0) smem_hist[sg_id] = sg_tot;
            it.barrier(sycl::access::fence_space::local_space);
            uint32_t sg_off = 0u;
            uint32_t tile_tot = 0u;
            for (int u = 0; u < kSgs; ++u) {
                if (u < sg_id) sg_off += smem_hist[u];
                tile_tot += smem_hist[u];
            }
            const uint32_t rank_in_tile = sg_off + sg_ex;
            if (is_eq && rank_in_tile < (eq_need - eq_taken)) {
                dst[gt_count + eq_taken + rank_in_tile] = s;
            }
            eq_taken += tile_tot;
            it.barrier(sycl::access::fence_space::local_space);
        }
    }
};

// --- 14d. Indirect DSA NoPE Sparse MQA 16-SG Split-K Vectorized Attention (T=1) ---
struct Ml5DsaSparseAttnSplitK16CtrlKernel {
    const bf16* qp;
    const bf16* kc;
    const bf16* vc;
    const int32_t* topk_ids;
    bf16* out;
    const int32_t* d_kv_pos;
    int nh;
    int nkv;
    int hd;
    int max_seq_len;
    int index_topk;
    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        constexpr int kSgs = 16;
        auto& smem_m = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[kSgs]>(it.get_group());
        auto& smem_l = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[kSgs]>(it.get_group());
        auto& smem_o = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[kSgs * 256]>(it.get_group());
        const int h = static_cast<int>(it.get_group(0));
        const int kh = h / (nh / nkv);
        auto sg = it.get_sub_group();
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int d_per_lane = hd / 16;
        const float scale = sycl::rsqrt(static_cast<float>(hd));
        const int q_abs = *d_kv_pos;
        const bf16* q_row = qp + static_cast<size_t>(h) * hd;
        const bf16* k_base = kc + static_cast<size_t>(kh) * max_seq_len * hd;
        const bf16* v_base = vc + static_cast<size_t>(kh) * max_seq_len * hd;

        if ((hd & 127) == 0) {
            const int n_vec = hd >> 7;
            const auto* q_vec = reinterpret_cast<const sycl::vec<uint32_t, 4>*>(q_row);
            float q_reg[16];
            float o_reg[16];
            for (int j = 0; j < n_vec; ++j) {
                const auto qv = q_vec[j * 16 + lane];
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    q_reg[j * 8 + w * 2 + 0] = ml5_u32_as_f32(qv[w] << 16) * scale;
                    q_reg[j * 8 + w * 2 + 1] = ml5_u32_as_f32(qv[w] & 0xFFFF0000u) * scale;
                    o_reg[j * 8 + w * 2 + 0] = 0.0f;
                    o_reg[j * 8 + w * 2 + 1] = 0.0f;
                }
            }
            float m_i = -1e30f;
            float l_i = 0.0f;
            for (int idx = sg_id; idx < index_topk; idx += kSgs) {
                const int s = topk_ids[idx];
                if (s < 0 || s > q_abs) continue;
                const auto* k_vec = reinterpret_cast<const sycl::vec<uint32_t, 4>*>(k_base + static_cast<size_t>(s) * hd);
                const auto* v_vec = reinterpret_cast<const sycl::vec<uint32_t, 4>*>(v_base + static_cast<size_t>(s) * hd);
                float dot_part = 0.0f;
                sycl::vec<uint32_t, 4> vv_buf[2];
                for (int j = 0; j < n_vec; ++j) {
                    const auto kv = k_vec[j * 16 + lane];
                    vv_buf[j] = v_vec[j * 16 + lane];
#pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        dot_part += q_reg[j * 8 + w * 2 + 0] * ml5_u32_as_f32(kv[w] << 16);
                        dot_part += q_reg[j * 8 + w * 2 + 1] * ml5_u32_as_f32(kv[w] & 0xFFFF0000u);
                    }
                }
                const float score = sycl::reduce_over_group(sg, dot_part, sycl::plus<float>());
                const float m_new = sycl::fmax(m_i, score);
                const float alpha = (l_i == 0.0f) ? 0.0f : sycl::exp(m_i - m_new);
                const float p = sycl::exp(score - m_new);
                l_i = l_i * alpha + p;
                for (int j = 0; j < n_vec; ++j) {
                    const auto vv = vv_buf[j];
#pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        o_reg[j * 8 + w * 2 + 0] = o_reg[j * 8 + w * 2 + 0] * alpha + p * ml5_u32_as_f32(vv[w] << 16);
                        o_reg[j * 8 + w * 2 + 1] = o_reg[j * 8 + w * 2 + 1] * alpha + p * ml5_u32_as_f32(vv[w] & 0xFFFF0000u);
                    }
                }
                m_i = m_new;
            }
            if (lane == 0) { smem_m[sg_id] = m_i; smem_l[sg_id] = l_i; }
            for (int j = 0; j < n_vec; ++j) {
                const int d_base = j * 128 + lane * 8;
#pragma unroll
                for (int w = 0; w < 8; ++w) smem_o[sg_id * 256 + d_base + w] = o_reg[j * 8 + w];
            }
            it.barrier(sycl::access::fence_space::local_space);
            if (sg_id == 0) {
                float m_tot = -1e30f;
                for (int u = 0; u < kSgs; ++u) if (smem_l[u] > 0.0f && smem_m[u] > m_tot) m_tot = smem_m[u];
                float l_tot = 0.0f;
                float w_u[kSgs];
                for (int u = 0; u < kSgs; ++u) {
                    w_u[u] = (smem_l[u] > 0.0f) ? sycl::exp(smem_m[u] - m_tot) : 0.0f;
                    l_tot += smem_l[u] * w_u[u];
                }
                const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
                bf16* o_dst = out + static_cast<size_t>(h) * hd;
                for (int j = 0; j < n_vec; ++j) {
                    const int d_base = j * 128 + lane * 8;
#pragma unroll
                    for (int w = 0; w < 8; ++w) {
                        const int d = d_base + w;
                        float acc = 0.0f;
                        for (int u = 0; u < kSgs; ++u) acc += smem_o[u * 256 + d] * w_u[u];
                        o_dst[d] = bf16(acc * inv_l);
                    }
                }
            }
            return;
        }

        float q_reg[16], o_reg[16];
        for (int j = 0; j < d_per_lane; ++j) { q_reg[j] = static_cast<float>(q_row[j * 16 + lane]) * scale; o_reg[j] = 0.0f; }
        float m_i = -1e30f, l_i = 0.0f;
        for (int idx = sg_id; idx < index_topk; idx += kSgs) {
            const int s = topk_ids[idx];
            if (s < 0 || s > q_abs) continue;
            const bf16* k_row = k_base + static_cast<size_t>(s) * hd;
            const bf16* v_row = v_base + static_cast<size_t>(s) * hd;
            float dot_part = 0.0f;
            for (int j = 0; j < d_per_lane; ++j) dot_part += q_reg[j] * static_cast<float>(k_row[j * 16 + lane]);
            const float score = sycl::reduce_over_group(sg, dot_part, sycl::plus<float>());
            const float m_new = sycl::fmax(m_i, score);
            const float alpha = (l_i == 0.0f) ? 0.0f : sycl::exp(m_i - m_new);
            const float p = sycl::exp(score - m_new);
            l_i = l_i * alpha + p;
            for (int j = 0; j < d_per_lane; ++j) o_reg[j] = o_reg[j] * alpha + p * static_cast<float>(v_row[j * 16 + lane]);
            m_i = m_new;
        }
        if (lane == 0) { smem_m[sg_id] = m_i; smem_l[sg_id] = l_i; }
        for (int j = 0; j < d_per_lane; ++j) smem_o[sg_id * 256 + j * 16 + lane] = o_reg[j];
        it.barrier(sycl::access::fence_space::local_space);
        if (sg_id == 0) {
            float m_tot = -1e30f;
            for (int u = 0; u < kSgs; ++u) if (smem_l[u] > 0.0f && smem_m[u] > m_tot) m_tot = smem_m[u];
            float l_tot = 0.0f;
            float w_u[kSgs];
            for (int u = 0; u < kSgs; ++u) {
                w_u[u] = (smem_l[u] > 0.0f) ? sycl::exp(smem_m[u] - m_tot) : 0.0f;
                l_tot += smem_l[u] * w_u[u];
            }
            const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
            bf16* o_dst = out + static_cast<size_t>(h) * hd;
            for (int j = 0; j < d_per_lane; ++j) {
                const int d = j * 16 + lane;
                float acc = 0.0f;
                for (int u = 0; u < kSgs; ++u) acc += smem_o[u * 256 + d] * w_u[u];
                o_dst[d] = bf16(acc * inv_l);
            }
        }
    }
};

// --- 15. Indirect Heterogeneous MoE Weighted Sum + RMSNorm (T=1, top_k <= 64) ---
struct Ml5MoeWeightedSumRmsNormHeteroIndirectKernel {
    const float* acc_p;
    const float* cpu_host_p;
    const uint64_t* cpu_mask_ptr;
    const float* wp;
    const bf16* nw;
    bf16* out;
    int top_k;
    int L;
    float eps;
    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        constexpr int kWg = 256;
        constexpr int kSgs = kWg / 16;
        auto& smem = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[kSgs]>(it.get_group());
        const int lid = static_cast<int>(it.get_local_id(0));
        auto sg = it.get_sub_group();
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const uint64_t mask = *cpu_mask_ptr;

        float sum_sq = 0.0f;
        for (int l = lid; l < L; l += kWg) {
            float s = 0.0f;
            for (int r = 0; r < top_k; ++r) {
                const bool from_cpu = (mask != 0ULL) && (((mask >> r) & 1ULL) != 0ULL);
                const float v = from_cpu
                    ? cpu_host_p[static_cast<size_t>(r) * L + l]
                    : acc_p[static_cast<size_t>(r) * L + l];
                s += v * wp[r];
            }
            const bf16 yb = bf16(s);
            out[l] = yb;
            const float yf = static_cast<float>(yb);
            sum_sq += yf * yf;
        }
        const float sg_sum = sycl::reduce_over_group(sg, sum_sq, sycl::plus<float>());
        if (lane == 0) smem[sg_id] = sg_sum;
        it.barrier(sycl::access::fence_space::local_space);
        if (sg_id == 0) {
            const float tot = sycl::reduce_over_group(sg, (lane < kSgs) ? smem[lane] : 0.0f, sycl::plus<float>());
            if (lane == 0) smem[0] = sycl::rsqrt(tot / static_cast<float>(L) + eps);
        }
        it.barrier(sycl::access::fence_space::local_space);
        const float inv = smem[0];
        for (int l = lid; l < L; l += kWg) {
            out[l] = bf16(static_cast<float>(out[l]) * inv * static_cast<float>(nw[l]));
        }
    }
};

} // namespace

void append_ml5_wide_residual_init_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    const bf16* embed, bf16* streams,
    int num_streams, int hidden) {
    if (false) {
        actx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(256), sycl::range<1>(256)),
            Ml5WideResInitKernel{nullptr, nullptr, 1, 1});
    }
    ze_kernel_handle_t zk = get_or_load_ml5_kernel<Ml5WideResInitKernel>(actx, "ml5_wide_res_init", 4);
    ml5_l0_check(zeKernelSetArgumentValue(zk, 0, sizeof(embed), &embed), "wri arg0");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 1, sizeof(streams), &streams), "wri arg1");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 2, sizeof(num_streams), &num_streams), "wri arg2");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 3, sizeof(hidden), &hidden), "wri arg3");
    constexpr uint32_t wg = 256;
    const uint32_t wgs = static_cast<uint32_t>((num_streams * hidden + wg - 1) / wg);
    ml5_l0_check(zeKernelSetGroupSize(zk, wg, 1, 1), "setGroupSize(wri)");
    ze_group_count_t d{wgs, 1, 1};
    ml5_l0_check(zeCommandListAppendLaunchKernel(cl, zk, &d, nullptr, 0, nullptr), "append(wri)");
}

void append_ml5_wide_read_rms_norm_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    const bf16* streams, const bf16* read_logit, const bf16* norm_w,
    bf16* out, int num_streams, int hidden, float eps) {
    if (num_streams > 8) throw std::invalid_argument("ml5 wide_read_rms_norm num_streams > 8");
    if (false) {
        actx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(256), sycl::range<1>(256)),
            Ml5WideReadRmsNormKernel{nullptr, nullptr, nullptr, nullptr, 1, 1, 1e-5f});
    }
    ze_kernel_handle_t zk = get_or_load_ml5_kernel<Ml5WideReadRmsNormKernel>(actx, "ml5_wide_read_rms_norm", 7);
    ml5_l0_check(zeKernelSetArgumentValue(zk, 0, sizeof(streams), &streams), "wrrn arg0");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 1, sizeof(read_logit), &read_logit), "wrrn arg1");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 2, sizeof(norm_w), &norm_w), "wrrn arg2");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 3, sizeof(out), &out), "wrrn arg3");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 4, sizeof(num_streams), &num_streams), "wrrn arg4");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 5, sizeof(hidden), &hidden), "wrrn arg5");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 6, sizeof(eps), &eps), "wrrn arg6");
    ml5_l0_check(zeKernelSetGroupSize(zk, 256, 1, 1), "setGroupSize(wrrn)");
    ze_group_count_t d{1, 1, 1};
    ml5_l0_check(zeCommandListAppendLaunchKernel(cl, zk, &d, nullptr, 0, nullptr), "append(wrrn)");
}

void append_ml5_wide_write_inplace_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    bf16* streams, const bf16* upd,
    const bf16* write_logit, const bf16* ret_logit,
    int num_streams, int hidden, float max_forget) {
    if (false) {
        actx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(256), sycl::range<1>(256)),
            Ml5WideWriteInplaceKernel{nullptr, nullptr, nullptr, nullptr, 1, 1, 0.1f});
    }
    ze_kernel_handle_t zk = get_or_load_ml5_kernel<Ml5WideWriteInplaceKernel>(actx, "ml5_wide_write", 7);
    ml5_l0_check(zeKernelSetArgumentValue(zk, 0, sizeof(streams), &streams), "wwi arg0");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 1, sizeof(upd), &upd), "wwi arg1");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 2, sizeof(write_logit), &write_logit), "wwi arg2");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 3, sizeof(ret_logit), &ret_logit), "wwi arg3");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 4, sizeof(num_streams), &num_streams), "wwi arg4");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 5, sizeof(hidden), &hidden), "wwi arg5");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 6, sizeof(max_forget), &max_forget), "wwi arg6");
    constexpr uint32_t wg = 256;
    const uint32_t wgs = static_cast<uint32_t>((num_streams * hidden + wg - 1) / wg);
    ml5_l0_check(zeKernelSetGroupSize(zk, wg, 1, 1), "setGroupSize(wwi)");
    ze_group_count_t d{wgs, 1, 1};
    ml5_l0_check(zeCommandListAppendLaunchKernel(cl, zk, &d, nullptr, 0, nullptr), "append(wwi)");
}

void append_ml5_add_wide_write_inplace_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    bf16* streams, const bf16* a, const bf16* b,
    const bf16* write_logit, const bf16* ret_logit,
    int num_streams, int hidden, float max_forget) {
    if (false) {
        actx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(256), sycl::range<1>(256)),
            Ml5AddWideWriteInplaceKernel{nullptr, nullptr, nullptr, nullptr, nullptr, 1, 1, 0.1f});
    }
    ze_kernel_handle_t zk = get_or_load_ml5_kernel<Ml5AddWideWriteInplaceKernel>(actx, "ml5_add_wide_write", 8);
    ml5_l0_check(zeKernelSetArgumentValue(zk, 0, sizeof(streams), &streams), "awwi arg0");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 1, sizeof(a), &a), "awwi arg1");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 2, sizeof(b), &b), "awwi arg2");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 3, sizeof(write_logit), &write_logit), "awwi arg3");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 4, sizeof(ret_logit), &ret_logit), "awwi arg4");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 5, sizeof(num_streams), &num_streams), "awwi arg5");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 6, sizeof(hidden), &hidden), "awwi arg6");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 7, sizeof(max_forget), &max_forget), "awwi arg7");
    constexpr uint32_t wg = 256;
    const uint32_t wgs = static_cast<uint32_t>((num_streams * hidden + wg - 1) / wg);
    ml5_l0_check(zeKernelSetGroupSize(zk, wg, 1, 1), "setGroupSize(awwi)");
    ze_group_count_t d{wgs, 1, 1};
    ml5_l0_check(zeCommandListAppendLaunchKernel(cl, zk, &d, nullptr, 0, nullptr), "append(awwi)");
}

void append_ml5_wide_write_and_read_rms_norm_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    bf16* streams, const bf16* upd,
    const bf16* write_logit, const bf16* ret_logit,
    const bf16* read_logit, const bf16* norm_w, bf16* out,
    int num_streams, int hidden, float max_forget, float eps) {
    if (num_streams > 8) throw std::invalid_argument("ml5 ww_rn num_streams > 8");
    if (false) {
        actx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(256), sycl::range<1>(256)),
            Ml5WwRnKernel{nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 1, 1, 0.1f, 1e-5f});
    }
    ze_kernel_handle_t zk = get_or_load_ml5_kernel<Ml5WwRnKernel>(actx, "ml5_ww_rn", 11);
    ml5_l0_check(zeKernelSetArgumentValue(zk, 0, sizeof(streams), &streams), "wwrn arg0");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 1, sizeof(upd), &upd), "wwrn arg1");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 2, sizeof(write_logit), &write_logit), "wwrn arg2");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 3, sizeof(ret_logit), &ret_logit), "wwrn arg3");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 4, sizeof(read_logit), &read_logit), "wwrn arg4");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 5, sizeof(norm_w), &norm_w), "wwrn arg5");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 6, sizeof(out), &out), "wwrn arg6");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 7, sizeof(num_streams), &num_streams), "wwrn arg7");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 8, sizeof(hidden), &hidden), "wwrn arg8");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 9, sizeof(max_forget), &max_forget), "wwrn arg9");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 10, sizeof(eps), &eps), "wwrn arg10");
    ml5_l0_check(zeKernelSetGroupSize(zk, 256, 1, 1), "setGroupSize(wwrn)");
    ze_group_count_t d{1, 1, 1};
    ml5_l0_check(zeCommandListAppendLaunchKernel(cl, zk, &d, nullptr, 0, nullptr), "append(wwrn)");
}

void append_ml5_add_wide_write_and_read_rms_norm_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    bf16* streams, const bf16* a, const bf16* b,
    const bf16* write_logit, const bf16* ret_logit,
    const bf16* read_logit, const bf16* norm_w, bf16* out,
    int num_streams, int hidden, float max_forget, float eps) {
    if (num_streams > 8) throw std::invalid_argument("ml5 aww_rn num_streams > 8");
    if (false) {
        actx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(256), sycl::range<1>(256)),
            Ml5AwwRnKernel{nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 1, 1, 0.1f, 1e-5f});
    }
    ze_kernel_handle_t zk = get_or_load_ml5_kernel<Ml5AwwRnKernel>(actx, "ml5_aww_rn", 12);
    ml5_l0_check(zeKernelSetArgumentValue(zk, 0, sizeof(streams), &streams), "awwrn arg0");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 1, sizeof(a), &a), "awwrn arg1");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 2, sizeof(b), &b), "awwrn arg2");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 3, sizeof(write_logit), &write_logit), "awwrn arg3");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 4, sizeof(ret_logit), &ret_logit), "awwrn arg4");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 5, sizeof(read_logit), &read_logit), "awwrn arg5");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 6, sizeof(norm_w), &norm_w), "awwrn arg6");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 7, sizeof(out), &out), "awwrn arg7");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 8, sizeof(num_streams), &num_streams), "awwrn arg8");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 9, sizeof(hidden), &hidden), "awwrn arg9");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 10, sizeof(max_forget), &max_forget), "awwrn arg10");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 11, sizeof(eps), &eps), "awwrn arg11");
    ml5_l0_check(zeKernelSetGroupSize(zk, 256, 1, 1), "setGroupSize(awwrn)");
    ze_group_count_t d{1, 1, 1};
    ml5_l0_check(zeCommandListAppendLaunchKernel(cl, zk, &d, nullptr, 0, nullptr), "append(awwrn)");
}

void append_ml5_wide_write_and_dual_read_rms_norm_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    bf16* streams, const bf16* upd,
    const bf16* write_logit, const bf16* ret_logit,
    const bf16* read_logit0, const bf16* norm_w0, bf16* out0,
    const bf16* read_logit1, const bf16* norm_w1, bf16* out1,
    int num_streams, int hidden, float max_forget, float eps) {
    if (num_streams > 8) throw std::invalid_argument("ml5 ww_drn num_streams > 8");
    if (false) {
        actx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(256), sycl::range<1>(256)),
            Ml5WwDrnKernel{nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                           nullptr, nullptr, nullptr, 1, 1, 0.1f, 1e-5f});
    }
    ze_kernel_handle_t zk = get_or_load_ml5_kernel<Ml5WwDrnKernel>(actx, "ml5_ww_drn", 14);
    ml5_l0_check(zeKernelSetArgumentValue(zk, 0, sizeof(streams), &streams), "wwdrn arg0");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 1, sizeof(upd), &upd), "wwdrn arg1");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 2, sizeof(write_logit), &write_logit), "wwdrn arg2");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 3, sizeof(ret_logit), &ret_logit), "wwdrn arg3");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 4, sizeof(read_logit0), &read_logit0), "wwdrn arg4");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 5, sizeof(norm_w0), &norm_w0), "wwdrn arg5");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 6, sizeof(out0), &out0), "wwdrn arg6");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 7, sizeof(read_logit1), &read_logit1), "wwdrn arg7");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 8, sizeof(norm_w1), &norm_w1), "wwdrn arg8");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 9, sizeof(out1), &out1), "wwdrn arg9");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 10, sizeof(num_streams), &num_streams), "wwdrn arg10");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 11, sizeof(hidden), &hidden), "wwdrn arg11");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 12, sizeof(max_forget), &max_forget), "wwdrn arg12");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 13, sizeof(eps), &eps), "wwdrn arg13");
    ml5_l0_check(zeKernelSetGroupSize(zk, 256, 1, 1), "setGroupSize(wwdrn)");
    ze_group_count_t d{1, 1, 1};
    ml5_l0_check(zeCommandListAppendLaunchKernel(cl, zk, &d, nullptr, 0, nullptr), "append(wwdrn)");
}

void append_ml5_add_wide_write_and_dual_read_rms_norm_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    bf16* streams, const bf16* a, const bf16* b,
    const bf16* write_logit, const bf16* ret_logit,
    const bf16* read_logit0, const bf16* norm_w0, bf16* out0,
    const bf16* read_logit1, const bf16* norm_w1, bf16* out1,
    int num_streams, int hidden, float max_forget, float eps) {
    if (num_streams > 8) throw std::invalid_argument("ml5 aww_drn num_streams > 8");
    if (false) {
        actx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(256), sycl::range<1>(256)),
            Ml5AwwDrnKernel{nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                            nullptr, nullptr, nullptr, 1, 1, 0.1f, 1e-5f});
    }
    ze_kernel_handle_t zk = get_or_load_ml5_kernel<Ml5AwwDrnKernel>(actx, "ml5_aww_drn", 15);
    ml5_l0_check(zeKernelSetArgumentValue(zk, 0, sizeof(streams), &streams), "awwdrn arg0");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 1, sizeof(a), &a), "awwdrn arg1");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 2, sizeof(b), &b), "awwdrn arg2");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 3, sizeof(write_logit), &write_logit), "awwdrn arg3");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 4, sizeof(ret_logit), &ret_logit), "awwdrn arg4");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 5, sizeof(read_logit0), &read_logit0), "awwdrn arg5");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 6, sizeof(norm_w0), &norm_w0), "awwdrn arg6");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 7, sizeof(out0), &out0), "awwdrn arg7");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 8, sizeof(read_logit1), &read_logit1), "awwdrn arg8");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 9, sizeof(norm_w1), &norm_w1), "awwdrn arg9");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 10, sizeof(out1), &out1), "awwdrn arg10");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 11, sizeof(num_streams), &num_streams), "awwdrn arg11");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 12, sizeof(hidden), &hidden), "awwdrn arg12");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 13, sizeof(max_forget), &max_forget), "awwdrn arg13");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 14, sizeof(eps), &eps), "awwdrn arg14");
    ml5_l0_check(zeKernelSetGroupSize(zk, 256, 1, 1), "setGroupSize(awwdrn)");
    ze_group_count_t d{1, 1, 1};
    ml5_l0_check(zeCommandListAppendLaunchKernel(cl, zk, &d, nullptr, 0, nullptr), "append(awwdrn)");
}

void append_ml5_clamped_relu2_bf16_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    const bf16* x, bf16* out, int numel, float clamp_scale) {
    if (false) {
        actx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(256), sycl::range<1>(256)),
            Ml5ClampedRelu2Kernel{nullptr, nullptr, 0, 16.0f});
    }
    ze_kernel_handle_t zk = get_or_load_ml5_kernel<Ml5ClampedRelu2Kernel>(actx, "ml5_clamped_relu2", 4);
    ml5_l0_check(zeKernelSetArgumentValue(zk, 0, sizeof(x), &x), "crelu2 arg0");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 1, sizeof(out), &out), "crelu2 arg1");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 2, sizeof(numel), &numel), "crelu2 arg2");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 3, sizeof(clamp_scale), &clamp_scale), "crelu2 arg3");
    constexpr uint32_t wg = 256;
    const uint32_t wgs = static_cast<uint32_t>((numel + wg - 1) / wg);
    ml5_l0_check(zeKernelSetGroupSize(zk, wg, 1, 1), "setGroupSize(crelu2)");
    ze_group_count_t d{wgs, 1, 1};
    ml5_l0_check(zeCommandListAppendLaunchKernel(cl, zk, &d, nullptr, 0, nullptr), "append(crelu2)");
}

void append_ml5_linear_bf16_w_out_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    const bf16* x, const bf16* w, void* y,
    int in_dim, int out_dim, bool out_f32) {
    ze_kernel_handle_t zk = nullptr;
    if (out_f32) {
        if (false) {
            actx.sycl_queue().parallel_for(
                sycl::nd_range<1>(sycl::range<1>(128), sycl::range<1>(128)),
                Ml5LinearBf16WKernel<true>{nullptr, nullptr, nullptr, 0, 0});
        }
        zk = get_or_load_ml5_kernel<Ml5LinearBf16WKernel<true>>(actx, "ml5_linear_bf16_f32", 5);
    } else {
        if (false) {
            actx.sycl_queue().parallel_for(
                sycl::nd_range<1>(sycl::range<1>(128), sycl::range<1>(128)),
                Ml5LinearBf16WKernel<false>{nullptr, nullptr, nullptr, 0, 0});
        }
        zk = get_or_load_ml5_kernel<Ml5LinearBf16WKernel<false>>(actx, "ml5_linear_bf16_bf16", 5);
    }
    ml5_l0_check(zeKernelSetArgumentValue(zk, 0, sizeof(x), &x), "lin arg0");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 1, sizeof(w), &w), "lin arg1");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 2, sizeof(y), &y), "lin arg2");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 3, sizeof(in_dim), &in_dim), "lin arg3");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 4, sizeof(out_dim), &out_dim), "lin arg4");
    constexpr uint32_t kSgs = 8;
    constexpr uint32_t wg = kSgs * 16;
    const uint32_t wgs = static_cast<uint32_t>(out_dim);
    ml5_l0_check(zeKernelSetGroupSize(zk, wg, 1, 1), "setGroupSize(lin)");
    ze_group_count_t d{wgs, 1, 1};
    ml5_l0_check(zeCommandListAppendLaunchKernel(cl, zk, &d, nullptr, 0, nullptr), "append(lin)");
}

void append_ml5_moe_router_sigmoid_topk_f32_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    const float* router_logits, const float* router_biases,
    int32_t* topk_ids, float* topk_weights,
    int num_experts, int top_k, float routed_scale, bool bias_on_logits) {
    if (num_experts <= 0 || num_experts > 1024 || top_k <= 0 || top_k > 32) {
        throw std::invalid_argument("ml5 moe_router_topk invalid dims");
    }
    if (false) {
        actx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(256), sycl::range<1>(256)),
            Ml5MoeRouterTopkKernel{nullptr, nullptr, nullptr, nullptr, 0, 0, 1.0f, 0});
    }
    ze_kernel_handle_t zk = get_or_load_ml5_kernel<Ml5MoeRouterTopkKernel>(actx, "ml5_router_topk", 8);
    const int bol = bias_on_logits ? 1 : 0;
    ml5_l0_check(zeKernelSetArgumentValue(zk, 0, sizeof(router_logits), &router_logits), "rtr arg0");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 1, sizeof(router_biases), &router_biases), "rtr arg1");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 2, sizeof(topk_ids), &topk_ids), "rtr arg2");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 3, sizeof(topk_weights), &topk_weights), "rtr arg3");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 4, sizeof(num_experts), &num_experts), "rtr arg4");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 5, sizeof(top_k), &top_k), "rtr arg5");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 6, sizeof(routed_scale), &routed_scale), "rtr arg6");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 7, sizeof(bol), &bol), "rtr arg7");
    ml5_l0_check(zeKernelSetGroupSize(zk, 256, 1, 1), "setGroupSize(rtr)");
    ze_group_count_t d{1, 1, 1};
    ml5_l0_check(zeCommandListAppendLaunchKernel(cl, zk, &d, nullptr, 0, nullptr), "append(rtr)");
}

void append_ml5_gdp_qkv_conv1d_silu_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    const bf16* qkvg,
    const bf16* qw, const bf16* kw, const bf16* vw,
    bf16* q_state, bf16* k_state, bf16* v_state,
    bf16* q_out, bf16* k_out, bf16* v_out,
    int q_dim, int k_dim, int v_dim, int K) {
    if (K <= 1 || K > 8) throw std::invalid_argument("ml5 gdp_qkv_conv1d supports 2 <= K <= 8");
    if (false) {
        actx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(256), sycl::range<1>(256)),
            Ml5GdpQkvConv1dSiluKernel{nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                      nullptr, nullptr, nullptr, 0, 0, 0, 4});
    }
    ze_kernel_handle_t zk = get_or_load_ml5_kernel<Ml5GdpQkvConv1dSiluKernel>(actx, "ml5_gdp_qkv_conv", 14);
    ml5_l0_check(zeKernelSetArgumentValue(zk, 0, sizeof(qkvg), &qkvg), "conv arg0");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 1, sizeof(qw), &qw), "conv arg1");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 2, sizeof(kw), &kw), "conv arg2");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 3, sizeof(vw), &vw), "conv arg3");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 4, sizeof(q_state), &q_state), "conv arg4");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 5, sizeof(k_state), &k_state), "conv arg5");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 6, sizeof(v_state), &v_state), "conv arg6");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 7, sizeof(q_out), &q_out), "conv arg7");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 8, sizeof(k_out), &k_out), "conv arg8");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 9, sizeof(v_out), &v_out), "conv arg9");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 10, sizeof(q_dim), &q_dim), "conv arg10");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 11, sizeof(k_dim), &k_dim), "conv arg11");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 12, sizeof(v_dim), &v_dim), "conv arg12");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 13, sizeof(K), &K), "conv arg13");
    constexpr uint32_t wg = 256;
    const uint32_t wgs = static_cast<uint32_t>((q_dim + k_dim + v_dim + wg - 1) / wg);
    ml5_l0_check(zeKernelSetGroupSize(zk, wg, 1, 1), "setGroupSize(conv)");
    ze_group_count_t d{wgs, 1, 1};
    ml5_l0_check(zeCommandListAppendLaunchKernel(cl, zk, &d, nullptr, 0, nullptr), "append(conv)");
}

void append_ml5_gdp_householder_scan_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    const bf16* q_c, const bf16* k_c, const bf16* v_c,
    const float* decay_f32, const float* beta_f32,
    const bf16* A_log, const bf16* dt_bias,
    float* ssm_state_f32, bf16* out_bf16,
    int H, int nh, int kd, int vd,
    bool has_decay_lb, float decay_lb) {
    if ((kd % 16) != 0 || kd > 256 || nh > 8) {
        throw std::invalid_argument("ml5 gdp_scan invalid dims");
    }
    if (false) {
        actx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(128), sycl::range<1>(128)),
            Ml5GdpScanKernel{nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                             nullptr, nullptr, 0, 0, 16, 16, 0, 0.0f});
    }
    ze_kernel_handle_t zk = get_or_load_ml5_kernel<Ml5GdpScanKernel>(actx, "ml5_gdp_scan", 15);
    const int hdlb = has_decay_lb ? 1 : 0;
    ml5_l0_check(zeKernelSetArgumentValue(zk, 0, sizeof(q_c), &q_c), "scan arg0");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 1, sizeof(k_c), &k_c), "scan arg1");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 2, sizeof(v_c), &v_c), "scan arg2");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 3, sizeof(decay_f32), &decay_f32), "scan arg3");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 4, sizeof(beta_f32), &beta_f32), "scan arg4");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 5, sizeof(A_log), &A_log), "scan arg5");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 6, sizeof(dt_bias), &dt_bias), "scan arg6");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 7, sizeof(ssm_state_f32), &ssm_state_f32), "scan arg7");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 8, sizeof(out_bf16), &out_bf16), "scan arg8");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 9, sizeof(H), &H), "scan arg9");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 10, sizeof(nh), &nh), "scan arg10");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 11, sizeof(kd), &kd), "scan arg11");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 12, sizeof(vd), &vd), "scan arg12");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 13, sizeof(hdlb), &hdlb), "scan arg13");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 14, sizeof(decay_lb), &decay_lb), "scan arg14");
    constexpr uint32_t kSgs = 8;
    constexpr uint32_t wg = kSgs * 16;
    const uint32_t wgs = static_cast<uint32_t>((H * vd + kSgs - 1) / kSgs);
    ml5_l0_check(zeKernelSetGroupSize(zk, wg, 1, 1), "setGroupSize(scan)");
    ze_group_count_t d{wgs, 1, 1};
    ml5_l0_check(zeCommandListAppendLaunchKernel(cl, zk, &d, nullptr, 0, nullptr), "append(scan)");
}

void append_ml5_rms_norm_gated_group_bf16_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    const bf16* o, const bf16* gate, const bf16* weight,
    bf16* out, int H, int vd, float eps) {
    if (false) {
        actx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(128), sycl::range<1>(128)),
            Ml5RmsNormGatedKernel{nullptr, nullptr, nullptr, nullptr, 0, 0, 1e-5f});
    }
    ze_kernel_handle_t zk = get_or_load_ml5_kernel<Ml5RmsNormGatedKernel>(actx, "ml5_rms_norm_gated", 7);
    ml5_l0_check(zeKernelSetArgumentValue(zk, 0, sizeof(o), &o), "rng arg0");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 1, sizeof(gate), &gate), "rng arg1");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 2, sizeof(weight), &weight), "rng arg2");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 3, sizeof(out), &out), "rng arg3");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 4, sizeof(H), &H), "rng arg4");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 5, sizeof(vd), &vd), "rng arg5");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 6, sizeof(eps), &eps), "rng arg6");
    constexpr uint32_t kSgs = 8;
    constexpr uint32_t wg = kSgs * 16;
    const uint32_t wgs = static_cast<uint32_t>((H + kSgs - 1) / kSgs);
    ml5_l0_check(zeKernelSetGroupSize(zk, wg, 1, 1), "setGroupSize(rng)");
    ze_group_count_t d{wgs, 1, 1};
    ml5_l0_check(zeCommandListAppendLaunchKernel(cl, zk, &d, nullptr, 0, nullptr), "append(rng)");
}

void append_ml5_gdp_householder_scan_gated_norm_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    const bf16* q_c, const bf16* k_c, const bf16* v_c,
    const float* decay_f32, const float* beta_f32,
    const bf16* A_log, const bf16* dt_bias,
    const bf16* gate, const bf16* o_norm_w,
    float* ssm_state_f32, bf16* out_norm_bf16,
    int H, int nh, int kd, int vd,
    bool has_decay_lb, float decay_lb, float eps) {
    if ((kd % 16) != 0 || kd > 256 || (vd % 16) != 0 || vd > 128 || nh > 8 ||
        !((vd <= 64 && kd <= 256) || (vd <= 128 && kd <= 128))) {
        throw std::invalid_argument("ml5 gdp_scan_gated_norm invalid dims");
    }
    if (false) {
        actx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(512), sycl::range<1>(512)),
            Ml5GdpScanGatedNormKernel{nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                      nullptr, nullptr, nullptr, nullptr, 0, 0, 16, 16, 0, 0.0f, 1e-5f});
    }
    ze_kernel_handle_t zk = get_or_load_ml5_kernel<Ml5GdpScanGatedNormKernel>(actx, "ml5_gdp_scan_gn", 18);
    const int hdlb = has_decay_lb ? 1 : 0;
    ml5_l0_check(zeKernelSetArgumentValue(zk, 0, sizeof(q_c), &q_c), "scangn arg0");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 1, sizeof(k_c), &k_c), "scangn arg1");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 2, sizeof(v_c), &v_c), "scangn arg2");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 3, sizeof(decay_f32), &decay_f32), "scangn arg3");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 4, sizeof(beta_f32), &beta_f32), "scangn arg4");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 5, sizeof(A_log), &A_log), "scangn arg5");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 6, sizeof(dt_bias), &dt_bias), "scangn arg6");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 7, sizeof(gate), &gate), "scangn arg7");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 8, sizeof(o_norm_w), &o_norm_w), "scangn arg8");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 9, sizeof(ssm_state_f32), &ssm_state_f32), "scangn arg9");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 10, sizeof(out_norm_bf16), &out_norm_bf16), "scangn arg10");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 11, sizeof(H), &H), "scangn arg11");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 12, sizeof(nh), &nh), "scangn arg12");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 13, sizeof(kd), &kd), "scangn arg13");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 14, sizeof(vd), &vd), "scangn arg14");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 15, sizeof(hdlb), &hdlb), "scangn arg15");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 16, sizeof(decay_lb), &decay_lb), "scangn arg16");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 17, sizeof(eps), &eps), "scangn arg17");
    ml5_l0_check(zeKernelSetGroupSize(zk, 512, 1, 1), "setGroupSize(scangn)");
    ze_group_count_t d{static_cast<uint32_t>(H), 1, 1};
    ml5_l0_check(zeCommandListAppendLaunchKernel(cl, zk, &d, nullptr, 0, nullptr), "append(scangn)");
}

void append_ml5_layer_norm_bf16_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    const bf16* x, const bf16* weight, const bf16* bias,
    bf16* out, int dim, float eps) {
    if (false) {
        actx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(256), sycl::range<1>(256)),
            Ml5LayerNormKernel{nullptr, nullptr, nullptr, nullptr, 0, 1e-6f});
    }
    ze_kernel_handle_t zk = get_or_load_ml5_kernel<Ml5LayerNormKernel>(actx, "ml5_layer_norm", 6);
    ml5_l0_check(zeKernelSetArgumentValue(zk, 0, sizeof(x), &x), "ln arg0");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 1, sizeof(weight), &weight), "ln arg1");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 2, sizeof(bias), &bias), "ln arg2");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 3, sizeof(out), &out), "ln arg3");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 4, sizeof(dim), &dim), "ln arg4");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 5, sizeof(eps), &eps), "ln arg5");
    ml5_l0_check(zeKernelSetGroupSize(zk, 256, 1, 1), "setGroupSize(ln)");
    ze_group_count_t d{1, 1, 1};
    ml5_l0_check(zeCommandListAppendLaunchKernel(cl, zk, &d, nullptr, 0, nullptr), "append(ln)");
}

void append_ml5_dsa_idx_k_write_ctrl_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    const bf16* k_new, bf16* k_cache,
    const int32_t* d_kv_pos, int hd) {
    if (false) {
        actx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(128), sycl::range<1>(128)),
            Ml5DsaIdxKWriteCtrlKernel{nullptr, nullptr, nullptr, 0});
    }
    ze_kernel_handle_t zk = get_or_load_ml5_kernel<Ml5DsaIdxKWriteCtrlKernel>(actx, "ml5_dsa_idx_k_write", 4);
    ml5_l0_check(zeKernelSetArgumentValue(zk, 0, sizeof(k_new), &k_new), "idxkw arg0");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 1, sizeof(k_cache), &k_cache), "idxkw arg1");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 2, sizeof(d_kv_pos), &d_kv_pos), "idxkw arg2");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 3, sizeof(hd), &hd), "idxkw arg3");
    constexpr uint32_t wg = 128;
    const uint32_t wgs = static_cast<uint32_t>((hd + wg - 1) / wg);
    ml5_l0_check(zeKernelSetGroupSize(zk, wg, 1, 1), "setGroupSize(idxkw)");
    ze_group_count_t d{wgs, 1, 1};
    ml5_l0_check(zeCommandListAppendLaunchKernel(cl, zk, &d, nullptr, 0, nullptr), "append(idxkw)");
}

void append_ml5_dsa_kv_write_ctrl_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    const bf16* k_new, const bf16* v_new,
    bf16* k_cache, bf16* v_cache,
    const int32_t* d_kv_pos,
    int nkv, int hd, int max_seq_len) {
    if (false) {
        actx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(256), sycl::range<1>(256)),
            Ml5DsaKvWriteCtrlKernel{nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, 0});
    }
    ze_kernel_handle_t zk_w = get_or_load_ml5_kernel<Ml5DsaKvWriteCtrlKernel>(actx, "ml5_dsa_kv_write", 8);
    ml5_l0_check(zeKernelSetArgumentValue(zk_w, 0, sizeof(k_new), &k_new), "kvw arg0");
    ml5_l0_check(zeKernelSetArgumentValue(zk_w, 1, sizeof(v_new), &v_new), "kvw arg1");
    ml5_l0_check(zeKernelSetArgumentValue(zk_w, 2, sizeof(k_cache), &k_cache), "kvw arg2");
    ml5_l0_check(zeKernelSetArgumentValue(zk_w, 3, sizeof(v_cache), &v_cache), "kvw arg3");
    ml5_l0_check(zeKernelSetArgumentValue(zk_w, 4, sizeof(d_kv_pos), &d_kv_pos), "kvw arg4");
    ml5_l0_check(zeKernelSetArgumentValue(zk_w, 5, sizeof(nkv), &nkv), "kvw arg5");
    ml5_l0_check(zeKernelSetArgumentValue(zk_w, 6, sizeof(hd), &hd), "kvw arg6");
    ml5_l0_check(zeKernelSetArgumentValue(zk_w, 7, sizeof(max_seq_len), &max_seq_len), "kvw arg7");
    constexpr uint32_t wg_w = 256;
    const uint32_t wgs_w = static_cast<uint32_t>((nkv * hd + wg_w - 1) / wg_w);
    ml5_l0_check(zeKernelSetGroupSize(zk_w, wg_w, 1, 1), "setGroupSize(kvw)");
    ze_group_count_t dw{wgs_w, 1, 1};
    ml5_l0_check(zeCommandListAppendLaunchKernel(cl, zk_w, &dw, nullptr, 0, nullptr), "append(kvw)");
}

void append_ml5_dsa_attn_ctrl_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    const bf16* q, bf16* k_cache, bf16* v_cache, bf16* out,
    const int32_t* d_kv_pos,
    int nh, int nkv, int hd, int max_seq_len) {
    if (hd > 256 || (hd % 16) != 0) throw std::invalid_argument("ml5 dsa_attn invalid hd");
    if (false) {
        actx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(256), sycl::range<1>(256)),
            Ml5DsaAttnSplitK8CtrlKernel{nullptr, nullptr, nullptr, nullptr, nullptr, 0, 1, 16, 0});
    }
    ze_kernel_handle_t zk_a = get_or_load_ml5_kernel<Ml5DsaAttnSplitK8CtrlKernel>(actx, "ml5_dsa_attn_sk16", 9);
    ml5_l0_check(zeKernelSetArgumentValue(zk_a, 0, sizeof(q), &q), "dsaa arg0");
    ml5_l0_check(zeKernelSetArgumentValue(zk_a, 1, sizeof(k_cache), &k_cache), "dsaa arg1");
    ml5_l0_check(zeKernelSetArgumentValue(zk_a, 2, sizeof(v_cache), &v_cache), "dsaa arg2");
    ml5_l0_check(zeKernelSetArgumentValue(zk_a, 3, sizeof(out), &out), "dsaa arg3");
    ml5_l0_check(zeKernelSetArgumentValue(zk_a, 4, sizeof(d_kv_pos), &d_kv_pos), "dsaa arg4");
    ml5_l0_check(zeKernelSetArgumentValue(zk_a, 5, sizeof(nh), &nh), "dsaa arg5");
    ml5_l0_check(zeKernelSetArgumentValue(zk_a, 6, sizeof(nkv), &nkv), "dsaa arg6");
    ml5_l0_check(zeKernelSetArgumentValue(zk_a, 7, sizeof(hd), &hd), "dsaa arg7");
    ml5_l0_check(zeKernelSetArgumentValue(zk_a, 8, sizeof(max_seq_len), &max_seq_len), "dsaa arg8");
    ml5_l0_check(zeKernelSetGroupSize(zk_a, 256, 1, 1), "setGroupSize(dsaa)");
    ze_group_count_t da{static_cast<uint32_t>(nh), 1, 1};
    ml5_l0_check(zeCommandListAppendLaunchKernel(cl, zk_a, &da, nullptr, 0, nullptr), "append(dsaa)");
}

void append_ml5_dsa_kv_write_and_attn_ctrl_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    const bf16* q, const bf16* k_new, const bf16* v_new,
    bf16* k_cache, bf16* v_cache, bf16* out,
    const int32_t* d_kv_pos,
    int nh, int nkv, int hd, int max_seq_len) {
    append_ml5_dsa_kv_write_ctrl_l0(actx, cl, k_new, v_new, k_cache, v_cache, d_kv_pos, nkv, hd, max_seq_len);
    ml5_l0_check(zeCommandListAppendBarrier(cl, nullptr, 0, nullptr), "barrier(kvw->attn)");
    append_ml5_dsa_attn_ctrl_l0(actx, cl, q, k_cache, v_cache, out, d_kv_pos, nh, nkv, hd, max_seq_len);
}

void append_ml5_dsa_idx_score_ctrl_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    const bf16* q_idx, const bf16* k_cache, const float* weights_idx,
    float* scores_out, const int32_t* d_kv_pos,
    int n_heads, int head_dim) {
    if (false) {
        actx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(256), sycl::range<1>(256)),
            Ml5DsaIdxScoreCtrlKernel{nullptr, nullptr, nullptr, nullptr, nullptr, 1, 16});
    }
    ze_kernel_handle_t zk = get_or_load_ml5_kernel<Ml5DsaIdxScoreCtrlKernel>(actx, "ml5_dsa_idx_score", 7);
    ml5_l0_check(zeKernelSetArgumentValue(zk, 0, sizeof(q_idx), &q_idx), "idxs arg0");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 1, sizeof(k_cache), &k_cache), "idxs arg1");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 2, sizeof(weights_idx), &weights_idx), "idxs arg2");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 3, sizeof(scores_out), &scores_out), "idxs arg3");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 4, sizeof(d_kv_pos), &d_kv_pos), "idxs arg4");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 5, sizeof(n_heads), &n_heads), "idxs arg5");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 6, sizeof(head_dim), &head_dim), "idxs arg6");
    ml5_l0_check(zeKernelSetGroupSize(zk, 256, 1, 1), "setGroupSize(idxs)");
    ze_group_count_t d{1, 1, 1};
    ml5_l0_check(zeCommandListAppendLaunchKernel(cl, zk, &d, nullptr, 0, nullptr), "append(idxs)");
}

void append_ml5_dsa_idx_topk_ctrl_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    const float* scores, int32_t* topk_out,
    const int32_t* d_kv_pos, int index_topk) {
    if (false) {
        actx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(256), sycl::range<1>(256)),
            Ml5DsaIdxTopkCtrlKernel{nullptr, nullptr, nullptr, 1});
    }
    ze_kernel_handle_t zk = get_or_load_ml5_kernel<Ml5DsaIdxTopkCtrlKernel>(actx, "ml5_dsa_idx_topk", 4);
    ml5_l0_check(zeKernelSetArgumentValue(zk, 0, sizeof(scores), &scores), "idxtk arg0");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 1, sizeof(topk_out), &topk_out), "idxtk arg1");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 2, sizeof(d_kv_pos), &d_kv_pos), "idxtk arg2");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 3, sizeof(index_topk), &index_topk), "idxtk arg3");
    ml5_l0_check(zeKernelSetGroupSize(zk, 256, 1, 1), "setGroupSize(idxtk)");
    ze_group_count_t d{1, 1, 1};
    ml5_l0_check(zeCommandListAppendLaunchKernel(cl, zk, &d, nullptr, 0, nullptr), "append(idxtk)");
}

void append_ml5_dsa_sparse_attn_ctrl_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    const bf16* q, bf16* k_cache, bf16* v_cache,
    const int32_t* topk_ids, bf16* out,
    const int32_t* d_kv_pos,
    int nh, int nkv, int hd, int max_seq_len, int index_topk) {
    if (hd > 256 || (hd % 16) != 0) throw std::invalid_argument("ml5 dsa_sparse_attn invalid hd");
    if (false) {
        actx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(256), sycl::range<1>(256)),
            Ml5DsaSparseAttnSplitK16CtrlKernel{nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                               0, 1, 16, 0, 1});
    }
    ze_kernel_handle_t zk = get_or_load_ml5_kernel<Ml5DsaSparseAttnSplitK16CtrlKernel>(
        actx, "ml5_dsa_sparse_attn_sk16", 11);
    ml5_l0_check(zeKernelSetArgumentValue(zk, 0, sizeof(q), &q), "dsas arg0");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 1, sizeof(k_cache), &k_cache), "dsas arg1");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 2, sizeof(v_cache), &v_cache), "dsas arg2");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 3, sizeof(topk_ids), &topk_ids), "dsas arg3");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 4, sizeof(out), &out), "dsas arg4");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 5, sizeof(d_kv_pos), &d_kv_pos), "dsas arg5");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 6, sizeof(nh), &nh), "dsas arg6");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 7, sizeof(nkv), &nkv), "dsas arg7");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 8, sizeof(hd), &hd), "dsas arg8");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 9, sizeof(max_seq_len), &max_seq_len), "dsas arg9");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 10, sizeof(index_topk), &index_topk), "dsas arg10");
    ml5_l0_check(zeKernelSetGroupSize(zk, 256, 1, 1), "setGroupSize(dsas)");
    ze_group_count_t d{static_cast<uint32_t>(nh), 1, 1};
    ml5_l0_check(zeCommandListAppendLaunchKernel(cl, zk, &d, nullptr, 0, nullptr), "append(dsas)");
}

void append_ml5_moe_weighted_sum_rmsnorm_hetero_indirect_bf16_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    const float* rank_acc_f32,
    const float* cpu_rank_out_host,
    const uint64_t* cpu_rank_mask_ptr,
    const float* topk_weights_f32,
    const bf16* norm_w_bf16,
    bf16* out_bf16,
    int top_k, int L, float eps) {
    if (top_k <= 0 || top_k > 64 || L <= 0) {
        throw std::invalid_argument("ml5 moe_weighted_sum_rmsnorm_hetero_indirect invalid dims");
    }
    if (false) {
        actx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(256), sycl::range<1>(256)),
            Ml5MoeWeightedSumRmsNormHeteroIndirectKernel{
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 1, 1, 1e-5f});
    }
    ze_kernel_handle_t zk = get_or_load_ml5_kernel<Ml5MoeWeightedSumRmsNormHeteroIndirectKernel>(
        actx, "ml5_moe_sum_norm_hetero_ind", 9);
    ml5_l0_check(zeKernelSetArgumentValue(zk, 0, sizeof(rank_acc_f32), &rank_acc_f32), "msh arg0");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 1, sizeof(cpu_rank_out_host), &cpu_rank_out_host), "msh arg1");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 2, sizeof(cpu_rank_mask_ptr), &cpu_rank_mask_ptr), "msh arg2");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 3, sizeof(topk_weights_f32), &topk_weights_f32), "msh arg3");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 4, sizeof(norm_w_bf16), &norm_w_bf16), "msh arg4");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 5, sizeof(out_bf16), &out_bf16), "msh arg5");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 6, sizeof(top_k), &top_k), "msh arg6");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 7, sizeof(L), &L), "msh arg7");
    ml5_l0_check(zeKernelSetArgumentValue(zk, 8, sizeof(eps), &eps), "msh arg8");
    ml5_l0_check(zeKernelSetGroupSize(zk, 256, 1, 1), "setGroupSize(msh)");
    ze_group_count_t d{1, 1, 1};
    ml5_l0_check(zeCommandListAppendLaunchKernel(cl, zk, &d, nullptr, 0, nullptr), "append(msh)");
}

} // namespace ops
