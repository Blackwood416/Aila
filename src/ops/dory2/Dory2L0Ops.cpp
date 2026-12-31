#include "ops/dory2/Dory2L0Ops.hpp"
#include "ops/dory2/Dory2GdpScanKernel.hpp"

#include "base/Profiling.hpp"

#include <algorithm>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace ops {

namespace {

inline void d2l0_check(ze_result_t r, const char* what) {
    if (r != ZE_RESULT_SUCCESS) {
        std::ostringstream oss;
        oss << "Dory2L0Ops: " << what << " failed (ze_result=0x" << std::hex << r << ")";
        throw std::runtime_error(oss.str());
    }
}

struct CachedD2Kernel {
    sycl::kernel_bundle<sycl::bundle_state::executable> bundle;
    sycl::kernel sk;
    ze_kernel_handle_t zk = nullptr;
};

struct D2KernelKey {
    ze_context_handle_t zctx = nullptr;
    std::string name;
    bool operator==(const D2KernelKey& o) const { return zctx == o.zctx && name == o.name; }
};

struct D2KernelHash {
    size_t operator()(const D2KernelKey& k) const {
        return std::hash<void*>{}(k.zctx) ^ (std::hash<std::string>{}(k.name) << 1);
    }
};

struct D2KernelCache {
    std::mutex mu;
    std::unordered_map<D2KernelKey, std::unique_ptr<CachedD2Kernel>, D2KernelHash> map;
};

D2KernelCache& d2_kernel_cache() {
    static D2KernelCache* cache = new D2KernelCache();
    return *cache;
}

template <typename KernelT>
ze_kernel_handle_t get_or_load_d2_kernel(aurex::Context& actx, const char* name,
                                         uint32_t expected_args) {
    auto& cache = d2_kernel_cache();
    D2KernelKey key{actx.ze_context(), name};
    std::lock_guard<std::mutex> lock(cache.mu);
    auto it = cache.map.find(key);
    if (it != cache.map.end()) return it->second->zk;

    auto kid = sycl::get_kernel_id<KernelT>();
    auto bundle = sycl::get_kernel_bundle<sycl::bundle_state::executable>(
        actx.sycl_context(), {actx.sycl_device()}, {kid});
    auto sk = bundle.get_kernel(kid);
    ze_kernel_handle_t zk = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(sk);
    if (!zk) {
        throw std::runtime_error(std::string("Dory2L0Ops: failed to extract ze_kernel for ") + name);
    }
    ze_kernel_properties_t props{ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES};
    d2l0_check(zeKernelGetProperties(zk, &props), "zeKernelGetProperties");
    if (props.numKernelArgs != expected_args) {
        std::ostringstream oss;
        oss << "Dory2L0Ops: ABI mismatch for " << name << ": got " << props.numKernelArgs
            << " args, expected " << expected_args;
        throw std::runtime_error(oss.str());
    }
    auto entry = std::make_unique<CachedD2Kernel>(CachedD2Kernel{std::move(bundle), std::move(sk), zk});
    auto* raw = entry.get();
    cache.map.emplace(std::move(key), std::move(entry));
    return raw->zk;
}

template <typename T>
inline void set_arg(ze_kernel_handle_t zk, uint32_t idx, T v) {
    d2l0_check(zeKernelSetArgumentValue(zk, idx, sizeof(T), &v), "zeKernelSetArgumentValue");
}

inline void launch_1d(ze_command_list_handle_t cl, ze_kernel_handle_t zk, uint32_t wg,
                      uint32_t groups) {
    d2l0_check(zeKernelSetGroupSize(zk, wg, 1, 1), "zeKernelSetGroupSize");
    ze_group_count_t d{groups, 1, 1};
    d2l0_check(zeCommandListAppendLaunchKernel(cl, zk, &d, nullptr, 0, nullptr),
               "zeCommandListAppendLaunchKernel");
}

inline uint32_t groups_for(int n, uint32_t wg) {
    return static_cast<uint32_t>((n + static_cast<int>(wg) - 1) / static_cast<int>(wg));
}

inline float k_to_f32(bf16 v) { return static_cast<float>(v); }
inline bf16 k_to_bf16(float v) { return bf16(v); }

// --- 1. Embedding lookup (dense BF16 table, device token id) ---
struct D2EmbedKernel {
    const bf16* table;
    const int32_t* token_id;
    bf16* out;
    int hidden;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        const int v = static_cast<int>(it.get_global_id(0));
        const int nvec = hidden >> 3;
        if (v >= nvec) return;
        const int id = *token_id;
        const auto* src = reinterpret_cast<const sycl::vec<bf16, 8>*>(
            table + static_cast<size_t>(id) * static_cast<size_t>(hidden));
        auto* dst = reinterpret_cast<sycl::vec<bf16, 8>*>(out);
        dst[v] = src[v];
    }
};

// --- 2. FiLM ---
struct D2FilmKernel {
    const bf16* x;
    const bf16* gamma;
    const bf16* beta;
    bf16* out;
    int dim;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        const int i = static_cast<int>(it.get_global_id(0));
        if (i >= dim) return;
        const float scale = 1.0f + k_to_f32(gamma[i]);
        const bf16 mul = k_to_bf16(k_to_f32(x[i]) * scale);
        out[i] = k_to_bf16(k_to_f32(mul) + k_to_f32(beta[i]));
    }
};

// --- 3. Entry mix ---
struct D2EntryMixKernel {
    const bf16* normed;
    const bf16* input_h;
    const bf16* gamma;
    const bf16* beta;
    const bf16* mix;
    bf16* out;
    int dim;
    int has_mix;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        const int i = static_cast<int>(it.get_global_id(0));
        if (i >= dim) return;
        const float scale = 1.0f + k_to_f32(gamma[i]);
        const bf16 mul = k_to_bf16(k_to_f32(normed[i]) * scale);
        const bf16 shifted = k_to_bf16(k_to_f32(mul) + k_to_f32(beta[i]));
        float v = k_to_f32(shifted);
        if (has_mix) {
            const bf16 mixed = k_to_bf16(k_to_f32(input_h[i]) * k_to_f32(mix[i]));
            v = k_to_f32(k_to_bf16(v + k_to_f32(mixed)));
        }
        out[i] = k_to_bf16(v);
    }
};

// --- 4. Mul vec ---
struct D2MulVecKernel {
    const bf16* x;
    const bf16* vec;
    bf16* out;
    int dim;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        const int i = static_cast<int>(it.get_global_id(0));
        if (i >= dim) return;
        out[i] = k_to_bf16(k_to_f32(x[i]) * k_to_f32(vec[i]));
    }
};

// --- 5. Add ---
struct D2AddKernel {
    const bf16* a;
    const bf16* b;
    bf16* out;
    int n;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        const int i = static_cast<int>(it.get_global_id(0));
        if (i >= n) return;
        out[i] = k_to_bf16(k_to_f32(a[i]) + k_to_f32(b[i]));
    }
};

// --- 6. Copy ---
struct D2CopyKernel {
    const bf16* src;
    bf16* dst;
    int n;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        const int v = static_cast<int>(it.get_global_id(0));
        const int nvec = n >> 3;
        if (v >= nvec) return;
        const auto* s = reinterpret_cast<const sycl::vec<bf16, 8>*>(src);
        auto* d = reinterpret_cast<sycl::vec<bf16, 8>*>(dst);
        d[v] = s[v];
    }
};

// --- 7. State beta with fused bias ---
struct D2StateBetaBiasKernel {
    const bf16* proj;
    const bf16* bias;
    const float* alpha_f32;
    bf16* beta_out;
    int dim;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        const int i = static_cast<int>(it.get_global_id(0));
        if (i >= dim) return;
        const bf16 p = k_to_bf16(k_to_f32(proj[i]) + k_to_f32(bias[i]));
        const float sig = 1.0f / (1.0f + sycl::exp(-k_to_f32(p)));
        beta_out[i] = k_to_bf16(sig * alpha_f32[i]);
    }
};

// --- 8. State update ---
struct D2StateUpdateKernel {
    bf16* state;
    const bf16* h;
    const bf16* beta;
    const bf16* exit_gate;
    int dim;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        const int i = static_cast<int>(it.get_global_id(0));
        if (i >= dim) return;
        const float s0 = k_to_f32(state[i]);
        const float hv = k_to_f32(h[i]);
        const float ns = k_to_f32(k_to_bf16(s0 + (hv - s0) * k_to_f32(beta[i])));
        state[i] = k_to_bf16(s0 + (ns - s0) * k_to_f32(exit_gate[i]));
    }
};

// --- 9. Gate residual ---
struct D2GateResidualKernel {
    bf16* h;
    const bf16* u;
    const bf16* gate;
    int dim;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        const int i = static_cast<int>(it.get_global_id(0));
        if (i >= dim) return;
        const float scale = 1.0f + k_to_f32(gate[i]);
        const bf16 gated = k_to_bf16(k_to_f32(u[i]) * scale);
        h[i] = k_to_bf16(k_to_f32(h[i]) + k_to_f32(gated));
    }
};

// --- 10. ReLU^2 ---
struct D2Relu2Kernel {
    const bf16* x;
    bf16* out;
    int n;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        const int i = static_cast<int>(it.get_global_id(0));
        if (i >= n) return;
        const float v = k_to_f32(x[i]);
        const float r = v > 0.0f ? v : 0.0f;
        out[i] = k_to_bf16(r * r);
    }
};

// --- 11. GDP causal depthwise conv1d + SiLU (single token) ---
struct D2Conv1dSiluKernel {
    const bf16* vp;
    const bf16* kp;
    const bf16* qp;
    const bf16* wp;
    bf16* sp;
    bf16* op;
    int vdim;
    int kdim;
    int qdim;
    int kernel;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        const int conv_dim = vdim + kdim + qdim;
        const int c = static_cast<int>(it.get_global_id(0));
        if (c >= conv_dim) return;
        const int rows = kernel - 1;
        if (kernel > 8) return;
        float w[8];
        for (int j = 0; j < kernel; ++j) {
            w[j] = k_to_f32(wp[static_cast<size_t>(c) * static_cast<size_t>(kernel) +
                                 static_cast<size_t>(j)]);
        }
        const bf16* src = nullptr;
        int col = 0;
        if (c < vdim) {
            src = vp;
            col = c;
        } else if (c < vdim + kdim) {
            src = kp;
            col = c - vdim;
        } else {
            src = qp;
            col = c - vdim - kdim;
        }
        float hist[8];
        for (int r = 0; r < rows; ++r) {
            hist[r] = k_to_f32(sp[static_cast<size_t>(r) * conv_dim + c]);
        }
        const float x = k_to_f32(src[col]);
        float acc = 0.0f;
        for (int r = 0; r < rows; ++r) acc += hist[r] * w[r];
        acc += x * w[rows];
        const float y = acc / (1.0f + sycl::exp(-acc));
        op[c] = k_to_bf16(y);
        for (int r = 0; r + 1 < rows; ++r) hist[r] = hist[r + 1];
        hist[rows - 1] = x;
        for (int r = 0; r < rows; ++r) {
            sp[static_cast<size_t>(r) * conv_dim + c] = k_to_bf16(hist[r]);
        }
    }
};

// --- 12. GDP Q/K L2 norm (single token) ---
struct D2NormQkKernel {
    const bf16* cp;
    bf16* op;
    int m;
    int vdim;
    int kdim;
    int hk;
    int dk;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        const int k_rows = m * hk;
        const int total_vecs = k_rows + hk;
        const int vec = static_cast<int>(it.get_global_id(0));
        if (vec >= total_vecs) return;
        const int k_off = vdim;
        const int q_off = vdim + kdim;
        const bool is_q = (vec >= k_rows);
        const int head_row = is_q ? (vec - k_rows) : vec;
        const bf16* src = is_q
            ? cp + q_off + static_cast<size_t>(head_row) * dk
            : cp + k_off + static_cast<size_t>(head_row) * dk;
        bf16* dst = op + (is_q ? (static_cast<size_t>(kdim) + static_cast<size_t>(head_row) * dk)
                               : static_cast<size_t>(head_row) * dk);
        float sum_sq = 0.0f;
        for (int d = 0; d < dk; ++d) {
            const float v = k_to_f32(src[d]);
            sum_sq += v * v;
        }
        const float inv = sycl::rsqrt(sum_sq + 1e-6f);
        for (int d = 0; d < dk; ++d) {
            dst[d] = k_to_bf16(k_to_f32(src[d]) * inv);
        }
    }
};

// --- 13. GDP gate + grouped RMSNorm (single token) ---
struct D2GateNormKernel {
    const bf16* sp;
    const bf16* zp;
    const bf16* wp;
    bf16* op;
    int groups;
    int group_dim;
    float eps;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        const int g = static_cast<int>(it.get_global_id(0));
        if (g >= groups) return;
        const size_t base = static_cast<size_t>(g) * static_cast<size_t>(group_dim);
        const size_t w_base = base;
        float sum_sq = 0.0f;
        for (int i = 0; i < group_dim; ++i) {
            const float o = k_to_f32(sp[base + i]);
            const float zv = k_to_f32(zp[base + i]);
            const float silu = zv / (1.0f + sycl::exp(-zv));
            const float xf = o * silu;
            sum_sq += xf * xf;
        }
        const float inv = sycl::rsqrt(sum_sq / static_cast<float>(group_dim) + eps);
        for (int i = 0; i < group_dim; ++i) {
            const float o = k_to_f32(sp[base + i]);
            const float zv = k_to_f32(zp[base + i]);
            const float silu = zv / (1.0f + sycl::exp(-zv));
            const float xf = o * silu;
            op[base + i] = k_to_bf16(xf * inv * k_to_f32(wp[w_base + i]));
        }
    }
};

// --- 14. KV cache write at position ctrl->step (vec8) ---
struct D2KvWriteKernel {
    const bf16* k_src;
    const bf16* v_src;
    bf16* k_cache;
    bf16* v_cache;
    const aurex::GraphControl* ctrl;
    int nkv;
    int head_dim;
    int max_seq_len;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        const int idx = static_cast<int>(it.get_global_id(0));
        const int hd_vec = head_dim >> 3;
        const int total = 2 * nkv * hd_vec;
        if (idx >= total) return;
        const int pos = ctrl->step;
        const bool is_v = idx >= nkv * hd_vec;
        const int h = is_v ? (idx - nkv * hd_vec) / hd_vec : idx / hd_vec;
        const int d8 = is_v ? (idx - nkv * hd_vec) % hd_vec : idx % hd_vec;
        const bf16* src = is_v ? (v_src + static_cast<size_t>(h) * head_dim)
                               : (k_src + static_cast<size_t>(h) * head_dim);
        bf16* cache = is_v ? v_cache : k_cache;
        auto* dst = reinterpret_cast<sycl::vec<bf16, 8>*>(
            cache + (static_cast<size_t>(h) * static_cast<size_t>(max_seq_len) +
                     static_cast<size_t>(pos)) * static_cast<size_t>(head_dim));
        const auto* s = reinterpret_cast<const sycl::vec<bf16, 8>*>(src);
        dst[d8] = s[d8];
    }
};

}  // namespace

void append_dory2_embed_l0(aurex::Context& actx, ze_command_list_handle_t cl,
                           const bf16* table, const int32_t* token_id, bf16* out,
                           int hidden) {
    if (false) {
        actx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(256), sycl::range<1>(256)),
            D2EmbedKernel{nullptr, nullptr, nullptr, 0});
    }
    ze_kernel_handle_t zk =
        get_or_load_d2_kernel<D2EmbedKernel>(actx, "dory2_embed", 4);
    set_arg(zk, 0, table);
    set_arg(zk, 1, token_id);
    set_arg(zk, 2, out);
    set_arg(zk, 3, hidden);
    const int n = hidden >> 3;
    launch_1d(cl, zk, 256, groups_for(n, 256));
}

void append_dory2_film_l0(aurex::Context& actx, ze_command_list_handle_t cl,
                          const bf16* x, const bf16* gamma, const bf16* beta, bf16* out,
                          int dim) {
    if (false) {
        actx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(256), sycl::range<1>(256)),
            D2FilmKernel{nullptr, nullptr, nullptr, nullptr, 0});
    }
    ze_kernel_handle_t zk = get_or_load_d2_kernel<D2FilmKernel>(actx, "dory2_film", 5);
    set_arg(zk, 0, x);
    set_arg(zk, 1, gamma);
    set_arg(zk, 2, beta);
    set_arg(zk, 3, out);
    set_arg(zk, 4, dim);
    launch_1d(cl, zk, 256, groups_for(dim, 256));
}

void append_dory2_entry_mix_l0(aurex::Context& actx, ze_command_list_handle_t cl,
                               const bf16* normed, const bf16* input_h, const bf16* gamma,
                               const bf16* beta, const bf16* mix, bf16* out, int dim,
                               bool has_mix) {
    if (false) {
        actx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(256), sycl::range<1>(256)),
            D2EntryMixKernel{nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0});
    }
    ze_kernel_handle_t zk =
        get_or_load_d2_kernel<D2EntryMixKernel>(actx, "dory2_entry_mix", 8);
    set_arg(zk, 0, normed);
    set_arg(zk, 1, input_h);
    set_arg(zk, 2, gamma);
    set_arg(zk, 3, beta);
    set_arg(zk, 4, mix);
    set_arg(zk, 5, out);
    set_arg(zk, 6, dim);
    const int hm = has_mix ? 1 : 0;
    set_arg(zk, 7, hm);
    launch_1d(cl, zk, 256, groups_for(dim, 256));
}

void append_dory2_mul_vec_l0(aurex::Context& actx, ze_command_list_handle_t cl,
                             const bf16* x, const bf16* vec, bf16* out, int dim) {
    if (false) {
        actx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(256), sycl::range<1>(256)),
            D2MulVecKernel{nullptr, nullptr, nullptr, 0});
    }
    ze_kernel_handle_t zk = get_or_load_d2_kernel<D2MulVecKernel>(actx, "dory2_mul_vec", 4);
    set_arg(zk, 0, x);
    set_arg(zk, 1, vec);
    set_arg(zk, 2, out);
    set_arg(zk, 3, dim);
    launch_1d(cl, zk, 256, groups_for(dim, 256));
}

void append_dory2_add_l0(aurex::Context& actx, ze_command_list_handle_t cl,
                         const bf16* a, const bf16* b, bf16* out, int n) {
    if (false) {
        actx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(256), sycl::range<1>(256)),
            D2AddKernel{nullptr, nullptr, nullptr, 0});
    }
    ze_kernel_handle_t zk = get_or_load_d2_kernel<D2AddKernel>(actx, "dory2_add", 4);
    set_arg(zk, 0, a);
    set_arg(zk, 1, b);
    set_arg(zk, 2, out);
    set_arg(zk, 3, n);
    launch_1d(cl, zk, 256, groups_for(n, 256));
}

void append_dory2_copy_l0(aurex::Context& actx, ze_command_list_handle_t cl,
                          const bf16* src, bf16* dst, int n) {
    if (false) {
        actx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(256), sycl::range<1>(256)),
            D2CopyKernel{nullptr, nullptr, 0});
    }
    ze_kernel_handle_t zk = get_or_load_d2_kernel<D2CopyKernel>(actx, "dory2_copy", 3);
    set_arg(zk, 0, src);
    set_arg(zk, 1, dst);
    set_arg(zk, 2, n);
    const int nvec = n >> 3;
    launch_1d(cl, zk, 256, groups_for(nvec, 256));
}

void append_dory2_state_beta_bias_l0(aurex::Context& actx, ze_command_list_handle_t cl,
                                     const bf16* proj, const bf16* bias,
                                     const float* alpha_f32, bf16* beta_out, int dim) {
    if (false) {
        actx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(256), sycl::range<1>(256)),
            D2StateBetaBiasKernel{nullptr, nullptr, nullptr, nullptr, 0});
    }
    ze_kernel_handle_t zk =
        get_or_load_d2_kernel<D2StateBetaBiasKernel>(actx, "dory2_state_beta_bias", 5);
    set_arg(zk, 0, proj);
    set_arg(zk, 1, bias);
    set_arg(zk, 2, alpha_f32);
    set_arg(zk, 3, beta_out);
    set_arg(zk, 4, dim);
    launch_1d(cl, zk, 256, groups_for(dim, 256));
}

void append_dory2_state_update_l0(aurex::Context& actx, ze_command_list_handle_t cl,
                                  bf16* state, const bf16* h, const bf16* beta,
                                  const bf16* exit_gate, int dim) {
    if (false) {
        actx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(256), sycl::range<1>(256)),
            D2StateUpdateKernel{nullptr, nullptr, nullptr, nullptr, 0});
    }
    ze_kernel_handle_t zk =
        get_or_load_d2_kernel<D2StateUpdateKernel>(actx, "dory2_state_update", 5);
    set_arg(zk, 0, state);
    set_arg(zk, 1, h);
    set_arg(zk, 2, beta);
    set_arg(zk, 3, exit_gate);
    set_arg(zk, 4, dim);
    launch_1d(cl, zk, 256, groups_for(dim, 256));
}

void append_dory2_gate_residual_l0(aurex::Context& actx, ze_command_list_handle_t cl,
                                   bf16* h, const bf16* u, const bf16* gate, int dim) {
    if (false) {
        actx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(256), sycl::range<1>(256)),
            D2GateResidualKernel{nullptr, nullptr, nullptr, 0});
    }
    ze_kernel_handle_t zk =
        get_or_load_d2_kernel<D2GateResidualKernel>(actx, "dory2_gate_residual", 4);
    set_arg(zk, 0, h);
    set_arg(zk, 1, u);
    set_arg(zk, 2, gate);
    set_arg(zk, 3, dim);
    launch_1d(cl, zk, 256, groups_for(dim, 256));
}

void append_dory2_relu2_l0(aurex::Context& actx, ze_command_list_handle_t cl,
                           const bf16* x, bf16* out, int n) {
    if (false) {
        actx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(256), sycl::range<1>(256)),
            D2Relu2Kernel{nullptr, nullptr, 0});
    }
    ze_kernel_handle_t zk = get_or_load_d2_kernel<D2Relu2Kernel>(actx, "dory2_relu2", 3);
    set_arg(zk, 0, x);
    set_arg(zk, 1, out);
    set_arg(zk, 2, n);
    launch_1d(cl, zk, 256, groups_for(n, 256));
}

void append_dory2_gdp_conv1d_silu_l0(aurex::Context& actx, ze_command_list_handle_t cl,
                                     const bf16* v, const bf16* k, const bf16* q,
                                     const bf16* conv_w, bf16* conv_state, bf16* conv_out,
                                     int vdim, int kdim, int qdim, int kernel) {
    if (false) {
        actx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(256), sycl::range<1>(256)),
            D2Conv1dSiluKernel{nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, 0, 0});
    }
    ze_kernel_handle_t zk =
        get_or_load_d2_kernel<D2Conv1dSiluKernel>(actx, "dory2_gdp_conv1d_silu", 10);
    const int conv_dim = vdim + kdim + qdim;
    set_arg(zk, 0, v);
    set_arg(zk, 1, k);
    set_arg(zk, 2, q);
    set_arg(zk, 3, conv_w);
    set_arg(zk, 4, conv_state);
    set_arg(zk, 5, conv_out);
    set_arg(zk, 6, vdim);
    set_arg(zk, 7, kdim);
    set_arg(zk, 8, qdim);
    set_arg(zk, 9, kernel);
    launch_1d(cl, zk, 256, groups_for(conv_dim, 256));
}

void append_dory2_gdp_norm_qk_l0(aurex::Context& actx, ze_command_list_handle_t cl,
                                 const bf16* conv_out, bf16* qkn, int m, int vdim,
                                 int kdim, int qdim, int hk, int dk) {
    (void)qdim;
    if (false) {
        actx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(32), sycl::range<1>(32)),
            D2NormQkKernel{nullptr, nullptr, 0, 0, 0, 0, 0});
    }
    ze_kernel_handle_t zk =
        get_or_load_d2_kernel<D2NormQkKernel>(actx, "dory2_gdp_norm_qk", 7);
    set_arg(zk, 0, conv_out);
    set_arg(zk, 1, qkn);
    set_arg(zk, 2, m);
    set_arg(zk, 3, vdim);
    set_arg(zk, 4, kdim);
    set_arg(zk, 5, hk);
    set_arg(zk, 6, dk);
    const int total_vecs = m * hk + hk;
    launch_1d(cl, zk, 32, groups_for(total_vecs, 32));
}

void append_dory2_gdp_scan_l0(aurex::Context& actx, ze_command_list_handle_t cl,
                              const bf16* qkn, const bf16* conv_out, const bf16* a_out,
                              const bf16* b_out, const bf16* a_log, const bf16* dt_bias,
                              float* state_f32, bf16* out, int tokens) {
    using KernelT = dory2_detail::Dory2GdpScanSubgroupKernel<3, 96, 8, 64, 32>;
    if (false) {
        actx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(16), sycl::range<1>(16)),
            KernelT{nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 1});
    }
    ze_kernel_handle_t zk =
        get_or_load_d2_kernel<KernelT>(actx, "dory2_gdp_scan_subgroup", 9);
    set_arg(zk, 0, qkn);
    set_arg(zk, 1, conv_out);
    set_arg(zk, 2, a_out);
    set_arg(zk, 3, b_out);
    set_arg(zk, 4, a_log);
    set_arg(zk, 5, dt_bias);
    set_arg(zk, 6, state_f32);
    set_arg(zk, 7, out);
    set_arg(zk, 8, tokens);
    const uint32_t groups = 96u * 32u;
    d2l0_check(zeKernelSetGroupSize(zk, 16, 1, 1), "zeKernelSetGroupSize");
    ze_group_count_t d{groups, 1, 1};
    d2l0_check(zeCommandListAppendLaunchKernel(cl, zk, &d, nullptr, 0, nullptr),
               "zeCommandListAppendLaunchKernel");
}

void append_dory2_gdp_gate_norm_l0(aurex::Context& actx, ze_command_list_handle_t cl,
                                   const bf16* scan_out, const bf16* z, const bf16* norm_w,
                                   bf16* out, int groups, int group_dim, float eps) {
    if (false) {
        actx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(32), sycl::range<1>(32)),
            D2GateNormKernel{nullptr, nullptr, nullptr, nullptr, 0, 0, 0.0f});
    }
    ze_kernel_handle_t zk =
        get_or_load_d2_kernel<D2GateNormKernel>(actx, "dory2_gdp_gate_norm", 7);
    set_arg(zk, 0, scan_out);
    set_arg(zk, 1, z);
    set_arg(zk, 2, norm_w);
    set_arg(zk, 3, out);
    set_arg(zk, 4, groups);
    set_arg(zk, 5, group_dim);
    set_arg(zk, 6, eps);
    launch_1d(cl, zk, 32, groups_for(groups, 32));
}

void append_dory2_kv_write_l0(aurex::Context& actx, ze_command_list_handle_t cl,
                              const bf16* k_src, const bf16* v_src, bf16* k_cache,
                              bf16* v_cache, const aurex::GraphControl* d_ctrl, int nkv,
                              int head_dim, int max_seq_len) {
    if (false) {
        actx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(256), sycl::range<1>(256)),
            D2KvWriteKernel{nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, 0});
    }
    ze_kernel_handle_t zk =
        get_or_load_d2_kernel<D2KvWriteKernel>(actx, "dory2_kv_write", 8);
    set_arg(zk, 0, k_src);
    set_arg(zk, 1, v_src);
    set_arg(zk, 2, k_cache);
    set_arg(zk, 3, v_cache);
    set_arg(zk, 4, d_ctrl);
    set_arg(zk, 5, nkv);
    set_arg(zk, 6, head_dim);
    set_arg(zk, 7, max_seq_len);
    const int n = 2 * nkv * (head_dim >> 3);
    launch_1d(cl, zk, 256, groups_for(n, 256));
}

}  // namespace ops
