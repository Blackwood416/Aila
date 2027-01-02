#include "MuseGlimmerBnb4L0Ops.hpp"
#include "base/EnvUtils.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace ops {

namespace {

inline void l0_check(ze_result_t r, const char* what) {
    if (r != ZE_RESULT_SUCCESS) {
        std::ostringstream oss;
        oss << "MuseGlimmerL0Ops: " << what << " failed (ze_result=0x" << std::hex << r << ")";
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
        throw std::runtime_error(std::string("MuseGlimmerL0Ops: failed to extract ze_kernel for ") + name);
    }
    ze_kernel_properties_t props{ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES};
    l0_check(zeKernelGetProperties(zk, &props), "zeKernelGetProperties");
    if (aila::env::read_flag("AILA_L0_PROPS", false) ||
        props.spillMemSize != 0 || props.privateMemSize != 0) {
        std::fprintf(stderr, "[L0 %s] args=%u spill=%u priv=%u%s\n",
                     name, props.numKernelArgs, props.spillMemSize, props.privateMemSize,
                     (props.spillMemSize != 0 || props.privateMemSize != 0) ? " [WARN: SPILL/PRIV]" : "");
    }
    if (props.numKernelArgs != expected_args) {
        std::ostringstream oss;
        oss << "MuseGlimmerL0Ops: kernel ABI mismatch for " << name
            << ": got " << props.numKernelArgs << " args, expected " << expected_args;
        throw std::runtime_error(oss.str());
    }
    auto entry = std::make_unique<CachedL0Kernel>(CachedL0Kernel{std::move(bundle), std::move(sk), zk});
    auto* raw = entry.get();
    s_cache.emplace(std::move(key), std::move(entry));
    return raw->zk;
}

// --- 1. Embedding lookup (1 row, dynamic token id) ---
struct MuseEmbedLookupL0Kernel {
    const bf16* embed_table;
    const int32_t* d_token_id;
    bf16* out;
    int vocab_size;
    int H;

    void operator()(sycl::nd_item<1> item) const {
        const int lid = static_cast<int>(item.get_global_linear_id());
        const int stride = static_cast<int>(item.get_global_range(0));
        int id = *d_token_id;
        if (id < 0) id = 0;
        if (id >= vocab_size) id = vocab_size - 1;
        const bf16* row = embed_table + static_cast<size_t>(id) * static_cast<size_t>(H);
        const bool vec8 = ((H & 7) == 0) &&
            ((reinterpret_cast<std::uintptr_t>(row) & 15u) == 0) &&
            ((reinterpret_cast<std::uintptr_t>(out) & 15u) == 0);
        if (vec8) {
            using vec8_t = sycl::vec<bf16, 8>;
            const int n8 = H >> 3;
            const auto* r8 = reinterpret_cast<const vec8_t*>(row);
            auto* o8 = reinterpret_cast<vec8_t*>(out);
            for (int i = lid; i < n8; i += stride) {
                o8[i] = r8[i];
            }
        } else {
            for (int i = lid; i < H; i += stride) {
                out[i] = row[i];
            }
        }
    }
};

// --- 2. Single-row RMSNorm BF16 (weighted or unweighted, WG=256, SG16 reduce) ---
struct MuseRmsNormL0Kernel {
    const bf16* x;
    const bf16* w;  // nullable for unweighted RMSNorm
    bf16* out;
    int H;
    float eps;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> item) const {
        auto grp = item.get_group();
        auto sg = item.get_sub_group();
        auto smem = sycl::ext::oneapi::group_local_memory_for_overwrite<float[16]>(grp);
        const int lid = static_cast<int>(item.get_local_id(0));
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int sg_lane = static_cast<int>(sg.get_local_linear_id());

        float sum_sq = 0.0f;
        const bool vec8 = ((H & 7) == 0) &&
            ((reinterpret_cast<std::uintptr_t>(x) & 15u) == 0) &&
            ((reinterpret_cast<std::uintptr_t>(out) & 15u) == 0) &&
            (!w || ((reinterpret_cast<std::uintptr_t>(w) & 15u) == 0));

        if (vec8) {
            using vec8_t = sycl::vec<bf16, 8>;
            const int n8 = H >> 3;
            const auto* x8 = reinterpret_cast<const vec8_t*>(x);
            const auto* w8 = w ? reinterpret_cast<const vec8_t*>(w) : nullptr;
            auto* o8 = reinterpret_cast<vec8_t*>(out);
            if (n8 <= 1024) {
                constexpr int kMaxV = 4;
                vec8_t xv_reg[kMaxV];
                #pragma unroll
                for (int t = 0; t < kMaxV; ++t) {
                    const int i = lid + t * 256;
                    if (i < n8) {
                        xv_reg[t] = x8[i];
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            const float f = static_cast<float>(xv_reg[t][k]);
                            sum_sq = sycl::fma(f, f, sum_sq);
                        }
                    }
                }
                sum_sq = sycl::reduce_over_group(sg, sum_sq, sycl::plus<float>());
                if (sg_lane == 0) (*smem)[sg_id] = sum_sq;
                item.barrier(sycl::access::fence_space::local_space);
                if (sg_id == 0) {
                    const float total = sycl::reduce_over_group(sg, (*smem)[sg_lane], sycl::plus<float>());
                    if (sg_lane == 0) (*smem)[0] = sycl::rsqrt(total / static_cast<float>(H) + eps);
                }
                item.barrier(sycl::access::fence_space::local_space);
                const float inv_rms = (*smem)[0];
                #pragma unroll
                for (int t = 0; t < kMaxV; ++t) {
                    const int i = lid + t * 256;
                    if (i < n8) {
                        vec8_t ov;
                        if (w8) {
                            const vec8_t wv = w8[i];
                            #pragma unroll
                            for (int k = 0; k < 8; ++k) {
                                ov[k] = bf16(static_cast<float>(xv_reg[t][k]) * inv_rms * static_cast<float>(wv[k]));
                            }
                        } else {
                            #pragma unroll
                            for (int k = 0; k < 8; ++k) {
                                ov[k] = bf16(static_cast<float>(xv_reg[t][k]) * inv_rms);
                            }
                        }
                        o8[i] = ov;
                    }
                }
                return;
            }
            for (int i = lid; i < n8; i += 256) {
                const vec8_t v = x8[i];
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const float f = static_cast<float>(v[k]);
                    sum_sq = sycl::fma(f, f, sum_sq);
                }
            }
        } else {
            for (int i = lid; i < H; i += 256) {
                const float f = static_cast<float>(x[i]);
                sum_sq = sycl::fma(f, f, sum_sq);
            }
        }

        sum_sq = sycl::reduce_over_group(sg, sum_sq, sycl::plus<float>());
        if (sg_lane == 0) (*smem)[sg_id] = sum_sq;
        item.barrier(sycl::access::fence_space::local_space);
        float total = 0.0f;
        if (sg_id == 0) {
            total = sycl::reduce_over_group(sg, (*smem)[sg_lane], sycl::plus<float>());
            if (sg_lane == 0) (*smem)[0] = sycl::rsqrt(total / static_cast<float>(H) + eps);
        }
        item.barrier(sycl::access::fence_space::local_space);
        const float inv_rms = (*smem)[0];

        if (vec8) {
            using vec8_t = sycl::vec<bf16, 8>;
            const int n8 = H >> 3;
            const auto* x8 = reinterpret_cast<const vec8_t*>(x);
            const auto* w8 = w ? reinterpret_cast<const vec8_t*>(w) : nullptr;
            auto* o8 = reinterpret_cast<vec8_t*>(out);
            for (int i = lid; i < n8; i += 256) {
                const vec8_t xv = x8[i];
                vec8_t ov;
                if (w8) {
                    const vec8_t wv = w8[i];
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        ov[k] = bf16(static_cast<float>(xv[k]) * inv_rms * static_cast<float>(wv[k]));
                    }
                } else {
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        ov[k] = bf16(static_cast<float>(xv[k]) * inv_rms);
                    }
                }
                o8[i] = ov;
            }
        } else {
            for (int i = lid; i < H; i += 256) {
                float val = static_cast<float>(x[i]) * inv_rms;
                if (w) val *= static_cast<float>(w[i]);
                out[i] = bf16(val);
            }
        }
    }
};

// --- 3. Fused post-norm residual: hidden = bf16(hidden + bf16(rms_norm(sublayer, w, eps))) ---
// Double BF16 rounding matches eager rms_norm -> norm_scratch -> residual_add bit-for-bit.
struct MusePostNormResidualL0Kernel {
    bf16* hidden;
    const bf16* sublayer;
    const bf16* w;
    int H;
    float eps;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> item) const {
        auto grp = item.get_group();
        auto sg = item.get_sub_group();
        auto smem = sycl::ext::oneapi::group_local_memory_for_overwrite<float[16]>(grp);
        const int lid = static_cast<int>(item.get_local_id(0));
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int sg_lane = static_cast<int>(sg.get_local_linear_id());

        float sum_sq = 0.0f;
        const bool vec8 = ((H & 7) == 0) &&
            ((reinterpret_cast<std::uintptr_t>(hidden) & 15u) == 0) &&
            ((reinterpret_cast<std::uintptr_t>(sublayer) & 15u) == 0) &&
            ((reinterpret_cast<std::uintptr_t>(w) & 15u) == 0);

        if (vec8) {
            using vec8_t = sycl::vec<bf16, 8>;
            const int n8 = H >> 3;
            auto* h8 = reinterpret_cast<vec8_t*>(hidden);
            const auto* s8 = reinterpret_cast<const vec8_t*>(sublayer);
            const auto* w8 = reinterpret_cast<const vec8_t*>(w);
            if (n8 <= 1024) {
                constexpr int kMaxV = 4;
                vec8_t sv_reg[kMaxV];
                #pragma unroll
                for (int t = 0; t < kMaxV; ++t) {
                    const int i = lid + t * 256;
                    if (i < n8) {
                        sv_reg[t] = s8[i];
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            const float f = static_cast<float>(sv_reg[t][k]);
                            sum_sq = sycl::fma(f, f, sum_sq);
                        }
                    }
                }
                sum_sq = sycl::reduce_over_group(sg, sum_sq, sycl::plus<float>());
                if (sg_lane == 0) (*smem)[sg_id] = sum_sq;
                item.barrier(sycl::access::fence_space::local_space);
                if (sg_id == 0) {
                    const float total = sycl::reduce_over_group(sg, (*smem)[sg_lane], sycl::plus<float>());
                    if (sg_lane == 0) (*smem)[0] = sycl::rsqrt(total / static_cast<float>(H) + eps);
                }
                item.barrier(sycl::access::fence_space::local_space);
                const float inv_rms = (*smem)[0];
                #pragma unroll
                for (int t = 0; t < kMaxV; ++t) {
                    const int i = lid + t * 256;
                    if (i < n8) {
                        const vec8_t hv = h8[i];
                        const vec8_t wv = w8[i];
                        vec8_t outv;
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            const bf16 normed = bf16(static_cast<float>(sv_reg[t][k]) * inv_rms * static_cast<float>(wv[k]));
                            outv[k] = bf16(static_cast<float>(hv[k]) + static_cast<float>(normed));
                        }
                        h8[i] = outv;
                    }
                }
                return;
            }
            for (int i = lid; i < n8; i += 256) {
                const vec8_t v = s8[i];
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const float f = static_cast<float>(v[k]);
                    sum_sq = sycl::fma(f, f, sum_sq);
                }
            }
        } else {
            for (int i = lid; i < H; i += 256) {
                const float f = static_cast<float>(sublayer[i]);
                sum_sq = sycl::fma(f, f, sum_sq);
            }
        }

        sum_sq = sycl::reduce_over_group(sg, sum_sq, sycl::plus<float>());
        if (sg_lane == 0) (*smem)[sg_id] = sum_sq;
        item.barrier(sycl::access::fence_space::local_space);
        if (sg_id == 0) {
            const float total = sycl::reduce_over_group(sg, (*smem)[sg_lane], sycl::plus<float>());
            if (sg_lane == 0) (*smem)[0] = sycl::rsqrt(total / static_cast<float>(H) + eps);
        }
        item.barrier(sycl::access::fence_space::local_space);
        const float inv_rms = (*smem)[0];

        if (vec8) {
            using vec8_t = sycl::vec<bf16, 8>;
            const int n8 = H >> 3;
            auto* h8 = reinterpret_cast<vec8_t*>(hidden);
            const auto* s8 = reinterpret_cast<const vec8_t*>(sublayer);
            const auto* w8 = reinterpret_cast<const vec8_t*>(w);
            for (int i = lid; i < n8; i += 256) {
                const vec8_t hv = h8[i];
                const vec8_t sv = s8[i];
                const vec8_t wv = w8[i];
                vec8_t outv;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const bf16 normed = bf16(static_cast<float>(sv[k]) * inv_rms * static_cast<float>(wv[k]));
                    outv[k] = bf16(static_cast<float>(hv[k]) + static_cast<float>(normed));
                }
                h8[i] = outv;
            }
        } else {
            for (int i = lid; i < H; i += 256) {
                const bf16 normed = bf16(static_cast<float>(sublayer[i]) * inv_rms * static_cast<float>(w[i]));
                hidden[i] = bf16(static_cast<float>(hidden[i]) + static_cast<float>(normed));
            }
        }
    }
};

// --- 3b. Fused post-norm residual + next RMSNorm (saves 104 launches + 104 barriers/token) ---
struct MusePostNormResidualAndRmsNormL0Kernel {
    bf16* hidden;
    const bf16* sublayer;
    const bf16* post_w;
    const bf16* next_w;
    bf16* norm_out;
    int H;
    float post_eps;
    float next_eps;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> item) const {
        auto grp = item.get_group();
        auto sg = item.get_sub_group();
        auto smem = sycl::ext::oneapi::group_local_memory_for_overwrite<float[16]>(grp);
        const int lid = static_cast<int>(item.get_local_id(0));
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int sg_lane = static_cast<int>(sg.get_local_linear_id());

        const bool vec8 = ((H & 7) == 0) &&
            ((reinterpret_cast<std::uintptr_t>(hidden) & 15u) == 0) &&
            ((reinterpret_cast<std::uintptr_t>(sublayer) & 15u) == 0) &&
            ((reinterpret_cast<std::uintptr_t>(post_w) & 15u) == 0) &&
            ((reinterpret_cast<std::uintptr_t>(next_w) & 15u) == 0) &&
            ((reinterpret_cast<std::uintptr_t>(norm_out) & 15u) == 0);

        auto wg_rsqrt = [&](float sum_sq, float eps) -> float {
            sum_sq = sycl::reduce_over_group(sg, sum_sq, sycl::plus<float>());
            if (sg_lane == 0) (*smem)[sg_id] = sum_sq;
            item.barrier(sycl::access::fence_space::local_space);
            if (sg_id == 0) {
                const float total = sycl::reduce_over_group(sg, (*smem)[sg_lane], sycl::plus<float>());
                if (sg_lane == 0) (*smem)[0] = sycl::rsqrt(total / static_cast<float>(H) + eps);
            }
            item.barrier(sycl::access::fence_space::local_space);
            return (*smem)[0];
        };

        if (vec8) {
            using vec8_t = sycl::vec<bf16, 8>;
            const int n8 = H >> 3;
            auto* h8 = reinterpret_cast<vec8_t*>(hidden);
            const auto* s8 = reinterpret_cast<const vec8_t*>(sublayer);
            const auto* pw8 = reinterpret_cast<const vec8_t*>(post_w);
            const auto* nw8 = reinterpret_cast<const vec8_t*>(next_w);
            auto* o8 = reinterpret_cast<vec8_t*>(norm_out);

            if (n8 <= 1024) {
                constexpr int kMaxV = 4;
                vec8_t sv_reg[kMaxV];
                float sum_s = 0.0f;
                #pragma unroll
                for (int t = 0; t < kMaxV; ++t) {
                    const int i = lid + t * 256;
                    if (i < n8) {
                        sv_reg[t] = s8[i];
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            const float f = static_cast<float>(sv_reg[t][k]);
                            sum_s = sycl::fma(f, f, sum_s);
                        }
                    }
                }
                const float inv_post = wg_rsqrt(sum_s, post_eps);

                vec8_t hv_reg[kMaxV];
                float sum_h = 0.0f;
                #pragma unroll
                for (int t = 0; t < kMaxV; ++t) {
                    const int i = lid + t * 256;
                    if (i < n8) {
                        const vec8_t hv = h8[i];
                        const vec8_t pwv = pw8[i];
                        vec8_t outv;
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            const bf16 normed = bf16(static_cast<float>(sv_reg[t][k]) * inv_post * static_cast<float>(pwv[k]));
                            const bf16 hnew = bf16(static_cast<float>(hv[k]) + static_cast<float>(normed));
                            outv[k] = hnew;
                            const float f = static_cast<float>(hnew);
                            sum_h = sycl::fma(f, f, sum_h);
                        }
                        h8[i] = outv;
                        hv_reg[t] = outv;
                    }
                }
                const float inv_next = wg_rsqrt(sum_h, next_eps);

                #pragma unroll
                for (int t = 0; t < kMaxV; ++t) {
                    const int i = lid + t * 256;
                    if (i < n8) {
                        const vec8_t nwv = nw8[i];
                        vec8_t ov;
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            ov[k] = bf16(static_cast<float>(hv_reg[t][k]) * inv_next * static_cast<float>(nwv[k]));
                        }
                        o8[i] = ov;
                    }
                }
                return;
            }

            float sum_s = 0.0f;
            for (int i = lid; i < n8; i += 256) {
                const vec8_t sv = s8[i];
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const float f = static_cast<float>(sv[k]);
                    sum_s = sycl::fma(f, f, sum_s);
                }
            }
            const float inv_post = wg_rsqrt(sum_s, post_eps);

            float sum_h = 0.0f;
            for (int i = lid; i < n8; i += 256) {
                const vec8_t hv = h8[i];
                const vec8_t sv = s8[i];
                const vec8_t pwv = pw8[i];
                vec8_t outv;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const bf16 normed = bf16(static_cast<float>(sv[k]) * inv_post * static_cast<float>(pwv[k]));
                    const bf16 hnew = bf16(static_cast<float>(hv[k]) + static_cast<float>(normed));
                    outv[k] = hnew;
                    const float f = static_cast<float>(hnew);
                    sum_h = sycl::fma(f, f, sum_h);
                }
                h8[i] = outv;
            }
            const float inv_next = wg_rsqrt(sum_h, next_eps);

            for (int i = lid; i < n8; i += 256) {
                const vec8_t hv = h8[i];
                const vec8_t nwv = nw8[i];
                vec8_t ov;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    ov[k] = bf16(static_cast<float>(hv[k]) * inv_next * static_cast<float>(nwv[k]));
                }
                o8[i] = ov;
            }
        } else {
            float sum_s = 0.0f;
            for (int i = lid; i < H; i += 256) {
                const float f = static_cast<float>(sublayer[i]);
                sum_s = sycl::fma(f, f, sum_s);
            }
            const float inv_post = wg_rsqrt(sum_s, post_eps);

            float sum_h = 0.0f;
            for (int i = lid; i < H; i += 256) {
                const bf16 normed = bf16(static_cast<float>(sublayer[i]) * inv_post * static_cast<float>(post_w[i]));
                const bf16 hnew = bf16(static_cast<float>(hidden[i]) + static_cast<float>(normed));
                hidden[i] = hnew;
                const float f = static_cast<float>(hnew);
                sum_h = sycl::fma(f, f, sum_h);
            }
            const float inv_next = wg_rsqrt(sum_h, next_eps);

            for (int i = lid; i < H; i += 256) {
                norm_out[i] = bf16(static_cast<float>(hidden[i]) * inv_next * static_cast<float>(next_w[i]));
            }
        }
    }
};

// --- 4a. Fast D=128 dynamic QK-norm + RoPE (optional) + KV write ---
struct MuseDecodePrepareQkvD128CtrlKernel {
    bf16* q;
    bf16* k;
    const bf16* v;
    const bf16* q_norm;
    const bf16* k_norm;
    bf16* k_cache;
    bf16* v_cache;
    const aurex::GraphControl* d_ctrl;
    int ring_rows;
    int is_ring;
    float eps;
    float theta;
    int num_heads_q;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> item) const {
        using vec4 = sycl::vec<bf16, 4>;
        constexpr int kD = 128;
        constexpr int kHalf = 64;
        const int gid = static_cast<int>(item.get_group(0));
        const bool is_kv_group = (gid >= num_heads_q);
        const int head = is_kv_group ? (gid - num_heads_q) : gid;
        const int lid = static_cast<int>(item.get_local_id(0));
        const auto sg = item.get_sub_group();
        const int pos = d_ctrl->step;
        const int slot = is_ring
            ? (((ring_rows & (ring_rows - 1)) == 0) ? (pos & (ring_rows - 1)) : (pos % ring_rows))
            : pos;
        const float pos_val = static_cast<float>(pos);
        const bool do_rope = (theta > 0.0f);
        const float log2_theta_over_64 = do_rope ? (sycl::log2(theta) * 0.015625f) : 0.0f;

        if (!is_kv_group) {
            const int q_base = head * kD;
            vec4 q0 = reinterpret_cast<const vec4*>(q + q_base)[lid];
            vec4 q1 = reinterpret_cast<const vec4*>(q + q_base + kHalf)[lid];
            float sum_sq = 0.0f;
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                const float x0 = static_cast<float>(q0[kk]);
                const float x1 = static_cast<float>(q1[kk]);
                sum_sq = sycl::fma(x0, x0, sum_sq);
                sum_sq = sycl::fma(x1, x1, sum_sq);
            }
            const float q_sum = sycl::reduce_over_group(sg, sum_sq, sycl::plus<float>());
            const float q_inv_rms = sycl::rsqrt(q_sum / static_cast<float>(kD) + eps);
            const vec4 qn0 = reinterpret_cast<const vec4*>(q_norm)[lid];
            const vec4 qn1 = reinterpret_cast<const vec4*>(q_norm + kHalf)[lid];
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                q0[kk] = bf16(static_cast<float>(q0[kk]) * q_inv_rms * static_cast<float>(qn0[kk]));
                q1[kk] = bf16(static_cast<float>(q1[kk]) * q_inv_rms * static_cast<float>(qn1[kk]));
            }
            if (do_rope) {
                #pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    const int d = lid * 4 + kk;
                    const float freq = sycl::native::exp2(-static_cast<float>(d) * log2_theta_over_64);
                    const float angle = pos_val * freq;
                    const float c = sycl::native::cos(angle);
                    const float s = sycl::native::sin(angle);
                    const float v0 = static_cast<float>(q0[kk]);
                    const float v1 = static_cast<float>(q1[kk]);
                    q0[kk] = bf16(v0 * c - v1 * s);
                    q1[kk] = bf16(v1 * c + v0 * s);
                }
            }
            reinterpret_cast<vec4*>(q + q_base)[lid] = q0;
            reinterpret_cast<vec4*>(q + q_base + kHalf)[lid] = q1;
            return;
        }

        const int kv_base = head * kD;
        vec4 k0 = reinterpret_cast<const vec4*>(k + kv_base)[lid];
        vec4 k1 = reinterpret_cast<const vec4*>(k + kv_base + kHalf)[lid];
        float sum_sq = 0.0f;
        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            const float x0 = static_cast<float>(k0[kk]);
            const float x1 = static_cast<float>(k1[kk]);
            sum_sq = sycl::fma(x0, x0, sum_sq);
            sum_sq = sycl::fma(x1, x1, sum_sq);
        }
        const float k_sum = sycl::reduce_over_group(sg, sum_sq, sycl::plus<float>());
        const float k_inv_rms = sycl::rsqrt(k_sum / static_cast<float>(kD) + eps);
        const vec4 kn0 = reinterpret_cast<const vec4*>(k_norm)[lid];
        const vec4 kn1 = reinterpret_cast<const vec4*>(k_norm + kHalf)[lid];
        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            k0[kk] = bf16(static_cast<float>(k0[kk]) * k_inv_rms * static_cast<float>(kn0[kk]));
            k1[kk] = bf16(static_cast<float>(k1[kk]) * k_inv_rms * static_cast<float>(kn1[kk]));
        }
        if (do_rope) {
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                const int d = lid * 4 + kk;
                const float freq = sycl::native::exp2(-static_cast<float>(d) * log2_theta_over_64);
                const float angle = pos_val * freq;
                const float c = sycl::native::cos(angle);
                const float s = sycl::native::sin(angle);
                const float v0 = static_cast<float>(k0[kk]);
                const float v1 = static_cast<float>(k1[kk]);
                k0[kk] = bf16(v0 * c - v1 * s);
                k1[kk] = bf16(v1 * c + v0 * s);
            }
        }
        const vec4 v0 = reinterpret_cast<const vec4*>(v + kv_base)[lid];
        const vec4 v1 = reinterpret_cast<const vec4*>(v + kv_base + kHalf)[lid];
        const size_t cache_base = (static_cast<size_t>(head) * ring_rows + slot) * kD;
        reinterpret_cast<vec4*>(k_cache + cache_base)[lid] = k0;
        reinterpret_cast<vec4*>(k_cache + cache_base + kHalf)[lid] = k1;
        reinterpret_cast<vec4*>(v_cache + cache_base)[lid] = v0;
        reinterpret_cast<vec4*>(v_cache + cache_base + kHalf)[lid] = v1;
    }
};

// --- 4a-batched. Fast D=128 dynamic QK-norm + RoPE + KV write across B rows (group(1) = row) ---
struct MuseDecodePrepareQkvD128BatchCtrlKernel {
    bf16* qkv;
    int qkv_stride;
    const bf16* q_norm;
    const bf16* k_norm;
    bf16* const* k_ptrs;
    bf16* const* v_ptrs;
    const aurex::GraphControl* d_ctrl;
    int ring_rows;
    int is_ring;
    float eps;
    float theta;
    int num_heads_q;
    int num_kv_heads;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> item) const {
        const int total_g = num_heads_q + num_kv_heads;
        const int grp_all = static_cast<int>(item.get_group(0));
        const int b = grp_all / total_g;
        const int gid = grp_all - b * total_g;
        using vec4 = sycl::vec<bf16, 4>;
        constexpr int kD = 128;
        constexpr int kHalf = 64;
        bf16* q = qkv + static_cast<size_t>(b) * qkv_stride;
        bf16* k = q + num_heads_q * kD;
        const bf16* v = k + num_kv_heads * kD;
        bf16* k_cache = k_ptrs[b];
        bf16* v_cache = v_ptrs[b];

        const bool is_kv_group = (gid >= num_heads_q);
        const int head = is_kv_group ? (gid - num_heads_q) : gid;
        const int lid = static_cast<int>(item.get_local_id(0));
        const auto sg = item.get_sub_group();
        const int pos = d_ctrl[b].step;
        const int slot = is_ring
            ? (((ring_rows & (ring_rows - 1)) == 0) ? (pos & (ring_rows - 1)) : (pos % ring_rows))
            : pos;
        const float pos_val = static_cast<float>(pos);
        const bool do_rope = (theta > 0.0f);
        const float log2_theta_over_64 = do_rope ? (sycl::log2(theta) * 0.015625f) : 0.0f;

        if (!is_kv_group) {
            const int q_base = head * kD;
            vec4 q0 = reinterpret_cast<const vec4*>(q + q_base)[lid];
            vec4 q1 = reinterpret_cast<const vec4*>(q + q_base + kHalf)[lid];
            float sum_sq = 0.0f;
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                const float x0 = static_cast<float>(q0[kk]);
                const float x1 = static_cast<float>(q1[kk]);
                sum_sq = sycl::fma(x0, x0, sum_sq);
                sum_sq = sycl::fma(x1, x1, sum_sq);
            }
            const float q_sum = sycl::reduce_over_group(sg, sum_sq, sycl::plus<float>());
            const float q_inv_rms = sycl::rsqrt(q_sum / static_cast<float>(kD) + eps);
            const vec4 qn0 = reinterpret_cast<const vec4*>(q_norm)[lid];
            const vec4 qn1 = reinterpret_cast<const vec4*>(q_norm + kHalf)[lid];
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                q0[kk] = bf16(static_cast<float>(q0[kk]) * q_inv_rms * static_cast<float>(qn0[kk]));
                q1[kk] = bf16(static_cast<float>(q1[kk]) * q_inv_rms * static_cast<float>(qn1[kk]));
            }
            if (do_rope) {
                #pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    const int d = lid * 4 + kk;
                    const float freq = sycl::native::exp2(-static_cast<float>(d) * log2_theta_over_64);
                    const float angle = pos_val * freq;
                    const float c = sycl::native::cos(angle);
                    const float s = sycl::native::sin(angle);
                    const float v0 = static_cast<float>(q0[kk]);
                    const float v1 = static_cast<float>(q1[kk]);
                    q0[kk] = bf16(v0 * c - v1 * s);
                    q1[kk] = bf16(v1 * c + v0 * s);
                }
            }
            reinterpret_cast<vec4*>(q + q_base)[lid] = q0;
            reinterpret_cast<vec4*>(q + q_base + kHalf)[lid] = q1;
            return;
        }

        const int kv_base = head * kD;
        vec4 k0 = reinterpret_cast<const vec4*>(k + kv_base)[lid];
        vec4 k1 = reinterpret_cast<const vec4*>(k + kv_base + kHalf)[lid];
        float sum_sq = 0.0f;
        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            const float x0 = static_cast<float>(k0[kk]);
            const float x1 = static_cast<float>(k1[kk]);
            sum_sq = sycl::fma(x0, x0, sum_sq);
            sum_sq = sycl::fma(x1, x1, sum_sq);
        }
        const float k_sum = sycl::reduce_over_group(sg, sum_sq, sycl::plus<float>());
        const float k_inv_rms = sycl::rsqrt(k_sum / static_cast<float>(kD) + eps);
        const vec4 kn0 = reinterpret_cast<const vec4*>(k_norm)[lid];
        const vec4 kn1 = reinterpret_cast<const vec4*>(k_norm + kHalf)[lid];
        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            k0[kk] = bf16(static_cast<float>(k0[kk]) * k_inv_rms * static_cast<float>(kn0[kk]));
            k1[kk] = bf16(static_cast<float>(k1[kk]) * k_inv_rms * static_cast<float>(kn1[kk]));
        }
        if (do_rope) {
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                const int d = lid * 4 + kk;
                const float freq = sycl::native::exp2(-static_cast<float>(d) * log2_theta_over_64);
                const float angle = pos_val * freq;
                const float c = sycl::native::cos(angle);
                const float s = sycl::native::sin(angle);
                const float v0 = static_cast<float>(k0[kk]);
                const float v1 = static_cast<float>(k1[kk]);
                k0[kk] = bf16(v0 * c - v1 * s);
                k1[kk] = bf16(v1 * c + v0 * s);
            }
        }
        const vec4 v0 = reinterpret_cast<const vec4*>(v + kv_base)[lid];
        const vec4 v1 = reinterpret_cast<const vec4*>(v + kv_base + kHalf)[lid];
        const size_t cache_base = (static_cast<size_t>(head) * ring_rows + slot) * kD;
        reinterpret_cast<vec4*>(k_cache + cache_base)[lid] = k0;
        reinterpret_cast<vec4*>(k_cache + cache_base + kHalf)[lid] = k1;
        reinterpret_cast<vec4*>(v_cache + cache_base)[lid] = v0;
        reinterpret_cast<vec4*>(v_cache + cache_base + kHalf)[lid] = v1;
    }
};

// --- 4b. Generic dynamic QK-norm + RoPE + KV write (for tiny fixture head_dim=32/64/256) ---
struct MuseDecodePrepareQkvGenCtrlKernel {
    bf16* q;
    bf16* k;
    const bf16* v;
    const bf16* q_norm;
    const bf16* k_norm;
    bf16* k_cache;
    bf16* v_cache;
    const aurex::GraphControl* d_ctrl;
    int num_kv_heads;
    int head_dim;
    int ring_rows;
    int is_ring;
    float eps;
    float theta;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> item) const {
        auto grp = item.get_group();
        auto sg = item.get_sub_group();
        auto smem = sycl::ext::oneapi::group_local_memory_for_overwrite<float[16]>(grp);
        const int head = static_cast<int>(item.get_group(0));
        const int lid = static_cast<int>(item.get_local_id(0));
        const int wg = static_cast<int>(item.get_local_range(0));
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int sg_lane = static_cast<int>(sg.get_local_linear_id());
        const int num_sg = wg / 16;
        const int pos = d_ctrl->step;
        const int slot = is_ring
            ? (((ring_rows & (ring_rows - 1)) == 0) ? (pos & (ring_rows - 1)) : (pos % ring_rows))
            : pos;
        const float pos_val = static_cast<float>(pos);
        const int half_dim = head_dim / 2;
        const bool do_rope = (theta > 0.0f);
        const float log2_theta_scale = do_rope
            ? (sycl::log2(theta) * (2.0f / static_cast<float>(head_dim)))
            : 0.0f;

        auto wg_reduce = [&](float val) -> float {
            val = sycl::reduce_over_group(sg, val, sycl::plus<float>());
            if (sg_lane == 0) (*smem)[sg_id] = val;
            item.barrier(sycl::access::fence_space::local_space);
            float out = 0.0f;
            if (sg_id == 0) {
                const float v_in = (sg_lane < num_sg) ? (*smem)[sg_lane] : 0.0f;
                out = sycl::reduce_over_group(sg, v_in, sycl::plus<float>());
                if (sg_lane == 0) (*smem)[0] = out;
            }
            item.barrier(sycl::access::fence_space::local_space);
            return (*smem)[0];
        };

        const int q_base = head * head_dim;
        float sum_sq = 0.0f;
        for (int d = lid; d < head_dim; d += wg) {
            const float x = static_cast<float>(q[q_base + d]);
            sum_sq = sycl::fma(x, x, sum_sq);
        }
        const float q_inv_rms = sycl::rsqrt(wg_reduce(sum_sq) / static_cast<float>(head_dim) + eps);
        for (int d = lid; d < head_dim; d += wg) {
            q[q_base + d] = bf16(static_cast<float>(q[q_base + d]) * q_inv_rms *
                                 static_cast<float>(q_norm[d]));
        }
        item.barrier(sycl::access::fence_space::global_space);
        if (do_rope) {
            for (int d = lid; d < half_dim; d += wg) {
                const float freq = sycl::native::exp2(-static_cast<float>(d) * log2_theta_scale);
                const float angle = pos_val * freq;
                const float c = sycl::native::cos(angle);
                const float s = sycl::native::sin(angle);
                const float x0 = static_cast<float>(q[q_base + d]);
                const float x1 = static_cast<float>(q[q_base + d + half_dim]);
                q[q_base + d] = bf16(x0 * c - x1 * s);
                q[q_base + d + half_dim] = bf16(x1 * c + x0 * s);
            }
        }

        if (head >= num_kv_heads) return;

        const int kv_base = head * head_dim;
        sum_sq = 0.0f;
        for (int d = lid; d < head_dim; d += wg) {
            const float x = static_cast<float>(k[kv_base + d]);
            sum_sq = sycl::fma(x, x, sum_sq);
        }
        const float k_inv_rms = sycl::rsqrt(wg_reduce(sum_sq) / static_cast<float>(head_dim) + eps);
        for (int d = lid; d < head_dim; d += wg) {
            k[kv_base + d] = bf16(static_cast<float>(k[kv_base + d]) * k_inv_rms *
                                 static_cast<float>(k_norm[d]));
        }
        item.barrier(sycl::access::fence_space::global_space);
        if (do_rope) {
            for (int d = lid; d < half_dim; d += wg) {
                const float freq = sycl::native::exp2(-static_cast<float>(d) * log2_theta_scale);
                const float angle = pos_val * freq;
                const float c = sycl::native::cos(angle);
                const float s = sycl::native::sin(angle);
                const float x0 = static_cast<float>(k[kv_base + d]);
                const float x1 = static_cast<float>(k[kv_base + d + half_dim]);
                k[kv_base + d] = bf16(x0 * c - x1 * s);
                k[kv_base + d + half_dim] = bf16(x1 * c + x0 * s);
            }
        }
        item.barrier(sycl::access::fence_space::global_space);
        const size_t cache_base = (static_cast<size_t>(head) * ring_rows + slot) * head_dim;
        for (int d = lid; d < head_dim; d += wg) {
            k_cache[cache_base + d] = k[kv_base + d];
            v_cache[cache_base + d] = v[kv_base + d];
        }
    }
};

// --- 5. Barrier-free 32xSG16 direct ring/linear decode SDPA reading d_ctrl->step ---
template <int DPerLane, bool Pow2Ring>
struct MuseAttnDecodeRingCtrlKernel {
    const bf16* q_ptr;
    const bf16* k_ptr;
    const bf16* v_ptr;
    bf16* o_ptr;
    const bf16* gate_ptr;
    const aurex::GraphControl* d_ctrl;
    int heads_per_kv;
    int ring_rows;
    int window;  // 0 = full causal [0, pos], >0 = sliding window
    float scale;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> item) const {
        constexpr int kSlices = 32;
        constexpr int kLanes = 16;
        constexpr int kHeadDim = kLanes * DPerLane;
        constexpr float kLog2e = 1.4426950408889634f;
        auto grp = item.get_group();
        auto slice_m = sycl::ext::oneapi::group_local_memory_for_overwrite<float[kSlices]>(grp);
        auto slice_l = sycl::ext::oneapi::group_local_memory_for_overwrite<float[kSlices]>(grp);
        auto slice_w = sycl::ext::oneapi::group_local_memory_for_overwrite<float[kSlices]>(grp);
        auto slice_acc = sycl::ext::oneapi::group_local_memory_for_overwrite<float[kSlices * kHeadDim]>(grp);

        const int pos = d_ctrl->step;
        const int total_len = pos + 1;
        const int vis = (window > 0 && total_len > window) ? window : total_len;
        const int first_pos = total_len - vis;

        const int head = static_cast<int>(item.get_group(0));
        const int lid = static_cast<int>(item.get_local_id(0));
        const auto sg = item.get_sub_group();
        const int slice_id = lid / kLanes;
        const int lane = lid % kLanes;
        const int kv_head = head / heads_per_kv;
        const int d_base = lane * DPerLane;

        constexpr int kChunk = (DPerLane >= 8) ? 8 : DPerLane;
        using vec_t = sycl::vec<bf16, kChunk>;
        const bf16* q_head = q_ptr + static_cast<size_t>(head) * kHeadDim + d_base;
        float q_reg[DPerLane];
        #pragma unroll
        for (int off = 0; off < DPerLane; off += kChunk) {
            const vec_t qv = *reinterpret_cast<const vec_t*>(q_head + off);
            #pragma unroll
            for (int j = 0; j < kChunk; ++j) q_reg[off + j] = static_cast<float>(qv[j]);
        }

        const bf16* k_head = k_ptr + static_cast<size_t>(kv_head) * ring_rows * kHeadDim;
        const bf16* v_head = v_ptr + static_cast<size_t>(kv_head) * ring_rows * kHeadDim;

        float m_s = -1.0e30f;
        float l_s = 0.0f;
        float acc[DPerLane];
        #pragma unroll
        for (int j = 0; j < DPerLane; ++j) acc[j] = 0.0f;

        if (slice_id < vis) {
            const int mask = ring_rows - 1;
            const int stride_mod = Pow2Ring ? (kSlices & mask) : (kSlices % ring_rows);
            int slot = Pow2Ring ? ((first_pos + slice_id) & mask)
                                : ((first_pos + slice_id) % ring_rows);
            for (int t = slice_id; t < vis; t += kSlices) {
                const bf16* k_row = k_head + static_cast<size_t>(slot) * kHeadDim + d_base;
                float partial = 0.0f;
                #pragma unroll
                for (int off = 0; off < DPerLane; off += kChunk) {
                    const vec_t kv = *reinterpret_cast<const vec_t*>(k_row + off);
                    #pragma unroll
                    for (int j = 0; j < kChunk; ++j) {
                        partial = sycl::fma(q_reg[off + j], static_cast<float>(kv[j]), partial);
                    }
                }
                const float dot = sycl::reduce_over_group(sg, partial, sycl::plus<float>());
                const float score = dot * scale;
                const float new_m = sycl::fmax(m_s, score);
                const float alpha = (m_s <= -1.0e29f)
                                        ? 0.0f
                                        : sycl::native::exp2((m_s - new_m) * kLog2e);
                const float p = sycl::native::exp2((score - new_m) * kLog2e);
                l_s = sycl::fma(l_s, alpha, p);
                m_s = new_m;

                const bf16* v_row = v_head + static_cast<size_t>(slot) * kHeadDim + d_base;
                #pragma unroll
                for (int off = 0; off < DPerLane; off += kChunk) {
                    const vec_t vv = *reinterpret_cast<const vec_t*>(v_row + off);
                    #pragma unroll
                    for (int j = 0; j < kChunk; ++j) {
                        acc[off + j] = sycl::fma(p, static_cast<float>(vv[j]), acc[off + j] * alpha);
                    }
                }
                if constexpr (Pow2Ring) {
                    slot = (slot + stride_mod) & mask;
                } else {
                    const int ns = slot + stride_mod;
                    slot = (ns >= ring_rows) ? (ns - ring_rows) : ns;
                }
            }
        }

        if (lane == 0) {
            (*slice_m)[slice_id] = m_s;
            (*slice_l)[slice_id] = l_s;
        }
        float* my_acc = &(*slice_acc)[slice_id * kHeadDim + d_base];
        #pragma unroll
        for (int j = 0; j < DPerLane; ++j) my_acc[j] = acc[j];
        item.barrier(sycl::access::fence_space::local_space);

        if (lid < kSlices) {
            float m_max = -1.0e30f;
            #pragma unroll
            for (int s = 0; s < kSlices; ++s) {
                if ((*slice_l)[s] > 0.0f) m_max = sycl::fmax(m_max, (*slice_m)[s]);
            }
            const float ls = (*slice_l)[lid];
            (*slice_w)[lid] = (ls > 0.0f)
                ? sycl::native::exp2(((*slice_m)[lid] - m_max) * kLog2e)
                : 0.0f;
        }
        item.barrier(sycl::access::fence_space::local_space);
        if (lid < kHeadDim) {
            float l_tot = 0.0f;
            float o_val = 0.0f;
            #pragma unroll
            for (int s = 0; s < kSlices; ++s) {
                const float ls = (*slice_l)[s];
                if (ls > 0.0f) {
                    const float w = (*slice_w)[s];
                    l_tot = sycl::fma(ls, w, l_tot);
                    o_val = sycl::fma((*slice_acc)[s * kHeadDim + lid], w, o_val);
                }
            }
            float val = (l_tot > 0.0f) ? (o_val / l_tot) : 0.0f;
            const size_t out_idx = static_cast<size_t>(head) * kHeadDim + lid;
            if (gate_ptr) {
                const float g = static_cast<float>(gate_ptr[out_idx]);
                val *= 1.0f / (1.0f + sycl::native::exp(-g));
            }
            o_ptr[out_idx] = bf16(val);
        }
    }
};

// --- 5b. GQA-16 split-K ring decode SDPA ---
// Maps 2 kv_heads x 16 KV splits = 32 WGs (WG=512 = 16 Q heads x 2 KV halves)
// so each K/V row is read once per WG and shared across all 16 Q heads in L1.
constexpr int kMuseAttnSplitK = kMuseAttnGqaSplitK;  // 16

template <int DPerLane, bool Pow2Ring>
struct MuseAttnDecodeRingSplitCtrlKernel {
    const bf16* q_ptr;
    const bf16* k_ptr;
    const bf16* v_ptr;
    float* partials;
    const aurex::GraphControl* d_ctrl;
    int ring_rows;
    int window;
    float scale;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> item) const {
        constexpr int kSplit = kMuseAttnSplitK;
        constexpr int kSlices = 32;  // 16 Q heads x 2 KV halves
        constexpr int kLanes = 16;
        constexpr int kHeadDim = kLanes * DPerLane;
        constexpr int kRecord = kHeadDim + 2;
        constexpr float kLog2e = 1.4426950408889634f;
        auto grp = item.get_group();
        auto slice_m = sycl::ext::oneapi::group_local_memory_for_overwrite<float[kSlices]>(grp);
        auto slice_l = sycl::ext::oneapi::group_local_memory_for_overwrite<float[kSlices]>(grp);
        auto slice_acc = sycl::ext::oneapi::group_local_memory_for_overwrite<float[kSlices * kHeadDim]>(grp);

        const int pos = d_ctrl->step;
        const int total_len = pos + 1;
        const int vis = (window > 0 && total_len > window) ? window : total_len;
        const int first_pos = total_len - vis;

        const int grp_id = static_cast<int>(item.get_group(0));
        const int kv_head = grp_id / kSplit;
        const int split = grp_id % kSplit;

        const int lid = static_cast<int>(item.get_local_id(0));
        const auto sg = item.get_sub_group();
        const int slice_id = lid / kLanes;
        const int lane = lid % kLanes;
        const int q_local = slice_id & (kSplit - 1);
        const int half = slice_id >> 4;
        const int head = kv_head * kSplit + q_local;
        const int d_base = lane * DPerLane;

        constexpr int kChunk = (DPerLane >= 8) ? 8 : DPerLane;
        using vec_t = sycl::vec<bf16, kChunk>;
        const bf16* q_head = q_ptr + static_cast<size_t>(head) * kHeadDim + d_base;
        float q_reg[DPerLane];
        #pragma unroll
        for (int off = 0; off < DPerLane; off += kChunk) {
            const vec_t qv = *reinterpret_cast<const vec_t*>(q_head + off);
            #pragma unroll
            for (int j = 0; j < kChunk; ++j) q_reg[off + j] = static_cast<float>(qv[j]);
        }

        const bf16* k_head = k_ptr + static_cast<size_t>(kv_head) * ring_rows * kHeadDim;
        const bf16* v_head = v_ptr + static_cast<size_t>(kv_head) * ring_rows * kHeadDim;

        float m_s = -1.0e30f;
        float l_s = 0.0f;
        float acc[DPerLane];
        #pragma unroll
        for (int j = 0; j < DPerLane; ++j) acc[j] = 0.0f;

        const int chunk = (vis + kSplit - 1) / kSplit;
        const int s_beg = split * chunk;
        const int s_end = (s_beg + chunk < vis) ? (s_beg + chunk) : vis;
        const int t0 = s_beg + half;

        if (t0 < s_end) {
            constexpr int kStride = 2;
            const int mask = ring_rows - 1;
            const int stride_mod = Pow2Ring ? (kStride & mask) : (kStride % ring_rows);
            int slot = Pow2Ring ? ((first_pos + t0) & mask)
                                : ((first_pos + t0) % ring_rows);
            for (int t = t0; t < s_end; t += kStride) {
                const bf16* k_row = k_head + static_cast<size_t>(slot) * kHeadDim + d_base;
                float partial = 0.0f;
                #pragma unroll
                for (int off = 0; off < DPerLane; off += kChunk) {
                    const vec_t kv = *reinterpret_cast<const vec_t*>(k_row + off);
                    #pragma unroll
                    for (int j = 0; j < kChunk; ++j) {
                        partial = sycl::fma(q_reg[off + j], static_cast<float>(kv[j]), partial);
                    }
                }
                const float dot = sycl::reduce_over_group(sg, partial, sycl::plus<float>());
                const float score = dot * scale;
                const float new_m = sycl::fmax(m_s, score);
                const float alpha = (m_s <= -1.0e29f)
                                        ? 0.0f
                                        : sycl::native::exp2((m_s - new_m) * kLog2e);
                const float p = sycl::native::exp2((score - new_m) * kLog2e);
                l_s = sycl::fma(l_s, alpha, p);
                m_s = new_m;

                const bf16* v_row = v_head + static_cast<size_t>(slot) * kHeadDim + d_base;
                #pragma unroll
                for (int off = 0; off < DPerLane; off += kChunk) {
                    const vec_t vv = *reinterpret_cast<const vec_t*>(v_row + off);
                    #pragma unroll
                    for (int j = 0; j < kChunk; ++j) {
                        acc[off + j] = sycl::fma(p, static_cast<float>(vv[j]), acc[off + j] * alpha);
                    }
                }
                if constexpr (Pow2Ring) {
                    slot = (slot + stride_mod) & mask;
                } else {
                    const int ns = slot + stride_mod;
                    slot = (ns >= ring_rows) ? (ns - ring_rows) : ns;
                }
            }
        }

        if (lane == 0) {
            (*slice_m)[slice_id] = m_s;
            (*slice_l)[slice_id] = l_s;
        }
        float* my_acc = &(*slice_acc)[slice_id * kHeadDim + d_base];
        #pragma unroll
        for (int j = 0; j < DPerLane; ++j) my_acc[j] = acc[j];
        item.barrier(sycl::access::fence_space::local_space);

        // Combine even/odd halves for each of the 16 Q heads (16 * kHeadDim / 512 = 4 for D=128).
        constexpr int kOutTotal = kSplit * kHeadDim;
        for (int idx = lid; idx < kOutTotal; idx += 512) {
            const int qh = idx / kHeadDim;
            const int d = idx - qh * kHeadDim;
            const int s0 = qh;
            const int s1 = qh + kSplit;
            const float l0 = (*slice_l)[s0];
            const float l1 = (*slice_l)[s1];
            const float m0 = (*slice_m)[s0];
            const float m1 = (*slice_m)[s1];
            const float o0 = (*slice_acc)[s0 * kHeadDim + d];
            const float o1 = (*slice_acc)[s1 * kHeadDim + d];

            float m_w = -1.0e30f;
            float l_w = 0.0f;
            float o_w = 0.0f;
            if (l0 > 0.0f && l1 > 0.0f) {
                m_w = sycl::fmax(m0, m1);
                const float w0 = sycl::native::exp2((m0 - m_w) * kLog2e);
                const float w1 = sycl::native::exp2((m1 - m_w) * kLog2e);
                l_w = sycl::fma(l0, w0, l1 * w1);
                o_w = sycl::fma(o0, w0, o1 * w1);
            } else if (l0 > 0.0f) {
                m_w = m0;
                l_w = l0;
                o_w = o0;
            } else if (l1 > 0.0f) {
                m_w = m1;
                l_w = l1;
                o_w = o1;
            }
            const int out_head = kv_head * kSplit + qh;
            float* rec = partials + (static_cast<size_t>(out_head) * kSplit + split) * kRecord;
            rec[d] = o_w;
            if (d == 0) {
                rec[kHeadDim] = m_w;
                rec[kHeadDim + 1] = l_w;
            }
        }
    }
};

template <int DPerLane>
struct MuseAttnDecodeRingSplitReduceKernel {
    const float* partials;
    const bf16* gate_ptr;
    bf16* o_ptr;
    int num_heads;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> item) const {
        constexpr int kSplit = kMuseAttnSplitK;
        constexpr int kHeadDim = 16 * DPerLane;
        constexpr int kRecord = kHeadDim + 2;
        constexpr float kLog2e = 1.4426950408889634f;
        const int head = static_cast<int>(item.get_group(0));
        const int d = static_cast<int>(item.get_local_id(0));
        if (head >= num_heads) return;

        auto grp = item.get_group();
        auto slice_w = sycl::ext::oneapi::group_local_memory_for_overwrite<float[kSplit]>(grp);
        auto slice_l = sycl::ext::oneapi::group_local_memory_for_overwrite<float[kSplit]>(grp);
        const float* base = partials + static_cast<size_t>(head) * kSplit * kRecord;
        if (d < kSplit) {
            float m_max = -1.0e30f;
            #pragma unroll
            for (int s = 0; s < kSplit; ++s) {
                const float* rec = base + static_cast<size_t>(s) * kRecord;
                if (rec[kHeadDim + 1] > 0.0f) m_max = sycl::fmax(m_max, rec[kHeadDim]);
            }
            const float* my_rec = base + static_cast<size_t>(d) * kRecord;
            const float ls = my_rec[kHeadDim + 1];
            (*slice_l)[d] = ls;
            (*slice_w)[d] = (ls > 0.0f)
                ? sycl::native::exp2((my_rec[kHeadDim] - m_max) * kLog2e)
                : 0.0f;
        }
        item.barrier(sycl::access::fence_space::local_space);
        if (d >= kHeadDim) return;
        float l_tot = 0.0f;
        float o_val = 0.0f;
        #pragma unroll
        for (int s = 0; s < kSplit; ++s) {
            const float ls = (*slice_l)[s];
            if (ls > 0.0f) {
                const float w = (*slice_w)[s];
                l_tot = sycl::fma(ls, w, l_tot);
                o_val = sycl::fma(base[static_cast<size_t>(s) * kRecord + d], w, o_val);
            }
        }
        float val = (l_tot > 0.0f) ? (o_val / l_tot) : 0.0f;
        const size_t out_idx = static_cast<size_t>(head) * kHeadDim + d;
        if (gate_ptr) {
            const float g = static_cast<float>(gate_ptr[out_idx]);
            val *= 1.0f / (1.0f + sycl::native::exp(-g));
        }
        o_ptr[out_idx] = bf16(val);
    }
};

// --- 5b-batched. GQA-16 Split-K direct ring/linear decode SDPA across B rows (group(1) = row) ---
template <int DPerLane, bool Pow2Ring>
struct MuseAttnDecodeRingSplitBatchCtrlKernel {
    const bf16* qkv_ptr;
    int qkv_stride;
    bf16* const* k_ptrs;
    bf16* const* v_ptrs;
    float* partials;
    int partials_stride_f32;
    const aurex::GraphControl* d_ctrl;
    int ring_rows;
    int window;
    int g_per_row;
    float scale;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> item) const {
        const int grp_all = static_cast<int>(item.get_group(0));
        const int b = grp_all / g_per_row;
        const int grp_id = grp_all - b * g_per_row;
        const bf16* q_ptr = qkv_ptr + static_cast<size_t>(b) * qkv_stride;
        const bf16* k_ptr = k_ptrs[b];
        const bf16* v_ptr = v_ptrs[b];
        float* part_b = partials + static_cast<size_t>(b) * partials_stride_f32;

        constexpr int kSplit = kMuseAttnSplitK;
        constexpr int kSlices = 32;  // 16 Q heads x 2 KV halves
        constexpr int kLanes = 16;
        constexpr int kHeadDim = kLanes * DPerLane;
        constexpr int kRecord = kHeadDim + 2;
        constexpr float kLog2e = 1.4426950408889634f;
        auto grp = item.get_group();
        auto slice_m = sycl::ext::oneapi::group_local_memory_for_overwrite<float[kSlices]>(grp);
        auto slice_l = sycl::ext::oneapi::group_local_memory_for_overwrite<float[kSlices]>(grp);
        auto slice_acc = sycl::ext::oneapi::group_local_memory_for_overwrite<float[kSlices * kHeadDim]>(grp);

        const int pos = d_ctrl[b].step;
        const int total_len = pos + 1;
        const int vis = (window > 0 && total_len > window) ? window : total_len;
        const int first_pos = total_len - vis;

        const int kv_head = grp_id / kSplit;
        const int split = grp_id % kSplit;

        const int lid = static_cast<int>(item.get_local_id(0));
        const auto sg = item.get_sub_group();
        const int slice_id = lid / kLanes;
        const int lane = lid % kLanes;
        const int q_local = slice_id & (kSplit - 1);
        const int half = slice_id >> 4;
        const int head = kv_head * kSplit + q_local;
        const int d_base = lane * DPerLane;

        constexpr int kChunk = (DPerLane >= 8) ? 8 : DPerLane;
        using vec_t = sycl::vec<bf16, kChunk>;
        const bf16* q_head = q_ptr + static_cast<size_t>(head) * kHeadDim + d_base;
        float q_reg[DPerLane];
        #pragma unroll
        for (int off = 0; off < DPerLane; off += kChunk) {
            const vec_t qv = *reinterpret_cast<const vec_t*>(q_head + off);
            #pragma unroll
            for (int j = 0; j < kChunk; ++j) q_reg[off + j] = static_cast<float>(qv[j]);
        }

        const bf16* k_head = k_ptr + static_cast<size_t>(kv_head) * ring_rows * kHeadDim;
        const bf16* v_head = v_ptr + static_cast<size_t>(kv_head) * ring_rows * kHeadDim;

        float m_s = -1.0e30f;
        float l_s = 0.0f;
        float acc[DPerLane];
        #pragma unroll
        for (int j = 0; j < DPerLane; ++j) acc[j] = 0.0f;

        const int chunk = (vis + kSplit - 1) / kSplit;
        const int s_beg = split * chunk;
        const int s_end = (s_beg + chunk < vis) ? (s_beg + chunk) : vis;
        const int t0 = s_beg + half;

        if (t0 < s_end) {
            constexpr int kStride = 2;
            const int mask = ring_rows - 1;
            const int stride_mod = Pow2Ring ? (kStride & mask) : (kStride % ring_rows);
            int slot = Pow2Ring ? ((first_pos + t0) & mask)
                                : ((first_pos + t0) % ring_rows);
            for (int t = t0; t < s_end; t += kStride) {
                const bf16* k_row = k_head + static_cast<size_t>(slot) * kHeadDim + d_base;
                float partial = 0.0f;
                #pragma unroll
                for (int off = 0; off < DPerLane; off += kChunk) {
                    const vec_t kv = *reinterpret_cast<const vec_t*>(k_row + off);
                    #pragma unroll
                    for (int j = 0; j < kChunk; ++j) {
                        partial = sycl::fma(q_reg[off + j], static_cast<float>(kv[j]), partial);
                    }
                }
                const float dot = sycl::reduce_over_group(sg, partial, sycl::plus<float>());
                const float score = dot * scale;
                const float new_m = sycl::fmax(m_s, score);
                const float alpha = (m_s <= -1.0e29f)
                                        ? 0.0f
                                        : sycl::native::exp2((m_s - new_m) * kLog2e);
                const float p = sycl::native::exp2((score - new_m) * kLog2e);
                l_s = sycl::fma(l_s, alpha, p);
                m_s = new_m;

                const bf16* v_row = v_head + static_cast<size_t>(slot) * kHeadDim + d_base;
                #pragma unroll
                for (int off = 0; off < DPerLane; off += kChunk) {
                    const vec_t vv = *reinterpret_cast<const vec_t*>(v_row + off);
                    #pragma unroll
                    for (int j = 0; j < kChunk; ++j) {
                        acc[off + j] = sycl::fma(p, static_cast<float>(vv[j]), acc[off + j] * alpha);
                    }
                }
                if constexpr (Pow2Ring) {
                    slot = (slot + stride_mod) & mask;
                } else {
                    const int ns = slot + stride_mod;
                    slot = (ns >= ring_rows) ? (ns - ring_rows) : ns;
                }
            }
        }

        if (lane == 0) {
            (*slice_m)[slice_id] = m_s;
            (*slice_l)[slice_id] = l_s;
        }
        float* my_acc = &(*slice_acc)[slice_id * kHeadDim + d_base];
        #pragma unroll
        for (int j = 0; j < DPerLane; ++j) my_acc[j] = acc[j];
        item.barrier(sycl::access::fence_space::local_space);

        constexpr int kOutTotal = kSplit * kHeadDim;
        for (int idx = lid; idx < kOutTotal; idx += 512) {
            const int qh = idx / kHeadDim;
            const int d = idx - qh * kHeadDim;
            const int s0 = qh;
            const int s1 = qh + kSplit;
            const float l0 = (*slice_l)[s0];
            const float l1 = (*slice_l)[s1];
            const float m0 = (*slice_m)[s0];
            const float m1 = (*slice_m)[s1];
            const float o0 = (*slice_acc)[s0 * kHeadDim + d];
            const float o1 = (*slice_acc)[s1 * kHeadDim + d];

            float m_w = -1.0e30f;
            float l_w = 0.0f;
            float o_w = 0.0f;
            if (l0 > 0.0f && l1 > 0.0f) {
                m_w = sycl::fmax(m0, m1);
                const float w0 = sycl::native::exp2((m0 - m_w) * kLog2e);
                const float w1 = sycl::native::exp2((m1 - m_w) * kLog2e);
                l_w = sycl::fma(l0, w0, l1 * w1);
                o_w = sycl::fma(o0, w0, o1 * w1);
            } else if (l0 > 0.0f) {
                m_w = m0;
                l_w = l0;
                o_w = o0;
            } else if (l1 > 0.0f) {
                m_w = m1;
                l_w = l1;
                o_w = o1;
            }
            const int out_head = kv_head * kSplit + qh;
            float* rec = part_b + (static_cast<size_t>(out_head) * kSplit + split) * kRecord;
            rec[d] = o_w;
            if (d == 0) {
                rec[kHeadDim] = m_w;
                rec[kHeadDim + 1] = l_w;
            }
        }
    }
};

template <int DPerLane>
struct MuseAttnDecodeRingSplitReduceBatchKernel {
    const float* partials;
    int partials_stride_f32;
    const bf16* gate_ptr;
    bf16* o_ptr;
    int out_stride;
    int num_heads;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> item) const {
        constexpr int kSplit = kMuseAttnSplitK;
        constexpr int kHeadDim = 16 * DPerLane;
        constexpr int kRecord = kHeadDim + 2;
        constexpr float kLog2e = 1.4426950408889634f;
        const int grp_all = static_cast<int>(item.get_group(0));
        const int b = grp_all / num_heads;
        const int head = grp_all - b * num_heads;
        const int d = static_cast<int>(item.get_local_id(0));
        if (head >= num_heads) return;

        auto grp = item.get_group();
        auto slice_w = sycl::ext::oneapi::group_local_memory_for_overwrite<float[kSplit]>(grp);
        auto slice_l = sycl::ext::oneapi::group_local_memory_for_overwrite<float[kSplit]>(grp);
        const float* base = partials + static_cast<size_t>(b) * partials_stride_f32 +
                            static_cast<size_t>(head) * kSplit * kRecord;
        if (d < kSplit) {
            float m_max = -1.0e30f;
            #pragma unroll
            for (int s = 0; s < kSplit; ++s) {
                const float* rec = base + static_cast<size_t>(s) * kRecord;
                if (rec[kHeadDim + 1] > 0.0f) m_max = sycl::fmax(m_max, rec[kHeadDim]);
            }
            const float* my_rec = base + static_cast<size_t>(d) * kRecord;
            const float ls = my_rec[kHeadDim + 1];
            (*slice_l)[d] = ls;
            (*slice_w)[d] = (ls > 0.0f)
                ? sycl::native::exp2((my_rec[kHeadDim] - m_max) * kLog2e)
                : 0.0f;
        }
        item.barrier(sycl::access::fence_space::local_space);
        if (d >= kHeadDim) return;
        float l_tot = 0.0f;
        float o_val = 0.0f;
        #pragma unroll
        for (int s = 0; s < kSplit; ++s) {
            const float ls = (*slice_l)[s];
            if (ls > 0.0f) {
                const float w = (*slice_w)[s];
                l_tot = sycl::fma(ls, w, l_tot);
                o_val = sycl::fma(base[static_cast<size_t>(s) * kRecord + d], w, o_val);
            }
        }
        float val = (l_tot > 0.0f) ? (o_val / l_tot) : 0.0f;
        const size_t out_idx = static_cast<size_t>(b) * out_stride +
                               static_cast<size_t>(head) * kHeadDim + d;
        if (gate_ptr) {
            const float g = static_cast<float>(gate_ptr[out_idx]);
            val *= 1.0f / (1.0f + sycl::native::exp(-g));
        }
        o_ptr[out_idx] = bf16(val);
    }
};

// --- 6. Fused BF16 logits scale + softcap epilogue ---
struct MuseLogitsEpilogueVec8L0Kernel {
    bf16* ptr;
    int64_t n8;
    float multiplier;
    float cap;
    int use_cap;

    void operator()(sycl::nd_item<1> item) const {
        using vec8 = sycl::vec<bf16, 8>;
        const int64_t i = static_cast<int64_t>(item.get_global_linear_id());
        if (i >= n8) return;
        vec8 v = reinterpret_cast<const vec8*>(ptr)[i];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float x = static_cast<float>(v[k]) * multiplier;
            v[k] = bf16(use_cap ? (sycl::tanh(x / cap) * cap) : x);
        }
        reinterpret_cast<vec8*>(ptr)[i] = v;
    }
};

struct MuseLogitsEpilogueScalarL0Kernel {
    bf16* ptr;
    int64_t n;
    float multiplier;
    float cap;
    int use_cap;

    void operator()(sycl::nd_item<1> item) const {
        const int64_t i = static_cast<int64_t>(item.get_global_linear_id());
        if (i >= n) return;
        const float x = static_cast<float>(ptr[i]) * multiplier;
        ptr[i] = bf16(use_cap ? (sycl::tanh(x / cap) * cap) : x);
    }
};

template <int DPerLane, bool Pow2Ring>
void append_attn_ring_ctrl_impl(
    aurex::Context& actx, ze_command_list_handle_t cl, const char* name,
    const bf16* q, const bf16* k_cache, const bf16* v_cache,
    bf16* out, const bf16* gate, const aurex::GraphControl* d_ctrl,
    int num_heads, int num_kv_heads, int ring_rows, int window) {
    using K = MuseAttnDecodeRingCtrlKernel<DPerLane, Pow2Ring>;
    if (false) {
        actx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(512), sycl::range<1>(512)),
            K{nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 1, 1, 0, 1.0f});
    }
    const int heads_per_kv = num_heads / num_kv_heads;
    const float scale = 1.0f / std::sqrt(static_cast<float>(16 * DPerLane));
    ze_kernel_handle_t zk = get_or_load_l0_kernel<K>(actx, name, 10);
    l0_check(zeKernelSetArgumentValue(zk, 0, sizeof(q), &q), "muse_attn arg0");
    l0_check(zeKernelSetArgumentValue(zk, 1, sizeof(k_cache), &k_cache), "muse_attn arg1");
    l0_check(zeKernelSetArgumentValue(zk, 2, sizeof(v_cache), &v_cache), "muse_attn arg2");
    l0_check(zeKernelSetArgumentValue(zk, 3, sizeof(out), &out), "muse_attn arg3");
    l0_check(zeKernelSetArgumentValue(zk, 4, sizeof(gate), &gate), "muse_attn arg4");
    l0_check(zeKernelSetArgumentValue(zk, 5, sizeof(d_ctrl), &d_ctrl), "muse_attn arg5");
    l0_check(zeKernelSetArgumentValue(zk, 6, sizeof(heads_per_kv), &heads_per_kv), "muse_attn arg6");
    l0_check(zeKernelSetArgumentValue(zk, 7, sizeof(ring_rows), &ring_rows), "muse_attn arg7");
    l0_check(zeKernelSetArgumentValue(zk, 8, sizeof(window), &window), "muse_attn arg8");
    l0_check(zeKernelSetArgumentValue(zk, 9, sizeof(scale), &scale), "muse_attn arg9");
    l0_check(zeKernelSetGroupSize(zk, 512, 1, 1), "muse_attn setGroupSize");
    ze_group_count_t d{static_cast<uint32_t>(num_heads), 1, 1};
    l0_check(zeCommandListAppendLaunchKernel(cl, zk, &d, nullptr, 0, nullptr), "muse_attn launch");
}

template <int DPerLane, bool Pow2Ring>
void append_attn_ring_split_impl(
    aurex::Context& actx, ze_command_list_handle_t cl,
    const bf16* q, const bf16* k_cache, const bf16* v_cache,
    bf16* out, const bf16* gate, float* partials,
    const aurex::GraphControl* d_ctrl,
    int num_heads, int num_kv_heads, int ring_rows, int window) {
    using KS = MuseAttnDecodeRingSplitCtrlKernel<DPerLane, Pow2Ring>;
    using KR = MuseAttnDecodeRingSplitReduceKernel<DPerLane>;
    if (false) {
        actx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(512), sycl::range<1>(512)),
            KS{nullptr, nullptr, nullptr, nullptr, nullptr, 1, 0, 1.0f});
        actx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(128), sycl::range<1>(128)),
            KR{nullptr, nullptr, nullptr, 0});
    }
    const float scale = 1.0f / std::sqrt(static_cast<float>(16 * DPerLane));
    ze_kernel_handle_t zk = get_or_load_l0_kernel<KS>(
        actx, Pow2Ring ? "muse_attn_ring_split_d128_pow2" : "muse_attn_ring_split_d128_generic", 8);
    l0_check(zeKernelSetArgumentValue(zk, 0, sizeof(q), &q), "muse_attn_split arg0");
    l0_check(zeKernelSetArgumentValue(zk, 1, sizeof(k_cache), &k_cache), "muse_attn_split arg1");
    l0_check(zeKernelSetArgumentValue(zk, 2, sizeof(v_cache), &v_cache), "muse_attn_split arg2");
    l0_check(zeKernelSetArgumentValue(zk, 3, sizeof(partials), &partials), "muse_attn_split arg3");
    l0_check(zeKernelSetArgumentValue(zk, 4, sizeof(d_ctrl), &d_ctrl), "muse_attn_split arg4");
    l0_check(zeKernelSetArgumentValue(zk, 5, sizeof(ring_rows), &ring_rows), "muse_attn_split arg5");
    l0_check(zeKernelSetArgumentValue(zk, 6, sizeof(window), &window), "muse_attn_split arg6");
    l0_check(zeKernelSetArgumentValue(zk, 7, sizeof(scale), &scale), "muse_attn_split arg7");
    l0_check(zeKernelSetGroupSize(zk, 512, 1, 1), "muse_attn_split setGroupSize");
    ze_group_count_t d{static_cast<uint32_t>(num_kv_heads * kMuseAttnSplitK), 1, 1};
    l0_check(zeCommandListAppendLaunchKernel(cl, zk, &d, nullptr, 0, nullptr), "muse_attn_split launch");
    l0_check(zeCommandListAppendBarrier(cl, nullptr, 0, nullptr), "muse_attn_split barrier");

    ze_kernel_handle_t kr = get_or_load_l0_kernel<KR>(actx, "muse_attn_ring_split_reduce_d128", 4);
    l0_check(zeKernelSetArgumentValue(kr, 0, sizeof(partials), &partials), "muse_attn_reduce arg0");
    l0_check(zeKernelSetArgumentValue(kr, 1, sizeof(gate), &gate), "muse_attn_reduce arg1");
    l0_check(zeKernelSetArgumentValue(kr, 2, sizeof(out), &out), "muse_attn_reduce arg2");
    l0_check(zeKernelSetArgumentValue(kr, 3, sizeof(num_heads), &num_heads), "muse_attn_reduce arg3");
    l0_check(zeKernelSetGroupSize(kr, 128, 1, 1), "muse_attn_reduce setGroupSize");
    ze_group_count_t dr{static_cast<uint32_t>(num_heads), 1, 1};
    l0_check(zeCommandListAppendLaunchKernel(cl, kr, &dr, nullptr, 0, nullptr), "muse_attn_reduce launch");
}

} // namespace

void append_muse_embed_lookup_bf16_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    const bf16* embed_table, const int32_t* d_token_id, bf16* out,
    int vocab_size, int hidden_size) {
    if (false) {
        actx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(256), sycl::range<1>(256)),
            MuseEmbedLookupL0Kernel{nullptr, nullptr, nullptr, 0, 0});
    }
    ze_kernel_handle_t zk = get_or_load_l0_kernel<MuseEmbedLookupL0Kernel>(actx, "muse_embed_lookup_bf16", 5);
    l0_check(zeKernelSetArgumentValue(zk, 0, sizeof(embed_table), &embed_table), "muse_emb arg0");
    l0_check(zeKernelSetArgumentValue(zk, 1, sizeof(d_token_id), &d_token_id), "muse_emb arg1");
    l0_check(zeKernelSetArgumentValue(zk, 2, sizeof(out), &out), "muse_emb arg2");
    l0_check(zeKernelSetArgumentValue(zk, 3, sizeof(vocab_size), &vocab_size), "muse_emb arg3");
    l0_check(zeKernelSetArgumentValue(zk, 4, sizeof(hidden_size), &hidden_size), "muse_emb arg4");
    const uint32_t wg = 256;
    const uint32_t wgs = static_cast<uint32_t>((hidden_size + wg - 1) / wg);
    l0_check(zeKernelSetGroupSize(zk, wg, 1, 1), "muse_emb setGroupSize");
    ze_group_count_t d{wgs, 1, 1};
    l0_check(zeCommandListAppendLaunchKernel(cl, zk, &d, nullptr, 0, nullptr), "muse_emb launch");
}

void append_muse_rms_norm_bf16_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    const bf16* x, const bf16* w, bf16* out,
    int hidden_size, float eps) {
    if (false) {
        actx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(256), sycl::range<1>(256)),
            MuseRmsNormL0Kernel{nullptr, nullptr, nullptr, 0, 0.0f});
    }
    ze_kernel_handle_t zk = get_or_load_l0_kernel<MuseRmsNormL0Kernel>(actx, "muse_rmsnorm_bf16", 5);
    l0_check(zeKernelSetArgumentValue(zk, 0, sizeof(x), &x), "muse_rms arg0");
    l0_check(zeKernelSetArgumentValue(zk, 1, sizeof(w), &w), "muse_rms arg1");
    l0_check(zeKernelSetArgumentValue(zk, 2, sizeof(out), &out), "muse_rms arg2");
    l0_check(zeKernelSetArgumentValue(zk, 3, sizeof(hidden_size), &hidden_size), "muse_rms arg3");
    l0_check(zeKernelSetArgumentValue(zk, 4, sizeof(eps), &eps), "muse_rms arg4");
    l0_check(zeKernelSetGroupSize(zk, 256, 1, 1), "muse_rms setGroupSize");
    ze_group_count_t d{1, 1, 1};
    l0_check(zeCommandListAppendLaunchKernel(cl, zk, &d, nullptr, 0, nullptr), "muse_rms launch");
}

void append_muse_post_norm_residual_bf16_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    bf16* hidden, const bf16* sublayer, const bf16* w,
    int hidden_size, float eps) {
    if (false) {
        actx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(256), sycl::range<1>(256)),
            MusePostNormResidualL0Kernel{nullptr, nullptr, nullptr, 0, 0.0f});
    }
    ze_kernel_handle_t zk = get_or_load_l0_kernel<MusePostNormResidualL0Kernel>(
        actx, "muse_post_norm_residual_bf16", 5);
    l0_check(zeKernelSetArgumentValue(zk, 0, sizeof(hidden), &hidden), "muse_pnr arg0");
    l0_check(zeKernelSetArgumentValue(zk, 1, sizeof(sublayer), &sublayer), "muse_pnr arg1");
    l0_check(zeKernelSetArgumentValue(zk, 2, sizeof(w), &w), "muse_pnr arg2");
    l0_check(zeKernelSetArgumentValue(zk, 3, sizeof(hidden_size), &hidden_size), "muse_pnr arg3");
    l0_check(zeKernelSetArgumentValue(zk, 4, sizeof(eps), &eps), "muse_pnr arg4");
    l0_check(zeKernelSetGroupSize(zk, 256, 1, 1), "muse_pnr setGroupSize");
    ze_group_count_t d{1, 1, 1};
    l0_check(zeCommandListAppendLaunchKernel(cl, zk, &d, nullptr, 0, nullptr), "muse_pnr launch");
}

void append_muse_post_norm_residual_and_rmsnorm_bf16_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    bf16* hidden, const bf16* sublayer, const bf16* post_w,
    const bf16* next_w, bf16* norm_out,
    int hidden_size, float post_eps, float next_eps) {
    if (false) {
        actx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(256), sycl::range<1>(256)),
            MusePostNormResidualAndRmsNormL0Kernel{
                nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0.0f, 0.0f});
    }
    ze_kernel_handle_t zk = get_or_load_l0_kernel<MusePostNormResidualAndRmsNormL0Kernel>(
        actx, "muse_post_norm_res_and_rmsnorm_bf16", 8);
    l0_check(zeKernelSetArgumentValue(zk, 0, sizeof(hidden), &hidden), "muse_pnrn arg0");
    l0_check(zeKernelSetArgumentValue(zk, 1, sizeof(sublayer), &sublayer), "muse_pnrn arg1");
    l0_check(zeKernelSetArgumentValue(zk, 2, sizeof(post_w), &post_w), "muse_pnrn arg2");
    l0_check(zeKernelSetArgumentValue(zk, 3, sizeof(next_w), &next_w), "muse_pnrn arg3");
    l0_check(zeKernelSetArgumentValue(zk, 4, sizeof(norm_out), &norm_out), "muse_pnrn arg4");
    l0_check(zeKernelSetArgumentValue(zk, 5, sizeof(hidden_size), &hidden_size), "muse_pnrn arg5");
    l0_check(zeKernelSetArgumentValue(zk, 6, sizeof(post_eps), &post_eps), "muse_pnrn arg6");
    l0_check(zeKernelSetArgumentValue(zk, 7, sizeof(next_eps), &next_eps), "muse_pnrn arg7");
    l0_check(zeKernelSetGroupSize(zk, 256, 1, 1), "muse_pnrn setGroupSize");
    ze_group_count_t d{1, 1, 1};
    l0_check(zeCommandListAppendLaunchKernel(cl, zk, &d, nullptr, 0, nullptr), "muse_pnrn launch");
}

void append_muse_decode_prepare_qkv_ctrl_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    bf16* q, bf16* k, const bf16* v,
    const bf16* q_norm, const bf16* k_norm,
    bf16* k_cache, bf16* v_cache,
    const aurex::GraphControl* d_ctrl,
    int num_heads_q, int num_kv_heads, int head_dim,
    int ring_rows, bool is_ring, float eps, float theta) {
    const int is_ring_i = is_ring ? 1 : 0;
    if (head_dim == 128) {
        if (false) {
            actx.sycl_queue().parallel_for(
                sycl::nd_range<1>(sycl::range<1>(16), sycl::range<1>(16)),
                MuseDecodePrepareQkvD128CtrlKernel{
                    nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                    1, 0, 0.0f, 0.0f, 0});
        }
        ze_kernel_handle_t zk = get_or_load_l0_kernel<MuseDecodePrepareQkvD128CtrlKernel>(
            actx, "muse_decode_prep_qkv_d128_ctrl_kv", 13);
        l0_check(zeKernelSetArgumentValue(zk, 0, sizeof(q), &q), "muse_pqkv arg0");
        l0_check(zeKernelSetArgumentValue(zk, 1, sizeof(k), &k), "muse_pqkv arg1");
        l0_check(zeKernelSetArgumentValue(zk, 2, sizeof(v), &v), "muse_pqkv arg2");
        l0_check(zeKernelSetArgumentValue(zk, 3, sizeof(q_norm), &q_norm), "muse_pqkv arg3");
        l0_check(zeKernelSetArgumentValue(zk, 4, sizeof(k_norm), &k_norm), "muse_pqkv arg4");
        l0_check(zeKernelSetArgumentValue(zk, 5, sizeof(k_cache), &k_cache), "muse_pqkv arg5");
        l0_check(zeKernelSetArgumentValue(zk, 6, sizeof(v_cache), &v_cache), "muse_pqkv arg6");
        l0_check(zeKernelSetArgumentValue(zk, 7, sizeof(d_ctrl), &d_ctrl), "muse_pqkv arg7");
        l0_check(zeKernelSetArgumentValue(zk, 8, sizeof(ring_rows), &ring_rows), "muse_pqkv arg8");
        l0_check(zeKernelSetArgumentValue(zk, 9, sizeof(is_ring_i), &is_ring_i), "muse_pqkv arg9");
        l0_check(zeKernelSetArgumentValue(zk, 10, sizeof(eps), &eps), "muse_pqkv arg10");
        l0_check(zeKernelSetArgumentValue(zk, 11, sizeof(theta), &theta), "muse_pqkv arg11");
        l0_check(zeKernelSetArgumentValue(zk, 12, sizeof(num_heads_q), &num_heads_q), "muse_pqkv arg12");
        l0_check(zeKernelSetGroupSize(zk, 16, 1, 1), "muse_pqkv setGroupSize");
        ze_group_count_t d{static_cast<uint32_t>(num_heads_q + num_kv_heads), 1, 1};
        l0_check(zeCommandListAppendLaunchKernel(cl, zk, &d, nullptr, 0, nullptr), "muse_pqkv launch");
        return;
    }

    if (false) {
        actx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(128), sycl::range<1>(128)),
            MuseDecodePrepareQkvGenCtrlKernel{
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                0, 1, 1, 0, 0.0f, 0.0f});
    }
    ze_kernel_handle_t zk = get_or_load_l0_kernel<MuseDecodePrepareQkvGenCtrlKernel>(
        actx, "muse_decode_prep_qkv_gen_ctrl", 14);
    l0_check(zeKernelSetArgumentValue(zk, 0, sizeof(q), &q), "muse_pqkvg arg0");
    l0_check(zeKernelSetArgumentValue(zk, 1, sizeof(k), &k), "muse_pqkvg arg1");
    l0_check(zeKernelSetArgumentValue(zk, 2, sizeof(v), &v), "muse_pqkvg arg2");
    l0_check(zeKernelSetArgumentValue(zk, 3, sizeof(q_norm), &q_norm), "muse_pqkvg arg3");
    l0_check(zeKernelSetArgumentValue(zk, 4, sizeof(k_norm), &k_norm), "muse_pqkvg arg4");
    l0_check(zeKernelSetArgumentValue(zk, 5, sizeof(k_cache), &k_cache), "muse_pqkvg arg5");
    l0_check(zeKernelSetArgumentValue(zk, 6, sizeof(v_cache), &v_cache), "muse_pqkvg arg6");
    l0_check(zeKernelSetArgumentValue(zk, 7, sizeof(d_ctrl), &d_ctrl), "muse_pqkvg arg7");
    l0_check(zeKernelSetArgumentValue(zk, 8, sizeof(num_kv_heads), &num_kv_heads), "muse_pqkvg arg8");
    l0_check(zeKernelSetArgumentValue(zk, 9, sizeof(head_dim), &head_dim), "muse_pqkvg arg9");
    l0_check(zeKernelSetArgumentValue(zk, 10, sizeof(ring_rows), &ring_rows), "muse_pqkvg arg10");
    l0_check(zeKernelSetArgumentValue(zk, 11, sizeof(is_ring_i), &is_ring_i), "muse_pqkvg arg11");
    l0_check(zeKernelSetArgumentValue(zk, 12, sizeof(eps), &eps), "muse_pqkvg arg12");
    l0_check(zeKernelSetArgumentValue(zk, 13, sizeof(theta), &theta), "muse_pqkvg arg13");
    const uint32_t wg = (head_dim > 128) ? 256u : 128u;
    l0_check(zeKernelSetGroupSize(zk, wg, 1, 1), "muse_pqkvg setGroupSize");
    ze_group_count_t d{static_cast<uint32_t>(num_heads_q), 1, 1};
    l0_check(zeCommandListAppendLaunchKernel(cl, zk, &d, nullptr, 0, nullptr), "muse_pqkvg launch");
}

void append_muse_decode_prepare_qkv_batch_ctrl_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    bf16* qkv, int qkv_stride,
    const bf16* q_norm, const bf16* k_norm,
    bf16* const* k_ptrs, bf16* const* v_ptrs,
    const aurex::GraphControl* d_ctrl,
    int batch_size, int num_heads_q, int num_kv_heads,
    int ring_rows, bool is_ring, float eps, float theta) {
    const int is_ring_i = is_ring ? 1 : 0;
    if (false) {
        actx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(16), sycl::range<1>(16)),
            MuseDecodePrepareQkvD128BatchCtrlKernel{
                nullptr, 0, nullptr, nullptr, nullptr, nullptr, nullptr,
                1, 0, 0.0f, 0.0f, 0, 0});
    }
    ze_kernel_handle_t zk = get_or_load_l0_kernel<MuseDecodePrepareQkvD128BatchCtrlKernel>(
        actx, "muse_decode_prep_qkv_d128_batch_ctrl", 13);
    l0_check(zeKernelSetArgumentValue(zk, 0, sizeof(qkv), &qkv), "muse_pqkvb arg0");
    l0_check(zeKernelSetArgumentValue(zk, 1, sizeof(qkv_stride), &qkv_stride), "muse_pqkvb arg1");
    l0_check(zeKernelSetArgumentValue(zk, 2, sizeof(q_norm), &q_norm), "muse_pqkvb arg2");
    l0_check(zeKernelSetArgumentValue(zk, 3, sizeof(k_norm), &k_norm), "muse_pqkvb arg3");
    l0_check(zeKernelSetArgumentValue(zk, 4, sizeof(k_ptrs), &k_ptrs), "muse_pqkvb arg4");
    l0_check(zeKernelSetArgumentValue(zk, 5, sizeof(v_ptrs), &v_ptrs), "muse_pqkvb arg5");
    l0_check(zeKernelSetArgumentValue(zk, 6, sizeof(d_ctrl), &d_ctrl), "muse_pqkvb arg6");
    l0_check(zeKernelSetArgumentValue(zk, 7, sizeof(ring_rows), &ring_rows), "muse_pqkvb arg7");
    l0_check(zeKernelSetArgumentValue(zk, 8, sizeof(is_ring_i), &is_ring_i), "muse_pqkvb arg8");
    l0_check(zeKernelSetArgumentValue(zk, 9, sizeof(eps), &eps), "muse_pqkvb arg9");
    l0_check(zeKernelSetArgumentValue(zk, 10, sizeof(theta), &theta), "muse_pqkvb arg10");
    l0_check(zeKernelSetArgumentValue(zk, 11, sizeof(num_heads_q), &num_heads_q), "muse_pqkvb arg11");
    l0_check(zeKernelSetArgumentValue(zk, 12, sizeof(num_kv_heads), &num_kv_heads), "muse_pqkvb arg12");
    l0_check(zeKernelSetGroupSize(zk, 16, 1, 1), "muse_pqkvb setGroupSize");
    ze_group_count_t d{static_cast<uint32_t>(batch_size * (num_heads_q + num_kv_heads)), 1, 1};
    l0_check(zeCommandListAppendLaunchKernel(cl, zk, &d, nullptr, 0, nullptr), "muse_pqkvb launch");
}

template <bool Pow2Ring>
static void append_attn_ring_split_batch_impl(
    aurex::Context& actx, ze_command_list_handle_t cl,
    const bf16* qkv, int qkv_stride,
    bf16* const* k_ptrs, bf16* const* v_ptrs,
    bf16* out, int out_stride, const bf16* gate,
    float* partials, int partials_stride_f32,
    const aurex::GraphControl* d_ctrl,
    int batch_size, int num_heads, int num_kv_heads,
    int ring_rows, int window) {
    using KS = MuseAttnDecodeRingSplitBatchCtrlKernel<8, Pow2Ring>;
    using KR = MuseAttnDecodeRingSplitReduceBatchKernel<8>;
    const int g_per_row = num_kv_heads * kMuseAttnSplitK;
    if (false) {
        actx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(512), sycl::range<1>(512)),
            KS{nullptr, 0, nullptr, nullptr, nullptr, 0, nullptr, 1, 0, 1, 1.0f});
        actx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(128), sycl::range<1>(128)),
            KR{nullptr, 0, nullptr, nullptr, 0, 0});
    }
    const float scale = 1.0f / std::sqrt(128.0f);
    ze_kernel_handle_t zk = get_or_load_l0_kernel<KS>(
        actx,
        Pow2Ring ? "muse_attn_ring_split_batch_d128_pow2"
                 : "muse_attn_ring_split_batch_d128_generic",
        11);
    l0_check(zeKernelSetArgumentValue(zk, 0, sizeof(qkv), &qkv), "muse_attnb arg0");
    l0_check(zeKernelSetArgumentValue(zk, 1, sizeof(qkv_stride), &qkv_stride), "muse_attnb arg1");
    l0_check(zeKernelSetArgumentValue(zk, 2, sizeof(k_ptrs), &k_ptrs), "muse_attnb arg2");
    l0_check(zeKernelSetArgumentValue(zk, 3, sizeof(v_ptrs), &v_ptrs), "muse_attnb arg3");
    l0_check(zeKernelSetArgumentValue(zk, 4, sizeof(partials), &partials), "muse_attnb arg4");
    l0_check(zeKernelSetArgumentValue(zk, 5, sizeof(partials_stride_f32), &partials_stride_f32), "muse_attnb arg5");
    l0_check(zeKernelSetArgumentValue(zk, 6, sizeof(d_ctrl), &d_ctrl), "muse_attnb arg6");
    l0_check(zeKernelSetArgumentValue(zk, 7, sizeof(ring_rows), &ring_rows), "muse_attnb arg7");
    l0_check(zeKernelSetArgumentValue(zk, 8, sizeof(window), &window), "muse_attnb arg8");
    l0_check(zeKernelSetArgumentValue(zk, 9, sizeof(g_per_row), &g_per_row), "muse_attnb arg9");
    l0_check(zeKernelSetArgumentValue(zk, 10, sizeof(scale), &scale), "muse_attnb arg10");
    l0_check(zeKernelSetGroupSize(zk, 512, 1, 1), "muse_attnb setGroupSize");
    ze_group_count_t d{static_cast<uint32_t>(batch_size * g_per_row), 1, 1};
    l0_check(zeCommandListAppendLaunchKernel(cl, zk, &d, nullptr, 0, nullptr), "muse_attnb launch");
    l0_check(zeCommandListAppendBarrier(cl, nullptr, 0, nullptr), "muse_attnb barrier");

    ze_kernel_handle_t kr = get_or_load_l0_kernel<KR>(
        actx, "muse_attn_ring_split_reduce_batch_d128", 6);
    l0_check(zeKernelSetArgumentValue(kr, 0, sizeof(partials), &partials), "muse_attnrb arg0");
    l0_check(zeKernelSetArgumentValue(kr, 1, sizeof(partials_stride_f32), &partials_stride_f32), "muse_attnrb arg1");
    l0_check(zeKernelSetArgumentValue(kr, 2, sizeof(gate), &gate), "muse_attnrb arg2");
    l0_check(zeKernelSetArgumentValue(kr, 3, sizeof(out), &out), "muse_attnrb arg3");
    l0_check(zeKernelSetArgumentValue(kr, 4, sizeof(out_stride), &out_stride), "muse_attnrb arg4");
    l0_check(zeKernelSetArgumentValue(kr, 5, sizeof(num_heads), &num_heads), "muse_attnrb arg5");
    l0_check(zeKernelSetGroupSize(kr, 128, 1, 1), "muse_attnrb setGroupSize");
    ze_group_count_t dr{static_cast<uint32_t>(batch_size * num_heads), 1, 1};
    l0_check(zeCommandListAppendLaunchKernel(cl, kr, &dr, nullptr, 0, nullptr), "muse_attnrb launch");
}

void append_muse_attention_decode_ring_batch_ctrl_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    const bf16* qkv, int qkv_stride,
    bf16* const* k_ptrs, bf16* const* v_ptrs,
    bf16* out, int out_stride, const bf16* gate,
    float* attn_partials, int partials_stride_f32,
    const aurex::GraphControl* d_ctrl,
    int batch_size, int num_heads, int num_kv_heads,
    int ring_rows, int window) {
    if (ring_rows <= 0 || batch_size <= 0 || num_heads <= 0 || num_kv_heads <= 0 ||
        (num_heads / num_kv_heads) != kMuseAttnSplitK || !attn_partials) {
        throw std::invalid_argument("append_muse_attention_decode_ring_batch_ctrl_l0: invalid shape");
    }
    const bool pow2 = (ring_rows & (ring_rows - 1)) == 0;
    if (pow2) {
        append_attn_ring_split_batch_impl<true>(
            actx, cl, qkv, qkv_stride, k_ptrs, v_ptrs, out, out_stride, gate,
            attn_partials, partials_stride_f32, d_ctrl,
            batch_size, num_heads, num_kv_heads, ring_rows, window);
    } else {
        append_attn_ring_split_batch_impl<false>(
            actx, cl, qkv, qkv_stride, k_ptrs, v_ptrs, out, out_stride, gate,
            attn_partials, partials_stride_f32, d_ctrl,
            batch_size, num_heads, num_kv_heads, ring_rows, window);
    }
}

void append_muse_attention_decode_ring_ctrl_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    const bf16* q, const bf16* k_cache, const bf16* v_cache,
    bf16* out, const bf16* gate,
    float* attn_partials,
    const aurex::GraphControl* d_ctrl,
    int num_heads, int num_kv_heads, int head_dim,
    int ring_rows, int window) {
    if (ring_rows <= 0 || num_heads <= 0 || num_kv_heads <= 0 || (num_heads % num_kv_heads) != 0) {
        throw std::invalid_argument("append_muse_attention_decode_ring_ctrl_l0: invalid shape");
    }
    const bool pow2 = (ring_rows & (ring_rows - 1)) == 0;
    if (head_dim == 128 && (num_heads / num_kv_heads) == kMuseAttnSplitK && attn_partials != nullptr) {
        if (pow2) {
            append_attn_ring_split_impl<8, true>(
                actx, cl, q, k_cache, v_cache, out, gate, attn_partials, d_ctrl,
                num_heads, num_kv_heads, ring_rows, window);
        } else {
            append_attn_ring_split_impl<8, false>(
                actx, cl, q, k_cache, v_cache, out, gate, attn_partials, d_ctrl,
                num_heads, num_kv_heads, ring_rows, window);
        }
        return;
    }
    switch (head_dim) {
        case 32:
            if (pow2) {
                append_attn_ring_ctrl_impl<2, true>(actx, cl, "muse_attn_ring_ctrl_d32_pow2",
                    q, k_cache, v_cache, out, gate, d_ctrl, num_heads, num_kv_heads, ring_rows, window);
            } else {
                append_attn_ring_ctrl_impl<2, false>(actx, cl, "muse_attn_ring_ctrl_d32_generic",
                    q, k_cache, v_cache, out, gate, d_ctrl, num_heads, num_kv_heads, ring_rows, window);
            }
            return;
        case 64:
            if (pow2) {
                append_attn_ring_ctrl_impl<4, true>(actx, cl, "muse_attn_ring_ctrl_d64_pow2",
                    q, k_cache, v_cache, out, gate, d_ctrl, num_heads, num_kv_heads, ring_rows, window);
            } else {
                append_attn_ring_ctrl_impl<4, false>(actx, cl, "muse_attn_ring_ctrl_d64_generic",
                    q, k_cache, v_cache, out, gate, d_ctrl, num_heads, num_kv_heads, ring_rows, window);
            }
            return;
        case 128:
            if (pow2) {
                append_attn_ring_ctrl_impl<8, true>(actx, cl, "muse_attn_ring_ctrl_d128_pow2",
                    q, k_cache, v_cache, out, gate, d_ctrl, num_heads, num_kv_heads, ring_rows, window);
            } else {
                append_attn_ring_ctrl_impl<8, false>(actx, cl, "muse_attn_ring_ctrl_d128_generic",
                    q, k_cache, v_cache, out, gate, d_ctrl, num_heads, num_kv_heads, ring_rows, window);
            }
            return;
        case 256:
            if (pow2) {
                append_attn_ring_ctrl_impl<16, true>(actx, cl, "muse_attn_ring_ctrl_d256_pow2",
                    q, k_cache, v_cache, out, gate, d_ctrl, num_heads, num_kv_heads, ring_rows, window);
            } else {
                append_attn_ring_ctrl_impl<16, false>(actx, cl, "muse_attn_ring_ctrl_d256_generic",
                    q, k_cache, v_cache, out, gate, d_ctrl, num_heads, num_kv_heads, ring_rows, window);
            }
            return;
        default:
            throw std::invalid_argument("append_muse_attention_decode_ring_ctrl_l0: unsupported head_dim");
    }
}

void append_muse_logits_scale_softcap_bf16_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    bf16* logits, int64_t n, float multiplier, float cap) {
    if (n <= 0) return;
    const int use_cap = (cap > 0.0f) ? 1 : 0;
    const bool vec8_ok = ((n & 7) == 0) && ((reinterpret_cast<std::uintptr_t>(logits) & 15u) == 0);
    if (vec8_ok) {
        if (false) {
            actx.sycl_queue().parallel_for(
                sycl::nd_range<1>(sycl::range<1>(256), sycl::range<1>(256)),
                MuseLogitsEpilogueVec8L0Kernel{nullptr, 0, 1.0f, 0.0f, 0});
        }
        const int64_t n8 = n >> 3;
        ze_kernel_handle_t zk = get_or_load_l0_kernel<MuseLogitsEpilogueVec8L0Kernel>(
            actx, "muse_logits_epilogue_vec8_bf16", 5);
        l0_check(zeKernelSetArgumentValue(zk, 0, sizeof(logits), &logits), "muse_epi8 arg0");
        l0_check(zeKernelSetArgumentValue(zk, 1, sizeof(n8), &n8), "muse_epi8 arg1");
        l0_check(zeKernelSetArgumentValue(zk, 2, sizeof(multiplier), &multiplier), "muse_epi8 arg2");
        l0_check(zeKernelSetArgumentValue(zk, 3, sizeof(cap), &cap), "muse_epi8 arg3");
        l0_check(zeKernelSetArgumentValue(zk, 4, sizeof(use_cap), &use_cap), "muse_epi8 arg4");
        const uint32_t wg = 256;
        const uint32_t wgs = static_cast<uint32_t>((n8 + wg - 1) / wg);
        l0_check(zeKernelSetGroupSize(zk, wg, 1, 1), "muse_epi8 setGroupSize");
        ze_group_count_t d{wgs, 1, 1};
        l0_check(zeCommandListAppendLaunchKernel(cl, zk, &d, nullptr, 0, nullptr), "muse_epi8 launch");
        return;
    }

    if (false) {
        actx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(256), sycl::range<1>(256)),
            MuseLogitsEpilogueScalarL0Kernel{nullptr, 0, 1.0f, 0.0f, 0});
    }
    ze_kernel_handle_t zk = get_or_load_l0_kernel<MuseLogitsEpilogueScalarL0Kernel>(
        actx, "muse_logits_epilogue_scalar_bf16", 5);
    l0_check(zeKernelSetArgumentValue(zk, 0, sizeof(logits), &logits), "muse_epis arg0");
    l0_check(zeKernelSetArgumentValue(zk, 1, sizeof(n), &n), "muse_epis arg1");
    l0_check(zeKernelSetArgumentValue(zk, 2, sizeof(multiplier), &multiplier), "muse_epis arg2");
    l0_check(zeKernelSetArgumentValue(zk, 3, sizeof(cap), &cap), "muse_epis arg3");
    l0_check(zeKernelSetArgumentValue(zk, 4, sizeof(use_cap), &use_cap), "muse_epis arg4");
    const uint32_t wg = 256;
    const uint32_t wgs = static_cast<uint32_t>((n + wg - 1) / wg);
    l0_check(zeKernelSetGroupSize(zk, wg, 1, 1), "muse_epis setGroupSize");
    ze_group_count_t d{wgs, 1, 1};
    l0_check(zeCommandListAppendLaunchKernel(cl, zk, &d, nullptr, 0, nullptr), "muse_epis launch");
}

namespace {

template <bool Pow2Ring, bool IsRing>
struct MuseAttnVerifyGqa16Stage1Kernel {
    static constexpr int kLanes = 16;
    static constexpr int kHeadDim = 128;
    static constexpr int kDPerLane = 8;
    static constexpr int kQChunk = 2;
    static constexpr int kHeadsPerKv = 16;
    static constexpr int kSplitK = kMuseAttnVerifySplitK;
    static constexpr int kWg = kHeadsPerKv * kLanes; // 256 threads = 16 subgroups sharing 1 KV head

    const bf16* q_ptr;
    const bf16* k_cache;
    const bf16* v_cache;
    float* partial_o;
    float* partial_m;
    float* partial_l;
    int rows;
    int start_pos;
    int num_heads;
    int num_kv_heads;
    int cache_rows;
    int window;
    float scale_log2e;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> item) const {
        const auto sg = item.get_sub_group();
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int gid = static_cast<int>(item.get_group(0));

        const int split = gid % kSplitK;
        const int rest = gid / kSplitK;
        const int kv_h = rest % num_kv_heads;
        const int q_chunk_idx = rest / num_kv_heads;
        const int q_base = q_chunk_idx * kQChunk;
        const int q_cnt = (q_base + kQChunk <= rows) ? kQChunk : (rows - q_base);
        const int head = kv_h * kHeadsPerKv + sg_id;
        const int d_base = lane * kDPerLane;

        const int q_pos0 = start_pos + q_base;
        const int q_pos1 = q_pos0 + 1;
        const int first_pos = (window > 0 && q_pos0 - window + 1 > 0) ? (q_pos0 - window + 1) : 0;
        const int end_pos = start_pos + q_base + q_cnt;
        const int total_vis = end_pos - first_pos;
        const int chunk = (total_vis + kSplitK - 1) / kSplitK;
        const int t_beg = split * chunk;
        const int t_end = (t_beg + chunk < total_vis) ? (t_beg + chunk) : total_vis;

        const size_t ml_stride = static_cast<size_t>(num_heads) * kSplitK;
        if (t_beg >= t_end) {
            if (lane == 0) {
                for (int qi = 0; qi < q_cnt; ++qi) {
                    const size_t ml_idx = static_cast<size_t>(q_base + qi) * ml_stride +
                                          static_cast<size_t>(head) * kSplitK + split;
                    partial_m[ml_idx] = -1.0e30f;
                    partial_l[ml_idx] = 0.0f;
                }
            }
            return;
        }

        using vec8 = sycl::vec<bf16, 8>;
        vec8 q_bf0 = *reinterpret_cast<const vec8*>(
            q_ptr + (static_cast<size_t>(q_base) * num_heads + head) * kHeadDim + d_base);
        vec8 q_bf1{};
        if (q_cnt > 1) {
            q_bf1 = *reinterpret_cast<const vec8*>(
                q_ptr + (static_cast<size_t>(q_base + 1) * num_heads + head) * kHeadDim + d_base);
        }
        float acc0[kDPerLane];
        float acc1[kDPerLane];
        #pragma unroll
        for (int e = 0; e < kDPerLane; ++e) { acc0[e] = 0.0f; acc1[e] = 0.0f; }
        float m0 = -1.0e30f, l0 = 0.0f;
        float m1 = -1.0e30f, l1 = 0.0f;

        const bf16* k_head = k_cache + static_cast<size_t>(kv_h) * cache_rows * kHeadDim + d_base;
        const bf16* v_head = v_cache + static_cast<size_t>(kv_h) * cache_rows * kHeadDim + d_base;
        const int mask = cache_rows - 1;
        int slot = IsRing
            ? (Pow2Ring ? ((first_pos + t_beg) & mask) : ((first_pos + t_beg) % cache_rows))
            : (first_pos + t_beg);

        const int win_min1 = (window > 0) ? (q_pos1 - window + 1) : 0;
        for (int t = t_beg; t < t_end; ++t) {
            const int k_pos = first_pos + t;
            const vec8 kv = *reinterpret_cast<const vec8*>(k_head + static_cast<size_t>(slot) * kHeadDim);
            const vec8 vv = *reinterpret_cast<const vec8*>(v_head + static_cast<size_t>(slot) * kHeadDim);

            if (k_pos <= q_pos0) {
                float dot0 = 0.0f;
                #pragma unroll
                for (int e = 0; e < kDPerLane; ++e) {
                    dot0 = sycl::fma(static_cast<float>(q_bf0[e]), static_cast<float>(kv[e]), dot0);
                }
                const float s0 = sycl::reduce_over_group(sg, dot0, sycl::plus<float>{}) * scale_log2e;
                if (s0 > m0) {
                    const float eo = (m0 <= -1.0e20f) ? 0.0f : sycl::native::exp2(m0 - s0);
                    l0 = l0 * eo + 1.0f;
                    #pragma unroll
                    for (int e = 0; e < kDPerLane; ++e) acc0[e] = sycl::fma(acc0[e], eo, static_cast<float>(vv[e]));
                    m0 = s0;
                } else {
                    const float ec = sycl::native::exp2(s0 - m0);
                    l0 += ec;
                    #pragma unroll
                    for (int e = 0; e < kDPerLane; ++e) acc0[e] = sycl::fma(ec, static_cast<float>(vv[e]), acc0[e]);
                }
            }
            if (q_cnt > 1 && k_pos >= win_min1 && k_pos <= q_pos1) {
                float dot1 = 0.0f;
                #pragma unroll
                for (int e = 0; e < kDPerLane; ++e) {
                    dot1 = sycl::fma(static_cast<float>(q_bf1[e]), static_cast<float>(kv[e]), dot1);
                }
                const float s1 = sycl::reduce_over_group(sg, dot1, sycl::plus<float>{}) * scale_log2e;
                if (s1 > m1) {
                    const float eo = (m1 <= -1.0e20f) ? 0.0f : sycl::native::exp2(m1 - s1);
                    l1 = l1 * eo + 1.0f;
                    #pragma unroll
                    for (int e = 0; e < kDPerLane; ++e) acc1[e] = sycl::fma(acc1[e], eo, static_cast<float>(vv[e]));
                    m1 = s1;
                } else {
                    const float ec = sycl::native::exp2(s1 - m1);
                    l1 += ec;
                    #pragma unroll
                    for (int e = 0; e < kDPerLane; ++e) acc1[e] = sycl::fma(ec, static_cast<float>(vv[e]), acc1[e]);
                }
            }

            if constexpr (IsRing) {
                if constexpr (Pow2Ring) {
                    slot = (slot + 1) & mask;
                } else {
                    slot += 1;
                    if (slot == cache_rows) slot = 0;
                }
            } else {
                slot += 1;
            }
        }

        const size_t ml_idx0 = static_cast<size_t>(q_base) * ml_stride +
                               static_cast<size_t>(head) * kSplitK + split;
        if (lane == 0) {
            partial_m[ml_idx0] = m0;
            partial_l[ml_idx0] = l0;
        }
        sycl::vec<float, 8> out0;
        #pragma unroll
        for (int e = 0; e < kDPerLane; ++e) out0[e] = acc0[e];
        *reinterpret_cast<sycl::vec<float, 8>*>(partial_o + ml_idx0 * kHeadDim + d_base) = out0;

        if (q_cnt > 1) {
            const size_t ml_idx1 = static_cast<size_t>(q_base + 1) * ml_stride +
                                   static_cast<size_t>(head) * kSplitK + split;
            if (lane == 0) {
                partial_m[ml_idx1] = m1;
                partial_l[ml_idx1] = l1;
            }
            sycl::vec<float, 8> out1;
            #pragma unroll
            for (int e = 0; e < kDPerLane; ++e) out1[e] = acc1[e];
            *reinterpret_cast<sycl::vec<float, 8>*>(partial_o + ml_idx1 * kHeadDim + d_base) = out1;
        }
    }
};

struct MuseAttnVerifyGqa16Stage2Kernel {
    static constexpr int kLanes = 16;
    static constexpr int kHeadDim = 128;
    static constexpr int kDPerLane = 8;
    static constexpr int kSplitK = kMuseAttnVerifySplitK;
    static constexpr int kSgsPerWg = 8;
    static constexpr int kWg = kSgsPerWg * kLanes;

    const float* partial_o;
    const float* partial_m;
    const float* partial_l;
    const bf16* gate_ptr;
    bf16* out_ptr;
    int total_qh;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> item) const {
        const auto sg = item.get_sub_group();
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int qh = static_cast<int>(item.get_group(0)) * kSgsPerWg + sg_id;
        if (qh >= total_qh) return;

        const size_t base_ml = static_cast<size_t>(qh) * kSplitK;
        const float m_s = partial_m[base_ml + lane];
        const float l_s = partial_l[base_ml + lane];
        const float g_max = sycl::reduce_over_group(
            sg, (l_s > 0.0f) ? m_s : -1.0e30f, sycl::maximum<float>{});
        const float alpha_s = (l_s > 0.0f) ? sycl::native::exp2(m_s - g_max) : 0.0f;
        const float g_l = sycl::reduce_over_group(sg, l_s * alpha_s, sycl::plus<float>{});
        const float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;

        const int d_base = lane * kDPerLane;
        float acc[kDPerLane];
        #pragma unroll
        for (int e = 0; e < kDPerLane; ++e) acc[e] = 0.0f;

        for (int s = 0; s < kSplitK; ++s) {
            const float ws = sycl::group_broadcast(sg, alpha_s, s);
            if (ws > 0.0f) {
                const auto ov = *reinterpret_cast<const sycl::vec<float, 8>*>(
                    partial_o + (base_ml + s) * kHeadDim + d_base);
                #pragma unroll
                for (int e = 0; e < kDPerLane; ++e) {
                    acc[e] = sycl::fma(ov[e], ws, acc[e]);
                }
            }
        }

        const size_t out_off = static_cast<size_t>(qh) * kHeadDim + d_base;
        sycl::vec<bf16, 8> out_v;
        if (gate_ptr) {
            const auto gv = *reinterpret_cast<const sycl::vec<bf16, 8>*>(gate_ptr + out_off);
            #pragma unroll
            for (int e = 0; e < kDPerLane; ++e) {
                const float g = static_cast<float>(gv[e]);
                const float sig = 1.0f / (1.0f + sycl::native::exp(-g));
                out_v[e] = bf16((acc[e] * inv_l) * sig);
            }
        } else {
            #pragma unroll
            for (int e = 0; e < kDPerLane; ++e) {
                out_v[e] = bf16(acc[e] * inv_l);
            }
        }
        *reinterpret_cast<sycl::vec<bf16, 8>*>(out_ptr + out_off) = out_v;
    }
};

} // namespace

bool attention_verify_gqa16_bf16(
    sycl::queue& q,
    const bf16* q_ptr,
    const bf16* k_cache,
    const bf16* v_cache,
    const bf16* gate_ptr,
    bf16* out_ptr,
    float* partials,
    int rows,
    int start_pos,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int cache_rows,
    int window,
    bool is_ring) {
    if (!q_ptr || !k_cache || !v_cache || !out_ptr || !partials) return false;
    if (rows < 2 || rows > 16 || head_dim != 128 || num_kv_heads <= 0) return false;
    if (num_heads != num_kv_heads * 16) return false;
    if (cache_rows <= 0 || start_pos < 0) return false;
    if (!is_ring && start_pos + rows > cache_rows) return false;
    if (is_ring && window > 0 && rows > cache_rows) return false;

    const size_t total_qh = static_cast<size_t>(rows) * static_cast<size_t>(num_heads);
    const size_t po_elems = total_qh * kMuseAttnVerifySplitK * 128u;
    const size_t pm_elems = total_qh * kMuseAttnVerifySplitK;
    float* partial_o = partials;
    float* partial_m = partials + po_elems;
    float* partial_l = partial_m + pm_elems;

    constexpr float kLog2e = 1.4426950408889634f;
    const float scale_log2e = (1.0f / std::sqrt(128.0f)) * kLog2e;
    const int q_chunks = (rows + 1) / 2;
    const size_t wgs1 = static_cast<size_t>(q_chunks) * static_cast<size_t>(num_kv_heads) * kMuseAttnVerifySplitK;
    const auto ndr1 = sycl::nd_range<1>(sycl::range<1>(wgs1 * 256u), sycl::range<1>(256u));
    const bool pow2 = is_ring && ((cache_rows & (cache_rows - 1)) == 0);

    if (is_ring) {
        if (pow2) {
            q.parallel_for(ndr1, MuseAttnVerifyGqa16Stage1Kernel<true, true>{
                q_ptr, k_cache, v_cache, partial_o, partial_m, partial_l,
                rows, start_pos, num_heads, num_kv_heads, cache_rows, window, scale_log2e});
        } else {
            q.parallel_for(ndr1, MuseAttnVerifyGqa16Stage1Kernel<false, true>{
                q_ptr, k_cache, v_cache, partial_o, partial_m, partial_l,
                rows, start_pos, num_heads, num_kv_heads, cache_rows, window, scale_log2e});
        }
    } else {
        q.parallel_for(ndr1, MuseAttnVerifyGqa16Stage1Kernel<false, false>{
            q_ptr, k_cache, v_cache, partial_o, partial_m, partial_l,
            rows, start_pos, num_heads, num_kv_heads, cache_rows, window, scale_log2e});
    }

    const size_t wgs2 = (total_qh + MuseAttnVerifyGqa16Stage2Kernel::kSgsPerWg - 1) /
                        MuseAttnVerifyGqa16Stage2Kernel::kSgsPerWg;
    const auto ndr2 = sycl::nd_range<1>(
        sycl::range<1>(wgs2 * MuseAttnVerifyGqa16Stage2Kernel::kWg),
        sycl::range<1>(MuseAttnVerifyGqa16Stage2Kernel::kWg));
    q.parallel_for(ndr2, MuseAttnVerifyGqa16Stage2Kernel{
        partial_o, partial_m, partial_l, gate_ptr, out_ptr, static_cast<int>(total_qh)});
    return true;
}

// =========================================================================
// C1k: Multi-row Level Zero Verify Kernels (rows in [2..16])
// =========================================================================
namespace {

struct MuseRmsNormRowsL0Kernel {
    const bf16* x;
    const bf16* w;
    bf16* out;
    int H;
    float eps;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> item) const {
        const size_t row = item.get_group(0);
        const size_t roff = row * static_cast<size_t>(H);
        const bf16* xr = x + roff;
        bf16* or_ = out + roff;

        auto grp = item.get_group();
        auto sg = item.get_sub_group();
        auto smem = sycl::ext::oneapi::group_local_memory_for_overwrite<float[16]>(grp);
        const int lid = static_cast<int>(item.get_local_id(0));
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int sg_lane = static_cast<int>(sg.get_local_linear_id());

        using vec8_t = sycl::vec<bf16, 8>;
        const int n8 = H >> 3;
        const auto* x8 = reinterpret_cast<const vec8_t*>(xr);
        const auto* w8 = w ? reinterpret_cast<const vec8_t*>(w) : nullptr;
        auto* o8 = reinterpret_cast<vec8_t*>(or_);
        float sum_sq = 0.0f;
        if (n8 <= 1024) {
            constexpr int kMaxV = 4;
            vec8_t xv_reg[kMaxV];
            #pragma unroll
            for (int t = 0; t < kMaxV; ++t) {
                const int i = lid + t * 256;
                if (i < n8) {
                    xv_reg[t] = x8[i];
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const float f = static_cast<float>(xv_reg[t][k]);
                        sum_sq = sycl::fma(f, f, sum_sq);
                    }
                }
            }
            sum_sq = sycl::reduce_over_group(sg, sum_sq, sycl::plus<float>());
            if (sg_lane == 0) (*smem)[sg_id] = sum_sq;
            item.barrier(sycl::access::fence_space::local_space);
            if (sg_id == 0) {
                const float total = sycl::reduce_over_group(sg, (*smem)[sg_lane], sycl::plus<float>());
                if (sg_lane == 0) (*smem)[0] = sycl::rsqrt(total / static_cast<float>(H) + eps);
            }
            item.barrier(sycl::access::fence_space::local_space);
            const float inv_rms = (*smem)[0];
            #pragma unroll
            for (int t = 0; t < kMaxV; ++t) {
                const int i = lid + t * 256;
                if (i < n8) {
                    vec8_t ov;
                    if (w8) {
                        const vec8_t wv = w8[i];
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) ov[k] = bf16(static_cast<float>(xv_reg[t][k]) * inv_rms * static_cast<float>(wv[k]));
                    } else {
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) ov[k] = bf16(static_cast<float>(xv_reg[t][k]) * inv_rms);
                    }
                    o8[i] = ov;
                }
            }
            return;
        }
        for (int i = lid; i < n8; i += 256) {
            const vec8_t v = x8[i];
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float f = static_cast<float>(v[k]);
                sum_sq = sycl::fma(f, f, sum_sq);
            }
        }
        sum_sq = sycl::reduce_over_group(sg, sum_sq, sycl::plus<float>());
        if (sg_lane == 0) (*smem)[sg_id] = sum_sq;
        item.barrier(sycl::access::fence_space::local_space);
        if (sg_id == 0) {
            const float total = sycl::reduce_over_group(sg, (*smem)[sg_lane], sycl::plus<float>());
            if (sg_lane == 0) (*smem)[0] = sycl::rsqrt(total / static_cast<float>(H) + eps);
        }
        item.barrier(sycl::access::fence_space::local_space);
        const float inv_rms = (*smem)[0];
        for (int i = lid; i < n8; i += 256) {
            const vec8_t v = x8[i];
            vec8_t ov;
            if (w8) {
                const vec8_t wv = w8[i];
                #pragma unroll
                for (int k = 0; k < 8; ++k) ov[k] = bf16(static_cast<float>(v[k]) * inv_rms * static_cast<float>(wv[k]));
            } else {
                #pragma unroll
                for (int k = 0; k < 8; ++k) ov[k] = bf16(static_cast<float>(v[k]) * inv_rms);
            }
            o8[i] = ov;
        }
    }
};

struct MusePostNormResidualRowsL0Kernel {
    bf16* hidden;
    const bf16* sublayer;
    const bf16* w;
    int H;
    float eps;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> item) const {
        const size_t row = item.get_group(0);
        const size_t roff = row * static_cast<size_t>(H);
        bf16* hr = hidden + roff;
        const bf16* sr = sublayer + roff;

        auto grp = item.get_group();
        auto sg = item.get_sub_group();
        auto smem = sycl::ext::oneapi::group_local_memory_for_overwrite<float[16]>(grp);
        const int lid = static_cast<int>(item.get_local_id(0));
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int sg_lane = static_cast<int>(sg.get_local_linear_id());

        using vec8_t = sycl::vec<bf16, 8>;
        const int n8 = H >> 3;
        auto* h8 = reinterpret_cast<vec8_t*>(hr);
        const auto* s8 = reinterpret_cast<const vec8_t*>(sr);
        const auto* w8 = reinterpret_cast<const vec8_t*>(w);
        float sum_sq = 0.0f;
        if (n8 <= 1024) {
            constexpr int kMaxV = 4;
            vec8_t sv_reg[kMaxV];
            #pragma unroll
            for (int t = 0; t < kMaxV; ++t) {
                const int i = lid + t * 256;
                if (i < n8) {
                    sv_reg[t] = s8[i];
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const float f = static_cast<float>(sv_reg[t][k]);
                        sum_sq = sycl::fma(f, f, sum_sq);
                    }
                }
            }
            sum_sq = sycl::reduce_over_group(sg, sum_sq, sycl::plus<float>());
            if (sg_lane == 0) (*smem)[sg_id] = sum_sq;
            item.barrier(sycl::access::fence_space::local_space);
            if (sg_id == 0) {
                const float total = sycl::reduce_over_group(sg, (*smem)[sg_lane], sycl::plus<float>());
                if (sg_lane == 0) (*smem)[0] = sycl::rsqrt(total / static_cast<float>(H) + eps);
            }
            item.barrier(sycl::access::fence_space::local_space);
            const float inv_rms = (*smem)[0];
            #pragma unroll
            for (int t = 0; t < kMaxV; ++t) {
                const int i = lid + t * 256;
                if (i < n8) {
                    const vec8_t hv = h8[i];
                    const vec8_t wv = w8[i];
                    vec8_t ov;
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const bf16 nrm = bf16(static_cast<float>(sv_reg[t][k]) * inv_rms * static_cast<float>(wv[k]));
                        ov[k] = bf16(static_cast<float>(hv[k]) + static_cast<float>(nrm));
                    }
                    h8[i] = ov;
                }
            }
            return;
        }
        for (int i = lid; i < n8; i += 256) {
            const vec8_t v = s8[i];
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float f = static_cast<float>(v[k]);
                sum_sq = sycl::fma(f, f, sum_sq);
            }
        }
        sum_sq = sycl::reduce_over_group(sg, sum_sq, sycl::plus<float>());
        if (sg_lane == 0) (*smem)[sg_id] = sum_sq;
        item.barrier(sycl::access::fence_space::local_space);
        if (sg_id == 0) {
            const float total = sycl::reduce_over_group(sg, (*smem)[sg_lane], sycl::plus<float>());
            if (sg_lane == 0) (*smem)[0] = sycl::rsqrt(total / static_cast<float>(H) + eps);
        }
        item.barrier(sycl::access::fence_space::local_space);
        const float inv_rms = (*smem)[0];
        for (int i = lid; i < n8; i += 256) {
            const vec8_t hv = h8[i];
            const vec8_t sv = s8[i];
            const vec8_t wv = w8[i];
            vec8_t ov;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const bf16 nrm = bf16(static_cast<float>(sv[k]) * inv_rms * static_cast<float>(wv[k]));
                ov[k] = bf16(static_cast<float>(hv[k]) + static_cast<float>(nrm));
            }
            h8[i] = ov;
        }
    }
};

struct MusePostNormResidualAndRmsNormQuantS8RowsL0Kernel {
    bf16* hidden;
    const bf16* sublayer;
    const bf16* post_w;
    const bf16* next_w;
    bf16* norm_out;     // optional: may be nullptr when caller consumes s8_out only
    int8_t* s8_out;
    float* row_scales;
    int H;
    float post_eps;
    float next_eps;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> item) const {
        const size_t row = item.get_group(0);
        const size_t roff = row * static_cast<size_t>(H);
        bf16* hr = hidden + roff;
        const bf16* sr = sublayer + roff;
        bf16* or_ = norm_out ? (norm_out + roff) : nullptr;
        int8_t* qr = s8_out + roff;

        auto grp = item.get_group();
        auto sg = item.get_sub_group();
        auto smem = sycl::ext::oneapi::group_local_memory_for_overwrite<float[16]>(grp);
        const int lid = static_cast<int>(item.get_local_id(0));
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int sg_lane = static_cast<int>(sg.get_local_linear_id());

        auto wg_rsqrt = [&](float sum_sq, float eps) -> float {
            sum_sq = sycl::reduce_over_group(sg, sum_sq, sycl::plus<float>());
            if (sg_lane == 0) (*smem)[sg_id] = sum_sq;
            item.barrier(sycl::access::fence_space::local_space);
            if (sg_id == 0) {
                const float total = sycl::reduce_over_group(sg, (*smem)[sg_lane], sycl::plus<float>());
                if (sg_lane == 0) (*smem)[0] = sycl::rsqrt(total / static_cast<float>(H) + eps);
            }
            item.barrier(sycl::access::fence_space::local_space);
            return (*smem)[0];
        };

        auto wg_max = [&](float v) -> float {
            v = sycl::reduce_over_group(sg, v, sycl::maximum<float>());
            if (sg_lane == 0) (*smem)[sg_id] = v;
            item.barrier(sycl::access::fence_space::local_space);
            if (sg_id == 0) {
                const float total = sycl::reduce_over_group(sg, (*smem)[sg_lane], sycl::maximum<float>());
                if (sg_lane == 0) (*smem)[0] = total;
            }
            item.barrier(sycl::access::fence_space::local_space);
            return (*smem)[0];
        };

        using vec8_t = sycl::vec<bf16, 8>;
        using vec8_i8_t = sycl::vec<int8_t, 8>;
        const int n8 = H >> 3;
        auto* h8 = reinterpret_cast<vec8_t*>(hr);
        const auto* s8 = reinterpret_cast<const vec8_t*>(sr);
        const auto* pw8 = reinterpret_cast<const vec8_t*>(post_w);
        const auto* nw8 = reinterpret_cast<const vec8_t*>(next_w);
        auto* o8 = or_ ? reinterpret_cast<vec8_t*>(or_) : nullptr;
        auto* q8 = reinterpret_cast<vec8_i8_t*>(qr);

        constexpr int kMaxV = 4; // supports H <= 8192 (Muse-Glimmer H=6656 -> n8=832)
        vec8_t sv_reg[kMaxV];
        vec8_t hv_reg[kMaxV];
        vec8_t ov_reg[kMaxV];
        float sum_s = 0.0f;
        #pragma unroll
        for (int t = 0; t < kMaxV; ++t) {
            const int i = lid + t * 256;
            if (i < n8) {
                sv_reg[t] = s8[i];
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const float f = static_cast<float>(sv_reg[t][k]);
                    sum_s = sycl::fma(f, f, sum_s);
                }
            }
        }
        const float inv_post = wg_rsqrt(sum_s, post_eps);
        float sum_h = 0.0f;
        #pragma unroll
        for (int t = 0; t < kMaxV; ++t) {
            const int i = lid + t * 256;
            if (i < n8) {
                const vec8_t hv = h8[i];
                const vec8_t pw = pw8[i];
                vec8_t nh;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const bf16 nrm = bf16(static_cast<float>(sv_reg[t][k]) * inv_post * static_cast<float>(pw[k]));
                    const bf16 res = bf16(static_cast<float>(hv[k]) + static_cast<float>(nrm));
                    nh[k] = res;
                    const float f = static_cast<float>(res);
                    sum_h = sycl::fma(f, f, sum_h);
                }
                hv_reg[t] = nh;
                h8[i] = nh;
            }
        }
        const float inv_next = wg_rsqrt(sum_h, next_eps);
        float local_max = 0.0f;
        #pragma unroll
        for (int t = 0; t < kMaxV; ++t) {
            const int i = lid + t * 256;
            if (i < n8) {
                const vec8_t nw = nw8[i];
                vec8_t ov;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const bf16 y = bf16(static_cast<float>(hv_reg[t][k]) * inv_next * static_cast<float>(nw[k]));
                    ov[k] = y;
                    const float af = sycl::fabs(static_cast<float>(y));
                    local_max = (af > local_max) ? af : local_max;
                }
                ov_reg[t] = ov;
                if (o8) o8[i] = ov;
            }
        }
        const float row_max = wg_max(local_max);
        const float scale = (row_max > 0.0f) ? (row_max / 127.0f) : 1.0f;
        const float inv_scale = (row_max > 0.0f) ? (127.0f / row_max) : 0.0f;
        if (lid == 0) row_scales[row] = scale;
        #pragma unroll
        for (int t = 0; t < kMaxV; ++t) {
            const int i = lid + t * 256;
            if (i < n8) {
                vec8_i8_t qv;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    float q = sycl::rint(static_cast<float>(ov_reg[t][k]) * inv_scale);
                    q = sycl::fmin(sycl::fmax(q, -127.0f), 127.0f);
                    qv[k] = static_cast<int8_t>(static_cast<int32_t>(q));
                }
                q8[i] = qv;
            }
        }
    }
};

struct MusePostNormResidualAndRmsNormRowsL0Kernel {
    bf16* hidden;
    const bf16* sublayer;
    const bf16* post_w;
    const bf16* next_w;
    bf16* norm_out;
    int H;
    float post_eps;
    float next_eps;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> item) const {
        const size_t row = item.get_group(0);
        const size_t roff = row * static_cast<size_t>(H);
        bf16* hr = hidden + roff;
        const bf16* sr = sublayer + roff;
        bf16* or_ = norm_out + roff;

        auto grp = item.get_group();
        auto sg = item.get_sub_group();
        auto smem = sycl::ext::oneapi::group_local_memory_for_overwrite<float[16]>(grp);
        const int lid = static_cast<int>(item.get_local_id(0));
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int sg_lane = static_cast<int>(sg.get_local_linear_id());

        auto wg_rsqrt = [&](float sum_sq, float eps) -> float {
            sum_sq = sycl::reduce_over_group(sg, sum_sq, sycl::plus<float>());
            if (sg_lane == 0) (*smem)[sg_id] = sum_sq;
            item.barrier(sycl::access::fence_space::local_space);
            if (sg_id == 0) {
                const float total = sycl::reduce_over_group(sg, (*smem)[sg_lane], sycl::plus<float>());
                if (sg_lane == 0) (*smem)[0] = sycl::rsqrt(total / static_cast<float>(H) + eps);
            }
            item.barrier(sycl::access::fence_space::local_space);
            return (*smem)[0];
        };

        using vec8_t = sycl::vec<bf16, 8>;
        const int n8 = H >> 3;
        auto* h8 = reinterpret_cast<vec8_t*>(hr);
        const auto* s8 = reinterpret_cast<const vec8_t*>(sr);
        const auto* pw8 = reinterpret_cast<const vec8_t*>(post_w);
        const auto* nw8 = reinterpret_cast<const vec8_t*>(next_w);
        auto* o8 = reinterpret_cast<vec8_t*>(or_);

        if (n8 <= 1024) {
            constexpr int kMaxV = 4;
            vec8_t sv_reg[kMaxV];
            vec8_t hv_reg[kMaxV];
            float sum_s = 0.0f;
            #pragma unroll
            for (int t = 0; t < kMaxV; ++t) {
                const int i = lid + t * 256;
                if (i < n8) {
                    sv_reg[t] = s8[i];
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const float f = static_cast<float>(sv_reg[t][k]);
                        sum_s = sycl::fma(f, f, sum_s);
                    }
                }
            }
            const float inv_post = wg_rsqrt(sum_s, post_eps);
            float sum_h = 0.0f;
            #pragma unroll
            for (int t = 0; t < kMaxV; ++t) {
                const int i = lid + t * 256;
                if (i < n8) {
                    const vec8_t hv = h8[i];
                    const vec8_t pw = pw8[i];
                    vec8_t nh;
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const bf16 nrm = bf16(static_cast<float>(sv_reg[t][k]) * inv_post * static_cast<float>(pw[k]));
                        const bf16 res = bf16(static_cast<float>(hv[k]) + static_cast<float>(nrm));
                        nh[k] = res;
                        const float f = static_cast<float>(res);
                        sum_h = sycl::fma(f, f, sum_h);
                    }
                    hv_reg[t] = nh;
                    h8[i] = nh;
                }
            }
            const float inv_next = wg_rsqrt(sum_h, next_eps);
            #pragma unroll
            for (int t = 0; t < kMaxV; ++t) {
                const int i = lid + t * 256;
                if (i < n8) {
                    const vec8_t nw = nw8[i];
                    vec8_t ov;
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        ov[k] = bf16(static_cast<float>(hv_reg[t][k]) * inv_next * static_cast<float>(nw[k]));
                    }
                    o8[i] = ov;
                }
            }
            return;
        }
        float sum_s = 0.0f;
        for (int i = lid; i < n8; i += 256) {
            const vec8_t sv = s8[i];
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float f = static_cast<float>(sv[k]);
                sum_s = sycl::fma(f, f, sum_s);
            }
        }
        const float inv_post = wg_rsqrt(sum_s, post_eps);
        float sum_h = 0.0f;
        for (int i = lid; i < n8; i += 256) {
            const vec8_t hv = h8[i];
            const vec8_t sv = s8[i];
            const vec8_t pw = pw8[i];
            vec8_t nh;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const bf16 nrm = bf16(static_cast<float>(sv[k]) * inv_post * static_cast<float>(pw[k]));
                const bf16 res = bf16(static_cast<float>(hv[k]) + static_cast<float>(nrm));
                nh[k] = res;
                const float f = static_cast<float>(res);
                sum_h = sycl::fma(f, f, sum_h);
            }
            h8[i] = nh;
        }
        const float inv_next = wg_rsqrt(sum_h, next_eps);
        for (int i = lid; i < n8; i += 256) {
            const vec8_t hv = h8[i];
            const vec8_t nw = nw8[i];
            vec8_t ov;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                ov[k] = bf16(static_cast<float>(hv[k]) * inv_next * static_cast<float>(nw[k]));
            }
            o8[i] = ov;
        }
    }
};

struct MuseVerifyPrepareQkvD128CtrlKernel {
    const bf16* qkv_rows;
    bf16* q_out;
    const bf16* q_norm;
    const bf16* k_norm;
    bf16* k_cache;
    bf16* v_cache;
    const aurex::GraphControl* d_ctrl;
    const MuseTreeVerifyCtrl* d_tree;
    int ring_rows;
    int is_ring;
    float eps;
    float theta;
    int num_heads_q;
    int num_kv_heads;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> item) const {
        using vec4 = sycl::vec<bf16, 4>;
        constexpr int kD = 128;
        constexpr int kHalf = 64;
        const int gid = static_cast<int>(item.get_group(0));
        const int per_row_groups = num_heads_q + num_kv_heads;
        const int row = gid / per_row_groups;
        const int local_g = gid - row * per_row_groups;
        const bool is_kv_group = (local_g >= num_heads_q);
        const int head = is_kv_group ? (local_g - num_heads_q) : local_g;
        const int lid = static_cast<int>(item.get_local_id(0));
        const auto sg = item.get_sub_group();

        const int q_dim = num_heads_q * kD;
        const int kv_dim = num_kv_heads * kD;
        const int qkv_stride = q_dim + 2 * kv_dim;
        const bf16* row_qkv = qkv_rows + static_cast<size_t>(row) * qkv_stride;

        const int pos = d_ctrl->step + row;
        const int slot = is_ring
            ? (((ring_rows & (ring_rows - 1)) == 0) ? (pos & (ring_rows - 1)) : (pos % ring_rows))
            : pos;
        const int rope_pos = (d_tree != nullptr && d_tree->active != 0u)
            ? (d_ctrl->step + static_cast<int>(d_tree->depth[row])) : pos;
        const float pos_val = static_cast<float>(rope_pos);
        const bool do_rope = (theta > 0.0f);
        const float log2_theta_over_64 = do_rope ? (sycl::log2(theta) * 0.015625f) : 0.0f;

        if (!is_kv_group) {
            const bf16* q_src = row_qkv + head * kD;
            bf16* q_dst = q_out + static_cast<size_t>(row) * q_dim + head * kD;
            vec4 q0 = reinterpret_cast<const vec4*>(q_src)[lid];
            vec4 q1 = reinterpret_cast<const vec4*>(q_src + kHalf)[lid];
            float sum_sq = 0.0f;
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                const float x0 = static_cast<float>(q0[kk]);
                const float x1 = static_cast<float>(q1[kk]);
                sum_sq = sycl::fma(x0, x0, sum_sq);
                sum_sq = sycl::fma(x1, x1, sum_sq);
            }
            const float q_sum = sycl::reduce_over_group(sg, sum_sq, sycl::plus<float>());
            const float q_inv_rms = sycl::rsqrt(q_sum / static_cast<float>(kD) + eps);
            const vec4 qn0 = reinterpret_cast<const vec4*>(q_norm)[lid];
            const vec4 qn1 = reinterpret_cast<const vec4*>(q_norm + kHalf)[lid];
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                q0[kk] = bf16(static_cast<float>(q0[kk]) * q_inv_rms * static_cast<float>(qn0[kk]));
                q1[kk] = bf16(static_cast<float>(q1[kk]) * q_inv_rms * static_cast<float>(qn1[kk]));
            }
            if (do_rope) {
                #pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    const int d = lid * 4 + kk;
                    const float freq = sycl::native::exp2(-static_cast<float>(d) * log2_theta_over_64);
                    const float angle = pos_val * freq;
                    const float c = sycl::native::cos(angle);
                    const float s = sycl::native::sin(angle);
                    const float v0 = static_cast<float>(q0[kk]);
                    const float v1 = static_cast<float>(q1[kk]);
                    q0[kk] = bf16(v0 * c - v1 * s);
                    q1[kk] = bf16(v1 * c + v0 * s);
                }
            }
            reinterpret_cast<vec4*>(q_dst)[lid] = q0;
            reinterpret_cast<vec4*>(q_dst + kHalf)[lid] = q1;
            return;
        }

        const bf16* k_src = row_qkv + q_dim + head * kD;
        const bf16* v_src = row_qkv + q_dim + kv_dim + head * kD;
        vec4 k0 = reinterpret_cast<const vec4*>(k_src)[lid];
        vec4 k1 = reinterpret_cast<const vec4*>(k_src + kHalf)[lid];
        float sum_sq = 0.0f;
        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            const float x0 = static_cast<float>(k0[kk]);
            const float x1 = static_cast<float>(k1[kk]);
            sum_sq = sycl::fma(x0, x0, sum_sq);
            sum_sq = sycl::fma(x1, x1, sum_sq);
        }
        const float k_sum = sycl::reduce_over_group(sg, sum_sq, sycl::plus<float>());
        const float k_inv_rms = sycl::rsqrt(k_sum / static_cast<float>(kD) + eps);
        const vec4 kn0 = reinterpret_cast<const vec4*>(k_norm)[lid];
        const vec4 kn1 = reinterpret_cast<const vec4*>(k_norm + kHalf)[lid];
        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            k0[kk] = bf16(static_cast<float>(k0[kk]) * k_inv_rms * static_cast<float>(kn0[kk]));
            k1[kk] = bf16(static_cast<float>(k1[kk]) * k_inv_rms * static_cast<float>(kn1[kk]));
        }
        if (do_rope) {
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                const int d = lid * 4 + kk;
                const float freq = sycl::native::exp2(-static_cast<float>(d) * log2_theta_over_64);
                const float angle = pos_val * freq;
                const float c = sycl::native::cos(angle);
                const float s = sycl::native::sin(angle);
                const float v0 = static_cast<float>(k0[kk]);
                const float v1 = static_cast<float>(k1[kk]);
                k0[kk] = bf16(v0 * c - v1 * s);
                k1[kk] = bf16(v1 * c + v0 * s);
            }
        }
        const vec4 v0 = reinterpret_cast<const vec4*>(v_src)[lid];
        const vec4 v1 = reinterpret_cast<const vec4*>(v_src + kHalf)[lid];
        const size_t cache_base = (static_cast<size_t>(head) * ring_rows + slot) * kD;
        reinterpret_cast<vec4*>(k_cache + cache_base)[lid] = k0;
        reinterpret_cast<vec4*>(k_cache + cache_base + kHalf)[lid] = k1;
        reinterpret_cast<vec4*>(v_cache + cache_base)[lid] = v0;
        reinterpret_cast<vec4*>(v_cache + cache_base + kHalf)[lid] = v1;
    }
};

template <bool Pow2Ring, bool IsRing>
struct MuseAttnVerifyGqa16Stage1CtrlKernel {
    static constexpr int kHeadsPerKv = 16;
    static constexpr int kLanes = 16;
    static constexpr int kHeadDim = 128;
    static constexpr int kDPerLane = 8;
    static constexpr int kQChunk = 2;
    static constexpr int kSplitK = kMuseAttnVerifySplitK;

    const bf16* q_ptr;
    const bf16* k_cache;
    const bf16* v_cache;
    float* partial_o;
    float* partial_m;
    float* partial_l;
    const aurex::GraphControl* d_ctrl;
    const MuseTreeVerifyCtrl* d_tree;
    int rows;
    int num_heads;
    int num_kv_heads;
    int cache_rows;
    int window;
    float scale_log2e;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> item) const {
        const auto sg = item.get_sub_group();
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int gid = static_cast<int>(item.get_group(0));
        const int start_pos = d_ctrl->step;

        const int split = gid % kSplitK;
        const int rest = gid / kSplitK;
        const int kv_h = rest % num_kv_heads;
        const int q_chunk_idx = rest / num_kv_heads;
        const int q_base = q_chunk_idx * kQChunk;
        const int q_cnt = (q_base + kQChunk <= rows) ? kQChunk : (rows - q_base);
        const int head = kv_h * kHeadsPerKv + sg_id;
        const int d_base = lane * kDPerLane;

        const int tree_on = (d_tree != nullptr && d_tree->active != 0u) ? 1 : 0;
        const int d0 = tree_on ? static_cast<int>(d_tree->depth[q_base]) : q_base;
        const int d1 = (tree_on && q_cnt > 1) ? static_cast<int>(d_tree->depth[q_base + 1]) : (q_base + 1);
        const uint16_t anc0 = tree_on ? d_tree->anc_mask[q_base] : 0u;
        const uint16_t anc1 = (tree_on && q_cnt > 1) ? d_tree->anc_mask[q_base + 1] : 0u;
        const int q_pos0 = start_pos + q_base;
        const int q_pos1 = q_pos0 + 1;
        const int win_min0 = (window > 0 && start_pos + d0 - window + 1 > 0) ? (start_pos + d0 - window + 1) : 0;
        const int win_min1 = (window > 0 && start_pos + d1 - window + 1 > 0) ? (start_pos + d1 - window + 1) : 0;
        const int first_pos = (q_cnt > 1 && win_min1 < win_min0) ? win_min1 : win_min0;
        const int end_pos = start_pos + q_base + q_cnt;
        const int total_vis = end_pos - first_pos;
        const int chunk = (total_vis + kSplitK - 1) / kSplitK;
        const int t_beg = split * chunk;
        const int t_end = (t_beg + chunk < total_vis) ? (t_beg + chunk) : total_vis;

        const size_t ml_stride = static_cast<size_t>(num_heads) * kSplitK;
        if (t_beg >= t_end) {
            if (lane == 0) {
                for (int qi = 0; qi < q_cnt; ++qi) {
                    const size_t ml_idx = static_cast<size_t>(q_base + qi) * ml_stride +
                                          static_cast<size_t>(head) * kSplitK + split;
                    partial_m[ml_idx] = -1.0e30f;
                    partial_l[ml_idx] = 0.0f;
                }
            }
            return;
        }

        using vec8 = sycl::vec<bf16, 8>;
        vec8 q_bf0 = *reinterpret_cast<const vec8*>(
            q_ptr + (static_cast<size_t>(q_base) * num_heads + head) * kHeadDim + d_base);
        vec8 q_bf1{};
        if (q_cnt > 1) {
            q_bf1 = *reinterpret_cast<const vec8*>(
                q_ptr + (static_cast<size_t>(q_base + 1) * num_heads + head) * kHeadDim + d_base);
        }
        float acc0[kDPerLane];
        float acc1[kDPerLane];
        #pragma unroll
        for (int e = 0; e < kDPerLane; ++e) { acc0[e] = 0.0f; acc1[e] = 0.0f; }
        float m0 = -1.0e30f, l0 = 0.0f;
        float m1 = -1.0e30f, l1 = 0.0f;

        const bf16* k_head = k_cache + static_cast<size_t>(kv_h) * cache_rows * kHeadDim + d_base;
        const bf16* v_head = v_cache + static_cast<size_t>(kv_h) * cache_rows * kHeadDim + d_base;
        const int mask = cache_rows - 1;
        int slot = IsRing
            ? (Pow2Ring ? ((first_pos + t_beg) & mask) : ((first_pos + t_beg) % cache_rows))
            : (first_pos + t_beg);

        for (int t = t_beg; t < t_end; ++t) {
            const int k_pos = first_pos + t;
            const vec8 kv = *reinterpret_cast<const vec8*>(k_head + static_cast<size_t>(slot) * kHeadDim);
            const vec8 vv = *reinterpret_cast<const vec8*>(v_head + static_cast<size_t>(slot) * kHeadDim);
            const bool vis0 = tree_on
                ? ((k_pos < start_pos) ? (k_pos >= win_min0)
                                       : (k_pos <= q_pos0 && ((anc0 >> (k_pos - start_pos)) & 1u) != 0u))
                : (k_pos <= q_pos0 && k_pos >= win_min0);
            if (vis0) {
                float dot0 = 0.0f;
                #pragma unroll
                for (int e = 0; e < kDPerLane; ++e) dot0 = sycl::fma(static_cast<float>(q_bf0[e]), static_cast<float>(kv[e]), dot0);
                const float s0 = sycl::reduce_over_group(sg, dot0, sycl::plus<float>{}) * scale_log2e;
                if (s0 > m0) {
                    const float eo = (m0 <= -1.0e20f) ? 0.0f : sycl::native::exp2(m0 - s0);
                    l0 = l0 * eo + 1.0f;
                    #pragma unroll
                    for (int e = 0; e < kDPerLane; ++e) acc0[e] = sycl::fma(acc0[e], eo, static_cast<float>(vv[e]));
                    m0 = s0;
                } else {
                    const float ec = sycl::native::exp2(s0 - m0);
                    l0 += ec;
                    #pragma unroll
                    for (int e = 0; e < kDPerLane; ++e) acc0[e] = sycl::fma(ec, static_cast<float>(vv[e]), acc0[e]);
                }
            }
            const bool vis1 = (q_cnt > 1) && (tree_on
                ? ((k_pos < start_pos) ? (k_pos >= win_min1)
                                       : (k_pos <= q_pos1 && ((anc1 >> (k_pos - start_pos)) & 1u) != 0u))
                : (k_pos >= win_min1 && k_pos <= q_pos1));
            if (vis1) {
                float dot1 = 0.0f;
                #pragma unroll
                for (int e = 0; e < kDPerLane; ++e) dot1 = sycl::fma(static_cast<float>(q_bf1[e]), static_cast<float>(kv[e]), dot1);
                const float s1 = sycl::reduce_over_group(sg, dot1, sycl::plus<float>{}) * scale_log2e;
                if (s1 > m1) {
                    const float eo = (m1 <= -1.0e20f) ? 0.0f : sycl::native::exp2(m1 - s1);
                    l1 = l1 * eo + 1.0f;
                    #pragma unroll
                    for (int e = 0; e < kDPerLane; ++e) acc1[e] = sycl::fma(acc1[e], eo, static_cast<float>(vv[e]));
                    m1 = s1;
                } else {
                    const float ec = sycl::native::exp2(s1 - m1);
                    l1 += ec;
                    #pragma unroll
                    for (int e = 0; e < kDPerLane; ++e) acc1[e] = sycl::fma(ec, static_cast<float>(vv[e]), acc1[e]);
                }
            }
            if constexpr (IsRing) {
                if constexpr (Pow2Ring) {
                    slot = (slot + 1) & mask;
                } else {
                    slot += 1;
                    if (slot == cache_rows) slot = 0;
                }
            } else {
                slot += 1;
            }
        }
        const size_t ml_idx0 = static_cast<size_t>(q_base) * ml_stride + static_cast<size_t>(head) * kSplitK + split;
        if (lane == 0) { partial_m[ml_idx0] = m0; partial_l[ml_idx0] = l0; }
        sycl::vec<float, 8> out0;
        #pragma unroll
        for (int e = 0; e < kDPerLane; ++e) out0[e] = acc0[e];
        *reinterpret_cast<sycl::vec<float, 8>*>(partial_o + ml_idx0 * kHeadDim + d_base) = out0;
        if (q_cnt > 1) {
            const size_t ml_idx1 = static_cast<size_t>(q_base + 1) * ml_stride + static_cast<size_t>(head) * kSplitK + split;
            if (lane == 0) { partial_m[ml_idx1] = m1; partial_l[ml_idx1] = l1; }
            sycl::vec<float, 8> out1;
            #pragma unroll
            for (int e = 0; e < kDPerLane; ++e) out1[e] = acc1[e];
            *reinterpret_cast<sycl::vec<float, 8>*>(partial_o + ml_idx1 * kHeadDim + d_base) = out1;
        }
    }
};

struct MuseDFlash2ScatterTapL0Kernel {
    const bf16* src_hidden;
    bf16* dst_concat;
    int rows;
    int H;
    int num_taps;
    int tap_idx;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> item) const {
        const size_t idx = item.get_global_id(0);
        const size_t total = static_cast<size_t>(rows) * static_cast<size_t>(H);
        if (idx >= total) return;
        const size_t row = idx / static_cast<size_t>(H);
        const size_t col = idx - row * static_cast<size_t>(H);
        const size_t dst_stride = static_cast<size_t>(num_taps) * static_cast<size_t>(H);
        dst_concat[row * dst_stride + static_cast<size_t>(tap_idx) * static_cast<size_t>(H) + col] = src_hidden[idx];
    }
};

} // namespace

void append_muse_rms_norm_rows_bf16_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    const bf16* x, const bf16* w, bf16* out,
    int rows, int hidden_size, float eps) {
    if (false) {
        actx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(256), sycl::range<1>(256)),
            MuseRmsNormRowsL0Kernel{nullptr, nullptr, nullptr, 0, 0.0f});
    }
    ze_kernel_handle_t zk = get_or_load_l0_kernel<MuseRmsNormRowsL0Kernel>(actx, "muse_rmsnorm_rows_bf16", 5);
    l0_check(zeKernelSetArgumentValue(zk, 0, sizeof(x), &x), "muse_rmsr arg0");
    l0_check(zeKernelSetArgumentValue(zk, 1, sizeof(w), &w), "muse_rmsr arg1");
    l0_check(zeKernelSetArgumentValue(zk, 2, sizeof(out), &out), "muse_rmsr arg2");
    l0_check(zeKernelSetArgumentValue(zk, 3, sizeof(hidden_size), &hidden_size), "muse_rmsr arg3");
    l0_check(zeKernelSetArgumentValue(zk, 4, sizeof(eps), &eps), "muse_rmsr arg4");
    l0_check(zeKernelSetGroupSize(zk, 256, 1, 1), "muse_rmsr setGroupSize");
    ze_group_count_t d{static_cast<uint32_t>(rows), 1, 1};
    l0_check(zeCommandListAppendLaunchKernel(cl, zk, &d, nullptr, 0, nullptr), "muse_rmsr launch");
}

void append_muse_post_norm_residual_rows_bf16_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    bf16* hidden, const bf16* sublayer, const bf16* w,
    int rows, int hidden_size, float eps) {
    if (false) {
        actx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(256), sycl::range<1>(256)),
            MusePostNormResidualRowsL0Kernel{nullptr, nullptr, nullptr, 0, 0.0f});
    }
    ze_kernel_handle_t zk = get_or_load_l0_kernel<MusePostNormResidualRowsL0Kernel>(
        actx, "muse_post_norm_res_rows_bf16", 5);
    l0_check(zeKernelSetArgumentValue(zk, 0, sizeof(hidden), &hidden), "muse_pnrr arg0");
    l0_check(zeKernelSetArgumentValue(zk, 1, sizeof(sublayer), &sublayer), "muse_pnrr arg1");
    l0_check(zeKernelSetArgumentValue(zk, 2, sizeof(w), &w), "muse_pnrr arg2");
    l0_check(zeKernelSetArgumentValue(zk, 3, sizeof(hidden_size), &hidden_size), "muse_pnrr arg3");
    l0_check(zeKernelSetArgumentValue(zk, 4, sizeof(eps), &eps), "muse_pnrr arg4");
    l0_check(zeKernelSetGroupSize(zk, 256, 1, 1), "muse_pnrr setGroupSize");
    ze_group_count_t d{static_cast<uint32_t>(rows), 1, 1};
    l0_check(zeCommandListAppendLaunchKernel(cl, zk, &d, nullptr, 0, nullptr), "muse_pnrr launch");
}

void append_muse_post_norm_residual_and_rmsnorm_rows_bf16_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    bf16* hidden, const bf16* sublayer, const bf16* post_w,
    const bf16* next_w, bf16* norm_out,
    int rows, int hidden_size, float post_eps, float next_eps) {
    if (false) {
        actx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(256), sycl::range<1>(256)),
            MusePostNormResidualAndRmsNormRowsL0Kernel{
                nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0.0f, 0.0f});
    }
    ze_kernel_handle_t zk = get_or_load_l0_kernel<MusePostNormResidualAndRmsNormRowsL0Kernel>(
        actx, "muse_post_norm_res_and_rmsnorm_rows_bf16", 8);
    l0_check(zeKernelSetArgumentValue(zk, 0, sizeof(hidden), &hidden), "muse_pnrnr arg0");
    l0_check(zeKernelSetArgumentValue(zk, 1, sizeof(sublayer), &sublayer), "muse_pnrnr arg1");
    l0_check(zeKernelSetArgumentValue(zk, 2, sizeof(post_w), &post_w), "muse_pnrnr arg2");
    l0_check(zeKernelSetArgumentValue(zk, 3, sizeof(next_w), &next_w), "muse_pnrnr arg3");
    l0_check(zeKernelSetArgumentValue(zk, 4, sizeof(norm_out), &norm_out), "muse_pnrnr arg4");
    l0_check(zeKernelSetArgumentValue(zk, 5, sizeof(hidden_size), &hidden_size), "muse_pnrnr arg5");
    l0_check(zeKernelSetArgumentValue(zk, 6, sizeof(post_eps), &post_eps), "muse_pnrnr arg6");
    l0_check(zeKernelSetArgumentValue(zk, 7, sizeof(next_eps), &next_eps), "muse_pnrnr arg7");
    l0_check(zeKernelSetGroupSize(zk, 256, 1, 1), "muse_pnrnr setGroupSize");
    ze_group_count_t d{static_cast<uint32_t>(rows), 1, 1};
    l0_check(zeCommandListAppendLaunchKernel(cl, zk, &d, nullptr, 0, nullptr), "muse_pnrnr launch");
}

void append_muse_verify_prepare_qkv_d128_ctrl_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    const bf16* qkv_rows, bf16* q_out,
    const bf16* q_norm, const bf16* k_norm,
    bf16* k_cache, bf16* v_cache,
    const aurex::GraphControl* d_ctrl,
    int rows, int num_heads_q, int num_kv_heads,
    int ring_rows, bool is_ring, float eps, float theta,
    const MuseTreeVerifyCtrl* d_tree) {
    const int is_ring_i = is_ring ? 1 : 0;
    if (false) {
        actx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(16), sycl::range<1>(16)),
            MuseVerifyPrepareQkvD128CtrlKernel{
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                1, 0, 0.0f, 0.0f, 0, 0});
    }
    ze_kernel_handle_t zk = get_or_load_l0_kernel<MuseVerifyPrepareQkvD128CtrlKernel>(
        actx, "muse_verify_prep_qkv_d128_ctrl", 14);
    l0_check(zeKernelSetArgumentValue(zk, 0, sizeof(qkv_rows), &qkv_rows), "muse_vpqkv arg0");
    l0_check(zeKernelSetArgumentValue(zk, 1, sizeof(q_out), &q_out), "muse_vpqkv arg1");
    l0_check(zeKernelSetArgumentValue(zk, 2, sizeof(q_norm), &q_norm), "muse_vpqkv arg2");
    l0_check(zeKernelSetArgumentValue(zk, 3, sizeof(k_norm), &k_norm), "muse_vpqkv arg3");
    l0_check(zeKernelSetArgumentValue(zk, 4, sizeof(k_cache), &k_cache), "muse_vpqkv arg4");
    l0_check(zeKernelSetArgumentValue(zk, 5, sizeof(v_cache), &v_cache), "muse_vpqkv arg5");
    l0_check(zeKernelSetArgumentValue(zk, 6, sizeof(d_ctrl), &d_ctrl), "muse_vpqkv arg6");
    l0_check(zeKernelSetArgumentValue(zk, 7, sizeof(d_tree), &d_tree), "muse_vpqkv arg7");
    l0_check(zeKernelSetArgumentValue(zk, 8, sizeof(ring_rows), &ring_rows), "muse_vpqkv arg8");
    l0_check(zeKernelSetArgumentValue(zk, 9, sizeof(is_ring_i), &is_ring_i), "muse_vpqkv arg9");
    l0_check(zeKernelSetArgumentValue(zk, 10, sizeof(eps), &eps), "muse_vpqkv arg10");
    l0_check(zeKernelSetArgumentValue(zk, 11, sizeof(theta), &theta), "muse_vpqkv arg11");
    l0_check(zeKernelSetArgumentValue(zk, 12, sizeof(num_heads_q), &num_heads_q), "muse_vpqkv arg12");
    l0_check(zeKernelSetArgumentValue(zk, 13, sizeof(num_kv_heads), &num_kv_heads), "muse_vpqkv arg13");
    l0_check(zeKernelSetGroupSize(zk, 16, 1, 1), "muse_vpqkv setGroupSize");
    ze_group_count_t d{static_cast<uint32_t>(rows * (num_heads_q + num_kv_heads)), 1, 1};
    l0_check(zeCommandListAppendLaunchKernel(cl, zk, &d, nullptr, 0, nullptr), "muse_vpqkv launch");
}

template <bool Pow2Ring, bool IsRing>
static void append_verify_attn_stage1_ctrl_impl(
    aurex::Context& actx, ze_command_list_handle_t cl, const char* key,
    const bf16* q_ptr, const bf16* k_cache, const bf16* v_cache,
    float* partial_o, float* partial_m, float* partial_l,
    const aurex::GraphControl* d_ctrl,
    int rows, int num_heads, int num_kv_heads, int cache_rows, int window, float scale_log2e,
    const MuseTreeVerifyCtrl* d_tree) {
    using K = MuseAttnVerifyGqa16Stage1CtrlKernel<Pow2Ring, IsRing>;
    if (false) {
        actx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(256), sycl::range<1>(256)),
            K{nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, 0, 0, 0, 0.0f});
    }
    ze_kernel_handle_t zk = get_or_load_l0_kernel<K>(actx, key, 14);
    l0_check(zeKernelSetArgumentValue(zk, 0, sizeof(q_ptr), &q_ptr), "muse_va1 arg0");
    l0_check(zeKernelSetArgumentValue(zk, 1, sizeof(k_cache), &k_cache), "muse_va1 arg1");
    l0_check(zeKernelSetArgumentValue(zk, 2, sizeof(v_cache), &v_cache), "muse_va1 arg2");
    l0_check(zeKernelSetArgumentValue(zk, 3, sizeof(partial_o), &partial_o), "muse_va1 arg3");
    l0_check(zeKernelSetArgumentValue(zk, 4, sizeof(partial_m), &partial_m), "muse_va1 arg4");
    l0_check(zeKernelSetArgumentValue(zk, 5, sizeof(partial_l), &partial_l), "muse_va1 arg5");
    l0_check(zeKernelSetArgumentValue(zk, 6, sizeof(d_ctrl), &d_ctrl), "muse_va1 arg6");
    l0_check(zeKernelSetArgumentValue(zk, 7, sizeof(d_tree), &d_tree), "muse_va1 arg7");
    l0_check(zeKernelSetArgumentValue(zk, 8, sizeof(rows), &rows), "muse_va1 arg8");
    l0_check(zeKernelSetArgumentValue(zk, 9, sizeof(num_heads), &num_heads), "muse_va1 arg9");
    l0_check(zeKernelSetArgumentValue(zk, 10, sizeof(num_kv_heads), &num_kv_heads), "muse_va1 arg10");
    l0_check(zeKernelSetArgumentValue(zk, 11, sizeof(cache_rows), &cache_rows), "muse_va1 arg11");
    l0_check(zeKernelSetArgumentValue(zk, 12, sizeof(window), &window), "muse_va1 arg12");
    l0_check(zeKernelSetArgumentValue(zk, 13, sizeof(scale_log2e), &scale_log2e), "muse_va1 arg13");
    l0_check(zeKernelSetGroupSize(zk, 256, 1, 1), "muse_va1 setGroupSize");
    const uint32_t q_chunks = static_cast<uint32_t>((rows + 1) / 2);
    const uint32_t wgs1 = q_chunks * static_cast<uint32_t>(num_kv_heads) * static_cast<uint32_t>(kMuseAttnVerifySplitK);
    ze_group_count_t d{wgs1, 1, 1};
    l0_check(zeCommandListAppendLaunchKernel(cl, zk, &d, nullptr, 0, nullptr), "muse_va1 launch");
}

bool append_muse_attention_verify_gqa16_ctrl_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    const bf16* q_ptr, const bf16* k_cache, const bf16* v_cache,
    const bf16* gate_ptr, bf16* out_ptr, float* partials,
    const aurex::GraphControl* d_ctrl,
    int rows, int num_heads, int num_kv_heads, int head_dim,
    int cache_rows, int window, bool is_ring,
    const MuseTreeVerifyCtrl* d_tree) {
    if (!q_ptr || !k_cache || !v_cache || !out_ptr || !partials || !d_ctrl) return false;
    if (rows < 2 || rows > 16 || head_dim != 128 || num_kv_heads <= 0) return false;
    if (num_heads != num_kv_heads * 16 || cache_rows <= 0) return false;

    const size_t total_qh = static_cast<size_t>(rows) * static_cast<size_t>(num_heads);
    const size_t po_elems = total_qh * kMuseAttnVerifySplitK * 128u;
    const size_t pm_elems = total_qh * kMuseAttnVerifySplitK;
    float* partial_o = partials;
    float* partial_m = partials + po_elems;
    float* partial_l = partial_m + pm_elems;
    constexpr float kLog2e = 1.4426950408889634f;
    const float scale_log2e = (1.0f / std::sqrt(128.0f)) * kLog2e;
    const bool pow2 = is_ring && ((cache_rows & (cache_rows - 1)) == 0);

    static const bool s_xmx_verify = aila::env::read_flag("AILA_MUSE_VERIFY_SLIDING_XMX", true);
    const bool used_xmx = s_xmx_verify && (rows >= 4) &&
        append_muse_attention_verify_gqa16_xmx_stage1_ctrl_l0(
            actx, cl, q_ptr, k_cache, v_cache,
            partial_o, partial_m, partial_l, d_ctrl,
            rows, num_heads, num_kv_heads, cache_rows, window, is_ring, scale_log2e, d_tree);
    if (!used_xmx) {
        if (is_ring) {
            if (pow2) {
                append_verify_attn_stage1_ctrl_impl<true, true>(
                    actx, cl, "muse_va1_ring_pow2", q_ptr, k_cache, v_cache,
                    partial_o, partial_m, partial_l, d_ctrl, rows, num_heads, num_kv_heads, cache_rows, window, scale_log2e, d_tree);
            } else {
                append_verify_attn_stage1_ctrl_impl<false, true>(
                    actx, cl, "muse_va1_ring_gen", q_ptr, k_cache, v_cache,
                    partial_o, partial_m, partial_l, d_ctrl, rows, num_heads, num_kv_heads, cache_rows, window, scale_log2e, d_tree);
            }
        } else {
            append_verify_attn_stage1_ctrl_impl<false, false>(
                actx, cl, "muse_va1_lin", q_ptr, k_cache, v_cache,
                partial_o, partial_m, partial_l, d_ctrl, rows, num_heads, num_kv_heads, cache_rows, window, scale_log2e, d_tree);
        }
    }
    l0_check(zeCommandListAppendBarrier(cl, nullptr, 0, nullptr), "muse_va barrier");

    if (false) {
        actx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(MuseAttnVerifyGqa16Stage2Kernel::kWg), sycl::range<1>(MuseAttnVerifyGqa16Stage2Kernel::kWg)),
            MuseAttnVerifyGqa16Stage2Kernel{nullptr, nullptr, nullptr, nullptr, nullptr, 0});
    }
    const int tot_qh_i = static_cast<int>(total_qh);
    ze_kernel_handle_t z2 = get_or_load_l0_kernel<MuseAttnVerifyGqa16Stage2Kernel>(actx, "muse_va2_l0", 6);
    l0_check(zeKernelSetArgumentValue(z2, 0, sizeof(partial_o), &partial_o), "muse_va2 arg0");
    l0_check(zeKernelSetArgumentValue(z2, 1, sizeof(partial_m), &partial_m), "muse_va2 arg1");
    l0_check(zeKernelSetArgumentValue(z2, 2, sizeof(partial_l), &partial_l), "muse_va2 arg2");
    l0_check(zeKernelSetArgumentValue(z2, 3, sizeof(gate_ptr), &gate_ptr), "muse_va2 arg3");
    l0_check(zeKernelSetArgumentValue(z2, 4, sizeof(out_ptr), &out_ptr), "muse_va2 arg4");
    l0_check(zeKernelSetArgumentValue(z2, 5, sizeof(tot_qh_i), &tot_qh_i), "muse_va2 arg5");
    l0_check(zeKernelSetGroupSize(z2, MuseAttnVerifyGqa16Stage2Kernel::kWg, 1, 1), "muse_va2 setGroupSize");
    const uint32_t wgs2 = static_cast<uint32_t>((total_qh + MuseAttnVerifyGqa16Stage2Kernel::kSgsPerWg - 1) /
                                                MuseAttnVerifyGqa16Stage2Kernel::kSgsPerWg);
    ze_group_count_t d2{wgs2, 1, 1};
    l0_check(zeCommandListAppendLaunchKernel(cl, z2, &d2, nullptr, 0, nullptr), "muse_va2 launch");
    return true;
}

void append_muse_dflash2_scatter_tap_bf16_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    const bf16* src_hidden, bf16* dst_concat,
    int rows, int hidden_size, int num_taps, int tap_idx) {
    if (rows <= 0 || hidden_size <= 0 || tap_idx < 0 || tap_idx >= num_taps) return;
    if (false) {
        actx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(256), sycl::range<1>(256)),
            MuseDFlash2ScatterTapL0Kernel{nullptr, nullptr, 0, 0, 0, 0});
    }
    ze_kernel_handle_t zk = get_or_load_l0_kernel<MuseDFlash2ScatterTapL0Kernel>(
        actx, "muse_dflash2_scatter_tap_bf16", 6);
    l0_check(zeKernelSetArgumentValue(zk, 0, sizeof(src_hidden), &src_hidden), "muse_stap arg0");
    l0_check(zeKernelSetArgumentValue(zk, 1, sizeof(dst_concat), &dst_concat), "muse_stap arg1");
    l0_check(zeKernelSetArgumentValue(zk, 2, sizeof(rows), &rows), "muse_stap arg2");
    l0_check(zeKernelSetArgumentValue(zk, 3, sizeof(hidden_size), &hidden_size), "muse_stap arg3");
    l0_check(zeKernelSetArgumentValue(zk, 4, sizeof(num_taps), &num_taps), "muse_stap arg4");
    l0_check(zeKernelSetArgumentValue(zk, 5, sizeof(tap_idx), &tap_idx), "muse_stap arg5");
    l0_check(zeKernelSetGroupSize(zk, 256, 1, 1), "muse_stap setGroupSize");
    const size_t total = static_cast<size_t>(rows) * static_cast<size_t>(hidden_size);
    ze_group_count_t d{static_cast<uint32_t>((total + 255u) / 256u), 1, 1};
    l0_check(zeCommandListAppendLaunchKernel(cl, zk, &d, nullptr, 0, nullptr), "muse_stap launch");
}

namespace {

template <bool Pow2Ring, bool IsRing>
void launch_muse_attn_prefill_gqa16_bf16(
    sycl::queue& q,
    const bf16* q_ptr,
    const bf16* k_cache,
    const bf16* v_cache,
    const bf16* gate_ptr,
    bf16* out_ptr,
    int rows,
    int start_pos,
    int num_heads,
    int num_kv_heads,
    int cache_rows,
    int window,
    float scale_log2e) {
    constexpr int kHeadDim = 128;
    constexpr int kLanes = 16;
    constexpr int kDPerLane = 8;
    constexpr int kGqa = 16;
    constexpr int kWg = kGqa * kLanes; // 256 threads = 16 Q heads sharing 1 KV head
    constexpr int kTile = 32;          // 32 * 128 * 2B = 8 KB K + 8 KB V = 16 KB SLM
    const size_t total_wgs = static_cast<size_t>(rows) * static_cast<size_t>(num_kv_heads);

    q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<bf16, 1> smem_k(sycl::range<1>(kTile * kHeadDim), cgh);
        sycl::local_accessor<bf16, 1> smem_v(sycl::range<1>(kTile * kHeadDim), cgh);

        cgh.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(total_wgs * kWg), sycl::range<1>(kWg)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const auto sg = item.get_sub_group();
                const int sg_id = static_cast<int>(sg.get_group_linear_id());
                const int lane = static_cast<int>(sg.get_local_linear_id());
                const int tid = static_cast<int>(item.get_local_id(0));
                const int gid = static_cast<int>(item.get_group(0));

                // Heavy-first dispatch: longest causal rows start first to avoid tail waves.
                const int kv_h = gid % num_kv_heads;
                const int q_idx = (rows - 1) - (gid / num_kv_heads);
                const int q_head = kv_h * kGqa + sg_id;
                const int abs_q = start_pos + q_idx;
                const int key_lo = (window > 0) ? sycl::max(0, abs_q - window + 1) : 0;
                const int key_hi = abs_q;
                const int mask = cache_rows - 1;
                const int d_base = lane * kDPerLane;

                const size_t kv_base = static_cast<size_t>(kv_h) * static_cast<size_t>(cache_rows) * kHeadDim;
                const bf16* k_head = k_cache + kv_base;
                const bf16* v_head = v_cache + kv_base;

                const size_t q_off = (static_cast<size_t>(q_idx) * static_cast<size_t>(num_heads) +
                                      static_cast<size_t>(q_head)) * kHeadDim + d_base;
                const auto qv = *reinterpret_cast<const sycl::vec<bf16, 8>*>(q_ptr + q_off);
                float q_reg[kDPerLane];
                float acc[kDPerLane];
                #pragma unroll
                for (int e = 0; e < kDPerLane; ++e) {
                    q_reg[e] = static_cast<float>(qv[e]);
                    acc[e] = 0.0f;
                }

                float m = -1.0e30f;
                float l = 0.0f;

                const int load_t = tid >> 4;        // 0..15
                const int load_d = (tid & 15) * 8;  // 0,8,..,120

                for (int t0 = key_lo; t0 <= key_hi; t0 += kTile) {
                    const int tile_len = sycl::min(kTile, key_hi + 1 - t0);

                    // Cooperatively load kTile K/V rows (2x 16-byte loads per thread) into SLM.
                    #pragma unroll
                    for (int sub = 0; sub < kTile; sub += 16) {
                        const int tl = sub + load_t;
                        if (tl < tile_len) {
                            const int abs_k = t0 + tl;
                            int slot = abs_k;
                            if constexpr (IsRing) {
                                if constexpr (Pow2Ring) {
                                    slot = abs_k & mask;
                                } else {
                                    slot = abs_k % cache_rows;
                                }
                            }
                            const size_t src_off = static_cast<size_t>(slot) * kHeadDim + load_d;
                            const size_t dst_off = static_cast<size_t>(tl) * kHeadDim + load_d;
                            *reinterpret_cast<sycl::vec<bf16, 8>*>(&smem_k[dst_off]) =
                                *reinterpret_cast<const sycl::vec<bf16, 8>*>(k_head + src_off);
                            *reinterpret_cast<sycl::vec<bf16, 8>*>(&smem_v[dst_off]) =
                                *reinterpret_cast<const sycl::vec<bf16, 8>*>(v_head + src_off);
                        }
                    }
                    item.barrier(sycl::access::fence_space::local_space);

                    float scores[kTile];
                    float tile_max = -1.0e30f;
                    for (int u = 0; u < tile_len; ++u) {
                        const auto kv = *reinterpret_cast<const sycl::vec<bf16, 8>*>(
                            &smem_k[static_cast<size_t>(u) * kHeadDim + d_base]);
                        float part = 0.0f;
                        #pragma unroll
                        for (int e = 0; e < kDPerLane; ++e) {
                            part = sycl::fma(q_reg[e], static_cast<float>(kv[e]), part);
                        }
                        const float s = sycl::reduce_over_group(sg, part, sycl::plus<float>{}) * scale_log2e;
                        scores[u] = s;
                        tile_max = sycl::fmax(tile_max, s);
                    }

                    const float new_m = (t0 == key_lo) ? tile_max : sycl::fmax(m, tile_max);
                    const float corr = (t0 == key_lo) ? 0.0f : sycl::native::exp2(m - new_m);
                    m = new_m;
                    l *= corr;
                    #pragma unroll
                    for (int e = 0; e < kDPerLane; ++e) acc[e] *= corr;

                    for (int u = 0; u < tile_len; ++u) {
                        const float p = sycl::native::exp2(scores[u] - m);
                        l += p;
                        const auto vv = *reinterpret_cast<const sycl::vec<bf16, 8>*>(
                            &smem_v[static_cast<size_t>(u) * kHeadDim + d_base]);
                        #pragma unroll
                        for (int e = 0; e < kDPerLane; ++e) {
                            acc[e] = sycl::fma(p, static_cast<float>(vv[e]), acc[e]);
                        }
                    }
                    item.barrier(sycl::access::fence_space::local_space);
                }

                const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
                sycl::vec<bf16, 8> out_v;
                if (gate_ptr) {
                    const auto gv = *reinterpret_cast<const sycl::vec<bf16, 8>*>(gate_ptr + q_off);
                    #pragma unroll
                    for (int e = 0; e < kDPerLane; ++e) {
                        const float g = static_cast<float>(gv[e]);
                        const float sig = 1.0f / (1.0f + sycl::native::exp(-g));
                        out_v[e] = bf16((acc[e] * inv_l) * sig);
                    }
                } else {
                    #pragma unroll
                    for (int e = 0; e < kDPerLane; ++e) {
                        out_v[e] = bf16(acc[e] * inv_l);
                    }
                }
                *reinterpret_cast<sycl::vec<bf16, 8>*>(out_ptr + q_off) = out_v;
            });
    });
}

} // namespace

bool attention_prefill_gqa16_bf16(
    sycl::queue& q,
    const bf16* q_ptr,
    const bf16* k_cache,
    const bf16* v_cache,
    const bf16* gate_ptr,
    bf16* out_ptr,
    int rows,
    int start_pos,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int cache_rows,
    int window,
    bool is_ring) {
    if (!q_ptr || !k_cache || !v_cache || !out_ptr) return false;
    if (rows < 1 || head_dim != 128 || num_kv_heads <= 0) return false;
    if (num_heads != num_kv_heads * 16) return false;
    if (cache_rows <= 0 || start_pos < 0) return false;
    if (!is_ring && start_pos + rows > cache_rows) return false;
    if (is_ring && window > 0 && window + rows > cache_rows) return false;

    if (attention_prefill_gqa16_xmx_bf16(
            q, q_ptr, k_cache, v_cache, gate_ptr, out_ptr,
            rows, start_pos, num_heads, num_kv_heads, head_dim,
            cache_rows, window, is_ring)) {
        return true;
    }

    constexpr float kLog2e = 1.4426950408889634f;
    const float scale_log2e = (1.0f / std::sqrt(128.0f)) * kLog2e;
    const bool pow2 = is_ring && ((cache_rows & (cache_rows - 1)) == 0);
    if (is_ring) {
        if (pow2) {
            launch_muse_attn_prefill_gqa16_bf16<true, true>(
                q, q_ptr, k_cache, v_cache, gate_ptr, out_ptr,
                rows, start_pos, num_heads, num_kv_heads, cache_rows, window, scale_log2e);
        } else {
            launch_muse_attn_prefill_gqa16_bf16<false, true>(
                q, q_ptr, k_cache, v_cache, gate_ptr, out_ptr,
                rows, start_pos, num_heads, num_kv_heads, cache_rows, window, scale_log2e);
        }
    } else {
        launch_muse_attn_prefill_gqa16_bf16<false, false>(
            q, q_ptr, k_cache, v_cache, gate_ptr, out_ptr,
            rows, start_pos, num_heads, num_kv_heads, cache_rows, window, scale_log2e);
    }
    return true;
}

bool post_norm_residual_rows_bf16(
    sycl::queue& q,
    bf16* hidden, const bf16* sublayer, const bf16* w,
    int rows, int hidden_size, float eps) {
    if (!hidden || !sublayer || !w || rows < 1 || hidden_size <= 0 || (hidden_size & 7) != 0) {
        return false;
    }
    if (((reinterpret_cast<std::uintptr_t>(hidden) |
          reinterpret_cast<std::uintptr_t>(sublayer) |
          reinterpret_cast<std::uintptr_t>(w)) & 15u) != 0) {
        return false;
    }
    q.parallel_for(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(rows) * 256u), sycl::range<1>(256u)),
        MusePostNormResidualRowsL0Kernel{hidden, sublayer, w, hidden_size, eps});
    return true;
}

bool post_norm_residual_and_rmsnorm_rows_bf16(
    sycl::queue& q,
    bf16* hidden, const bf16* sublayer, const bf16* post_w,
    const bf16* next_w, bf16* norm_out,
    int rows, int hidden_size, float post_eps, float next_eps) {
    if (!hidden || !sublayer || !post_w || !next_w || !norm_out ||
        rows < 1 || hidden_size <= 0 || (hidden_size & 7) != 0) {
        return false;
    }
    if (((reinterpret_cast<std::uintptr_t>(hidden) |
          reinterpret_cast<std::uintptr_t>(sublayer) |
          reinterpret_cast<std::uintptr_t>(post_w) |
          reinterpret_cast<std::uintptr_t>(next_w) |
          reinterpret_cast<std::uintptr_t>(norm_out)) & 15u) != 0) {
        return false;
    }
    q.parallel_for(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(rows) * 256u), sycl::range<1>(256u)),
        MusePostNormResidualAndRmsNormRowsL0Kernel{
            hidden, sublayer, post_w, next_w, norm_out, hidden_size, post_eps, next_eps});
    return true;
}

bool post_norm_residual_and_rmsnorm_quant_s8_rows_bf16(
    sycl::queue& q,
    bf16* hidden, const bf16* sublayer, const bf16* post_w,
    const bf16* next_w, bf16* norm_out, int8_t* s8_out, float* row_scales,
    int rows, int hidden_size, float post_eps, float next_eps) {
    if (!hidden || !sublayer || !post_w || !next_w || !s8_out || !row_scales ||
        rows < 1 || hidden_size <= 0 || hidden_size > 8192 || (hidden_size & 63) != 0) {
        return false;
    }
    const std::uintptr_t mask =
        reinterpret_cast<std::uintptr_t>(hidden) |
        reinterpret_cast<std::uintptr_t>(sublayer) |
        reinterpret_cast<std::uintptr_t>(post_w) |
        reinterpret_cast<std::uintptr_t>(next_w) |
        reinterpret_cast<std::uintptr_t>(norm_out) |
        reinterpret_cast<std::uintptr_t>(s8_out) |
        reinterpret_cast<std::uintptr_t>(row_scales);
    if ((mask & 15u) != 0u) {
        return false;
    }
    q.parallel_for(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(rows) * 256u), sycl::range<1>(256u)),
        MusePostNormResidualAndRmsNormQuantS8RowsL0Kernel{
            hidden, sublayer, post_w, next_w, norm_out, s8_out, row_scales,
            hidden_size, post_eps, next_eps});
    return true;
}

template <bool DoRope, bool IsRing, bool Pow2Ring>
struct MusePrepareQkvD128EagerKernel {
    const bf16* qkv_rows;
    bf16* q_out;
    const bf16* q_norm;
    const bf16* k_norm;
    bf16* k_cache;
    bf16* v_cache;
    int start_pos;
    int ring_rows;
    int ring_mask;
    float eps;
    float log2_theta_over_64;
    int num_heads_q;
    int num_kv_heads;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> item) const {
        using vec4 = sycl::vec<bf16, 4>;
        constexpr int kD = 128;
        constexpr int kHalf = 64;
        const int gid = static_cast<int>(item.get_group(0));
        const int per_row_groups = num_heads_q + num_kv_heads;
        const int row = gid / per_row_groups;
        const int local_g = gid - row * per_row_groups;
        const bool is_kv_group = (local_g >= num_heads_q);
        const int head = is_kv_group ? (local_g - num_heads_q) : local_g;
        const int lid = static_cast<int>(item.get_local_id(0));
        const auto sg = item.get_sub_group();

        const int q_dim = num_heads_q * kD;
        const int kv_dim = num_kv_heads * kD;
        const int qkv_stride = q_dim + 2 * kv_dim;
        const bf16* row_qkv = qkv_rows + static_cast<size_t>(row) * qkv_stride;

        const int pos = start_pos + row;
        const float pos_val = static_cast<float>(pos);

        if (!is_kv_group) {
            const bf16* q_src = row_qkv + head * kD;
            bf16* q_dst = q_out + static_cast<size_t>(row) * q_dim + head * kD;
            vec4 q0 = reinterpret_cast<const vec4*>(q_src)[lid];
            vec4 q1 = reinterpret_cast<const vec4*>(q_src + kHalf)[lid];
            float sum_sq = 0.0f;
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                const float x0 = static_cast<float>(q0[kk]);
                const float x1 = static_cast<float>(q1[kk]);
                sum_sq = sycl::fma(x0, x0, sum_sq);
                sum_sq = sycl::fma(x1, x1, sum_sq);
            }
            const float q_sum = sycl::reduce_over_group(sg, sum_sq, sycl::plus<float>());
            const float q_inv_rms = sycl::rsqrt(q_sum * (1.0f / static_cast<float>(kD)) + eps);
            const vec4 qn0 = reinterpret_cast<const vec4*>(q_norm)[lid];
            const vec4 qn1 = reinterpret_cast<const vec4*>(q_norm + kHalf)[lid];
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                q0[kk] = bf16(static_cast<float>(q0[kk]) * q_inv_rms * static_cast<float>(qn0[kk]));
                q1[kk] = bf16(static_cast<float>(q1[kk]) * q_inv_rms * static_cast<float>(qn1[kk]));
            }
            if constexpr (DoRope) {
                #pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    const int d = lid * 4 + kk;
                    const float freq = sycl::native::exp2(-static_cast<float>(d) * log2_theta_over_64);
                    const float angle = pos_val * freq;
                    const float c = sycl::native::cos(angle);
                    const float s = sycl::native::sin(angle);
                    const float v0 = static_cast<float>(q0[kk]);
                    const float v1 = static_cast<float>(q1[kk]);
                    q0[kk] = bf16(v0 * c - v1 * s);
                    q1[kk] = bf16(v1 * c + v0 * s);
                }
            }
            reinterpret_cast<vec4*>(q_dst)[lid] = q0;
            reinterpret_cast<vec4*>(q_dst + kHalf)[lid] = q1;
            return;
        }

        int slot = pos;
        if constexpr (IsRing) {
            if constexpr (Pow2Ring) {
                slot = pos & ring_mask;
            } else {
                slot = pos % ring_rows;
            }
        }
        const bf16* k_src = row_qkv + q_dim + head * kD;
        const bf16* v_src = row_qkv + q_dim + kv_dim + head * kD;
        vec4 k0 = reinterpret_cast<const vec4*>(k_src)[lid];
        vec4 k1 = reinterpret_cast<const vec4*>(k_src + kHalf)[lid];
        float sum_sq = 0.0f;
        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            const float x0 = static_cast<float>(k0[kk]);
            const float x1 = static_cast<float>(k1[kk]);
            sum_sq = sycl::fma(x0, x0, sum_sq);
            sum_sq = sycl::fma(x1, x1, sum_sq);
        }
        const float k_sum = sycl::reduce_over_group(sg, sum_sq, sycl::plus<float>());
        const float k_inv_rms = sycl::rsqrt(k_sum * (1.0f / static_cast<float>(kD)) + eps);
        const vec4 kn0 = reinterpret_cast<const vec4*>(k_norm)[lid];
        const vec4 kn1 = reinterpret_cast<const vec4*>(k_norm + kHalf)[lid];
        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            k0[kk] = bf16(static_cast<float>(k0[kk]) * k_inv_rms * static_cast<float>(kn0[kk]));
            k1[kk] = bf16(static_cast<float>(k1[kk]) * k_inv_rms * static_cast<float>(kn1[kk]));
        }
        if constexpr (DoRope) {
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                const int d = lid * 4 + kk;
                const float freq = sycl::native::exp2(-static_cast<float>(d) * log2_theta_over_64);
                const float angle = pos_val * freq;
                const float c = sycl::native::cos(angle);
                const float s = sycl::native::sin(angle);
                const float v0 = static_cast<float>(k0[kk]);
                const float v1 = static_cast<float>(k1[kk]);
                k0[kk] = bf16(v0 * c - v1 * s);
                k1[kk] = bf16(v1 * c + v0 * s);
            }
        }
        const vec4 v0 = reinterpret_cast<const vec4*>(v_src)[lid];
        const vec4 v1 = reinterpret_cast<const vec4*>(v_src + kHalf)[lid];
        const size_t cache_base = (static_cast<size_t>(head) * static_cast<size_t>(ring_rows) +
                                   static_cast<size_t>(slot)) * kD;
        reinterpret_cast<vec4*>(k_cache + cache_base)[lid] = k0;
        reinterpret_cast<vec4*>(k_cache + cache_base + kHalf)[lid] = k1;
        reinterpret_cast<vec4*>(v_cache + cache_base)[lid] = v0;
        reinterpret_cast<vec4*>(v_cache + cache_base + kHalf)[lid] = v1;
    }
};

template <bool DoRope, bool IsRing, bool Pow2Ring>
static void launch_prepare_qkv_d128_eager(
    sycl::queue& q,
    const bf16* qkv_rows, bf16* q_out,
    const bf16* q_norm, const bf16* k_norm,
    bf16* k_cache, bf16* v_cache,
    int rows, int start_pos, int num_heads_q, int num_kv_heads,
    int cache_rows, float eps, float log2_theta_over_64) {
    const size_t wgs = static_cast<size_t>(rows) * static_cast<size_t>(num_heads_q + num_kv_heads);
    q.parallel_for(
        sycl::nd_range<1>(sycl::range<1>(wgs * 16u), sycl::range<1>(16u)),
        MusePrepareQkvD128EagerKernel<DoRope, IsRing, Pow2Ring>{
            qkv_rows, q_out, q_norm, k_norm, k_cache, v_cache,
            start_pos, cache_rows, cache_rows - 1, eps, log2_theta_over_64,
            num_heads_q, num_kv_heads});
}

bool prepare_qkv_d128_bf16(
    sycl::queue& q,
    const bf16* qkv_rows, bf16* q_out,
    const bf16* q_norm, const bf16* k_norm,
    bf16* k_cache, bf16* v_cache,
    int rows, int start_pos, int num_heads_q, int num_kv_heads,
    int cache_rows, bool is_ring, float eps, float theta) {
    if (!qkv_rows || !q_out || !q_norm || !k_norm || !k_cache || !v_cache) return false;
    if (rows < 1 || num_heads_q <= 0 || num_kv_heads <= 0 || cache_rows <= 0 || start_pos < 0) return false;
    if (!is_ring && start_pos + rows > cache_rows) return false;
    if (is_ring && rows > cache_rows) return false;
    if (((reinterpret_cast<std::uintptr_t>(qkv_rows) |
          reinterpret_cast<std::uintptr_t>(q_out) |
          reinterpret_cast<std::uintptr_t>(q_norm) |
          reinterpret_cast<std::uintptr_t>(k_norm) |
          reinterpret_cast<std::uintptr_t>(k_cache) |
          reinterpret_cast<std::uintptr_t>(v_cache)) & 7u) != 0) {
        return false;
    }
    const bool do_rope = (theta > 0.0f);
    const float log2_t = do_rope ? (std::log2(theta) * 0.015625f) : 0.0f;
    const bool pow2 = is_ring && ((cache_rows & (cache_rows - 1)) == 0);
    if (do_rope) {
        if (is_ring) {
            if (pow2) launch_prepare_qkv_d128_eager<true, true, true>(q, qkv_rows, q_out, q_norm, k_norm, k_cache, v_cache, rows, start_pos, num_heads_q, num_kv_heads, cache_rows, eps, log2_t);
            else      launch_prepare_qkv_d128_eager<true, true, false>(q, qkv_rows, q_out, q_norm, k_norm, k_cache, v_cache, rows, start_pos, num_heads_q, num_kv_heads, cache_rows, eps, log2_t);
        } else {
            launch_prepare_qkv_d128_eager<true, false, false>(q, qkv_rows, q_out, q_norm, k_norm, k_cache, v_cache, rows, start_pos, num_heads_q, num_kv_heads, cache_rows, eps, log2_t);
        }
    } else {
        if (is_ring) {
            if (pow2) launch_prepare_qkv_d128_eager<false, true, true>(q, qkv_rows, q_out, q_norm, k_norm, k_cache, v_cache, rows, start_pos, num_heads_q, num_kv_heads, cache_rows, eps, log2_t);
            else      launch_prepare_qkv_d128_eager<false, true, false>(q, qkv_rows, q_out, q_norm, k_norm, k_cache, v_cache, rows, start_pos, num_heads_q, num_kv_heads, cache_rows, eps, log2_t);
        } else {
            launch_prepare_qkv_d128_eager<false, false, false>(q, qkv_rows, q_out, q_norm, k_norm, k_cache, v_cache, rows, start_pos, num_heads_q, num_kv_heads, cache_rows, eps, log2_t);
        }
    }
    return true;
}

namespace {

template <bool Pow2Ring, bool IsRing, bool UseTree>
struct MuseAttnVerifyGqa16BatchStage1Kernel {
    static constexpr int kLanes = 16;
    static constexpr int kHeadDim = 128;
    static constexpr int kDPerLane = 8;
    static constexpr int kQChunk = 2;
    static constexpr int kHeadsPerKv = 16;
    static constexpr int kSplitK = kMuseAttnVerifySplitK;
    static constexpr int kWg = kHeadsPerKv * kLanes;

    const bf16* q_all;
    float* partial_o_all;
    float* partial_m_all;
    float* partial_l_all;
    MuseVerifyBatchBf16Slots slots;
    int num_heads;
    int num_kv_heads;
    int window;
    float scale_log2e;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<2> item) const {
        const auto sg = item.get_sub_group();
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int s = static_cast<int>(item.get_group(0));
        const int gid = static_cast<int>(item.get_group(1));

        const int rows = slots.rows[s];
        const int start_pos = slots.start_pos[s];
        const int cache_rows = slots.cache_rows[s];
        const int q_row_off = slots.q_row_off[s];
        const bf16* k_cache = slots.k_cache[s];
        const bf16* v_cache = slots.v_cache[s];

        const int split = gid % kSplitK;
        const int rest = gid / kSplitK;
        const int kv_h = rest % num_kv_heads;
        const int q_chunk_idx = rest / num_kv_heads;
        const int q_base = q_chunk_idx * kQChunk;
        if (q_base >= rows) return;
        const int q_cnt = (q_base + kQChunk <= rows) ? kQChunk : (rows - q_base);
        const int head = kv_h * kHeadsPerKv + sg_id;
        const int d_base = lane * kDPerLane;

        const size_t ml_stride = static_cast<size_t>(num_heads) * kSplitK;
        const bf16* q_ptr = q_all + static_cast<size_t>(q_row_off) * num_heads * kHeadDim;
        float* partial_o = partial_o_all + static_cast<size_t>(q_row_off) * ml_stride * kHeadDim;
        float* partial_m = partial_m_all + static_cast<size_t>(q_row_off) * ml_stride;
        float* partial_l = partial_l_all + static_cast<size_t>(q_row_off) * ml_stride;

        const int d0 = UseTree ? static_cast<int>(slots.tree_depth[s][q_base]) : q_base;
        const int d1 = (UseTree && q_cnt > 1) ? static_cast<int>(slots.tree_depth[s][q_base + 1]) : (q_base + 1);
        const uint16_t anc0 = UseTree ? slots.tree_anc_mask[s][q_base] : 0u;
        const uint16_t anc1 = (UseTree && q_cnt > 1) ? slots.tree_anc_mask[s][q_base + 1] : 0u;
        const int q_pos0 = start_pos + q_base;
        const int q_pos1 = q_pos0 + 1;
        const int win_min0 = (window > 0 && start_pos + d0 - window + 1 > 0) ? (start_pos + d0 - window + 1) : 0;
        const int win_min1 = (window > 0 && start_pos + d1 - window + 1 > 0) ? (start_pos + d1 - window + 1) : 0;
        const int first_pos = (q_cnt > 1 && win_min1 < win_min0) ? win_min1 : win_min0;
        const int end_pos = start_pos + q_base + q_cnt;
        const int total_vis = end_pos - first_pos;
        const int chunk = (total_vis + kSplitK - 1) / kSplitK;
        const int t_beg = split * chunk;
        const int t_end = (t_beg + chunk < total_vis) ? (t_beg + chunk) : total_vis;

        if (t_beg >= t_end) {
            if (lane == 0) {
                for (int qi = 0; qi < q_cnt; ++qi) {
                    const size_t ml_idx = static_cast<size_t>(q_base + qi) * ml_stride +
                                          static_cast<size_t>(head) * kSplitK + split;
                    partial_m[ml_idx] = -1.0e30f;
                    partial_l[ml_idx] = 0.0f;
                }
            }
            return;
        }

        using vec8 = sycl::vec<bf16, 8>;
        vec8 q_bf0 = *reinterpret_cast<const vec8*>(
            q_ptr + (static_cast<size_t>(q_base) * num_heads + head) * kHeadDim + d_base);
        vec8 q_bf1{};
        if (q_cnt > 1) {
            q_bf1 = *reinterpret_cast<const vec8*>(
                q_ptr + (static_cast<size_t>(q_base + 1) * num_heads + head) * kHeadDim + d_base);
        }
        float acc0[kDPerLane];
        float acc1[kDPerLane];
        #pragma unroll
        for (int e = 0; e < kDPerLane; ++e) { acc0[e] = 0.0f; acc1[e] = 0.0f; }
        float m0 = -1.0e30f, l0 = 0.0f;
        float m1 = -1.0e30f, l1 = 0.0f;

        const bf16* k_head = k_cache + static_cast<size_t>(kv_h) * cache_rows * kHeadDim + d_base;
        const bf16* v_head = v_cache + static_cast<size_t>(kv_h) * cache_rows * kHeadDim + d_base;
        const int mask = cache_rows - 1;
        int slot = IsRing
            ? (Pow2Ring ? ((first_pos + t_beg) & mask) : ((first_pos + t_beg) % cache_rows))
            : (first_pos + t_beg);

        const int prefix_end = (start_pos > first_pos) ? (start_pos - first_pos) : 0;
        const int p_end = (t_end < prefix_end) ? t_end : prefix_end;
        // Phase 1: prefix keys [first_pos, start_pos) -> ZERO tree anc_mask checks.
        for (int t = t_beg; t < p_end; ++t) {
            const int k_pos = first_pos + t;
            const vec8 kv = *reinterpret_cast<const vec8*>(k_head + static_cast<size_t>(slot) * kHeadDim);
            const vec8 vv = *reinterpret_cast<const vec8*>(v_head + static_cast<size_t>(slot) * kHeadDim);
            if (!UseTree || k_pos >= win_min0) {
                float dot0 = 0.0f;
                #pragma unroll
                for (int e = 0; e < kDPerLane; ++e) {
                    dot0 = sycl::fma(static_cast<float>(q_bf0[e]), static_cast<float>(kv[e]), dot0);
                }
                const float s0 = sycl::reduce_over_group(sg, dot0, sycl::plus<float>{}) * scale_log2e;
                if (s0 > m0) {
                    const float eo = (m0 <= -1.0e20f) ? 0.0f : sycl::native::exp2(m0 - s0);
                    l0 = l0 * eo + 1.0f;
                    #pragma unroll
                    for (int e = 0; e < kDPerLane; ++e) acc0[e] = sycl::fma(acc0[e], eo, static_cast<float>(vv[e]));
                    m0 = s0;
                } else {
                    const float ec = sycl::native::exp2(s0 - m0);
                    l0 += ec;
                    #pragma unroll
                    for (int e = 0; e < kDPerLane; ++e) acc0[e] = sycl::fma(ec, static_cast<float>(vv[e]), acc0[e]);
                }
            }
            if (q_cnt > 1 && k_pos >= win_min1) {
                float dot1 = 0.0f;
                #pragma unroll
                for (int e = 0; e < kDPerLane; ++e) {
                    dot1 = sycl::fma(static_cast<float>(q_bf1[e]), static_cast<float>(kv[e]), dot1);
                }
                const float s1 = sycl::reduce_over_group(sg, dot1, sycl::plus<float>{}) * scale_log2e;
                if (s1 > m1) {
                    const float eo = (m1 <= -1.0e20f) ? 0.0f : sycl::native::exp2(m1 - s1);
                    l1 = l1 * eo + 1.0f;
                    #pragma unroll
                    for (int e = 0; e < kDPerLane; ++e) acc1[e] = sycl::fma(acc1[e], eo, static_cast<float>(vv[e]));
                    m1 = s1;
                } else {
                    const float ec = sycl::native::exp2(s1 - m1);
                    l1 += ec;
                    #pragma unroll
                    for (int e = 0; e < kDPerLane; ++e) acc1[e] = sycl::fma(ec, static_cast<float>(vv[e]), acc1[e]);
                }
            }
            if constexpr (IsRing) {
                if constexpr (Pow2Ring) slot = (slot + 1) & mask;
                else { slot += 1; if (slot == cache_rows) slot = 0; }
            } else {
                slot += 1;
            }
        }
        // Phase 2: draft keys [start_pos, end_pos) (at most 16 iterations).
        const int d_beg = (t_beg > p_end) ? t_beg : p_end;
        for (int t = d_beg; t < t_end; ++t) {
            const int k_pos = first_pos + t;
            const vec8 kv = *reinterpret_cast<const vec8*>(k_head + static_cast<size_t>(slot) * kHeadDim);
            const vec8 vv = *reinterpret_cast<const vec8*>(v_head + static_cast<size_t>(slot) * kHeadDim);
            const bool vis0 = UseTree
                ? (k_pos <= q_pos0 && ((anc0 >> (k_pos - start_pos)) & 1u) != 0u)
                : (k_pos <= q_pos0);
            if (vis0) {
                float dot0 = 0.0f;
                #pragma unroll
                for (int e = 0; e < kDPerLane; ++e) {
                    dot0 = sycl::fma(static_cast<float>(q_bf0[e]), static_cast<float>(kv[e]), dot0);
                }
                const float s0 = sycl::reduce_over_group(sg, dot0, sycl::plus<float>{}) * scale_log2e;
                if (s0 > m0) {
                    const float eo = (m0 <= -1.0e20f) ? 0.0f : sycl::native::exp2(m0 - s0);
                    l0 = l0 * eo + 1.0f;
                    #pragma unroll
                    for (int e = 0; e < kDPerLane; ++e) acc0[e] = sycl::fma(acc0[e], eo, static_cast<float>(vv[e]));
                    m0 = s0;
                } else {
                    const float ec = sycl::native::exp2(s0 - m0);
                    l0 += ec;
                    #pragma unroll
                    for (int e = 0; e < kDPerLane; ++e) acc0[e] = sycl::fma(ec, static_cast<float>(vv[e]), acc0[e]);
                }
            }
            const bool vis1 = (q_cnt > 1) && (UseTree
                ? (k_pos <= q_pos1 && ((anc1 >> (k_pos - start_pos)) & 1u) != 0u)
                : (k_pos <= q_pos1));
            if (vis1) {
                float dot1 = 0.0f;
                #pragma unroll
                for (int e = 0; e < kDPerLane; ++e) {
                    dot1 = sycl::fma(static_cast<float>(q_bf1[e]), static_cast<float>(kv[e]), dot1);
                }
                const float s1 = sycl::reduce_over_group(sg, dot1, sycl::plus<float>{}) * scale_log2e;
                if (s1 > m1) {
                    const float eo = (m1 <= -1.0e20f) ? 0.0f : sycl::native::exp2(m1 - s1);
                    l1 = l1 * eo + 1.0f;
                    #pragma unroll
                    for (int e = 0; e < kDPerLane; ++e) acc1[e] = sycl::fma(acc1[e], eo, static_cast<float>(vv[e]));
                    m1 = s1;
                } else {
                    const float ec = sycl::native::exp2(s1 - m1);
                    l1 += ec;
                    #pragma unroll
                    for (int e = 0; e < kDPerLane; ++e) acc1[e] = sycl::fma(ec, static_cast<float>(vv[e]), acc1[e]);
                }
            }
            if constexpr (IsRing) {
                if constexpr (Pow2Ring) slot = (slot + 1) & mask;
                else { slot += 1; if (slot == cache_rows) slot = 0; }
            } else {
                slot += 1;
            }
        }

        const size_t ml_idx0 = static_cast<size_t>(q_base) * ml_stride +
                               static_cast<size_t>(head) * kSplitK + split;
        if (lane == 0) {
            partial_m[ml_idx0] = m0;
            partial_l[ml_idx0] = l0;
        }
        sycl::vec<float, 8> out0;
        #pragma unroll
        for (int e = 0; e < kDPerLane; ++e) out0[e] = acc0[e];
        *reinterpret_cast<sycl::vec<float, 8>*>(partial_o + ml_idx0 * kHeadDim + d_base) = out0;

        if (q_cnt > 1) {
            const size_t ml_idx1 = static_cast<size_t>(q_base + 1) * ml_stride +
                                   static_cast<size_t>(head) * kSplitK + split;
            if (lane == 0) {
                partial_m[ml_idx1] = m1;
                partial_l[ml_idx1] = l1;
            }
            sycl::vec<float, 8> out1;
            #pragma unroll
            for (int e = 0; e < kDPerLane; ++e) out1[e] = acc1[e];
            *reinterpret_cast<sycl::vec<float, 8>*>(partial_o + ml_idx1 * kHeadDim + d_base) = out1;
        }
    }
};

template <bool DoRope, bool IsRing, bool Pow2Ring>
struct MusePrepareQkvBatchD128Kernel {
    const bf16* qkv_all;
    bf16* q_out_all;
    const bf16* q_norm;
    const bf16* k_norm;
    MuseVerifyBatchBf16Slots slots;
    float eps;
    float log2_theta_over_64;
    int num_heads_q;
    int num_kv_heads;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<2> item) const {
        using vec4 = sycl::vec<bf16, 4>;
        constexpr int kD = 128;
        constexpr int kHalf = 64;
        const int s = static_cast<int>(item.get_group(0));
        const int gid = static_cast<int>(item.get_group(1));
        const int per_row_groups = num_heads_q + num_kv_heads;
        const int row = gid / per_row_groups;
        if (row >= slots.rows[s]) return;
        const int local_g = gid - row * per_row_groups;
        const bool is_kv_group = (local_g >= num_heads_q);
        const int head = is_kv_group ? (local_g - num_heads_q) : local_g;
        const int lid = static_cast<int>(item.get_local_id(1));
        const auto sg = item.get_sub_group();

        const int q_dim = num_heads_q * kD;
        const int kv_dim = num_kv_heads * kD;
        const int qkv_stride = q_dim + 2 * kv_dim;
        const int global_row = slots.q_row_off[s] + row;
        const bf16* row_qkv = qkv_all + static_cast<size_t>(global_row) * qkv_stride;

        const int pos = slots.start_pos[s] + row;
        const int rope_pos = slots.use_tree ? (slots.start_pos[s] + static_cast<int>(slots.tree_depth[s][row])) : pos;
        const float pos_val = static_cast<float>(rope_pos);

        if (!is_kv_group) {
            const bf16* q_src = row_qkv + head * kD;
            bf16* q_dst = q_out_all + static_cast<size_t>(global_row) * q_dim + head * kD;
            vec4 q0 = reinterpret_cast<const vec4*>(q_src)[lid];
            vec4 q1 = reinterpret_cast<const vec4*>(q_src + kHalf)[lid];
            float sum_sq = 0.0f;
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                const float x0 = static_cast<float>(q0[kk]);
                const float x1 = static_cast<float>(q1[kk]);
                sum_sq = sycl::fma(x0, x0, sum_sq);
                sum_sq = sycl::fma(x1, x1, sum_sq);
            }
            const float q_sum = sycl::reduce_over_group(sg, sum_sq, sycl::plus<float>());
            const float q_inv_rms = sycl::rsqrt(q_sum * (1.0f / static_cast<float>(kD)) + eps);
            const vec4 qn0 = reinterpret_cast<const vec4*>(q_norm)[lid];
            const vec4 qn1 = reinterpret_cast<const vec4*>(q_norm + kHalf)[lid];
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                q0[kk] = bf16(static_cast<float>(q0[kk]) * q_inv_rms * static_cast<float>(qn0[kk]));
                q1[kk] = bf16(static_cast<float>(q1[kk]) * q_inv_rms * static_cast<float>(qn1[kk]));
            }
            if constexpr (DoRope) {
                #pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    const int d = lid * 4 + kk;
                    const float freq = sycl::native::exp2(-static_cast<float>(d) * log2_theta_over_64);
                    const float angle = pos_val * freq;
                    const float c = sycl::native::cos(angle);
                    const float sn = sycl::native::sin(angle);
                    const float v0 = static_cast<float>(q0[kk]);
                    const float v1 = static_cast<float>(q1[kk]);
                    q0[kk] = bf16(v0 * c - v1 * sn);
                    q1[kk] = bf16(v1 * c + v0 * sn);
                }
            }
            reinterpret_cast<vec4*>(q_dst)[lid] = q0;
            reinterpret_cast<vec4*>(q_dst + kHalf)[lid] = q1;
            return;
        }

        const int ring_rows = slots.cache_rows[s];
        int slot = pos;
        if constexpr (IsRing) {
            if constexpr (Pow2Ring) slot = pos & (ring_rows - 1);
            else slot = pos % ring_rows;
        }
        const bf16* k_src = row_qkv + q_dim + head * kD;
        const bf16* v_src = row_qkv + q_dim + kv_dim + head * kD;
        vec4 k0 = reinterpret_cast<const vec4*>(k_src)[lid];
        vec4 k1 = reinterpret_cast<const vec4*>(k_src + kHalf)[lid];
        float sum_sq = 0.0f;
        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            const float x0 = static_cast<float>(k0[kk]);
            const float x1 = static_cast<float>(k1[kk]);
            sum_sq = sycl::fma(x0, x0, sum_sq);
            sum_sq = sycl::fma(x1, x1, sum_sq);
        }
        const float k_sum = sycl::reduce_over_group(sg, sum_sq, sycl::plus<float>());
        const float k_inv_rms = sycl::rsqrt(k_sum * (1.0f / static_cast<float>(kD)) + eps);
        const vec4 kn0 = reinterpret_cast<const vec4*>(k_norm)[lid];
        const vec4 kn1 = reinterpret_cast<const vec4*>(k_norm + kHalf)[lid];
        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            k0[kk] = bf16(static_cast<float>(k0[kk]) * k_inv_rms * static_cast<float>(kn0[kk]));
            k1[kk] = bf16(static_cast<float>(k1[kk]) * k_inv_rms * static_cast<float>(kn1[kk]));
        }
        if constexpr (DoRope) {
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                const int d = lid * 4 + kk;
                const float freq = sycl::native::exp2(-static_cast<float>(d) * log2_theta_over_64);
                const float angle = pos_val * freq;
                const float c = sycl::native::cos(angle);
                const float sn = sycl::native::sin(angle);
                const float v0 = static_cast<float>(k0[kk]);
                const float v1 = static_cast<float>(k1[kk]);
                k0[kk] = bf16(v0 * c - v1 * sn);
                k1[kk] = bf16(v1 * c + v0 * sn);
            }
        }
        const vec4 v0 = reinterpret_cast<const vec4*>(v_src)[lid];
        const vec4 v1 = reinterpret_cast<const vec4*>(v_src + kHalf)[lid];
        const size_t cache_base = (static_cast<size_t>(head) * static_cast<size_t>(ring_rows) +
                                   static_cast<size_t>(slot)) * kD;
        reinterpret_cast<vec4*>(slots.k_cache[s] + cache_base)[lid] = k0;
        reinterpret_cast<vec4*>(slots.k_cache[s] + cache_base + kHalf)[lid] = k1;
        reinterpret_cast<vec4*>(slots.v_cache[s] + cache_base)[lid] = v0;
        reinterpret_cast<vec4*>(slots.v_cache[s] + cache_base + kHalf)[lid] = v1;
    }
};

} // namespace

bool prepare_qkv_batch_d128_bf16(
    sycl::queue& q,
    const bf16* qkv_all, bf16* q_out_all,
    const bf16* q_norm, const bf16* k_norm,
    const MuseVerifyBatchBf16Slots& slots,
    int c, int max_rows, int num_heads_q, int num_kv_heads,
    bool is_ring, float eps, float theta) {
    if (!qkv_all || !q_out_all || !q_norm || !k_norm) return false;
    if (c < 1 || c > MuseVerifyBatchBf16Slots::kMaxSlots || max_rows < 1 ||
        num_heads_q <= 0 || num_kv_heads <= 0) {
        return false;
    }
    std::uintptr_t align_mask = reinterpret_cast<std::uintptr_t>(qkv_all) |
                                reinterpret_cast<std::uintptr_t>(q_out_all) |
                                reinterpret_cast<std::uintptr_t>(q_norm) |
                                reinterpret_cast<std::uintptr_t>(k_norm);
    bool all_pow2 = is_ring;
    for (int s = 0; s < c; ++s) {
        if (!slots.k_cache[s] || !slots.v_cache[s] || slots.cache_rows[s] <= 0 || slots.start_pos[s] < 0) {
            return false;
        }
        if (!is_ring && slots.start_pos[s] + slots.rows[s] > slots.cache_rows[s]) return false;
        if (is_ring && slots.rows[s] > slots.cache_rows[s]) return false;
        align_mask |= reinterpret_cast<std::uintptr_t>(slots.k_cache[s]) |
                      reinterpret_cast<std::uintptr_t>(slots.v_cache[s]);
        if (is_ring && (slots.cache_rows[s] & (slots.cache_rows[s] - 1)) != 0) all_pow2 = false;
    }
    if ((align_mask & 7u) != 0) return false;

    const bool do_rope = (theta > 0.0f);
    const float log2_t = do_rope ? (std::log2(theta) * 0.015625f) : 0.0f;
    const size_t wgs = static_cast<size_t>(max_rows) * static_cast<size_t>(num_heads_q + num_kv_heads);
    const sycl::nd_range<2> ndr(sycl::range<2>(static_cast<size_t>(c), wgs * 16u),
                                sycl::range<2>(1, 16u));
    if (do_rope) {
        if (is_ring) {
            if (all_pow2) q.parallel_for(ndr, MusePrepareQkvBatchD128Kernel<true, true, true>{qkv_all, q_out_all, q_norm, k_norm, slots, eps, log2_t, num_heads_q, num_kv_heads});
            else          q.parallel_for(ndr, MusePrepareQkvBatchD128Kernel<true, true, false>{qkv_all, q_out_all, q_norm, k_norm, slots, eps, log2_t, num_heads_q, num_kv_heads});
        } else {
            q.parallel_for(ndr, MusePrepareQkvBatchD128Kernel<true, false, false>{qkv_all, q_out_all, q_norm, k_norm, slots, eps, log2_t, num_heads_q, num_kv_heads});
        }
    } else {
        if (is_ring) {
            if (all_pow2) q.parallel_for(ndr, MusePrepareQkvBatchD128Kernel<false, true, true>{qkv_all, q_out_all, q_norm, k_norm, slots, eps, log2_t, num_heads_q, num_kv_heads});
            else          q.parallel_for(ndr, MusePrepareQkvBatchD128Kernel<false, true, false>{qkv_all, q_out_all, q_norm, k_norm, slots, eps, log2_t, num_heads_q, num_kv_heads});
        } else {
            q.parallel_for(ndr, MusePrepareQkvBatchD128Kernel<false, false, false>{qkv_all, q_out_all, q_norm, k_norm, slots, eps, log2_t, num_heads_q, num_kv_heads});
        }
    }
    return true;
}

bool attention_verify_gqa16_batch_bf16(
    sycl::queue& q,
    const bf16* q_all,
    const bf16* gate_all,
    bf16* out_all,
    float* partials,
    int total_rows,
    int max_rows,
    const MuseVerifyBatchBf16Slots& slots,
    int c,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int window,
    bool is_ring) {
    if (!q_all || !out_all || !partials) return false;
    if (c < 1 || c > MuseVerifyBatchBf16Slots::kMaxSlots || total_rows < 1 ||
        max_rows < 2 || max_rows > 16 || head_dim != 128 || num_kv_heads <= 0) {
        return false;
    }
    if (num_heads != num_kv_heads * 16) return false;
    bool all_pow2 = is_ring;
    for (int s = 0; s < c; ++s) {
        if (!slots.k_cache[s] || !slots.v_cache[s] || slots.cache_rows[s] <= 0 ||
            slots.start_pos[s] < 0 || slots.rows[s] < 1 || slots.rows[s] > max_rows) {
            return false;
        }
        if (!is_ring && slots.start_pos[s] + slots.rows[s] > slots.cache_rows[s]) return false;
        if (is_ring && window > 0 && slots.rows[s] > slots.cache_rows[s]) return false;
        if (is_ring && (slots.cache_rows[s] & (slots.cache_rows[s] - 1)) != 0) all_pow2 = false;
    }

    const size_t total_qh = static_cast<size_t>(total_rows) * static_cast<size_t>(num_heads);
    const size_t po_elems = total_qh * kMuseAttnVerifySplitK * 128u;
    const size_t pm_elems = total_qh * kMuseAttnVerifySplitK;
    float* partial_o = partials;
    float* partial_m = partials + po_elems;
    float* partial_l = partial_m + pm_elems;

    constexpr float kLog2e = 1.4426950408889634f;
    const float scale_log2e = (1.0f / std::sqrt(128.0f)) * kLog2e;
    const int q_chunks = (max_rows + 1) / 2;
    const size_t wgs1 = static_cast<size_t>(q_chunks) * static_cast<size_t>(num_kv_heads) * kMuseAttnVerifySplitK;
    const sycl::nd_range<2> ndr1(sycl::range<2>(static_cast<size_t>(c), wgs1 * 256u),
                                 sycl::range<2>(1, 256u));

    if (is_ring) {
        if (all_pow2) {
            if (slots.use_tree) {
                q.parallel_for(ndr1, MuseAttnVerifyGqa16BatchStage1Kernel<true, true, true>{
                    q_all, partial_o, partial_m, partial_l, slots, num_heads, num_kv_heads, window, scale_log2e});
            } else {
                q.parallel_for(ndr1, MuseAttnVerifyGqa16BatchStage1Kernel<true, true, false>{
                    q_all, partial_o, partial_m, partial_l, slots, num_heads, num_kv_heads, window, scale_log2e});
            }
        } else {
            if (slots.use_tree) {
                q.parallel_for(ndr1, MuseAttnVerifyGqa16BatchStage1Kernel<false, true, true>{
                    q_all, partial_o, partial_m, partial_l, slots, num_heads, num_kv_heads, window, scale_log2e});
            } else {
                q.parallel_for(ndr1, MuseAttnVerifyGqa16BatchStage1Kernel<false, true, false>{
                    q_all, partial_o, partial_m, partial_l, slots, num_heads, num_kv_heads, window, scale_log2e});
            }
        }
    } else {
        if (slots.use_tree) {
            q.parallel_for(ndr1, MuseAttnVerifyGqa16BatchStage1Kernel<false, false, true>{
                q_all, partial_o, partial_m, partial_l, slots, num_heads, num_kv_heads, window, scale_log2e});
        } else {
            q.parallel_for(ndr1, MuseAttnVerifyGqa16BatchStage1Kernel<false, false, false>{
                q_all, partial_o, partial_m, partial_l, slots, num_heads, num_kv_heads, window, scale_log2e});
        }
    }

    const size_t wgs2 = (total_qh + MuseAttnVerifyGqa16Stage2Kernel::kSgsPerWg - 1) /
                        MuseAttnVerifyGqa16Stage2Kernel::kSgsPerWg;
    const auto ndr2 = sycl::nd_range<1>(
        sycl::range<1>(wgs2 * MuseAttnVerifyGqa16Stage2Kernel::kWg),
        sycl::range<1>(MuseAttnVerifyGqa16Stage2Kernel::kWg));
    q.parallel_for(ndr2, MuseAttnVerifyGqa16Stage2Kernel{
        partial_o, partial_m, partial_l, gate_all, out_all, static_cast<int>(total_qh)});
    return true;
}

bool compact_kv_tree_bf16(sycl::queue& q, const MuseTreeCompactBf16Desc& desc) {
    if (desc.num_layers <= 0 || desc.num_layers > MuseTreeCompactBf16Desc::kMaxLayers ||
        desc.num_kv_heads <= 0 || desc.head_dim != 128 || desc.commit_len <= 1 ||
        desc.commit_len > MuseTreeCompactBf16Desc::kMaxPath) {
        return false;
    }
    bool need_any = false;
    for (int d = 1; d < desc.commit_len; ++d) {
        if (desc.path[d] < d || desc.path[d] >= MuseTreeCompactBf16Desc::kMaxPath) return false;
        if (desc.path[d] != d) need_any = true;
    }
    if (!need_any) return true;

    constexpr int kVec = 8;
    const int d_vecs = desc.head_dim / kVec; // 16
    const size_t total = static_cast<size_t>(desc.num_layers) *
                         static_cast<size_t>(desc.num_kv_heads) *
                         static_cast<size_t>(d_vecs);
    q.submit([&](sycl::handler& cgh) {
        cgh.parallel_for(sycl::range<1>(total), [=](sycl::id<1> idx) {
            using vec8 = sycl::vec<bf16, 8>;
            const int i = static_cast<int>(idx[0]);
            const int dv = i % d_vecs;
            const int lh = i / d_vecs;
            const int kv_h = lh % desc.num_kv_heads;
            const int lay = lh / desc.num_kv_heads;
            const int crows = desc.cache_rows[lay];
            const bool ring = (desc.is_ring[lay] != 0);
            const bool pow2 = ring && ((crows & (crows - 1)) == 0);
            const int mask = crows - 1;
            auto slot_of = [&](int p) -> int {
                if (!ring) return p;
                return pow2 ? (p & mask) : (p % crows);
            };
            const size_t head_base = static_cast<size_t>(kv_h) * static_cast<size_t>(crows) * 16u;
            vec8* k8 = reinterpret_cast<vec8*>(desc.k_cache[lay]) + head_base;
            vec8* v8 = reinterpret_cast<vec8*>(desc.v_cache[lay]) + head_base;
            // Sequential ascending d guarantees dst(d') = d' < d <= path[d] = src(d) -> zero RAW hazard.
            for (int d = 1; d < desc.commit_len; ++d) {
                const int src_rel = static_cast<int>(desc.path[d]);
                if (src_rel == d) continue;
                const size_t src_off = static_cast<size_t>(slot_of(desc.start_pos + src_rel)) * 16u + dv;
                const size_t dst_off = static_cast<size_t>(slot_of(desc.start_pos + d)) * 16u + dv;
                k8[dst_off] = k8[src_off];
                v8[dst_off] = v8[src_off];
            }
        });
    });
    return true;
}

} // namespace ops
