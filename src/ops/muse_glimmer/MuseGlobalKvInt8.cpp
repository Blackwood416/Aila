#include "MuseGlobalKvInt8.hpp"
#include "MuseGlimmerBnb4L0Ops.hpp"
#include "base/EnvUtils.hpp"

#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace ops {
namespace {

namespace esimd = sycl::ext::intel::esimd;
namespace esimd_ex = sycl::ext::intel::experimental::esimd;
constexpr auto kA16 = esimd::properties{esimd::alignment<16>};

// C11-3b: LSC streaming hints for GlobalInt8PrefillXmxI8Dpas1BarKernel.
// StreamMode: 0=default(ca,ca), 1=(st,ca) wins at all contexts, 2=(st,uc) for >=16K global KV.
template <int StreamMode>
inline esimd::simd<int8_t, 32> g8_load_kv32(const int8_t* p) {
    if constexpr (StreamMode == 1) {
        return esimd_ex::lsc_block_load<int8_t, 32, esimd_ex::lsc_data_size::default_size,
                                        esimd_ex::cache_hint::streaming,
                                        esimd_ex::cache_hint::cached>(p);
    } else if constexpr (StreamMode == 2) {
        return esimd_ex::lsc_block_load<int8_t, 32, esimd_ex::lsc_data_size::default_size,
                                        esimd_ex::cache_hint::streaming,
                                        esimd_ex::cache_hint::uncached>(p);
    } else {
        return esimd::block_load<int8_t, 32>(p, kA16);
    }
}
constexpr int kD = 128;
constexpr int kSplitK = kMuseAttnVerifySplitK; // 16
constexpr float kLog2e = 1.4426950408889634f;

inline void l0_check_g8(ze_result_t r, const char* what) {
    if (r != ZE_RESULT_SUCCESS) {
        std::ostringstream oss;
        oss << "MuseGlobalKvInt8: " << what << " failed (ze_result=0x" << std::hex << r << ")";
        throw std::runtime_error(oss.str());
    }
}

struct CachedL0KernelG8 {
    sycl::kernel_bundle<sycl::bundle_state::executable> bundle;
    sycl::kernel sk;
    ze_kernel_handle_t zk = nullptr;
};

struct KernelCacheKeyG8 {
    ze_context_handle_t zctx = nullptr;
    ze_device_handle_t zdev = nullptr;
    std::string name;
    bool operator==(const KernelCacheKeyG8& o) const noexcept {
        return zctx == o.zctx && zdev == o.zdev && name == o.name;
    }
};

struct KernelCacheHashG8 {
    size_t operator()(const KernelCacheKeyG8& k) const noexcept {
        size_t h = std::hash<uintptr_t>{}(reinterpret_cast<uintptr_t>(k.zctx));
        h ^= std::hash<uintptr_t>{}(reinterpret_cast<uintptr_t>(k.zdev)) + 0x9e3779b9u + (h << 6) + (h >> 2);
        h ^= std::hash<std::string>{}(k.name) + 0x9e3779b9u + (h << 6) + (h >> 2);
        return h;
    }
};

template <typename KernelT>
ze_kernel_handle_t get_or_load_g8(aurex::Context& actx, const std::string& name, int expected_args) {
    static std::mutex mu;
    static std::unordered_map<KernelCacheKeyG8, std::unique_ptr<CachedL0KernelG8>, KernelCacheHashG8> cache;
    const KernelCacheKeyG8 key{actx.ze_context(), actx.ze_device(), name};
    std::lock_guard<std::mutex> lk(mu);
    auto it = cache.find(key);
    if (it != cache.end()) return it->second->zk;

    auto bundle = sycl::get_kernel_bundle<sycl::bundle_state::executable>(
        actx.sycl_queue().get_context(), {actx.sycl_queue().get_device()},
        {sycl::get_kernel_id<KernelT>()});
    sycl::kernel sk = bundle.get_kernel(sycl::get_kernel_id<KernelT>());
    ze_kernel_handle_t zk = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(sk);
    ze_kernel_properties_t props{};
    props.stype = ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES;
    l0_check_g8(zeKernelGetProperties(zk, &props), "zeKernelGetProperties");
    if (aila::env::read_flag("AILA_L0_PROPS", false) ||
        props.spillMemSize != 0 || props.privateMemSize != 0) {
        std::fprintf(stderr, "[L0 %s] args=%u spill=%u priv=%u%s\n",
                     name.c_str(), props.numKernelArgs, props.spillMemSize, props.privateMemSize,
                     (props.spillMemSize != 0 || props.privateMemSize != 0) ? " [WARN: SPILL/PRIV]" : "");
    }
    if (expected_args > 0 && static_cast<int>(props.numKernelArgs) != expected_args) {
        std::ostringstream oss;
        oss << "MuseGlobalKvInt8: kernel " << name << " arg count mismatch (got="
            << props.numKernelArgs << ", expected=" << expected_args << ")";
        throw std::runtime_error(oss.str());
    }
    auto entry = std::make_unique<CachedL0KernelG8>(CachedL0KernelG8{std::move(bundle), std::move(sk), zk});
    cache.emplace(key, std::move(entry));
    return zk;
}

inline int8_t quant_sym_i8(float x, float inv_scale) {
    float q = sycl::rint(x * inv_scale);
    q = sycl::fmax(-127.0f, sycl::fmin(127.0f, q));
    return static_cast<int8_t>(static_cast<int>(q));
}

// --- 1. Eager symmetric INT8 KV store (prefill/decode, head_dim=128) ---
// Grid: rows * num_kv_heads WGs, WG=16 (1 SG per (row, kv_h), 8 dims/lane).
struct StoreGlobalKvInt8Kernel {
    const bf16* k_bf16;
    const bf16* v_bf16;
    int8_t* k_i8;
    int8_t* v_i8;
    float* k_scale;
    float* v_scale;
    int start_pos;
    int num_kv_heads;
    int cache_rows;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> item) const {
        const auto sg = item.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int gid = static_cast<int>(item.get_group(0));
        const int row = gid / num_kv_heads;
        const int kv_h = gid - row * num_kv_heads;
        const int abs_pos = start_pos + row;
        const int d_base = lane * 8;

        const size_t src_off = (static_cast<size_t>(row) * static_cast<size_t>(num_kv_heads) +
                                static_cast<size_t>(kv_h)) * kD + d_base;
        const size_t sc_off = static_cast<size_t>(kv_h) * static_cast<size_t>(cache_rows) +
                              static_cast<size_t>(abs_pos);
        const size_t dst_off = sc_off * kD + d_base;

        const auto kv = *reinterpret_cast<const sycl::vec<bf16, 8>*>(k_bf16 + src_off);
        const auto vv = *reinterpret_cast<const sycl::vec<bf16, 8>*>(v_bf16 + src_off);
        float kf[8], vf[8];
        float kamax = 0.0f, vamax = 0.0f;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            kf[e] = static_cast<float>(kv[e]);
            vf[e] = static_cast<float>(vv[e]);
            kamax = sycl::fmax(kamax, sycl::fabs(kf[e]));
            vamax = sycl::fmax(vamax, sycl::fabs(vf[e]));
        }
        kamax = sycl::reduce_over_group(sg, kamax, sycl::maximum<float>{});
        vamax = sycl::reduce_over_group(sg, vamax, sycl::maximum<float>{});
        const float ks = (kamax > 0.0f) ? (kamax * (1.0f / 127.0f)) : 1.0f;
        const float vs = (vamax > 0.0f) ? (vamax * (1.0f / 127.0f)) : 1.0f;
        const float kinv = 1.0f / ks;
        const float vinv = 1.0f / vs;

        sycl::vec<int8_t, 8> kq, vq;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            kq[e] = quant_sym_i8(kf[e], kinv);
            vq[e] = quant_sym_i8(vf[e], vinv);
        }
        *reinterpret_cast<sycl::vec<int8_t, 8>*>(k_i8 + dst_off) = kq;
        *reinterpret_cast<sycl::vec<int8_t, 8>*>(v_i8 + dst_off) = vq;
        if (lane == 0) {
            k_scale[sc_off] = ks;
            v_scale[sc_off] = vs;
        }
    }
};

// --- 2. L0 decode prepare QKV + INT8 global KV store (NoPE, rows=1) ---
// Grid: num_heads_q + num_kv_heads WGs, WG=16.
struct DecodePrepQkvGlobalInt8CtrlKernel {
    bf16* q_ptr;
    const bf16* k_ptr;
    const bf16* v_ptr;
    const bf16* q_norm;
    const bf16* k_norm;
    int8_t* k_i8;
    int8_t* v_i8;
    float* k_scale;
    float* v_scale;
    const aurex::GraphControl* d_ctrl;
    int num_heads_q;
    int cache_rows;
    float eps;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> item) const {
        const auto sg = item.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int gid = static_cast<int>(item.get_group(0));
        const int d_base = lane * 8;
        const int step = d_ctrl->step;

        if (gid < num_heads_q) {
            bf16* qh = q_ptr + static_cast<size_t>(gid) * kD + d_base;
            const auto qv = *reinterpret_cast<const sycl::vec<bf16, 8>*>(qh);
            const auto wv = *reinterpret_cast<const sycl::vec<bf16, 8>*>(q_norm + d_base);
            float qf[8];
            float sum_sq = 0.0f;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                qf[e] = static_cast<float>(qv[e]);
                sum_sq = sycl::fma(qf[e], qf[e], sum_sq);
            }
            sum_sq = sycl::reduce_over_group(sg, sum_sq, sycl::plus<float>{});
            const float inv = sycl::rsqrt(sum_sq * (1.0f / 128.0f) + eps);
            sycl::vec<bf16, 8> out;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                out[e] = bf16((qf[e] * inv) * static_cast<float>(wv[e]));
            }
            *reinterpret_cast<sycl::vec<bf16, 8>*>(qh) = out;
        } else {
            const int kv_h = gid - num_heads_q;
            const auto kv = *reinterpret_cast<const sycl::vec<bf16, 8>*>(
                k_ptr + static_cast<size_t>(kv_h) * kD + d_base);
            const auto vv = *reinterpret_cast<const sycl::vec<bf16, 8>*>(
                v_ptr + static_cast<size_t>(kv_h) * kD + d_base);
            const auto wk = *reinterpret_cast<const sycl::vec<bf16, 8>*>(k_norm + d_base);
            float kf[8], vf[8];
            float sum_sq = 0.0f, vamax = 0.0f;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                kf[e] = static_cast<float>(kv[e]);
                vf[e] = static_cast<float>(vv[e]);
                sum_sq = sycl::fma(kf[e], kf[e], sum_sq);
                vamax = sycl::fmax(vamax, sycl::fabs(vf[e]));
            }
            sum_sq = sycl::reduce_over_group(sg, sum_sq, sycl::plus<float>{});
            const float inv = sycl::rsqrt(sum_sq * (1.0f / 128.0f) + eps);
            float kamax = 0.0f;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                kf[e] = (kf[e] * inv) * static_cast<float>(wk[e]);
                kamax = sycl::fmax(kamax, sycl::fabs(kf[e]));
            }
            kamax = sycl::reduce_over_group(sg, kamax, sycl::maximum<float>{});
            vamax = sycl::reduce_over_group(sg, vamax, sycl::maximum<float>{});
            const float ks = (kamax > 0.0f) ? (kamax * (1.0f / 127.0f)) : 1.0f;
            const float vs = (vamax > 0.0f) ? (vamax * (1.0f / 127.0f)) : 1.0f;
            const float kinv = 1.0f / ks;
            const float vinv = 1.0f / vs;

            const size_t sc_off = static_cast<size_t>(kv_h) * static_cast<size_t>(cache_rows) +
                                  static_cast<size_t>(step);
            const size_t dst_off = sc_off * kD + d_base;
            sycl::vec<int8_t, 8> kq, vq;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                kq[e] = quant_sym_i8(kf[e], kinv);
                vq[e] = quant_sym_i8(vf[e], vinv);
            }
            *reinterpret_cast<sycl::vec<int8_t, 8>*>(k_i8 + dst_off) = kq;
            *reinterpret_cast<sycl::vec<int8_t, 8>*>(v_i8 + dst_off) = vq;
            if (lane == 0) {
                k_scale[sc_off] = ks;
                v_scale[sc_off] = vs;
            }
        }
    }
};

// --- 3. L0 verify prepare QKV + INT8 global KV store (NoPE, rows=2..16) ---
// Grid: rows * (num_heads_q + num_kv_heads) WGs, WG=16.
struct VerifyPrepQkvGlobalInt8CtrlKernel {
    const bf16* qkv_rows;
    bf16* q_out;
    const bf16* q_norm;
    const bf16* k_norm;
    int8_t* k_i8;
    int8_t* v_i8;
    float* k_scale;
    float* v_scale;
    const aurex::GraphControl* d_ctrl;
    int num_heads_q;
    int num_kv_heads;
    int cache_rows;
    float eps;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> item) const {
        const auto sg = item.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int gid = static_cast<int>(item.get_group(0));
        const int per_row = num_heads_q + num_kv_heads;
        const int row = gid / per_row;
        const int h_idx = gid - row * per_row;
        const int d_base = lane * 8;
        const int qkv_stride = (num_heads_q + 2 * num_kv_heads) * kD;
        const bf16* qkv_r = qkv_rows + static_cast<size_t>(row) * static_cast<size_t>(qkv_stride);

        if (h_idx < num_heads_q) {
            const auto qv = *reinterpret_cast<const sycl::vec<bf16, 8>*>(
                qkv_r + static_cast<size_t>(h_idx) * kD + d_base);
            const auto wv = *reinterpret_cast<const sycl::vec<bf16, 8>*>(q_norm + d_base);
            float qf[8];
            float sum_sq = 0.0f;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                qf[e] = static_cast<float>(qv[e]);
                sum_sq = sycl::fma(qf[e], qf[e], sum_sq);
            }
            sum_sq = sycl::reduce_over_group(sg, sum_sq, sycl::plus<float>{});
            const float inv = sycl::rsqrt(sum_sq * (1.0f / 128.0f) + eps);
            sycl::vec<bf16, 8> out;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                out[e] = bf16((qf[e] * inv) * static_cast<float>(wv[e]));
            }
            const size_t q_off = (static_cast<size_t>(row) * static_cast<size_t>(num_heads_q) +
                                  static_cast<size_t>(h_idx)) * kD + d_base;
            *reinterpret_cast<sycl::vec<bf16, 8>*>(q_out + q_off) = out;
        } else {
            const int kv_h = h_idx - num_heads_q;
            const int abs_pos = d_ctrl->step + row;
            const int q_dim = num_heads_q * kD;
            const int kv_dim = num_kv_heads * kD;
            const auto kv = *reinterpret_cast<const sycl::vec<bf16, 8>*>(
                qkv_r + q_dim + static_cast<size_t>(kv_h) * kD + d_base);
            const auto vv = *reinterpret_cast<const sycl::vec<bf16, 8>*>(
                qkv_r + q_dim + kv_dim + static_cast<size_t>(kv_h) * kD + d_base);
            const auto wk = *reinterpret_cast<const sycl::vec<bf16, 8>*>(k_norm + d_base);
            float kf[8], vf[8];
            float sum_sq = 0.0f, vamax = 0.0f;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                kf[e] = static_cast<float>(kv[e]);
                vf[e] = static_cast<float>(vv[e]);
                sum_sq = sycl::fma(kf[e], kf[e], sum_sq);
                vamax = sycl::fmax(vamax, sycl::fabs(vf[e]));
            }
            sum_sq = sycl::reduce_over_group(sg, sum_sq, sycl::plus<float>{});
            const float inv = sycl::rsqrt(sum_sq * (1.0f / 128.0f) + eps);
            float kamax = 0.0f;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                kf[e] = (kf[e] * inv) * static_cast<float>(wk[e]);
                kamax = sycl::fmax(kamax, sycl::fabs(kf[e]));
            }
            kamax = sycl::reduce_over_group(sg, kamax, sycl::maximum<float>{});
            vamax = sycl::reduce_over_group(sg, vamax, sycl::maximum<float>{});
            const float ks = (kamax > 0.0f) ? (kamax * (1.0f / 127.0f)) : 1.0f;
            const float vs = (vamax > 0.0f) ? (vamax * (1.0f / 127.0f)) : 1.0f;
            const float kinv = 1.0f / ks;
            const float vinv = 1.0f / vs;

            const size_t sc_off = static_cast<size_t>(kv_h) * static_cast<size_t>(cache_rows) +
                                  static_cast<size_t>(abs_pos);
            const size_t dst_off = sc_off * kD + d_base;
            sycl::vec<int8_t, 8> kq, vq;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                kq[e] = quant_sym_i8(kf[e], kinv);
                vq[e] = quant_sym_i8(vf[e], vinv);
            }
            *reinterpret_cast<sycl::vec<int8_t, 8>*>(k_i8 + dst_off) = kq;
            *reinterpret_cast<sycl::vec<int8_t, 8>*>(v_i8 + dst_off) = vq;
            if (lane == 0) {
                k_scale[sc_off] = ks;
                v_scale[sc_off] = vs;
            }
        }
    }
};

// --- 4. GQA-16 Split-K Decode/Verify Attention over INT8 Global KV ---
// WG=256 (16 SGs x 16 lanes = 16 Q heads sharing 1 KV head in L1/cache).
// Each WG covers 2 query rows (or 1 when rows==1) and 1 Split-K slice.
// 1.94x less DRAM traffic than BF16 KV!
template <bool UseCtrl>
struct GlobalInt8Stage1Kernel {
    const bf16* q_ptr;
    const int8_t* k_i8;
    const int8_t* v_i8;
    const float* k_scale;
    const float* v_scale;
    float* partial_o;
    float* partial_m;
    float* partial_l;
    const aurex::GraphControl* d_ctrl;
    int rows;
    int start_pos_val;
    int num_heads;
    int num_kv_heads;
    int cache_rows;
    float scale_log2e;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> item) const {
        const auto sg = item.get_sub_group();
        const int sg_id = static_cast<int>(sg.get_group_linear_id()); // 0..15 (Q head within KV group)
        const int lane = static_cast<int>(sg.get_local_linear_id());  // 0..15 (8 dims/lane)
        const int gid = static_cast<int>(item.get_group(0));

        const int split = gid % kSplitK;
        const int tmp = gid / kSplitK;
        const int kv_h = tmp % num_kv_heads;
        const int q_chunk = tmp / num_kv_heads;
        const int q_base = q_chunk * 2;
        const int q_cnt = (rows - q_base >= 2) ? 2 : 1;
        const int head = kv_h * 16 + sg_id;
        const int start_pos = UseCtrl ? d_ctrl->step : start_pos_val;
        const int d_base = lane * 8;
        const size_t ml_stride = static_cast<size_t>(num_heads) * kSplitK;

        const size_t q0_off = (static_cast<size_t>(q_base) * static_cast<size_t>(num_heads) +
                               static_cast<size_t>(head)) * kD + d_base;
        const auto q0v = *reinterpret_cast<const sycl::vec<bf16, 8>*>(q_ptr + q0_off);
        float q0[8], acc0[8], q1[8], acc1[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            q0[e] = static_cast<float>(q0v[e]);
            acc0[e] = 0.0f;
            q1[e] = 0.0f;
            acc1[e] = 0.0f;
        }
        if (q_cnt > 1) {
            const size_t q1_off = q0_off + static_cast<size_t>(num_heads) * kD;
            const auto q1v = *reinterpret_cast<const sycl::vec<bf16, 8>*>(q_ptr + q1_off);
#pragma unroll
            for (int e = 0; e < 8; ++e) q1[e] = static_cast<float>(q1v[e]);
        }

        const int max_hi = start_pos + q_base + q_cnt - 1;
        const int total_keys = max_hi + 1;
        // Contiguous Split-K slice: sequential DRAM streaming + hardware prefetch
        // (replaces stride-16 jumping across 2 KB cache lines).
        const int keys_per_split = (total_keys + kSplitK - 1) / kSplitK;
        const int s_beg = split * keys_per_split;
        const int s_end_raw = s_beg + keys_per_split;
        const int s_end = (s_end_raw < total_keys) ? s_end_raw : total_keys;

        const size_t kv_sc_base = static_cast<size_t>(kv_h) * static_cast<size_t>(cache_rows);
        const int8_t* k_head = k_i8 + kv_sc_base * kD + d_base;
        const int8_t* v_head = v_i8 + kv_sc_base * kD + d_base;
        const float* ks_head = k_scale + kv_sc_base;
        const float* vs_head = v_scale + kv_sc_base;

        float m0 = -1.0e30f, l0 = 0.0f;
        float m1 = -1.0e30f, l1 = 0.0f;
        const int hi0 = start_pos + q_base;
        const int hi1 = hi0 + 1;

        // Cooperative 16-key scale fetch: each lane loads 1 k_scale and 1 v_scale
        // for the 16-key block, then broadcasts via subgroup shuffle (16x fewer
        // uncoalesced scalar scale loads per key).
        for (int t_blk = s_beg; t_blk < s_end; t_blk += 16) {
            const int blk_rem = s_end - t_blk;
            const int blk_n = (blk_rem < 16) ? blk_rem : 16;
            const bool lane_valid = (lane < blk_n);
            const float ks_lane = lane_valid ? (ks_head[t_blk + lane] * scale_log2e) : 0.0f;
            const float vs_lane = lane_valid ? vs_head[t_blk + lane] : 0.0f;

            // Fast interior path when all 16 keys are strictly causal for both rows.
            const bool full_interior = (blk_n == 16) && (t_blk + 15 <= hi0);
            if (full_interior) {
#pragma unroll 4
                for (int kk = 0; kk < 16; ++kk) {
                    const int t = t_blk + kk;
                    const float ks = sycl::select_from_group(sg, ks_lane, static_cast<uint32_t>(kk));
                    const float vs = sycl::select_from_group(sg, vs_lane, static_cast<uint32_t>(kk));
                    const auto kq = *reinterpret_cast<const sycl::vec<int8_t, 8>*>(k_head + static_cast<size_t>(t) * kD);
                    const auto vq = *reinterpret_cast<const sycl::vec<int8_t, 8>*>(v_head + static_cast<size_t>(t) * kD);

                    float p0 = 0.0f;
#pragma unroll
                    for (int e = 0; e < 8; ++e) p0 = sycl::fma(q0[e], static_cast<float>(kq[e]), p0);
                    const float s0 = sycl::reduce_over_group(sg, p0, sycl::plus<float>{}) * ks;
                    const float sc0 = sycl::native::exp2(-sycl::fabs(s0 - m0));
                    const bool gt0 = (s0 > m0);
                    const float c0 = (l0 == 0.0f) ? 0.0f : (gt0 ? sc0 : 1.0f);
                    const float e0 = gt0 ? 1.0f : sc0;
                    m0 = gt0 ? s0 : m0;
                    l0 = sycl::fma(l0, c0, e0);
                    const float ev0 = e0 * vs;
#pragma unroll
                    for (int e = 0; e < 8; ++e) acc0[e] = sycl::fma(ev0, static_cast<float>(vq[e]), acc0[e] * c0);

                    if (q_cnt > 1) {
                        float p1 = 0.0f;
#pragma unroll
                        for (int e = 0; e < 8; ++e) p1 = sycl::fma(q1[e], static_cast<float>(kq[e]), p1);
                        const float s1 = sycl::reduce_over_group(sg, p1, sycl::plus<float>{}) * ks;
                        const float sc1 = sycl::native::exp2(-sycl::fabs(s1 - m1));
                        const bool gt1 = (s1 > m1);
                        const float c1 = (l1 == 0.0f) ? 0.0f : (gt1 ? sc1 : 1.0f);
                        const float e1 = gt1 ? 1.0f : sc1;
                        m1 = gt1 ? s1 : m1;
                        l1 = sycl::fma(l1, c1, e1);
                        const float ev1 = e1 * vs;
#pragma unroll
                        for (int e = 0; e < 8; ++e) acc1[e] = sycl::fma(ev1, static_cast<float>(vq[e]), acc1[e] * c1);
                    }
                }
            } else {
                for (int kk = 0; kk < blk_n; ++kk) {
                    const int t = t_blk + kk;
                    const float ks = sycl::select_from_group(sg, ks_lane, static_cast<uint32_t>(kk));
                    const float vs = sycl::select_from_group(sg, vs_lane, static_cast<uint32_t>(kk));
                    const auto kq = *reinterpret_cast<const sycl::vec<int8_t, 8>*>(k_head + static_cast<size_t>(t) * kD);
                    const auto vq = *reinterpret_cast<const sycl::vec<int8_t, 8>*>(v_head + static_cast<size_t>(t) * kD);

                    if (t <= hi0) {
                        float p0 = 0.0f;
#pragma unroll
                        for (int e = 0; e < 8; ++e) p0 = sycl::fma(q0[e], static_cast<float>(kq[e]), p0);
                        const float s0 = sycl::reduce_over_group(sg, p0, sycl::plus<float>{}) * ks;
                        const float sc0 = sycl::native::exp2(-sycl::fabs(s0 - m0));
                        const bool gt0 = (s0 > m0);
                        const float c0 = (l0 == 0.0f) ? 0.0f : (gt0 ? sc0 : 1.0f);
                        const float e0 = gt0 ? 1.0f : sc0;
                        m0 = gt0 ? s0 : m0;
                        l0 = sycl::fma(l0, c0, e0);
                        const float ev0 = e0 * vs;
#pragma unroll
                        for (int e = 0; e < 8; ++e) acc0[e] = sycl::fma(ev0, static_cast<float>(vq[e]), acc0[e] * c0);
                    }
                    if (q_cnt > 1 && t <= hi1) {
                        float p1 = 0.0f;
#pragma unroll
                        for (int e = 0; e < 8; ++e) p1 = sycl::fma(q1[e], static_cast<float>(kq[e]), p1);
                        const float s1 = sycl::reduce_over_group(sg, p1, sycl::plus<float>{}) * ks;
                        const float sc1 = sycl::native::exp2(-sycl::fabs(s1 - m1));
                        const bool gt1 = (s1 > m1);
                        const float c1 = (l1 == 0.0f) ? 0.0f : (gt1 ? sc1 : 1.0f);
                        const float e1 = gt1 ? 1.0f : sc1;
                        m1 = gt1 ? s1 : m1;
                        l1 = sycl::fma(l1, c1, e1);
                        const float ev1 = e1 * vs;
#pragma unroll
                        for (int e = 0; e < 8; ++e) acc1[e] = sycl::fma(ev1, static_cast<float>(vq[e]), acc1[e] * c1);
                    }
                }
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
        for (int e = 0; e < 8; ++e) out0[e] = acc0[e];
        *reinterpret_cast<sycl::vec<float, 8>*>(partial_o + ml_idx0 * kD + d_base) = out0;

        if (q_cnt > 1) {
            const size_t ml_idx1 = static_cast<size_t>(q_base + 1) * ml_stride +
                                   static_cast<size_t>(head) * kSplitK + split;
            if (lane == 0) {
                partial_m[ml_idx1] = m1;
                partial_l[ml_idx1] = l1;
            }
            sycl::vec<float, 8> out1;
#pragma unroll
            for (int e = 0; e < 8; ++e) out1[e] = acc1[e];
            *reinterpret_cast<sycl::vec<float, 8>*>(partial_o + ml_idx1 * kD + d_base) = out1;
        }
    }
};

struct GlobalInt8Stage2Kernel {
    static constexpr int kSgsPerWg = 8;
    static constexpr int kWg = kSgsPerWg * 16;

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

        const int d_base = lane * 8;
        float acc[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) acc[e] = 0.0f;
        for (int s = 0; s < kSplitK; ++s) {
            const float ws = sycl::group_broadcast(sg, alpha_s, s);
            if (ws > 0.0f) {
                const auto ov = *reinterpret_cast<const sycl::vec<float, 8>*>(
                    partial_o + (base_ml + s) * kD + d_base);
#pragma unroll
                for (int e = 0; e < 8; ++e) acc[e] = sycl::fma(ov[e], ws, acc[e]);
            }
        }

        const size_t out_off = static_cast<size_t>(qh) * kD + d_base;
        sycl::vec<bf16, 8> out_v;
        if (gate_ptr) {
            const auto gv = *reinterpret_cast<const sycl::vec<bf16, 8>*>(gate_ptr + out_off);
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float g = static_cast<float>(gv[e]);
                const float sig = 1.0f / (1.0f + sycl::native::exp(-g));
                out_v[e] = bf16((acc[e] * inv_l) * sig);
            }
        } else {
#pragma unroll
            for (int e = 0; e < 8; ++e) out_v[e] = bf16(acc[e] * inv_l);
        }
        *reinterpret_cast<sycl::vec<bf16, 8>*>(out_ptr + out_off) = out_v;
    }
};

// --- 5. ESIMD XMX dpas 32-key 4-row Prefill Attention over INT8 Global KV ---
// Reads INT8 K/V (2x less DRAM than BF16), dequantizes once inside Phase 0 into
// 24 KB SLM B_bf / B_v tiles reused by all 4 query rows x 8 Q heads!
SYCL_ESIMD_FUNCTION inline esimd::simd<uint32_t, 32> g8_transpose_8x4_u32_reg(
    esimd::simd<uint32_t, 4> r0, esimd::simd<uint32_t, 4> r1,
    esimd::simd<uint32_t, 4> r2, esimd::simd<uint32_t, 4> r3,
    esimd::simd<uint32_t, 4> r4, esimd::simd<uint32_t, 4> r5,
    esimd::simd<uint32_t, 4> r6, esimd::simd<uint32_t, 4> r7) {
    esimd::simd<uint32_t, 8> t0, t1, t2, t3;
    t0.select<4, 2>(0) = r0; t0.select<4, 2>(1) = r1;
    t1.select<4, 2>(0) = r2; t1.select<4, 2>(1) = r3;
    t2.select<4, 2>(0) = r4; t2.select<4, 2>(1) = r5;
    t3.select<4, 2>(0) = r6; t3.select<4, 2>(1) = r7;
    auto q0 = t0.bit_cast_view<uint64_t>();
    auto q1 = t1.bit_cast_view<uint64_t>();
    auto q2 = t2.bit_cast_view<uint64_t>();
    auto q3 = t3.bit_cast_view<uint64_t>();
    esimd::simd<uint64_t, 8> u_lo, u_hi;
    u_lo.select<4, 2>(0) = q0; u_lo.select<4, 2>(1) = q1;
    u_hi.select<4, 2>(0) = q2; u_hi.select<4, 2>(1) = q3;
    auto lo32 = u_lo.bit_cast_view<uint32_t>();
    auto hi32 = u_hi.bit_cast_view<uint32_t>();
    esimd::simd<uint32_t, 32> out;
    out.select<4, 1>(0)  = lo32.select<4, 1>(0);
    out.select<4, 1>(4)  = hi32.select<4, 1>(0);
    out.select<4, 1>(8)  = lo32.select<4, 1>(4);
    out.select<4, 1>(12) = hi32.select<4, 1>(4);
    out.select<4, 1>(16) = lo32.select<4, 1>(8);
    out.select<4, 1>(20) = hi32.select<4, 1>(8);
    out.select<4, 1>(24) = lo32.select<4, 1>(12);
    out.select<4, 1>(28) = hi32.select<4, 1>(12);
    return out;
}

template <bool HasGate>
struct GlobalInt8PrefillXmx32KeyKernel {
    static constexpr int kRowsPerWg = 4;
    static constexpr int kWg = kRowsPerWg * 2;
    static constexpr int kDSlice = 64;
    static constexpr int kGTile = 8;
    static constexpr int kAccElems = kGTile * 8;
    static constexpr int kAElems = kGTile * 16;
    static constexpr uint32_t kKBase = 0u;
    static constexpr uint32_t kVBase = 8192u;
    static constexpr uint32_t kSBase = 16384u;
    static constexpr uint32_t kSlmBytes = 24576u;

    const bf16* Q;
    const int8_t* K_i8;
    const int8_t* V_i8;
    const float* K_sc;
    const float* V_sc;
    const bf16* gate;
    bf16* O;
    int rows;
    int start_pos;
    int num_heads;
    int num_kv_heads;
    int cache_rows;
    int window;
    float scale_log2e;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>};
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();

        const int group_id = static_cast<int>(it.get_group(0));
        const int tid = static_cast<int>(it.get_local_linear_id());
        const int r_loc = tid >> 1;
        const int dh = tid & 1;
        const int d_base = dh * kDSlice;

        const int groups_per_row = num_heads / kGTile;
        const int row_groups = (rows + kRowsPerWg - 1) / kRowsPerWg;
        const int rg = (row_groups - 1) - (group_id / groups_per_row);
        const int g_idx = group_id % groups_per_row;
        const int row0 = rg * kRowsPerWg;
        const int row_last = (row0 + kRowsPerWg - 1 < rows) ? (row0 + kRowsPerWg - 1) : (rows - 1);
        const int my_row = row0 + r_loc;
        const bool row_valid = (my_row < rows);
        const int h0 = g_idx * kGTile;
        const int kv_h = h0 / 16;

        const int win_lo = (window > 0 && (start_pos + row0) - window + 1 > 0)
                               ? ((start_pos + row0) - window + 1) : 0;
        const int win_hi = start_pos + row_last;
        const int my_abs_q = row_valid ? (start_pos + my_row) : (start_pos + row0);
        const int my_lo = (window > 0 && my_abs_q - window + 1 > 0)
                              ? (my_abs_q - window + 1) : 0;
        const int my_hi = my_abs_q;

        esimd::simd<bf16, kAElems> Q_reg[4];
        if (row_valid) {
#pragma unroll
            for (int q = 0; q < kGTile; ++q) {
                const size_t q_off = (static_cast<size_t>(my_row) * static_cast<size_t>(num_heads) +
                                      static_cast<size_t>(h0 + q)) * kD + d_base;
                esimd::simd<bf16, 64> qv = esimd::block_load<bf16, 64>(Q + q_off, kA16);
                Q_reg[0].template select<16, 1>(q * 16) = qv.template select<16, 1>(0);
                Q_reg[1].template select<16, 1>(q * 16) = qv.template select<16, 1>(16);
                Q_reg[2].template select<16, 1>(q * 16) = qv.template select<16, 1>(32);
                Q_reg[3].template select<16, 1>(q * 16) = qv.template select<16, 1>(48);
            }
        }

        esimd::simd<float, kAccElems> O_acc[8];
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) O_acc[nt] = 0.0f;
        esimd::simd<float, kGTile> running_max(-1.0e30f);
        esimd::simd<float, kGTile> running_sum(0.0f);
        bool has_any_tile = false;

        const size_t kv_sc_base = static_cast<size_t>(kv_h) * static_cast<size_t>(cache_rows);
        const int8_t* k_head = K_i8 + kv_sc_base * kD;
        const int8_t* v_head = V_i8 + kv_sc_base * kD;
        const float* ks_head = K_sc + kv_sc_base;
        const float* vs_head = V_sc + kv_sc_base;
        const esimd::simd<int, 16> iota16(0, 1);

        for (int t0 = win_lo; t0 <= win_hi; t0 += 32) {
            const int tile_valid = (win_hi + 1 - t0) < 32 ? (win_hi + 1 - t0) : 32;

            // Phase 0: threads 0..3 load INT8 K + dequant to BF16 + transpose;
            //          threads 4..7 load INT8 V + dequant to BF16 + pre-pack B_v.
            if (tid < 4) {
                const int kth = tid >> 1;
                const int kdh = tid & 1;
                const int kd_off = kdh * kDSlice;
#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    esimd::simd<uint32_t, 32> kr[8];
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const int li = sub * 16 + kth * 8 + j;
                        const int slot = (li < tile_valid) ? (t0 + li) : 0;
                        esimd::simd<int8_t, 64> qk = esimd::block_load<int8_t, 64>(
                            k_head + static_cast<size_t>(slot) * kD + kd_off, kA16);
                        const float s = (li < tile_valid) ? ks_head[slot] : 0.0f;
                        esimd::simd<bf16, 64> bk = esimd::convert<bf16>(esimd::convert<float>(qk) * s);
                        kr[j] = bk.template bit_cast_view<uint32_t>().read();
                    }
#pragma unroll
                    for (int ks = 0; ks < 4; ++ks) {
                        const int u0 = ks * 8;
                        esimd::simd<uint32_t, 64> B_u32;
                        B_u32.template select<32, 1>(0) = g8_transpose_8x4_u32_reg(
                            kr[0].template select<4, 1>(u0).read(),
                            kr[1].template select<4, 1>(u0).read(),
                            kr[2].template select<4, 1>(u0).read(),
                            kr[3].template select<4, 1>(u0).read(),
                            kr[4].template select<4, 1>(u0).read(),
                            kr[5].template select<4, 1>(u0).read(),
                            kr[6].template select<4, 1>(u0).read(),
                            kr[7].template select<4, 1>(u0).read());
                        B_u32.template select<32, 1>(32) = g8_transpose_8x4_u32_reg(
                            kr[0].template select<4, 1>(u0 + 4).read(),
                            kr[1].template select<4, 1>(u0 + 4).read(),
                            kr[2].template select<4, 1>(u0 + 4).read(),
                            kr[3].template select<4, 1>(u0 + 4).read(),
                            kr[4].template select<4, 1>(u0 + 4).read(),
                            kr[5].template select<4, 1>(u0 + 4).read(),
                            kr[6].template select<4, 1>(u0 + 4).read(),
                            kr[7].template select<4, 1>(u0 + 4).read());
                        const uint32_t dst_off = kKBase + static_cast<uint32_t>(((((sub * 2 + kth) * 2 + kdh) * 4) + ks) * 256);
                        esimd::slm_block_store<uint32_t, 64>(dst_off, B_u32);
                    }
                }
            } else {
                const int vt = tid - 4;
                const int v_sub = vt >> 1;
                const int v_dh = vt & 1;
                const int vd_off = v_dh * kDSlice;
                esimd::simd<bf16, 128> bv[8];
#pragma unroll
                for (int kp = 0; kp < 8; ++kp) {
                    const int le = v_sub * 16 + kp * 2 + 0;
                    const int lo = v_sub * 16 + kp * 2 + 1;
                    const int se = (le < tile_valid) ? (t0 + le) : 0;
                    const int so = (lo < tile_valid) ? (t0 + lo) : 0;
                    esimd::simd<int8_t, 64> qe = esimd::block_load<int8_t, 64>(
                        v_head + static_cast<size_t>(se) * kD + vd_off, kA16);
                    esimd::simd<int8_t, 64> qo = esimd::block_load<int8_t, 64>(
                        v_head + static_cast<size_t>(so) * kD + vd_off, kA16);
                    const float fse = (le < tile_valid) ? vs_head[se] : 0.0f;
                    const float fso = (lo < tile_valid) ? vs_head[so] : 0.0f;
                    esimd::simd<bf16, 64> ve = esimd::convert<bf16>(esimd::convert<float>(qe) * fse);
                    esimd::simd<bf16, 64> vo = esimd::convert<bf16>(esimd::convert<float>(qo) * fso);
#pragma unroll
                    for (int nt = 0; nt < 8; ++nt) {
                        bv[nt].template select<8, 2>(kp * 16 + 0) = ve.template select<8, 1>(nt * 8);
                        bv[nt].template select<8, 2>(kp * 16 + 1) = vo.template select<8, 1>(nt * 8);
                    }
                }
#pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    const uint32_t dst_off = kVBase + static_cast<uint32_t>(((v_sub * 2 + v_dh) * 8 + nt) * 256);
                    esimd::slm_block_store<bf16, 128>(dst_off, bv[nt]);
                }
            }
            esimd::barrier();

            const bool tile_active = row_valid && (t0 <= my_hi);
            if (tile_active) {
#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
#pragma unroll
                    for (int th = 0; th < 2; ++th) {
                        esimd::simd<float, kAccElems> s_part(0.0f);
#pragma unroll
                        for (int ks = 0; ks < 4; ++ks) {
                            const uint32_t k_off = kKBase + static_cast<uint32_t>(((((sub * 2 + th) * 2 + dh) * 4) + ks) * 256);
                            esimd::simd<uint32_t, 64> B_u32 = esimd::slm_block_load<uint32_t, 64>(k_off);
                            esimd::simd<bf16, 128> B_bf = B_u32.template bit_cast_view<bf16>().read();
                            s_part = esimd::xmx::dpas<8, kGTile, float>(s_part, B_bf, Q_reg[ks]);
                        }
                        const uint32_t s_off = kSBase + static_cast<uint32_t>((((r_loc * 2 + dh) * 2 + sub) * 2 + th) * 256);
                        esimd::slm_block_store<float, kAccElems>(s_off, s_part);
                    }
                }
            }
            esimd::barrier();

            if (tile_active) {
                const uint32_t s0_base = kSBase + static_cast<uint32_t>((r_loc * 2 * 4) * 256);
                const uint32_t s1_base = kSBase + static_cast<uint32_t>(((r_loc * 2 + 1) * 4) * 256);
                esimd::simd<float, kAccElems> s00 =
                    esimd::slm_block_load<float, kAccElems>(s0_base + 0u) +
                    esimd::slm_block_load<float, kAccElems>(s1_base + 0u);
                esimd::simd<float, kAccElems> s01 =
                    esimd::slm_block_load<float, kAccElems>(s0_base + 256u) +
                    esimd::slm_block_load<float, kAccElems>(s1_base + 256u);
                esimd::simd<float, kAccElems> s10 =
                    esimd::slm_block_load<float, kAccElems>(s0_base + 512u) +
                    esimd::slm_block_load<float, kAccElems>(s1_base + 512u);
                esimd::simd<float, kAccElems> s11 =
                    esimd::slm_block_load<float, kAccElems>(s0_base + 768u) +
                    esimd::slm_block_load<float, kAccElems>(s1_base + 768u);

                const esimd::simd<int, 16> k0 = iota16 + t0;
                const esimd::simd<int, 16> k1 = iota16 + (t0 + 16);
                const esimd::simd_mask<16> inv0 = (k0 < my_lo) | (k0 > my_hi);
                const esimd::simd_mask<16> inv1 = (k1 < my_lo) | (k1 > my_hi);
                const bool full_valid = (t0 >= my_lo) && (t0 + 31 <= my_hi);

                esimd::simd<bf16, kAElems> P_hi0, P_lo0, P_hi1, P_lo1;
#pragma unroll
                for (int q = 0; q < kGTile; ++q) {
                    esimd::simd<float, 16> sc0, sc1;
                    sc0.template select<8, 1>(0) = s00.template select<8, 1>(q * 8) * scale_log2e;
                    sc0.template select<8, 1>(8) = s01.template select<8, 1>(q * 8) * scale_log2e;
                    sc1.template select<8, 1>(0) = s10.template select<8, 1>(q * 8) * scale_log2e;
                    sc1.template select<8, 1>(8) = s11.template select<8, 1>(q * 8) * scale_log2e;
                    if (!full_valid) {
                        sc0.merge(-1.0e30f, inv0);
                        sc1.merge(-1.0e30f, inv1);
                    }
                    const float m0 = esimd::hmax<float>(sc0);
                    const float m1 = esimd::hmax<float>(sc1);
                    const float tile_max = (m0 > m1) ? m0 : m1;
                    const float prev_max = float(running_max[q]);
                    const float new_max = !has_any_tile ? tile_max : ((tile_max > prev_max) ? tile_max : prev_max);
                    const float rescale = !has_any_tile ? 0.0f : esimd::exp2(prev_max - new_max);

                    esimd::simd<float, 16> pf0 = esimd::exp2(esimd::max<float>(sc0 - new_max, -126.0f));
                    esimd::simd<float, 16> pf1 = esimd::exp2(esimd::max<float>(sc1 - new_max, -126.0f));
                    if (!full_valid) {
                        pf0.merge(0.0f, inv0);
                        pf1.merge(0.0f, inv1);
                    }
                    running_sum[q] = float(running_sum[q]) * rescale +
                                     esimd::reduce<float>(pf0 + pf1, std::plus<>{});
                    running_max[q] = new_max;

                    esimd::simd<bf16, 16> ph0 = esimd::convert<bf16>(pf0);
                    esimd::simd<bf16, 16> pl0 = esimd::convert<bf16>(pf0 - esimd::convert<float>(ph0));
                    esimd::simd<bf16, 16> ph1 = esimd::convert<bf16>(pf1);
                    esimd::simd<bf16, 16> pl1 = esimd::convert<bf16>(pf1 - esimd::convert<float>(ph1));
                    P_hi0.template select<16, 1>(q * 16) = ph0;
                    P_lo0.template select<16, 1>(q * 16) = pl0;
                    P_hi1.template select<16, 1>(q * 16) = ph1;
                    P_lo1.template select<16, 1>(q * 16) = pl1;
#pragma unroll
                    for (int nt = 0; nt < 8; ++nt) {
                        O_acc[nt].template select<8, 1>(q * 8) *= rescale;
                    }
                }
                has_any_tile = true;

                const uint32_t v0_base = kVBase + static_cast<uint32_t>(dh * 8 * 256);
                const uint32_t v1_base = kVBase + static_cast<uint32_t>(((2 + dh) * 8) * 256);
#pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    esimd::simd<bf16, 128> bv0 = esimd::slm_block_load<bf16, 128>(v0_base + static_cast<uint32_t>(nt * 256));
                    O_acc[nt] = esimd::xmx::dpas<8, kGTile, float>(O_acc[nt], bv0, P_hi0);
                    O_acc[nt] = esimd::xmx::dpas<8, kGTile, float>(O_acc[nt], bv0, P_lo0);
                    esimd::simd<bf16, 128> bv1 = esimd::slm_block_load<bf16, 128>(v1_base + static_cast<uint32_t>(nt * 256));
                    O_acc[nt] = esimd::xmx::dpas<8, kGTile, float>(O_acc[nt], bv1, P_hi1);
                    O_acc[nt] = esimd::xmx::dpas<8, kGTile, float>(O_acc[nt], bv1, P_lo1);
                }
            }
            esimd::barrier();
        }

        if (!row_valid) return;
#pragma unroll
        for (int q = 0; q < kGTile; ++q) {
            const float rsum = float(running_sum[q]);
            const float inv_sum = (rsum > 0.0f) ? (1.0f / rsum) : 0.0f;
            esimd::simd<float, 64> out_f;
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                out_f.template select<8, 1>(nt * 8) = O_acc[nt].template select<8, 1>(q * 8) * inv_sum;
            }
            const size_t out_off = (static_cast<size_t>(my_row) * static_cast<size_t>(num_heads) +
                                    static_cast<size_t>(h0 + q)) * kD + d_base;
            if constexpr (HasGate) {
                esimd::simd<float, 64> gv = esimd::convert<float>(esimd::block_load<bf16, 64>(gate + out_off, kA16));
                esimd::simd<float, 64> sig = 1.0f / (1.0f + esimd::exp(-gv));
                out_f *= sig;
            }
            esimd::block_store<bf16, 64>(O + out_off, esimd::convert<bf16>(out_f), kA16);
        }
    }
};

// --- 5b. Native INT8 s8xs8 / u8xs8 XMX dpas 32-key 4-row Prefill Attention (262 TOPS) ---
// Keeps K/V in pure int8 in 16.6 KB SLM (zero int8->f32->bf16 dequant in Phase 0),
// runs 2x fewer Q*K^T dpas (K=32, s8xs8) and 4x fewer P*V dpas (K=32, u8xs8 with
// per-key v_scale folded into P_u8!).
template <bool HasGate>
struct GlobalInt8PrefillXmxI8DpasKernel {
    static constexpr int kRowsPerWg = 4;
    static constexpr int kWg = kRowsPerWg * 2;
    static constexpr int kDSlice = 64;
    static constexpr int kGTile = 8;
    static constexpr int kAccElems = kGTile * 8;
    static constexpr uint32_t kKBase = 0u;      // 4096 B: [sub=2][kth=2][kdh=2][ks=2] x 256 B
    static constexpr uint32_t kVBase = 4096u;   // 4096 B: [vdh=2][nt=8][vsub=2] x 128 B
    static constexpr uint32_t kSBase = 8192u;   // 8192 B: [r_loc=4][dh=2][sub=2][th=2] x 256 B
    static constexpr uint32_t kKScBase = 16384u;//  128 B: 32 x float
    static constexpr uint32_t kVScBase = 16512u;//  128 B: 32 x float
    static constexpr uint32_t kSlmBytes = 16640u;

    const bf16* Q;
    const int8_t* K_i8;
    const int8_t* V_i8;
    const float* K_sc;
    const float* V_sc;
    const bf16* gate;
    bf16* O;
    int rows;
    int start_pos;
    int num_heads;
    int num_kv_heads;
    int cache_rows;
    int window;
    float scale_log2e;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>};
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();

        const int group_id = static_cast<int>(it.get_group(0));
        const int tid = static_cast<int>(it.get_local_linear_id());
        const int r_loc = tid >> 1;
        const int dh = tid & 1;
        const int d_base = dh * kDSlice;

        const int groups_per_row = num_heads / kGTile;
        const int row_groups = (rows + kRowsPerWg - 1) / kRowsPerWg;
        const int rg = (row_groups - 1) - (group_id / groups_per_row);
        const int g_idx = group_id % groups_per_row;
        const int row0 = rg * kRowsPerWg;
        const int row_last = (row0 + kRowsPerWg - 1 < rows) ? (row0 + kRowsPerWg - 1) : (rows - 1);
        const int my_row = row0 + r_loc;
        const bool row_valid = (my_row < rows);
        const int h0 = g_idx * kGTile;
        const int kv_h = h0 / 16;

        const int win_lo = (window > 0 && (start_pos + row0) - window + 1 > 0)
                               ? ((start_pos + row0) - window + 1) : 0;
        const int win_hi = start_pos + row_last;
        const int my_abs_q = row_valid ? (start_pos + my_row) : (start_pos + row0);
        const int my_lo = (window > 0 && my_abs_q - window + 1 > 0)
                              ? (my_abs_q - window + 1) : 0;
        const int my_hi = my_abs_q;

        // Quantize Q[my_row, h0..h0+7, d_base..d_base+63] once into 2 x K=32 s8 tiles.
        esimd::simd<int8_t, 256> Q_i8[2];
        esimd::simd<float, kGTile> q_sc_scaled(0.0f);
        if (row_valid) {
#pragma unroll
            for (int q = 0; q < kGTile; ++q) {
                const size_t q_off = (static_cast<size_t>(my_row) * static_cast<size_t>(num_heads) +
                                      static_cast<size_t>(h0 + q)) * kD + d_base;
                esimd::simd<float, 64> qf = esimd::convert<float>(esimd::block_load<bf16, 64>(Q + q_off, kA16));
                const float amax = esimd::hmax<float>(esimd::abs<float>(qf));
                const float qs = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 1.0f;
                const float qinv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                q_sc_scaled[q] = qs * scale_log2e;
                esimd::simd<float, 64> qscaled = qf * qinv;
                esimd::simd<float, 64> qn = esimd::max<float>(-127.0f, esimd::min<float>(127.0f, esimd::rnde<float>(qscaled)));
                esimd::simd<int8_t, 64> qi = esimd::convert<int8_t>(qn);
                Q_i8[0].template select<32, 1>(q * 32) = qi.template select<32, 1>(0);
                Q_i8[1].template select<32, 1>(q * 32) = qi.template select<32, 1>(32);
            }
        }

        esimd::simd<float, kAccElems> O_acc[8];
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) O_acc[nt] = 0.0f;
        esimd::simd<float, kGTile> running_max(-1.0e30f);
        esimd::simd<float, kGTile> running_sum(0.0f);
        bool has_any_tile = false;

        const size_t kv_sc_base = static_cast<size_t>(kv_h) * static_cast<size_t>(cache_rows);
        const int8_t* k_head = K_i8 + kv_sc_base * kD;
        const int8_t* v_head = V_i8 + kv_sc_base * kD;
        const float* ks_head = K_sc + kv_sc_base;
        const float* vs_head = V_sc + kv_sc_base;
        const esimd::simd<int, 16> iota16(0, 1);

        for (int t0 = win_lo; t0 <= win_hi; t0 += 32) {
            const int tile_valid = (win_hi + 1 - t0) < 32 ? (win_hi + 1 - t0) : 32;

            // Cooperative load of 32 K/V float scales into SLM (128 B each).
            if (tid < 4) {
                const int s0 = tid * 8;
                esimd::simd<float, 8> sv(0.0f);
                if (s0 + 8 <= tile_valid) {
                    sv = esimd::block_load<float, 8>(ks_head + t0 + s0);
                } else {
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        if (s0 + j < tile_valid) sv[j] = ks_head[t0 + s0 + j];
                    }
                }
                esimd::slm_block_store<float, 8>(kKScBase + static_cast<uint32_t>(s0 * 4), sv);
            } else {
                const int s0 = (tid - 4) * 8;
                esimd::simd<float, 8> sv(0.0f);
                if (s0 + 8 <= tile_valid) {
                    sv = esimd::block_load<float, 8>(vs_head + t0 + s0);
                } else {
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        if (s0 + j < tile_valid) sv[j] = vs_head[t0 + s0 + j];
                    }
                }
                esimd::slm_block_store<float, 8>(kVScBase + static_cast<uint32_t>(s0 * 4), sv);
            }

            // Phase 0: pure int8 loads + VNNI-4 packing (ZERO dequant!).
            if (tid < 4) {
                const int kth = tid >> 1;
                const int kdh = tid & 1;
                const int kd_off = kdh * kDSlice;
#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    esimd::simd<uint32_t, 16> kr[8];
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const int li = sub * 16 + kth * 8 + j;
                        const int slot = (li < tile_valid) ? (t0 + li) : 0;
                        esimd::simd<int8_t, 64> qk = esimd::block_load<int8_t, 64>(
                            k_head + static_cast<size_t>(slot) * kD + kd_off, kA16);
                        kr[j] = qk.template bit_cast_view<uint32_t>().read();
                    }
#pragma unroll
                    for (int ks = 0; ks < 2; ++ks) {
                        const int u0 = ks * 8;
                        esimd::simd<uint32_t, 64> B_u32;
                        B_u32.template select<32, 1>(0) = g8_transpose_8x4_u32_reg(
                            kr[0].template select<4, 1>(u0).read(),
                            kr[1].template select<4, 1>(u0).read(),
                            kr[2].template select<4, 1>(u0).read(),
                            kr[3].template select<4, 1>(u0).read(),
                            kr[4].template select<4, 1>(u0).read(),
                            kr[5].template select<4, 1>(u0).read(),
                            kr[6].template select<4, 1>(u0).read(),
                            kr[7].template select<4, 1>(u0).read());
                        B_u32.template select<32, 1>(32) = g8_transpose_8x4_u32_reg(
                            kr[0].template select<4, 1>(u0 + 4).read(),
                            kr[1].template select<4, 1>(u0 + 4).read(),
                            kr[2].template select<4, 1>(u0 + 4).read(),
                            kr[3].template select<4, 1>(u0 + 4).read(),
                            kr[4].template select<4, 1>(u0 + 4).read(),
                            kr[5].template select<4, 1>(u0 + 4).read(),
                            kr[6].template select<4, 1>(u0 + 4).read(),
                            kr[7].template select<4, 1>(u0 + 4).read());
                        const uint32_t dst_off = kKBase + static_cast<uint32_t>(((((sub * 2 + kth) * 2 + kdh) * 2) + ks) * 256);
                        esimd::slm_block_store<uint32_t, 64>(dst_off, B_u32);
                    }
                }
            } else {
                const int vt = tid - 4;
                const int v_sub = vt >> 1;
                const int v_dh = vt & 1;
                const int vd_off = v_dh * kDSlice;
                esimd::simd<int8_t, 128> bv[8];
#pragma unroll
                for (int kp = 0; kp < 4; ++kp) {
                    const int l0 = v_sub * 16 + kp * 4;
                    const int s0 = (l0 + 0 < tile_valid) ? (t0 + l0 + 0) : 0;
                    const int s1 = (l0 + 1 < tile_valid) ? (t0 + l0 + 1) : 0;
                    const int s2 = (l0 + 2 < tile_valid) ? (t0 + l0 + 2) : 0;
                    const int s3 = (l0 + 3 < tile_valid) ? (t0 + l0 + 3) : 0;
                    esimd::simd<int8_t, 64> q0 = esimd::block_load<int8_t, 64>(v_head + static_cast<size_t>(s0) * kD + vd_off, kA16);
                    esimd::simd<int8_t, 64> q1 = esimd::block_load<int8_t, 64>(v_head + static_cast<size_t>(s1) * kD + vd_off, kA16);
                    esimd::simd<int8_t, 64> q2 = esimd::block_load<int8_t, 64>(v_head + static_cast<size_t>(s2) * kD + vd_off, kA16);
                    esimd::simd<int8_t, 64> q3 = esimd::block_load<int8_t, 64>(v_head + static_cast<size_t>(s3) * kD + vd_off, kA16);
#pragma unroll
                    for (int nt = 0; nt < 8; ++nt) {
                        const int c = nt * 8;
                        bv[nt].template select<8, 4>(kp * 32 + 0) = q0.template select<8, 1>(c);
                        bv[nt].template select<8, 4>(kp * 32 + 1) = q1.template select<8, 1>(c);
                        bv[nt].template select<8, 4>(kp * 32 + 2) = q2.template select<8, 1>(c);
                        bv[nt].template select<8, 4>(kp * 32 + 3) = q3.template select<8, 1>(c);
                    }
                }
#pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    const uint32_t dst_off = kVBase + static_cast<uint32_t>(((v_dh * 8 + nt) * 2 + v_sub) * 128);
                    esimd::slm_block_store<int8_t, 128>(dst_off, bv[nt]);
                }
            }
            esimd::barrier();

            // Phase 1: Q * K^T via native s8 x s8 dpas (K=32, only 2 dpas per 8-key tile!).
            const bool tile_active = row_valid && (t0 + 31 >= my_lo) && (t0 <= my_hi);
            if (tile_active) {
#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
#pragma unroll
                    for (int th = 0; th < 2; ++th) {
                        esimd::simd<int32_t, kAccElems> s_i32(0);
#pragma unroll
                        for (int ks = 0; ks < 2; ++ks) {
                            const uint32_t k_off = kKBase + static_cast<uint32_t>(((((sub * 2 + th) * 2 + dh) * 2) + ks) * 256);
                            esimd::simd<int8_t, 256> B_k = esimd::slm_block_load<int8_t, 256>(k_off);
                            s_i32 = esimd::xmx::dpas<8, kGTile, int32_t>(s_i32, B_k, Q_i8[ks]);
                        }
                        esimd::simd<float, kAccElems> s_part = esimd::convert<float>(s_i32);
#pragma unroll
                        for (int q = 0; q < kGTile; ++q) {
                            s_part.template select<8, 1>(q * 8) *= float(q_sc_scaled[q]);
                        }
                        const uint32_t s_off = kSBase + static_cast<uint32_t>((((r_loc * 2 + dh) * 2 + sub) * 2 + th) * 256);
                        esimd::slm_block_store<float, kAccElems>(s_off, s_part);
                    }
                }
            }
            esimd::barrier();

            // Phase 2: online softmax + native u8 x s8 P * V dpas (K=32, 1 dpas per nt!).
            if (tile_active) {
                esimd::simd<float, 16> ksc0 = esimd::slm_block_load<float, 16>(kKScBase);
                esimd::simd<float, 16> ksc1 = esimd::slm_block_load<float, 16>(kKScBase + 64u);
                esimd::simd<float, 16> vsc0 = esimd::slm_block_load<float, 16>(kVScBase);
                esimd::simd<float, 16> vsc1 = esimd::slm_block_load<float, 16>(kVScBase + 64u);

                const uint32_t s0_base = kSBase + static_cast<uint32_t>((r_loc * 2 * 4) * 256);
                const uint32_t s1_base = kSBase + static_cast<uint32_t>(((r_loc * 2 + 1) * 4) * 256);
                esimd::simd<float, kAccElems> s00 =
                    esimd::slm_block_load<float, kAccElems>(s0_base + 0u) +
                    esimd::slm_block_load<float, kAccElems>(s1_base + 0u);
                esimd::simd<float, kAccElems> s01 =
                    esimd::slm_block_load<float, kAccElems>(s0_base + 256u) +
                    esimd::slm_block_load<float, kAccElems>(s1_base + 256u);
                esimd::simd<float, kAccElems> s10 =
                    esimd::slm_block_load<float, kAccElems>(s0_base + 512u) +
                    esimd::slm_block_load<float, kAccElems>(s1_base + 512u);
                esimd::simd<float, kAccElems> s11 =
                    esimd::slm_block_load<float, kAccElems>(s0_base + 768u) +
                    esimd::slm_block_load<float, kAccElems>(s1_base + 768u);

                const esimd::simd<int, 16> k0 = iota16 + t0;
                const esimd::simd<int, 16> k1 = iota16 + (t0 + 16);
                const esimd::simd_mask<16> inv0 = (k0 < my_lo) | (k0 > my_hi);
                const esimd::simd_mask<16> inv1 = (k1 < my_lo) | (k1 > my_hi);
                const bool full_valid = (t0 >= my_lo) && (t0 + 31 <= my_hi);

                esimd::simd<uint8_t, 256> P_u8;
                esimd::simd<float, kGTile> p_deq(0.0f);
#pragma unroll
                for (int q = 0; q < kGTile; ++q) {
                    esimd::simd<float, 16> sc0, sc1;
                    sc0.template select<8, 1>(0) = s00.template select<8, 1>(q * 8);
                    sc0.template select<8, 1>(8) = s01.template select<8, 1>(q * 8);
                    sc1.template select<8, 1>(0) = s10.template select<8, 1>(q * 8);
                    sc1.template select<8, 1>(8) = s11.template select<8, 1>(q * 8);
                    sc0 *= ksc0;
                    sc1 *= ksc1;
                    if (!full_valid) {
                        sc0.merge(-1.0e30f, inv0);
                        sc1.merge(-1.0e30f, inv1);
                    }
                    const float m0 = esimd::hmax<float>(sc0);
                    const float m1 = esimd::hmax<float>(sc1);
                    const float tile_max = (m0 > m1) ? m0 : m1;
                    const float prev_max = float(running_max[q]);
                    const float new_max = !has_any_tile ? tile_max : ((tile_max > prev_max) ? tile_max : prev_max);
                    const float rescale = !has_any_tile ? 0.0f : esimd::exp2(prev_max - new_max);

                    esimd::simd<float, 16> pf0 = esimd::exp2(esimd::max<float>(sc0 - new_max, -126.0f));
                    esimd::simd<float, 16> pf1 = esimd::exp2(esimd::max<float>(sc1 - new_max, -126.0f));
                    if (!full_valid) {
                        pf0.merge(0.0f, inv0);
                        pf1.merge(0.0f, inv1);
                    }
                    running_sum[q] = float(running_sum[q]) * rescale +
                                     esimd::reduce<float>(pf0 + pf1, std::plus<>{});
                    running_max[q] = new_max;

                    // Fold per-key V scale right into P_u8 (zero per-key multiply inside dpas!).
                    esimd::simd<float, 16> pv0 = pf0 * vsc0;
                    esimd::simd<float, 16> pv1 = pf1 * vsc1;
                    const float vmax0 = esimd::hmax<float>(pv0);
                    const float vmax1 = esimd::hmax<float>(pv1);
                    const float tile_vmax = (vmax0 > vmax1) ? vmax0 : vmax1;
                    const float inv_vmax = (tile_vmax > 0.0f) ? (255.0f / tile_vmax) : 0.0f;
                    p_deq[q] = tile_vmax * (1.0f / 255.0f);

                    esimd::simd<float, 16> p0s = pv0 * inv_vmax;
                    esimd::simd<float, 16> p1s = pv1 * inv_vmax;
                    P_u8.template select<16, 1>(q * 32 + 0) = esimd::convert<uint8_t>(
                        esimd::min<float>(255.0f, esimd::max<float>(0.0f, esimd::rnde<float>(p0s))));
                    P_u8.template select<16, 1>(q * 32 + 16) = esimd::convert<uint8_t>(
                        esimd::min<float>(255.0f, esimd::max<float>(0.0f, esimd::rnde<float>(p1s))));
#pragma unroll
                    for (int nt = 0; nt < 8; ++nt) {
                        O_acc[nt].template select<8, 1>(q * 8) *= rescale;
                    }
                }
                has_any_tile = true;

                const uint32_t v_base = kVBase + static_cast<uint32_t>(dh * 8 * 256);
#pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    esimd::simd<int8_t, 256> B_v = esimd::slm_block_load<int8_t, 256>(v_base + static_cast<uint32_t>(nt * 256));
                    esimd::simd<int32_t, kAccElems> o_i32 =
                        esimd::xmx::dpas<8, kGTile, int32_t>(esimd::simd<int32_t, kAccElems>(0), B_v, P_u8);
                    esimd::simd<float, kAccElems> o_f = esimd::convert<float>(o_i32);
#pragma unroll
                    for (int q = 0; q < kGTile; ++q) {
                        O_acc[nt].template select<8, 1>(q * 8) += o_f.template select<8, 1>(q * 8) * float(p_deq[q]);
                    }
                }
            }
            esimd::barrier();
        }

        if (!row_valid) return;
#pragma unroll
        for (int q = 0; q < kGTile; ++q) {
            const float rsum = float(running_sum[q]);
            const float inv_sum = (rsum > 0.0f) ? (1.0f / rsum) : 0.0f;
            esimd::simd<float, 64> out_f;
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                out_f.template select<8, 1>(nt * 8) = O_acc[nt].template select<8, 1>(q * 8) * inv_sum;
            }
            const size_t out_off = (static_cast<size_t>(my_row) * static_cast<size_t>(num_heads) +
                                    static_cast<size_t>(h0 + q)) * kD + d_base;
            if constexpr (HasGate) {
                esimd::simd<float, 64> gv = esimd::convert<float>(esimd::block_load<bf16, 64>(gate + out_off, kA16));
                esimd::simd<float, 64> sig = 1.0f / (1.0f + esimd::exp2(-gv * kLog2e));
                out_f *= sig;
            }
            esimd::block_store<bf16, 64>(O + out_off, esimd::convert<bf16>(out_f), kA16);
        }
    }
};

// C6-3 v4: 8-row / 16-thread variant of GlobalInt8PrefillXmxI8DpasKernel.
// Halves K/V DRAM/L2 loads and VNNI-4 packing work across the GPU (2x reuse per tile,
// 24.8 KB SLM, same ~100 GRFs/thread).
template <bool HasGate>
struct GlobalInt8PrefillXmxI8Dpas8RowKernel {
    static constexpr int kRowsPerWg = 8;
    static constexpr int kWg = kRowsPerWg * 2; // 16 threads: 8 rows x 2 d_halves
    static constexpr int kGTile = 8;
    static constexpr int kAccElems = kGTile * 8;
    static constexpr uint32_t kKBase = 0u;       //  4096 B: [sub=2][kth=2][kdh=2][ks=2] x 256 B
    static constexpr uint32_t kVBase = 4096u;    //  4096 B: [vdh=2][nt=8][vsub=2][kh=2] x 64 B
    static constexpr uint32_t kSBase = 8192u;    // 16384 B: [r_loc=8][dh=2][sub=2][th=2] x 256 B
    static constexpr uint32_t kKScBase = 24576u; //   128 B
    static constexpr uint32_t kVScBase = 24704u; //   128 B
    static constexpr uint32_t kSlmBytes = 24832u;

    const bf16* Q;
    const int8_t* K_i8;
    const int8_t* V_i8;
    const float* K_sc;
    const float* V_sc;
    const bf16* gate;
    bf16* O;
    int rows;
    int start_pos;
    int num_heads;
    int num_kv_heads;
    int cache_rows;
    int window;
    float scale_log2e;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>};
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();

        const int group_id = static_cast<int>(it.get_group(0));
        const int tid = static_cast<int>(it.get_local_linear_id());
        const int r_loc = tid >> 1;
        const int dh = tid & 1;
        const int d_base = dh * 64;

        const int groups_per_row = num_heads / kGTile;
        const int row_groups = (rows + kRowsPerWg - 1) / kRowsPerWg;
        const int rg = (row_groups - 1) - (group_id / groups_per_row);
        const int g_idx = group_id % groups_per_row;
        const int row0 = rg * kRowsPerWg;
        const int row_last = (row0 + kRowsPerWg - 1 < rows) ? (row0 + kRowsPerWg - 1) : (rows - 1);
        const int my_row = row0 + r_loc;
        const bool row_valid = (my_row < rows);
        const int h0 = g_idx * kGTile;
        const int kv_h = h0 / 16;

        const int win_lo = (window > 0 && (start_pos + row0) - window + 1 > 0)
                               ? ((start_pos + row0) - window + 1) : 0;
        const int win_hi = start_pos + row_last;
        const int my_abs_q = row_valid ? (start_pos + my_row) : (start_pos + row0);
        const int my_lo = (window > 0 && my_abs_q - window + 1 > 0)
                              ? (my_abs_q - window + 1) : 0;
        const int my_hi = my_abs_q;

        esimd::simd<int8_t, 256> Q_i8[2];
        esimd::simd<float, kGTile> q_sc_scaled(0.0f);
        if (row_valid) {
#pragma unroll
            for (int q = 0; q < kGTile; ++q) {
                const size_t q_off = (static_cast<size_t>(my_row) * static_cast<size_t>(num_heads) +
                                      static_cast<size_t>(h0 + q)) * kD + d_base;
                esimd::simd<float, 64> qf = esimd::convert<float>(esimd::block_load<bf16, 64>(Q + q_off, kA16));
                const float amax = esimd::hmax<float>(esimd::abs<float>(qf));
                const float qs = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 1.0f;
                const float qinv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                q_sc_scaled[q] = qs * scale_log2e;
                esimd::simd<float, 64> qscaled = qf * qinv;
                esimd::simd<float, 64> qn = esimd::max<float>(-127.0f, esimd::min<float>(127.0f, esimd::rnde<float>(qscaled)));
                esimd::simd<int8_t, 64> qi = esimd::convert<int8_t>(qn);
                Q_i8[0].template select<32, 1>(q * 32) = qi.template select<32, 1>(0);
                Q_i8[1].template select<32, 1>(q * 32) = qi.template select<32, 1>(32);
            }
        }

        esimd::simd<float, kAccElems> O_acc[8];
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) O_acc[nt] = 0.0f;
        esimd::simd<float, kGTile> running_max(-1.0e30f);
        esimd::simd<float, kGTile> running_sum(0.0f);
        bool has_any_tile = false;

        const size_t kv_sc_base = static_cast<size_t>(kv_h) * static_cast<size_t>(cache_rows);
        const int8_t* k_head = K_i8 + kv_sc_base * kD;
        const int8_t* v_head = V_i8 + kv_sc_base * kD;
        const float* ks_head = K_sc + kv_sc_base;
        const float* vs_head = V_sc + kv_sc_base;
        const esimd::simd<int, 16> iota16(0, 1);

        for (int t0 = win_lo; t0 <= win_hi; t0 += 32) {
            const int tile_valid = (win_hi + 1 - t0) < 32 ? (win_hi + 1 - t0) : 32;

            // Load 32 K/V float scales (tid 0..3 for K, tid 8..11 for V).
            if (tid < 4) {
                const int s0 = tid * 8;
                esimd::simd<float, 8> sv(0.0f);
                if (s0 + 8 <= tile_valid) sv = esimd::block_load<float, 8>(ks_head + t0 + s0);
                else {
#pragma unroll
                    for (int j = 0; j < 8; ++j) if (s0 + j < tile_valid) sv[j] = ks_head[t0 + s0 + j];
                }
                esimd::slm_block_store<float, 8>(kKScBase + static_cast<uint32_t>(s0 * 4), sv);
            } else if (tid >= 8 && tid < 12) {
                const int s0 = (tid - 8) * 8;
                esimd::simd<float, 8> sv(0.0f);
                if (s0 + 8 <= tile_valid) sv = esimd::block_load<float, 8>(vs_head + t0 + s0);
                else {
#pragma unroll
                    for (int j = 0; j < 8; ++j) if (s0 + j < tile_valid) sv[j] = vs_head[t0 + s0 + j];
                }
                esimd::slm_block_store<float, 8>(kVScBase + static_cast<uint32_t>(s0 * 4), sv);
            }

            // Phase 0 (2x parallelized across 16 threads!):
            //   tid 0..7:  1 sub x 8 keys x 64 dims of K + transpose
            //   tid 8..15: 2 kp-quads (8 keys) x 64 dims of V + VNNI-4 pack
            if (tid < 8) {
                const int sub = tid >> 2;
                const int kth = (tid >> 1) & 1;
                const int kdh = tid & 1;
                const int kd_off = kdh * 64;
                esimd::simd<uint32_t, 16> kr[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int li = sub * 16 + kth * 8 + j;
                    const int slot = (li < tile_valid) ? (t0 + li) : 0;
                    esimd::simd<int8_t, 64> qk = esimd::block_load<int8_t, 64>(
                        k_head + static_cast<size_t>(slot) * kD + kd_off, kA16);
                    kr[j] = qk.template bit_cast_view<uint32_t>().read();
                }
#pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    const int u0 = ks * 8;
                    esimd::simd<uint32_t, 64> B_u32;
                    B_u32.template select<32, 1>(0) = g8_transpose_8x4_u32_reg(
                        kr[0].template select<4, 1>(u0).read(), kr[1].template select<4, 1>(u0).read(),
                        kr[2].template select<4, 1>(u0).read(), kr[3].template select<4, 1>(u0).read(),
                        kr[4].template select<4, 1>(u0).read(), kr[5].template select<4, 1>(u0).read(),
                        kr[6].template select<4, 1>(u0).read(), kr[7].template select<4, 1>(u0).read());
                    B_u32.template select<32, 1>(32) = g8_transpose_8x4_u32_reg(
                        kr[0].template select<4, 1>(u0 + 4).read(), kr[1].template select<4, 1>(u0 + 4).read(),
                        kr[2].template select<4, 1>(u0 + 4).read(), kr[3].template select<4, 1>(u0 + 4).read(),
                        kr[4].template select<4, 1>(u0 + 4).read(), kr[5].template select<4, 1>(u0 + 4).read(),
                        kr[6].template select<4, 1>(u0 + 4).read(), kr[7].template select<4, 1>(u0 + 4).read());
                    const uint32_t dst_off = kKBase + static_cast<uint32_t>(((((sub * 2 + kth) * 2 + kdh) * 2) + ks) * 256);
                    esimd::slm_block_store<uint32_t, 64>(dst_off, B_u32);
                }
            } else {
                const int vt = tid - 8;
                const int v_sub = (vt >> 2) & 1;
                const int kh = (vt >> 1) & 1; // 0: kp=0,1; 1: kp=2,3
                const int v_dh = vt & 1;
                const int vd_off = v_dh * 64;
                esimd::simd<int8_t, 64> bv[8];
#pragma unroll
                for (int kp_i = 0; kp_i < 2; ++kp_i) {
                    const int l0 = v_sub * 16 + (kh * 2 + kp_i) * 4;
                    const int s0 = (l0 + 0 < tile_valid) ? (t0 + l0 + 0) : 0;
                    const int s1 = (l0 + 1 < tile_valid) ? (t0 + l0 + 1) : 0;
                    const int s2 = (l0 + 2 < tile_valid) ? (t0 + l0 + 2) : 0;
                    const int s3 = (l0 + 3 < tile_valid) ? (t0 + l0 + 3) : 0;
                    esimd::simd<int8_t, 64> q0 = esimd::block_load<int8_t, 64>(v_head + static_cast<size_t>(s0) * kD + vd_off, kA16);
                    esimd::simd<int8_t, 64> q1 = esimd::block_load<int8_t, 64>(v_head + static_cast<size_t>(s1) * kD + vd_off, kA16);
                    esimd::simd<int8_t, 64> q2 = esimd::block_load<int8_t, 64>(v_head + static_cast<size_t>(s2) * kD + vd_off, kA16);
                    esimd::simd<int8_t, 64> q3 = esimd::block_load<int8_t, 64>(v_head + static_cast<size_t>(s3) * kD + vd_off, kA16);
#pragma unroll
                    for (int nt = 0; nt < 8; ++nt) {
                        const int c = nt * 8;
                        bv[nt].template select<8, 4>(kp_i * 32 + 0) = q0.template select<8, 1>(c);
                        bv[nt].template select<8, 4>(kp_i * 32 + 1) = q1.template select<8, 1>(c);
                        bv[nt].template select<8, 4>(kp_i * 32 + 2) = q2.template select<8, 1>(c);
                        bv[nt].template select<8, 4>(kp_i * 32 + 3) = q3.template select<8, 1>(c);
                    }
                }
#pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    const uint32_t dst_off = kVBase + static_cast<uint32_t>((((v_dh * 8 + nt) * 2 + v_sub) * 2 + kh) * 64);
                    esimd::slm_block_store<int8_t, 64>(dst_off, bv[nt]);
                }
            }
            esimd::barrier();

            const bool tile_active = row_valid && (t0 + 31 >= my_lo) && (t0 <= my_hi);
            if (tile_active) {
#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
#pragma unroll
                    for (int th = 0; th < 2; ++th) {
                        esimd::simd<int32_t, kAccElems> s_i32(0);
#pragma unroll
                        for (int ks = 0; ks < 2; ++ks) {
                            const uint32_t k_off = kKBase + static_cast<uint32_t>(((((sub * 2 + th) * 2 + dh) * 2) + ks) * 256);
                            esimd::simd<int8_t, 256> B_k = esimd::slm_block_load<int8_t, 256>(k_off);
                            s_i32 = esimd::xmx::dpas<8, kGTile, int32_t>(s_i32, B_k, Q_i8[ks]);
                        }
                        esimd::simd<float, kAccElems> s_part = esimd::convert<float>(s_i32);
#pragma unroll
                        for (int q = 0; q < kGTile; ++q) {
                            s_part.template select<8, 1>(q * 8) *= float(q_sc_scaled[q]);
                        }
                        const uint32_t s_off = kSBase + static_cast<uint32_t>((((r_loc * 2 + dh) * 2 + sub) * 2 + th) * 256);
                        esimd::slm_block_store<float, kAccElems>(s_off, s_part);
                    }
                }
            }
            esimd::barrier();

            if (tile_active) {
                esimd::simd<float, 16> ksc0 = esimd::slm_block_load<float, 16>(kKScBase);
                esimd::simd<float, 16> ksc1 = esimd::slm_block_load<float, 16>(kKScBase + 64u);
                esimd::simd<float, 16> vsc0 = esimd::slm_block_load<float, 16>(kVScBase);
                esimd::simd<float, 16> vsc1 = esimd::slm_block_load<float, 16>(kVScBase + 64u);

                const uint32_t s0_base = kSBase + static_cast<uint32_t>((r_loc * 2 * 4) * 256);
                const uint32_t s1_base = kSBase + static_cast<uint32_t>(((r_loc * 2 + 1) * 4) * 256);
                esimd::simd<float, kAccElems> s00 =
                    esimd::slm_block_load<float, kAccElems>(s0_base + 0u) +
                    esimd::slm_block_load<float, kAccElems>(s1_base + 0u);
                esimd::simd<float, kAccElems> s01 =
                    esimd::slm_block_load<float, kAccElems>(s0_base + 256u) +
                    esimd::slm_block_load<float, kAccElems>(s1_base + 256u);
                esimd::simd<float, kAccElems> s10 =
                    esimd::slm_block_load<float, kAccElems>(s0_base + 512u) +
                    esimd::slm_block_load<float, kAccElems>(s1_base + 512u);
                esimd::simd<float, kAccElems> s11 =
                    esimd::slm_block_load<float, kAccElems>(s0_base + 768u) +
                    esimd::slm_block_load<float, kAccElems>(s1_base + 768u);

                const esimd::simd<int, 16> k0 = iota16 + t0;
                const esimd::simd<int, 16> k1 = iota16 + (t0 + 16);
                const esimd::simd_mask<16> inv0 = (k0 < my_lo) | (k0 > my_hi);
                const esimd::simd_mask<16> inv1 = (k1 < my_lo) | (k1 > my_hi);
                const bool full_valid = (t0 >= my_lo) && (t0 + 31 <= my_hi);

                esimd::simd<uint8_t, 256> P_u8;
                esimd::simd<float, kGTile> p_deq(0.0f);
#pragma unroll
                for (int q = 0; q < kGTile; ++q) {
                    esimd::simd<float, 16> sc0, sc1;
                    sc0.template select<8, 1>(0) = s00.template select<8, 1>(q * 8);
                    sc0.template select<8, 1>(8) = s01.template select<8, 1>(q * 8);
                    sc1.template select<8, 1>(0) = s10.template select<8, 1>(q * 8);
                    sc1.template select<8, 1>(8) = s11.template select<8, 1>(q * 8);
                    sc0 *= ksc0;
                    sc1 *= ksc1;
                    if (!full_valid) {
                        sc0.merge(-1.0e30f, inv0);
                        sc1.merge(-1.0e30f, inv1);
                    }
                    const float m0 = esimd::hmax<float>(sc0);
                    const float m1 = esimd::hmax<float>(sc1);
                    const float tile_max = (m0 > m1) ? m0 : m1;
                    const float prev_max = float(running_max[q]);
                    const float new_max = !has_any_tile ? tile_max : ((tile_max > prev_max) ? tile_max : prev_max);
                    const float rescale = !has_any_tile ? 0.0f : esimd::exp2(prev_max - new_max);

                    esimd::simd<float, 16> pf0 = esimd::exp2(esimd::max<float>(sc0 - new_max, -126.0f));
                    esimd::simd<float, 16> pf1 = esimd::exp2(esimd::max<float>(sc1 - new_max, -126.0f));
                    if (!full_valid) {
                        pf0.merge(0.0f, inv0);
                        pf1.merge(0.0f, inv1);
                    }
                    running_sum[q] = float(running_sum[q]) * rescale +
                                     esimd::reduce<float>(pf0 + pf1, std::plus<>{});
                    running_max[q] = new_max;

                    esimd::simd<float, 16> pv0 = pf0 * vsc0;
                    esimd::simd<float, 16> pv1 = pf1 * vsc1;
                    const float vmax0 = esimd::hmax<float>(pv0);
                    const float vmax1 = esimd::hmax<float>(pv1);
                    const float tile_vmax = (vmax0 > vmax1) ? vmax0 : vmax1;
                    const float inv_vmax = (tile_vmax > 0.0f) ? (255.0f / tile_vmax) : 0.0f;
                    p_deq[q] = tile_vmax * (1.0f / 255.0f);

                    esimd::simd<float, 16> p0s = pv0 * inv_vmax;
                    esimd::simd<float, 16> p1s = pv1 * inv_vmax;
                    P_u8.template select<16, 1>(q * 32 + 0) = esimd::convert<uint8_t>(
                        esimd::min<float>(255.0f, esimd::max<float>(0.0f, esimd::rnde<float>(p0s))));
                    P_u8.template select<16, 1>(q * 32 + 16) = esimd::convert<uint8_t>(
                        esimd::min<float>(255.0f, esimd::max<float>(0.0f, esimd::rnde<float>(p1s))));
#pragma unroll
                    for (int nt = 0; nt < 8; ++nt) {
                        O_acc[nt].template select<8, 1>(q * 8) *= rescale;
                    }
                }
                has_any_tile = true;

                const uint32_t v_base = kVBase + static_cast<uint32_t>(dh * 8 * 256);
#pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    esimd::simd<int8_t, 256> B_v = esimd::slm_block_load<int8_t, 256>(v_base + static_cast<uint32_t>(nt * 256));
                    esimd::simd<int32_t, kAccElems> o_i32 =
                        esimd::xmx::dpas<8, kGTile, int32_t>(esimd::simd<int32_t, kAccElems>(0), B_v, P_u8);
                    esimd::simd<float, kAccElems> o_f = esimd::convert<float>(o_i32);
#pragma unroll
                    for (int q = 0; q < kGTile; ++q) {
                        O_acc[nt].template select<8, 1>(q * 8) += o_f.template select<8, 1>(q * 8) * float(p_deq[q]);
                    }
                }
            }
            esimd::barrier();
        }

        if (!row_valid) return;
#pragma unroll
        for (int q = 0; q < kGTile; ++q) {
            const float rsum = float(running_sum[q]);
            const float inv_sum = (rsum > 0.0f) ? (1.0f / rsum) : 0.0f;
            esimd::simd<float, 64> out_f;
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                out_f.template select<8, 1>(nt * 8) = O_acc[nt].template select<8, 1>(q * 8) * inv_sum;
            }
            const size_t out_off = (static_cast<size_t>(my_row) * static_cast<size_t>(num_heads) +
                                    static_cast<size_t>(h0 + q)) * kD + d_base;
            if constexpr (HasGate) {
                esimd::simd<float, 64> gv = esimd::convert<float>(esimd::block_load<bf16, 64>(gate + out_off, kA16));
                esimd::simd<float, 64> sig = 1.0f / (1.0f + esimd::exp2(-gv * kLog2e));
                out_f *= sig;
            }
            esimd::block_store<bf16, 64>(O + out_off, esimd::convert<bf16>(out_f), kA16);
        }
    }
};

// C6-3 v5: Full GQA-16 KV-head in 1 WG (4 rows x 2 q_halves x 2 d_halves = 16 threads)
// with double-buffered K/V/scales SLM (2 banks -> 2 barriers/tile instead of 3, -33%).
// Eliminates cross-WG K/V load & VNNI-4 pack duplication across Q[0..7] and Q[8..15],
// while keeping tighter 4-row causal bounds and same ~100 GRFs/thread.
template <bool HasGate>
struct GlobalInt8PrefillXmxI8DpasG16Kernel {
    static constexpr int kRowsPerWg = 4;
    static constexpr int kWg = 16; // r_loc=0..3, q_half=0..1, dh=0..1
    static constexpr int kGTile = 8;
    static constexpr int kAccElems = kGTile * 8;
    static constexpr uint32_t kKvBankStride = 8192u; // 4096 K + 4096 V
    static constexpr uint32_t kKBase = 0u;
    static constexpr uint32_t kVBase = 4096u;
    static constexpr uint32_t kSBase = 16384u;       // 16384 B: [r_loc=4][q_half=2][dh=2][sub=2][th=2] x 256 B
    static constexpr uint32_t kScBankStride = 256u;  // 128 K_sc + 128 V_sc
    static constexpr uint32_t kKScBase = 32768u;
    static constexpr uint32_t kVScBase = 32896u;
    static constexpr uint32_t kSlmBytes = 33280u;    // 32.5 KB total

    const bf16* Q;
    const int8_t* K_i8;
    const int8_t* V_i8;
    const float* K_sc;
    const float* V_sc;
    const bf16* gate;
    bf16* O;
    int rows;
    int start_pos;
    int num_heads;
    int num_kv_heads;
    int cache_rows;
    int window;
    float scale_log2e;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>};
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();

        const int group_id = static_cast<int>(it.get_group(0));
        const int tid = static_cast<int>(it.get_local_linear_id());
        const int r_loc = tid >> 2;         // 0..3
        const int q_half = (tid >> 1) & 1;  // 0 (h=0..7) or 1 (h=8..15)
        const int dh = tid & 1;             // 0 or 1
        const int d_base = dh * 64;
        const int s_slot = r_loc * 4 + q_half * 2 + dh;

        const int row_groups = (rows + kRowsPerWg - 1) / kRowsPerWg;
        const int rg = (row_groups - 1) - (group_id / num_kv_heads);
        const int kv_h = group_id % num_kv_heads;
        const int row0 = rg * kRowsPerWg;
        const int row_last = (row0 + kRowsPerWg - 1 < rows) ? (row0 + kRowsPerWg - 1) : (rows - 1);
        const int my_row = row0 + r_loc;
        const bool row_valid = (my_row < rows);
        const int h0 = kv_h * 16 + q_half * 8;

        const int win_lo = (window > 0 && (start_pos + row0) - window + 1 > 0)
                               ? ((start_pos + row0) - window + 1) : 0;
        const int win_hi = start_pos + row_last;
        const int my_abs_q = row_valid ? (start_pos + my_row) : (start_pos + row0);
        const int my_lo = (window > 0 && my_abs_q - window + 1 > 0)
                              ? (my_abs_q - window + 1) : 0;
        const int my_hi = my_abs_q;

        esimd::simd<int8_t, 256> Q_i8[2];
        esimd::simd<float, kGTile> q_sc_scaled(0.0f);
        if (row_valid) {
#pragma unroll
            for (int q = 0; q < kGTile; ++q) {
                const size_t q_off = (static_cast<size_t>(my_row) * static_cast<size_t>(num_heads) +
                                      static_cast<size_t>(h0 + q)) * kD + d_base;
                esimd::simd<float, 64> qf = esimd::convert<float>(esimd::block_load<bf16, 64>(Q + q_off, kA16));
                const float amax = esimd::hmax<float>(esimd::abs<float>(qf));
                const float qs = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 1.0f;
                const float qinv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                q_sc_scaled[q] = qs * scale_log2e;
                esimd::simd<float, 64> qscaled = qf * qinv;
                esimd::simd<float, 64> qn = esimd::max<float>(-127.0f, esimd::min<float>(127.0f, esimd::rnde<float>(qscaled)));
                esimd::simd<int8_t, 64> qi = esimd::convert<int8_t>(qn);
                Q_i8[0].template select<32, 1>(q * 32) = qi.template select<32, 1>(0);
                Q_i8[1].template select<32, 1>(q * 32) = qi.template select<32, 1>(32);
            }
        }

        esimd::simd<float, kAccElems> O_acc[8];
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) O_acc[nt] = 0.0f;
        esimd::simd<float, kGTile> running_max(-1.0e30f);
        esimd::simd<float, kGTile> running_sum(0.0f);
        bool has_any_tile = false;

        const size_t kv_sc_base = static_cast<size_t>(kv_h) * static_cast<size_t>(cache_rows);
        const int8_t* k_head = K_i8 + kv_sc_base * kD;
        const int8_t* v_head = V_i8 + kv_sc_base * kD;
        const float* ks_head = K_sc + kv_sc_base;
        const float* vs_head = V_sc + kv_sc_base;
        const esimd::simd<int, 16> iota16(0, 1);
        int parity = 0;

        for (int t0 = win_lo; t0 <= win_hi; t0 += 32) {
            const int tile_valid = (win_hi + 1 - t0) < 32 ? (win_hi + 1 - t0) : 32;
            const uint32_t kv_bank = static_cast<uint32_t>(parity) * kKvBankStride;
            const uint32_t sc_bank = static_cast<uint32_t>(parity) * kScBankStride;

            // Phase 0 writes into bank[parity] while stragglers may finish Phase 2 on bank[1-parity].
            if (tid < 4) {
                const int s0 = tid * 8;
                esimd::simd<float, 8> sv(0.0f);
                if (s0 + 8 <= tile_valid) sv = esimd::block_load<float, 8>(ks_head + t0 + s0);
                else {
#pragma unroll
                    for (int j = 0; j < 8; ++j) if (s0 + j < tile_valid) sv[j] = ks_head[t0 + s0 + j];
                }
                esimd::slm_block_store<float, 8>(kKScBase + sc_bank + static_cast<uint32_t>(s0 * 4), sv);
            } else if (tid >= 8 && tid < 12) {
                const int s0 = (tid - 8) * 8;
                esimd::simd<float, 8> sv(0.0f);
                if (s0 + 8 <= tile_valid) sv = esimd::block_load<float, 8>(vs_head + t0 + s0);
                else {
#pragma unroll
                    for (int j = 0; j < 8; ++j) if (s0 + j < tile_valid) sv[j] = vs_head[t0 + s0 + j];
                }
                esimd::slm_block_store<float, 8>(kVScBase + sc_bank + static_cast<uint32_t>(s0 * 4), sv);
            }

            if (tid < 8) {
                const int sub = tid >> 2;
                const int kth = (tid >> 1) & 1;
                const int kdh = tid & 1;
                const int kd_off = kdh * 64;
                esimd::simd<uint32_t, 16> kr[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int li = sub * 16 + kth * 8 + j;
                    const int slot = (li < tile_valid) ? (t0 + li) : 0;
                    esimd::simd<int8_t, 64> qk = esimd::block_load<int8_t, 64>(
                        k_head + static_cast<size_t>(slot) * kD + kd_off, kA16);
                    kr[j] = qk.template bit_cast_view<uint32_t>().read();
                }
#pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    const int u0 = ks * 8;
                    esimd::simd<uint32_t, 64> B_u32;
                    B_u32.template select<32, 1>(0) = g8_transpose_8x4_u32_reg(
                        kr[0].template select<4, 1>(u0).read(), kr[1].template select<4, 1>(u0).read(),
                        kr[2].template select<4, 1>(u0).read(), kr[3].template select<4, 1>(u0).read(),
                        kr[4].template select<4, 1>(u0).read(), kr[5].template select<4, 1>(u0).read(),
                        kr[6].template select<4, 1>(u0).read(), kr[7].template select<4, 1>(u0).read());
                    B_u32.template select<32, 1>(32) = g8_transpose_8x4_u32_reg(
                        kr[0].template select<4, 1>(u0 + 4).read(), kr[1].template select<4, 1>(u0 + 4).read(),
                        kr[2].template select<4, 1>(u0 + 4).read(), kr[3].template select<4, 1>(u0 + 4).read(),
                        kr[4].template select<4, 1>(u0 + 4).read(), kr[5].template select<4, 1>(u0 + 4).read(),
                        kr[6].template select<4, 1>(u0 + 4).read(), kr[7].template select<4, 1>(u0 + 4).read());
                    const uint32_t dst_off = kKBase + kv_bank + static_cast<uint32_t>(((((sub * 2 + kth) * 2 + kdh) * 2) + ks) * 256);
                    esimd::slm_block_store<uint32_t, 64>(dst_off, B_u32);
                }
            } else {
                const int vt = tid - 8;
                const int v_sub = (vt >> 2) & 1;
                const int kh = (vt >> 1) & 1;
                const int v_dh = vt & 1;
                const int vd_off = v_dh * 64;
                esimd::simd<int8_t, 64> bv[8];
#pragma unroll
                for (int kp_i = 0; kp_i < 2; ++kp_i) {
                    const int l0 = v_sub * 16 + (kh * 2 + kp_i) * 4;
                    const int s0 = (l0 + 0 < tile_valid) ? (t0 + l0 + 0) : 0;
                    const int s1 = (l0 + 1 < tile_valid) ? (t0 + l0 + 1) : 0;
                    const int s2 = (l0 + 2 < tile_valid) ? (t0 + l0 + 2) : 0;
                    const int s3 = (l0 + 3 < tile_valid) ? (t0 + l0 + 3) : 0;
                    esimd::simd<int8_t, 64> q0 = esimd::block_load<int8_t, 64>(v_head + static_cast<size_t>(s0) * kD + vd_off, kA16);
                    esimd::simd<int8_t, 64> q1 = esimd::block_load<int8_t, 64>(v_head + static_cast<size_t>(s1) * kD + vd_off, kA16);
                    esimd::simd<int8_t, 64> q2 = esimd::block_load<int8_t, 64>(v_head + static_cast<size_t>(s2) * kD + vd_off, kA16);
                    esimd::simd<int8_t, 64> q3 = esimd::block_load<int8_t, 64>(v_head + static_cast<size_t>(s3) * kD + vd_off, kA16);
#pragma unroll
                    for (int nt = 0; nt < 8; ++nt) {
                        const int c = nt * 8;
                        bv[nt].template select<8, 4>(kp_i * 32 + 0) = q0.template select<8, 1>(c);
                        bv[nt].template select<8, 4>(kp_i * 32 + 1) = q1.template select<8, 1>(c);
                        bv[nt].template select<8, 4>(kp_i * 32 + 2) = q2.template select<8, 1>(c);
                        bv[nt].template select<8, 4>(kp_i * 32 + 3) = q3.template select<8, 1>(c);
                    }
                }
#pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    const uint32_t dst_off = kVBase + kv_bank + static_cast<uint32_t>((((v_dh * 8 + nt) * 2 + v_sub) * 2 + kh) * 64);
                    esimd::slm_block_store<int8_t, 64>(dst_off, bv[nt]);
                }
            }
            esimd::barrier(); // #1: Phase 0 complete & all threads exited previous Phase 2.

            const bool tile_active = row_valid && (t0 + 31 >= my_lo) && (t0 <= my_hi);
            if (tile_active) {
#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
#pragma unroll
                    for (int th = 0; th < 2; ++th) {
                        esimd::simd<int32_t, kAccElems> s_i32(0);
#pragma unroll
                        for (int ks = 0; ks < 2; ++ks) {
                            const uint32_t k_off = kKBase + kv_bank + static_cast<uint32_t>(((((sub * 2 + th) * 2 + dh) * 2) + ks) * 256);
                            esimd::simd<int8_t, 256> B_k = esimd::slm_block_load<int8_t, 256>(k_off);
                            s_i32 = esimd::xmx::dpas<8, kGTile, int32_t>(s_i32, B_k, Q_i8[ks]);
                        }
                        esimd::simd<float, kAccElems> s_part = esimd::convert<float>(s_i32);
#pragma unroll
                        for (int q = 0; q < kGTile; ++q) {
                            s_part.template select<8, 1>(q * 8) *= float(q_sc_scaled[q]);
                        }
                        const uint32_t s_off = kSBase + static_cast<uint32_t>(((s_slot * 2 + sub) * 2 + th) * 256);
                        esimd::slm_block_store<float, kAccElems>(s_off, s_part);
                    }
                }
            }
            esimd::barrier(); // #2: Phase 1 S_part ready for dh0 + dh1.

            if (tile_active) {
                esimd::simd<float, 16> ksc0 = esimd::slm_block_load<float, 16>(kKScBase + sc_bank);
                esimd::simd<float, 16> ksc1 = esimd::slm_block_load<float, 16>(kKScBase + sc_bank + 64u);
                esimd::simd<float, 16> vsc0 = esimd::slm_block_load<float, 16>(kVScBase + sc_bank);
                esimd::simd<float, 16> vsc1 = esimd::slm_block_load<float, 16>(kVScBase + sc_bank + 64u);

                const uint32_t pair_base = static_cast<uint32_t>((r_loc * 4 + q_half * 2) * 4 * 256);
                const uint32_t s0_base = kSBase + pair_base;
                const uint32_t s1_base = kSBase + pair_base + 1024u;
                esimd::simd<float, kAccElems> s00 =
                    esimd::slm_block_load<float, kAccElems>(s0_base + 0u) +
                    esimd::slm_block_load<float, kAccElems>(s1_base + 0u);
                esimd::simd<float, kAccElems> s01 =
                    esimd::slm_block_load<float, kAccElems>(s0_base + 256u) +
                    esimd::slm_block_load<float, kAccElems>(s1_base + 256u);
                esimd::simd<float, kAccElems> s10 =
                    esimd::slm_block_load<float, kAccElems>(s0_base + 512u) +
                    esimd::slm_block_load<float, kAccElems>(s1_base + 512u);
                esimd::simd<float, kAccElems> s11 =
                    esimd::slm_block_load<float, kAccElems>(s0_base + 768u) +
                    esimd::slm_block_load<float, kAccElems>(s1_base + 768u);

                const esimd::simd<int, 16> k0 = iota16 + t0;
                const esimd::simd<int, 16> k1 = iota16 + (t0 + 16);
                const esimd::simd_mask<16> inv0 = (k0 < my_lo) | (k0 > my_hi);
                const esimd::simd_mask<16> inv1 = (k1 < my_lo) | (k1 > my_hi);
                const bool full_valid = (t0 >= my_lo) && (t0 + 31 <= my_hi);

                esimd::simd<uint8_t, 256> P_u8;
                esimd::simd<float, kGTile> p_deq(0.0f);
#pragma unroll
                for (int q = 0; q < kGTile; ++q) {
                    esimd::simd<float, 16> sc0, sc1;
                    sc0.template select<8, 1>(0) = s00.template select<8, 1>(q * 8);
                    sc0.template select<8, 1>(8) = s01.template select<8, 1>(q * 8);
                    sc1.template select<8, 1>(0) = s10.template select<8, 1>(q * 8);
                    sc1.template select<8, 1>(8) = s11.template select<8, 1>(q * 8);
                    sc0 *= ksc0;
                    sc1 *= ksc1;
                    if (!full_valid) {
                        sc0.merge(-1.0e30f, inv0);
                        sc1.merge(-1.0e30f, inv1);
                    }
                    const float m0 = esimd::hmax<float>(sc0);
                    const float m1 = esimd::hmax<float>(sc1);
                    const float tile_max = (m0 > m1) ? m0 : m1;
                    const float prev_max = float(running_max[q]);
                    const float new_max = !has_any_tile ? tile_max : ((tile_max > prev_max) ? tile_max : prev_max);
                    const float rescale = !has_any_tile ? 0.0f : esimd::exp2(prev_max - new_max);

                    esimd::simd<float, 16> pf0 = esimd::exp2(esimd::max<float>(sc0 - new_max, -126.0f));
                    esimd::simd<float, 16> pf1 = esimd::exp2(esimd::max<float>(sc1 - new_max, -126.0f));
                    if (!full_valid) {
                        pf0.merge(0.0f, inv0);
                        pf1.merge(0.0f, inv1);
                    }
                    running_sum[q] = float(running_sum[q]) * rescale +
                                     esimd::reduce<float>(pf0 + pf1, std::plus<>{});
                    running_max[q] = new_max;

                    esimd::simd<float, 16> pv0 = pf0 * vsc0;
                    esimd::simd<float, 16> pv1 = pf1 * vsc1;
                    const float vmax0 = esimd::hmax<float>(pv0);
                    const float vmax1 = esimd::hmax<float>(pv1);
                    const float tile_vmax = (vmax0 > vmax1) ? vmax0 : vmax1;
                    const float inv_vmax = (tile_vmax > 0.0f) ? (255.0f / tile_vmax) : 0.0f;
                    p_deq[q] = tile_vmax * (1.0f / 255.0f);

                    esimd::simd<float, 16> p0s = pv0 * inv_vmax;
                    esimd::simd<float, 16> p1s = pv1 * inv_vmax;
                    P_u8.template select<16, 1>(q * 32 + 0) = esimd::convert<uint8_t>(
                        esimd::min<float>(255.0f, esimd::max<float>(0.0f, esimd::rnde<float>(p0s))));
                    P_u8.template select<16, 1>(q * 32 + 16) = esimd::convert<uint8_t>(
                        esimd::min<float>(255.0f, esimd::max<float>(0.0f, esimd::rnde<float>(p1s))));
#pragma unroll
                    for (int nt = 0; nt < 8; ++nt) {
                        O_acc[nt].template select<8, 1>(q * 8) *= rescale;
                    }
                }
                has_any_tile = true;

                const uint32_t v_base = kVBase + kv_bank + static_cast<uint32_t>(dh * 8 * 256);
#pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    esimd::simd<int8_t, 256> B_v = esimd::slm_block_load<int8_t, 256>(v_base + static_cast<uint32_t>(nt * 256));
                    esimd::simd<int32_t, kAccElems> o_i32 =
                        esimd::xmx::dpas<8, kGTile, int32_t>(esimd::simd<int32_t, kAccElems>(0), B_v, P_u8);
                    esimd::simd<float, kAccElems> o_f = esimd::convert<float>(o_i32);
#pragma unroll
                    for (int q = 0; q < kGTile; ++q) {
                        O_acc[nt].template select<8, 1>(q * 8) += o_f.template select<8, 1>(q * 8) * float(p_deq[q]);
                    }
                }
            }
            parity ^= 1; // Double-buffered K/V/scales -> no 3rd barrier!
        }

        if (!row_valid) return;
#pragma unroll
        for (int q = 0; q < kGTile; ++q) {
            const float rsum = float(running_sum[q]);
            const float inv_sum = (rsum > 0.0f) ? (1.0f / rsum) : 0.0f;
            esimd::simd<float, 64> out_f;
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                out_f.template select<8, 1>(nt * 8) = O_acc[nt].template select<8, 1>(q * 8) * inv_sum;
            }
            const size_t out_off = (static_cast<size_t>(my_row) * static_cast<size_t>(num_heads) +
                                    static_cast<size_t>(h0 + q)) * kD + d_base;
            if constexpr (HasGate) {
                esimd::simd<float, 64> gv = esimd::convert<float>(esimd::block_load<bf16, 64>(gate + out_off, kA16));
                esimd::simd<float, 64> sig = 1.0f / (1.0f + esimd::exp2(-gv * kLog2e));
                out_f *= sig;
            }
            esimd::block_store<bf16, 64>(O + out_off, esimd::convert<bf16>(out_f), kA16);
        }
    }
};

// C8-1 v6: Full-D128 per thread, 1-barrier double-buffered GQA-16 INT8 dpas<8,4>.
// Each thread owns 1 row x 4 Q heads x ALL 128 dims -> zero kSBase SLM round-trip,
// only 1 barrier per 32-key tile (vs 2 in v5, 3 in v4), 16.5 KB total SLM!
// StreamMode (for RowsPerWg==8): 0=ca/ca, 1=st/ca, 2=st/uc.
template <bool HasGate, int RowsPerWg, int StreamMode = 0>
struct GlobalInt8PrefillXmxI8Dpas1BarKernel {
    static constexpr int kWg = RowsPerWg * 4; // r_loc=0..RowsPerWg-1, q_qtr=0..3
    static constexpr int kQT = 4;             // 4 Q heads/thread
    static constexpr int kAccElems = kQT * 8; // 32 ints/floats
    static constexpr uint32_t kKvBankStride = 8192u;
    static constexpr uint32_t kKBase = 0u;
    static constexpr uint32_t kVBase = 4096u;
    static constexpr uint32_t kScBankStride = 256u;
    static constexpr uint32_t kKScBase = 16384u;
    static constexpr uint32_t kVScBase = 16512u;
    static constexpr uint32_t kSlmBytes = 16896u; // 16.5 KB total

    const bf16* Q;
    const int8_t* K_i8;
    const int8_t* V_i8;
    const float* K_sc;
    const float* V_sc;
    const bf16* gate;
    bf16* O;
    int rows;
    int start_pos;
    int num_heads;
    int num_kv_heads;
    int cache_rows;
    int window;
    float scale_log2e;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>};
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();

        const int group_id = static_cast<int>(it.get_group(0));
        const int tid = static_cast<int>(it.get_local_linear_id());
        const int r_loc = tid >> 2;
        const int q_qtr = tid & 3;

        const int row_groups = (rows + RowsPerWg - 1) / RowsPerWg;
        const int rg = (row_groups - 1) - (group_id / num_kv_heads);
        const int kv_h = group_id % num_kv_heads;
        const int row0 = rg * RowsPerWg;
        const int row_last = (row0 + RowsPerWg - 1 < rows) ? (row0 + RowsPerWg - 1) : (rows - 1);
        const int my_row = row0 + r_loc;
        const bool row_valid = (my_row < rows);
        const int h0 = kv_h * 16 + q_qtr * kQT;

        const int win_lo = (window > 0 && (start_pos + row0) - window + 1 > 0)
                               ? ((start_pos + row0) - window + 1) : 0;
        const int win_hi = start_pos + row_last;
        const int my_abs_q = row_valid ? (start_pos + my_row) : (start_pos + row0);
        const int my_lo = (window > 0 && my_abs_q - window + 1 > 0)
                              ? (my_abs_q - window + 1) : 0;
        const int my_hi = my_abs_q;

        // Quantize full D=128 per Q head once (1 scale per head, 4 x 32-dim A slices).
        esimd::simd<int8_t, kQT * 32> Q_i8[4];
        esimd::simd<float, kQT> q_sc_scaled(0.0f);
        if (row_valid) {
#pragma unroll
            for (int q = 0; q < kQT; ++q) {
                const size_t q_off = (static_cast<size_t>(my_row) * static_cast<size_t>(num_heads) +
                                      static_cast<size_t>(h0 + q)) * kD;
                esimd::simd<float, 64> qf0 = esimd::convert<float>(esimd::block_load<bf16, 64>(Q + q_off, kA16));
                esimd::simd<float, 64> qf1 = esimd::convert<float>(esimd::block_load<bf16, 64>(Q + q_off + 64, kA16));
                const float am0 = esimd::hmax<float>(esimd::abs<float>(qf0));
                const float am1 = esimd::hmax<float>(esimd::abs<float>(qf1));
                const float amax = (am0 > am1) ? am0 : am1;
                const float qs = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 1.0f;
                const float qinv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                q_sc_scaled[q] = qs * scale_log2e;
                esimd::simd<int8_t, 64> qi0 = esimd::convert<int8_t>(
                    esimd::max<float>(-127.0f, esimd::min<float>(127.0f, esimd::rnde<float>(qf0 * qinv))));
                esimd::simd<int8_t, 64> qi1 = esimd::convert<int8_t>(
                    esimd::max<float>(-127.0f, esimd::min<float>(127.0f, esimd::rnde<float>(qf1 * qinv))));
                Q_i8[0].template select<32, 1>(q * 32) = qi0.template select<32, 1>(0);
                Q_i8[1].template select<32, 1>(q * 32) = qi0.template select<32, 1>(32);
                Q_i8[2].template select<32, 1>(q * 32) = qi1.template select<32, 1>(0);
                Q_i8[3].template select<32, 1>(q * 32) = qi1.template select<32, 1>(32);
            }
        }

        esimd::simd<float, kAccElems> O_acc[16];
#pragma unroll
        for (int nt = 0; nt < 16; ++nt) O_acc[nt] = 0.0f;
        esimd::simd<float, kQT> running_max(-1.0e30f);
        esimd::simd<float, kQT> running_sum(0.0f);
        bool has_any_tile = false;

        const size_t kv_sc_base = static_cast<size_t>(kv_h) * static_cast<size_t>(cache_rows);
        const int8_t* k_head = K_i8 + kv_sc_base * kD;
        const int8_t* v_head = V_i8 + kv_sc_base * kD;
        const float* ks_head = K_sc + kv_sc_base;
        const float* vs_head = V_sc + kv_sc_base;
        const esimd::simd<int, 16> iota16(0, 1);
        int parity = 0;

        if constexpr (RowsPerWg == 8) {
            // Software-pipelined tile feed: the global loads of tile `ti` are issued at the top
            // of the iteration, the previous tile's dpas/softmax chain runs while they are still
            // in flight, and their transpose/pack + SLM store lands after it. The 1-barrier
            // double-buffer invariant is unchanged: bank[parity ^ 1] is only overwritten after
            // the barrier that closed the reads of the tile two behind.
            esimd::simd<int8_t, 32> ld_q[8];
            esimd::simd<float, 8> ld_ksc(0.0f);
            esimd::simd<float, 8> ld_vsc(0.0f);
            const int n_tiles = (win_hi < win_lo) ? 0 : ((win_hi - win_lo) / 32 + 1);
            for (int ti = 0; ti <= n_tiles; ++ti) {
                const bool has_cur = (ti < n_tiles);
                const int t_cur = win_lo + ti * 32;
                const int v_cur = ((win_hi + 1 - t_cur) < 32) ? (win_hi + 1 - t_cur) : 32;

                if (has_cur) {
                    if (tid < 4) {
                        const int s0 = tid * 8;
                        esimd::simd<float, 8> sv(0.0f);
                        if (s0 + 8 <= v_cur) {
                            sv = esimd::block_load<float, 8>(ks_head + t_cur + s0);
                        } else {
#pragma unroll
                            for (int j = 0; j < 8; ++j) if (s0 + j < v_cur) sv[j] = ks_head[t_cur + s0 + j];
                        }
                        ld_ksc = sv;
                    } else if (tid >= 8 && tid < 12) {
                        const int s0 = (tid - 8) * 8;
                        esimd::simd<float, 8> sv(0.0f);
                        if (s0 + 8 <= v_cur) {
                            sv = esimd::block_load<float, 8>(vs_head + t_cur + s0);
                        } else {
#pragma unroll
                            for (int j = 0; j < 8; ++j) if (s0 + j < v_cur) sv[j] = vs_head[t_cur + s0 + j];
                        }
                        ld_vsc = sv;
                    }
                    if (tid < 16) {
                        const int sub = tid >> 3;
                        const int kth = (tid >> 2) & 1;
                        const int kdh = (tid >> 1) & 1;
                        const int ks = tid & 1;
                        const int kd_off = kdh * 64 + ks * 32;
                        if (StreamMode != 0 && v_cur == 32) {
                            const int8_t* kp = k_head + static_cast<size_t>(t_cur + sub * 16 + kth * 8) * kD + kd_off;
#pragma unroll
                            for (int j = 0; j < 8; ++j) {
                                ld_q[j] = g8_load_kv32<StreamMode>(kp + static_cast<size_t>(j) * kD);
                            }
                        } else {
#pragma unroll
                            for (int j = 0; j < 8; ++j) {
                                const int li = sub * 16 + kth * 8 + j;
                                const int slot = (li < v_cur) ? (t_cur + li) : 0;
                                ld_q[j] = g8_load_kv32<StreamMode>(k_head + static_cast<size_t>(slot) * kD + kd_off);
                            }
                        }
                    } else {
                        const int vt = tid - 16;
                        const int v_sub = (vt >> 3) & 1;
                        const int kh = (vt >> 2) & 1;
                        const int v_dh = (vt >> 1) & 1;
                        const int n_half = vt & 1;
                        const int vd_off = v_dh * 64 + n_half * 32;
                        if (StreamMode != 0 && v_cur == 32) {
                            const int8_t* vp = v_head + static_cast<size_t>(t_cur + v_sub * 16 + kh * 8) * kD + vd_off;
#pragma unroll
                            for (int j = 0; j < 8; ++j) {
                                ld_q[j] = g8_load_kv32<StreamMode>(vp + static_cast<size_t>(j) * kD);
                            }
                        } else {
#pragma unroll
                            for (int j = 0; j < 8; ++j) {
                                const int li = v_sub * 16 + kh * 8 + j;
                                const int slot = (li < v_cur) ? (t_cur + li) : 0;
                                ld_q[j] = g8_load_kv32<StreamMode>(v_head + static_cast<size_t>(slot) * kD + vd_off);
                            }
                        }
                    }
                }

                if (ti > 0) {
                    const int t0 = t_cur - 32;
                    const uint32_t kv_bank = static_cast<uint32_t>(parity ^ 1) * kKvBankStride;
                    const uint32_t sc_bank = static_cast<uint32_t>(parity ^ 1) * kScBankStride;
                const bool tile_active = row_valid && (t0 + 31 >= my_lo) && (t0 <= my_hi);
                if (tile_active) {
                    esimd::simd<float, kAccElems> s_all[4];
    #pragma unroll
                    for (int sub = 0; sub < 2; ++sub) {
    #pragma unroll
                        for (int th = 0; th < 2; ++th) {
                            esimd::simd<int32_t, kAccElems> s_i32(0);
    #pragma unroll
                            for (int kd = 0; kd < 4; ++kd) {
                                const uint32_t k_off = kKBase + kv_bank + static_cast<uint32_t>((((sub * 2 + th) * 4) + kd) * 256);
                                esimd::simd<int8_t, 256> B_k = esimd::slm_block_load<int8_t, 256>(k_off);
                                s_i32 = esimd::xmx::dpas<8, kQT, int32_t>(s_i32, B_k, Q_i8[kd]);
                            }
                            s_all[sub * 2 + th] = esimd::convert<float>(s_i32);
                        }
                    }

                    esimd::simd<float, 16> ksc0 = esimd::slm_block_load<float, 16>(kKScBase + sc_bank);
                    esimd::simd<float, 16> ksc1 = esimd::slm_block_load<float, 16>(kKScBase + sc_bank + 64u);
                    esimd::simd<float, 16> vsc0 = esimd::slm_block_load<float, 16>(kVScBase + sc_bank);
                    esimd::simd<float, 16> vsc1 = esimd::slm_block_load<float, 16>(kVScBase + sc_bank + 64u);

                    const esimd::simd<int, 16> k0 = iota16 + t0;
                    const esimd::simd<int, 16> k1 = iota16 + (t0 + 16);
                    const esimd::simd_mask<16> inv0 = (k0 < my_lo) | (k0 > my_hi);
                    const esimd::simd_mask<16> inv1 = (k1 < my_lo) | (k1 > my_hi);
                    const bool full_valid = (t0 >= my_lo) && (t0 + 31 <= my_hi);

                    esimd::simd<uint8_t, kQT * 32> P_u8;
                    esimd::simd<float, kQT> p_deq(0.0f);
    #pragma unroll
                    for (int q = 0; q < kQT; ++q) {
                        const float qsc = float(q_sc_scaled[q]);
                        esimd::simd<float, 16> sc0, sc1;
                        sc0.template select<8, 1>(0) = s_all[0].template select<8, 1>(q * 8);
                        sc0.template select<8, 1>(8) = s_all[1].template select<8, 1>(q * 8);
                        sc1.template select<8, 1>(0) = s_all[2].template select<8, 1>(q * 8);
                        sc1.template select<8, 1>(8) = s_all[3].template select<8, 1>(q * 8);
                        sc0 *= ksc0 * qsc;
                        sc1 *= ksc1 * qsc;
                        if (!full_valid) {
                            sc0.merge(-1.0e30f, inv0);
                            sc1.merge(-1.0e30f, inv1);
                        }
                        const float m0 = esimd::hmax<float>(sc0);
                        const float m1 = esimd::hmax<float>(sc1);
                        const float tile_max = (m0 > m1) ? m0 : m1;
                        const float prev_max = float(running_max[q]);
                        const float new_max = !has_any_tile ? tile_max : ((tile_max > prev_max) ? tile_max : prev_max);
                        const float rescale = !has_any_tile ? 0.0f : esimd::exp2(prev_max - new_max);

                        esimd::simd<float, 16> pf0 = esimd::exp2(esimd::max<float>(sc0 - new_max, -126.0f));
                        esimd::simd<float, 16> pf1 = esimd::exp2(esimd::max<float>(sc1 - new_max, -126.0f));
                        if (!full_valid) {
                            pf0.merge(0.0f, inv0);
                            pf1.merge(0.0f, inv1);
                        }
                        running_sum[q] = float(running_sum[q]) * rescale +
                                         esimd::reduce<float>(pf0 + pf1, std::plus<>{});
                        running_max[q] = new_max;

                        esimd::simd<float, 16> pv0 = pf0 * vsc0;
                        esimd::simd<float, 16> pv1 = pf1 * vsc1;
                        const float vmax0 = esimd::hmax<float>(pv0);
                        const float vmax1 = esimd::hmax<float>(pv1);
                        const float tile_vmax = (vmax0 > vmax1) ? vmax0 : vmax1;
                        const float inv_vmax = (tile_vmax > 0.0f) ? (255.0f / tile_vmax) : 0.0f;
                        p_deq[q] = tile_vmax * (1.0f / 255.0f);

                        P_u8.template select<16, 1>(q * 32 + 0) = esimd::convert<uint8_t>(
                            esimd::min<float>(255.0f, esimd::max<float>(0.0f, esimd::rnde<float>(pv0 * inv_vmax))));
                        P_u8.template select<16, 1>(q * 32 + 16) = esimd::convert<uint8_t>(
                            esimd::min<float>(255.0f, esimd::max<float>(0.0f, esimd::rnde<float>(pv1 * inv_vmax))));
    #pragma unroll
                        for (int nt = 0; nt < 16; ++nt) {
                            O_acc[nt].template select<8, 1>(q * 8) *= rescale;
                        }
                    }
                    has_any_tile = true;

                    const uint32_t v_base = kVBase + kv_bank;
    #pragma unroll
                    for (int nt = 0; nt < 16; ++nt) {
                        esimd::simd<int8_t, 256> B_v = esimd::slm_block_load<int8_t, 256>(
                            v_base + static_cast<uint32_t>(nt * 256));
                        esimd::simd<int32_t, kAccElems> o_i32 =
                            esimd::xmx::dpas<8, kQT, int32_t>(esimd::simd<int32_t, kAccElems>(0), B_v, P_u8);
                        esimd::simd<float, kAccElems> o_f = esimd::convert<float>(o_i32);
    #pragma unroll
                        for (int q = 0; q < kQT; ++q) {
                            O_acc[nt].template select<8, 1>(q * 8) += o_f.template select<8, 1>(q * 8) * float(p_deq[q]);
                        }
                    }
                }
                }

                if (has_cur) {
                    const uint32_t kv_bank = static_cast<uint32_t>(parity) * kKvBankStride;
                    const uint32_t sc_bank = static_cast<uint32_t>(parity) * kScBankStride;
                    if (tid < 4) {
                        esimd::slm_block_store<float, 8>(kKScBase + sc_bank + static_cast<uint32_t>(tid * 32), ld_ksc);
                    } else if (tid >= 8 && tid < 12) {
                        esimd::slm_block_store<float, 8>(
                            kVScBase + sc_bank + static_cast<uint32_t>((tid - 8) * 32), ld_vsc);
                    }
                    if (tid < 16) {
                        esimd::simd<uint32_t, 8> kr[8];
#pragma unroll
                        for (int j = 0; j < 8; ++j) kr[j] = ld_q[j].bit_cast_view<uint32_t>().read();
                        esimd::simd<uint32_t, 64> B_u32;
                        B_u32.select<32, 1>(0) = g8_transpose_8x4_u32_reg(
                            kr[0].select<4, 1>(0).read(), kr[1].select<4, 1>(0).read(),
                            kr[2].select<4, 1>(0).read(), kr[3].select<4, 1>(0).read(),
                            kr[4].select<4, 1>(0).read(), kr[5].select<4, 1>(0).read(),
                            kr[6].select<4, 1>(0).read(), kr[7].select<4, 1>(0).read());
                        B_u32.select<32, 1>(32) = g8_transpose_8x4_u32_reg(
                            kr[0].select<4, 1>(4).read(), kr[1].select<4, 1>(4).read(),
                            kr[2].select<4, 1>(4).read(), kr[3].select<4, 1>(4).read(),
                            kr[4].select<4, 1>(4).read(), kr[5].select<4, 1>(4).read(),
                            kr[6].select<4, 1>(4).read(), kr[7].select<4, 1>(4).read());
                        const uint32_t dst_off = kKBase + kv_bank + static_cast<uint32_t>(tid * 256);
                        esimd::slm_block_store<uint32_t, 64>(dst_off, B_u32);
                    } else {
                        const int vt = tid - 16;
                        const int v_sub = (vt >> 3) & 1;
                        const int kh = (vt >> 2) & 1;
                        const int v_dh = (vt >> 1) & 1;
                        const int n_half = vt & 1;
                        esimd::simd<int8_t, 64> bv[4];
#pragma unroll
                        for (int nt = 0; nt < 4; ++nt) {
                            const int c = nt * 8;
                            bv[nt].select<8, 4>(0)  = ld_q[0].select<8, 1>(c);
                            bv[nt].select<8, 4>(1)  = ld_q[1].select<8, 1>(c);
                            bv[nt].select<8, 4>(2)  = ld_q[2].select<8, 1>(c);
                            bv[nt].select<8, 4>(3)  = ld_q[3].select<8, 1>(c);
                            bv[nt].select<8, 4>(32) = ld_q[4].select<8, 1>(c);
                            bv[nt].select<8, 4>(33) = ld_q[5].select<8, 1>(c);
                            bv[nt].select<8, 4>(34) = ld_q[6].select<8, 1>(c);
                            bv[nt].select<8, 4>(35) = ld_q[7].select<8, 1>(c);
                        }
#pragma unroll
                        for (int nt = 0; nt < 4; ++nt) {
                            const int nt_g = n_half * 4 + nt;
                            const uint32_t dst_off =
                                kVBase + kv_bank + static_cast<uint32_t>((((v_dh * 8 + nt_g) * 2 + v_sub) * 2 + kh) * 64);
                            esimd::slm_block_store<int8_t, 64>(dst_off, bv[nt]);
                        }
                    }
                    parity ^= 1;
                }
                esimd::barrier(); // ONLY barrier per 32-key tile.
            }
        } else {
            for (int t0 = win_lo; t0 <= win_hi; t0 += 32) {
                const int tile_valid = (win_hi + 1 - t0) < 32 ? (win_hi + 1 - t0) : 32;
                const uint32_t kv_bank = static_cast<uint32_t>(parity) * kKvBankStride;
                const uint32_t sc_bank = static_cast<uint32_t>(parity) * kScBankStride;
                if (tid < 4) {
                    const int s0 = tid * 8;
                    esimd::simd<float, 8> sv(0.0f);
                    if (s0 + 8 <= tile_valid) sv = esimd::block_load<float, 8>(ks_head + t0 + s0);
                    else {
    #pragma unroll
                        for (int j = 0; j < 8; ++j) if (s0 + j < tile_valid) sv[j] = ks_head[t0 + s0 + j];
                    }
                    esimd::slm_block_store<float, 8>(kKScBase + sc_bank + static_cast<uint32_t>(s0 * 4), sv);
                } else if (tid >= 8 && tid < 12) {
                    const int s0 = (tid - 8) * 8;
                    esimd::simd<float, 8> sv(0.0f);
                    if (s0 + 8 <= tile_valid) sv = esimd::block_load<float, 8>(vs_head + t0 + s0);
                    else {
    #pragma unroll
                        for (int j = 0; j < 8; ++j) if (s0 + j < tile_valid) sv[j] = vs_head[t0 + s0 + j];
                    }
                    esimd::slm_block_store<float, 8>(kVScBase + sc_bank + static_cast<uint32_t>(s0 * 4), sv);
                }
                if (tid < 8) {
                    const int sub = tid >> 2;
                    const int kth = (tid >> 1) & 1;
                    const int kdh = tid & 1;
                    const int kd_off = kdh * 64;
                    esimd::simd<uint32_t, 16> kr[8];
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const int li = sub * 16 + kth * 8 + j;
                        const int slot = (li < tile_valid) ? (t0 + li) : 0;
                        esimd::simd<int8_t, 64> qk = esimd::block_load<int8_t, 64>(
                            k_head + static_cast<size_t>(slot) * kD + kd_off, kA16);
                        kr[j] = qk.template bit_cast_view<uint32_t>().read();
                    }
#pragma unroll
                    for (int ks = 0; ks < 2; ++ks) {
                        const int u0 = ks * 8;
                        esimd::simd<uint32_t, 64> B_u32;
                        B_u32.template select<32, 1>(0) = g8_transpose_8x4_u32_reg(
                            kr[0].template select<4, 1>(u0).read(), kr[1].template select<4, 1>(u0).read(),
                            kr[2].template select<4, 1>(u0).read(), kr[3].template select<4, 1>(u0).read(),
                            kr[4].template select<4, 1>(u0).read(), kr[5].template select<4, 1>(u0).read(),
                            kr[6].template select<4, 1>(u0).read(), kr[7].template select<4, 1>(u0).read());
                        B_u32.template select<32, 1>(32) = g8_transpose_8x4_u32_reg(
                            kr[0].template select<4, 1>(u0 + 4).read(), kr[1].template select<4, 1>(u0 + 4).read(),
                            kr[2].template select<4, 1>(u0 + 4).read(), kr[3].template select<4, 1>(u0 + 4).read(),
                            kr[4].template select<4, 1>(u0 + 4).read(), kr[5].template select<4, 1>(u0 + 4).read(),
                            kr[6].template select<4, 1>(u0 + 4).read(), kr[7].template select<4, 1>(u0 + 4).read());
                        const uint32_t dst_off = kKBase + kv_bank + static_cast<uint32_t>(((((sub * 2 + kth) * 2 + kdh) * 2) + ks) * 256);
                        esimd::slm_block_store<uint32_t, 64>(dst_off, B_u32);
                    }
                } else {
                    const int vt = tid - 8;
                    const int v_sub = (vt >> 2) & 1;
                    const int kh = (vt >> 1) & 1;
                    const int v_dh = vt & 1;
                    const int vd_off = v_dh * 64;
                    esimd::simd<int8_t, 64> bv[8];
#pragma unroll
                    for (int kp_i = 0; kp_i < 2; ++kp_i) {
                        const int l0 = v_sub * 16 + (kh * 2 + kp_i) * 4;
                        const int s0 = (l0 + 0 < tile_valid) ? (t0 + l0 + 0) : 0;
                        const int s1 = (l0 + 1 < tile_valid) ? (t0 + l0 + 1) : 0;
                        const int s2 = (l0 + 2 < tile_valid) ? (t0 + l0 + 2) : 0;
                        const int s3 = (l0 + 3 < tile_valid) ? (t0 + l0 + 3) : 0;
                        esimd::simd<int8_t, 64> q0 = esimd::block_load<int8_t, 64>(v_head + static_cast<size_t>(s0) * kD + vd_off, kA16);
                        esimd::simd<int8_t, 64> q1 = esimd::block_load<int8_t, 64>(v_head + static_cast<size_t>(s1) * kD + vd_off, kA16);
                        esimd::simd<int8_t, 64> q2 = esimd::block_load<int8_t, 64>(v_head + static_cast<size_t>(s2) * kD + vd_off, kA16);
                        esimd::simd<int8_t, 64> q3 = esimd::block_load<int8_t, 64>(v_head + static_cast<size_t>(s3) * kD + vd_off, kA16);
#pragma unroll
                        for (int nt = 0; nt < 8; ++nt) {
                            const int c = nt * 8;
                            bv[nt].template select<8, 4>(kp_i * 32 + 0) = q0.template select<8, 1>(c);
                            bv[nt].template select<8, 4>(kp_i * 32 + 1) = q1.template select<8, 1>(c);
                            bv[nt].template select<8, 4>(kp_i * 32 + 2) = q2.template select<8, 1>(c);
                            bv[nt].template select<8, 4>(kp_i * 32 + 3) = q3.template select<8, 1>(c);
                        }
                    }
#pragma unroll
                    for (int nt = 0; nt < 8; ++nt) {
                        const uint32_t dst_off = kVBase + kv_bank + static_cast<uint32_t>((((v_dh * 8 + nt) * 2 + v_sub) * 2 + kh) * 64);
                        esimd::slm_block_store<int8_t, 64>(dst_off, bv[nt]);
                    }
                }
                esimd::barrier();
            const bool tile_active = row_valid && (t0 + 31 >= my_lo) && (t0 <= my_hi);
            if (tile_active) {
                esimd::simd<float, kAccElems> s_all[4];
#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
#pragma unroll
                    for (int th = 0; th < 2; ++th) {
                        esimd::simd<int32_t, kAccElems> s_i32(0);
#pragma unroll
                        for (int kd = 0; kd < 4; ++kd) {
                            const uint32_t k_off = kKBase + kv_bank + static_cast<uint32_t>((((sub * 2 + th) * 4) + kd) * 256);
                            esimd::simd<int8_t, 256> B_k = esimd::slm_block_load<int8_t, 256>(k_off);
                            s_i32 = esimd::xmx::dpas<8, kQT, int32_t>(s_i32, B_k, Q_i8[kd]);
                        }
                        s_all[sub * 2 + th] = esimd::convert<float>(s_i32);
                    }
                }

                esimd::simd<float, 16> ksc0 = esimd::slm_block_load<float, 16>(kKScBase + sc_bank);
                esimd::simd<float, 16> ksc1 = esimd::slm_block_load<float, 16>(kKScBase + sc_bank + 64u);
                esimd::simd<float, 16> vsc0 = esimd::slm_block_load<float, 16>(kVScBase + sc_bank);
                esimd::simd<float, 16> vsc1 = esimd::slm_block_load<float, 16>(kVScBase + sc_bank + 64u);

                const esimd::simd<int, 16> k0 = iota16 + t0;
                const esimd::simd<int, 16> k1 = iota16 + (t0 + 16);
                const esimd::simd_mask<16> inv0 = (k0 < my_lo) | (k0 > my_hi);
                const esimd::simd_mask<16> inv1 = (k1 < my_lo) | (k1 > my_hi);
                const bool full_valid = (t0 >= my_lo) && (t0 + 31 <= my_hi);

                esimd::simd<uint8_t, kQT * 32> P_u8;
                esimd::simd<float, kQT> p_deq(0.0f);
#pragma unroll
                for (int q = 0; q < kQT; ++q) {
                    const float qsc = float(q_sc_scaled[q]);
                    esimd::simd<float, 16> sc0, sc1;
                    sc0.template select<8, 1>(0) = s_all[0].template select<8, 1>(q * 8);
                    sc0.template select<8, 1>(8) = s_all[1].template select<8, 1>(q * 8);
                    sc1.template select<8, 1>(0) = s_all[2].template select<8, 1>(q * 8);
                    sc1.template select<8, 1>(8) = s_all[3].template select<8, 1>(q * 8);
                    sc0 *= ksc0 * qsc;
                    sc1 *= ksc1 * qsc;
                    if (!full_valid) {
                        sc0.merge(-1.0e30f, inv0);
                        sc1.merge(-1.0e30f, inv1);
                    }
                    const float m0 = esimd::hmax<float>(sc0);
                    const float m1 = esimd::hmax<float>(sc1);
                    const float tile_max = (m0 > m1) ? m0 : m1;
                    const float prev_max = float(running_max[q]);
                    const float new_max = !has_any_tile ? tile_max : ((tile_max > prev_max) ? tile_max : prev_max);
                    const float rescale = !has_any_tile ? 0.0f : esimd::exp2(prev_max - new_max);

                    esimd::simd<float, 16> pf0 = esimd::exp2(esimd::max<float>(sc0 - new_max, -126.0f));
                    esimd::simd<float, 16> pf1 = esimd::exp2(esimd::max<float>(sc1 - new_max, -126.0f));
                    if (!full_valid) {
                        pf0.merge(0.0f, inv0);
                        pf1.merge(0.0f, inv1);
                    }
                    running_sum[q] = float(running_sum[q]) * rescale +
                                     esimd::reduce<float>(pf0 + pf1, std::plus<>{});
                    running_max[q] = new_max;

                    esimd::simd<float, 16> pv0 = pf0 * vsc0;
                    esimd::simd<float, 16> pv1 = pf1 * vsc1;
                    const float vmax0 = esimd::hmax<float>(pv0);
                    const float vmax1 = esimd::hmax<float>(pv1);
                    const float tile_vmax = (vmax0 > vmax1) ? vmax0 : vmax1;
                    const float inv_vmax = (tile_vmax > 0.0f) ? (255.0f / tile_vmax) : 0.0f;
                    p_deq[q] = tile_vmax * (1.0f / 255.0f);

                    P_u8.template select<16, 1>(q * 32 + 0) = esimd::convert<uint8_t>(
                        esimd::min<float>(255.0f, esimd::max<float>(0.0f, esimd::rnde<float>(pv0 * inv_vmax))));
                    P_u8.template select<16, 1>(q * 32 + 16) = esimd::convert<uint8_t>(
                        esimd::min<float>(255.0f, esimd::max<float>(0.0f, esimd::rnde<float>(pv1 * inv_vmax))));
#pragma unroll
                    for (int nt = 0; nt < 16; ++nt) {
                        O_acc[nt].template select<8, 1>(q * 8) *= rescale;
                    }
                }
                has_any_tile = true;

                const uint32_t v_base = kVBase + kv_bank;
#pragma unroll
                for (int nt = 0; nt < 16; ++nt) {
                    esimd::simd<int8_t, 256> B_v = esimd::slm_block_load<int8_t, 256>(
                        v_base + static_cast<uint32_t>(nt * 256));
                    esimd::simd<int32_t, kAccElems> o_i32 =
                        esimd::xmx::dpas<8, kQT, int32_t>(esimd::simd<int32_t, kAccElems>(0), B_v, P_u8);
                    esimd::simd<float, kAccElems> o_f = esimd::convert<float>(o_i32);
#pragma unroll
                    for (int q = 0; q < kQT; ++q) {
                        O_acc[nt].template select<8, 1>(q * 8) += o_f.template select<8, 1>(q * 8) * float(p_deq[q]);
                    }
                }
            }
                parity ^= 1;
            }
        }

        if (!row_valid) return;
#pragma unroll
        for (int q = 0; q < kQT; ++q) {
            const float rsum = float(running_sum[q]);
            const float inv_sum = (rsum > 0.0f) ? (1.0f / rsum) : 0.0f;
            esimd::simd<float, 64> out0, out1;
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                out0.template select<8, 1>(nt * 8) = O_acc[nt].template select<8, 1>(q * 8) * inv_sum;
                out1.template select<8, 1>(nt * 8) = O_acc[nt + 8].template select<8, 1>(q * 8) * inv_sum;
            }
            const size_t out_off = (static_cast<size_t>(my_row) * static_cast<size_t>(num_heads) +
                                    static_cast<size_t>(h0 + q)) * kD;
            if constexpr (HasGate) {
                esimd::simd<float, 64> gv0 = esimd::convert<float>(esimd::block_load<bf16, 64>(gate + out_off, kA16));
                esimd::simd<float, 64> gv1 = esimd::convert<float>(esimd::block_load<bf16, 64>(gate + out_off + 64, kA16));
                out0 *= 1.0f / (1.0f + esimd::exp2(-gv0 * kLog2e));
                out1 *= 1.0f / (1.0f + esimd::exp2(-gv1 * kLog2e));
            }
            esimd::block_store<bf16, 64>(O + out_off, esimd::convert<bf16>(out0), kA16);
            esimd::block_store<bf16, 64>(O + out_off + 64, esimd::convert<bf16>(out1), kA16);
        }
    }
};

// C9-5: 64-key, 1-barrier double-buffered GQA-16 INT8 dpas<8,4> (33 KB SLM).
// Halves barrier count vs 1BAR=2 while keeping exact same GRF footprint (zero spill).
template <bool HasGate>
struct GlobalInt8PrefillXmxI8Dpas1Bar64KeyKernel {
    static constexpr int kRowsPerWg = 8;
    static constexpr int kWg = 32;
    static constexpr int kQT = 4;
    static constexpr int kAccElems = kQT * 8;
    static constexpr uint32_t kHalfKvStride = 8192u;
    static constexpr uint32_t kKvBankStride = 16384u; // 2 x (4096 K + 4096 V)
    static constexpr uint32_t kKBase = 0u;
    static constexpr uint32_t kVBase = 4096u;
    static constexpr uint32_t kHalfScStride = 256u;
    static constexpr uint32_t kScBankStride = 512u;
    static constexpr uint32_t kKScBase = 32768u;
    static constexpr uint32_t kVScBase = 32896u;
    static constexpr uint32_t kSlmBytes = 33792u; // 33.0 KB total (2 WGs/core max @ GRF=256)

    const bf16* Q;
    const int8_t* K_i8;
    const int8_t* V_i8;
    const float* K_sc;
    const float* V_sc;
    const bf16* gate;
    bf16* O;
    int rows;
    int start_pos;
    int num_heads;
    int num_kv_heads;
    int cache_rows;
    int window;
    float scale_log2e;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>};
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();

        const int group_id = static_cast<int>(it.get_group(0));
        const int tid = static_cast<int>(it.get_local_linear_id());
        const int r_loc = tid >> 2;
        const int q_qtr = tid & 3;

        const int row_groups = (rows + kRowsPerWg - 1) / kRowsPerWg;
        const int rg = (row_groups - 1) - (group_id / num_kv_heads);
        const int kv_h = group_id % num_kv_heads;
        const int row0 = rg * kRowsPerWg;
        const int row_last = (row0 + kRowsPerWg - 1 < rows) ? (row0 + kRowsPerWg - 1) : (rows - 1);
        const int my_row = row0 + r_loc;
        const bool row_valid = (my_row < rows);
        const int h0 = kv_h * 16 + q_qtr * kQT;

        const int win_lo = (window > 0 && (start_pos + row0) - window + 1 > 0)
                               ? ((start_pos + row0) - window + 1) : 0;
        const int win_hi = start_pos + row_last;
        const int my_abs_q = row_valid ? (start_pos + my_row) : (start_pos + row0);
        const int my_lo = (window > 0 && my_abs_q - window + 1 > 0)
                              ? (my_abs_q - window + 1) : 0;
        const int my_hi = my_abs_q;

        esimd::simd<int8_t, kQT * 32> Q_i8[4];
        esimd::simd<float, kQT> q_sc_scaled(0.0f);
        if (row_valid) {
#pragma unroll
            for (int q = 0; q < kQT; ++q) {
                const size_t q_off = (static_cast<size_t>(my_row) * static_cast<size_t>(num_heads) +
                                      static_cast<size_t>(h0 + q)) * kD;
                esimd::simd<float, 64> qf0 = esimd::convert<float>(esimd::block_load<bf16, 64>(Q + q_off, kA16));
                esimd::simd<float, 64> qf1 = esimd::convert<float>(esimd::block_load<bf16, 64>(Q + q_off + 64, kA16));
                const float am0 = esimd::hmax<float>(esimd::abs<float>(qf0));
                const float am1 = esimd::hmax<float>(esimd::abs<float>(qf1));
                const float amax = (am0 > am1) ? am0 : am1;
                const float qs = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 1.0f;
                const float qinv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                q_sc_scaled[q] = qs * scale_log2e;
                esimd::simd<int8_t, 64> qi0 = esimd::convert<int8_t>(
                    esimd::max<float>(-127.0f, esimd::min<float>(127.0f, esimd::rnde<float>(qf0 * qinv))));
                esimd::simd<int8_t, 64> qi1 = esimd::convert<int8_t>(
                    esimd::max<float>(-127.0f, esimd::min<float>(127.0f, esimd::rnde<float>(qf1 * qinv))));
                Q_i8[0].template select<32, 1>(q * 32) = qi0.template select<32, 1>(0);
                Q_i8[1].template select<32, 1>(q * 32) = qi0.template select<32, 1>(32);
                Q_i8[2].template select<32, 1>(q * 32) = qi1.template select<32, 1>(0);
                Q_i8[3].template select<32, 1>(q * 32) = qi1.template select<32, 1>(32);
            }
        }

        esimd::simd<float, kAccElems> O_acc[16];
#pragma unroll
        for (int nt = 0; nt < 16; ++nt) O_acc[nt] = 0.0f;
        esimd::simd<float, kQT> running_max(-1.0e30f);
        esimd::simd<float, kQT> running_sum(0.0f);
        bool has_any_tile = false;

        const size_t kv_sc_base = static_cast<size_t>(kv_h) * static_cast<size_t>(cache_rows);
        const int8_t* k_head = K_i8 + kv_sc_base * kD;
        const int8_t* v_head = V_i8 + kv_sc_base * kD;
        const float* ks_head = K_sc + kv_sc_base;
        const float* vs_head = V_sc + kv_sc_base;
        const esimd::simd<int, 16> iota16(0, 1);
        int parity = 0;

        for (int t_blk = win_lo; t_blk <= win_hi; t_blk += 64) {
            const uint32_t kv_base_bank = static_cast<uint32_t>(parity) * kKvBankStride;
            const uint32_t sc_base_bank = static_cast<uint32_t>(parity) * kScBankStride;

            // Phase 0: load 2 x 32-key sub-tiles into SLM bank[parity], ONE barrier!
            for (int st = 0; st < 2; ++st) {
                const int t0 = t_blk + st * 32;
                const int tile_valid = (t0 <= win_hi) ? (((win_hi + 1 - t0) < 32) ? (win_hi + 1 - t0) : 32) : 0;
                const uint32_t kv_bank = kv_base_bank + static_cast<uint32_t>(st) * kHalfKvStride;
                const uint32_t sc_bank = sc_base_bank + static_cast<uint32_t>(st) * kHalfScStride;
                if (tid < 4) {
                    const int s0 = tid * 8;
                    esimd::simd<float, 8> sv(0.0f);
                    if (s0 + 8 <= tile_valid) sv = esimd::block_load<float, 8>(ks_head + t0 + s0);
                    else {
#pragma unroll
                        for (int j = 0; j < 8; ++j) if (s0 + j < tile_valid) sv[j] = ks_head[t0 + s0 + j];
                    }
                    esimd::slm_block_store<float, 8>(kKScBase + sc_bank + static_cast<uint32_t>(s0 * 4), sv);
                } else if (tid >= 8 && tid < 12) {
                    const int s0 = (tid - 8) * 8;
                    esimd::simd<float, 8> sv(0.0f);
                    if (s0 + 8 <= tile_valid) sv = esimd::block_load<float, 8>(vs_head + t0 + s0);
                    else {
#pragma unroll
                        for (int j = 0; j < 8; ++j) if (s0 + j < tile_valid) sv[j] = vs_head[t0 + s0 + j];
                    }
                    esimd::slm_block_store<float, 8>(kVScBase + sc_bank + static_cast<uint32_t>(s0 * 4), sv);
                }
                if (tid < 16) {
                    const int sub = tid >> 3;
                    const int kth = (tid >> 2) & 1;
                    const int kdh = (tid >> 1) & 1;
                    const int ks = tid & 1;
                    const int kd_off = kdh * 64 + ks * 32;
                    esimd::simd<uint32_t, 8> kr[8];
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const int li = sub * 16 + kth * 8 + j;
                        const int slot = (li < tile_valid) ? (t0 + li) : 0;
                        esimd::simd<int8_t, 32> qk = esimd::block_load<int8_t, 32>(
                            k_head + static_cast<size_t>(slot) * kD + kd_off, kA16);
                        kr[j] = qk.template bit_cast_view<uint32_t>().read();
                    }
                    esimd::simd<uint32_t, 64> B_u32;
                    B_u32.template select<32, 1>(0) = g8_transpose_8x4_u32_reg(
                        kr[0].template select<4, 1>(0).read(), kr[1].template select<4, 1>(0).read(),
                        kr[2].template select<4, 1>(0).read(), kr[3].template select<4, 1>(0).read(),
                        kr[4].template select<4, 1>(0).read(), kr[5].template select<4, 1>(0).read(),
                        kr[6].template select<4, 1>(0).read(), kr[7].template select<4, 1>(0).read());
                    B_u32.template select<32, 1>(32) = g8_transpose_8x4_u32_reg(
                        kr[0].template select<4, 1>(4).read(), kr[1].template select<4, 1>(4).read(),
                        kr[2].template select<4, 1>(4).read(), kr[3].template select<4, 1>(4).read(),
                        kr[4].template select<4, 1>(4).read(), kr[5].template select<4, 1>(4).read(),
                        kr[6].template select<4, 1>(4).read(), kr[7].template select<4, 1>(4).read());
                    const uint32_t dst_off = kKBase + kv_bank + static_cast<uint32_t>(tid * 256);
                    esimd::slm_block_store<uint32_t, 64>(dst_off, B_u32);
                } else {
                    const int vt = tid - 16;
                    const int v_sub = (vt >> 3) & 1;
                    const int kh = (vt >> 2) & 1;
                    const int v_dh = (vt >> 1) & 1;
                    const int n_half = vt & 1;
                    const int vd_off = v_dh * 64 + n_half * 32;
                    esimd::simd<int8_t, 64> bv[4];
#pragma unroll
                    for (int kp_i = 0; kp_i < 2; ++kp_i) {
                        const int l0 = v_sub * 16 + (kh * 2 + kp_i) * 4;
                        const int s0 = (l0 + 0 < tile_valid) ? (t0 + l0 + 0) : 0;
                        const int s1 = (l0 + 1 < tile_valid) ? (t0 + l0 + 1) : 0;
                        const int s2 = (l0 + 2 < tile_valid) ? (t0 + l0 + 2) : 0;
                        const int s3 = (l0 + 3 < tile_valid) ? (t0 + l0 + 3) : 0;
                        esimd::simd<int8_t, 32> q0 = esimd::block_load<int8_t, 32>(v_head + static_cast<size_t>(s0) * kD + vd_off, kA16);
                        esimd::simd<int8_t, 32> q1 = esimd::block_load<int8_t, 32>(v_head + static_cast<size_t>(s1) * kD + vd_off, kA16);
                        esimd::simd<int8_t, 32> q2 = esimd::block_load<int8_t, 32>(v_head + static_cast<size_t>(s2) * kD + vd_off, kA16);
                        esimd::simd<int8_t, 32> q3 = esimd::block_load<int8_t, 32>(v_head + static_cast<size_t>(s3) * kD + vd_off, kA16);
#pragma unroll
                        for (int nt = 0; nt < 4; ++nt) {
                            const int c = nt * 8;
                            bv[nt].template select<8, 4>(kp_i * 32 + 0) = q0.template select<8, 1>(c);
                            bv[nt].template select<8, 4>(kp_i * 32 + 1) = q1.template select<8, 1>(c);
                            bv[nt].template select<8, 4>(kp_i * 32 + 2) = q2.template select<8, 1>(c);
                            bv[nt].template select<8, 4>(kp_i * 32 + 3) = q3.template select<8, 1>(c);
                        }
                    }
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        const int nt_g = n_half * 4 + nt;
                        const uint32_t dst_off = kVBase + kv_bank + static_cast<uint32_t>((((v_dh * 8 + nt_g) * 2 + v_sub) * 2 + kh) * 64);
                        esimd::slm_block_store<int8_t, 64>(dst_off, bv[nt]);
                    }
                }
            }
            esimd::barrier(); // ONLY barrier per 64 keys!

            // Phase 1: consume both 32-key sub-tiles with zero additional barriers or GRF pressure.
            for (int st = 0; st < 2; ++st) {
                const int t0 = t_blk + st * 32;
                const bool tile_active = row_valid && (t0 <= win_hi) && (t0 + 31 >= my_lo) && (t0 <= my_hi);
                if (!tile_active) continue;
                const uint32_t kv_bank = kv_base_bank + static_cast<uint32_t>(st) * kHalfKvStride;
                const uint32_t sc_bank = sc_base_bank + static_cast<uint32_t>(st) * kHalfScStride;
                esimd::simd<float, kAccElems> s_all[4];
#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
#pragma unroll
                    for (int th = 0; th < 2; ++th) {
                        esimd::simd<int32_t, kAccElems> s_i32(0);
#pragma unroll
                        for (int kd = 0; kd < 4; ++kd) {
                            const uint32_t k_off = kKBase + kv_bank + static_cast<uint32_t>((((sub * 2 + th) * 4) + kd) * 256);
                            esimd::simd<int8_t, 256> B_k = esimd::slm_block_load<int8_t, 256>(k_off);
                            s_i32 = esimd::xmx::dpas<8, kQT, int32_t>(s_i32, B_k, Q_i8[kd]);
                        }
                        s_all[sub * 2 + th] = esimd::convert<float>(s_i32);
                    }
                }

                esimd::simd<float, 16> ksc0 = esimd::slm_block_load<float, 16>(kKScBase + sc_bank);
                esimd::simd<float, 16> ksc1 = esimd::slm_block_load<float, 16>(kKScBase + sc_bank + 64u);
                esimd::simd<float, 16> vsc0 = esimd::slm_block_load<float, 16>(kVScBase + sc_bank);
                esimd::simd<float, 16> vsc1 = esimd::slm_block_load<float, 16>(kVScBase + sc_bank + 64u);

                const esimd::simd<int, 16> k0 = iota16 + t0;
                const esimd::simd<int, 16> k1 = iota16 + (t0 + 16);
                const esimd::simd_mask<16> inv0 = (k0 < my_lo) | (k0 > my_hi);
                const esimd::simd_mask<16> inv1 = (k1 < my_lo) | (k1 > my_hi);
                const bool full_valid = (t0 >= my_lo) && (t0 + 31 <= my_hi);

                esimd::simd<uint8_t, kQT * 32> P_u8;
                esimd::simd<float, kQT> p_deq(0.0f);
#pragma unroll
                for (int q = 0; q < kQT; ++q) {
                    const float qsc = float(q_sc_scaled[q]);
                    esimd::simd<float, 16> sc0, sc1;
                    sc0.template select<8, 1>(0) = s_all[0].template select<8, 1>(q * 8);
                    sc0.template select<8, 1>(8) = s_all[1].template select<8, 1>(q * 8);
                    sc1.template select<8, 1>(0) = s_all[2].template select<8, 1>(q * 8);
                    sc1.template select<8, 1>(8) = s_all[3].template select<8, 1>(q * 8);
                    sc0 *= ksc0 * qsc;
                    sc1 *= ksc1 * qsc;
                    if (!full_valid) {
                        sc0.merge(-1.0e30f, inv0);
                        sc1.merge(-1.0e30f, inv1);
                    }
                    const float m0 = esimd::hmax<float>(sc0);
                    const float m1 = esimd::hmax<float>(sc1);
                    const float tile_max = (m0 > m1) ? m0 : m1;
                    const float prev_max = float(running_max[q]);
                    const float new_max = !has_any_tile ? tile_max : ((tile_max > prev_max) ? tile_max : prev_max);
                    const float rescale = !has_any_tile ? 0.0f : esimd::exp2(prev_max - new_max);

                    esimd::simd<float, 16> pf0 = esimd::exp2(esimd::max<float>(sc0 - new_max, -126.0f));
                    esimd::simd<float, 16> pf1 = esimd::exp2(esimd::max<float>(sc1 - new_max, -126.0f));
                    if (!full_valid) {
                        pf0.merge(0.0f, inv0);
                        pf1.merge(0.0f, inv1);
                    }
                    running_sum[q] = float(running_sum[q]) * rescale +
                                     esimd::reduce<float>(pf0 + pf1, std::plus<>{});
                    running_max[q] = new_max;

                    esimd::simd<float, 16> pv0 = pf0 * vsc0;
                    esimd::simd<float, 16> pv1 = pf1 * vsc1;
                    const float vmax0 = esimd::hmax<float>(pv0);
                    const float vmax1 = esimd::hmax<float>(pv1);
                    const float tile_vmax = (vmax0 > vmax1) ? vmax0 : vmax1;
                    const float inv_vmax = (tile_vmax > 0.0f) ? (255.0f / tile_vmax) : 0.0f;
                    p_deq[q] = tile_vmax * (1.0f / 255.0f);

                    P_u8.template select<16, 1>(q * 32 + 0) = esimd::convert<uint8_t>(
                        esimd::min<float>(255.0f, esimd::max<float>(0.0f, esimd::rnde<float>(pv0 * inv_vmax))));
                    P_u8.template select<16, 1>(q * 32 + 16) = esimd::convert<uint8_t>(
                        esimd::min<float>(255.0f, esimd::max<float>(0.0f, esimd::rnde<float>(pv1 * inv_vmax))));
#pragma unroll
                    for (int nt = 0; nt < 16; ++nt) {
                        O_acc[nt].template select<8, 1>(q * 8) *= rescale;
                    }
                }
                has_any_tile = true;

                const uint32_t v_base = kVBase + kv_bank;
#pragma unroll
                for (int nt = 0; nt < 16; ++nt) {
                    esimd::simd<int8_t, 256> B_v = esimd::slm_block_load<int8_t, 256>(
                        v_base + static_cast<uint32_t>(nt * 256));
                    esimd::simd<int32_t, kAccElems> o_i32 =
                        esimd::xmx::dpas<8, kQT, int32_t>(esimd::simd<int32_t, kAccElems>(0), B_v, P_u8);
                    esimd::simd<float, kAccElems> o_f = esimd::convert<float>(o_i32);
#pragma unroll
                    for (int q = 0; q < kQT; ++q) {
                        O_acc[nt].template select<8, 1>(q * 8) += o_f.template select<8, 1>(q * 8) * float(p_deq[q]);
                    }
                }
            }
            parity ^= 1;
        }

        if (!row_valid) return;
#pragma unroll
        for (int q = 0; q < kQT; ++q) {
            const float rsum = float(running_sum[q]);
            const float inv_sum = (rsum > 0.0f) ? (1.0f / rsum) : 0.0f;
            esimd::simd<float, 64> out0, out1;
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                out0.template select<8, 1>(nt * 8) = O_acc[nt].template select<8, 1>(q * 8) * inv_sum;
                out1.template select<8, 1>(nt * 8) = O_acc[nt + 8].template select<8, 1>(q * 8) * inv_sum;
            }
            const size_t out_off = (static_cast<size_t>(my_row) * static_cast<size_t>(num_heads) +
                                    static_cast<size_t>(h0 + q)) * kD;
            if constexpr (HasGate) {
                esimd::simd<float, 64> gv0 = esimd::convert<float>(esimd::block_load<bf16, 64>(gate + out_off, kA16));
                esimd::simd<float, 64> gv1 = esimd::convert<float>(esimd::block_load<bf16, 64>(gate + out_off + 64, kA16));
                out0 *= 1.0f / (1.0f + esimd::exp2(-gv0 * kLog2e));
                out1 *= 1.0f / (1.0f + esimd::exp2(-gv1 * kLog2e));
            }
            esimd::block_store<bf16, 64>(O + out_off, esimd::convert<bf16>(out0), kA16);
            esimd::block_store<bf16, 64>(O + out_off + 64, esimd::convert<bf16>(out1), kA16);
        }
    }
};

// C6-3 v6: ESIMD dp4a 1-thread-per-Q-head GQA-16 Split-K decode/verify attention
// over INT8 Global KV. Eliminates per-key cross-lane reduce_over_group, quantizes Q
// once to int8 (32x dp4a per key), uses 16-key interleaved blocks across kSplitK=16,
// double-buffered 8.25 KB SLM (1 barrier/16 keys), and rescales O_acc once per 16 keys!
template <bool UseCtrl, bool TwoRows>
SYCL_ESIMD_FUNCTION inline void gi8_s1_esimd_dp4a_body_ids(
    int tid,
    int gid,
    const bf16* q_ptr,
    const int8_t* k_i8,
    const int8_t* v_i8,
    const float* k_scale,
    const float* v_scale,
    float* partial_o,
    float* partial_m,
    float* partial_l,
    const aurex::GraphControl* d_ctrl,
    int rows,
    int start_pos_val,
    int num_heads,
    int num_kv_heads,
    int cache_rows,
    float scale_log2e,
    bool use_tree = false,
    uint16_t anc0 = 0u,
    uint16_t anc1 = 0u,
    int num_splits = kSplitK) {
    constexpr uint32_t kKvBankStride = 4096u; // 2048 K + 2048 V
    constexpr uint32_t kKBase = 0u;
    constexpr uint32_t kVBase = 2048u;
    constexpr uint32_t kScBankStride = 128u;  // 64 K_sc + 64 V_sc
    constexpr uint32_t kKScBase = 8192u;
    constexpr uint32_t kVScBase = 8256u;
    constexpr uint32_t kSlmBytes = 8448u;     // 8.25 KB total
    esimd::slm_init<kSlmBytes>();

    const int active_splits = (num_splits > 0 && num_splits <= kSplitK) ? num_splits : kSplitK;
    const int split = gid % active_splits;
    const int tmp = gid / active_splits;
    const int kv_h = tmp % num_kv_heads;
    const int q_chunk = tmp / num_kv_heads;
    const int q_base = q_chunk * 2;
    const int q_cnt = TwoRows ? ((rows - q_base >= 2) ? 2 : 1) : 1;
    const int head = kv_h * 16 + tid;
    const int start_pos = UseCtrl ? d_ctrl->step : start_pos_val;
    const size_t ml_stride = static_cast<size_t>(num_heads) * kSplitK;

    // Quantize Q once per 128 dims into 32 packed int32 words.
    const size_t q0_off = (static_cast<size_t>(q_base) * static_cast<size_t>(num_heads) +
                           static_cast<size_t>(head)) * kD;
    esimd::simd<float, 64> q0f0 = esimd::convert<float>(esimd::block_load<bf16, 64>(q_ptr + q0_off, kA16));
    esimd::simd<float, 64> q0f1 = esimd::convert<float>(esimd::block_load<bf16, 64>(q_ptr + q0_off + 64, kA16));
    const float am0a = esimd::hmax<float>(esimd::abs<float>(q0f0));
    const float am0b = esimd::hmax<float>(esimd::abs<float>(q0f1));
    const float amax0 = (am0a > am0b) ? am0a : am0b;
    const float q0_sc = ((amax0 > 0.0f) ? (amax0 * (1.0f / 127.0f)) : 1.0f) * scale_log2e;
    const float q0_inv = (amax0 > 0.0f) ? (127.0f / amax0) : 0.0f;
    esimd::simd<int8_t, 128> q0_i8;
    q0_i8.template select<64, 1>(0) = esimd::convert<int8_t>(
        esimd::max<float>(-127.0f, esimd::min<float>(127.0f, esimd::rnde<float>(q0f0 * q0_inv))));
    q0_i8.template select<64, 1>(64) = esimd::convert<int8_t>(
        esimd::max<float>(-127.0f, esimd::min<float>(127.0f, esimd::rnde<float>(q0f1 * q0_inv))));
    esimd::simd<int32_t, 32> q0_i32 = q0_i8.template bit_cast_view<int32_t>().read();

    esimd::simd<int32_t, 32> q1_i32(0);
    float q1_sc = 0.0f;
    if constexpr (TwoRows) {
        if (q_cnt > 1) {
            const size_t q1_off = q0_off + static_cast<size_t>(num_heads) * kD;
            esimd::simd<float, 64> q1f0 = esimd::convert<float>(esimd::block_load<bf16, 64>(q_ptr + q1_off, kA16));
            esimd::simd<float, 64> q1f1 = esimd::convert<float>(esimd::block_load<bf16, 64>(q_ptr + q1_off + 64, kA16));
            const float am1a = esimd::hmax<float>(esimd::abs<float>(q1f0));
            const float am1b = esimd::hmax<float>(esimd::abs<float>(q1f1));
            const float amax1 = (am1a > am1b) ? am1a : am1b;
            q1_sc = ((amax1 > 0.0f) ? (amax1 * (1.0f / 127.0f)) : 1.0f) * scale_log2e;
            const float q1_inv = (amax1 > 0.0f) ? (127.0f / amax1) : 0.0f;
            esimd::simd<int8_t, 128> q1_i8;
            q1_i8.template select<64, 1>(0) = esimd::convert<int8_t>(
                esimd::max<float>(-127.0f, esimd::min<float>(127.0f, esimd::rnde<float>(q1f0 * q1_inv))));
            q1_i8.template select<64, 1>(64) = esimd::convert<int8_t>(
                esimd::max<float>(-127.0f, esimd::min<float>(127.0f, esimd::rnde<float>(q1f1 * q1_inv))));
            q1_i32 = q1_i8.template bit_cast_view<int32_t>().read();
        }
    }

    const int hi0 = start_pos + q_base;
    const int hi1 = hi0 + q_cnt - 1;
    const int total_keys = hi1 + 1;

    const size_t kv_sc_base = static_cast<size_t>(kv_h) * static_cast<size_t>(cache_rows);
    const int8_t* k_head = k_i8 + kv_sc_base * kD;
    const int8_t* v_head = v_i8 + kv_sc_base * kD;
    const float* ks_head = k_scale + kv_sc_base;
    const float* vs_head = v_scale + kv_sc_base;

    esimd::simd<float, 128> acc0(0.0f);
    esimd::simd<float, 128> acc1(0.0f);
    float m0 = -1.0e30f, l0 = 0.0f;
    float m1 = -1.0e30f, l1 = 0.0f;
    const esimd::simd<int32_t, 32> zero32(0);
    const esimd::simd<int, 16> iota16(0, 1);
    int parity = 0;

    // Interleaved 16-key blocks across active_splits (<= kSplitK=16) -> adjacent DRAM bursts.
    for (int t_blk = split * 16; t_blk < total_keys; t_blk += active_splits * 16) {
        const uint32_t kv_bank = static_cast<uint32_t>(parity) * kKvBankStride;
        const uint32_t sc_bank = static_cast<uint32_t>(parity) * kScBankStride;

        const int t_lane = t_blk + tid;
        const bool lane_valid = (t_lane < total_keys);
        const int slot = lane_valid ? t_lane : 0;
        const esimd::simd<uint32_t, 32> kw = esimd::block_load<uint32_t, 32>(
            reinterpret_cast<const uint32_t*>(k_head + static_cast<size_t>(slot) * kD), kA16);
        const esimd::simd<uint32_t, 32> vw = esimd::block_load<uint32_t, 32>(
            reinterpret_cast<const uint32_t*>(v_head + static_cast<size_t>(slot) * kD), kA16);
        esimd::slm_block_store<uint32_t, 32>(kKBase + kv_bank + static_cast<uint32_t>(tid * 128), kw);
        esimd::slm_block_store<uint32_t, 32>(kVBase + kv_bank + static_cast<uint32_t>(tid * 128), vw);
        const float ks_l = lane_valid ? ks_head[slot] : 0.0f;
        const float vs_l = lane_valid ? vs_head[slot] : 0.0f;
        esimd::slm_scalar_store<float>(kKScBase + sc_bank + static_cast<uint32_t>(tid * 4), ks_l);
        esimd::slm_scalar_store<float>(kVScBase + sc_bank + static_cast<uint32_t>(tid * 4), vs_l);
        esimd::barrier(); // Double-buffered -> 1 barrier per 16 keys!

        const esimd::simd<float, 16> ksc = esimd::slm_block_load<float, 16>(kKScBase + sc_bank);
        const esimd::simd<float, 16> vsc = esimd::slm_block_load<float, 16>(kVScBase + sc_bank);
        const bool valid0 = (t_blk <= hi0);
        const bool block_has_tree = use_tree && (t_blk + 15 >= start_pos);
        const bool full0 = !block_has_tree && (t_blk + 15 <= hi0);
        esimd::simd_mask<16> inv0 = (iota16 + t_blk) > hi0;
        if (block_has_tree) {
            const esimd::simd<int, 16> kp = iota16 + t_blk;
            const esimd::simd_mask<16> is_draft = (kp >= start_pos);
            const esimd::simd<uint32_t, 16> rel = esimd::convert<uint32_t>(
                esimd::max<int>(0, esimd::min<int>(15, kp - start_pos)));
            const esimd::simd_mask<16> anc_miss =
                ((esimd::simd<uint32_t, 16>(static_cast<uint32_t>(anc0)) >> rel) & 1u) == 0u;
            inv0 |= (is_draft & anc_miss);
        }

        esimd::simd<float, 16> ev0(0.0f);
        esimd::simd<float, 16> ev1(0.0f);

        if constexpr (!TwoRows) {
            if (valid0) {
                esimd::simd<float, 16> s0;
#pragma unroll 4
                for (int kk = 0; kk < 16; ++kk) {
                    const esimd::simd<int32_t, 32> ki =
                        esimd::slm_block_load<int32_t, 32>(kKBase + kv_bank + static_cast<uint32_t>(kk * 128));
                    const esimd::simd<int32_t, 32> dp = esimd::dp4a<int32_t>(zero32, q0_i32, ki);
                    s0[kk] = static_cast<float>(esimd::reduce<int32_t>(dp, std::plus<>{}));
                }
                s0 *= ksc * q0_sc;
                if (!full0) s0.merge(-1.0e30f, inv0);
                const float blk_max = esimd::hmax<float>(s0);
                const float nm0 = (l0 == 0.0f) ? blk_max : ((blk_max > m0) ? blk_max : m0);
                const float c0 = (l0 == 0.0f) ? 0.0f : esimd::exp2(m0 - nm0);
                esimd::simd<float, 16> e0 = esimd::exp2(esimd::max<float>(s0 - nm0, -126.0f));
                if (!full0) e0.merge(0.0f, inv0);
                l0 = l0 * c0 + esimd::reduce<float>(e0, std::plus<>{});
                m0 = nm0;
                acc0 *= c0;
                ev0 = e0 * vsc;
#pragma unroll 4
                for (int kk = 0; kk < 16; ++kk) {
                    const float ev = float(ev0[kk]);
                    esimd::simd<uint32_t, 32> vw =
                        esimd::slm_block_load<uint32_t, 32>(kVBase + kv_bank + static_cast<uint32_t>(kk * 128));
                    esimd::simd<int8_t, 128> vq = vw.template bit_cast_view<int8_t>().read();
                    acc0.template select<32, 1>(0)  += ev * esimd::convert<float>(vq.template select<32, 1>(0).read());
                    acc0.template select<32, 1>(32) += ev * esimd::convert<float>(vq.template select<32, 1>(32).read());
                    acc0.template select<32, 1>(64) += ev * esimd::convert<float>(vq.template select<32, 1>(64).read());
                    acc0.template select<32, 1>(96) += ev * esimd::convert<float>(vq.template select<32, 1>(96).read());
                }
            }
        } else {
            esimd::simd<float, 16> s0(0.0f), s1(0.0f);
            const bool do1 = (q_cnt > 1) && (t_blk <= hi1);
            const bool full1 = !block_has_tree && (t_blk + 15 <= hi1);
            esimd::simd_mask<16> inv1 = (iota16 + t_blk) > hi1;
            if (block_has_tree) {
                const esimd::simd<int, 16> kp = iota16 + t_blk;
                const esimd::simd_mask<16> is_draft = (kp >= start_pos);
                const esimd::simd<uint32_t, 16> rel = esimd::convert<uint32_t>(
                    esimd::max<int>(0, esimd::min<int>(15, kp - start_pos)));
                const esimd::simd_mask<16> anc_miss =
                    ((esimd::simd<uint32_t, 16>(static_cast<uint32_t>(anc1)) >> rel) & 1u) == 0u;
                inv1 |= (is_draft & anc_miss);
            }
#pragma unroll 4
            for (int kk = 0; kk < 16; ++kk) {
                const esimd::simd<int32_t, 32> ki =
                    esimd::slm_block_load<int32_t, 32>(kKBase + kv_bank + static_cast<uint32_t>(kk * 128));
                if (valid0) {
                    const esimd::simd<int32_t, 32> dp0 = esimd::dp4a<int32_t>(zero32, q0_i32, ki);
                    s0[kk] = static_cast<float>(esimd::reduce<int32_t>(dp0, std::plus<>{}));
                }
                if (do1) {
                    const esimd::simd<int32_t, 32> dp1 = esimd::dp4a<int32_t>(zero32, q1_i32, ki);
                    s1[kk] = static_cast<float>(esimd::reduce<int32_t>(dp1, std::plus<>{}));
                }
            }
            if (valid0) {
                s0 *= ksc * q0_sc;
                if (!full0) s0.merge(-1.0e30f, inv0);
                const float blk_max0 = esimd::hmax<float>(s0);
                const float nm0 = (l0 == 0.0f) ? blk_max0 : ((blk_max0 > m0) ? blk_max0 : m0);
                const float c0 = (l0 == 0.0f) ? 0.0f : esimd::exp2(m0 - nm0);
                esimd::simd<float, 16> e0 = esimd::exp2(esimd::max<float>(s0 - nm0, -126.0f));
                if (!full0) e0.merge(0.0f, inv0);
                l0 = l0 * c0 + esimd::reduce<float>(e0, std::plus<>{});
                m0 = nm0;
                acc0 *= c0;
                ev0 = e0 * vsc;
            }
            if (do1) {
                s1 *= ksc * q1_sc;
                if (!full1) s1.merge(-1.0e30f, inv1);
                const float blk_max1 = esimd::hmax<float>(s1);
                const float nm1 = (l1 == 0.0f) ? blk_max1 : ((blk_max1 > m1) ? blk_max1 : m1);
                const float c1 = (l1 == 0.0f) ? 0.0f : esimd::exp2(m1 - nm1);
                esimd::simd<float, 16> e1 = esimd::exp2(esimd::max<float>(s1 - nm1, -126.0f));
                if (!full1) e1.merge(0.0f, inv1);
                l1 = l1 * c1 + esimd::reduce<float>(e1, std::plus<>{});
                m1 = nm1;
                acc1 *= c1;
                ev1 = e1 * vsc;
            }
            if (valid0 || do1) {
#pragma unroll 4
                for (int kk = 0; kk < 16; ++kk) {
                    esimd::simd<uint32_t, 32> vw =
                        esimd::slm_block_load<uint32_t, 32>(kVBase + kv_bank + static_cast<uint32_t>(kk * 128));
                    esimd::simd<int8_t, 128> vq = vw.template bit_cast_view<int8_t>().read();
                    const esimd::simd<float, 32> vf0 = esimd::convert<float>(vq.template select<32, 1>(0).read());
                    const esimd::simd<float, 32> vf1 = esimd::convert<float>(vq.template select<32, 1>(32).read());
                    const esimd::simd<float, 32> vf2 = esimd::convert<float>(vq.template select<32, 1>(64).read());
                    const esimd::simd<float, 32> vf3 = esimd::convert<float>(vq.template select<32, 1>(96).read());
                    if (valid0) {
                        const float e = float(ev0[kk]);
                        acc0.template select<32, 1>(0)  += e * vf0;
                        acc0.template select<32, 1>(32) += e * vf1;
                        acc0.template select<32, 1>(64) += e * vf2;
                        acc0.template select<32, 1>(96) += e * vf3;
                    }
                    if (do1) {
                        const float e = float(ev1[kk]);
                        acc1.template select<32, 1>(0)  += e * vf0;
                        acc1.template select<32, 1>(32) += e * vf1;
                        acc1.template select<32, 1>(64) += e * vf2;
                        acc1.template select<32, 1>(96) += e * vf3;
                    }
                }
            }
        }
        parity ^= 1;
    }

    const size_t ml_idx0 = static_cast<size_t>(q_base) * ml_stride +
                           static_cast<size_t>(head) * kSplitK + split;
    partial_m[ml_idx0] = m0;
    partial_l[ml_idx0] = l0;
    if (l0 > 0.0f) {
        esimd::block_store<float, 64>(partial_o + ml_idx0 * kD, acc0.template select<64, 1>(0).read(), kA16);
        esimd::block_store<float, 64>(partial_o + ml_idx0 * kD + 64, acc0.template select<64, 1>(64).read(), kA16);
    }

    if constexpr (TwoRows) {
        if (q_cnt > 1) {
            const size_t ml_idx1 = static_cast<size_t>(q_base + 1) * ml_stride +
                                   static_cast<size_t>(head) * kSplitK + split;
            partial_m[ml_idx1] = m1;
            partial_l[ml_idx1] = l1;
            if (l1 > 0.0f) {
                esimd::block_store<float, 64>(partial_o + ml_idx1 * kD, acc1.template select<64, 1>(0).read(), kA16);
                esimd::block_store<float, 64>(partial_o + ml_idx1 * kD + 64, acc1.template select<64, 1>(64).read(), kA16);
            }
        }
    }
}

template <bool UseCtrl, bool TwoRows>
SYCL_ESIMD_FUNCTION inline void gi8_s1_esimd_dp4a_body(
    sycl::nd_item<1> it,
    const bf16* q_ptr,
    const int8_t* k_i8,
    const int8_t* v_i8,
    const float* k_scale,
    const float* v_scale,
    float* partial_o,
    float* partial_m,
    float* partial_l,
    const aurex::GraphControl* d_ctrl,
    int rows,
    int start_pos_val,
    int num_heads,
    int num_kv_heads,
    int cache_rows,
    float scale_log2e) {
    gi8_s1_esimd_dp4a_body_ids<UseCtrl, TwoRows>(
        static_cast<int>(it.get_local_linear_id()), static_cast<int>(it.get_group(0)),
        q_ptr, k_i8, v_i8, k_scale, v_scale, partial_o, partial_m, partial_l,
        d_ctrl, rows, start_pos_val, num_heads, num_kv_heads, cache_rows, scale_log2e);
}

struct GlobalInt8Stage2AdaptiveKernel {
    static constexpr int kSgsPerWg = 8;
    static constexpr int kWg = kSgsPerWg * 16;

    const float* partial_o;
    const float* partial_m;
    const float* partial_l;
    const bf16* gate_ptr;
    bf16* out_ptr;
    int total_qh;
    int num_splits;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> item) const {
        const auto sg = item.get_sub_group();
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int qh = static_cast<int>(item.get_group(0)) * kSgsPerWg + sg_id;
        if (qh >= total_qh) return;

        const size_t base_ml = static_cast<size_t>(qh) * kSplitK;
        const bool lane_ok = (lane < num_splits);
        const float m_s = lane_ok ? partial_m[base_ml + lane] : -1.0e30f;
        const float l_s = lane_ok ? partial_l[base_ml + lane] : 0.0f;
        const float g_max = sycl::reduce_over_group(
            sg, (l_s > 0.0f) ? m_s : -1.0e30f, sycl::maximum<float>{});
        const float alpha_s = (l_s > 0.0f) ? sycl::native::exp2(m_s - g_max) : 0.0f;
        const float g_l = sycl::reduce_over_group(sg, l_s * alpha_s, sycl::plus<float>{});
        const float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;

        const int d_base = lane * 8;
        float acc[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) acc[e] = 0.0f;
        for (int s = 0; s < num_splits; ++s) {
            const float ws = sycl::group_broadcast(sg, alpha_s, s);
            if (ws > 0.0f) {
                const auto ov = *reinterpret_cast<const sycl::vec<float, 8>*>(
                    partial_o + (base_ml + s) * kD + d_base);
#pragma unroll
                for (int e = 0; e < 8; ++e) acc[e] = sycl::fma(ov[e], ws, acc[e]);
            }
        }

        const size_t out_off = static_cast<size_t>(qh) * kD + d_base;
        sycl::vec<bf16, 8> out_v;
        if (gate_ptr) {
            const auto gv = *reinterpret_cast<const sycl::vec<bf16, 8>*>(gate_ptr + out_off);
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float g = static_cast<float>(gv[e]);
                const float sig = 1.0f / (1.0f + sycl::native::exp(-g));
                out_v[e] = bf16((acc[e] * inv_l) * sig);
            }
        } else {
#pragma unroll
            for (int e = 0; e < 8; ++e) out_v[e] = bf16(acc[e] * inv_l);
        }
        *reinterpret_cast<sycl::vec<bf16, 8>*>(out_ptr + out_off) = out_v;
    }
};

struct GlobalInt8Stage1EsimdDp4aBatchKernel {
    const bf16* q_all;
    float* partial_o_all;
    float* partial_m_all;
    float* partial_l_all;
    MuseVerifyBatchInt8Slots slots;
    int num_heads;
    int num_kv_heads;
    float scale_log2e;
    int num_splits;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>};
    }
    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        const int s = static_cast<int>(it.get_group(0));
        const int gid = static_cast<int>(it.get_group(1));
        const int tid = static_cast<int>(it.get_local_id(1));
        const int rows = slots.rows[s];
        const int tmp = gid / num_splits;
        const int q_chunk = tmp / num_kv_heads;
        if (q_chunk * 2 >= rows) return;
        const int q_row_off = slots.q_row_off[s];
        const size_t ml_stride = static_cast<size_t>(num_heads) * kSplitK;
        const int q_base = q_chunk * 2;
        const uint16_t anc0 = slots.use_tree ? slots.tree_anc_mask[s][q_base] : 0u;
        const uint16_t anc1 = (slots.use_tree && (q_base + 1 < rows)) ? slots.tree_anc_mask[s][q_base + 1] : 0u;
        gi8_s1_esimd_dp4a_body_ids<false, true>(
            tid, gid,
            q_all + static_cast<size_t>(q_row_off) * num_heads * kD,
            slots.k_i8[s], slots.v_i8[s], slots.k_scale[s], slots.v_scale[s],
            partial_o_all + static_cast<size_t>(q_row_off) * ml_stride * kD,
            partial_m_all + static_cast<size_t>(q_row_off) * ml_stride,
            partial_l_all + static_cast<size_t>(q_row_off) * ml_stride,
            nullptr, rows, slots.start_pos[s], num_heads, num_kv_heads, slots.cache_rows[s], scale_log2e,
            slots.use_tree, anc0, anc1, num_splits);
    }
};

struct MusePrepareQkvBatchGlobalInt8D128Kernel {
    const bf16* qkv_all;
    bf16* q_out_all;
    const bf16* q_norm;
    const bf16* k_norm;
    MuseVerifyBatchInt8Slots slots;
    float eps;
    int num_heads_q;
    int num_kv_heads;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<2> item) const {
        using vec4 = sycl::vec<bf16, 4>;
        using vec8 = sycl::vec<bf16, 8>;
        constexpr int kHalf = 64;
        const int s = static_cast<int>(item.get_group(0));
        const int gid = static_cast<int>(item.get_group(1));
        const int per_row = num_heads_q + num_kv_heads;
        const int row = gid / per_row;
        if (row >= slots.rows[s]) return;
        const int local_g = gid - row * per_row;
        const bool is_kv = (local_g >= num_heads_q);
        const int head = is_kv ? (local_g - num_heads_q) : local_g;
        const int lid = static_cast<int>(item.get_local_id(1));
        const auto sg = item.get_sub_group();

        const int q_dim = num_heads_q * kD;
        const int kv_dim = num_kv_heads * kD;
        const int qkv_stride = q_dim + 2 * kv_dim;
        const int global_row = slots.q_row_off[s] + row;
        const bf16* row_qkv = qkv_all + static_cast<size_t>(global_row) * qkv_stride;

        if (!is_kv) {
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
            const float inv = sycl::rsqrt(sycl::reduce_over_group(sg, sum_sq, sycl::plus<float>()) * (1.0f / static_cast<float>(kD)) + eps);
            const vec4 qn0 = reinterpret_cast<const vec4*>(q_norm)[lid];
            const vec4 qn1 = reinterpret_cast<const vec4*>(q_norm + kHalf)[lid];
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                q0[kk] = bf16(static_cast<float>(q0[kk]) * inv * static_cast<float>(qn0[kk]));
                q1[kk] = bf16(static_cast<float>(q1[kk]) * inv * static_cast<float>(qn1[kk]));
            }
            reinterpret_cast<vec4*>(q_dst)[lid] = q0;
            reinterpret_cast<vec4*>(q_dst + kHalf)[lid] = q1;
            return;
        }

        // K: RMSNorm (NoPE) -> symmetric INT8 quant -> store; V: INT8 quant -> store.
        const bf16* k_src = row_qkv + q_dim + head * kD;
        const bf16* v_src = row_qkv + q_dim + kv_dim + head * kD;
        const vec8 kv = reinterpret_cast<const vec8*>(k_src)[lid];
        const vec8 kn = reinterpret_cast<const vec8*>(k_norm)[lid];
        const vec8 vv = reinterpret_cast<const vec8*>(v_src)[lid];
        float kf[8], vf[8];
        float sum_sq = 0.0f, vamax = 0.0f;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const float x = static_cast<float>(kv[e]);
            kf[e] = x;
            sum_sq = sycl::fma(x, x, sum_sq);
            const float vx = static_cast<float>(vv[e]);
            vf[e] = vx;
            vamax = sycl::fmax(vamax, sycl::fabs(vx));
        }
        const float k_inv = sycl::rsqrt(sycl::reduce_over_group(sg, sum_sq, sycl::plus<float>()) * (1.0f / static_cast<float>(kD)) + eps);
        float kamax = 0.0f;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const float knorm = static_cast<float>(bf16(kf[e] * k_inv * static_cast<float>(kn[e])));
            kf[e] = knorm;
            kamax = sycl::fmax(kamax, sycl::fabs(knorm));
        }
        kamax = sycl::reduce_over_group(sg, kamax, sycl::maximum<float>{});
        vamax = sycl::reduce_over_group(sg, vamax, sycl::maximum<float>{});
        const float ks = (kamax > 0.0f) ? (kamax * (1.0f / 127.0f)) : 1.0f;
        const float vs = (vamax > 0.0f) ? (vamax * (1.0f / 127.0f)) : 1.0f;
        const float kq_inv = 1.0f / ks;
        const float vq_inv = 1.0f / vs;
        sycl::vec<int8_t, 8> kq, vq;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            int ki = static_cast<int>(sycl::rint(kf[e] * kq_inv));
            int vi = static_cast<int>(sycl::rint(vf[e] * vq_inv));
            if (ki > 127) ki = 127; else if (ki < -127) ki = -127;
            if (vi > 127) vi = 127; else if (vi < -127) vi = -127;
            kq[e] = static_cast<int8_t>(ki);
            vq[e] = static_cast<int8_t>(vi);
        }
        const int abs_pos = slots.start_pos[s] + row;
        const size_t sc_off = static_cast<size_t>(head) * static_cast<size_t>(slots.cache_rows[s]) +
                              static_cast<size_t>(abs_pos);
        const size_t dst_off = sc_off * kD + lid * 8;
        *reinterpret_cast<sycl::vec<int8_t, 8>*>(slots.k_i8[s] + dst_off) = kq;
        *reinterpret_cast<sycl::vec<int8_t, 8>*>(slots.v_i8[s] + dst_off) = vq;
        if (lid == 0) {
            slots.k_scale[s][sc_off] = ks;
            slots.v_scale[s][sc_off] = vs;
        }
    }
};

template <bool TwoRows>
struct GlobalInt8Stage1EsimdDp4aKernel {
    const bf16* q_ptr;
    const int8_t* k_i8;
    const int8_t* v_i8;
    const float* k_scale;
    const float* v_scale;
    float* partial_o;
    float* partial_m;
    float* partial_l;
    int rows;
    int start_pos_val;
    int num_heads;
    int num_kv_heads;
    int cache_rows;
    float scale_log2e;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        gi8_s1_esimd_dp4a_body<false, TwoRows>(
            it, q_ptr, k_i8, v_i8, k_scale, v_scale, partial_o, partial_m, partial_l,
            nullptr, rows, start_pos_val, num_heads, num_kv_heads, cache_rows, scale_log2e);
    }
};

struct GlobalInt8Stage1EsimdDp4a1RCtrlKernel {
    const bf16* q_ptr;
    const int8_t* k_i8;
    const int8_t* v_i8;
    const float* k_scale;
    const float* v_scale;
    float* partial_o;
    float* partial_m;
    float* partial_l;
    const aurex::GraphControl* d_ctrl;
    int num_heads;
    int num_kv_heads;
    int cache_rows;
    float scale_log2e;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        gi8_s1_esimd_dp4a_body<true, false>(
            it, q_ptr, k_i8, v_i8, k_scale, v_scale, partial_o, partial_m, partial_l,
            d_ctrl, 1, 0, num_heads, num_kv_heads, cache_rows, scale_log2e);
    }
};

struct GlobalInt8Stage1EsimdDp4a2RCtrlKernel {
    const bf16* q_ptr;
    const int8_t* k_i8;
    const int8_t* v_i8;
    const float* k_scale;
    const float* v_scale;
    float* partial_o;
    float* partial_m;
    float* partial_l;
    const aurex::GraphControl* d_ctrl;
    const MuseTreeVerifyCtrl* d_tree;
    int rows;
    int num_heads;
    int num_kv_heads;
    int cache_rows;
    float scale_log2e;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const int gid = static_cast<int>(it.get_group(0));
        const int tid = static_cast<int>(it.get_local_linear_id());
        const int tmp = gid / kSplitK;
        const int q_chunk = tmp / num_kv_heads;
        const int q_base = q_chunk * 2;
        const bool tree_on = (d_tree != nullptr && d_tree->active != 0u);
        const uint16_t anc0 = tree_on ? d_tree->anc_mask[q_base] : 0u;
        const uint16_t anc1 = (tree_on && (q_base + 1 < rows)) ? d_tree->anc_mask[q_base + 1] : 0u;
        gi8_s1_esimd_dp4a_body_ids<true, true>(
            tid, gid, q_ptr, k_i8, v_i8, k_scale, v_scale, partial_o, partial_m, partial_l,
            d_ctrl, rows, 0, num_heads, num_kv_heads, cache_rows, scale_log2e,
            tree_on, anc0, anc1);
    }
};

// Batched decode prepare QKV + symmetric per-token per-KV-head INT8 global KV store (NoPE).
// Grid: (num_heads_q + num_kv_heads, batch_size), WG=16.
struct DecodePrepQkvGlobalInt8BatchCtrlKernel {
    bf16* qkv;
    int qkv_stride;
    const bf16* q_norm;
    const bf16* k_norm;
    int8_t* const* k_ptrs;
    int8_t* const* v_ptrs;
    float* const* ks_ptrs;
    float* const* vs_ptrs;
    const aurex::GraphControl* d_ctrl;
    int num_heads_q;
    int num_kv_heads;
    int cache_rows;
    float eps;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> item) const {
        const auto sg = item.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int gid = static_cast<int>(item.get_group(0));
        const int per_row = num_heads_q + num_kv_heads;
        const int r = gid / per_row;
        const int h_idx = gid - r * per_row;
        const int d_base = lane * 8;
        bf16* qkv_r = qkv + static_cast<size_t>(r) * static_cast<size_t>(qkv_stride);

        if (h_idx < num_heads_q) {
            bf16* qh = qkv_r + static_cast<size_t>(h_idx) * kD + d_base;
            const auto qv = *reinterpret_cast<const sycl::vec<bf16, 8>*>(qh);
            const auto wv = *reinterpret_cast<const sycl::vec<bf16, 8>*>(q_norm + d_base);
            float qf[8];
            float sum_sq = 0.0f;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                qf[e] = static_cast<float>(qv[e]);
                sum_sq = sycl::fma(qf[e], qf[e], sum_sq);
            }
            sum_sq = sycl::reduce_over_group(sg, sum_sq, sycl::plus<float>{});
            const float inv = sycl::rsqrt(sum_sq * (1.0f / 128.0f) + eps);
            sycl::vec<bf16, 8> out;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                out[e] = bf16((qf[e] * inv) * static_cast<float>(wv[e]));
            }
            *reinterpret_cast<sycl::vec<bf16, 8>*>(qh) = out;
        } else {
            const int kv_h = h_idx - num_heads_q;
            const int step = d_ctrl[r].step;
            const int q_dim = num_heads_q * kD;
            const int kv_dim = num_kv_heads * kD;
            const auto kv = *reinterpret_cast<const sycl::vec<bf16, 8>*>(
                qkv_r + q_dim + static_cast<size_t>(kv_h) * kD + d_base);
            const auto vv = *reinterpret_cast<const sycl::vec<bf16, 8>*>(
                qkv_r + q_dim + kv_dim + static_cast<size_t>(kv_h) * kD + d_base);
            const auto wk = *reinterpret_cast<const sycl::vec<bf16, 8>*>(k_norm + d_base);
            float kf[8], vf[8];
            float sum_sq = 0.0f, vamax = 0.0f;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                kf[e] = static_cast<float>(kv[e]);
                vf[e] = static_cast<float>(vv[e]);
                sum_sq = sycl::fma(kf[e], kf[e], sum_sq);
                vamax = sycl::fmax(vamax, sycl::fabs(vf[e]));
            }
            sum_sq = sycl::reduce_over_group(sg, sum_sq, sycl::plus<float>{});
            const float inv = sycl::rsqrt(sum_sq * (1.0f / 128.0f) + eps);
            float kamax = 0.0f;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                kf[e] = (kf[e] * inv) * static_cast<float>(wk[e]);
                kamax = sycl::fmax(kamax, sycl::fabs(kf[e]));
            }
            kamax = sycl::reduce_over_group(sg, kamax, sycl::maximum<float>{});
            vamax = sycl::reduce_over_group(sg, vamax, sycl::maximum<float>{});
            const float ks = (kamax > 0.0f) ? (kamax * (1.0f / 127.0f)) : 1.0f;
            const float vs = (vamax > 0.0f) ? (vamax * (1.0f / 127.0f)) : 1.0f;
            const float kinv = 1.0f / ks;
            const float vinv = 1.0f / vs;

            const size_t sc_off = static_cast<size_t>(kv_h) * static_cast<size_t>(cache_rows) +
                                  static_cast<size_t>(step);
            const size_t dst_off = sc_off * kD + d_base;
            sycl::vec<int8_t, 8> kq, vq;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                kq[e] = quant_sym_i8(kf[e], kinv);
                vq[e] = quant_sym_i8(vf[e], vinv);
            }
            int8_t* k_i8 = k_ptrs[r];
            int8_t* v_i8 = v_ptrs[r];
            *reinterpret_cast<sycl::vec<int8_t, 8>*>(k_i8 + dst_off) = kq;
            *reinterpret_cast<sycl::vec<int8_t, 8>*>(v_i8 + dst_off) = vq;
            if (lane == 0) {
                ks_ptrs[r][sc_off] = ks;
                vs_ptrs[r][sc_off] = vs;
            }
        }
    }
};

// Batched ESIMD dp4a 1-thread-per-Q-head GQA-16 Split-K decode attention over INT8 global KV.
// Grid: (num_kv_heads * kSplitK, batch_size), WG=16.
// Writes contiguous partials matching GlobalInt8Stage2Kernel with total_qh = batch_size * num_heads.
struct GlobalInt8BatchStage1EsimdDp4aCtrlKernel {
    const bf16* qkv;
    int qkv_stride;
    int8_t* const* k_ptrs;
    int8_t* const* v_ptrs;
    float* const* ks_ptrs;
    float* const* vs_ptrs;
    float* partial_o;
    float* partial_m;
    float* partial_l;
    const aurex::GraphControl* d_ctrl;
    int num_heads;
    int num_kv_heads;
    int cache_rows;
    float scale_log2e;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>};
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr uint32_t kKvBankStride = 4096u;
        constexpr uint32_t kKBase = 0u;
        constexpr uint32_t kVBase = 2048u;
        constexpr uint32_t kScBankStride = 128u;
        constexpr uint32_t kKScBase = 8192u;
        constexpr uint32_t kVScBase = 8256u;
        constexpr uint32_t kSlmBytes = 8448u;
        esimd::slm_init<kSlmBytes>();

        const int tid = static_cast<int>(it.get_local_linear_id()); // 0..15 (Q head in KV group)
        const int g = static_cast<int>(it.get_group(0));
        const int g_per_row = num_kv_heads * kSplitK;
        const int r = g / g_per_row;
        const int gid = g - r * g_per_row;
        const int split = gid % kSplitK;
        const int kv_h = gid / kSplitK;
        const int head = kv_h * 16 + tid;
        const int start_pos = d_ctrl[r].step;
        const int total_keys = start_pos + 1;
        const size_t ml_stride = static_cast<size_t>(num_heads) * kSplitK;

        const size_t q0_off = static_cast<size_t>(r) * static_cast<size_t>(qkv_stride) +
                              static_cast<size_t>(head) * kD;
        esimd::simd<float, 64> q0f0 = esimd::convert<float>(esimd::block_load<bf16, 64>(qkv + q0_off, kA16));
        esimd::simd<float, 64> q0f1 = esimd::convert<float>(esimd::block_load<bf16, 64>(qkv + q0_off + 64, kA16));
        const float am0a = esimd::hmax<float>(esimd::abs<float>(q0f0));
        const float am0b = esimd::hmax<float>(esimd::abs<float>(q0f1));
        const float amax0 = (am0a > am0b) ? am0a : am0b;
        const float q0_sc = ((amax0 > 0.0f) ? (amax0 * (1.0f / 127.0f)) : 1.0f) * scale_log2e;
        const float q0_inv = (amax0 > 0.0f) ? (127.0f / amax0) : 0.0f;
        esimd::simd<int8_t, 128> q0_i8;
        q0_i8.template select<64, 1>(0) = esimd::convert<int8_t>(
            esimd::max<float>(-127.0f, esimd::min<float>(127.0f, esimd::rnde<float>(q0f0 * q0_inv))));
        q0_i8.template select<64, 1>(64) = esimd::convert<int8_t>(
            esimd::max<float>(-127.0f, esimd::min<float>(127.0f, esimd::rnde<float>(q0f1 * q0_inv))));
        esimd::simd<int32_t, 32> q0_i32 = q0_i8.template bit_cast_view<int32_t>().read();

        const size_t kv_sc_base = static_cast<size_t>(kv_h) * static_cast<size_t>(cache_rows);
        const int8_t* k_head = k_ptrs[r] + kv_sc_base * kD;
        const int8_t* v_head = v_ptrs[r] + kv_sc_base * kD;
        const float* ks_head = ks_ptrs[r] + kv_sc_base;
        const float* vs_head = vs_ptrs[r] + kv_sc_base;

        esimd::simd<float, 128> acc0(0.0f);
        float m0 = -1.0e30f, l0 = 0.0f;
        const esimd::simd<int32_t, 32> zero32(0);
        const esimd::simd<int, 16> iota16(0, 1);
        int parity = 0;

        for (int t_blk = split * 16; t_blk < total_keys; t_blk += kSplitK * 16) {
            const uint32_t kv_bank = static_cast<uint32_t>(parity) * kKvBankStride;
            const uint32_t sc_bank = static_cast<uint32_t>(parity) * kScBankStride;

            const int t_lane = t_blk + tid;
            const bool lane_valid = (t_lane < total_keys);
            const int slot = lane_valid ? t_lane : 0;
            const esimd::simd<uint32_t, 32> kw = esimd::block_load<uint32_t, 32>(
                reinterpret_cast<const uint32_t*>(k_head + static_cast<size_t>(slot) * kD), kA16);
            const esimd::simd<uint32_t, 32> vw = esimd::block_load<uint32_t, 32>(
                reinterpret_cast<const uint32_t*>(v_head + static_cast<size_t>(slot) * kD), kA16);
            esimd::slm_block_store<uint32_t, 32>(kKBase + kv_bank + static_cast<uint32_t>(tid * 128), kw);
            esimd::slm_block_store<uint32_t, 32>(kVBase + kv_bank + static_cast<uint32_t>(tid * 128), vw);
            const float ks_l = lane_valid ? ks_head[slot] : 0.0f;
            const float vs_l = lane_valid ? vs_head[slot] : 0.0f;
            esimd::slm_scalar_store<float>(kKScBase + sc_bank + static_cast<uint32_t>(tid * 4), ks_l);
            esimd::slm_scalar_store<float>(kVScBase + sc_bank + static_cast<uint32_t>(tid * 4), vs_l);
            esimd::barrier();

            const esimd::simd<float, 16> ksc = esimd::slm_block_load<float, 16>(kKScBase + sc_bank);
            const esimd::simd<float, 16> vsc = esimd::slm_block_load<float, 16>(kVScBase + sc_bank);
            const bool full0 = (t_blk + 15 <= start_pos);
            const esimd::simd_mask<16> inv0 = (iota16 + t_blk) > start_pos;

            esimd::simd<float, 16> s0;
#pragma unroll 4
            for (int kk = 0; kk < 16; ++kk) {
                const esimd::simd<int32_t, 32> ki =
                    esimd::slm_block_load<int32_t, 32>(kKBase + kv_bank + static_cast<uint32_t>(kk * 128));
                const esimd::simd<int32_t, 32> dp = esimd::dp4a<int32_t>(zero32, q0_i32, ki);
                s0[kk] = static_cast<float>(esimd::reduce<int32_t>(dp, std::plus<>{}));
            }
            s0 *= ksc * q0_sc;
            if (!full0) s0.merge(-1.0e30f, inv0);
            const float blk_max = esimd::hmax<float>(s0);
            const float nm0 = (l0 == 0.0f) ? blk_max : ((blk_max > m0) ? blk_max : m0);
            const float c0 = (l0 == 0.0f) ? 0.0f : esimd::exp2(m0 - nm0);
            esimd::simd<float, 16> e0 = esimd::exp2(esimd::max<float>(s0 - nm0, -126.0f));
            if (!full0) e0.merge(0.0f, inv0);
            l0 = l0 * c0 + esimd::reduce<float>(e0, std::plus<>{});
            m0 = nm0;
            acc0 *= c0;
            const esimd::simd<float, 16> ev0 = e0 * vsc;
#pragma unroll 4
            for (int kk = 0; kk < 16; ++kk) {
                const float ev = float(ev0[kk]);
                esimd::simd<uint32_t, 32> vw_s =
                    esimd::slm_block_load<uint32_t, 32>(kVBase + kv_bank + static_cast<uint32_t>(kk * 128));
                esimd::simd<int8_t, 128> vq = vw_s.template bit_cast_view<int8_t>().read();
                acc0.template select<32, 1>(0)  += ev * esimd::convert<float>(vq.template select<32, 1>(0).read());
                acc0.template select<32, 1>(32) += ev * esimd::convert<float>(vq.template select<32, 1>(32).read());
                acc0.template select<32, 1>(64) += ev * esimd::convert<float>(vq.template select<32, 1>(64).read());
                acc0.template select<32, 1>(96) += ev * esimd::convert<float>(vq.template select<32, 1>(96).read());
            }
            parity ^= 1;
        }

        const size_t ml_idx0 = static_cast<size_t>(r) * ml_stride +
                               static_cast<size_t>(head) * kSplitK + split;
        partial_m[ml_idx0] = m0;
        partial_l[ml_idx0] = l0;
        if (l0 > 0.0f) {
            esimd::block_store<float, 64>(partial_o + ml_idx0 * kD, acc0.template select<64, 1>(0).read(), kA16);
            esimd::block_store<float, 64>(partial_o + ml_idx0 * kD + 64, acc0.template select<64, 1>(64).read(), kA16);
        }
    }
};

} // namespace

bool muse_global_kv_int8_enabled() noexcept {
    // Keep Stage 4b (INT8 global KV) paired with Stage 6 (INT8-XMX prefill DPAS).
    static const bool s_en = aila::env::read_flag("AILA_MUSE_GLOBAL_KV_INT8", true) &&
                             aila::env::read_flag("AILA_MUSE_GLOBAL_KV_INT8_DPAS", true);
    return s_en;
}

void store_global_kv_int8_d128(
    sycl::queue& q,
    const bf16* k_bf16, const bf16* v_bf16,
    int8_t* k_i8, int8_t* v_i8,
    float* k_scale, float* v_scale,
    int rows, int start_pos, int num_kv_heads, int cache_rows) {
    if (rows <= 0 || num_kv_heads <= 0) return;
    const size_t wgs = static_cast<size_t>(rows) * static_cast<size_t>(num_kv_heads);
    q.parallel_for(
        sycl::nd_range<1>(sycl::range<1>(wgs * 16u), sycl::range<1>(16u)),
        StoreGlobalKvInt8Kernel{k_bf16, v_bf16, k_i8, v_i8, k_scale, v_scale,
                                start_pos, num_kv_heads, cache_rows});
}

bool prepare_qkv_batch_global_int8_d128(
    sycl::queue& q,
    const bf16* qkv_all, bf16* q_out_all,
    const bf16* q_norm, const bf16* k_norm,
    const MuseVerifyBatchInt8Slots& slots,
    int c, int max_rows, int num_heads_q, int num_kv_heads,
    float eps) {
    if (!qkv_all || !q_out_all || !q_norm || !k_norm) return false;
    if (c < 1 || c > MuseVerifyBatchInt8Slots::kMaxSlots || max_rows < 1 ||
        num_heads_q <= 0 || num_kv_heads <= 0) {
        return false;
    }
    std::uintptr_t align_mask = reinterpret_cast<std::uintptr_t>(qkv_all) |
                                reinterpret_cast<std::uintptr_t>(q_out_all) |
                                reinterpret_cast<std::uintptr_t>(q_norm) |
                                reinterpret_cast<std::uintptr_t>(k_norm);
    for (int s = 0; s < c; ++s) {
        if (!slots.k_i8[s] || !slots.v_i8[s] || !slots.k_scale[s] || !slots.v_scale[s] ||
            slots.start_pos[s] < 0 || slots.start_pos[s] + slots.rows[s] > slots.cache_rows[s]) {
            return false;
        }
        align_mask |= reinterpret_cast<std::uintptr_t>(slots.k_i8[s]) |
                      reinterpret_cast<std::uintptr_t>(slots.v_i8[s]);
    }
    if ((align_mask & 15u) != 0) return false;
    const size_t wgs = static_cast<size_t>(max_rows) * static_cast<size_t>(num_heads_q + num_kv_heads);
    q.parallel_for(
        sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(c), wgs * 16u),
                          sycl::range<2>(1, 16u)),
        MusePrepareQkvBatchGlobalInt8D128Kernel{
            qkv_all, q_out_all, q_norm, k_norm, slots, eps, num_heads_q, num_kv_heads});
    return true;
}

bool attention_verify_global_int8_batch_d128(
    sycl::queue& q,
    const bf16* q_all,
    const bf16* gate_all,
    bf16* out_all,
    float* partials,
    int total_rows,
    int max_rows,
    const MuseVerifyBatchInt8Slots& slots,
    int c,
    int num_heads,
    int num_kv_heads) {
    if (!q_all || !out_all || !partials) return false;
    if (c < 1 || c > MuseVerifyBatchInt8Slots::kMaxSlots || total_rows < 1 ||
        max_rows < 2 || max_rows > 16 || num_kv_heads <= 0 || num_heads != num_kv_heads * 16) {
        return false;
    }
    std::uintptr_t align_mask = reinterpret_cast<std::uintptr_t>(q_all) |
                                reinterpret_cast<std::uintptr_t>(partials);
    for (int s = 0; s < c; ++s) {
        if (!slots.k_i8[s] || !slots.v_i8[s] || !slots.k_scale[s] || !slots.v_scale[s] ||
            slots.rows[s] < 1 || slots.rows[s] > max_rows ||
            slots.start_pos[s] < 0 || slots.start_pos[s] + slots.rows[s] > slots.cache_rows[s]) {
            return false;
        }
        align_mask |= reinterpret_cast<std::uintptr_t>(slots.k_i8[s]) |
                      reinterpret_cast<std::uintptr_t>(slots.v_i8[s]);
    }
    if ((align_mask & 15u) != 0) return false;
    static const bool s_dec_dp4a = aila::env::read_flag("AILA_MUSE_GI8_DECODE_DP4A", true);
    if (!s_dec_dp4a) return false;

    const size_t total_qh = static_cast<size_t>(total_rows) * static_cast<size_t>(num_heads);
    const size_t po_elems = total_qh * kSplitK * kD;
    const size_t pm_elems = total_qh * kSplitK;
    float* partial_o = partials;
    float* partial_m = partials + po_elems;
    float* partial_l = partial_m + pm_elems;
    const float scale_log2e = (1.0f / std::sqrt(128.0f)) * kLog2e;

    int max_keys = 0;
    for (int s = 0; s < c; ++s) {
        const int keys_s = slots.start_pos[s] + slots.rows[s];
        if (keys_s > max_keys) max_keys = keys_s;
    }
    const int num_splits = std::clamp((max_keys + 15) / 16, 1, kSplitK);

    const int q_chunks = (max_rows + 1) / 2;
    const size_t wgs1 = static_cast<size_t>(q_chunks) * static_cast<size_t>(num_kv_heads) *
                        static_cast<size_t>(num_splits);
    q.parallel_for(
        sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(c), wgs1 * 16u),
                          sycl::range<2>(1, 16u)),
        GlobalInt8Stage1EsimdDp4aBatchKernel{
            q_all, partial_o, partial_m, partial_l, slots, num_heads, num_kv_heads, scale_log2e,
            num_splits});

    const size_t wgs2 = (total_qh + GlobalInt8Stage2Kernel::kSgsPerWg - 1) /
                        GlobalInt8Stage2Kernel::kSgsPerWg;
    if (num_splits == kSplitK) {
        q.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(wgs2 * GlobalInt8Stage2Kernel::kWg),
                              sycl::range<1>(GlobalInt8Stage2Kernel::kWg)),
            GlobalInt8Stage2Kernel{partial_o, partial_m, partial_l, gate_all, out_all,
                                   static_cast<int>(total_qh)});
    } else {
        q.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(wgs2 * GlobalInt8Stage2AdaptiveKernel::kWg),
                              sycl::range<1>(GlobalInt8Stage2AdaptiveKernel::kWg)),
            GlobalInt8Stage2AdaptiveKernel{partial_o, partial_m, partial_l, gate_all, out_all,
                                           static_cast<int>(total_qh), num_splits});
    }
    return true;
}

bool compact_kv_tree_int8(sycl::queue& q, const MuseTreeCompactInt8Desc& desc) {
    if (desc.num_layers <= 0 || desc.num_layers > MuseTreeCompactInt8Desc::kMaxLayers ||
        desc.num_kv_heads <= 0 || desc.head_dim != 128 || desc.commit_len <= 1 ||
        desc.commit_len > MuseTreeCompactInt8Desc::kMaxPath) {
        return false;
    }
    bool need_any = false;
    for (int d = 1; d < desc.commit_len; ++d) {
        if (desc.path[d] < d || desc.path[d] >= MuseTreeCompactInt8Desc::kMaxPath) return false;
        if (desc.path[d] != d) need_any = true;
    }
    if (!need_any) return true;

    constexpr int kVec = 16; // 16 int8_t per uint4
    const int d_vecs = desc.head_dim / kVec; // 8
    const size_t total = static_cast<size_t>(desc.num_layers) *
                         static_cast<size_t>(desc.num_kv_heads) *
                         static_cast<size_t>(d_vecs);
    q.submit([&](sycl::handler& cgh) {
        cgh.parallel_for(sycl::range<1>(total), [=](sycl::id<1> idx) {
            using vec16 = sycl::vec<int8_t, 16>;
            const int i = static_cast<int>(idx[0]);
            const int dv = i % d_vecs;
            const int lh = i / d_vecs;
            const int kv_h = lh % desc.num_kv_heads;
            const int lay = lh / desc.num_kv_heads;
            const int crows = desc.cache_rows[lay];
            const size_t sc_base = static_cast<size_t>(kv_h) * static_cast<size_t>(crows);
            vec16* k16 = reinterpret_cast<vec16*>(desc.k_i8[lay]) + sc_base * 8u;
            vec16* v16 = reinterpret_cast<vec16*>(desc.v_i8[lay]) + sc_base * 8u;
            float* ks = desc.k_scale[lay] + sc_base;
            float* vs = desc.v_scale[lay] + sc_base;
            // Sequential ascending d -> zero RAW hazard.
            for (int d = 1; d < desc.commit_len; ++d) {
                const int src_rel = static_cast<int>(desc.path[d]);
                if (src_rel == d) continue;
                const size_t src_r = static_cast<size_t>(desc.start_pos + src_rel);
                const size_t dst_r = static_cast<size_t>(desc.start_pos + d);
                k16[dst_r * 8u + dv] = k16[src_r * 8u + dv];
                v16[dst_r * 8u + dv] = v16[src_r * 8u + dv];
                if (dv == 0) {
                    ks[dst_r] = ks[src_r];
                    vs[dst_r] = vs[src_r];
                }
            }
        });
    });
    return true;
}

bool attention_verify_global_int8_d128(
    sycl::queue& q,
    const bf16* q_ptr,
    const int8_t* k_i8, const int8_t* v_i8,
    const float* k_scale, const float* v_scale,
    const bf16* gate_ptr, bf16* out_ptr, float* partials,
    int rows, int start_pos, int num_heads, int num_kv_heads, int cache_rows) {
    if (!q_ptr || !k_i8 || !v_i8 || !k_scale || !v_scale || !out_ptr || !partials) return false;
    if (rows < 1 || rows > 16 || num_kv_heads <= 0 || num_heads != num_kv_heads * 16) return false;
    if (start_pos < 0 || start_pos + rows > cache_rows) return false;

    const size_t total_qh = static_cast<size_t>(rows) * static_cast<size_t>(num_heads);
    const size_t po_elems = total_qh * kSplitK * kD;
    const size_t pm_elems = total_qh * kSplitK;
    float* partial_o = partials;
    float* partial_m = partials + po_elems;
    float* partial_l = partial_m + pm_elems;
    const float scale_log2e = (1.0f / std::sqrt(128.0f)) * kLog2e;

    const int q_chunks = (rows + 1) / 2;
    const size_t wgs1 = static_cast<size_t>(q_chunks) * static_cast<size_t>(num_kv_heads) * kSplitK;
    static const bool s_dec_dp4a = aila::env::read_flag("AILA_MUSE_GI8_DECODE_DP4A", true);
    const bool aligned16 = ((reinterpret_cast<std::uintptr_t>(q_ptr) |
                             reinterpret_cast<std::uintptr_t>(k_i8) |
                             reinterpret_cast<std::uintptr_t>(v_i8) |
                             reinterpret_cast<std::uintptr_t>(partials)) & 15u) == 0;
    if (s_dec_dp4a && aligned16) {
        if (rows == 1) {
            q.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(wgs1 * 16u), sycl::range<1>(16u)),
                GlobalInt8Stage1EsimdDp4aKernel<false>{q_ptr, k_i8, v_i8, k_scale, v_scale,
                                                       partial_o, partial_m, partial_l,
                                                       rows, start_pos, num_heads, num_kv_heads,
                                                       cache_rows, scale_log2e});
        } else {
            q.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(wgs1 * 16u), sycl::range<1>(16u)),
                GlobalInt8Stage1EsimdDp4aKernel<true>{q_ptr, k_i8, v_i8, k_scale, v_scale,
                                                      partial_o, partial_m, partial_l,
                                                      rows, start_pos, num_heads, num_kv_heads,
                                                      cache_rows, scale_log2e});
        }
    } else {
        q.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(wgs1 * 256u), sycl::range<1>(256u)),
            GlobalInt8Stage1Kernel<false>{q_ptr, k_i8, v_i8, k_scale, v_scale,
                                          partial_o, partial_m, partial_l, nullptr,
                                          rows, start_pos, num_heads, num_kv_heads,
                                          cache_rows, scale_log2e});
    }
    const size_t wgs2 = (total_qh + GlobalInt8Stage2Kernel::kSgsPerWg - 1) /
                        GlobalInt8Stage2Kernel::kSgsPerWg;
    q.parallel_for(
        sycl::nd_range<1>(sycl::range<1>(wgs2 * GlobalInt8Stage2Kernel::kWg),
                          sycl::range<1>(GlobalInt8Stage2Kernel::kWg)),
        GlobalInt8Stage2Kernel{partial_o, partial_m, partial_l, gate_ptr, out_ptr,
                               static_cast<int>(total_qh)});
    return true;
}

bool attention_decode_global_int8_d128(
    sycl::queue& q,
    const bf16* q_ptr,
    const int8_t* k_i8, const int8_t* v_i8,
    const float* k_scale, const float* v_scale,
    const bf16* gate_ptr, bf16* out_ptr, float* partials,
    int start_pos, int num_heads, int num_kv_heads, int cache_rows) {
    return attention_verify_global_int8_d128(
        q, q_ptr, k_i8, v_i8, k_scale, v_scale, gate_ptr, out_ptr, partials,
        1, start_pos, num_heads, num_kv_heads, cache_rows);
}

bool attention_prefill_global_int8_xmx_d128(
    sycl::queue& q,
    const bf16* q_ptr,
    const int8_t* k_i8, const int8_t* v_i8,
    const float* k_scale, const float* v_scale,
    const bf16* gate_ptr, bf16* out_ptr,
    int rows, int start_pos, int num_heads, int num_kv_heads, int cache_rows) {
    if (!q_ptr || !k_i8 || !v_i8 || !k_scale || !v_scale || !out_ptr) return false;
    if (rows < 1 || num_kv_heads <= 0 || num_heads != num_kv_heads * 16) return false;
    if (start_pos < 0 || start_pos + rows > cache_rows) return false;
    if (((reinterpret_cast<std::uintptr_t>(q_ptr) |
          reinterpret_cast<std::uintptr_t>(k_i8) |
          reinterpret_cast<std::uintptr_t>(v_i8) |
          reinterpret_cast<std::uintptr_t>(out_ptr) |
          reinterpret_cast<std::uintptr_t>(gate_ptr)) & 15u) != 0) {
        return false;
    }
    const float scale_log2e = (1.0f / std::sqrt(128.0f)) * kLog2e;
    const int groups_per_row = num_heads / 8;
    const int row_groups = (rows + 3) / 4;
    const size_t total_wgs = static_cast<size_t>(row_groups) * static_cast<size_t>(groups_per_row);
    static const bool s_i8_dpas = aila::env::read_flag("AILA_MUSE_GLOBAL_KV_INT8_DPAS", true);
    static const int s_1bar = aila::env::read_int_raw("AILA_MUSE_I8_DPAS_1BAR", 2);
    static const bool s_g16 = aila::env::read_flag("AILA_MUSE_I8_DPAS_G16", true);
    static const bool s_8row = aila::env::read_flag("AILA_MUSE_I8_DPAS_8ROW", true);
    if (s_i8_dpas) {
        if (s_1bar == 3 && rows >= 8) {
            const int rg8 = (rows + 7) / 8;
            const size_t wgs_1b = static_cast<size_t>(rg8) * static_cast<size_t>(num_kv_heads);
            if (gate_ptr) {
                q.parallel_for(
                    sycl::nd_range<1>(sycl::range<1>(wgs_1b * 32u), sycl::range<1>(32u)),
                    GlobalInt8PrefillXmxI8Dpas1Bar64KeyKernel<true>{q_ptr, k_i8, v_i8, k_scale, v_scale,
                                                                   gate_ptr, out_ptr, rows, start_pos,
                                                                   num_heads, num_kv_heads, cache_rows, 0, scale_log2e});
            } else {
                q.parallel_for(
                    sycl::nd_range<1>(sycl::range<1>(wgs_1b * 32u), sycl::range<1>(32u)),
                    GlobalInt8PrefillXmxI8Dpas1Bar64KeyKernel<false>{q_ptr, k_i8, v_i8, k_scale, v_scale,
                                                                    gate_ptr, out_ptr, rows, start_pos,
                                                                    num_heads, num_kv_heads, cache_rows, 0, scale_log2e});
            }
            return true;
        }
        if (s_1bar == 2 && rows >= 8) {
            static const int s_stream_mode = aila::env::read_int_raw("AILA_MUSE_I8_DPAS_STREAM", 2);
            const int rg8 = (rows + 7) / 8;
            const size_t wgs_1b = static_cast<size_t>(rg8) * static_cast<size_t>(num_kv_heads);
            const int sm = (s_stream_mode <= 0) ? 0
                         : (s_stream_mode == 1) ? 1
                         : (start_pos >= 16384 ? 2 : 1);
            auto launch_g = [&](auto sm_tag, auto gate_tag) {
                constexpr int SM = decltype(sm_tag)::value;
                constexpr bool HG = decltype(gate_tag)::value;
                q.parallel_for(
                    sycl::nd_range<1>(sycl::range<1>(wgs_1b * 32u), sycl::range<1>(32u)),
                    GlobalInt8PrefillXmxI8Dpas1BarKernel<HG, 8, SM>{q_ptr, k_i8, v_i8, k_scale, v_scale,
                                                                   gate_ptr, out_ptr, rows, start_pos,
                                                                   num_heads, num_kv_heads, cache_rows, 0, scale_log2e});
            };
            if (gate_ptr) {
                if (sm == 2) launch_g(std::integral_constant<int, 2>{}, std::true_type{});
                else if (sm == 1) launch_g(std::integral_constant<int, 1>{}, std::true_type{});
                else launch_g(std::integral_constant<int, 0>{}, std::true_type{});
            } else {
                if (sm == 2) launch_g(std::integral_constant<int, 2>{}, std::false_type{});
                else if (sm == 1) launch_g(std::integral_constant<int, 1>{}, std::false_type{});
                else launch_g(std::integral_constant<int, 0>{}, std::false_type{});
            }
            return true;
        }
        if (s_1bar == 1 && rows >= 4) {
            const int rg4 = (rows + 3) / 4;
            const size_t wgs_1b = static_cast<size_t>(rg4) * static_cast<size_t>(num_kv_heads);
            if (gate_ptr) {
                q.parallel_for(
                    sycl::nd_range<1>(sycl::range<1>(wgs_1b * 16u), sycl::range<1>(16u)),
                    GlobalInt8PrefillXmxI8Dpas1BarKernel<true, 4>{q_ptr, k_i8, v_i8, k_scale, v_scale,
                                                                  gate_ptr, out_ptr, rows, start_pos,
                                                                  num_heads, num_kv_heads, cache_rows, 0, scale_log2e});
            } else {
                q.parallel_for(
                    sycl::nd_range<1>(sycl::range<1>(wgs_1b * 16u), sycl::range<1>(16u)),
                    GlobalInt8PrefillXmxI8Dpas1BarKernel<false, 4>{q_ptr, k_i8, v_i8, k_scale, v_scale,
                                                                   gate_ptr, out_ptr, rows, start_pos,
                                                                   num_heads, num_kv_heads, cache_rows, 0, scale_log2e});
            }
            return true;
        }
        if (s_g16 && rows >= 4) {
            const int rg4 = (rows + 3) / 4;
            const size_t wgs_g16 = static_cast<size_t>(rg4) * static_cast<size_t>(num_kv_heads);
            if (gate_ptr) {
                q.parallel_for(
                    sycl::nd_range<1>(sycl::range<1>(wgs_g16 * 16u), sycl::range<1>(16u)),
                    GlobalInt8PrefillXmxI8DpasG16Kernel<true>{q_ptr, k_i8, v_i8, k_scale, v_scale,
                                                              gate_ptr, out_ptr, rows, start_pos,
                                                              num_heads, num_kv_heads, cache_rows, 0, scale_log2e});
            } else {
                q.parallel_for(
                    sycl::nd_range<1>(sycl::range<1>(wgs_g16 * 16u), sycl::range<1>(16u)),
                    GlobalInt8PrefillXmxI8DpasG16Kernel<false>{q_ptr, k_i8, v_i8, k_scale, v_scale,
                                                               gate_ptr, out_ptr, rows, start_pos,
                                                               num_heads, num_kv_heads, cache_rows, 0, scale_log2e});
            }
            return true;
        }
        if (s_8row && rows >= 8) {
            const int rg8 = (rows + 7) / 8;
            const size_t wgs8 = static_cast<size_t>(rg8) * static_cast<size_t>(groups_per_row);
            if (gate_ptr) {
                q.parallel_for(
                    sycl::nd_range<1>(sycl::range<1>(wgs8 * 16u), sycl::range<1>(16u)),
                    GlobalInt8PrefillXmxI8Dpas8RowKernel<true>{q_ptr, k_i8, v_i8, k_scale, v_scale,
                                                              gate_ptr, out_ptr, rows, start_pos,
                                                              num_heads, num_kv_heads, cache_rows, 0, scale_log2e});
            } else {
                q.parallel_for(
                    sycl::nd_range<1>(sycl::range<1>(wgs8 * 16u), sycl::range<1>(16u)),
                    GlobalInt8PrefillXmxI8Dpas8RowKernel<false>{q_ptr, k_i8, v_i8, k_scale, v_scale,
                                                               gate_ptr, out_ptr, rows, start_pos,
                                                               num_heads, num_kv_heads, cache_rows, 0, scale_log2e});
            }
            return true;
        }
        if (gate_ptr) {
            q.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(total_wgs * 8u), sycl::range<1>(8u)),
                GlobalInt8PrefillXmxI8DpasKernel<true>{q_ptr, k_i8, v_i8, k_scale, v_scale,
                                                      gate_ptr, out_ptr, rows, start_pos,
                                                      num_heads, num_kv_heads, cache_rows, 0, scale_log2e});
        } else {
            q.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(total_wgs * 8u), sycl::range<1>(8u)),
                GlobalInt8PrefillXmxI8DpasKernel<false>{q_ptr, k_i8, v_i8, k_scale, v_scale,
                                                       gate_ptr, out_ptr, rows, start_pos,
                                                       num_heads, num_kv_heads, cache_rows, 0, scale_log2e});
        }
        return true;
    }
    if (gate_ptr) {
        q.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(total_wgs * 8u), sycl::range<1>(8u)),
            GlobalInt8PrefillXmx32KeyKernel<true>{q_ptr, k_i8, v_i8, k_scale, v_scale,
                                                  gate_ptr, out_ptr, rows, start_pos,
                                                  num_heads, num_kv_heads, cache_rows, 0, scale_log2e});
    } else {
        q.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(total_wgs * 8u), sycl::range<1>(8u)),
            GlobalInt8PrefillXmx32KeyKernel<false>{q_ptr, k_i8, v_i8, k_scale, v_scale,
                                                   gate_ptr, out_ptr, rows, start_pos,
                                                   num_heads, num_kv_heads, cache_rows, 0, scale_log2e});
    }
    return true;
}

namespace {
template <bool Pow2Ring>
struct PackRingBf16ToInt8SliceKernel {
    const bf16* k_ring;
    const bf16* v_ring;
    int8_t* k_i8;
    int8_t* v_i8;
    float* k_sc;
    float* v_sc;
    int win_lo;
    int vis_len;
    int ring_rows;
    int num_kv_heads;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> item) const {
        const auto sg = item.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int gid = static_cast<int>(item.get_group(0));
        const int i = gid / num_kv_heads;
        const int kv_h = gid - i * num_kv_heads;
        const int abs_k = win_lo + i;
        const int slot = Pow2Ring ? (abs_k & (ring_rows - 1)) : (abs_k % ring_rows);
        const int d_base = lane * 8;

        const size_t src_off = (static_cast<size_t>(kv_h) * static_cast<size_t>(ring_rows) +
                                static_cast<size_t>(slot)) * kD + d_base;
        const size_t sc_off = static_cast<size_t>(kv_h) * static_cast<size_t>(vis_len) +
                              static_cast<size_t>(i);
        const size_t dst_off = sc_off * kD + d_base;

        const auto kv = *reinterpret_cast<const sycl::vec<bf16, 8>*>(k_ring + src_off);
        const auto vv = *reinterpret_cast<const sycl::vec<bf16, 8>*>(v_ring + src_off);
        float kf[8], vf[8];
        float kamax = 0.0f, vamax = 0.0f;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            kf[e] = static_cast<float>(kv[e]);
            vf[e] = static_cast<float>(vv[e]);
            kamax = sycl::fmax(kamax, sycl::fabs(kf[e]));
            vamax = sycl::fmax(vamax, sycl::fabs(vf[e]));
        }
        kamax = sycl::reduce_over_group(sg, kamax, sycl::maximum<float>{});
        vamax = sycl::reduce_over_group(sg, vamax, sycl::maximum<float>{});
        const float ks = (kamax > 0.0f) ? (kamax * (1.0f / 127.0f)) : 1.0f;
        const float vs = (vamax > 0.0f) ? (vamax * (1.0f / 127.0f)) : 1.0f;
        const float kinv = 1.0f / ks;
        const float vinv = 1.0f / vs;

        sycl::vec<int8_t, 8> kq, vq;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            kq[e] = quant_sym_i8(kf[e], kinv);
            vq[e] = quant_sym_i8(vf[e], vinv);
        }
        *reinterpret_cast<sycl::vec<int8_t, 8>*>(k_i8 + dst_off) = kq;
        *reinterpret_cast<sycl::vec<int8_t, 8>*>(v_i8 + dst_off) = vq;
        if (lane == 0) {
            k_sc[sc_off] = ks;
            v_sc[sc_off] = vs;
        }
    }
};

struct RingInt8Scratch {
    sycl::queue q;
    int8_t* k_i8 = nullptr;
    int8_t* v_i8 = nullptr;
    float* k_sc = nullptr;
    float* v_sc = nullptr;
    size_t cap_rows_h = 0;

    explicit RingInt8Scratch(sycl::queue queue) : q(std::move(queue)) {}
    ~RingInt8Scratch() {
        try { if (k_i8) q.wait(); } catch (...) {}
        if (k_i8) sycl::free(k_i8, q);
        if (v_i8) sycl::free(v_i8, q);
        if (k_sc) sycl::free(k_sc, q);
        if (v_sc) sycl::free(v_sc, q);
    }
    void ensure(size_t rows_h) {
        if (rows_h <= cap_rows_h) return;
        if (k_i8) {
            q.wait();
            sycl::free(k_i8, q);
            sycl::free(v_i8, q);
            sycl::free(k_sc, q);
            sycl::free(v_sc, q);
        }
        k_i8 = sycl::aligned_alloc_device<int8_t>(64, rows_h * kD, q);
        v_i8 = sycl::aligned_alloc_device<int8_t>(64, rows_h * kD, q);
        k_sc = sycl::aligned_alloc_device<float>(64, rows_h, q);
        v_sc = sycl::aligned_alloc_device<float>(64, rows_h, q);
        cap_rows_h = rows_h;
    }
};

RingInt8Scratch& get_ring_int8_scratch(sycl::queue& q) {
    static std::mutex mu;
    static std::vector<std::unique_ptr<RingInt8Scratch>> list;
    std::lock_guard<std::mutex> lk(mu);
    for (auto& p : list) {
        if (p->q == q) return *p;
    }
    list.push_back(std::make_unique<RingInt8Scratch>(q));
    return *list.back();
}
} // namespace

bool attention_prefill_ring_int8_xmx_d128(
    sycl::queue& q,
    const bf16* q_ptr,
    const bf16* k_ring_bf16,
    const bf16* v_ring_bf16,
    const bf16* gate_ptr,
    bf16* out_ptr,
    int rows,
    int start_pos,
    int num_heads,
    int num_kv_heads,
    int ring_rows,
    int window) {
    static const bool s_en = aila::env::read_flag("AILA_MUSE_RING_PREFILL_INT8", false);
    if (!s_en || !q_ptr || !k_ring_bf16 || !v_ring_bf16 || !out_ptr) return false;
    if (rows < 64 || num_kv_heads <= 0 || num_heads != num_kv_heads * 16) return false;
    if (ring_rows <= 0 || window <= 0 || start_pos < 0 || window + rows > ring_rows) return false;
    if (((reinterpret_cast<std::uintptr_t>(q_ptr) |
          reinterpret_cast<std::uintptr_t>(k_ring_bf16) |
          reinterpret_cast<std::uintptr_t>(v_ring_bf16) |
          reinterpret_cast<std::uintptr_t>(out_ptr) |
          reinterpret_cast<std::uintptr_t>(gate_ptr)) & 15u) != 0) {
        return false;
    }
    const int win_lo = (start_pos - window + 1 > 0) ? (start_pos - window + 1) : 0;
    const int win_hi = start_pos + rows - 1;
    const int vis_len = win_hi - win_lo + 1;
    const size_t need = static_cast<size_t>(vis_len) * static_cast<size_t>(num_kv_heads);

    auto& sc = get_ring_int8_scratch(q);
    sc.ensure(need);

    const bool pow2 = ((ring_rows & (ring_rows - 1)) == 0);
    if (pow2) {
        q.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(need * 16u), sycl::range<1>(16u)),
            PackRingBf16ToInt8SliceKernel<true>{k_ring_bf16, v_ring_bf16, sc.k_i8, sc.v_i8,
                                                sc.k_sc, sc.v_sc, win_lo, vis_len, ring_rows, num_kv_heads});
    } else {
        q.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(need * 16u), sycl::range<1>(16u)),
            PackRingBf16ToInt8SliceKernel<false>{k_ring_bf16, v_ring_bf16, sc.k_i8, sc.v_i8,
                                                 sc.k_sc, sc.v_sc, win_lo, vis_len, ring_rows, num_kv_heads});
    }

    const float scale_log2e = (1.0f / std::sqrt(128.0f)) * kLog2e;
    const int groups_per_row = num_heads / 8;
    const int row_groups = (rows + 3) / 4;
    const size_t total_wgs = static_cast<size_t>(row_groups) * static_cast<size_t>(groups_per_row);
    const int rel_start = start_pos - win_lo;
    static const int s_1bar = aila::env::read_int_raw("AILA_MUSE_I8_DPAS_1BAR", 2);
    static const bool s_g16 = aila::env::read_flag("AILA_MUSE_I8_DPAS_G16", true);
    static const bool s_8row = aila::env::read_flag("AILA_MUSE_I8_DPAS_8ROW", true);
    if (s_1bar == 3 && rows >= 8) {
        const int rg8 = (rows + 7) / 8;
        const size_t wgs_1b = static_cast<size_t>(rg8) * static_cast<size_t>(num_kv_heads);
        if (gate_ptr) {
            q.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(wgs_1b * 32u), sycl::range<1>(32u)),
                GlobalInt8PrefillXmxI8Dpas1Bar64KeyKernel<true>{q_ptr, sc.k_i8, sc.v_i8, sc.k_sc, sc.v_sc,
                                                               gate_ptr, out_ptr, rows, rel_start,
                                                               num_heads, num_kv_heads, vis_len, window, scale_log2e});
        } else {
            q.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(wgs_1b * 32u), sycl::range<1>(32u)),
                GlobalInt8PrefillXmxI8Dpas1Bar64KeyKernel<false>{q_ptr, sc.k_i8, sc.v_i8, sc.k_sc, sc.v_sc,
                                                                gate_ptr, out_ptr, rows, rel_start,
                                                                num_heads, num_kv_heads, vis_len, window, scale_log2e});
        }
        return true;
    }
    if (s_1bar == 2 && rows >= 8) {
        static const int s_stream_mode = aila::env::read_int_raw("AILA_MUSE_I8_DPAS_STREAM", 2);
        const int rg8 = (rows + 7) / 8;
        const size_t wgs_1b = static_cast<size_t>(rg8) * static_cast<size_t>(num_kv_heads);
        const int sm = (s_stream_mode <= 0) ? 0 : 1; // Sliding window fits in L2 -> (st,ca)
        if (gate_ptr) {
            if (sm == 1)
                q.parallel_for(
                    sycl::nd_range<1>(sycl::range<1>(wgs_1b * 32u), sycl::range<1>(32u)),
                    GlobalInt8PrefillXmxI8Dpas1BarKernel<true, 8, 1>{q_ptr, sc.k_i8, sc.v_i8, sc.k_sc, sc.v_sc,
                                                                     gate_ptr, out_ptr, rows, rel_start,
                                                                     num_heads, num_kv_heads, vis_len, window, scale_log2e});
            else
                q.parallel_for(
                    sycl::nd_range<1>(sycl::range<1>(wgs_1b * 32u), sycl::range<1>(32u)),
                    GlobalInt8PrefillXmxI8Dpas1BarKernel<true, 8, 0>{q_ptr, sc.k_i8, sc.v_i8, sc.k_sc, sc.v_sc,
                                                                     gate_ptr, out_ptr, rows, rel_start,
                                                                     num_heads, num_kv_heads, vis_len, window, scale_log2e});
        } else {
            if (sm == 1)
                q.parallel_for(
                    sycl::nd_range<1>(sycl::range<1>(wgs_1b * 32u), sycl::range<1>(32u)),
                    GlobalInt8PrefillXmxI8Dpas1BarKernel<false, 8, 1>{q_ptr, sc.k_i8, sc.v_i8, sc.k_sc, sc.v_sc,
                                                                      gate_ptr, out_ptr, rows, rel_start,
                                                                      num_heads, num_kv_heads, vis_len, window, scale_log2e});
            else
                q.parallel_for(
                    sycl::nd_range<1>(sycl::range<1>(wgs_1b * 32u), sycl::range<1>(32u)),
                    GlobalInt8PrefillXmxI8Dpas1BarKernel<false, 8, 0>{q_ptr, sc.k_i8, sc.v_i8, sc.k_sc, sc.v_sc,
                                                                      gate_ptr, out_ptr, rows, rel_start,
                                                                      num_heads, num_kv_heads, vis_len, window, scale_log2e});
        }
        return true;
    }
    if (s_1bar == 1 && rows >= 4) {
        const int rg4 = (rows + 3) / 4;
        const size_t wgs_1b = static_cast<size_t>(rg4) * static_cast<size_t>(num_kv_heads);
        if (gate_ptr) {
            q.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(wgs_1b * 16u), sycl::range<1>(16u)),
                GlobalInt8PrefillXmxI8Dpas1BarKernel<true, 4>{q_ptr, sc.k_i8, sc.v_i8, sc.k_sc, sc.v_sc,
                                                              gate_ptr, out_ptr, rows, rel_start,
                                                              num_heads, num_kv_heads, vis_len, window, scale_log2e});
        } else {
            q.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(wgs_1b * 16u), sycl::range<1>(16u)),
                GlobalInt8PrefillXmxI8Dpas1BarKernel<false, 4>{q_ptr, sc.k_i8, sc.v_i8, sc.k_sc, sc.v_sc,
                                                               gate_ptr, out_ptr, rows, rel_start,
                                                               num_heads, num_kv_heads, vis_len, window, scale_log2e});
        }
        return true;
    }
    if (s_g16 && rows >= 4) {
        const int rg4 = (rows + 3) / 4;
        const size_t wgs_g16 = static_cast<size_t>(rg4) * static_cast<size_t>(num_kv_heads);
        if (gate_ptr) {
            q.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(wgs_g16 * 16u), sycl::range<1>(16u)),
                GlobalInt8PrefillXmxI8DpasG16Kernel<true>{q_ptr, sc.k_i8, sc.v_i8, sc.k_sc, sc.v_sc,
                                                          gate_ptr, out_ptr, rows, rel_start,
                                                          num_heads, num_kv_heads, vis_len, window, scale_log2e});
        } else {
            q.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(wgs_g16 * 16u), sycl::range<1>(16u)),
                GlobalInt8PrefillXmxI8DpasG16Kernel<false>{q_ptr, sc.k_i8, sc.v_i8, sc.k_sc, sc.v_sc,
                                                           gate_ptr, out_ptr, rows, rel_start,
                                                           num_heads, num_kv_heads, vis_len, window, scale_log2e});
        }
        return true;
    }
    if (s_8row && rows >= 8) {
        const int rg8 = (rows + 7) / 8;
        const size_t wgs8 = static_cast<size_t>(rg8) * static_cast<size_t>(groups_per_row);
        if (gate_ptr) {
            q.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(wgs8 * 16u), sycl::range<1>(16u)),
                GlobalInt8PrefillXmxI8Dpas8RowKernel<true>{q_ptr, sc.k_i8, sc.v_i8, sc.k_sc, sc.v_sc,
                                                          gate_ptr, out_ptr, rows, rel_start,
                                                          num_heads, num_kv_heads, vis_len, window, scale_log2e});
        } else {
            q.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(wgs8 * 16u), sycl::range<1>(16u)),
                GlobalInt8PrefillXmxI8Dpas8RowKernel<false>{q_ptr, sc.k_i8, sc.v_i8, sc.k_sc, sc.v_sc,
                                                           gate_ptr, out_ptr, rows, rel_start,
                                                           num_heads, num_kv_heads, vis_len, window, scale_log2e});
        }
        return true;
    }
    if (gate_ptr) {
        q.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(total_wgs * 8u), sycl::range<1>(8u)),
            GlobalInt8PrefillXmxI8DpasKernel<true>{q_ptr, sc.k_i8, sc.v_i8, sc.k_sc, sc.v_sc,
                                                  gate_ptr, out_ptr, rows, rel_start,
                                                  num_heads, num_kv_heads, vis_len, window, scale_log2e});
    } else {
        q.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(total_wgs * 8u), sycl::range<1>(8u)),
            GlobalInt8PrefillXmxI8DpasKernel<false>{q_ptr, sc.k_i8, sc.v_i8, sc.k_sc, sc.v_sc,
                                                   gate_ptr, out_ptr, rows, rel_start,
                                                   num_heads, num_kv_heads, vis_len, window, scale_log2e});
    }
    return true;
}

void append_muse_decode_prepare_qkv_global_int8_d128_ctrl_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    bf16* q_ptr, const bf16* k_ptr, const bf16* v_ptr,
    const bf16* q_norm, const bf16* k_norm,
    int8_t* k_i8, int8_t* v_i8, float* k_scale, float* v_scale,
    const aurex::GraphControl* d_ctrl,
    int num_heads_q, int num_kv_heads, int cache_rows, float eps) {
    if (false) {
        actx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(16), sycl::range<1>(16)),
            DecodePrepQkvGlobalInt8CtrlKernel{});
    }
    ze_kernel_handle_t zk = get_or_load_g8<DecodePrepQkvGlobalInt8CtrlKernel>(
        actx, "muse_dec_prep_qkv_gi8_d128_ctrl", 13);
    l0_check_g8(zeKernelSetArgumentValue(zk, 0, sizeof(q_ptr), &q_ptr), "dp_gi8 a0");
    l0_check_g8(zeKernelSetArgumentValue(zk, 1, sizeof(k_ptr), &k_ptr), "dp_gi8 a1");
    l0_check_g8(zeKernelSetArgumentValue(zk, 2, sizeof(v_ptr), &v_ptr), "dp_gi8 a2");
    l0_check_g8(zeKernelSetArgumentValue(zk, 3, sizeof(q_norm), &q_norm), "dp_gi8 a3");
    l0_check_g8(zeKernelSetArgumentValue(zk, 4, sizeof(k_norm), &k_norm), "dp_gi8 a4");
    l0_check_g8(zeKernelSetArgumentValue(zk, 5, sizeof(k_i8), &k_i8), "dp_gi8 a5");
    l0_check_g8(zeKernelSetArgumentValue(zk, 6, sizeof(v_i8), &v_i8), "dp_gi8 a6");
    l0_check_g8(zeKernelSetArgumentValue(zk, 7, sizeof(k_scale), &k_scale), "dp_gi8 a7");
    l0_check_g8(zeKernelSetArgumentValue(zk, 8, sizeof(v_scale), &v_scale), "dp_gi8 a8");
    l0_check_g8(zeKernelSetArgumentValue(zk, 9, sizeof(d_ctrl), &d_ctrl), "dp_gi8 a9");
    l0_check_g8(zeKernelSetArgumentValue(zk, 10, sizeof(num_heads_q), &num_heads_q), "dp_gi8 a10");
    l0_check_g8(zeKernelSetArgumentValue(zk, 11, sizeof(cache_rows), &cache_rows), "dp_gi8 a11");
    l0_check_g8(zeKernelSetArgumentValue(zk, 12, sizeof(eps), &eps), "dp_gi8 a12");
    l0_check_g8(zeKernelSetGroupSize(zk, 16, 1, 1), "dp_gi8 gs");
    ze_group_count_t d{static_cast<uint32_t>(num_heads_q + num_kv_heads), 1, 1};
    l0_check_g8(zeCommandListAppendLaunchKernel(cl, zk, &d, nullptr, 0, nullptr), "dp_gi8 launch");
}

void append_muse_verify_prepare_qkv_global_int8_d128_ctrl_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    const bf16* qkv_rows, bf16* q_out,
    const bf16* q_norm, const bf16* k_norm,
    int8_t* k_i8, int8_t* v_i8, float* k_scale, float* v_scale,
    const aurex::GraphControl* d_ctrl,
    int rows, int num_heads_q, int num_kv_heads, int cache_rows, float eps) {
    if (false) {
        actx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(16), sycl::range<1>(16)),
            VerifyPrepQkvGlobalInt8CtrlKernel{});
    }
    ze_kernel_handle_t zk = get_or_load_g8<VerifyPrepQkvGlobalInt8CtrlKernel>(
        actx, "muse_ver_prep_qkv_gi8_d128_ctrl", 13);
    l0_check_g8(zeKernelSetArgumentValue(zk, 0, sizeof(qkv_rows), &qkv_rows), "vp_gi8 a0");
    l0_check_g8(zeKernelSetArgumentValue(zk, 1, sizeof(q_out), &q_out), "vp_gi8 a1");
    l0_check_g8(zeKernelSetArgumentValue(zk, 2, sizeof(q_norm), &q_norm), "vp_gi8 a2");
    l0_check_g8(zeKernelSetArgumentValue(zk, 3, sizeof(k_norm), &k_norm), "vp_gi8 a3");
    l0_check_g8(zeKernelSetArgumentValue(zk, 4, sizeof(k_i8), &k_i8), "vp_gi8 a4");
    l0_check_g8(zeKernelSetArgumentValue(zk, 5, sizeof(v_i8), &v_i8), "vp_gi8 a5");
    l0_check_g8(zeKernelSetArgumentValue(zk, 6, sizeof(k_scale), &k_scale), "vp_gi8 a6");
    l0_check_g8(zeKernelSetArgumentValue(zk, 7, sizeof(v_scale), &v_scale), "vp_gi8 a7");
    l0_check_g8(zeKernelSetArgumentValue(zk, 8, sizeof(d_ctrl), &d_ctrl), "vp_gi8 a8");
    l0_check_g8(zeKernelSetArgumentValue(zk, 9, sizeof(num_heads_q), &num_heads_q), "vp_gi8 a9");
    l0_check_g8(zeKernelSetArgumentValue(zk, 10, sizeof(num_kv_heads), &num_kv_heads), "vp_gi8 a10");
    l0_check_g8(zeKernelSetArgumentValue(zk, 11, sizeof(cache_rows), &cache_rows), "vp_gi8 a11");
    l0_check_g8(zeKernelSetArgumentValue(zk, 12, sizeof(eps), &eps), "vp_gi8 a12");
    l0_check_g8(zeKernelSetGroupSize(zk, 16, 1, 1), "vp_gi8 gs");
    ze_group_count_t d{static_cast<uint32_t>(rows * (num_heads_q + num_kv_heads)), 1, 1};
    l0_check_g8(zeCommandListAppendLaunchKernel(cl, zk, &d, nullptr, 0, nullptr), "vp_gi8 launch");
}

bool append_muse_attention_verify_global_int8_d128_ctrl_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    const bf16* q_ptr,
    const int8_t* k_i8, const int8_t* v_i8,
    const float* k_scale, const float* v_scale,
    const bf16* gate_ptr, bf16* out_ptr, float* partials,
    const aurex::GraphControl* d_ctrl,
    int rows, int num_heads, int num_kv_heads, int cache_rows,
    const MuseTreeVerifyCtrl* d_tree) {
    if (!q_ptr || !k_i8 || !v_i8 || !k_scale || !v_scale || !out_ptr || !partials || !d_ctrl) return false;
    if (rows < 1 || rows > 16 || num_kv_heads <= 0 || num_heads != num_kv_heads * 16) return false;
    static const bool s_dec_dp4a = aila::env::read_flag("AILA_MUSE_GI8_DECODE_DP4A", true);
    const bool aligned16 = ((reinterpret_cast<std::uintptr_t>(q_ptr) |
                             reinterpret_cast<std::uintptr_t>(k_i8) |
                             reinterpret_cast<std::uintptr_t>(v_i8) |
                             reinterpret_cast<std::uintptr_t>(partials)) & 15u) == 0;
    const bool use_dp4a = s_dec_dp4a && aligned16;
    if (false) {
        actx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(256), sycl::range<1>(256)),
            GlobalInt8Stage1Kernel<true>{});
        actx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(16), sycl::range<1>(16)),
            GlobalInt8Stage1EsimdDp4a1RCtrlKernel{});
        actx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(16), sycl::range<1>(16)),
            GlobalInt8Stage1EsimdDp4a2RCtrlKernel{});
        actx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(128), sycl::range<1>(128)),
            GlobalInt8Stage2Kernel{});
    }

    const size_t total_qh = static_cast<size_t>(rows) * static_cast<size_t>(num_heads);
    const size_t po_elems = total_qh * kSplitK * kD;
    const size_t pm_elems = total_qh * kSplitK;
    float* partial_o = partials;
    float* partial_m = partials + po_elems;
    float* partial_l = partial_m + pm_elems;
    const float scale_log2e = (1.0f / std::sqrt(128.0f)) * kLog2e;

    const bool dp4a_1r = use_dp4a && (rows == 1);
    const bool dp4a_2r = use_dp4a && (rows > 1);
    ze_kernel_handle_t z1 = use_dp4a
        ? (dp4a_1r
               ? get_or_load_g8<GlobalInt8Stage1EsimdDp4a1RCtrlKernel>(
                     actx, "muse_attn_gi8_s1_dp4a_1r_ctrl", 13)
               : get_or_load_g8<GlobalInt8Stage1EsimdDp4a2RCtrlKernel>(
                     actx, "muse_attn_gi8_s1_dp4a_2r_ctrl", 15))
        : get_or_load_g8<GlobalInt8Stage1Kernel<true>>(
              actx, "muse_attn_gi8_s1_ctrl", 14);
    l0_check_g8(zeKernelSetArgumentValue(z1, 0, sizeof(q_ptr), &q_ptr), "gi8_s1 a0");
    l0_check_g8(zeKernelSetArgumentValue(z1, 1, sizeof(k_i8), &k_i8), "gi8_s1 a1");
    l0_check_g8(zeKernelSetArgumentValue(z1, 2, sizeof(v_i8), &v_i8), "gi8_s1 a2");
    l0_check_g8(zeKernelSetArgumentValue(z1, 3, sizeof(k_scale), &k_scale), "gi8_s1 a3");
    l0_check_g8(zeKernelSetArgumentValue(z1, 4, sizeof(v_scale), &v_scale), "gi8_s1 a4");
    l0_check_g8(zeKernelSetArgumentValue(z1, 5, sizeof(partial_o), &partial_o), "gi8_s1 a5");
    l0_check_g8(zeKernelSetArgumentValue(z1, 6, sizeof(partial_m), &partial_m), "gi8_s1 a6");
    l0_check_g8(zeKernelSetArgumentValue(z1, 7, sizeof(partial_l), &partial_l), "gi8_s1 a7");
    l0_check_g8(zeKernelSetArgumentValue(z1, 8, sizeof(d_ctrl), &d_ctrl), "gi8_s1 a8");
    if (dp4a_1r) {
        l0_check_g8(zeKernelSetArgumentValue(z1, 9, sizeof(num_heads), &num_heads), "gi8_s1 a9");
        l0_check_g8(zeKernelSetArgumentValue(z1, 10, sizeof(num_kv_heads), &num_kv_heads), "gi8_s1 a10");
        l0_check_g8(zeKernelSetArgumentValue(z1, 11, sizeof(cache_rows), &cache_rows), "gi8_s1 a11");
        l0_check_g8(zeKernelSetArgumentValue(z1, 12, sizeof(scale_log2e), &scale_log2e), "gi8_s1 a12");
    } else if (dp4a_2r) {
        l0_check_g8(zeKernelSetArgumentValue(z1, 9, sizeof(d_tree), &d_tree), "gi8_s1 a9");
        l0_check_g8(zeKernelSetArgumentValue(z1, 10, sizeof(rows), &rows), "gi8_s1 a10");
        l0_check_g8(zeKernelSetArgumentValue(z1, 11, sizeof(num_heads), &num_heads), "gi8_s1 a11");
        l0_check_g8(zeKernelSetArgumentValue(z1, 12, sizeof(num_kv_heads), &num_kv_heads), "gi8_s1 a12");
        l0_check_g8(zeKernelSetArgumentValue(z1, 13, sizeof(cache_rows), &cache_rows), "gi8_s1 a13");
        l0_check_g8(zeKernelSetArgumentValue(z1, 14, sizeof(scale_log2e), &scale_log2e), "gi8_s1 a14");
    } else {
        l0_check_g8(zeKernelSetArgumentValue(z1, 9, sizeof(rows), &rows), "gi8_s1 a9");
        l0_check_g8(zeKernelSetArgumentValue(z1, 10, sizeof(num_heads), &num_heads), "gi8_s1 a10");
        l0_check_g8(zeKernelSetArgumentValue(z1, 11, sizeof(num_kv_heads), &num_kv_heads), "gi8_s1 a11");
        l0_check_g8(zeKernelSetArgumentValue(z1, 12, sizeof(cache_rows), &cache_rows), "gi8_s1 a12");
        l0_check_g8(zeKernelSetArgumentValue(z1, 13, sizeof(scale_log2e), &scale_log2e), "gi8_s1 a13");
    }
    l0_check_g8(zeKernelSetGroupSize(z1, use_dp4a ? 16u : 256u, 1, 1), "gi8_s1 gs");
    const int q_chunks = (rows + 1) / 2;
    ze_group_count_t d1{static_cast<uint32_t>(q_chunks * num_kv_heads * kSplitK), 1, 1};
    l0_check_g8(zeCommandListAppendLaunchKernel(cl, z1, &d1, nullptr, 0, nullptr), "gi8_s1 launch");
    l0_check_g8(zeCommandListAppendBarrier(cl, nullptr, 0, nullptr), "gi8 barrier");

    const int total_qh_i = static_cast<int>(total_qh);
    ze_kernel_handle_t z2 = get_or_load_g8<GlobalInt8Stage2Kernel>(
        actx, "muse_attn_gi8_s2", 6);
    l0_check_g8(zeKernelSetArgumentValue(z2, 0, sizeof(partial_o), &partial_o), "gi8_s2 a0");
    l0_check_g8(zeKernelSetArgumentValue(z2, 1, sizeof(partial_m), &partial_m), "gi8_s2 a1");
    l0_check_g8(zeKernelSetArgumentValue(z2, 2, sizeof(partial_l), &partial_l), "gi8_s2 a2");
    l0_check_g8(zeKernelSetArgumentValue(z2, 3, sizeof(gate_ptr), &gate_ptr), "gi8_s2 a3");
    l0_check_g8(zeKernelSetArgumentValue(z2, 4, sizeof(out_ptr), &out_ptr), "gi8_s2 a4");
    l0_check_g8(zeKernelSetArgumentValue(z2, 5, sizeof(total_qh_i), &total_qh_i), "gi8_s2 a5");
    l0_check_g8(zeKernelSetGroupSize(z2, GlobalInt8Stage2Kernel::kWg, 1, 1), "gi8_s2 gs");
    const uint32_t wgs2 = static_cast<uint32_t>(
        (total_qh + GlobalInt8Stage2Kernel::kSgsPerWg - 1) / GlobalInt8Stage2Kernel::kSgsPerWg);
    ze_group_count_t d2{wgs2, 1, 1};
    l0_check_g8(zeCommandListAppendLaunchKernel(cl, z2, &d2, nullptr, 0, nullptr), "gi8_s2 launch");
    return true;
}

bool append_muse_attention_decode_global_int8_d128_ctrl_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    const bf16* q_ptr,
    const int8_t* k_i8, const int8_t* v_i8,
    const float* k_scale, const float* v_scale,
    bf16* out_ptr, const bf16* gate_ptr, float* partials,
    const aurex::GraphControl* d_ctrl,
    int num_heads, int num_kv_heads, int cache_rows) {
    return append_muse_attention_verify_global_int8_d128_ctrl_l0(
        actx, cl, q_ptr, k_i8, v_i8, k_scale, v_scale, gate_ptr, out_ptr, partials,
        d_ctrl, 1, num_heads, num_kv_heads, cache_rows);
}

void append_muse_gi8_stage2_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    float* partials, const bf16* gate_ptr, bf16* out_ptr,
    int rows, int num_heads) {
    if (false) {
        actx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(128), sycl::range<1>(128)),
            GlobalInt8Stage2Kernel{});
    }
    const size_t total_qh = static_cast<size_t>(rows) * static_cast<size_t>(num_heads);
    const size_t po_elems = total_qh * kSplitK * kD;
    const size_t pm_elems = total_qh * kSplitK;
    float* partial_o = partials;
    float* partial_m = partials + po_elems;
    float* partial_l = partial_m + pm_elems;
    const int total_qh_i = static_cast<int>(total_qh);
    ze_kernel_handle_t z2 = get_or_load_g8<GlobalInt8Stage2Kernel>(
        actx, "muse_attn_gi8_s2", 6);
    l0_check_g8(zeKernelSetArgumentValue(z2, 0, sizeof(partial_o), &partial_o), "gi8_s2 a0");
    l0_check_g8(zeKernelSetArgumentValue(z2, 1, sizeof(partial_m), &partial_m), "gi8_s2 a1");
    l0_check_g8(zeKernelSetArgumentValue(z2, 2, sizeof(partial_l), &partial_l), "gi8_s2 a2");
    l0_check_g8(zeKernelSetArgumentValue(z2, 3, sizeof(gate_ptr), &gate_ptr), "gi8_s2 a3");
    l0_check_g8(zeKernelSetArgumentValue(z2, 4, sizeof(out_ptr), &out_ptr), "gi8_s2 a4");
    l0_check_g8(zeKernelSetArgumentValue(z2, 5, sizeof(total_qh_i), &total_qh_i), "gi8_s2 a5");
    l0_check_g8(zeKernelSetGroupSize(z2, GlobalInt8Stage2Kernel::kWg, 1, 1), "gi8_s2 gs");
    const uint32_t wgs2 = static_cast<uint32_t>(
        (total_qh + GlobalInt8Stage2Kernel::kSgsPerWg - 1) / GlobalInt8Stage2Kernel::kSgsPerWg);
    ze_group_count_t d2{wgs2, 1, 1};
    l0_check_g8(zeCommandListAppendLaunchKernel(cl, z2, &d2, nullptr, 0, nullptr), "gi8_s2 launch");
}

void append_muse_decode_prepare_qkv_global_int8_batch_ctrl_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    bf16* qkv, int qkv_stride,
    const bf16* q_norm, const bf16* k_norm,
    int8_t* const* k_ptrs, int8_t* const* v_ptrs,
    float* const* ks_ptrs, float* const* vs_ptrs,
    const aurex::GraphControl* d_ctrl,
    int batch_size, int num_heads_q, int num_kv_heads,
    int cache_rows, float eps) {
    if (false) {
        actx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(16), sycl::range<1>(16)),
            DecodePrepQkvGlobalInt8BatchCtrlKernel{});
    }
    ze_kernel_handle_t zk = get_or_load_g8<DecodePrepQkvGlobalInt8BatchCtrlKernel>(
        actx, "muse_dec_prep_qkv_gi8_batch_ctrl", 13);
    l0_check_g8(zeKernelSetArgumentValue(zk, 0, sizeof(qkv), &qkv), "dpb_gi8 a0");
    l0_check_g8(zeKernelSetArgumentValue(zk, 1, sizeof(qkv_stride), &qkv_stride), "dpb_gi8 a1");
    l0_check_g8(zeKernelSetArgumentValue(zk, 2, sizeof(q_norm), &q_norm), "dpb_gi8 a2");
    l0_check_g8(zeKernelSetArgumentValue(zk, 3, sizeof(k_norm), &k_norm), "dpb_gi8 a3");
    l0_check_g8(zeKernelSetArgumentValue(zk, 4, sizeof(k_ptrs), &k_ptrs), "dpb_gi8 a4");
    l0_check_g8(zeKernelSetArgumentValue(zk, 5, sizeof(v_ptrs), &v_ptrs), "dpb_gi8 a5");
    l0_check_g8(zeKernelSetArgumentValue(zk, 6, sizeof(ks_ptrs), &ks_ptrs), "dpb_gi8 a6");
    l0_check_g8(zeKernelSetArgumentValue(zk, 7, sizeof(vs_ptrs), &vs_ptrs), "dpb_gi8 a7");
    l0_check_g8(zeKernelSetArgumentValue(zk, 8, sizeof(d_ctrl), &d_ctrl), "dpb_gi8 a8");
    l0_check_g8(zeKernelSetArgumentValue(zk, 9, sizeof(num_heads_q), &num_heads_q), "dpb_gi8 a9");
    l0_check_g8(zeKernelSetArgumentValue(zk, 10, sizeof(num_kv_heads), &num_kv_heads), "dpb_gi8 a10");
    l0_check_g8(zeKernelSetArgumentValue(zk, 11, sizeof(cache_rows), &cache_rows), "dpb_gi8 a11");
    l0_check_g8(zeKernelSetArgumentValue(zk, 12, sizeof(eps), &eps), "dpb_gi8 a12");
    l0_check_g8(zeKernelSetGroupSize(zk, 16, 1, 1), "dpb_gi8 gs");
    ze_group_count_t d{static_cast<uint32_t>(batch_size * (num_heads_q + num_kv_heads)), 1, 1};
    l0_check_g8(zeCommandListAppendLaunchKernel(cl, zk, &d, nullptr, 0, nullptr), "dpb_gi8 launch");
}

bool append_muse_attention_decode_global_int8_batch_ctrl_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    const bf16* qkv, int qkv_stride,
    int8_t* const* k_ptrs, int8_t* const* v_ptrs,
    float* const* ks_ptrs, float* const* vs_ptrs,
    bf16* out_ptr, const bf16* gate_ptr, float* partials,
    const aurex::GraphControl* d_ctrl,
    int batch_size, int num_heads, int num_kv_heads, int cache_rows) {
    if (!qkv || !k_ptrs || !v_ptrs || !ks_ptrs || !vs_ptrs || !out_ptr || !partials || !d_ctrl) return false;
    if (batch_size < 1 || batch_size > 16 || num_kv_heads <= 0 || num_heads != num_kv_heads * 16) return false;
    if (((reinterpret_cast<std::uintptr_t>(qkv) |
          reinterpret_cast<std::uintptr_t>(partials)) & 15u) != 0) {
        return false;
    }
    if ((qkv_stride & 7) != 0) return false;
    if (false) {
        actx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(16), sycl::range<1>(16)),
            GlobalInt8BatchStage1EsimdDp4aCtrlKernel{});
        actx.sycl_queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(128), sycl::range<1>(128)),
            GlobalInt8Stage2Kernel{});
    }

    const size_t total_qh = static_cast<size_t>(batch_size) * static_cast<size_t>(num_heads);
    const size_t po_elems = total_qh * kSplitK * kD;
    const size_t pm_elems = total_qh * kSplitK;
    float* partial_o = partials;
    float* partial_m = partials + po_elems;
    float* partial_l = partial_m + pm_elems;
    const float scale_log2e = (1.0f / std::sqrt(128.0f)) * kLog2e;

    ze_kernel_handle_t z1 = get_or_load_g8<GlobalInt8BatchStage1EsimdDp4aCtrlKernel>(
        actx, "muse_attn_gi8_batch_s1_dp4a_ctrl", 14);
    l0_check_g8(zeKernelSetArgumentValue(z1, 0, sizeof(qkv), &qkv), "gi8b_s1 a0");
    l0_check_g8(zeKernelSetArgumentValue(z1, 1, sizeof(qkv_stride), &qkv_stride), "gi8b_s1 a1");
    l0_check_g8(zeKernelSetArgumentValue(z1, 2, sizeof(k_ptrs), &k_ptrs), "gi8b_s1 a2");
    l0_check_g8(zeKernelSetArgumentValue(z1, 3, sizeof(v_ptrs), &v_ptrs), "gi8b_s1 a3");
    l0_check_g8(zeKernelSetArgumentValue(z1, 4, sizeof(ks_ptrs), &ks_ptrs), "gi8b_s1 a4");
    l0_check_g8(zeKernelSetArgumentValue(z1, 5, sizeof(vs_ptrs), &vs_ptrs), "gi8b_s1 a5");
    l0_check_g8(zeKernelSetArgumentValue(z1, 6, sizeof(partial_o), &partial_o), "gi8b_s1 a6");
    l0_check_g8(zeKernelSetArgumentValue(z1, 7, sizeof(partial_m), &partial_m), "gi8b_s1 a7");
    l0_check_g8(zeKernelSetArgumentValue(z1, 8, sizeof(partial_l), &partial_l), "gi8b_s1 a8");
    l0_check_g8(zeKernelSetArgumentValue(z1, 9, sizeof(d_ctrl), &d_ctrl), "gi8b_s1 a9");
    l0_check_g8(zeKernelSetArgumentValue(z1, 10, sizeof(num_heads), &num_heads), "gi8b_s1 a10");
    l0_check_g8(zeKernelSetArgumentValue(z1, 11, sizeof(num_kv_heads), &num_kv_heads), "gi8b_s1 a11");
    l0_check_g8(zeKernelSetArgumentValue(z1, 12, sizeof(cache_rows), &cache_rows), "gi8b_s1 a12");
    l0_check_g8(zeKernelSetArgumentValue(z1, 13, sizeof(scale_log2e), &scale_log2e), "gi8b_s1 a13");
    l0_check_g8(zeKernelSetGroupSize(z1, 16u, 1, 1), "gi8b_s1 gs");
    ze_group_count_t d1{static_cast<uint32_t>(batch_size * num_kv_heads * kSplitK), 1, 1};
    l0_check_g8(zeCommandListAppendLaunchKernel(cl, z1, &d1, nullptr, 0, nullptr), "gi8b_s1 launch");
    l0_check_g8(zeCommandListAppendBarrier(cl, nullptr, 0, nullptr), "gi8b barrier");

    const int total_qh_i = static_cast<int>(total_qh);
    ze_kernel_handle_t z2 = get_or_load_g8<GlobalInt8Stage2Kernel>(
        actx, "muse_attn_gi8_s2", 6);
    l0_check_g8(zeKernelSetArgumentValue(z2, 0, sizeof(partial_o), &partial_o), "gi8b_s2 a0");
    l0_check_g8(zeKernelSetArgumentValue(z2, 1, sizeof(partial_m), &partial_m), "gi8b_s2 a1");
    l0_check_g8(zeKernelSetArgumentValue(z2, 2, sizeof(partial_l), &partial_l), "gi8b_s2 a2");
    l0_check_g8(zeKernelSetArgumentValue(z2, 3, sizeof(gate_ptr), &gate_ptr), "gi8b_s2 a3");
    l0_check_g8(zeKernelSetArgumentValue(z2, 4, sizeof(out_ptr), &out_ptr), "gi8b_s2 a4");
    l0_check_g8(zeKernelSetArgumentValue(z2, 5, sizeof(total_qh_i), &total_qh_i), "gi8b_s2 a5");
    l0_check_g8(zeKernelSetGroupSize(z2, GlobalInt8Stage2Kernel::kWg, 1, 1), "gi8b_s2 gs");
    const uint32_t wgs2 = static_cast<uint32_t>(
        (total_qh + GlobalInt8Stage2Kernel::kSgsPerWg - 1) / GlobalInt8Stage2Kernel::kSgsPerWg);
    ze_group_count_t d2{wgs2, 1, 1};
    l0_check_g8(zeCommandListAppendLaunchKernel(cl, z2, &d2, nullptr, 0, nullptr), "gi8b_s2 launch");
    return true;
}

} // namespace ops
