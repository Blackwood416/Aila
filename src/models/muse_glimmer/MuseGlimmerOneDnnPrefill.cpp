#include "MuseGlimmerOneDnnPrefill.hpp"
#include "../../base/EnvUtils.hpp"

#ifdef AILA_HAS_ONEDNN_PREFILL
#include <aurex/context.hpp>
#include <oneapi/dnnl/dnnl.hpp>
#include <oneapi/dnnl/dnnl_sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>

#include <chrono>
#include <cstdlib>
#include <cstdint>
#include <mutex>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace aila::muse {
namespace {

using bf16 = sycl::ext::oneapi::bfloat16;

int read_nonneg_int(const char* name, int default_value) {
#ifdef _WIN32
    char* value = nullptr;
    size_t len = 0;
    if (_dupenv_s(&value, &len, name) == 0 && value) {
        char* end = nullptr;
        const long parsed = std::strtol(value, &end, 10);
        const bool ok = (end != value) && (*end == '\0') && parsed >= 0;
        free(value);
        return ok ? static_cast<int>(parsed) : default_value;
    }
    if (value) free(value);
    return default_value;
#else
    const char* value = std::getenv(name);
    if (!value || *value == '\0') return default_value;
    char* end = nullptr;
    const long parsed = std::strtol(value, &end, 10);
    return (end != value && *end == '\0' && parsed >= 0) ? static_cast<int>(parsed) : default_value;
#endif
}

// Vectorized (16-byte) repack Aurex INT4Sym W[N, K/2] (hi = q_even+8, lo = q_odd+8)
// into oneDNN s4 format_tag::ba {K, N} (lo = q_even, hi = q_odd, two's complement [-8..7]).
// Exact identity: v = (((u >> 4) & 0x0F0F0F0Fu) | ((u << 4) & 0xF0F0F0F0u)) ^ 0x88888888u.
struct RepackAurexToOneDnnS4Vec4Kernel {
    const sycl::uint4* src;
    sycl::uint4* dst;
    size_t n_u4;
    void operator()(sycl::nd_item<1> it) const {
        const size_t idx = static_cast<size_t>(it.get_global_id(0));
        if (idx >= n_u4) return;
        const sycl::uint4 u = src[idx];
        dst[idx] = (((u >> 4u) & 0x0F0F0F0Fu) | ((u << 4u) & 0xF0F0F0F0u)) ^ 0x88888888u;
    }
};

struct RepackAurexToOneDnnS4Kernel {
    const uint32_t* src;
    uint32_t* dst;
    size_t n_u32;
    void operator()(sycl::nd_item<1> it) const {
        const size_t idx = static_cast<size_t>(it.get_global_id(0));
        if (idx >= n_u32) return;
        const uint32_t u = src[idx];
        dst[idx] = (((u >> 4) & 0x0F0F0F0Fu) | ((u << 4) & 0xF0F0F0F0u)) ^ 0x88888888u;
    }
};

// Transpose scales S[N, G] BF16 -> S_ab[G, N] BF16 (oneDNN format_tag::ab {K/64, N}).
struct TransposeScalesBf16Kernel {
    const bf16* src;
    bf16* dst;
    int N;
    int G;
    void operator()(sycl::nd_item<2> it) const {
        const int g = static_cast<int>(it.get_global_id(0));
        const int n = static_cast<int>(it.get_global_id(1));
        if (g >= G || n >= N) return;
        dst[static_cast<size_t>(g) * N + n] = src[static_cast<size_t>(n) * G + g];
    }
};

// Transpose scales S[N, G] BF16 -> S_ab[G, N] F32 (oneDNN format_tag::ab {K/64, N}).
// Passing F32 weight scales to oneDNN s8 x s4 avoids bf16->f32 conversion inside
// the inner GEMM loop (~1.24x faster on DG2 A770!).
struct TransposeScalesBf16ToF32Kernel {
    const bf16* src;
    float* dst;
    int N;
    int G;
    void operator()(sycl::nd_item<2> it) const {
        const int g = static_cast<int>(it.get_global_id(0));
        const int n = static_cast<int>(it.get_global_id(1));
        if (g >= G || n >= N) return;
        dst[static_cast<size_t>(g) * N + n] = static_cast<float>(src[static_cast<size_t>(n) * G + g]);
    }
};

// Single-pass GRF-cached dynamic per-token BF16 -> symmetric INT8 quantization.
// Keeps the row's vec<bf16,8> loads in registers (1 DRAM read instead of 2),
// finds row max using exact uint16 magnitude comparison, then quantizes in-register.
template <int MaxVec>
struct QuantBf16ToS8PerRowGrfKernel {
    const bf16* src;
    int8_t* dst;
    float* row_scales;
    int M;
    int K;
    void operator()(sycl::nd_item<1> it) const {
        const int m = static_cast<int>(it.get_group(0));
        if (m >= M) return;
        const int tid = static_cast<int>(it.get_local_id(0));
        const int lsize = static_cast<int>(it.get_local_range(0));
        const int k8 = K >> 3;
        const auto* row_in = reinterpret_cast<const sycl::vec<uint16_t, 8>*>(
            src + static_cast<size_t>(m) * K);
        auto* row_out = reinterpret_cast<sycl::vec<int8_t, 8>*>(
            dst + static_cast<size_t>(m) * K);

        sycl::vec<uint16_t, 8> regs[MaxVec];
        uint32_t local_max_u = 0u;
        #pragma unroll
        for (int s = 0; s < MaxVec; ++s) {
            const int i = tid + s * lsize;
            if (i < k8) {
                const sycl::vec<uint16_t, 8> v = row_in[i];
                regs[s] = v;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const uint32_t mag = static_cast<uint32_t>(v[j] & 0x7FFFu);
                    if (mag <= 0x7F7Fu && mag > local_max_u) local_max_u = mag;
                }
            }
        }
        const uint32_t rmax_u = sycl::reduce_over_group(it.get_group(), local_max_u, sycl::maximum<uint32_t>{});
        const float row_max = sycl::bit_cast<float>(rmax_u << 16);
        const float scale = (row_max > 0.0f) ? (row_max / 127.0f) : 1.0f;
        const float inv_scale = (row_max > 0.0f) ? (127.0f / row_max) : 0.0f;
        if (tid == 0) row_scales[m] = scale;

        #pragma unroll
        for (int s = 0; s < MaxVec; ++s) {
            const int i = tid + s * lsize;
            if (i < k8) {
                sycl::vec<int8_t, 8> qv;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float fv = sycl::bit_cast<float>(static_cast<uint32_t>(regs[s][j]) << 16);
                    int q = static_cast<int>(sycl::rint(fv * inv_scale));
                    if (q > 127) q = 127;
                    else if (q < -127) q = -127;
                    qv[j] = static_cast<int8_t>(q);
                }
                row_out[i] = qv;
            }
        }
    }
};

// Dynamic per-token BF16 -> symmetric INT8 quantization (fallback for K > 20480).
// Computes row_scale[m] = max_abs(row_m) / 127.0f for fused oneDNN binary_mul {M, 1} post-op.
// Expects K % 8 == 0 and 16-byte aligned src.
struct QuantBf16ToS8PerRowKernel {
    const bf16* src;
    int8_t* dst;
    float* row_scales;
    int M;
    int K;
    void operator()(sycl::nd_item<1> it) const {
        const int m = static_cast<int>(it.get_group(0));
        if (m >= M) return;
        const int tid = static_cast<int>(it.get_local_id(0));
        const int lsize = static_cast<int>(it.get_local_range(0));
        const int k8 = K >> 3;
        const auto* row_in = reinterpret_cast<const sycl::vec<bf16, 8>*>(
            src + static_cast<size_t>(m) * K);
        auto* row_out = reinterpret_cast<sycl::vec<int8_t, 8>*>(
            dst + static_cast<size_t>(m) * K);

        float local_max = 0.0f;
        for (int i = tid; i < k8; i += lsize) {
            const sycl::vec<bf16, 8> v = row_in[i];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float a = sycl::fabs(static_cast<float>(v[j]));
                if (a > local_max) local_max = a;
            }
        }
        const float row_max = sycl::reduce_over_group(it.get_group(), local_max, sycl::maximum<float>{});
        const float scale = (row_max > 0.0f) ? (row_max / 127.0f) : 1.0f;
        const float inv_scale = (row_max > 0.0f) ? (127.0f / row_max) : 0.0f;
        if (tid == 0) row_scales[m] = scale;

        for (int i = tid; i < k8; i += lsize) {
            const sycl::vec<bf16, 8> v = row_in[i];
            sycl::vec<int8_t, 8> qv;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int q = static_cast<int>(sycl::rint(static_cast<float>(v[j]) * inv_scale));
                if (q > 127) q = 127;
                else if (q < -127) q = -127;
                qv[j] = static_cast<int8_t>(q);
            }
            row_out[i] = qv;
        }
    }
};

// Dynamic per-group (G=64) BF16 -> symmetric INT8 quantization.
// 4 lanes per group (16 elems/lane = 2 x vec<bf16,8>), zero SLM, zero barriers.
struct QuantBf16ToS8PerGroup64Kernel {
    const bf16* src;
    int8_t* dst;
    float* grp_scales;
    int M;
    int NG; // K / 64
    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        const size_t gid = it.get_global_id(0);
        const size_t group_idx = gid >> 2;
        const size_t total_groups = static_cast<size_t>(M) * static_cast<size_t>(NG);
        if (group_idx >= total_groups) return;
        const int lane = static_cast<int>(gid & 3u);

        const size_t base8 = (group_idx << 3) + static_cast<size_t>(lane) * 2u;
        const auto* in8 = reinterpret_cast<const sycl::vec<bf16, 8>*>(src);
        auto* out8 = reinterpret_cast<sycl::vec<int8_t, 8>*>(dst);
        const sycl::vec<bf16, 8> v0 = in8[base8];
        const sycl::vec<bf16, 8> v1 = in8[base8 + 1];

        float lmax = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            lmax = sycl::fmax(lmax, sycl::fabs(static_cast<float>(v0[j])));
            lmax = sycl::fmax(lmax, sycl::fabs(static_cast<float>(v1[j])));
        }
        auto sg = it.get_sub_group();
        lmax = sycl::fmax(lmax, sycl::permute_group_by_xor(sg, lmax, 1u));
        lmax = sycl::fmax(lmax, sycl::permute_group_by_xor(sg, lmax, 2u));

        const float scale = (lmax > 0.0f) ? (lmax / 127.0f) : 1.0f;
        const float inv_scale = (lmax > 0.0f) ? (127.0f / lmax) : 0.0f;
        if (lane == 0) grp_scales[group_idx] = scale;

        sycl::vec<int8_t, 8> q0, q1;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int a = static_cast<int>(sycl::rint(static_cast<float>(v0[j]) * inv_scale));
            int b = static_cast<int>(sycl::rint(static_cast<float>(v1[j]) * inv_scale));
            q0[j] = static_cast<int8_t>(a > 127 ? 127 : (a < -127 ? -127 : a));
            q1[j] = static_cast<int8_t>(b > 127 ? 127 : (b < -127 ? -127 : b));
        }
        out8[base8] = q0;
        out8[base8 + 1] = q1;
    }
};

// Fused split_gate_up + silu(g)*u + per-token BF16 -> symmetric INT8 quantization.
// Reads [M, 2*FF] once, keeps float activations in GRFs (5 GRFs at MaxVec=5),
// finds row max, and writes [M, FF] int8 + [M] float scales directly.
template <int MaxVec>
struct QuantSwigluGateUpToS8PerRowGrfKernel {
    static constexpr float kLog2e = 1.4426950408889634f;
    const bf16* gate_up;
    int8_t* dst;
    float* row_scales;
    int M;
    int FF;
    void operator()(sycl::nd_item<1> it) const {
        const int m = static_cast<int>(it.get_group(0));
        if (m >= M) return;
        const int tid = static_cast<int>(it.get_local_id(0));
        const int lsize = static_cast<int>(it.get_local_range(0));
        const int ff8 = FF >> 3;
        const auto* g_in = reinterpret_cast<const sycl::vec<bf16, 8>*>(
            gate_up + static_cast<size_t>(m) * (2 * static_cast<size_t>(FF)));
        const auto* u_in = g_in + ff8;
        auto* row_out = reinterpret_cast<sycl::vec<int8_t, 8>*>(
            dst + static_cast<size_t>(m) * static_cast<size_t>(FF));

        sycl::vec<float, 8> regs[MaxVec];
        float local_max = 0.0f;
        #pragma unroll
        for (int s = 0; s < MaxVec; ++s) {
            const int i = tid + s * lsize;
            if (i < ff8) {
                const sycl::vec<bf16, 8> gv = g_in[i];
                const sycl::vec<bf16, 8> uv = u_in[i];
                sycl::vec<float, 8> fv;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float g = static_cast<float>(gv[j]);
                    const float u = static_cast<float>(uv[j]);
                    const float ex = sycl::native::exp2(sycl::fmin(-g * kLog2e, 88.0f));
                    const float val = (g / (1.0f + ex)) * u;
                    fv[j] = val;
                    local_max = sycl::fmax(local_max, sycl::fabs(val));
                }
                regs[s] = fv;
            }
        }
        const float row_max = sycl::reduce_over_group(it.get_group(), local_max, sycl::maximum<float>{});
        const float scale = (row_max > 0.0f) ? (row_max / 127.0f) : 1.0f;
        const float inv_scale = (row_max > 0.0f) ? (127.0f / row_max) : 0.0f;
        if (tid == 0) row_scales[m] = scale;

        #pragma unroll
        for (int s = 0; s < MaxVec; ++s) {
            const int i = tid + s * lsize;
            if (i < ff8) {
                sycl::vec<int8_t, 8> qv;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    int q = static_cast<int>(sycl::rint(regs[s][j] * inv_scale));
                    if (q > 127) q = 127;
                    else if (q < -127) q = -127;
                    qv[j] = static_cast<int8_t>(q);
                }
                row_out[i] = qv;
            }
        }
    }
};

// Fallback 2-pass fused split_gate_up + silu(g)*u + per-token INT8 quant (FF > 20480).
struct QuantSwigluGateUpToS8PerRowKernel {
    static constexpr float kLog2e = 1.4426950408889634f;
    const bf16* gate_up;
    int8_t* dst;
    float* row_scales;
    int M;
    int FF;
    void operator()(sycl::nd_item<1> it) const {
        const int m = static_cast<int>(it.get_group(0));
        if (m >= M) return;
        const int tid = static_cast<int>(it.get_local_id(0));
        const int lsize = static_cast<int>(it.get_local_range(0));
        const int ff8 = FF >> 3;
        const auto* g_in = reinterpret_cast<const sycl::vec<bf16, 8>*>(
            gate_up + static_cast<size_t>(m) * (2 * static_cast<size_t>(FF)));
        const auto* u_in = g_in + ff8;
        auto* row_out = reinterpret_cast<sycl::vec<int8_t, 8>*>(
            dst + static_cast<size_t>(m) * static_cast<size_t>(FF));

        float local_max = 0.0f;
        for (int i = tid; i < ff8; i += lsize) {
            const sycl::vec<bf16, 8> gv = g_in[i];
            const sycl::vec<bf16, 8> uv = u_in[i];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float g = static_cast<float>(gv[j]);
                const float u = static_cast<float>(uv[j]);
                const float ex = sycl::native::exp2(sycl::fmin(-g * kLog2e, 88.0f));
                const float val = (g / (1.0f + ex)) * u;
                local_max = sycl::fmax(local_max, sycl::fabs(val));
            }
        }
        const float row_max = sycl::reduce_over_group(it.get_group(), local_max, sycl::maximum<float>{});
        const float scale = (row_max > 0.0f) ? (row_max / 127.0f) : 1.0f;
        const float inv_scale = (row_max > 0.0f) ? (127.0f / row_max) : 0.0f;
        if (tid == 0) row_scales[m] = scale;

        for (int i = tid; i < ff8; i += lsize) {
            const sycl::vec<bf16, 8> gv = g_in[i];
            const sycl::vec<bf16, 8> uv = u_in[i];
            sycl::vec<int8_t, 8> qv;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float g = static_cast<float>(gv[j]);
                const float u = static_cast<float>(uv[j]);
                const float ex = sycl::native::exp2(sycl::fmin(-g * kLog2e, 88.0f));
                const float val = (g / (1.0f + ex)) * u;
                int q = static_cast<int>(sycl::rint(val * inv_scale));
                if (q > 127) q = 127;
                else if (q < -127) q = -127;
                qv[j] = static_cast<int8_t>(q);
            }
            row_out[i] = qv;
        }
    }
};

// Fused split_gate_up + silu(g)*u + per-group (G=64) BF16 -> symmetric INT8 quant.
// 4 lanes per group of 64 (16 elems/lane), zero SLM, zero barriers.
struct QuantSwigluGateUpToS8PerGroup64Kernel {
    static constexpr float kLog2e = 1.4426950408889634f;
    const bf16* gate_up;
    int8_t* dst;
    float* grp_scales;
    int M;
    int NG; // FF / 64
    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        const size_t gid = it.get_global_id(0);
        const size_t group_idx = gid >> 2;
        const size_t total_groups = static_cast<size_t>(M) * static_cast<size_t>(NG);
        if (group_idx >= total_groups) return;
        const int lane = static_cast<int>(gid & 3u);
        const size_t m = group_idx / static_cast<size_t>(NG);
        const size_t g_idx = group_idx - m * static_cast<size_t>(NG);
        const size_t ff8 = static_cast<size_t>(NG) << 3;
        const size_t src_base8 = (m * (ff8 << 1)) + (g_idx << 3) + static_cast<size_t>(lane) * 2u;
        const size_t dst_base8 = (group_idx << 3) + static_cast<size_t>(lane) * 2u;

        const auto* in8 = reinterpret_cast<const sycl::vec<bf16, 8>*>(gate_up);
        auto* out8 = reinterpret_cast<sycl::vec<int8_t, 8>*>(dst);
        const sycl::vec<bf16, 8> g0 = in8[src_base8];
        const sycl::vec<bf16, 8> g1 = in8[src_base8 + 1];
        const sycl::vec<bf16, 8> u0 = in8[src_base8 + ff8];
        const sycl::vec<bf16, 8> u1 = in8[src_base8 + ff8 + 1];

        sycl::vec<float, 8> f0, f1;
        float lmax = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float ga = static_cast<float>(g0[j]);
            const float ua = static_cast<float>(u0[j]);
            const float va = (ga / (1.0f + sycl::native::exp2(sycl::fmin(-ga * kLog2e, 88.0f)))) * ua;
            f0[j] = va;
            lmax = sycl::fmax(lmax, sycl::fabs(va));

            const float gb = static_cast<float>(g1[j]);
            const float ub = static_cast<float>(u1[j]);
            const float vb = (gb / (1.0f + sycl::native::exp2(sycl::fmin(-gb * kLog2e, 88.0f)))) * ub;
            f1[j] = vb;
            lmax = sycl::fmax(lmax, sycl::fabs(vb));
        }
        auto sg = it.get_sub_group();
        lmax = sycl::fmax(lmax, sycl::permute_group_by_xor(sg, lmax, 1u));
        lmax = sycl::fmax(lmax, sycl::permute_group_by_xor(sg, lmax, 2u));

        const float scale = (lmax > 0.0f) ? (lmax / 127.0f) : 1.0f;
        const float inv_scale = (lmax > 0.0f) ? (127.0f / lmax) : 0.0f;
        if (lane == 0) grp_scales[group_idx] = scale;

        sycl::vec<int8_t, 8> q0, q1;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int a = static_cast<int>(sycl::rint(f0[j] * inv_scale));
            int b = static_cast<int>(sycl::rint(f1[j] * inv_scale));
            q0[j] = static_cast<int8_t>(a > 127 ? 127 : (a < -127 ? -127 : a));
            q1[j] = static_cast<int8_t>(b > 127 ? 127 : (b < -127 ? -127 : b));
        }
        out8[dst_base8] = q0;
        out8[dst_base8 + 1] = q1;
    }
};

struct MatmulKey {
    int M, N, K, G, mode;
    bool operator==(const MatmulKey& o) const noexcept {
        return M == o.M && N == o.N && K == o.K && G == o.G && mode == o.mode;
    }
};

struct MatmulKeyHash {
    size_t operator()(const MatmulKey& k) const noexcept {
        size_t h = std::hash<int>{}(k.M);
        h ^= std::hash<int>{}(k.N) + 0x9e3779b9u + (h << 6) + (h >> 2);
        h ^= std::hash<int>{}(k.K) + 0x9e3779b9u + (h << 6) + (h >> 2);
        h ^= std::hash<int>{}(k.G) + 0x9e3779b9u + (h << 6) + (h >> 2);
        h ^= std::hash<int>{}(k.mode) + 0x9e3779b9u + (h << 6) + (h >> 2);
        return h;
    }
};

struct CachedMatmul {
    dnnl::matmul mm;
    dnnl::memory::desc sp_desc;
    dnnl::memory sm;
    dnnl::memory wm;
    dnnl::memory dm;
    dnnl::memory wsm;
    dnnl::memory ssm;
    dnnl::memory spm;
    bool has_ssm = false;
    bool has_spm = false;
    size_t sp_bytes = 0;
    std::unordered_map<int, dnnl::memory> args;
};

struct ScaleKey {
    const void* ptr;
    int N;
    int G;
    bool operator==(const ScaleKey& o) const noexcept {
        return ptr == o.ptr && N == o.N && G == o.G;
    }
};

struct ScaleKeyHash {
    size_t operator()(const ScaleKey& k) const noexcept {
        size_t h = std::hash<const void*>{}(k.ptr);
        h ^= std::hash<int>{}(k.N) + 0x9e3779b9u + (h << 6) + (h >> 2);
        h ^= std::hash<int>{}(k.G) + 0x9e3779b9u + (h << 6) + (h >> 2);
        return h;
    }
};

struct DeviceState {
    std::mutex mu;
    sycl::queue q;
    dnnl::engine eng;
    dnnl::stream strm;
    uint8_t* w_s4_scratch = nullptr;
    size_t w_s4_cap = 0;
    bf16* s_ab_scratch = nullptr;
    size_t s_ab_cap = 0;
    uint8_t* dnnl_scratch = nullptr;
    size_t dnnl_scratch_cap = 0;
    int8_t* src_s8_scratch = nullptr;
    size_t src_s8_cap = 0;
    float* src_scale_scratch = nullptr;
    size_t src_scale_cap = 0;
    // Last quantized activation metadata for explicit consecutive reuse (qkv -> attn_gate).
    bool last_q_valid = false;
    const void* last_q_src_ptr = nullptr;
    int last_q_M = 0;
    int last_q_K = 0;
    int last_q_mode = 0;
    // Cached pre-transposed BF16 scale tables [G, N] keyed by (scale ptr, N, G)
    // (BF16 mode) or F32 scale tables [G, N] (W4A8 mode).
    std::unordered_map<ScaleKey, bf16*, ScaleKeyHash> scale_cache;
    std::unordered_map<ScaleKey, float*, ScaleKeyHash> scale_cache_f32;
    std::unordered_map<MatmulKey, CachedMatmul, MatmulKeyHash> cache;

    explicit DeviceState(sycl::queue queue)
        : q(std::move(queue)),
          eng(dnnl::sycl_interop::make_engine(q.get_device(), q.get_context())),
          strm(dnnl::sycl_interop::make_stream(eng, q)) {}

    ~DeviceState() {
        try {
            if (w_s4_scratch || s_ab_scratch || dnnl_scratch || src_s8_scratch ||
                src_scale_scratch || !scale_cache.empty() || !scale_cache_f32.empty()) {
                q.wait();
            }
        } catch (...) {}
        if (w_s4_scratch) sycl::free(w_s4_scratch, q);
        if (s_ab_scratch) sycl::free(s_ab_scratch, q);
        if (dnnl_scratch) sycl::free(dnnl_scratch, q);
        if (src_s8_scratch) sycl::free(src_s8_scratch, q);
        if (src_scale_scratch) sycl::free(src_scale_scratch, q);
        for (auto& kv : scale_cache) sycl::free(kv.second, q);
        for (auto& kv : scale_cache_f32) sycl::free(kv.second, q);
    }

    bf16* get_or_transpose_scales(const void* src_ptr, int N, int G) {
        const ScaleKey key{src_ptr, N, G};
        auto it = scale_cache.find(key);
        if (it != scale_cache.end()) return it->second;
        const size_t s_elems = static_cast<size_t>(N) * static_cast<size_t>(G);
        bf16* dst = sycl::aligned_alloc_device<bf16>(64, s_elems, q);
        const size_t gg = static_cast<size_t>((G + 15) / 16) * 16;
        const size_t nn = static_cast<size_t>((N + 15) / 16) * 16;
        q.parallel_for(sycl::nd_range<2>(sycl::range<2>(gg, nn), sycl::range<2>(16, 16)),
                       TransposeScalesBf16Kernel{
                           reinterpret_cast<const bf16*>(src_ptr), dst, N, G});
        scale_cache.emplace(key, dst);
        return dst;
    }

    float* get_or_transpose_scales_f32(const void* src_ptr, int N, int G) {
        const ScaleKey key{src_ptr, N, G};
        auto it = scale_cache_f32.find(key);
        if (it != scale_cache_f32.end()) return it->second;
        const size_t s_elems = static_cast<size_t>(N) * static_cast<size_t>(G);
        float* dst = sycl::aligned_alloc_device<float>(64, s_elems, q);
        const size_t gg = static_cast<size_t>((G + 15) / 16) * 16;
        const size_t nn = static_cast<size_t>((N + 15) / 16) * 16;
        q.parallel_for(sycl::nd_range<2>(sycl::range<2>(gg, nn), sycl::range<2>(16, 16)),
                       TransposeScalesBf16ToF32Kernel{
                           reinterpret_cast<const bf16*>(src_ptr), dst, N, G});
        scale_cache_f32.emplace(key, dst);
        return dst;
    }

    void ensure_scratch(size_t w_bytes, size_t s_elems, size_t sp_bytes = 0,
                        size_t s8_bytes = 0, size_t ss_elems = 0) {
        if (w_bytes <= w_s4_cap && s_elems <= s_ab_cap && sp_bytes <= dnnl_scratch_cap &&
            s8_bytes <= src_s8_cap && ss_elems <= src_scale_cap) return;
        // Never free USM scratch while async Repack/Transpose/matmul kernels
        // submitted earlier on this queue may still reference it (causes WDDM
        // GPU page fault / TDR / display reset).
        q.wait();
        if (w_bytes > w_s4_cap) {
            if (w_s4_scratch) sycl::free(w_s4_scratch, q);
            w_s4_scratch = nullptr;
            w_s4_cap = 0;
            w_s4_scratch = sycl::aligned_alloc_device<uint8_t>(64, w_bytes, q);
            w_s4_cap = w_bytes;
        }
        if (s_elems > s_ab_cap) {
            if (s_ab_scratch) sycl::free(s_ab_scratch, q);
            s_ab_scratch = nullptr;
            s_ab_cap = 0;
            s_ab_scratch = sycl::aligned_alloc_device<bf16>(64, s_elems, q);
            s_ab_cap = s_elems;
        }
        if (sp_bytes > dnnl_scratch_cap) {
            if (dnnl_scratch) sycl::free(dnnl_scratch, q);
            dnnl_scratch = nullptr;
            dnnl_scratch_cap = 0;
            dnnl_scratch = sycl::aligned_alloc_device<uint8_t>(64, sp_bytes, q);
            dnnl_scratch_cap = sp_bytes;
        }
        if (s8_bytes > src_s8_cap) {
            last_q_valid = false;
            if (src_s8_scratch) sycl::free(src_s8_scratch, q);
            src_s8_scratch = nullptr;
            src_s8_cap = 0;
            src_s8_scratch = sycl::aligned_alloc_device<int8_t>(64, s8_bytes, q);
            src_s8_cap = s8_bytes;
        }
        if (ss_elems > src_scale_cap) {
            last_q_valid = false;
            if (src_scale_scratch) sycl::free(src_scale_scratch, q);
            src_scale_scratch = nullptr;
            src_scale_cap = 0;
            src_scale_scratch = sycl::aligned_alloc_device<float>(64, ss_elems, q);
            src_scale_cap = ss_elems;
        }
    }

    static bool m1_bf16_scales() noexcept {
        static const bool s_v = aila::env::read_flag("AILA_MUSE_ONEDNN_M1_BF16_SCALES", false);
        return s_v;
    }

    CachedMatmul& get_matmul(int M, int N, int K, int G, int mode) {
        const MatmulKey key{M, N, K, G, mode};
        auto it = cache.find(key);
        if (it != cache.end()) return it->second;
        const int NG = K / G;
        const bool use_bf16_wsc = (mode == 0) || (mode == 1 && m1_bf16_scales());
        const auto src_dt = (mode == 0) ? dnnl::memory::data_type::bf16 : dnnl::memory::data_type::s8;
        const auto wsc_dt = use_bf16_wsc ? dnnl::memory::data_type::bf16 : dnnl::memory::data_type::f32;
        auto src_md = dnnl::memory::desc({M, K}, src_dt, dnnl::memory::format_tag::ab);
        auto wei_md = dnnl::memory::desc({K, N}, dnnl::memory::data_type::s4, dnnl::memory::format_tag::ba);
        auto dst_md = dnnl::memory::desc({M, N}, dnnl::memory::data_type::bf16, dnnl::memory::format_tag::ab);
        auto ws_md  = dnnl::memory::desc({NG, N}, wsc_dt, dnnl::memory::format_tag::ab);
        dnnl::primitive_attr attr;
        attr.set_scratchpad_mode(dnnl::scratchpad_mode::user);
        if (mode == 0) {
            attr.set_scales(DNNL_ARG_WEIGHTS, (1 << 0) | (1 << 1), {G, 1}, dnnl::memory::data_type::bf16);
            attr.set_fpmath_mode(dnnl::fpmath_mode::bf16, true);
        } else if (mode == 1) {
            // Fast W4A8: bf16/f32 weight scales + no src scales inside inner loop + fused {M,1} binary_mul!
            attr.set_scales(DNNL_ARG_WEIGHTS, (1 << 0) | (1 << 1), {G, 1}, wsc_dt);
            auto rs_md = dnnl::memory::desc({M, 1}, dnnl::memory::data_type::f32, dnnl::memory::format_tag::ab);
            dnnl::post_ops po;
            po.append_binary(dnnl::algorithm::binary_mul, rs_md);
            attr.set_post_ops(po);
        } else {
            // Per-group (G=64) W4A8: f32 weight + f32 src scales.
            attr.set_scales(DNNL_ARG_WEIGHTS, (1 << 0) | (1 << 1), {G, 1}, dnnl::memory::data_type::f32);
            attr.set_scales(DNNL_ARG_SRC, (1 << 0) | (1 << 1), {1, G}, dnnl::memory::data_type::f32);
        }
        auto pd = dnnl::matmul::primitive_desc(eng, src_md, wei_md, dst_md, attr);
        CachedMatmul entry;
        entry.mm = dnnl::matmul(pd);
        entry.sp_desc = pd.scratchpad_desc();
        entry.sp_bytes = entry.sp_desc.get_size();
        entry.sm = dnnl::memory(src_md, eng, nullptr);
        entry.wm = dnnl::memory(wei_md, eng, nullptr);
        entry.dm = dnnl::memory(dst_md, eng, nullptr);
        entry.wsm = dnnl::memory(ws_md, eng, nullptr);
        entry.args.emplace(DNNL_ARG_SRC, entry.sm);
        entry.args.emplace(DNNL_ARG_WEIGHTS, entry.wm);
        entry.args.emplace(DNNL_ARG_DST, entry.dm);
        entry.args.emplace(DNNL_ARG_ATTR_SCALES | DNNL_ARG_WEIGHTS, entry.wsm);
        if (mode == 1) {
            auto rs_md = dnnl::memory::desc({M, 1}, dnnl::memory::data_type::f32, dnnl::memory::format_tag::ab);
            entry.ssm = dnnl::memory(rs_md, eng, nullptr);
            entry.has_ssm = true;
            entry.args.emplace(DNNL_ARG_ATTR_MULTIPLE_POST_OP(0) | DNNL_ARG_SRC_1, entry.ssm);
        } else if (mode == 2) {
            auto ss_md = dnnl::memory::desc({M, NG}, dnnl::memory::data_type::f32, dnnl::memory::format_tag::ab);
            entry.ssm = dnnl::memory(ss_md, eng, nullptr);
            entry.has_ssm = true;
            entry.args.emplace(DNNL_ARG_ATTR_SCALES | DNNL_ARG_SRC, entry.ssm);
        }
        if (entry.sp_bytes > 0) {
            entry.spm = dnnl::memory(entry.sp_desc, eng, nullptr);
            entry.has_spm = true;
            entry.args.emplace(DNNL_ARG_SCRATCHPAD, entry.spm);
        }
        return cache.emplace(key, std::move(entry)).first->second;
    }
};

std::mutex g_onednn_mu;
std::unordered_map<ze_device_handle_t, std::unique_ptr<DeviceState>> g_states;

DeviceState& get_state(Context& ctx) {
    const ze_device_handle_t dev = ctx.aurex().ze_device();
    const sycl::queue& q = ctx.queue();
    std::lock_guard<std::mutex> lk(g_onednn_mu);
    auto it = g_states.find(dev);
    if (it != g_states.end()) {
        if (it->second->q == q) return *it->second;
        // Queue/context changed (e.g. reload or new shared_ctx): drain old
        // queue before replacing engine/stream/scratch bound to it.
        std::lock_guard<std::mutex> slk(it->second->mu);
        try { it->second->q.wait(); } catch (...) {}
        it->second = std::make_unique<DeviceState>(q);
        return *it->second;
    }
    auto st = std::make_unique<DeviceState>(q);
    DeviceState& ref = *st;
    g_states.emplace(dev, std::move(st));
    return ref;
}

} // namespace

bool onednn_int4sym_prefill_enabled() noexcept {
    static const bool s_en = aila::env::read_flag("AILA_MUSE_ONEDNN_PREFILL", true);
    return s_en;
}

bool onednn_s4_inplace_enabled() noexcept {
    static const bool s_en = aila::env::read_flag("AILA_MUSE_ONEDNN_S4_INPLACE", true);
    return onednn_int4sym_prefill_enabled() && s_en;
}

int onednn_w4a8_mode() noexcept {
    static const int s_mode = []() {
        const int v = read_nonneg_int("AILA_MUSE_ONEDNN_W4A8", 1);
        return (v >= 0 && v <= 3) ? v : 0;
    }();
    return onednn_int4sym_prefill_enabled() ? s_mode : 0;
}

bool repack_aurex_to_onednn_s4_inplace(
    Context& ctx,
    Tensor& w_packed,
    int out_features,
    int in_features) {
    if (!w_packed.valid() || (in_features & 1) != 0 || out_features <= 0 || in_features <= 0) {
        return false;
    }
    const size_t w_bytes = static_cast<size_t>(out_features) * static_cast<size_t>(in_features / 2);
    if (w_bytes == 0 || (w_bytes & 3u) != 0) return false;
    auto& q = ctx.queue();
    void* ptr = w_packed.data();
    const auto addr = reinterpret_cast<std::uintptr_t>(ptr);
    if ((w_bytes & 15u) == 0 && (addr & 15u) == 0) {
        const size_t n_u4 = w_bytes >> 4;
        const size_t wg1 = 256;
        const size_t g1 = ((n_u4 + wg1 - 1) / wg1) * wg1;
        q.parallel_for(sycl::nd_range<1>(g1, wg1),
                       RepackAurexToOneDnnS4Vec4Kernel{
                           reinterpret_cast<const sycl::uint4*>(ptr),
                           reinterpret_cast<sycl::uint4*>(ptr),
                           n_u4});
    } else {
        const size_t n_u32 = w_bytes >> 2;
        const size_t wg1 = 256;
        const size_t g1 = ((n_u32 + wg1 - 1) / wg1) * wg1;
        q.parallel_for(sycl::nd_range<1>(g1, wg1),
                       RepackAurexToOneDnnS4Kernel{
                           reinterpret_cast<const uint32_t*>(ptr),
                           reinterpret_cast<uint32_t*>(ptr),
                           n_u32});
    }
    return true;
}

bool try_onednn_int4sym_prefill(
    Context& ctx,
    const Tensor& in_bf16,
    const Tensor& w_packed_aurex,
    const Tensor& scales_bf16,
    Tensor& out_bf16,
    int rows,
    int out_features,
    int in_features,
    int group_size,
    bool w_is_s4_ba,
    bool reuse_quantized_src) {
    if (!onednn_int4sym_prefill_enabled()) return false;
    if (rows < 64 || group_size != 64) return false;
    if ((in_features % 64) != 0 || (out_features % 16) != 0) return false;
    if (in_bf16.dtype() != aila::DType::bf16 || out_bf16.dtype() != aila::DType::bf16) return false;
    if (scales_bf16.dtype() != aila::DType::bf16) return false;

    const int M = rows;
    const int N = out_features;
    const int K = in_features;
    const int G = K / group_size;
    const size_t w_bytes = static_cast<size_t>(N) * static_cast<size_t>(K / 2);
    const size_t s_elems = static_cast<size_t>(N) * static_cast<size_t>(G);
    if ((w_bytes & 3u) != 0) return false;

    int mode = onednn_w4a8_mode();
    if (mode == 3) {
        // Hybrid: per-token on normalized hidden-dim inputs (qkv/gate/mlp_gu),
        // per-group64 on post-attn / SwiGLU outputs (o_proj/mlp_down).
        mode = (K == 6656) ? 1 : 2;
    }
    if (mode != 0 && (reinterpret_cast<std::uintptr_t>(in_bf16.data()) & 15u) != 0) {
        mode = 0; // vec<bf16,8> quant requires 16B alignment
    }
    const size_t s8_bytes = (mode != 0) ? (static_cast<size_t>(M) * static_cast<size_t>(K)) : 0u;
    const size_t ss_elems = (mode == 1) ? static_cast<size_t>(M)
                          : (mode == 2) ? (static_cast<size_t>(M) * static_cast<size_t>(G))
                                        : 0u;

    auto& st = get_state(ctx);
    std::lock_guard<std::mutex> slk(st.mu);
    // G7: avoid oneDNN's ~200+ ms cold-JIT spike on uncached odd small tails
    // (e.g. M=372 from a 4212-token prompt chunked by 768) by routing them to
    // Aurex AOT kernels. Override with AILA_MUSE_ONEDNN_TAIL_MIN_M (0 = disable).
    static const int tail_min_m = read_nonneg_int("AILA_MUSE_ONEDNN_TAIL_MIN_M", 384);
    if (tail_min_m > 0 && M < tail_min_m && (M & 63) != 0) {
        const MatmulKey key{M, N, K, group_size, mode};
        if (st.cache.find(key) == st.cache.end()) {
            return false;
        }
    }
    auto& entry = st.get_matmul(M, N, K, group_size, mode);
    const size_t sp_bytes = entry.sp_bytes;
    st.ensure_scratch(w_is_s4_ba ? 0u : w_bytes, mode == 0 ? s_elems : 0u, sp_bytes, s8_bytes, ss_elems);
    auto& q = ctx.queue();

    // 1. Repack Aurex INT4Sym -> oneDNN s4 (skipped completely when already s4_ba!).
    void* wei_ptr = const_cast<void*>(w_packed_aurex.data());
    if (!w_is_s4_ba) {
        wei_ptr = st.w_s4_scratch;
        const auto w_addr = reinterpret_cast<std::uintptr_t>(w_packed_aurex.data());
        if ((w_bytes & 15u) == 0 && (w_addr & 15u) == 0) {
            const size_t n_u4 = w_bytes >> 4;
            const size_t wg1 = 256;
            const size_t g1 = ((n_u4 + wg1 - 1) / wg1) * wg1;
            q.parallel_for(sycl::nd_range<1>(g1, wg1),
                           RepackAurexToOneDnnS4Vec4Kernel{
                               reinterpret_cast<const sycl::uint4*>(w_packed_aurex.data()),
                               reinterpret_cast<sycl::uint4*>(st.w_s4_scratch),
                               n_u4});
        } else {
            const size_t n_u32 = w_bytes >> 2;
            const size_t wg1 = 256;
            const size_t g1 = ((n_u32 + wg1 - 1) / wg1) * wg1;
            q.parallel_for(sycl::nd_range<1>(g1, wg1),
                           RepackAurexToOneDnnS4Kernel{
                               reinterpret_cast<const uint32_t*>(w_packed_aurex.data()),
                               reinterpret_cast<uint32_t*>(st.w_s4_scratch),
                               n_u32});
        }
    }

    // 2. Cached pre-transposed scales [N, G] -> [G, N] (BF16 for mode 0 or m1_bf16_scales, else F32).
    const bool use_bf16_wsc = (mode == 0) || (mode == 1 && DeviceState::m1_bf16_scales());
    void* scales_ptr = use_bf16_wsc
        ? static_cast<void*>(st.get_or_transpose_scales(scales_bf16.data(), N, G))
        : static_cast<void*>(st.get_or_transpose_scales_f32(scales_bf16.data(), N, G));

    // 2b. Optional dynamic BF16 -> INT8 activation quantization (reuses consecutive qkv -> attn_gate).
    const bool can_reuse = (mode != 0) && reuse_quantized_src && st.last_q_valid &&
                           st.last_q_src_ptr == in_bf16.data() &&
                           st.last_q_M == M && st.last_q_K == K && st.last_q_mode == mode;
    if (mode != 0 && !can_reuse) {
        if (mode == 1) {
            const size_t wg = 256;
            const int k8 = K >> 3;
            if (k8 <= 2 * 256) {
                q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(M) * wg, wg),
                               QuantBf16ToS8PerRowGrfKernel<2>{
                                   reinterpret_cast<const bf16*>(in_bf16.data()),
                                   st.src_s8_scratch, st.src_scale_scratch, M, K});
            } else if (k8 <= 4 * 256) {
                q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(M) * wg, wg),
                               QuantBf16ToS8PerRowGrfKernel<4>{
                                   reinterpret_cast<const bf16*>(in_bf16.data()),
                                   st.src_s8_scratch, st.src_scale_scratch, M, K});
            } else if (k8 <= 5 * 512) {
                const size_t wg512 = 512;
                q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(M) * wg512, wg512),
                               QuantBf16ToS8PerRowGrfKernel<5>{
                                   reinterpret_cast<const bf16*>(in_bf16.data()),
                                   st.src_s8_scratch, st.src_scale_scratch, M, K});
            } else {
                q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(M) * wg, wg),
                               QuantBf16ToS8PerRowKernel{
                                   reinterpret_cast<const bf16*>(in_bf16.data()),
                                   st.src_s8_scratch, st.src_scale_scratch, M, K});
            }
        } else {
            const size_t total_lanes = static_cast<size_t>(M) * static_cast<size_t>(G) * 4u;
            const size_t wg = 256;
            const size_t g1 = ((total_lanes + wg - 1) / wg) * wg;
            q.parallel_for(sycl::nd_range<1>(g1, wg),
                           QuantBf16ToS8PerGroup64Kernel{
                               reinterpret_cast<const bf16*>(in_bf16.data()),
                               st.src_s8_scratch,
                               st.src_scale_scratch,
                               M, G});
        }
        st.last_q_valid = true;
        st.last_q_src_ptr = in_bf16.data();
        st.last_q_M = M;
        st.last_q_K = K;
        st.last_q_mode = mode;
    }

    // 3. Execute cached oneDNN matmul with zero per-call heap allocations.
    entry.sm.set_data_handle((mode == 0) ? const_cast<void*>(in_bf16.data())
                                         : static_cast<void*>(st.src_s8_scratch));
    entry.wm.set_data_handle(wei_ptr);
    entry.dm.set_data_handle(out_bf16.data());
    entry.wsm.set_data_handle(scales_ptr);
    if (entry.has_ssm) entry.ssm.set_data_handle(st.src_scale_scratch);
    if (entry.has_spm) entry.spm.set_data_handle(st.dnnl_scratch);
    entry.mm.execute(st.strm, entry.args);
    return true;
}

bool try_onednn_int4sym_verify_batch(
    Context& ctx,
    const Tensor& in_bf16,
    const Tensor& w_packed_aurex,
    const Tensor& scales_bf16,
    Tensor& out_bf16,
    int rows,
    int out_features,
    int in_features,
    int group_size,
    bool w_is_s4_ba,
    int forced_mode,
    bool reuse_quantized_src) {
    if (!onednn_int4sym_prefill_enabled()) return false;
    if (rows < 16 || rows > 128 || group_size != 64) return false;
    if ((in_features % 64) != 0 || (out_features % 16) != 0) return false;
    if (in_bf16.dtype() != aila::DType::bf16 || out_bf16.dtype() != aila::DType::bf16) return false;
    if (scales_bf16.dtype() != aila::DType::bf16) return false;

    const int M = rows;
    const int N = out_features;
    const int K = in_features;
    const int G = K / group_size;
    const size_t w_bytes = static_cast<size_t>(N) * static_cast<size_t>(K / 2);
    const size_t s_elems = static_cast<size_t>(N) * static_cast<size_t>(G);
    if ((w_bytes & 3u) != 0) return false;

    int mode = (forced_mode == 1) ? 1 : 0;
    if (mode != 0 && (reinterpret_cast<std::uintptr_t>(in_bf16.data()) & 15u) != 0) {
        mode = 0;
    }
    const size_t s8_bytes = (mode != 0) ? (static_cast<size_t>(M) * static_cast<size_t>(K)) : 0u;
    const size_t ss_elems = (mode == 1) ? static_cast<size_t>(M) : 0u;

    auto& st = get_state(ctx);
    std::lock_guard<std::mutex> slk(st.mu);
    auto& entry = st.get_matmul(M, N, K, group_size, mode);
    st.ensure_scratch(w_is_s4_ba ? 0u : w_bytes, mode == 0 ? s_elems : 0u, entry.sp_bytes, s8_bytes, ss_elems);
    auto& q = ctx.queue();

    void* wei_ptr = const_cast<void*>(w_packed_aurex.data());
    if (!w_is_s4_ba) {
        wei_ptr = st.w_s4_scratch;
        const auto w_addr = reinterpret_cast<std::uintptr_t>(w_packed_aurex.data());
        if ((w_bytes & 15u) == 0 && (w_addr & 15u) == 0) {
            const size_t n_u4 = w_bytes >> 4;
            const size_t wg1 = 256;
            const size_t g1 = ((n_u4 + wg1 - 1) / wg1) * wg1;
            q.parallel_for(sycl::nd_range<1>(g1, wg1),
                           RepackAurexToOneDnnS4Vec4Kernel{
                               reinterpret_cast<const sycl::uint4*>(w_packed_aurex.data()),
                               reinterpret_cast<sycl::uint4*>(st.w_s4_scratch),
                               n_u4});
        } else {
            const size_t n_u32 = w_bytes >> 2;
            const size_t wg1 = 256;
            const size_t g1 = ((n_u32 + wg1 - 1) / wg1) * wg1;
            q.parallel_for(sycl::nd_range<1>(g1, wg1),
                           RepackAurexToOneDnnS4Kernel{
                               reinterpret_cast<const uint32_t*>(w_packed_aurex.data()),
                               reinterpret_cast<uint32_t*>(st.w_s4_scratch),
                               n_u32});
        }
    }

    const bool use_bf16_wsc_vb = (mode == 0) || (mode == 1 && DeviceState::m1_bf16_scales());
    void* scales_ptr = use_bf16_wsc_vb
        ? static_cast<void*>(st.get_or_transpose_scales(scales_bf16.data(), N, G))
        : static_cast<void*>(st.get_or_transpose_scales_f32(scales_bf16.data(), N, G));

    const bool can_reuse = (mode != 0) && reuse_quantized_src && st.last_q_valid &&
                           st.last_q_src_ptr == in_bf16.data() &&
                           st.last_q_M == M && st.last_q_K == K && st.last_q_mode == mode;
    if (mode != 0 && !can_reuse) {
        const size_t wg = 256;
        const int k8 = K >> 3;
        if (k8 <= 2 * 256) {
            q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(M) * wg, wg),
                           QuantBf16ToS8PerRowGrfKernel<2>{
                               reinterpret_cast<const bf16*>(in_bf16.data()),
                               st.src_s8_scratch, st.src_scale_scratch, M, K});
        } else if (k8 <= 4 * 256) {
            q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(M) * wg, wg),
                           QuantBf16ToS8PerRowGrfKernel<4>{
                               reinterpret_cast<const bf16*>(in_bf16.data()),
                               st.src_s8_scratch, st.src_scale_scratch, M, K});
        } else if (k8 <= 5 * 512) {
            const size_t wg512 = 512;
            q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(M) * wg512, wg512),
                           QuantBf16ToS8PerRowGrfKernel<5>{
                               reinterpret_cast<const bf16*>(in_bf16.data()),
                               st.src_s8_scratch, st.src_scale_scratch, M, K});
        } else {
            q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(M) * wg, wg),
                           QuantBf16ToS8PerRowKernel{
                               reinterpret_cast<const bf16*>(in_bf16.data()),
                               st.src_s8_scratch, st.src_scale_scratch, M, K});
        }
        st.last_q_valid = true;
        st.last_q_src_ptr = in_bf16.data();
        st.last_q_M = M;
        st.last_q_K = K;
        st.last_q_mode = mode;
    }

    entry.sm.set_data_handle((mode == 0) ? const_cast<void*>(in_bf16.data())
                                         : static_cast<void*>(st.src_s8_scratch));
    entry.wm.set_data_handle(wei_ptr);
    entry.dm.set_data_handle(out_bf16.data());
    entry.wsm.set_data_handle(scales_ptr);
    if (entry.has_ssm) entry.ssm.set_data_handle(st.src_scale_scratch);
    if (entry.has_spm) entry.spm.set_data_handle(st.dnnl_scratch);
    entry.mm.execute(st.strm, entry.args);
    return true;
}

bool try_onednn_int4sym_swiglu_down_prefill(
    Context& ctx,
    const Tensor& gate_up_bf16,
    const Tensor& w_packed_aurex,
    const Tensor& scales_bf16,
    Tensor& out_bf16,
    int rows,
    int out_features,
    int ff_dim,
    int group_size,
    bool w_is_s4_ba,
    bool allow_small_m) {
    static const bool s_en = aila::env::read_flag("AILA_MUSE_FUSED_SWIGLU_QUANT", true);
    if (!s_en || !onednn_int4sym_prefill_enabled()) return false;
    if ((allow_small_m ? (rows < 16) : (rows < 64)) || group_size != 64) return false;
    if ((ff_dim % 64) != 0 || (out_features % 16) != 0) return false;
    if (gate_up_bf16.dtype() != aila::DType::bf16 || out_bf16.dtype() != aila::DType::bf16) return false;
    if (scales_bf16.dtype() != aila::DType::bf16) return false;
    if ((reinterpret_cast<std::uintptr_t>(gate_up_bf16.data()) & 15u) != 0) return false;

    int mode = allow_small_m ? 1 : onednn_w4a8_mode();
    if (mode == 3) mode = (ff_dim == 6656) ? 1 : 2;
    if (mode != 1 && mode != 2) return false;

    const int M = rows;
    const int N = out_features;
    const int K = ff_dim;
    const int G = K / group_size;
    const size_t w_bytes = static_cast<size_t>(N) * static_cast<size_t>(K / 2);
    if ((w_bytes & 3u) != 0) return false;
    const size_t s8_bytes = static_cast<size_t>(M) * static_cast<size_t>(K);
    const size_t ss_elems = (mode == 1) ? static_cast<size_t>(M)
                                        : (static_cast<size_t>(M) * static_cast<size_t>(G));

    auto& st = get_state(ctx);
    std::lock_guard<std::mutex> slk(st.mu);
    // G7: avoid oneDNN's ~200+ ms cold-JIT spike on uncached odd small tails
    // (e.g. M=372 from a 4212-token prompt chunked by 768) by routing them to
    // Aurex AOT kernels. Override with AILA_MUSE_ONEDNN_TAIL_MIN_M (0 = disable).
    static const int tail_min_m = read_nonneg_int("AILA_MUSE_ONEDNN_TAIL_MIN_M", 384);
    if (!allow_small_m && tail_min_m > 0 && M < tail_min_m && (M & 63) != 0) {
        const MatmulKey key{M, N, K, group_size, mode};
        if (st.cache.find(key) == st.cache.end()) {
            return false;
        }
    }
    auto& entry = st.get_matmul(M, N, K, group_size, mode);
    st.ensure_scratch(w_is_s4_ba ? 0u : w_bytes, 0u, entry.sp_bytes, s8_bytes, ss_elems);
    auto& q = ctx.queue();

    void* wei_ptr = const_cast<void*>(w_packed_aurex.data());
    if (!w_is_s4_ba) {
        wei_ptr = st.w_s4_scratch;
        const auto w_addr = reinterpret_cast<std::uintptr_t>(w_packed_aurex.data());
        if ((w_bytes & 15u) == 0 && (w_addr & 15u) == 0) {
            const size_t n_u4 = w_bytes >> 4;
            const size_t wg1 = 256;
            const size_t g1 = ((n_u4 + wg1 - 1) / wg1) * wg1;
            q.parallel_for(sycl::nd_range<1>(g1, wg1),
                           RepackAurexToOneDnnS4Vec4Kernel{
                               reinterpret_cast<const sycl::uint4*>(w_packed_aurex.data()),
                               reinterpret_cast<sycl::uint4*>(st.w_s4_scratch),
                               n_u4});
        } else {
            const size_t n_u32 = w_bytes >> 2;
            const size_t wg1 = 256;
            const size_t g1 = ((n_u32 + wg1 - 1) / wg1) * wg1;
            q.parallel_for(sycl::nd_range<1>(g1, wg1),
                           RepackAurexToOneDnnS4Kernel{
                               reinterpret_cast<const uint32_t*>(w_packed_aurex.data()),
                               reinterpret_cast<uint32_t*>(st.w_s4_scratch),
                               n_u32});
        }
    }

    void* scales_ptr = (mode == 1 && DeviceState::m1_bf16_scales())
        ? static_cast<void*>(st.get_or_transpose_scales(scales_bf16.data(), N, G))
        : static_cast<void*>(st.get_or_transpose_scales_f32(scales_bf16.data(), N, G));

    // Fused split_gate_up + silu(g)*u + dynamic INT8 quant directly into src_s8_scratch.
    if (mode == 1) {
        const size_t wg = 256;
        const int ff8 = K >> 3;
        if (ff8 <= 2 * 256) {
            q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(M) * wg, wg),
                           QuantSwigluGateUpToS8PerRowGrfKernel<2>{
                               reinterpret_cast<const bf16*>(gate_up_bf16.data()),
                               st.src_s8_scratch, st.src_scale_scratch, M, K});
        } else if (ff8 <= 4 * 256) {
            q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(M) * wg, wg),
                           QuantSwigluGateUpToS8PerRowGrfKernel<4>{
                               reinterpret_cast<const bf16*>(gate_up_bf16.data()),
                               st.src_s8_scratch, st.src_scale_scratch, M, K});
        } else if (ff8 <= 5 * 512) {
            const size_t wg512 = 512;
            q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(M) * wg512, wg512),
                           QuantSwigluGateUpToS8PerRowGrfKernel<5>{
                               reinterpret_cast<const bf16*>(gate_up_bf16.data()),
                               st.src_s8_scratch, st.src_scale_scratch, M, K});
        } else {
            q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(M) * wg, wg),
                           QuantSwigluGateUpToS8PerRowKernel{
                               reinterpret_cast<const bf16*>(gate_up_bf16.data()),
                               st.src_s8_scratch, st.src_scale_scratch, M, K});
        }
    } else {
        const size_t total_lanes = static_cast<size_t>(M) * static_cast<size_t>(G) * 4u;
        const size_t wg = 256;
        const size_t g1 = ((total_lanes + wg - 1) / wg) * wg;
        q.parallel_for(sycl::nd_range<1>(g1, wg),
                       QuantSwigluGateUpToS8PerGroup64Kernel{
                           reinterpret_cast<const bf16*>(gate_up_bf16.data()),
                           st.src_s8_scratch, st.src_scale_scratch, M, G});
    }
    st.last_q_valid = false;

    entry.sm.set_data_handle(static_cast<void*>(st.src_s8_scratch));
    entry.wm.set_data_handle(wei_ptr);
    entry.dm.set_data_handle(out_bf16.data());
    entry.wsm.set_data_handle(scales_ptr);
    if (entry.has_ssm) entry.ssm.set_data_handle(st.src_scale_scratch);
    if (entry.has_spm) entry.spm.set_data_handle(st.dnnl_scratch);
    entry.mm.execute(st.strm, entry.args);
    return true;
}

} // namespace aila::muse

#else

namespace aila::muse {

bool onednn_int4sym_prefill_enabled() noexcept { return false; }
bool onednn_s4_inplace_enabled() noexcept { return false; }
int onednn_w4a8_mode() noexcept { return 0; }
bool repack_aurex_to_onednn_s4_inplace(Context&, Tensor&, int, int) { return false; }

bool try_onednn_int4sym_prefill(
    Context&, const Tensor&, const Tensor&, const Tensor&, Tensor&, int, int, int, int, bool, bool) {
    return false;
}

bool try_onednn_int4sym_swiglu_down_prefill(
    Context&, const Tensor&, const Tensor&, const Tensor&, Tensor&, int, int, int, int, bool, bool) {
    return false;
}

bool try_onednn_int4sym_verify_batch(
    Context&, const Tensor&, const Tensor&, const Tensor&, Tensor&, int, int, int, int, bool, int, bool) {
    return false;
}

} // namespace aila::muse

#endif
