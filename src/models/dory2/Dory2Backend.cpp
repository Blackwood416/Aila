#include "models/dory2/Dory2Backend.hpp"
#include "models/dory2/Dory2L0Decode.hpp"

#include "base/EnvUtils.hpp"
#include "base/Profiling.hpp"
#include "memory/SessionMemory.hpp"
#include "ops/Ops.hpp"
#include "ops/dory2/Dory2Ops.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

inline void set_err(std::string* err, const std::string& msg) {
    if (err) *err = msg;
}

inline uint16_t f32_to_bf16_bits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

inline float bf16_bits_to_f32(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline float fp16_bits_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t out = 0;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            uint32_t e = 127 - 14 + 1;
            uint32_t m = mant;
            while ((m & 0x0400u) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            out = sign | (e << 23) | (m << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp - 15 + 127) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, 4);
    return f;
}

inline float host_elem_f32(const HostTensorView& v, int64_t idx) {
    switch (v.dtype) {
        case DT_BF16: {
            uint16_t b = 0;
            std::memcpy(&b, v.ptr + static_cast<size_t>(idx) * 2, 2);
            return bf16_bits_to_f32(b);
        }
        case DT_F16: {
            uint16_t b = 0;
            std::memcpy(&b, v.ptr + static_cast<size_t>(idx) * 2, 2);
            return fp16_bits_to_f32(b);
        }
        case DT_F32: {
            float f = 0.0f;
            std::memcpy(&f, v.ptr + static_cast<size_t>(idx) * 4, 4);
            return f;
        }
        case DT_F64: {
            double d = 0.0;
            std::memcpy(&d, v.ptr + static_cast<size_t>(idx) * 8, 8);
            return static_cast<float>(d);
        }
        default:
            return 0.0f;
    }
}

inline int64_t host_numel(const HostTensorView& v) {
    int64_t n = 1;
    for (auto d : v.shape) n *= d;
    return n;
}

struct HostLinear {
    std::vector<float> W;  // [out, in] row-major
    std::vector<float> bias;
    int in = 0;
    int out = 0;
    bool has_bias = false;
    bool valid = false;

    std::vector<float> matvec(const std::vector<float>& x) const {
        std::vector<float> y(static_cast<size_t>(out), 0.0f);
        for (int r = 0; r < out; ++r) {
            float acc = has_bias ? bias[static_cast<size_t>(r)] : 0.0f;
            const float* wrow = W.data() + static_cast<size_t>(r) * in;
            for (int j = 0; j < in; ++j) acc += wrow[j] * x[static_cast<size_t>(j)];
            y[static_cast<size_t>(r)] = acc;
        }
        return y;
    }
};

// Host-side linear (BF16/F16/F32 dense or MLX affine) for the small loop
// conditioning / seam matrices that are only needed at load time.
HostLinear make_host_linear(const ModelWeights& weights, const std::string& base, int gs) {
    HostLinear L;
    if (!weights.has_host(base + ".weight")) return L;
    const auto wv = weights.host_view(base + ".weight");
    if (!wv.valid() || wv.shape.size() != 2) return L;
    HostTensorView sv;
    HostTensorView bv;
    if (weights.has_host(base + ".scales") && weights.has_host(base + ".biases")) {
        sv = weights.host_view(base + ".scales");
        bv = weights.host_view(base + ".biases");
    }
    if (sv.valid() && bv.valid()) {
        if (sv.shape.size() != 2 || bv.shape.size() != 2 || wv.dtype != DT_U32) return L;
        const int64_t out = wv.shape[0];
        const int64_t ng = sv.shape[1];
        const int64_t in = ng * gs;
        if (in <= 0 || ng <= 0 || (wv.shape[1] * 32) % in != 0) return L;
        const int bits = static_cast<int>((wv.shape[1] * 32) / in);
        if (!(bits == 2 || bits == 3 || bits == 4 || bits == 5 || bits == 6 || bits == 8)) return L;
        L.out = static_cast<int>(out);
        L.in = static_cast<int>(in);
        L.W.resize(static_cast<size_t>(out) * static_cast<size_t>(in));
        const uint32_t* base_w = reinterpret_cast<const uint32_t*>(wv.ptr);
        const int row_words = static_cast<int>(wv.shape[1]);
        const uint32_t mask = (1u << bits) - 1u;
        for (int64_t r = 0; r < out; ++r) {
            const uint32_t* row = base_w + r * row_words;
            for (int64_t j = 0; j < in; ++j) {
                const int64_t bitpos = j * bits;
                const int wi = static_cast<int>(bitpos >> 5);
                const int sh = static_cast<int>(bitpos & 31);
                uint64_t v = static_cast<uint64_t>(row[wi]) >> sh;
                if (sh + bits > 32) v |= static_cast<uint64_t>(row[wi + 1]) << (32 - sh);
                const int64_t g = j / gs;
                const float s = host_elem_f32(sv, r * ng + g);
                const float b = host_elem_f32(bv, r * ng + g);
                L.W[static_cast<size_t>(r) * in + j] = static_cast<float>(v & mask) * s + b;
            }
        }
    } else {
        const int64_t out = wv.shape[0];
        const int64_t in = wv.shape[1];
        L.out = static_cast<int>(out);
        L.in = static_cast<int>(in);
        L.W.resize(static_cast<size_t>(out) * static_cast<size_t>(in));
        const int64_t n = host_numel(wv);
        for (int64_t i = 0; i < n; ++i) L.W[static_cast<size_t>(i)] = host_elem_f32(wv, i);
    }
    const auto biasv = weights.has_host(base + ".bias") ? weights.host_view(base + ".bias")
                                                       : HostTensorView{};
    if (biasv.valid()) {
        L.bias.resize(static_cast<size_t>(L.out));
        for (int r = 0; r < L.out; ++r) {
            L.bias[static_cast<size_t>(r)] = host_elem_f32(biasv, r);
        }
        L.has_bias = true;
    }
    L.valid = true;
    return L;
}

inline float silu_f32(float x) { return x / (1.0f + std::exp(-x)); }

inline float softplus_f32(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return std::exp(x);
    return std::log1p(std::exp(x));
}

}// namespace

std::atomic<uint64_t> g_next_dory2_session_id{1};

// ============================================================
// Session
// ============================================================

Dory2Backend::Session::~Session() = default;

Dory2Backend::Session::Session(Context& ctx,
                               const Dory2TextConfig& cfg,
                               int loops,
                               int max_seq_len,
                               std::shared_ptr<const SessionOwner> owner,
                               std::size_t max_snapshots)
    : context_(&ctx), owner_(std::move(owner)), max_seq_len_(max_seq_len),
      max_snapshots_(max_snapshots) {
    session_id_ = g_next_dory2_session_id.fetch_add(1, std::memory_order_relaxed);
    const int n_in = cfg.n_input_layers;
    const int n_rec = cfg.n_recurrent_layers;
    const int n_out = cfg.n_output_layers;
    const int n_phys = static_cast<int>(cfg.layer_pattern.size());
    const int hv = cfg.linear_num_value_heads;
    const int hk = cfg.linear_num_key_heads;
    const int dk = cfg.linear_key_head_dim;
    const int dv = cfg.linear_value_head_dim;
    const int m = cfg.linear_num_householder;
    const int K = cfg.linear_conv_kernel_dim;
    const int conv_dim = m * hv * dv + (m + 1) * hk * dk;
    const bool last_loop = (cfg.recurrent_kv_cache_mode == "last_loop");
    const int n_virtual = n_in + n_rec * loops + n_out;

    vlayers_.resize(static_cast<size_t>(n_virtual));
    for (int il = 0; il < n_virtual; ++il) {
        int phys = 0;
        int loop = 0;
        if (il < n_in) {
            phys = il;
        } else if (il < n_in + n_rec * loops) {
            const int q = il - n_in;
            loop = q / n_rec;
            phys = n_in + q % n_rec;
        } else {
            phys = n_in + n_rec + (il - n_in - n_rec * loops);
        }
        if (phys >= n_phys) continue;
        const char kind = cfg.layer_pattern[static_cast<size_t>(phys)];
        auto& ls = vlayers_[static_cast<size_t>(il)];
        if (kind == 'M') {
            ls.is_gdp = true;
            ls.conv_state = Tensor::allocate(ctx, {K - 1, conv_dim}, aila::DType::bf16);
            ls.ssm_state = Tensor::allocate(ctx, {hv, dv, dk}, aila::DType::f32);
            ctx.queue().memset(ls.conv_state.data(), 0, ls.conv_state.size_bytes());
            ctx.queue().memset(ls.ssm_state.data(), 0, ls.ssm_state.size_bytes());
            cache_bytes_ += ls.conv_state.size_bytes() + ls.ssm_state.size_bytes();
        } else if (kind == '*') {
            ls.is_attn = true;
            int owner_il = il;
            if (last_loop && phys >= n_in && phys < n_in + n_rec && loop > 0) {
                // Share the first loop's KV cache for recurrent attention layers.
                for (int j = n_in; j < il; ++j) {
                    if (j >= n_in + n_rec) break;
                    const int pj = cfg.layer_pattern[static_cast<size_t>(j)] == '*' ? j : -1;
                    if (pj == phys) {
                        owner_il = j;
                        break;
                    }
                }
            }
            ls.kv_alias = owner_il;
            if (owner_il == il) {
                const int nkv = cfg.num_key_value_heads;
                const int hd = cfg.head_dim;
                ls.k_cache = Tensor::allocate(ctx, {nkv, max_seq_len, hd}, aila::DType::bf16);
                ls.v_cache = Tensor::allocate(ctx, {nkv, max_seq_len, hd}, aila::DType::bf16);
                ctx.queue().memset(ls.k_cache.data(), 0, ls.k_cache.size_bytes());
                ctx.queue().memset(ls.v_cache.data(), 0, ls.v_cache.size_bytes());
                cache_bytes_ += ls.k_cache.size_bytes() + ls.v_cache.size_bytes();
            }
        }
    }
}

// ============================================================
// Backend
// ============================================================

Dory2Backend::Dory2Backend() = default;
Dory2Backend::~Dory2Backend() { ReleaseAttachedCapabilities(); }

namespace {

int resolve_dory2_loops(const Dory2TextConfig& cfg) {
    int loops = cfg.n_recurrent_loops;
    const int env = aila::env::read_int("AILA_DORY2_LOOPS", 0);
    if (env > 0) loops = env;
    const int max_loops = std::max(1, cfg.loop_conditioning_max_loops);
    return std::clamp(loops, 1, max_loops);
}

std::string resolve_dory2_kv_mode(const Dory2TextConfig& cfg) {
    std::string mode = cfg.recurrent_kv_cache_mode;
    const std::string env = aila::env::read_string("AILA_DORY2_KV_CACHE", "");
    if (env == "per_loop" || env == "last_loop") mode = env;
    return mode == "last_loop" ? "last_loop" : "per_loop";
}

bool validate_dory2_config(const Dory2TextConfig& cfg, std::string* err) {
    const int n_phys = cfg.n_input_layers + cfg.n_recurrent_layers + cfg.n_output_layers;
    if (cfg.hidden_size <= 0 || cfg.vocab_size <= 0 || cfg.intermediate_size <= 0 ||
        cfg.head_dim <= 0 || cfg.num_attention_heads <= 0 || cfg.num_key_value_heads <= 0 ||
        cfg.num_attention_heads % cfg.num_key_value_heads != 0) {
        set_err(err, "Dory2: invalid attention dimensions");
        return false;
    }
    if (cfg.linear_num_householder != 3 || cfg.linear_num_value_heads != 96 ||
        cfg.linear_num_key_heads != 8 || cfg.linear_key_head_dim != 64 ||
        cfg.linear_value_head_dim != 32) {
        set_err(err, "Dory2: only the Dory 2.0 4B GDP geometry (m=3, Hv=96, Hk=8, Dk=64, Dv=32) is supported");
        return false;
    }
    if (cfg.linear_conv_kernel_dim < 2 || cfg.linear_conv_kernel_dim > 8) {
        set_err(err, "Dory2: unsupported linear_conv_kernel_dim");
        return false;
    }
    if (cfg.n_input_layers <= 0 || cfg.n_recurrent_layers <= 0 || cfg.n_output_layers <= 0 ||
        static_cast<int>(cfg.layer_pattern.size()) != n_phys) {
        set_err(err, "Dory2: invalid layer counts or layer pattern");
        return false;
    }
    if (cfg.layer_pattern.find_first_not_of("M*-") != std::string::npos) {
        set_err(err, "Dory2: invalid layer pattern");
        return false;
    }
    if (cfg.loop_conditioning_hidden_size <= 0 || (cfg.loop_conditioning_hidden_size % 2) != 0 ||
        cfg.loop_conditioning_max_loops <= 0) {
        set_err(err, "Dory2: invalid loop conditioning dimensions");
        return false;
    }
    return true;
}

}  // namespace

void Dory2Backend::LoadDenseBf16(Context& ctx, const ModelWeights& weights,
                                 const std::string& name,
                                 const std::vector<int64_t>& shape,
                                 Tensor& dst) {
    if (!weights.has_host(name)) throw std::runtime_error("Dory2: missing tensor " + name);
    const auto hv = weights.host_view(name);
    if (!hv.valid()) throw std::runtime_error("Dory2: missing tensor " + name);
    int64_t expected = 1;
    for (auto d : shape) expected *= d;
    const int64_t n = host_numel(hv);
    if (n != expected) {
        throw std::runtime_error("Dory2: tensor " + name + " has " +
                                 std::to_string(n) + " elements, expected " +
                                 std::to_string(expected));
    }
    dst = Tensor::allocate(ctx, shape, aila::DType::bf16);
    if (hv.dtype == DT_BF16 && hv.bytes == static_cast<size_t>(n) * 2) {
        ctx.memcpy_h2d(dst.data(), hv.ptr, hv.bytes);
    } else {
        std::vector<bf16> tmp(static_cast<size_t>(n));
        for (int64_t i = 0; i < n; ++i) {
            tmp[static_cast<size_t>(i)] = bf16(host_elem_f32(hv, i));
        }
        ctx.memcpy_h2d(dst.data(), tmp.data(), tmp.size() * sizeof(bf16));
    }
}

void Dory2Backend::LoadOneD(Context& ctx, const ModelWeights& weights,
                            const std::string& name, int64_t count, Tensor& dst) {
    LoadDenseBf16(ctx, weights, name, {count}, dst);
}

bool Dory2Backend::LoadLinear(Context& ctx, const ModelWeights& weights,
                              const std::string& base, int group_size, DLinear& dst,
                              bool require_bias, std::string* err) {
    if (!weights.has_host(base + ".weight")) {
        set_err(err, "Dory2: missing 2D weight " + base + ".weight");
        return false;
    }
    const auto wv = weights.host_view(base + ".weight");
    if (!wv.valid() || wv.shape.size() != 2) {
        set_err(err, "Dory2: missing 2D weight " + base + ".weight");
        return false;
    }
    HostTensorView sv;
    HostTensorView bv;
    if (weights.has_host(base + ".scales") && weights.has_host(base + ".biases")) {
        sv = weights.host_view(base + ".scales");
        bv = weights.host_view(base + ".biases");
    }
    if (sv.valid() && bv.valid()) {
        // Apple MLX affine quantized linear.
        if (sv.shape.size() != 2 || bv.shape.size() != 2 || wv.dtype != DT_U32) {
            set_err(err, "Dory2: malformed MLX tensor group " + base);
            return false;
        }
        const int64_t out = wv.shape[0];
        const int64_t ng = sv.shape[1];
        const int64_t in = ng * group_size;
        if (ng <= 0 || in <= 0 || (wv.shape[1] * 32) % in != 0) {
            set_err(err, "Dory2: invalid MLX shapes for " + base);
            return false;
        }
        const int bits = static_cast<int>((wv.shape[1] * 32) / in);
        if (!(bits == 2 || bits == 3 || bits == 4 || bits == 5 || bits == 6 || bits == 8)) {
            set_err(err, "Dory2: unsupported MLX bits for " + base);
            return false;
        }
        dst.w = Tensor::allocate(ctx, {out, wv.shape[1]}, aila::DType::u32);
        ctx.memcpy_h2d(dst.w.data(), wv.ptr, wv.bytes);

        const bool native = (sv.dtype == bv.dtype) &&
                            (sv.dtype == DT_BF16 || sv.dtype == DT_F32 ||
                             (sv.dtype == DT_F16 && bits == 8));
        if (native) {
            const aila::DType sdt = sv.dtype == DT_BF16 ? aila::DType::bf16
                                    : sv.dtype == DT_F16 ? aila::DType::f16
                                                         : aila::DType::f32;
            const size_t esz = sdt == aila::DType::f32 ? 4 : 2;
            dst.s = Tensor::allocate(ctx, sv.shape, sdt);
            dst.b = Tensor::allocate(ctx, bv.shape, sdt);
            ctx.memcpy_h2d(dst.s.data(), sv.ptr, static_cast<size_t>(host_numel(sv)) * esz);
            ctx.memcpy_h2d(dst.b.data(), bv.ptr, static_cast<size_t>(host_numel(bv)) * esz);
        } else {
            const int64_t sn = host_numel(sv);
            std::vector<float> s_f32(static_cast<size_t>(sn));
            std::vector<float> b_f32(static_cast<size_t>(sn));
            for (int64_t i = 0; i < sn; ++i) {
                s_f32[static_cast<size_t>(i)] = host_elem_f32(sv, i);
                b_f32[static_cast<size_t>(i)] = host_elem_f32(bv, i);
            }
            dst.s = Tensor::allocate(ctx, {out, ng}, aila::DType::f32);
            dst.b = Tensor::allocate(ctx, {out, ng}, aila::DType::f32);
            ctx.memcpy_h2d(dst.s.data(), s_f32.data(), s_f32.size() * sizeof(float));
            ctx.memcpy_h2d(dst.b.data(), b_f32.data(), b_f32.size() * sizeof(float));
        }
        MlxAffineWeightRef ref{};
        ref.name = base;
        ref.packed_weight = &dst.w;
        ref.scales = &dst.s;
        ref.biases = &dst.b;
        ref.bits = bits;
        ref.group_size = group_size;
        ref.out_features = out;
        ref.in_features = in;
        if (!dst.proj.InitMlxAffine(ctx, ref, err)) return false;
        dst.in_features = static_cast<int>(in);
        dst.out_features = static_cast<int>(out);
    } else {
        const int64_t out = wv.shape[0];
        const int64_t in = wv.shape[1];
        dst.w = Tensor::allocate(ctx, {out, in}, aila::DType::bf16);
        const int64_t n = out * in;
        if (wv.dtype == DT_BF16) {
            ctx.memcpy_h2d(dst.w.data(), wv.ptr, wv.bytes);
        } else {
            std::vector<bf16> tmp(static_cast<size_t>(n));
            for (int64_t i = 0; i < n; ++i) tmp[static_cast<size_t>(i)] = bf16(host_elem_f32(wv, i));
            ctx.memcpy_h2d(dst.w.data(), tmp.data(), tmp.size() * sizeof(bf16));
        }
        if (!dst.proj.InitBf16(ctx, dst.w, static_cast<int>(in), static_cast<int>(out),
                               /*preprocessed=*/false, /*prepare_gemv=*/true)) {
            set_err(err, "Dory2: InitBf16 failed for " + base);
            return false;
        }
        dst.in_features = static_cast<int>(in);
        dst.out_features = static_cast<int>(out);
    }

    const auto biasv = weights.has_host(base + ".bias") ? weights.host_view(base + ".bias")
                                                       : HostTensorView{};
    if (biasv.valid()) {
        const int64_t n = dst.out_features;
        if (host_numel(biasv) != n) {
            set_err(err, "Dory2: bias size mismatch for " + base);
            return false;
        }
        std::vector<bf16> tmp(static_cast<size_t>(n));
        if (biasv.dtype == DT_BF16) {
            std::memcpy(tmp.data(), biasv.ptr, static_cast<size_t>(n) * 2);
        } else {
            for (int64_t i = 0; i < n; ++i) tmp[static_cast<size_t>(i)] = bf16(host_elem_f32(biasv, i));
        }
        dst.bias = Tensor::allocate(ctx, {n}, aila::DType::bf16);
        ctx.memcpy_h2d(dst.bias.data(), tmp.data(), tmp.size() * sizeof(bf16));
        dst.has_bias = true;
    } else if (require_bias) {
        set_err(err, "Dory2: missing bias for " + base);
        return false;
    }
    return true;
}

void Dory2Backend::ReleaseLinearGroup(const std::vector<DLinear*>& srcs) {
    for (DLinear* s : srcs) {
        s->w = Tensor{};
        s->s = Tensor{};
        s->b = Tensor{};
        s->bias = Tensor{};
        s->has_bias = false;
        s->proj = Projection{};
    }
}

bool Dory2Backend::FuseLinearGroup(Context& ctx, const std::vector<DLinear*>& srcs,
                                   DLinear& dst, std::string* err) {
    if (aila::env::read_int("AILA_DORY2_DISABLE_FUSE", 0) != 0) return false;
    if (srcs.size() < 2 || srcs.size() > 4) return false;
    const DLinear* ref = srcs.front();
    if (!ref || !ref->valid() || ref->in_features <= 0) return false;
    bool all_mlx = true;
    bool all_bf16 = true;
    bool any_bias = false;
    int64_t total_out = 0;
    for (const DLinear* s : srcs) {
        if (!s || !s->valid() || s->in_features != ref->in_features ||
            s->out_features <= 0 || (s->out_features % 32) != 0) {
            return false;
        }
        all_mlx = all_mlx && s->proj.IsMlxAffine();
        all_bf16 = all_bf16 && s->proj.IsBf16();
        any_bias = any_bias || s->has_bias;
        total_out += s->out_features;
    }
    if (!all_mlx && !all_bf16) return false;

    if (all_mlx) {
        bool ok = false;
        if (srcs.size() == 2) {
            ok = dst.proj.InitMlxAffineFusedRows(ctx, srcs[0]->proj, srcs[1]->proj, err);
        } else if (srcs.size() == 3) {
            ok = dst.proj.InitMlxAffineFusedRows(ctx, srcs[0]->proj, srcs[1]->proj,
                                                 srcs[2]->proj, err);
        } else {
            ok = dst.proj.InitMlxAffineFusedRows(ctx, srcs[0]->proj, srcs[1]->proj,
                                                 srcs[2]->proj, srcs[3]->proj, err);
        }
        if (!ok) {
            set_err(err, "Dory2: MLX affine row fusion failed");
            return false;
        }
    } else {
        dst.w = Tensor::allocate(ctx, {total_out, ref->in_features}, aila::DType::bf16);
        int64_t off = 0;
        for (const DLinear* s : srcs) {
            ctx.queue().memcpy(static_cast<uint8_t*>(dst.w.data()) + static_cast<size_t>(off) * 2,
                               s->w.data(), s->w.size_bytes());
            off += s->out_features;
        }
        ctx.synchronize();
        if (!dst.proj.InitBf16(ctx, dst.w, ref->in_features, static_cast<int>(total_out),
                               /*preprocessed=*/false, /*prepare_gemv=*/true)) {
            set_err(err, "Dory2: BF16 row fusion failed");
            return false;
        }
    }
    dst.in_features = ref->in_features;
    dst.out_features = static_cast<int>(total_out);

    static const bool check_ = aila::env::read_int("AILA_DORY2_CHECK_FUSE", 0) != 0;
    if (check_) {
        for (int M : {8, 1, 3}) {
            std::vector<bf16> hx(static_cast<size_t>(M) * ref->in_features);
            for (size_t i = 0; i < hx.size(); ++i) hx[i] = bf16(std::sin(static_cast<float>(i) * 0.13f));
            Tensor x = Tensor::allocate(ctx, {M, ref->in_features}, aila::DType::bf16);
            Tensor yf = Tensor::allocate(ctx, {M, total_out}, aila::DType::bf16);
            Tensor ys = Tensor::allocate(ctx, {M, ref->out_features}, aila::DType::bf16);
            ctx.memcpy_h2d(x.data(), hx.data(), hx.size() * sizeof(bf16));
            ProjectionScratch scratch;
            dst.proj.Forward(ctx, scratch, x, yf, M);
            ctx.synchronize();
            std::vector<uint16_t> hf(static_cast<size_t>(M) * total_out);
            ctx.memcpy_d2h(hf.data(), yf.data(), hf.size() * sizeof(uint16_t));
            int64_t off = 0;
            int bad = 0;
            for (DLinear* s : srcs) {
                s->proj.Forward(ctx, scratch, x, ys, M);
                ctx.synchronize();
                std::vector<uint16_t> hs(static_cast<size_t>(M) * s->out_features);
                ctx.memcpy_d2h(hs.data(), ys.data(), hs.size() * sizeof(uint16_t));
                float maxd = 0.0f;
                for (int m = 0; m < M; ++m) {
                    for (int64_t i = 0; i < s->out_features; ++i) {
                        const float fv = bf16_bits_to_f32(hf[static_cast<size_t>(m) * total_out + off + i]);
                        const float sv = bf16_bits_to_f32(hs[static_cast<size_t>(m) * s->out_features + i]);
                        maxd = std::max(maxd, std::abs(fv - sv));
                    }
                }
                if (maxd > 1e-3f || std::isnan(maxd)) {
                    ++bad;
                    AILA_LOG_INFO("[Dory2CheckFuseM] M=%d out=%d off=%lld maxdiff=%.6f", M,
                                  s->out_features, static_cast<long long>(off), maxd);
                }
                off += s->out_features;
            }
            if (bad == 0) AILA_LOG_INFO("[Dory2CheckFuseM] M=%d OK total_out=%lld off=%lld", M,
                                        static_cast<long long>(total_out), static_cast<long long>(off));
            x = Tensor{}; yf = Tensor{}; ys = Tensor{};
        }
    }

    if (any_bias) {
        std::vector<bf16> tmp(static_cast<size_t>(total_out), bf16(0.0f));
        int64_t off = 0;
        for (const DLinear* s : srcs) {
            if (s->has_bias) {
                ctx.synchronize();
                ctx.memcpy_d2h(tmp.data() + off, s->bias.data(),
                               static_cast<size_t>(s->out_features) * sizeof(bf16));
            }
            off += s->out_features;
        }
        dst.bias = Tensor::allocate(ctx, {total_out}, aila::DType::bf16);
        ctx.memcpy_h2d(dst.bias.data(), tmp.data(), tmp.size() * sizeof(bf16));
        dst.has_bias = true;
    }
    return true;
}

void Dory2Backend::LoadEmbedding(Context& ctx, const ModelWeights& weights,
                                 const std::string& base, int group_size, Tensor& dst) {
    if (!weights.has_host(base + ".weight")) {
        throw std::runtime_error("Dory2: missing embedding " + base + ".weight");
    }
    const auto wv = weights.host_view(base + ".weight");
    if (!wv.valid() || wv.shape.size() != 2) {
        throw std::runtime_error("Dory2: missing embedding " + base + ".weight");
    }
    HostTensorView sv;
    HostTensorView bv;
    if (weights.has_host(base + ".scales") && weights.has_host(base + ".biases")) {
        sv = weights.host_view(base + ".scales");
        bv = weights.host_view(base + ".biases");
    }
    const int64_t out = wv.shape[0];
    if (sv.valid() && bv.valid()) {
        if (sv.shape.size() != 2 || bv.shape.size() != 2 || wv.dtype != DT_U32) {
            throw std::runtime_error("Dory2: malformed MLX embedding " + base);
        }
        const int64_t ng = sv.shape[1];
        const int64_t in = ng * group_size;
        const int bits = static_cast<int>((wv.shape[1] * 32) / in);
        if (!(bits == 2 || bits == 3 || bits == 4 || bits == 5 || bits == 6 || bits == 8)) {
            throw std::runtime_error("Dory2: unsupported embedding bits");
        }
        std::vector<uint16_t> tmp(static_cast<size_t>(out) * static_cast<size_t>(in));
        const uint32_t* base_w = reinterpret_cast<const uint32_t*>(wv.ptr);
        const int row_words = static_cast<int>(wv.shape[1]);
        const uint32_t mask = (1u << bits) - 1u;
        for (int64_t r = 0; r < out; ++r) {
            const uint32_t* row = base_w + r * row_words;
            for (int64_t j = 0; j < in; ++j) {
                const int64_t bitpos = j * bits;
                const int wi = static_cast<int>(bitpos >> 5);
                const int sh = static_cast<int>(bitpos & 31);
                uint64_t v = static_cast<uint64_t>(row[wi]) >> sh;
                if (sh + bits > 32) v |= static_cast<uint64_t>(row[wi + 1]) << (32 - sh);
                const int64_t g = j / group_size;
                const float s = host_elem_f32(sv, r * ng + g);
                const float b = host_elem_f32(bv, r * ng + g);
                tmp[static_cast<size_t>(r) * in + j] =
                    f32_to_bf16_bits(static_cast<float>(v & mask) * s + b);
            }
        }
        dst = Tensor::allocate(ctx, {out, in}, aila::DType::bf16);
        ctx.memcpy_h2d(dst.data(), tmp.data(), tmp.size() * sizeof(uint16_t));
        return;
    }
    LoadDenseBf16(ctx, weights, base + ".weight", {out, wv.shape[1]}, dst);
}

void Dory2Backend::BuildConditioning(Context& ctx, const ModelWeights& weights, int gs) {
    const int D = hidden_;
    const int c = cfg_.loop_conditioning_hidden_size;
    const int r = cfg_.loop_adapter_rank;
    const int half = c / 2;

    const HostLinear cond_up = make_host_linear(weights, "model.loop_conditioner.mlp.0", gs);
    const HostLinear cond_down = make_host_linear(weights, "model.loop_conditioner.mlp.2", gs);
    if (!cond_up.valid || !cond_down.valid || cond_up.in != 2 * c || cond_up.out != c ||
        cond_down.in != c || cond_down.out != c) {
        throw std::runtime_error("Dory2: missing or invalid loop_conditioner weights");
    }

    const float budget = static_cast<float>(std::min(loops_, cfg_.loop_conditioning_max_loops)) /
                         static_cast<float>(std::max(1, cfg_.loop_conditioning_max_loops));
    std::vector<std::vector<float>> conds(static_cast<size_t>(loops_));
    for (int k = 0; k < loops_; ++k) {
        const float progress = static_cast<float>(k + 1) / static_cast<float>(loops_);
        std::vector<float> x(static_cast<size_t>(2 * c), 0.0f);
        for (int i = 0; i < half; ++i) {
            const float freq = std::exp(-std::log(100.0) * static_cast<float>(i) /
                                        static_cast<float>(half));
            const float ap = progress * 100.0f * freq;
            const float ab = budget * 100.0f * freq;
            x[static_cast<size_t>(i)] = std::cos(ap);
            x[static_cast<size_t>(half + i)] = std::sin(ap);
            x[static_cast<size_t>(c + i)] = std::cos(ab);
            x[static_cast<size_t>(c + half + i)] = std::sin(ab);
        }
        std::vector<float> h = cond_up.matvec(x);
        for (auto& v : h) v = silu_f32(v);
        conds[static_cast<size_t>(k)] = cond_down.matvec(h);
    }

    auto upload_vec = [&](const std::vector<float>& v) -> Tensor {
        std::vector<bf16> tmp(v.size());
        for (size_t i = 0; i < v.size(); ++i) tmp[i] = bf16(v[i]);
        Tensor t = Tensor::allocate(ctx, {static_cast<int64_t>(v.size())}, aila::DType::bf16);
        ctx.memcpy_h2d(t.data(), tmp.data(), tmp.size() * sizeof(bf16));
        return t;
    };

    for (int p = n_input_; p < n_phys_; ++p) {
        auto& lw = layers_[static_cast<size_t>(p)];
        const bool recurrent = p < n_input_ + n_recurrent_;
        const std::string cp = "model.layers." + std::to_string(p) + ".loop_conditioning.";
        const HostLinear hg = make_host_linear(weights, cp + "gamma_head", gs);
        const HostLinear hb = make_host_linear(weights, cp + "beta_head", gs);
        const HostLinear hgt = make_host_linear(weights, cp + "gate_head", gs);
        if (!hg.valid || !hb.valid || !hgt.valid || hg.in != c || hg.out != D || hb.out != D ||
            hgt.out != D) {
            throw std::runtime_error("Dory2: invalid loop_conditioning weights at layer " +
                                     std::to_string(p));
        }
        HostLinear hag;
        if (r > 0) {
            hag = make_host_linear(weights, cp + "adapter_gate", gs);
            if (!hag.valid || hag.in != c || hag.out != r) {
                throw std::runtime_error("Dory2: invalid adapter_gate at layer " +
                                         std::to_string(p));
            }
        }
        const int nvec = recurrent ? loops_ : 1;
        for (int j = 0; j < nvec; ++j) {
            const auto& cvec = conds[static_cast<size_t>(recurrent ? j : loops_ - 1)];
            lw.vecs.gamma.push_back(upload_vec(hg.matvec(cvec)));
            lw.vecs.beta.push_back(upload_vec(hb.matvec(cvec)));
            lw.vecs.gate.push_back(upload_vec(hgt.matvec(cvec)));
            if (r > 0) lw.vecs.agate.push_back(upload_vec(hag.matvec(cvec)));
        }
    }

    // Loop seam linear vectors per loop.
    const HostLinear eg = make_host_linear(weights, "model.loop_seam.entry_gamma", gs);
    const HostLinear eb = make_host_linear(weights, "model.loop_seam.entry_beta", gs);
    const HostLinear xg = make_host_linear(weights, "model.loop_seam.exit_gate", gs);
    if (!eg.valid || !eb.valid || !xg.valid || eg.in != c || eg.out != D || eb.out != D ||
        xg.out != D) {
        throw std::runtime_error("Dory2: invalid loop_seam weights");
    }
    HostLinear im;
    if (cfg_.loop_input_mixing) {
        im = make_host_linear(weights, "model.loop_seam.input_mix", gs);
        if (!im.valid || im.in != c || im.out != D) {
            throw std::runtime_error("Dory2: invalid loop_seam.input_mix weights");
        }
    }
    std::vector<float> entry_gamma_s(static_cast<size_t>(loops_) * D);
    std::vector<float> entry_beta_s(static_cast<size_t>(loops_) * D);
    std::vector<float> input_mix_s(static_cast<size_t>(loops_) * D, 0.0f);
    std::vector<float> exit_gate_s(static_cast<size_t>(loops_) * D);
    for (int k = 0; k < loops_; ++k) {
        const auto& cvec = conds[static_cast<size_t>(k)];
        const auto gvec = eg.matvec(cvec);
        const auto bvec = eb.matvec(cvec);
        auto xvec = xg.matvec(cvec);
        if (k == 0) {
            for (int i = 0; i < D; ++i) xvec[static_cast<size_t>(i)] += 1.0f;
        }
        std::vector<float> mvec(static_cast<size_t>(D), 0.0f);
        if (cfg_.loop_input_mixing) mvec = im.matvec(cvec);
        for (int i = 0; i < D; ++i) {
            const size_t off = static_cast<size_t>(k) * D + i;
            entry_gamma_s[off] = gvec[static_cast<size_t>(i)];
            entry_beta_s[off] = bvec[static_cast<size_t>(i)];
            input_mix_s[off] = mvec[static_cast<size_t>(i)];
            exit_gate_s[off] = xvec[static_cast<size_t>(i)];
        }
    }
    auto upload_matrix = [&](const std::vector<float>& v, int rows, int cols) -> Tensor {
        std::vector<bf16> tmp(v.size());
        for (size_t i = 0; i < v.size(); ++i) tmp[i] = bf16(v[i]);
        Tensor t = Tensor::allocate(ctx, {rows, cols}, aila::DType::bf16);
        ctx.memcpy_h2d(t.data(), tmp.data(), tmp.size() * sizeof(bf16));
        return t;
    };
    seam_entry_gamma_ = upload_matrix(entry_gamma_s, loops_, D);
    seam_entry_beta_ = upload_matrix(entry_beta_s, loops_, D);
    seam_input_mix_ = upload_matrix(input_mix_s, loops_, D);
    seam_exit_gate_ = upload_matrix(exit_gate_s, loops_, D);
}

void Dory2Backend::AllocateVirtualPlan() {
    vlayers_.clear();
    vlayers_.resize(static_cast<size_t>(n_virtual_));
    for (int il = 0; il < n_virtual_; ++il) {
        VLayer vl;
        if (il < n_input_) {
            vl.phys = il;
            vl.loop = 0;
        } else if (il < n_input_ + n_recurrent_ * loops_) {
            const int q = il - n_input_;
            vl.loop = q / n_recurrent_;
            vl.phys = n_input_ + q % n_recurrent_;
        } else {
            vl.phys = n_input_ + n_recurrent_ + (il - n_input_ - n_recurrent_ * loops_);
            vl.loop = 0;
        }
        vl.kind = cfg_.layer_pattern[static_cast<size_t>(vl.phys)];
        const bool recurrent = vl.phys >= n_input_ && vl.phys < n_input_ + n_recurrent_;
        vl.has_cond = (vl.phys >= n_input_);
        vl.cond_slot = (vl.has_cond && recurrent) ? vl.loop : 0;
        vl.kv_alias = il;
        if (vl.kind == '*' && last_loop_kv_ && recurrent && vl.loop > 0) {
            for (int j = n_input_; j < il && j < n_input_ + n_recurrent_; ++j) {
                if (vlayers_[static_cast<size_t>(j)].phys == vl.phys) {
                    vl.kv_alias = j;
                    break;
                }
            }
        }
        vlayers_[static_cast<size_t>(il)] = vl;
    }
}

void Dory2Backend::EnsureScratch(Context& ctx, int max_chunk) {
    if (max_chunk <= buf_cap_) return;
    ctx.synchronize();
    buf_cap_ = std::max(max_chunk, 1);
    const int T = buf_cap_;
    const int D = hidden_;
    const int r = std::max(1, cfg_.loop_adapter_rank);
    embed_buf_ = Tensor::allocate(ctx, {T, D}, aila::DType::bf16);
    h_ = Tensor::allocate(ctx, {T, D}, aila::DType::bf16);
    norm_ = Tensor::allocate(ctx, {T, D}, aila::DType::bf16);
    mix_ = Tensor::allocate(ctx, {T, D}, aila::DType::bf16);
    u_ = Tensor::allocate(ctx, {T, D}, aila::DType::bf16);
    adapter_ = Tensor::allocate(ctx, {T, r}, aila::DType::bf16);
    adapter_g_ = Tensor::allocate(ctx, {T, r}, aila::DType::bf16);
    adapter_out_ = Tensor::allocate(ctx, {T, D}, aila::DType::bf16);
    mlp_up_ = Tensor::allocate(ctx, {T, cfg_.intermediate_size}, aila::DType::bf16);
    mlp_act_ = Tensor::allocate(ctx, {T, cfg_.intermediate_size}, aila::DType::bf16);
    const int q_dim = cfg_.num_attention_heads * cfg_.head_dim;
    const int kv_dim = cfg_.num_key_value_heads * cfg_.head_dim;
    attn_qkv_ = Tensor::allocate(ctx, {T, q_dim + 2 * kv_dim}, aila::DType::bf16);
    q_ = Tensor::allocate(ctx, {T, q_dim}, aila::DType::bf16);
    k_ = Tensor::allocate(ctx, {T, kv_dim}, aila::DType::bf16);
    v_ = Tensor::allocate(ctx, {T, kv_dim}, aila::DType::bf16);
    attn_out_ = Tensor::allocate(ctx, {T, q_dim}, aila::DType::bf16);

    const int gdp_v_dim = m_ * vd_;
    const int gdp_k_dim = m_ * kd_;
    gdp_proj1_ = Tensor::allocate(ctx, {T, gdp_v_dim + gdp_k_dim + kd_}, aila::DType::bf16);
    gdp_proj2_ = Tensor::allocate(ctx, {T, vd_ + hv_ + m_ * hv_}, aila::DType::bf16);
    gdp_v_ = Tensor::allocate(ctx, {T, gdp_v_dim}, aila::DType::bf16);
    gdp_k_ = Tensor::allocate(ctx, {T, gdp_k_dim}, aila::DType::bf16);
    gdp_q_ = Tensor::allocate(ctx, {T, kd_}, aila::DType::bf16);
    gdp_a_ = Tensor::allocate(ctx, {T, hv_}, aila::DType::bf16);
    gdp_b_ = Tensor::allocate(ctx, {T, m_ * hv_}, aila::DType::bf16);
    gdp_z_ = Tensor::allocate(ctx, {T, vd_}, aila::DType::bf16);
    conv_out_ = Tensor::allocate(ctx, {T, conv_dim_}, aila::DType::bf16);
    qkn_ = Tensor::allocate(ctx, {T, m_ * kd_ + kd_}, aila::DType::bf16);
    gdp_o_ = Tensor::allocate(ctx, {T, vd_}, aila::DType::bf16);
    gdp_n_ = Tensor::allocate(ctx, {T, vd_}, aila::DType::bf16);
    input_h_ = Tensor::allocate(ctx, {T, D}, aila::DType::bf16);
    state_ = Tensor::allocate(ctx, {T, D}, aila::DType::bf16);
    loop_in_ = Tensor::allocate(ctx, {T, D}, aila::DType::bf16);
    proj_out_ = Tensor::allocate(ctx, {T, D}, aila::DType::bf16);
    ids_dev_buf_ = Tensor::allocate(ctx, {T}, aila::DType::s32);
    beta_ = Tensor::allocate(ctx, {T, D}, aila::DType::bf16);
}

bool Dory2Backend::load(Context& ctx, ModelWeights& weights, const ModelSpec& spec,
                        int max_seq_len, std::string* error_message) {
    if (max_seq_len <= 0) {
        set_err(error_message, "Dory2: invalid max_seq_len");
        return false;
    }
    ctx_ = &ctx;
    cfg_ = spec.dory2;
    std::string cfg_err;
    if (!validate_dory2_config(cfg_, &cfg_err)) {
        set_err(error_message, cfg_err);
        return false;
    }
    max_seq_len_ = std::min(max_seq_len, cfg_.max_position_embeddings > 0
                                              ? cfg_.max_position_embeddings
                                              : max_seq_len);
    loops_ = resolve_dory2_loops(cfg_);
    cfg_.recurrent_kv_cache_mode = resolve_dory2_kv_mode(cfg_);
    last_loop_kv_ = (cfg_.recurrent_kv_cache_mode == "last_loop");
    prefill_chunk_ = std::clamp(aila::env::read_int("AILA_DORY2_PREFILL_CHUNK", 128), 1,
                                std::max(1, max_seq_len_));
    group_size_ = 64;
    hidden_ = cfg_.hidden_size;
    n_input_ = cfg_.n_input_layers;
    n_recurrent_ = cfg_.n_recurrent_layers;
    n_output_ = cfg_.n_output_layers;
    n_phys_ = static_cast<int>(cfg_.layer_pattern.size());
    n_virtual_ = n_input_ + n_recurrent_ * loops_ + n_output_;
    m_ = cfg_.linear_num_householder;
    hv_ = cfg_.linear_num_value_heads;
    hk_ = cfg_.linear_num_key_heads;
    dk_ = cfg_.linear_key_head_dim;
    dv_ = cfg_.linear_value_head_dim;
    vd_ = hv_ * dv_;
    kd_ = hk_ * dk_;
    conv_dim_ = m_ * vd_ + (m_ + 1) * kd_;
    buf_cap_ = 0;

    session_owner_ = std::make_shared<SessionOwner>();
    default_session_.reset();
    layers_.clear();
    layers_.resize(static_cast<size_t>(n_phys_));
    vlayers_.clear();

    try {
        const int nkv = cfg_.num_key_value_heads;
        const int hd = cfg_.head_dim;
        const int K = cfg_.linear_conv_kernel_dim;
        const int Dh = hidden_;

        LoadEmbedding(ctx, weights, "model.embed_tokens", group_size_, embed_w_);
        LoadOneD(ctx, weights, "model.norm_f.weight", Dh, final_norm_);
        LoadOneD(ctx, weights, "model.loop_seam.entry_norm.weight", Dh, seam_entry_norm_);

        for (int p = 0; p < n_phys_; ++p) {
            auto& lw = layers_[static_cast<size_t>(p)];
            lw.phys = p;
            lw.kind = cfg_.layer_pattern[static_cast<size_t>(p)];
            const std::string pre = "model.layers." + std::to_string(p) + ".";
            LoadOneD(ctx, weights, pre + "norm.weight", Dh, lw.norm_w);
            if (p >= n_input_) {
                lw.has_cond = true;
                if (cfg_.loop_adapter_rank > 0) {
                    if (!LoadLinear(ctx, weights, pre + "loop_conditioning.down_proj",
                                    group_size_, lw.adapter_down, false, error_message) ||
                        !LoadLinear(ctx, weights, pre + "loop_conditioning.up_proj",
                                    group_size_, lw.adapter_up, false, error_message)) {
                        return false;
                    }
                    if (lw.adapter_down.in_features != Dh ||
                        lw.adapter_down.out_features != cfg_.loop_adapter_rank ||
                        lw.adapter_up.in_features != cfg_.loop_adapter_rank ||
                        lw.adapter_up.out_features != Dh) {
                        set_err(error_message, "Dory2: adapter shape mismatch at layer " +
                                                   std::to_string(p));
                        return false;
                    }
                }
            }
            if (lw.kind == 'M') {
                if (!LoadLinear(ctx, weights, pre + "mixer.q_proj", group_size_, lw.q_proj, false, error_message) ||
                    !LoadLinear(ctx, weights, pre + "mixer.k_proj", group_size_, lw.k_proj, false, error_message) ||
                    !LoadLinear(ctx, weights, pre + "mixer.v_proj", group_size_, lw.v_proj, false, error_message) ||
                    !LoadLinear(ctx, weights, pre + "mixer.z_proj", group_size_, lw.z_proj, false, error_message) ||
                    !LoadLinear(ctx, weights, pre + "mixer.a_proj", group_size_, lw.a_proj, false, error_message) ||
                    !LoadLinear(ctx, weights, pre + "mixer.b_proj", group_size_, lw.b_proj, false, error_message) ||
                    !LoadLinear(ctx, weights, pre + "mixer.out_proj", group_size_, lw.out_proj, false, error_message)) {
                    return false;
                }
                if (lw.q_proj.in_features != Dh || lw.q_proj.out_features != kd_ ||
                    lw.k_proj.out_features != m_ * kd_ || lw.v_proj.out_features != m_ * vd_ ||
                    lw.z_proj.out_features != vd_ || lw.a_proj.out_features != hv_ ||
                    lw.b_proj.out_features != m_ * hv_ || lw.out_proj.in_features != vd_ ||
                    lw.out_proj.out_features != Dh) {
                    set_err(error_message, "Dory2: GDP projection shape mismatch at layer " +
                                               std::to_string(p));
                    return false;
                }
                LoadDenseBf16(ctx, weights, pre + "mixer.conv1d.weight",
                              {static_cast<int64_t>(conv_dim_) * K}, lw.conv_w);
                LoadOneD(ctx, weights, pre + "mixer.A_log", hv_, lw.a_log);
                LoadOneD(ctx, weights, pre + "mixer.dt_bias", hv_, lw.dt_bias);
                LoadOneD(ctx, weights, pre + "mixer.norm.weight", vd_, lw.gdp_norm);
            } else if (lw.kind == '*') {
                if (!LoadLinear(ctx, weights, pre + "mixer.q_proj", group_size_, lw.aq_proj, false, error_message) ||
                    !LoadLinear(ctx, weights, pre + "mixer.k_proj", group_size_, lw.ak_proj, false, error_message) ||
                    !LoadLinear(ctx, weights, pre + "mixer.v_proj", group_size_, lw.av_proj, false, error_message) ||
                    !LoadLinear(ctx, weights, pre + "mixer.o_proj", group_size_, lw.ao_proj, false, error_message)) {
                    return false;
                }
                if (lw.aq_proj.in_features != Dh ||
                    lw.aq_proj.out_features != cfg_.num_attention_heads * hd ||
                    lw.ak_proj.out_features != nkv * hd || lw.av_proj.out_features != nkv * hd ||
                    lw.ao_proj.in_features != cfg_.num_attention_heads * hd ||
                    lw.ao_proj.out_features != Dh) {
                    set_err(error_message, "Dory2: attention projection shape mismatch at layer " +
                                               std::to_string(p));
                    return false;
                }
            } else {
                if (!LoadLinear(ctx, weights, pre + "mixer.up_proj", group_size_, lw.up_proj, false, error_message) ||
                    !LoadLinear(ctx, weights, pre + "mixer.down_proj", group_size_, lw.down_proj, false, error_message)) {
                    return false;
                }
                if (lw.up_proj.in_features != Dh ||
                    lw.up_proj.out_features != cfg_.intermediate_size ||
                    lw.down_proj.in_features != cfg_.intermediate_size ||
                    lw.down_proj.out_features != Dh) {
                    set_err(error_message, "Dory2: MLP projection shape mismatch at layer " +
                                               std::to_string(p));
                    return false;
                }
            }
        }

        // Horizontal fusion of same-input projections into single GEMM/GEMV launches.
        for (int p = 0; p < n_phys_; ++p) {
            auto& lw = layers_[static_cast<size_t>(p)];
            std::string ferr;
            if (lw.kind == 'M') {
                DLinear f1, f2;
                const bool ok1 = FuseLinearGroup(
                    ctx, {&lw.v_proj, &lw.k_proj, &lw.q_proj}, f1, &ferr);
                const bool ok2 = ok1 && FuseLinearGroup(
                    ctx, {&lw.z_proj, &lw.a_proj, &lw.b_proj}, f2, &ferr);
                if (ok1 && ok2) {
                    lw.gdp_qkv = std::move(f1);
                    lw.gdp_zab = std::move(f2);
                    lw.fused_gdp = true;
                    ReleaseLinearGroup({&lw.v_proj, &lw.k_proj, &lw.q_proj, &lw.z_proj, &lw.a_proj,
                                        &lw.b_proj});
                } else {
                    AILA_LOG_DEBUG("[Dory2] GDP projection fusion disabled at layer %d: %s",
                                   p, ferr.c_str());
                }
            } else if (lw.kind == '*') {
                DLinear f1;
                if (FuseLinearGroup(ctx, {&lw.aq_proj, &lw.ak_proj, &lw.av_proj}, f1, &ferr)) {
                    lw.attn_qkv = std::move(f1);
                    lw.fused_attn = true;
                    ReleaseLinearGroup({&lw.aq_proj, &lw.ak_proj, &lw.av_proj});
                } else {
                    AILA_LOG_DEBUG("[Dory2] Attention projection fusion disabled at layer %d: %s",
                                   p, ferr.c_str());
                }
            }
        }

        if (!LoadLinear(ctx, weights, "model.state_update.proj", group_size_, state_proj_,
                        /*require_bias=*/true, error_message)) {
            return false;
        }
        if (state_proj_.in_features != Dh || state_proj_.out_features != Dh) {
            set_err(error_message, "Dory2: state_update.proj shape mismatch");
            return false;
        }
        {
            Tensor base_alpha;
            LoadOneD(ctx, weights, "model.state_update.base_alpha_raw", Dh, base_alpha);
            std::vector<float> alpha(static_cast<size_t>(Dh));
            std::vector<bf16> host_raw(static_cast<size_t>(Dh));
            ctx.memcpy_d2h(host_raw.data(), base_alpha.data(), host_raw.size() * sizeof(bf16));
            for (int i = 0; i < Dh; ++i) {
                alpha[static_cast<size_t>(i)] =
                    softplus_f32(static_cast<float>(host_raw[static_cast<size_t>(i)]));
            }
            state_alpha_f32_ = Tensor::allocate(ctx, {Dh}, aila::DType::f32);
            ctx.memcpy_h2d(state_alpha_f32_.data(), alpha.data(), alpha.size() * sizeof(float));
        }

        if (cfg_.tie_word_embeddings) {
            throw std::runtime_error("Dory2: tie_word_embeddings is not supported");
        }
        if (!LoadLinear(ctx, weights, "lm_head", group_size_, lm_head_, false, error_message)) {
            return false;
        }
        if (lm_head_.in_features != Dh || lm_head_.out_features != cfg_.vocab_size) {
            set_err(error_message, "Dory2: lm_head shape mismatch");
            return false;
        }

        BuildConditioning(ctx, weights, group_size_);
        AllocateVirtualPlan();
        ctx.synchronize();

        logits_ = Tensor::allocate(ctx, {1, cfg_.vocab_size}, aila::DType::bf16);
        decode_scores_ = Tensor::allocate(ctx, {cfg_.num_attention_heads, max_seq_len_},
                                          aila::DType::f32);
        dummy_scores_ = Tensor::allocate(ctx, {1}, aila::DType::f32);
        last_h_norm_ = Tensor::allocate(ctx, {1, Dh}, aila::DType::bf16);
        EnsureScratch(ctx, std::min(prefill_chunk_, max_seq_len_));
        default_session_ = CreateSession(ctx);
        ctx.synchronize();

        const size_t released = weights.release_unused_shards({});
        AILA_LOG_INFO(
            "[Dory2] loaded: layers=%d virtual=%d loops=%d kv=%s hidden=%d vocab=%d "
            "session=%.1fMB shards_released=%zu",
            n_phys_, n_virtual_, loops_, last_loop_kv_ ? "last_loop" : "per_loop", hidden_,
            cfg_.vocab_size,
            (default_session_ ? default_session_->cache_bytes_ : 0) / (1024.0 * 1024.0),
            released);
        return true;
    } catch (const std::exception& e) {
        set_err(error_message, std::string("Dory2Backend::load failed: ") + e.what());
        return false;
    }
}

std::unique_ptr<Dory2Backend::Session> Dory2Backend::CreateSession(
    Context& ctx, std::size_t max_snapshots) {
    return std::unique_ptr<Session>(
        new Session(ctx, cfg_, loops_, max_seq_len_, session_owner_, max_snapshots));
}

void Dory2Backend::EmbedTokens(Context& ctx, const int* ids_device, const int* ids_host,
                               int T, Tensor& out) {
    const int* ids = ids_device;
    if (!ids) {
        std::vector<int> tmp(static_cast<size_t>(T), 0);
        if (ids_host) {
            for (int i = 0; i < T; ++i) tmp[static_cast<size_t>(i)] = ids_host[i];
        }
        host_ids_buf_.assign(ids_host ? ids_host : tmp.data(), ids_host ? ids_host + T : tmp.data() + T);
        if (!ids_dev_buf_.valid() || ids_dev_buf_.shape()[0] < T) {
            ids_dev_buf_ = Tensor::allocate(ctx, {std::max(T, prefill_chunk_)}, aila::DType::s32);
        }
        ctx.memcpy_h2d(ids_dev_buf_.data(), host_ids_buf_.data(), host_ids_buf_.size() * sizeof(int));
        ops::embedding_lookup(ctx, embed_w_, ids_dev_buf_.data_as<int>(), T, out, hidden_);
        return;
    }
    ops::embedding_lookup(ctx, embed_w_, ids, T, out, hidden_);
}

void Dory2Backend::ExecuteLayer(Context& ctx, Session& session, int il, Tensor& h, int T,
                                int kv_pos) {
    const VLayer& vl = vlayers_[static_cast<size_t>(il)];
    LayerWeights& lw = layers_[static_cast<size_t>(vl.phys)];
    const int D = hidden_;
    const float eps = cfg_.rms_norm_eps;

    auto fwd_proj = [&](DLinear& p, Tensor& in, Tensor& out, int rows) {
        if (p.has_bias) {
            p.proj.ForwardBias(ctx, linear_scratch_, in, p.bias, out, rows);
        } else {
            p.proj.Forward(ctx, linear_scratch_, in, out, rows);
        }
    };

    ops::rms_norm(ctx, h, lw.norm_w, eps, norm_, T, D);
    Tensor* mixer_in = &norm_;
    if (vl.has_cond) {
        const size_t ci = static_cast<size_t>(vl.cond_slot);
        const Tensor& vg = lw.vecs.gamma[ci];
        const Tensor& vb = lw.vecs.beta[ci];
        ops::dory2_film(ctx, norm_, vg, vb, mix_, T, D);
        if (lw.adapter_down.valid()) {
            lw.adapter_down.proj.Forward(ctx, linear_scratch_, mix_, adapter_, T);
            ops::dory2_mul_vec(ctx, adapter_, lw.vecs.agate[ci], adapter_g_, T,
                               cfg_.loop_adapter_rank);
            lw.adapter_up.proj.Forward(ctx, linear_scratch_, adapter_g_, adapter_out_, T);
            ops::residual_add(ctx, mix_, adapter_out_, static_cast<int>(static_cast<int64_t>(T) * D));
        }
        mixer_in = &mix_;
    }

    auto make_view = [&](bf16* base, int cols) -> Tensor {
        return Tensor::view(ctx, base, {T, cols}, aila::DType::bf16);
    };

    if (vl.kind == 'M') {
        auto& ls = session.vlayers_[static_cast<size_t>(il)];
        Tensor gv, gk, gq, gz, ga, gb;
        Tensor *pv = &gdp_v_, *pk = &gdp_k_, *pq = &gdp_q_;
        Tensor *pz = &gdp_z_, *pa = &gdp_a_, *pb = &gdp_b_;
        const int gdp_v_dim = m_ * vd_;
        const int gdp_k_dim = m_ * kd_;
        if (lw.fused_gdp) {
            fwd_proj(lw.gdp_qkv, *mixer_in, gdp_proj1_, T);
            fwd_proj(lw.gdp_zab, *mixer_in, gdp_proj2_, T);
            if (T == 1) {
                auto* p1 = gdp_proj1_.data_as<bf16>();
                auto* p2 = gdp_proj2_.data_as<bf16>();
                gv = make_view(p1, gdp_v_dim);
                gk = make_view(p1 + static_cast<size_t>(gdp_v_dim), gdp_k_dim);
                gq = make_view(p1 + static_cast<size_t>(gdp_v_dim + gdp_k_dim), kd_);
                gz = make_view(p2, vd_);
                ga = make_view(p2 + static_cast<size_t>(vd_), hv_);
                gb = make_view(p2 + static_cast<size_t>(vd_ + hv_), m_ * hv_);
                pv = &gv; pk = &gk; pq = &gq; pz = &gz; pa = &ga; pb = &gb;
            } else {
                // Fused output is row-major [T, total_out]; split per projection.
                ops::dory2_split3(ctx, gdp_proj1_, gdp_v_, gdp_v_dim, gdp_k_, gdp_k_dim,
                                  gdp_q_, kd_, T);
                ops::dory2_split3(ctx, gdp_proj2_, gdp_z_, vd_, gdp_a_, hv_, gdp_b_, m_ * hv_,
                                  T);
            }
        } else {
            fwd_proj(lw.v_proj, *mixer_in, gdp_v_, T);
            fwd_proj(lw.k_proj, *mixer_in, gdp_k_, T);
            fwd_proj(lw.q_proj, *mixer_in, gdp_q_, T);
            fwd_proj(lw.z_proj, *mixer_in, gdp_z_, T);
            fwd_proj(lw.a_proj, *mixer_in, gdp_a_, T);
            fwd_proj(lw.b_proj, *mixer_in, gdp_b_, T);
        }
        const int K = cfg_.linear_conv_kernel_dim;
        ops::dory2_gdp_conv1d_silu(ctx, *pv, *pk, *pq, lw.conv_w, ls.conv_state,
                                   conv_out_, T, m_ * vd_, m_ * kd_, kd_, K);
        ops::dory2_gdp_norm_qk(ctx, conv_out_, qkn_, T, m_, m_ * vd_, m_ * kd_, kd_, hk_, dk_);
        ops::dory2_gdp_scan(ctx, qkn_, conv_out_, *pa, *pb, lw.a_log, lw.dt_bias,
                            ls.ssm_state, gdp_o_, T, m_, hv_, hk_, dk_, dv_);
        const int groups = hk_;
        const int group_dim = vd_ / hk_;
        ops::dory2_gdp_gate_norm(ctx, gdp_o_, *pz, lw.gdp_norm, gdp_n_, T, groups,
                                 group_dim, eps);
        fwd_proj(lw.out_proj, gdp_n_, u_, T);
    } else if (vl.kind == '*') {
        auto& kvls = session.vlayers_[static_cast<size_t>(vl.kv_alias)];
        Tensor qv, kv, vv;
        Tensor *pq = &q_, *pk = &k_, *pv = &v_;
        const int q_dim = cfg_.num_attention_heads * cfg_.head_dim;
        const int kv_dim = cfg_.num_key_value_heads * cfg_.head_dim;
        if (lw.fused_attn) {
            fwd_proj(lw.attn_qkv, *mixer_in, attn_qkv_, T);
            if (T == 1) {
                auto* ap = attn_qkv_.data_as<bf16>();
                qv = make_view(ap, q_dim);
                kv = make_view(ap + static_cast<size_t>(q_dim), kv_dim);
                vv = make_view(ap + static_cast<size_t>(q_dim + kv_dim), kv_dim);
                pq = &qv; pk = &kv; pv = &vv;
            } else {
                ops::dory2_split3(ctx, attn_qkv_, q_, q_dim, k_, kv_dim, v_, kv_dim, T);
            }
        } else {
            fwd_proj(lw.aq_proj, *mixer_in, q_, T);
            fwd_proj(lw.ak_proj, *mixer_in, k_, T);
            fwd_proj(lw.av_proj, *mixer_in, v_, T);
        }
        ops::copy_to_cache(ctx, *pk, kvls.k_cache, T, kv_pos, cfg_.num_key_value_heads,
                           cfg_.head_dim, max_seq_len_);
        ops::copy_to_cache(ctx, *pv, kvls.v_cache, T, kv_pos, cfg_.num_key_value_heads,
                           cfg_.head_dim, max_seq_len_);
        if (T == 1) {
            ops::attention_decode(ctx, *pq, kvls.k_cache, kvls.v_cache, attn_out_,
                                  decode_scores_, cfg_.num_attention_heads,
                                  cfg_.num_key_value_heads, cfg_.head_dim, kv_pos + 1, nullptr);
        } else {
            ops::attention_prefill_cached(ctx, *pq, kvls.k_cache, kvls.v_cache, attn_out_,
                                          dummy_scores_, T, kv_pos, cfg_.num_attention_heads,
                                          cfg_.num_key_value_heads, cfg_.head_dim, max_seq_len_);
        }
        fwd_proj(lw.ao_proj, attn_out_, u_, T);
    } else {
        fwd_proj(lw.up_proj, *mixer_in, mlp_up_, T);
        ops::dory2_relu2(ctx, mlp_up_, mlp_act_,
                         static_cast<int64_t>(T) * cfg_.intermediate_size);
        fwd_proj(lw.down_proj, mlp_act_, u_, T);
    }

    if (vl.has_cond) {
        ops::dory2_gate_residual(ctx, h, u_, lw.vecs.gate[static_cast<size_t>(vl.cond_slot)],
                                 T, D);
    } else {
        ops::residual_add(ctx, h, u_, static_cast<int>(static_cast<int64_t>(T) * D));
    }
}

Tensor& Dory2Backend::Forward(Context& ctx, Session& session, const int* token_ids_device,
                              int count, const ForwardOptions& options) {
    if (count <= 0) return logits_;
    if (session.current_len_ + count > session.max_seq_len_) {
        throw std::out_of_range("Dory2Backend: context length exceeded");
    }
    const int chunk = std::min(count, prefill_chunk_);
    EnsureScratch(ctx, chunk);
    if (count == 1) {
        Tensor* l0_out = nullptr;
        if (TryForwardL0Decode(ctx, session, token_ids_device, options, l0_out)) {
            return *l0_out;
        }
    }
    const int D = hidden_;
    const float eps = cfg_.rms_norm_eps;

    int offset = 0;
    while (offset < count) {
        const int T = std::min(prefill_chunk_, count - offset);
        const int kv_pos = session.current_len_;
        const int* ids_dev = token_ids_device ? (token_ids_device + offset) : nullptr;
        const int* ids_host = options.host_token_ids ? (options.host_token_ids + offset) : nullptr;

        EmbedTokens(ctx, ids_dev, ids_host, T, embed_buf_);
        ops::copy_tensor(ctx, embed_buf_, h_, T * D);

        for (int il = 0; il < n_input_; ++il) ExecuteLayer(ctx, session, il, h_, T, kv_pos);

        ops::copy_tensor(ctx, h_, input_h_, T * D);
        ops::copy_tensor(ctx, h_, state_, T * D);

        for (int k = 0; k < loops_; ++k) {
            ops::dory2_add(ctx, state_, input_h_, loop_in_,
                           static_cast<int64_t>(T) * D);
            if (k > 0) {
                ops::rms_norm(ctx, loop_in_, seam_entry_norm_, eps, norm_, T, D);
                const size_t roff = static_cast<size_t>(k) * D;
                Tensor eg = Tensor::view(ctx, seam_entry_gamma_.data_as<bf16>() + roff, {D},
                                         aila::DType::bf16);
                Tensor eb = Tensor::view(ctx, seam_entry_beta_.data_as<bf16>() + roff, {D},
                                         aila::DType::bf16);
                Tensor mx = Tensor::view(ctx, seam_input_mix_.data_as<bf16>() + roff, {D},
                                         aila::DType::bf16);
                ops::dory2_entry_mix(ctx, norm_, input_h_, eg, eb, mx, h_, T, D,
                                     cfg_.loop_input_mixing);
            } else {
                ops::copy_tensor(ctx, loop_in_, h_, T * D);
            }
            for (int i = 0; i < n_recurrent_; ++i) {
                const int il = n_input_ + k * n_recurrent_ + i;
                ExecuteLayer(ctx, session, il, h_, T, kv_pos);
            }
            state_proj_.proj.ForwardBias(ctx, linear_scratch_, loop_in_, state_proj_.bias,
                                         proj_out_, T);
            ops::dory2_state_beta(ctx, proj_out_, state_alpha_f32_, beta_, T, D);
            Tensor egate = Tensor::view(ctx, seam_exit_gate_.data_as<bf16>() +
                                                static_cast<size_t>(k) * D,
                                        {D}, aila::DType::bf16);
            ops::dory2_state_update(ctx, state_, h_, beta_, egate, T, D);
        }

        ops::copy_tensor(ctx, state_, h_, T * D);
        for (int i = 0; i < n_output_; ++i) {
            const int il = n_input_ + loops_ * n_recurrent_ + i;
            ExecuteLayer(ctx, session, il, h_, T, kv_pos);
        }

        session.current_len_ += T;
        offset += T;

        if (offset == count && options.need_logits) {
            Tensor last_h = Tensor::view(ctx, h_.data_as<bf16>() +
                                                 static_cast<size_t>(T - 1) * D,
                                         {1, D}, aila::DType::bf16);
            ops::rms_norm(ctx, last_h, final_norm_, eps, last_h_norm_, 1, D);
            lm_head_.proj.Forward(ctx, linear_scratch_, last_h_norm_, logits_, 1);
        }
    }
    if (ShouldCaptureBoundarySnapshot(options)) {
        CaptureSnapshot(ctx, session, session.current_len_);
    }
    return logits_;
}

Tensor& Dory2Backend::forward(Context& ctx, const int* token_ids_device, int seq_len) {
    ForwardOptions opts{};
    opts.need_logits = true;
    return forward(ctx, token_ids_device, seq_len, opts);
}

Tensor& Dory2Backend::forward(Context& ctx, const int* token_ids_device, int seq_len,
                              const ForwardOptions& options) {
    Session& session = default_session_ ? *default_session_ : *(default_session_ = CreateSession(ctx));
    return Forward(ctx, session, token_ids_device, seq_len, options);
}

void Dory2Backend::Reset(Session& session) {
    if (ctx_) ctx_->synchronize();
    session.snapshots_.clear();
    for (auto& ls : session.vlayers_) {
        if (ls.is_gdp) {
            ctx_->queue().memset(ls.conv_state.data(), 0, ls.conv_state.size_bytes());
            ctx_->queue().memset(ls.ssm_state.data(), 0, ls.ssm_state.size_bytes());
        }
    }
    if (ctx_) ctx_->synchronize();
    session.current_len_ = 0;
}

void Dory2Backend::CaptureSnapshot(Context& ctx, Session& session, int next_length) {
    const std::size_t max_snapshots = session.max_snapshots_;
    if (max_snapshots == 0) return;
    // Called only at explicit prompt boundaries (engine anchors, final prompt
    // slice, or inference-API split checkpoints). Dory2's recurrent GDP state
    // is small enough to keep on host; attention KV stays in place and needs
    // no copy.

    ctx.synchronize();
    auto& snapshots = session.snapshots_;
    Session::StateSnapshot recycled;
    bool has_recycled = false;
    if (snapshots.find(next_length) == snapshots.end() && snapshots.size() >= max_snapshots) {
        auto oldest = std::min_element(
            snapshots.begin(), snapshots.end(),
            [](const auto& left, const auto& right) { return left.first < right.first; });
        if (oldest != snapshots.end()) {
            recycled = std::move(oldest->second);
            has_recycled = true;
            snapshots.erase(oldest);
        }
    }
    try {
        auto& snapshot = snapshots[next_length];
        if (has_recycled) snapshot = std::move(recycled);
        snapshot.layers.resize(session.vlayers_.size());
        for (std::size_t i = 0; i < session.vlayers_.size(); ++i) {
            const auto& ls = session.vlayers_[i];
            auto& saved = snapshot.layers[i];
            if (!ls.is_gdp || !ls.conv_state.valid() || !ls.ssm_state.valid()) {
                saved.conv_state.clear();
                saved.ssm_state.clear();
                continue;
            }
            const std::size_t conv_elems = ls.conv_state.size_bytes() / sizeof(bf16);
            const std::size_t ssm_elems = ls.ssm_state.size_bytes() / sizeof(float);
            saved.conv_state.resize(conv_elems);
            saved.ssm_state.resize(ssm_elems);
            if (conv_elems != 0) {
                (void)ctx.memcpy_d2h_async(saved.conv_state.data(), ls.conv_state.data(),
                                           ls.conv_state.size_bytes());
            }
            if (ssm_elems != 0) {
                (void)ctx.memcpy_d2h_async(saved.ssm_state.data(), ls.ssm_state.data(),
                                           ls.ssm_state.size_bytes());
            }
        }
        ctx.synchronize();
    } catch (...) {
        // Never publish a partially copied snapshot as a valid rollback point.
        try { ctx.synchronize(); } catch (...) {}
        snapshots.erase(next_length);
        throw;
    }
}

int Dory2Backend::Truncate(Session& session, int new_length) {
    if (new_length >= session.current_len_) return session.current_len_;
    if (new_length <= 0) {
        Reset(session);
        return 0;
    }
    int best_checkpoint = -1;
    for (const auto& entry : session.snapshots_) {
        if (entry.first <= new_length && entry.first > best_checkpoint) {
            best_checkpoint = entry.first;
        }
    }
    Context* ctx = session.context_;
    if (best_checkpoint < 0 || !ctx ||
        session.snapshots_.at(best_checkpoint).layers.size() != session.vlayers_.size()) {
        Reset(session);
        return 0;
    }
    const auto& snapshot = session.snapshots_.at(best_checkpoint);
    for (std::size_t i = 0; i < session.vlayers_.size(); ++i) {
        const auto& ls = session.vlayers_[i];
        if (!ls.is_gdp) continue;
        const auto& saved = snapshot.layers[i];
        if (saved.conv_state.size() * sizeof(bf16) != ls.conv_state.size_bytes() ||
            saved.ssm_state.size() * sizeof(float) != ls.ssm_state.size_bytes()) {
            Reset(session);
            return 0;
        }
    }

    try {
        ctx->synchronize();
        for (std::size_t i = 0; i < session.vlayers_.size(); ++i) {
            auto& ls = session.vlayers_[i];
            if (!ls.is_gdp) continue;
            const auto& saved = snapshot.layers[i];
            if (!saved.conv_state.empty()) {
                ctx->queue().memcpy(ls.conv_state.data(), saved.conv_state.data(),
                                    saved.conv_state.size() * sizeof(bf16));
            }
            if (!saved.ssm_state.empty()) {
                ctx->queue().memcpy(ls.ssm_state.data(), saved.ssm_state.data(),
                                    saved.ssm_state.size() * sizeof(float));
            }
        }
        ctx->synchronize();
    } catch (...) {
        Reset(session);
        return 0;
    }
    session.current_len_ = best_checkpoint;
    for (auto it = session.snapshots_.begin(); it != session.snapshots_.end();) {
        if (it->first > best_checkpoint) {
            it = session.snapshots_.erase(it);
        } else {
            ++it;
        }
    }
    return best_checkpoint;
}

void Dory2Backend::reset() {
    if (default_session_) Reset(*default_session_);
}

bool Dory2Backend::truncate_kv_cache(int new_len) {
    const int current = default_session_ ? default_session_->current_len_ : 0;
    if (new_len >= current) return true;
    if (new_len <= 0) {
        if (default_session_) Reset(*default_session_);
        return false;
    }
    return default_session_ && Truncate(*default_session_, new_len) > 0;
}

bool Dory2Backend::ValidateAndEstimateSessionMemory(
    const ModelSpec& spec, int& maxSeqLen, size_t maxRecurrentSnapshots, bool useInt8Kv,
    int& outVocabSize, aila::memory::SessionMemoryReservation& outReservation,
    std::string* errorMessage) const {
    (void)useInt8Kv;
    const auto& config = spec.dory2;
    std::string err;
    if (!validate_dory2_config(config, &err)) {
        set_err(errorMessage, err);
        return false;
    }
    if (config.max_position_embeddings > 0) {
        maxSeqLen = std::min(maxSeqLen, config.max_position_embeddings);
    }
    Dory2TextConfig eff = config;
    eff.n_recurrent_loops = resolve_dory2_loops(config);
    eff.recurrent_kv_cache_mode = resolve_dory2_kv_mode(config);
    outReservation = aila::memory::dory2_session_memory(eff, maxSeqLen, maxRecurrentSnapshots);
    outVocabSize = config.vocab_size;
    return true;
}
