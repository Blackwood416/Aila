#include "MuseGlimmerBackend.hpp"
#include "../core/AurexBridge.hpp"
#include "../ops/MuseGlimmerOps.hpp"
#include "../profile/Profiling.hpp"
#include "../utils/DxgiMemory.hpp"
#include "../utils/EnvUtils.hpp"

#include <aurex/aurex.hpp>
#include <aurex/ops_mlx_quant.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace {

inline size_t align_up(size_t v, size_t a) noexcept {
    return (v + a - 1) & ~(a - 1);
}

inline float bf16_bits_to_f32(uint16_t h) noexcept {
    uint32_t u = static_cast<uint32_t>(h) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

inline std::string resolve_lm_prefix(const ModelWeights& weights) {
    if (weights.has_host("language_model.model.norm.weight") ||
        weights.has("language_model.model.norm.weight")) {
        return "language_model.model.";
    }
    if (weights.has_host("model.language_model.norm.weight") ||
        weights.has("model.language_model.norm.weight")) {
        return "model.language_model.";
    }
    return "model.";
}

inline std::string resolve_lm_head_prefix(const ModelWeights& weights,
                                          const std::string& lm_prefix) {
    if (weights.has_host("language_model.lm_head.weight") ||
        weights.has("language_model.lm_head.weight")) {
        return "language_model.lm_head";
    }
    if (weights.has_host(lm_prefix + "lm_head.weight") ||
        weights.has(lm_prefix + "lm_head.weight")) {
        return lm_prefix + "lm_head";
    }
    return "lm_head";
}

inline int kv_cap_for_layer(const MuseGlimmerTextConfig& cfg, int max_seq_len, int layer_idx) {
    if (cfg.is_sliding_layer(layer_idx) && cfg.sliding_window > 0) {
        // Reserve +32 extra slots beyond sliding_window so DFlash2 block_size=16
        // rollback never overwrites live window entries.
        return std::min(max_seq_len, cfg.sliding_window + 32);
    }
    return max_seq_len;
}

} // namespace

MuseGlimmerBackend::Session::Session(Context& ctx,
                                     const MuseGlimmerTextConfig& cfg,
                                     int max_seq_len,
                                     std::shared_ptr<const SessionOwner> owner)
    : context_(&ctx), owner_(std::move(owner)), max_seq_len_(max_seq_len) {
    layers_.resize(static_cast<size_t>(cfg.num_hidden_layers));
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        auto& lkv = layers_[static_cast<size_t>(l)];
        lkv.is_sliding = cfg.is_sliding_layer(l) && cfg.sliding_window > 0;
        lkv.kv_cap = kv_cap_for_layer(cfg, max_seq_len, l);
        lkv.k = Tensor::allocate(ctx, {cfg.num_key_value_heads, lkv.kv_cap, cfg.head_dim}, aila::DType::bf16);
        lkv.v = Tensor::allocate(ctx, {cfg.num_key_value_heads, lkv.kv_cap, cfg.head_dim}, aila::DType::bf16);
        cache_bytes_ += lkv.k.size_bytes() + lkv.v.size_bytes();
    }
}

MuseGlimmerBackend::Session::~Session() {
    if (context_) {
        try { context_->synchronize(); } catch (...) {}
    }
}

MuseGlimmerBackend::~MuseGlimmerBackend() {
    DestroyOffloadResources();
    if (offload_ctx_) {
        try { offload_ctx_->synchronize(); } catch (...) {}
        if (host_ids_scratch_) {
            sycl::free(host_ids_scratch_, offload_ctx_->queue());
            host_ids_scratch_ = nullptr;
        }
        if (host_embed_scratch_) {
            sycl::free(host_embed_scratch_, offload_ctx_->queue());
            host_embed_scratch_ = nullptr;
        }
    }
}

void MuseGlimmerBackend::DestroyOffloadResources() noexcept {
    if (offload_ctx_) {
        try { offload_ctx_->aurex().sync_all(); } catch (...) {}
        try { offload_ctx_->synchronize(); } catch (...) {}
    }
    copy_events_.reset();
    if (offload_ctx_) {
        for (uint8_t* p : staging_slabs_) {
            if (p) sycl::free(p, offload_ctx_->queue());
        }
        staging_slabs_.clear();
        for (auto& lw : layers_) {
            if (lw.host_slab) {
                sycl::free(lw.host_slab, offload_ctx_->queue());
                lw.host_slab = nullptr;
            }
        }
    }
    offload_layer_indices_.clear();
    layer_offload_ord_.clear();
}

bool MuseGlimmerBackend::load(Context& ctx,
                              ModelWeights& weights,
                              const ModelSpec& spec,
                              int max_seq_len,
                              std::string* error_message) {
    auto fail = [&](const std::string& msg) {
        if (error_message) *error_message = msg;
        return false;
    };

    if (!spec.is_mlx_affine() || spec.quantization.bits != 4 || spec.quantization.group_size != 64) {
        return fail("MuseGlimmerBackend currently requires MLX affine 4-bit (group_size=64) weights");
    }
    if (max_seq_len <= 0) {
        return fail("MuseGlimmerBackend: invalid max_seq_len");
    }

    DestroyOffloadResources();
    default_session_.reset();
    layers_.clear();
    session_owner_ = std::make_shared<SessionOwner>();
    offload_ctx_ = &ctx;
    cfg_ = spec.muse_glimmer;
    max_seq_len_ = max_seq_len;
    q_dim_ = cfg_.num_attention_heads * cfg_.head_dim;
    kv_dim_ = cfg_.num_key_value_heads * cfg_.head_dim;
    qkvg_dim_ = 2 * q_dim_ + 2 * kv_dim_;
    gpu_weight_bytes_ = 0;
    host_offload_bytes_ = 0;
    max_slab_bytes_ = 0;

    const std::string lm_prefix = resolve_lm_prefix(weights);
    const std::string head_prefix = resolve_lm_head_prefix(weights, lm_prefix);
    const int bits = spec.quantization.bits;
    const int gs = spec.quantization.group_size;

    // 1. Keep embed_tokens on Host (independent copy so all shard mmaps can be released!).
    const std::string embed_base = lm_prefix + "embed_tokens";
    if (!weights.has_host(embed_base + ".weight") ||
        !weights.has_host(embed_base + ".scales") ||
        !weights.has_host(embed_base + ".biases")) {
        return fail("MuseGlimmerBackend: missing MLX embed_tokens tensors at " + embed_base);
    }
    {
        const HostTensorView wv = weights.host_view(embed_base + ".weight");
        const HostTensorView sv = weights.host_view(embed_base + ".scales");
        const HostTensorView bv = weights.host_view(embed_base + ".biases");
        if (wv.dtype != DT_U32 || sv.dtype != DT_BF16 || bv.dtype != DT_BF16 ||
            wv.shape.size() != 2 || sv.shape != bv.shape) {
            return fail("MuseGlimmerBackend: invalid MLX embed_tokens dtype/shape");
        }
        const size_t w_off = 0;
        const size_t s_off = align_up(wv.bytes, 64);
        const size_t b_off = align_up(s_off + sv.bytes, 64);
        embed_host_.owned_bytes.resize(b_off + bv.bytes);
        std::memcpy(embed_host_.owned_bytes.data() + w_off, wv.ptr, wv.bytes);
        std::memcpy(embed_host_.owned_bytes.data() + s_off, sv.ptr, sv.bytes);
        std::memcpy(embed_host_.owned_bytes.data() + b_off, bv.ptr, bv.bytes);
        embed_host_.weight = reinterpret_cast<const uint32_t*>(embed_host_.owned_bytes.data() + w_off);
        embed_host_.scales = reinterpret_cast<const bf16*>(embed_host_.owned_bytes.data() + s_off);
        embed_host_.biases = reinterpret_cast<const bf16*>(embed_host_.owned_bytes.data() + b_off);
        embed_host_.vocab = wv.shape[0];
        embed_host_.hidden = cfg_.hidden_size;
        embed_host_.bits = bits;
        embed_host_.group_size = gs;
    }

    // 2. Upload final norm (standard RMSNorm, NO +1 offset) and lm_head to GPU.
    {
        const std::string norm_name = lm_prefix + "norm.weight";
        const HostTensorView nv = weights.host_view(norm_name);
        if (!nv.valid()) return fail("MuseGlimmerBackend: missing " + norm_name);
        final_norm_w_ = Tensor::allocate(ctx, nv.shape, aila::DType::bf16);
        ctx.memcpy_h2d(final_norm_w_.data(), nv.ptr, nv.bytes);
        gpu_weight_bytes_ += nv.bytes;
    }
    {
        const HostTensorView wv = weights.host_view(head_prefix + ".weight");
        const HostTensorView sv = weights.host_view(head_prefix + ".scales");
        const HostTensorView bv = weights.host_view(head_prefix + ".biases");
        if (!wv.valid() || !sv.valid() || !bv.valid() ||
            wv.dtype != DT_U32 || sv.dtype != DT_BF16 || bv.dtype != DT_BF16) {
            return fail("MuseGlimmerBackend: missing or invalid MLX lm_head at " + head_prefix);
        }
        lm_head_w_owned_ = Tensor::allocate(ctx, wv.shape, aila::DType::u32);
        lm_head_s_owned_ = Tensor::allocate(ctx, sv.shape, aila::DType::bf16);
        lm_head_b_owned_ = Tensor::allocate(ctx, bv.shape, aila::DType::bf16);
        ctx.memcpy_h2d(lm_head_w_owned_.data(), wv.ptr, wv.bytes);
        ctx.memcpy_h2d(lm_head_s_owned_.data(), sv.ptr, sv.bytes);
        ctx.memcpy_h2d(lm_head_b_owned_.data(), bv.ptr, bv.bytes);
        gpu_weight_bytes_ += wv.bytes + sv.bytes + bv.bytes;
        MlxAffineWeightRef head_ref{};
        head_ref.name = head_prefix;
        head_ref.packed_weight = &lm_head_w_owned_;
        head_ref.scales = &lm_head_s_owned_;
        head_ref.biases = &lm_head_b_owned_;
        head_ref.bits = bits;
        head_ref.group_size = gs;
        head_ref.out_features = wv.shape[0];
        head_ref.in_features = cfg_.hidden_size;
        std::string err;
        if (!lm_head_mlx_.init(ctx, head_ref, &err)) {
            return fail("MuseGlimmerBackend: lm_head init failed: " + err);
        }
    }

    // 3. Compute exact per-layer size and determine num_gpu_layers_ inside VRAM budget.
    auto compute_host_layer_layout = [&](int layer_idx, HostSlabLayout& out) -> bool {
        const std::string p = lm_prefix + "layers." + std::to_string(layer_idx) + ".";
        auto get_mat = [&](const std::string& base, size_t& wb, size_t& sb, size_t& bb, int& N, int& K) -> bool {
            const auto wv = weights.host_view(base + ".weight");
            const auto sv = weights.host_view(base + ".scales");
            const auto bv = weights.host_view(base + ".biases");
            if (!wv.valid() || !sv.valid() || !bv.valid()) return false;
            if (wv.dtype != DT_U32 || sv.dtype != DT_BF16 || bv.dtype != DT_BF16) return false;
            wb = wv.bytes; sb = sv.bytes; bb = bv.bytes;
            N = static_cast<int>(wv.shape[0]);
            K = static_cast<int>(sv.shape[1]) * gs;
            return true;
        };
        size_t qw, qs, qb, gw, gs_b, gb, kw, ks, kb, vw, vs, vb;
        size_t ow, os, ob, mgw, mgs, mgb, muw, mus, mub, dw, ds, db;
        int nq, kq, ng, kg, nk, kk, nv, kv, no, ko, nmg, kmg, nmu, kmu, nd, kd;
        if (!get_mat(p + "self_attn.q_proj", qw, qs, qb, nq, kq) ||
            !get_mat(p + "self_attn.gate_proj", gw, gs_b, gb, ng, kg) ||
            !get_mat(p + "self_attn.k_proj", kw, ks, kb, nk, kk) ||
            !get_mat(p + "self_attn.v_proj", vw, vs, vb, nv, kv) ||
            !get_mat(p + "self_attn.o_proj", ow, os, ob, no, ko) ||
            !get_mat(p + "mlp.gate_proj", mgw, mgs, mgb, nmg, kmg) ||
            !get_mat(p + "mlp.up_proj", muw, mus, mub, nmu, kmu) ||
            !get_mat(p + "mlp.down_proj", dw, ds, db, nd, kd)) {
            return false;
        }
        size_t off = 0;
        out.qkvg.w_off = off; off = align_up(off + qw + gw + kw + vw, 64);
        out.qkvg.s_off = off; off = align_up(off + qs + gs_b + ks + vs, 64);
        out.qkvg.b_off = off; off = align_up(off + qb + gb + kb + vb, 64);
        out.qkvg.out_features = nq + ng + nk + nv;
        out.qkvg.in_features = kq;
        out.qkvg.bits = bits; out.qkvg.group_size = gs;

        out.o.w_off = off; off = align_up(off + ow, 64);
        out.o.s_off = off; off = align_up(off + os, 64);
        out.o.b_off = off; off = align_up(off + ob, 64);
        out.o.out_features = no; out.o.in_features = ko;
        out.o.bits = bits; out.o.group_size = gs;

        out.gate_up.w_off = off; off = align_up(off + mgw + muw, 64);
        out.gate_up.s_off = off; off = align_up(off + mgs + mus, 64);
        out.gate_up.b_off = off; off = align_up(off + mgb + mub, 64);
        out.gate_up.out_features = nmg + nmu; out.gate_up.in_features = kmg;
        out.gate_up.bits = bits; out.gate_up.group_size = gs;

        out.down.w_off = off; off = align_up(off + dw, 64);
        out.down.s_off = off; off = align_up(off + ds, 64);
        out.down.b_off = off; off = align_up(off + db, 64);
        out.down.out_features = nd; out.down.in_features = kd;
        out.down.bits = bits; out.down.group_size = gs;

        out.total_bytes = align_up(off, 64);
        return true;
    };

    HostSlabLayout l0_layout{};
    if (!compute_host_layer_layout(0, l0_layout)) {
        return fail("MuseGlimmerBackend: missing layer 0 MLX weights under " + lm_prefix);
    }
    const size_t per_layer_bytes = l0_layout.total_bytes;

    size_t est_kv_bytes = 0;
    for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
        const size_t cap = static_cast<size_t>(kv_cap_for_layer(cfg_, max_seq_len, l));
        est_kv_bytes += 2 * static_cast<size_t>(cfg_.num_key_value_heads) * cap *
                        static_cast<size_t>(cfg_.head_dim) * sizeof(bf16);
    }

    const int override_gpu_layers = aila::env::read_int("AILA_MG_GPU_LAYERS", -1);
    const int reserve_mb = aila::env::read_int("AILA_MG_VRAM_RESERVE_MB", 1400);
    const std::string df2_env = aila::env::read_string("AILA_DFLASH2_MODEL", "");
    const bool has_df2 = !df2_env.empty();
    const bool df2_bf16_scales = aila::env::read_flag("AILA_DFLASH2_FRACQ4_BF16_SCALES", true);
    const size_t df2_reserve_bytes = has_df2
        ? (static_cast<size_t>(df2_bf16_scales ? 1625 : 1780) << 20)
        : 0;
    const size_t scratch_reserve_bytes = static_cast<size_t>(160) << 20;
    const int req_slots = aila::env::read_int("AILA_MG_STAGING_SLOTS", has_df2 ? 2 : 1);
    const int want_slots = std::clamp(req_slots, 1, 2);

    if (override_gpu_layers >= 0) {
        num_gpu_layers_ = std::clamp(override_gpu_layers, 0, cfg_.num_hidden_layers);
    } else {
        std::array<uint8_t, 8> luid{};
        aila::DxgiLocalVramInfo vram{};
        if (ctx.query_device_luid(luid)) {
            vram = aila::QueryDxgiLocalVramByLuid(luid.data());
        } else {
            vram = aila::QueryDxgiLocalVram();
        }
        size_t avail = vram.valid
            ? static_cast<size_t>(vram.availableBytes)
            : (static_cast<size_t>(14) << 30);
        const size_t fixed_overhead = (static_cast<size_t>(reserve_mb) << 20) +
                                      est_kv_bytes + scratch_reserve_bytes + df2_reserve_bytes;
        const size_t budget_for_layers = (avail > fixed_overhead) ? (avail - fixed_overhead) : 0;
        const int fit_all = static_cast<int>(budget_for_layers / per_layer_bytes);
        if (fit_all >= cfg_.num_hidden_layers) {
            num_gpu_layers_ = cfg_.num_hidden_layers;
        } else {
            const size_t want_bytes = static_cast<size_t>(want_slots) * per_layer_bytes;
            const size_t budget_want = (budget_for_layers > want_bytes) ? (budget_for_layers - want_bytes) : 0;
            const int fit_want = static_cast<int>(budget_want / per_layer_bytes);
            if (fit_want >= 1 || want_slots == 1) {
                num_gpu_layers_ = std::clamp(fit_want, 0, cfg_.num_hidden_layers - 1);
            } else {
                const size_t budget_1 = (budget_for_layers > per_layer_bytes) ? (budget_for_layers - per_layer_bytes) : 0;
                num_gpu_layers_ = std::clamp(static_cast<int>(budget_1 / per_layer_bytes), 0, cfg_.num_hidden_layers - 1);
            }
        }
        AILA_LOG_INFO("[MuseGlimmer VRAM Plan] avail=%.1fMB reserve=%dMB df2_reserve=%.1fMB kv_est=%.1fMB per_layer=%.1fMB want_slots=%d -> gpu_layers=%d/%d",
                      avail / (1024.0 * 1024.0), reserve_mb, df2_reserve_bytes / (1024.0 * 1024.0),
                      est_kv_bytes / (1024.0 * 1024.0), per_layer_bytes / (1024.0 * 1024.0),
                      want_slots, num_gpu_layers_, cfg_.num_hidden_layers);
    }

    const int num_offload = cfg_.num_hidden_layers - num_gpu_layers_;
    layer_offload_ord_.assign(static_cast<size_t>(cfg_.num_hidden_layers), -1);
    offload_layer_indices_.clear();
    if (num_offload > 0) {
        // Uniformly space offloaded layers across the stack so GPU-resident compute
        // always precedes and overlaps every asynchronous H2D staging transfer.
        offload_layer_indices_.reserve(static_cast<size_t>(num_offload));
        int prev = -1;
        for (int k = 0; k < num_offload; ++k) {
            int idx = ((k + 1) * cfg_.num_hidden_layers) / (num_offload + 1);
            if (idx <= prev) idx = prev + 1;
            const int max_allowed = cfg_.num_hidden_layers - (num_offload - k);
            if (idx > max_allowed) idx = max_allowed;
            layer_offload_ord_[static_cast<size_t>(idx)] = k;
            offload_layer_indices_.push_back(idx);
            prev = idx;
        }
        num_staging_slots_ = std::clamp(req_slots, 1, std::min(2, num_offload));
        copy_events_ = std::make_unique<aurex::EventPool>(
            ctx.aurex(), 2, /*host_visible=*/true, /*kernel_timestamp=*/false);
    } else {
        num_staging_slots_ = 0;
    }

    // 4. Load all 52 layers (GPU fused or Host pinned slab).
    layers_.resize(static_cast<size_t>(cfg_.num_hidden_layers));
    for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
        const std::string p = lm_prefix + "layers." + std::to_string(l) + ".";
        auto& lw = layers_[static_cast<size_t>(l)];
        lw.is_sliding = cfg_.is_sliding_layer(l) && cfg_.sliding_window > 0;
        lw.rope_theta = cfg_.rope_theta_for_layer(l);
        lw.on_gpu = (layer_offload_ord_[static_cast<size_t>(l)] < 0);

        auto upload_norm = [&](const std::string& name) -> Tensor {
            const auto hv = weights.host_view(name);
            if (!hv.valid()) {
                throw std::runtime_error("MuseGlimmerBackend: missing norm " + name);
            }
            Tensor t = Tensor::allocate(ctx, hv.shape, aila::DType::bf16);
            ctx.memcpy_h2d(t.data(), hv.ptr, hv.bytes);
            gpu_weight_bytes_ += hv.bytes;
            return t;
        };
        lw.input_ln_w = upload_norm(p + "input_layernorm.weight");
        lw.post_attn_ln_w = upload_norm(p + "post_attention_layernorm.weight");
        lw.pre_ffn_ln_w = upload_norm(p + "pre_feedforward_layernorm.weight");
        lw.post_ffn_ln_w = upload_norm(p + "post_feedforward_layernorm.weight");

        auto erase_mlx = [&](const std::string& base) {
            weights.erase(base + ".weight");
            weights.erase(base + ".scales");
            weights.erase(base + ".biases");
        };

        if (lw.on_gpu) {
            auto load_ref = [&](const std::string& base, MlxAffineWeightRef& ref) {
                std::string err;
                if (!LoadMlxAffineWeightRef(ctx, weights, base + ".weight", ref, bits, gs, &err)) {
                    throw std::runtime_error("MuseGlimmerBackend: " + err);
                }
            };
            MlxAffineWeightRef qr, gr, kr, vr, or_, mgr, mur, dr;
            load_ref(p + "self_attn.q_proj", qr);
            load_ref(p + "self_attn.gate_proj", gr);
            load_ref(p + "self_attn.k_proj", kr);
            load_ref(p + "self_attn.v_proj", vr);
            load_ref(p + "self_attn.o_proj", or_);
            load_ref(p + "mlp.gate_proj", mgr);
            load_ref(p + "mlp.up_proj", mur);
            load_ref(p + "mlp.down_proj", dr);

            MlxAffineLinear ql, gl, kl, vl, mgl, mul;
            std::string err;
            if (!ql.init(ctx, qr, &err) || !gl.init(ctx, gr, &err) ||
                !kl.init(ctx, kr, &err) || !vl.init(ctx, vr, &err) ||
                !lw.qkvg_proj.init_fused_rows(ctx, ql, gl, kl, vl, &err)) {
                throw std::runtime_error("MuseGlimmerBackend: fuse qkvg failed: " + err);
            }
            if (!mgl.init(ctx, mgr, &err) || !mul.init(ctx, mur, &err) ||
                !lw.gate_up_proj.init_fused_rows(ctx, mgl, mul, &err)) {
                throw std::runtime_error("MuseGlimmerBackend: fuse gate_up failed: " + err);
            }
            // Erase fused source tensors to avoid duplicate VRAM residency.
            erase_mlx(p + "self_attn.q_proj");
            erase_mlx(p + "self_attn.gate_proj");
            erase_mlx(p + "self_attn.k_proj");
            erase_mlx(p + "self_attn.v_proj");
            erase_mlx(p + "mlp.gate_proj");
            erase_mlx(p + "mlp.up_proj");

            if (!lw.o_proj.init(ctx, or_, &err) || !lw.down_proj.init(ctx, dr, &err)) {
                throw std::runtime_error("MuseGlimmerBackend: init o/down failed: " + err);
            }

            auto sum_mlx_bytes = [](const MlxAffineLinear& m) -> size_t {
                return m.packed_weight_tensor()->size_bytes() +
                       m.scales_tensor()->size_bytes() +
                       m.biases_tensor()->size_bytes();
            };
            gpu_weight_bytes_ += sum_mlx_bytes(lw.qkvg_proj) + sum_mlx_bytes(lw.o_proj) +
                                 sum_mlx_bytes(lw.gate_up_proj) + sum_mlx_bytes(lw.down_proj);
        } else {
            if (!compute_host_layer_layout(l, lw.slab_layout)) {
                return fail("MuseGlimmerBackend: failed to compute offload layout for layer " + std::to_string(l));
            }
            max_slab_bytes_ = std::max(max_slab_bytes_, lw.slab_layout.total_bytes);
            lw.host_slab = static_cast<uint8_t*>(sycl::malloc_host(lw.slab_layout.total_bytes, ctx.queue()));
            if (!lw.host_slab) {
                return fail("MuseGlimmerBackend: sycl::malloc_host failed for layer " + std::to_string(l));
            }
            auto pack_fused = [&](const MatSlice& dst, const std::vector<std::string>& bases) {
                size_t wo = dst.w_off, so = dst.s_off, bo = dst.b_off;
                for (const auto& base : bases) {
                    const auto wv = weights.host_view(base + ".weight");
                    const auto sv = weights.host_view(base + ".scales");
                    const auto bv = weights.host_view(base + ".biases");
                    std::memcpy(lw.host_slab + wo, wv.ptr, wv.bytes); wo += wv.bytes;
                    std::memcpy(lw.host_slab + so, sv.ptr, sv.bytes); so += sv.bytes;
                    std::memcpy(lw.host_slab + bo, bv.ptr, bv.bytes); bo += bv.bytes;
                }
            };
            pack_fused(lw.slab_layout.qkvg,
                       {p + "self_attn.q_proj", p + "self_attn.gate_proj",
                        p + "self_attn.k_proj", p + "self_attn.v_proj"});
            pack_fused(lw.slab_layout.o, {p + "self_attn.o_proj"});
            pack_fused(lw.slab_layout.gate_up, {p + "mlp.gate_proj", p + "mlp.up_proj"});
            pack_fused(lw.slab_layout.down, {p + "mlp.down_proj"});
            host_offload_bytes_ += lw.slab_layout.total_bytes;
        }
    }

    if (num_staging_slots_ > 0) {
        staging_slabs_.resize(static_cast<size_t>(num_staging_slots_), nullptr);
        for (int s = 0; s < num_staging_slots_; ++s) {
            staging_slabs_[static_cast<size_t>(s)] =
                static_cast<uint8_t*>(sycl::malloc_device(max_slab_bytes_, ctx.queue()));
            if (!staging_slabs_[static_cast<size_t>(s)]) {
                DestroyOffloadResources();
                return fail("MuseGlimmerBackend: failed to allocate GPU staging slab");
            }
            gpu_weight_bytes_ += max_slab_bytes_;
        }
    }

    // All required tensors are now in GPU memory or independent host buffers.
    weights.release_unused_shards({});

    default_session_ = CreateSession(ctx);
    ctx.synchronize();

    std::array<uint8_t, 8> post_luid{};
    aila::DxgiLocalVramInfo post_vram{};
    if (ctx.query_device_luid(post_luid)) {
        post_vram = aila::QueryDxgiLocalVramByLuid(post_luid.data());
    } else {
        post_vram = aila::QueryDxgiLocalVram();
    }
    const double post_free_mb = post_vram.valid ? (post_vram.availableBytes / (1024.0 * 1024.0)) : -1.0;

    AILA_LOG_INFO("[MuseGlimmer] Loaded text-only MLX4 model: layers=%d (gpu=%d, host=%d, staging=%d) H=%d I=%d nh=%d nkv=%d hd=%d sw=%d qk_scale=%.4f mult=%.6f cap=%.1f gpu_w=%.1fMB host_offload=%.1fMB kv_cap=%d kv_mb=%.1fMB dxgi_free=%.1fMB",
                  cfg_.num_hidden_layers, num_gpu_layers_, num_offload, num_staging_slots_,
                  cfg_.hidden_size, cfg_.intermediate_size,
                  cfg_.num_attention_heads, cfg_.num_key_value_heads, cfg_.head_dim,
                  cfg_.sliding_window, cfg_.qk_scale_factor,
                  cfg_.output_multiplier, cfg_.final_logit_softcapping,
                  gpu_weight_bytes_ / (1024.0 * 1024.0),
                  host_offload_bytes_ / (1024.0 * 1024.0),
                  max_seq_len_,
                  default_session_->CacheBytes() / (1024.0 * 1024.0),
                  post_free_mb);
    return true;
}

std::unique_ptr<MuseGlimmerBackend::Session> MuseGlimmerBackend::CreateSession(Context& ctx) {
    return std::unique_ptr<Session>(new Session(ctx, cfg_, max_seq_len_, session_owner_));
}

MuseGlimmerBackend::Session& MuseGlimmerBackend::DefaultSession(Context& ctx) {
    if (!default_session_) default_session_ = CreateSession(ctx);
    return *default_session_;
}

void MuseGlimmerBackend::reset() {
    if (default_session_) Reset(*default_session_);
}

void MuseGlimmerBackend::Reset(Session& session) {
    if (offload_ctx_) offload_ctx_->aurex().sync_all();
    if (session.context_) session.context_->synchronize();
    session.current_len_ = 0;
}

bool MuseGlimmerBackend::truncate_kv_cache(int new_len) {
    if (!default_session_) return true;
    return Truncate(*default_session_, new_len) == new_len;
}

int MuseGlimmerBackend::Truncate(Session& session, int new_length) {
    if (new_length < 0) new_length = 0;
    if (new_length > session.current_len_) return session.current_len_;
    // SWA ring keeps sliding_window + 32 slots so rollback <= 32 is always lossless.
    // Full attention layers retain all historical KV linearly.
    if (session.current_len_ - new_length > 32 && new_length > 0 && cfg_.sliding_window > 0) {
        // Beyond the rollback safety margin some SWA slots may have wrapped; force reset.
        session.current_len_ = 0;
        return 0;
    }
    session.current_len_ = new_length;
    return new_length;
}

void MuseGlimmerBackend::EnsureRuntimeBuffers(Context& ctx, int count) {
    if (count > buf_cap_) {
        buf_cap_ = std::max(count, std::max(buf_cap_ * 2, 16));
        const int64_t H = cfg_.hidden_size;
        const int64_t I = cfg_.intermediate_size;
        hidden_ = Tensor::allocate(ctx, {buf_cap_, H}, aila::DType::bf16);
        normed_ = Tensor::allocate(ctx, {buf_cap_, H}, aila::DType::bf16);
        qkvg_ = Tensor::allocate(ctx, {buf_cap_, qkvg_dim_}, aila::DType::bf16);
        q_buf_ = Tensor::allocate(ctx, {buf_cap_, q_dim_}, aila::DType::bf16);
        gate_buf_ = Tensor::allocate(ctx, {buf_cap_, q_dim_}, aila::DType::bf16);
        attn_out_ = Tensor::allocate(ctx, {buf_cap_, q_dim_}, aila::DType::bf16);
        proj_out_ = Tensor::allocate(ctx, {buf_cap_, H}, aila::DType::bf16);
        mlp_act_ = Tensor::allocate(ctx, {buf_cap_, I}, aila::DType::bf16);
        if (!logits_single_.valid()) {
            logits_single_ = Tensor::allocate(ctx, {1, cfg_.vocab_size}, aila::DType::bf16);
        }
    }
    if (count > 16) {
        EnsureUnfusedMlpBuffers(ctx, count);
    }
}

void MuseGlimmerBackend::EnsureUnfusedMlpBuffers(Context& ctx, int count) {
    if (count <= mlp_unfused_cap_) return;
    mlp_unfused_cap_ = std::max(count, std::max(mlp_unfused_cap_ * 2, 16));
    const int64_t I = cfg_.intermediate_size;
    mlp_hidden_ = Tensor::allocate(ctx, {mlp_unfused_cap_, 2 * I}, aila::DType::bf16);
    mlp_gate_ = Tensor::allocate(ctx, {mlp_unfused_cap_, I}, aila::DType::bf16);
    mlp_up_ = Tensor::allocate(ctx, {mlp_unfused_cap_, I}, aila::DType::bf16);
}

void MuseGlimmerBackend::EnsureEmbedHostScratch(Context& ctx, int count) {
    if (count <= host_embed_cap_) return;
    ctx.synchronize();
    if (host_ids_scratch_) sycl::free(host_ids_scratch_, ctx.queue());
    if (host_embed_scratch_) sycl::free(host_embed_scratch_, ctx.queue());
    host_embed_cap_ = std::max(count, std::max(host_embed_cap_ * 2, 32));
    host_ids_scratch_ = sycl::malloc_host<int>(static_cast<size_t>(host_embed_cap_), ctx.queue());
    host_embed_scratch_ = sycl::malloc_host<bf16>(
        static_cast<size_t>(host_embed_cap_) * static_cast<size_t>(cfg_.hidden_size), ctx.queue());
}

void MuseGlimmerBackend::LookupRawEmbeddingsHost(const int32_t* token_ids,
                                                 int count,
                                                 bf16* dst_host) const {
    if (!embed_host_.valid() || !token_ids || !dst_host || count <= 0) return;
    const int H = static_cast<int>(embed_host_.hidden);
    const int ng = H / embed_host_.group_size;
    const int words_per_row = H / 8; // 4-bit MLX
    for (int i = 0; i < count; ++i) {
        int tid = token_ids[i];
        if (tid < 0 || tid >= embed_host_.vocab) tid = 0;
        const uint32_t* w_row = embed_host_.weight + static_cast<size_t>(tid) * words_per_row;
        const bf16* s_row = embed_host_.scales + static_cast<size_t>(tid) * ng;
        const bf16* b_row = embed_host_.biases + static_cast<size_t>(tid) * ng;
        bf16* out_row = dst_host + static_cast<size_t>(i) * H;
        for (int g = 0; g < ng; ++g) {
            const float sc = static_cast<float>(s_row[g]);
            const float bi = static_cast<float>(b_row[g]);
            const int w0 = g * (embed_host_.group_size / 8); // 8 words per group of 64
            bf16* og = out_row + g * embed_host_.group_size;
            for (int w = 0; w < 8; ++w) {
                uint32_t word = w_row[w0 + w];
                for (int n = 0; n < 8; ++n) {
                    const uint32_t q = (word >> (n * 4)) & 0xFu;
                    og[w * 8 + n] = bf16(static_cast<float>(q) * sc + bi);
                }
            }
        }
    }
}

void MuseGlimmerBackend::EmbedTokensNormalized(Context& ctx,
                                               const int* token_ids_dev,
                                               int count,
                                               const int* host_token_ids,
                                               Tensor& dst) {
    EnsureEmbedHostScratch(ctx, count);
    const int32_t* ids = host_token_ids;
    if (!ids) {
        ctx.memcpy_d2h(host_ids_scratch_, token_ids_dev, static_cast<size_t>(count) * sizeof(int));
        ids = host_ids_scratch_;
    }
    LookupRawEmbeddingsHost(ids, count, host_embed_scratch_);
    const size_t bytes = static_cast<size_t>(count) * static_cast<size_t>(cfg_.hidden_size) * sizeof(bf16);
    ctx.memcpy_h2d(dst.data(), host_embed_scratch_, bytes);
    // MuseGlimmer target input applies weightless RMSNorm (eps=rms_norm_eps) to embeddings.
    ops::rms_norm_unweighted(ctx, dst, cfg_.rms_norm_eps, dst, count, cfg_.hidden_size);
}

void MuseGlimmerBackend::RunMlxView(Context& ctx,
                                    const uint8_t* slab_dev,
                                    const MatSlice& m,
                                    const bf16* x,
                                    bf16* y,
                                    int rows) const {
    const int packed_cols = static_cast<int>((static_cast<int64_t>(m.in_features) * m.bits) / 32);
    const auto w_v = aurex::TensorView::make_2d(
        const_cast<uint8_t*>(slab_dev + m.w_off), m.out_features, packed_cols, aurex::DType::U32);
    const auto s_v = aurex::TensorView::make_2d(
        const_cast<uint8_t*>(slab_dev + m.s_off), m.out_features, m.in_features / m.group_size, aurex::DType::BF16);
    const auto b_v = aurex::TensorView::make_2d(
        const_cast<uint8_t*>(slab_dev + m.b_off), m.out_features, m.in_features / m.group_size, aurex::DType::BF16);
    const auto x_v = aurex::TensorView::make_2d(const_cast<bf16*>(x), rows, m.in_features, aurex::DType::BF16);
    const auto y_v = aurex::TensorView::make_2d(y, rows, m.out_features, aurex::DType::BF16);
    if (rows <= 4) {
        aurex::gemv_mlx_affine_bf16(ctx.aurex(), w_v, s_v, b_v, x_v, y_v, m.bits, m.group_size);
    } else {
        aurex::gemm_mlx_affine_bf16(ctx.aurex(), x_v, w_v, s_v, b_v, y_v, m.bits, m.group_size);
    }
}

bool MuseGlimmerBackend::RunMlxGateUpSwigluView(Context& ctx,
                                                const uint8_t* slab_dev,
                                                const MatSlice& m,
                                                const bf16* x,
                                                bf16* y,
                                                int ff_dim,
                                                int rows) const {
    if (rows < 1 || rows > 16 || ff_dim <= 0 || m.out_features != 2 * ff_dim) return false;
    const bool single_pass_gemv = (rows <= 4) || (rows == 7) || (rows == 8);
    if (single_pass_gemv) {
        if (m.group_size != 64 || (m.in_features % 256) != 0) return false;
        const int packed_cols = static_cast<int>((static_cast<int64_t>(m.in_features) * m.bits) / 32);
        const auto w_v = aurex::TensorView::make_2d(
            const_cast<uint8_t*>(slab_dev + m.w_off), 2 * ff_dim, packed_cols, aurex::DType::U32);
        const auto s_v = aurex::TensorView::make_2d(
            const_cast<uint8_t*>(slab_dev + m.s_off), 2 * ff_dim, m.in_features / m.group_size, aurex::DType::BF16);
        const auto b_v = aurex::TensorView::make_2d(
            const_cast<uint8_t*>(slab_dev + m.b_off), 2 * ff_dim, m.in_features / m.group_size, aurex::DType::BF16);
        const auto x_v = aurex::TensorView::make_2d(const_cast<bf16*>(x), rows, m.in_features, aurex::DType::BF16);
        const auto y_v = aurex::TensorView::make_2d(y, rows, ff_dim, aurex::DType::BF16);
        aurex::gemv_mlx_affine_gate_up_swiglu_bf16(ctx.aurex(), w_v, s_v, b_v, x_v, y_v, m.bits, m.group_size);
        return true;
    }
    if (m.group_size != 64 || (m.in_features % 64) != 0 || (ff_dim % 64) != 0) return false;
    const int packed_cols = static_cast<int>((static_cast<int64_t>(m.in_features) * m.bits) / 32);
    const auto w_v = aurex::TensorView::make_2d(
        const_cast<uint8_t*>(slab_dev + m.w_off), 2 * ff_dim, packed_cols, aurex::DType::U32);
    const auto s_v = aurex::TensorView::make_2d(
        const_cast<uint8_t*>(slab_dev + m.s_off), 2 * ff_dim, m.in_features / m.group_size, aurex::DType::BF16);
    const auto b_v = aurex::TensorView::make_2d(
        const_cast<uint8_t*>(slab_dev + m.b_off), 2 * ff_dim, m.in_features / m.group_size, aurex::DType::BF16);
    const auto x_v = aurex::TensorView::make_2d(const_cast<bf16*>(x), rows, m.in_features, aurex::DType::BF16);
    const auto y_v = aurex::TensorView::make_2d(y, rows, ff_dim, aurex::DType::BF16);
    aurex::gemm_mlx_affine_gate_up_swiglu_bf16(ctx.aurex(), x_v, w_v, s_v, b_v, y_v, m.bits, m.group_size);
    return true;
}

void MuseGlimmerBackend::ForwardLmHeadRaw(Context& ctx,
                                          const bf16* hidden_dev,
                                          bf16* logits_dev,
                                          int rows) const {
    if (rows <= 0) return;
    Tensor x_v = Tensor::view(ctx, const_cast<bf16*>(hidden_dev), {rows, cfg_.hidden_size}, aila::DType::bf16);
    Tensor y_v = Tensor::view(ctx, logits_dev, {rows, cfg_.vocab_size}, aila::DType::bf16);
    lm_head_mlx_.forward(ctx, x_v, y_v, rows);
}

aila::DFlash2LmHeadL0Desc MuseGlimmerBackend::GetLmHeadL0Desc() const noexcept {
    aila::DFlash2LmHeadL0Desc desc{};
    if (!lm_head_mlx_.valid()) return desc;
    desc.kind = aila::DFlash2LmHeadL0Desc::Kind::MLX;
    desc.weight_ptr = lm_head_mlx_.packed_weight_tensor()->data();
    desc.scale_ptr = lm_head_mlx_.scales_tensor()->data();
    desc.bias_ptr = lm_head_mlx_.biases_tensor()->data();
    desc.scale_is_bf16 = (lm_head_mlx_.scales_tensor()->dtype() == aila::DType::bf16);
    desc.group_size = lm_head_mlx_.group_size();
    desc.bits = lm_head_mlx_.bits();
    return desc;
}

Tensor& MuseGlimmerBackend::forward(Context& ctx, const int* token_ids_device, int seq_len) {
    return Forward(ctx, DefaultSession(ctx), token_ids_device, seq_len, ForwardOptions{});
}

Tensor& MuseGlimmerBackend::forward(Context& ctx, const int* token_ids_device, int seq_len,
                                    const ForwardOptions& options) {
    return Forward(ctx, DefaultSession(ctx), token_ids_device, seq_len, options);
}

Tensor& MuseGlimmerBackend::Forward(Context& ctx,
                                    Session& session,
                                    const int* token_ids_device,
                                    int count,
                                    const ForwardOptions& options) {
    if (count <= 0) {
        throw std::invalid_argument("MuseGlimmerBackend::Forward: count must be > 0");
    }
    const int start_pos = session.current_len_;
    if (start_pos + count > session.max_seq_len_) {
        throw std::out_of_range("MuseGlimmerBackend::Forward: context exceeds max_seq_len");
    }

    static const bool s_mg_prof = aila::env::read_flag("AILA_MG_PROFILE", false);
    using Clock = std::chrono::steady_clock;
    auto ms_since = [](Clock::time_point a, Clock::time_point b) -> double {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };
    const auto tf0 = s_mg_prof ? Clock::now() : Clock::time_point{};
    double copy_wait_ms = 0.0;
    double slot_wait_ms = 0.0;

    EnsureRuntimeBuffers(ctx, count);
    const int H = cfg_.hidden_size;
    const int I = cfg_.intermediate_size;
    const int L = cfg_.num_hidden_layers;

    EmbedTokensNormalized(ctx, token_ids_device, count, options.host_token_ids, hidden_);
    const auto t_embed_end = s_mg_prof ? Clock::now() : Clock::time_point{};
    const double embed_ms = s_mg_prof ? ms_since(tf0, t_embed_end) : 0.0;

    // DFlash2 auxiliary hidden state capture pointer
    const std::vector<int>* cap_layers = dflash2_capture_.capture_layer_indices;
    bf16* cap_buf = dflash2_capture_.aux_hidden_concat_dev;
    const int cap_max_rows = dflash2_capture_.aux_max_rows;
    size_t next_cap_idx = 0;

    // Zero-bubble double-buffered Copy Engine prefetch for host-offloaded layers
    const int num_offload = static_cast<int>(offload_layer_indices_.size());
    auto& actx = ctx.aurex();
    sycl::event slot_compute_done[2]{};
    bool slot_compute_pending[2]{false, false};
    if (num_offload > 0 && num_staging_slots_ > 0 && copy_events_) {
        const auto& off0 = layers_[static_cast<size_t>(offload_layer_indices_[0])];
        copy_events_->reset(0);
        actx.copy_async(staging_slabs_[0], off0.host_slab,
                        off0.slab_layout.total_bytes, copy_events_->event(0));
        if (num_staging_slots_ >= 2 && num_offload >= 2) {
            const auto& off1 = layers_[static_cast<size_t>(offload_layer_indices_[1])];
            copy_events_->reset(1);
            actx.copy_async(staging_slabs_[1], off1.host_slab,
                            off1.slab_layout.total_bytes, copy_events_->event(1));
        }
    }

    for (int l = 0; l < L; ++l) {
        // Capture layer entry hidden state for DFlash2 (matches target_layer_ids + 1 convention).
        if (cap_layers && cap_buf && count <= cap_max_rows &&
            next_cap_idx < cap_layers->size() &&
            (*cap_layers)[next_cap_idx] == l) {
            const size_t num_taps = cap_layers->size();
            const size_t tap_stride = num_taps * static_cast<size_t>(H);
            const size_t tap_off = next_cap_idx * static_cast<size_t>(H);
            const bf16* src_h = static_cast<const bf16*>(hidden_.data());
            bf16* dst_c = cap_buf;
            ctx.queue().submit([&](sycl::handler& cgh) {
                cgh.parallel_for(
                    sycl::range<1>(static_cast<size_t>(count) * static_cast<size_t>(H)),
                    [=](sycl::id<1> idx) {
                        const size_t i = idx[0];
                        const size_t r = i / static_cast<size_t>(H);
                        const size_t c = i - r * static_cast<size_t>(H);
                        dst_c[r * tap_stride + tap_off + c] = src_h[i];
                    });
            });
            ++next_cap_idx;
        }

        auto& lw = layers_[static_cast<size_t>(l)];
        auto& lkv = session.layers_[static_cast<size_t>(l)];
        const uint8_t* slab_dev = nullptr;
        int cur_slot = 0;
        int off_idx = -1;

        if (!lw.on_gpu) {
            off_idx = layer_offload_ord_[static_cast<size_t>(l)];
            cur_slot = (num_staging_slots_ > 1) ? (off_idx & 1) : 0;
            slab_dev = staging_slabs_[static_cast<size_t>(cur_slot)];
            if (copy_events_) {
                if (num_staging_slots_ >= 2 && off_idx >= 1 && off_idx + 1 < num_offload) {
                    const int prev_slot = cur_slot ^ 1;
                    if (slot_compute_pending[prev_slot]) {
                        const auto ts0 = s_mg_prof ? Clock::now() : Clock::time_point{};
                        slot_compute_done[prev_slot].wait();
                        if (s_mg_prof) slot_wait_ms += ms_since(ts0, Clock::now());
                        slot_compute_pending[prev_slot] = false;
                    }
                    const auto& next_lw = layers_[static_cast<size_t>(offload_layer_indices_[static_cast<size_t>(off_idx + 1)])];
                    copy_events_->reset(static_cast<uint32_t>(prev_slot));
                    actx.copy_async(staging_slabs_[static_cast<size_t>(prev_slot)],
                                    next_lw.host_slab, next_lw.slab_layout.total_bytes,
                                    copy_events_->event(static_cast<uint32_t>(prev_slot)));
                }
                const auto tc0 = s_mg_prof ? Clock::now() : Clock::time_point{};
                if (zeEventHostSynchronize(copy_events_->event(static_cast<uint32_t>(cur_slot)), UINT64_MAX) != ZE_RESULT_SUCCESS) {
                    throw std::runtime_error("MuseGlimmerBackend: zeEventHostSynchronize failed waiting for H2D copy");
                }
                if (s_mg_prof) copy_wait_ms += ms_since(tc0, Clock::now());
            } else {
                ctx.memcpy_h2d(staging_slabs_[0], lw.host_slab, lw.slab_layout.total_bytes);
            }
        }

        // 1. Pre-attention zero-centered RMSNorm (eps = rms_norm_eps)
        ops::rms_norm_unit_offset(ctx, hidden_, lw.input_ln_w, cfg_.rms_norm_eps, normed_, count, H);

        // 2. Fused Q/Gate/K/V projection
        if (lw.on_gpu) {
            lw.qkvg_proj.forward(ctx, normed_, qkvg_, count);
        } else {
            RunMlxView(ctx, slab_dev, lw.slab_layout.qkvg,
                       normed_.data_as<bf16>(), qkvg_.data_as<bf16>(), count);
        }

        // 3. Per-head weightless QK-norm + Q pre-scale + optional NEOX RoPE + KV cache write
        ops::muse_glimmer_qk_norm_rope_kv_write(
            ctx, qkvg_, q_buf_, gate_buf_, lkv.k, lkv.v,
            count, start_pos, lkv.kv_cap,
            cfg_.num_attention_heads, cfg_.num_key_value_heads, cfg_.head_dim,
            cfg_.rms_norm_eps, cfg_.qk_scale_factor, lw.rope_theta, lkv.is_sliding);

        // 4. Online-softmax causal GQA attention + fused sigmoid(gate)
        ops::muse_glimmer_attention(
            ctx, q_buf_, gate_buf_, lkv.k, lkv.v, attn_out_,
            count, start_pos, lkv.kv_cap,
            cfg_.num_attention_heads, cfg_.num_key_value_heads, cfg_.head_dim,
            lkv.is_sliding ? cfg_.sliding_window : 0);

        // 5. O proj + post-attention zero-centered RMSNorm (eps = post_norm_eps) + residual
        if (lw.on_gpu) {
            lw.o_proj.forward(ctx, attn_out_, proj_out_, count);
        } else {
            RunMlxView(ctx, slab_dev, lw.slab_layout.o,
                       attn_out_.data_as<bf16>(), proj_out_.data_as<bf16>(), count);
        }
        ops::rms_norm_unit_offset(ctx, proj_out_, lw.post_attn_ln_w, cfg_.post_norm_eps, proj_out_, count, H);
        ops::residual_add(ctx, hidden_, proj_out_, count * H);

        // 6. Pre-FFN zero-centered RMSNorm (eps = rms_norm_eps) + SwiGLU MLP
        ops::rms_norm_unit_offset(ctx, hidden_, lw.pre_ffn_ln_w, cfg_.rms_norm_eps, normed_, count, H);
        bool did_fused_swiglu = false;
        if (lw.on_gpu) {
            did_fused_swiglu = MlxAffineLinear::try_forward_decode_gate_up_swiglu(
                ctx, lw.gate_up_proj, normed_, mlp_act_, I, count);
        } else {
            did_fused_swiglu = RunMlxGateUpSwigluView(
                ctx, slab_dev, lw.slab_layout.gate_up,
                normed_.data_as<bf16>(), mlp_act_.data_as<bf16>(), I, count);
        }
        if (!did_fused_swiglu) {
            EnsureUnfusedMlpBuffers(ctx, count);
            if (lw.on_gpu) {
                lw.gate_up_proj.forward(ctx, normed_, mlp_hidden_, count);
            } else {
                RunMlxView(ctx, slab_dev, lw.slab_layout.gate_up,
                           normed_.data_as<bf16>(), mlp_hidden_.data_as<bf16>(), count);
            }
            ops::split_gate_up(ctx, mlp_hidden_, mlp_gate_, mlp_up_, count, I);
            ops::swiglu(ctx, mlp_gate_, mlp_up_, mlp_act_, count * I);
        }

        if (lw.on_gpu) {
            lw.down_proj.forward(ctx, mlp_act_, proj_out_, count);
        } else {
            RunMlxView(ctx, slab_dev, lw.slab_layout.down,
                       mlp_act_.data_as<bf16>(), proj_out_.data_as<bf16>(), count);
        }

        // 7. Post-FFN zero-centered RMSNorm (eps = post_norm_eps) + residual
        ops::rms_norm_unit_offset(ctx, proj_out_, lw.post_ffn_ln_w, cfg_.post_norm_eps, proj_out_, count, H);
        ops::residual_add(ctx, hidden_, proj_out_, count * H);

        if (!lw.on_gpu && copy_events_) {
            slot_compute_done[cur_slot] = ctx.queue().ext_oneapi_submit_barrier();
            slot_compute_pending[cur_slot] = true;
            if (num_staging_slots_ == 1 && off_idx + 1 < num_offload) {
                const auto ts0 = s_mg_prof ? Clock::now() : Clock::time_point{};
                slot_compute_done[0].wait();
                if (s_mg_prof) slot_wait_ms += ms_since(ts0, Clock::now());
                slot_compute_pending[0] = false;
                const auto& next_lw = layers_[static_cast<size_t>(offload_layer_indices_[static_cast<size_t>(off_idx + 1)])];
                copy_events_->reset(0);
                actx.copy_async(staging_slabs_[0], next_lw.host_slab,
                                next_lw.slab_layout.total_bytes, copy_events_->event(0));
            }
        }
    }

    session.current_len_ += count;

    if (!options.need_logits) {
        if (s_mg_prof) {
            ctx.synchronize();
            const double tot_ms = ms_since(tf0, Clock::now());
            AILA_LOG_INFO("[MG Prof] count=%d pos=%d embed=%.2f copy_wait=%.2f slot_wait=%.2f lmhead=0.00 total=%.2f ms",
                          count, start_pos, embed_ms, copy_wait_ms, slot_wait_ms, tot_ms);
        }
        return logits_single_;
    }

    const auto t_lm0 = s_mg_prof ? Clock::now() : Clock::time_point{};
    const int logit_rows = options.decode_verification ? count : 1;
    const int src_row_off = options.decode_verification ? 0 : (count - 1);
    Tensor final_in = Tensor::view(
        ctx, hidden_.data_as<bf16>() + static_cast<size_t>(src_row_off) * H,
        {logit_rows, H}, aila::DType::bf16);
    Tensor final_normed = Tensor::view(ctx, normed_.data_as<bf16>(), {logit_rows, H}, aila::DType::bf16);
    ops::rms_norm(ctx, final_in, final_norm_w_, cfg_.rms_norm_eps, final_normed, logit_rows, H);

    if (logit_rows == 1) {
        lm_head_mlx_.forward(ctx, final_normed, logits_single_, 1);
        ops::muse_glimmer_scale_softcap_bf16(
            ctx, logits_single_, cfg_.output_multiplier, cfg_.final_logit_softcapping, cfg_.vocab_size);
        if (s_mg_prof) {
            ctx.synchronize();
            const auto t_end = Clock::now();
            AILA_LOG_INFO("[MG Prof] count=%d pos=%d embed=%.2f copy_wait=%.2f slot_wait=%.2f lmhead=%.2f total=%.2f ms",
                          count, start_pos, embed_ms, copy_wait_ms, slot_wait_ms,
                          ms_since(t_lm0, t_end), ms_since(tf0, t_end));
        }
        return logits_single_;
    }

    if (!logits_.valid() || logits_.shape(0) < logit_rows) {
        logits_ = Tensor::allocate(ctx, {std::max(logit_rows, 16), cfg_.vocab_size}, aila::DType::bf16);
    }
    Tensor logits_view = Tensor::view(ctx, logits_.data_as<bf16>(), {logit_rows, cfg_.vocab_size}, aila::DType::bf16);
    lm_head_mlx_.forward(ctx, final_normed, logits_view, logit_rows);
    ops::muse_glimmer_scale_softcap_bf16(
        ctx, logits_view, cfg_.output_multiplier, cfg_.final_logit_softcapping, logit_rows * cfg_.vocab_size);
    if (s_mg_prof) {
        ctx.synchronize();
        const auto t_end = Clock::now();
        AILA_LOG_INFO("[MG Prof] count=%d pos=%d embed=%.2f copy_wait=%.2f slot_wait=%.2f lmhead=%.2f total=%.2f ms",
                      count, start_pos, embed_ms, copy_wait_ms, slot_wait_ms,
                      ms_since(t_lm0, t_end), ms_since(tf0, t_end));
    }
    return logits_;
}
