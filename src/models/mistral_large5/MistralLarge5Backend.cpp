#include "MistralLarge5Backend.hpp"
#include "lora/LoraApplier.hpp"
#include "base/ResourceConfig.hpp"
#include "memory/SessionMemory.hpp"
#include "core/AurexBridge.hpp"
#include "ops/mistral_large5/MistralLarge5L0Ops.hpp"
#include "ops/mistral_large5/MistralLarge5Ops.hpp"
#include "base/Profiling.hpp"
#include "base/EnvUtils.hpp"

#include <aurex/ops_mlx_quant.hpp>
#include <aurex/ops_mxfp4.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace {

inline void set_err(std::string* err, const std::string& msg) {
    if (err) *err = msg;
}

inline int read_nonneg_env_int(const char* name, int default_val) {
    const std::string s = aila::env::read_string(name, "");
    if (s.empty()) return default_val;
    char* end = nullptr;
    const long v = std::strtol(s.c_str(), &end, 10);
    return (end != s.c_str() && v >= 0) ? static_cast<int>(v) : default_val;
}

inline void ml5_l0_check(ze_result_t res, const char* what) {
    if (res != ZE_RESULT_SUCCESS) {
        throw std::runtime_error(std::string("MistralLarge5 L0 error at ") + what +
                                 " (ze_result=0x" + std::to_string(static_cast<unsigned int>(res)) + ")");
    }
}

inline void ml5_l0_barrier(ze_command_list_handle_t cl, ze_event_handle_t signal_ev = nullptr) {
    ml5_l0_check(zeCommandListAppendBarrier(cl, signal_ev, 0, nullptr), "zeCommandListAppendBarrier");
}

inline ze_command_list_handle_t create_regular_cl(aurex::Context& actx) {
    ze_command_list_desc_t desc{ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC};
    desc.commandQueueGroupOrdinal = actx.compute_ordinal();
    ze_command_list_handle_t cl = nullptr;
    ml5_l0_check(zeCommandListCreate(actx.ze_context(), actx.ze_device(), &desc, &cl), "zeCommandListCreate");
    return cl;
}

// Exact IEEE-754 binary16 -> binary32 conversion (handles subnormals, normals, inf, nan).
inline float fp16_bits_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t out = 0;
    if (exp == 0u) {
        if (mant == 0u) {
            out = sign;
        } else {
            uint32_t m = mant;
            uint32_t e = 127u - 14u;
            while ((m & 0x0400u) == 0u) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            out = sign | (e << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &out, sizeof(float));
    return f;
}

void convert_param_to_f32(const HostTensorView& pv, const std::string& label, std::vector<float>& dst) {
    const size_t n = static_cast<size_t>(pv.numel());
    dst.resize(n);
    if (pv.dtype == DT_F16) {
        const auto* src = reinterpret_cast<const uint16_t*>(pv.ptr);
        for (size_t i = 0; i < n; ++i) dst[i] = fp16_bits_to_f32(src[i]);
    } else if (pv.dtype == DT_F32) {
        std::memcpy(dst.data(), pv.ptr, n * sizeof(float));
    } else if (pv.dtype == DT_BF16) {
        const auto* src = reinterpret_cast<const uint16_t*>(pv.ptr);
        for (size_t i = 0; i < n; ++i) {
            uint32_t u = static_cast<uint32_t>(src[i]) << 16;
            std::memcpy(&dst[i], &u, sizeof(float));
        }
    } else {
        throw std::runtime_error("Unsupported MLX scale/bias dtype for " + label);
    }
}

void append_mlx_gemv_l0(aurex::Context& actx, ze_command_list_handle_t cl,
                        const MlxAffineLinear& lin, void* x_ptr, void* y_ptr) {
    const int N = lin.out_features();
    const int K = lin.in_features();
    const int gs = lin.group_size();
    const int bits = lin.bits();
    const int k_words = static_cast<int>((static_cast<int64_t>(K) * bits) / 32);
    const auto s_dt = aila::aurex_bridge::to_aurex_dtype(lin.scales_tensor()->dtype());
    const auto w_v = aurex::TensorView::make_2d(
        const_cast<void*>(lin.packed_weight_tensor()->data()), N, k_words, aurex::DType::U32);
    const auto s_v = aurex::TensorView::make_2d(
        const_cast<void*>(lin.scales_tensor()->data()), N, K / gs, s_dt);
    const auto b_v = aurex::TensorView::make_2d(
        const_cast<void*>(lin.biases_tensor()->data()), N, K / gs, s_dt);
    const auto x_v = aurex::TensorView::make_1d(x_ptr, K, aurex::DType::BF16);
    const auto y_v = aurex::TensorView::make_1d(y_ptr, N, aurex::DType::BF16);
    (void)aurex::detail::append_gemv_mlx_affine_bf16_l0(
        actx, cl, w_v, s_v, b_v, x_v, y_v, bits, gs);
}

std::atomic<uint64_t> g_next_ml5_session_id{1};

} // namespace

void MistralLarge5Backend::L0DecodePlan::destroy() noexcept {
    if (actx) {
        try { actx->sync_compute(); } catch (...) {}
    }
    if (sync_slots_cl) {
        (void)zeCommandListDestroy(sync_slots_cl);
        sync_slots_cl = nullptr;
    }
    if (sparse_cl) {
        (void)zeCommandListDestroy(sparse_cl);
        sparse_cl = nullptr;
    }
    if (full_cl) {
        (void)zeCommandListDestroy(full_cl);
        full_cl = nullptr;
    }
    if (d_kv_pos && owner_ctx) {
        try { owner_ctx->free_device(d_kv_pos); } catch (...) {}
        d_kv_pos = nullptr;
    }
    if (d_argmax_scratch && owner_ctx) {
        try { owner_ctx->free_device(d_argmax_scratch); } catch (...) {}
        d_argmax_scratch = nullptr;
    }
    if (d_argmax_out && owner_ctx) {
        try { owner_ctx->free_device(d_argmax_out); } catch (...) {}
        d_argmax_out = nullptr;
    }
    if (actx) {
        auto& q = actx->sycl_queue();
        auto free_h = [&](auto*& p) {
            if (p) {
                try { sycl::free(p, q); } catch (...) {}
                p = nullptr;
            }
        };
        free_h(h_kv_pos);
        free_h(h_argmax_out);
        free_h(h_slot_table);
        free_h(h_embed_pinned);
        free_h(h_topk_ids);
        free_h(h_moe_z);
        free_h(h_gpu_w1_h);
        free_h(h_cpu_out);
        free_h(h_cpu_mask);
    }
    events.reset();
    slot_table_bytes = 0;
    slot_table_gen = 0;
    session_id = 0;
    session_gen = 0;
    scratch_gen = 0;
    num_moe_layers = 0;
    top_k = 0;
    latent_size = 0;
    actx = nullptr;
    owner_ctx = nullptr;
}

MistralLarge5Backend::Session::Session(Context& ctx,
                                       const MistralLarge5TextConfig& cfg,
                                       int max_seq_len,
                                       std::shared_ptr<const SessionOwner> owner)
    : context_(&ctx),
      owner_(std::move(owner)),
      session_id_(g_next_ml5_session_id.fetch_add(1, std::memory_order_relaxed)),
      buffer_gen_(1),
      max_seq_len_(max_seq_len) {
    const int H = cfg.linear_num_key_heads;
    const int nh = cfg.linear_num_householder;
    const int kd = cfg.linear_key_head_dim;
    const int vd = cfg.linear_value_head_dim;
    const int K = cfg.linear_conv_kernel_dim;
    layers_.resize(cfg.blocks.size());
    for (size_t i = 0; i < cfg.blocks.size(); ++i) {
        auto& ls = layers_[i];
        ls.is_linear = (cfg.blocks[i].mixer_type == "linear_attention");
        if (ls.is_linear) {
            ls.q_conv_state = Tensor::allocate(ctx, {K - 1, H * kd}, aila::DType::bf16);
            ls.k_conv_state = Tensor::allocate(ctx, {K - 1, H * nh * kd}, aila::DType::bf16);
            ls.v_conv_state = Tensor::allocate(ctx, {K - 1, H * nh * vd}, aila::DType::bf16);
            ls.ssm_state = Tensor::allocate(ctx, {H, vd, kd}, aila::DType::f32);
            ctx.queue().memset(ls.q_conv_state.data(), 0, ls.q_conv_state.size_bytes());
            ctx.queue().memset(ls.k_conv_state.data(), 0, ls.k_conv_state.size_bytes());
            ctx.queue().memset(ls.v_conv_state.data(), 0, ls.v_conv_state.size_bytes());
            ctx.queue().memset(ls.ssm_state.data(), 0, ls.ssm_state.size_bytes());
            cache_bytes_ += ls.q_conv_state.size_bytes() + ls.k_conv_state.size_bytes() +
                            ls.v_conv_state.size_bytes() + ls.ssm_state.size_bytes();
        } else {
            ls.k_cache = Tensor::allocate(ctx, {cfg.num_key_value_heads, max_seq_len, cfg.head_dim}, aila::DType::bf16);
            ls.v_cache = Tensor::allocate(ctx, {cfg.num_key_value_heads, max_seq_len, cfg.head_dim}, aila::DType::bf16);
            ls.idx_k_cache = Tensor::allocate(ctx, {max_seq_len, cfg.index_head_dim}, aila::DType::bf16);
            cache_bytes_ += ls.k_cache.size_bytes() + ls.v_cache.size_bytes() + ls.idx_k_cache.size_bytes();
        }
    }
    ctx.synchronize();
}

MistralLarge5Backend::Session::~Session() {
    if (auto mgr = slot_manager_.lock()) {
        mgr->ReleaseSlot(slot_handle_);
    }
    if (context_) {
        try { context_->synchronize(); } catch (...) {}
    }
}

MistralLarge5Backend::~MistralLarge5Backend() {
    ReleaseAttachedCapabilities();
    if (profile_enabled_ && prof_decode_steps_ > 0) {
        LogProfileSummary("final");
    }
    // Drain and destroy L0 command list before releasing expert cache device arenas.
    l0_plan_.reset();
    expert_cache_.Release();
    if (ctx_) {
        try { ctx_->synchronize(); } catch (...) {}
    }
}

void MistralLarge5Backend::LogProfileSummary(const char* tag) const {
    if (prof_decode_steps_ == 0) return;
    const double n = static_cast<double>(prof_decode_steps_);
    const auto& st = expert_cache_.Stats();
    AILA_LOG_INFO("[ML5 Profile:%s] steps=%llu total=%.2f ms/tok (router_down=%.2f attn_shared=%.2f gpu_moe=%.2f cpu_join=%.2f up_add=%.2f lm_head=%.2f) hit=%.1f%% (%llu/%llu) cpu_cold=%llu swaps=%llu",
                  tag,
                  static_cast<unsigned long long>(prof_decode_steps_),
                  prof_total_ms_ / n,
                  prof_router_down_ms_ / n,
                  prof_attn_shared_ms_ / n,
                  prof_gpu_moe_ms_ / n,
                  prof_cpu_join_ms_ / n,
                  prof_up_add_ms_ / n,
                  prof_lm_head_ms_ / n,
                  st.hit_rate() * 100.0,
                  static_cast<unsigned long long>(st.cache_hits),
                  static_cast<unsigned long long>(st.cache_hits + st.cache_misses),
                  static_cast<unsigned long long>(st.cpu_cold_experts),
                  static_cast<unsigned long long>(st.swaps_executed));
}

bool MistralLarge5Backend::LoadOwnedMlxF16(Context& ctx,
                                           const ModelWeights& weights,
                                           const std::string& base_name,
                                           int bits,
                                           int group_size,
                                           OwnedMlx& dst,
                                           std::string* error_message) {
    const auto wv = weights.host_view(base_name + ".weight");
    const auto sv = weights.host_view(base_name + ".scales");
    const auto bv = weights.host_view(base_name + ".biases");
    if (!wv.valid() || !sv.valid() || !bv.valid()) {
        set_err(error_message, "MistralLarge5Backend: missing MLX tensor group " + base_name);
        return false;
    }
    if (wv.shape.size() != 2 || sv.shape.size() != 2 || bv.shape.size() != 2) {
        set_err(error_message, "MistralLarge5Backend: non-2D MLX tensor group " + base_name);
        return false;
    }
    dst.w = Tensor::allocate(ctx, wv.shape, aila::DType::u32);
    ctx.memcpy_h2d(dst.w.data(), wv.ptr, wv.bytes);
    backbone_gpu_bytes_ += wv.bytes;

    if (bits == 8 && sv.dtype == DT_F16 && bv.dtype == DT_F16) {
        dst.s = Tensor::allocate(ctx, sv.shape, aila::DType::f16);
        dst.b = Tensor::allocate(ctx, bv.shape, aila::DType::f16);
        ctx.memcpy_h2d(dst.s.data(), sv.ptr, sv.bytes);
        ctx.memcpy_h2d(dst.b.data(), bv.ptr, bv.bytes);
        backbone_gpu_bytes_ += sv.bytes + bv.bytes;
    } else {
        std::vector<float> tmp;
        dst.s = Tensor::allocate(ctx, sv.shape, aila::DType::f32);
        convert_param_to_f32(sv, base_name + ".scales", tmp);
        ctx.memcpy_h2d(dst.s.data(), tmp.data(), tmp.size() * sizeof(float));
        backbone_gpu_bytes_ += tmp.size() * sizeof(float);

        dst.b = Tensor::allocate(ctx, bv.shape, aila::DType::f32);
        convert_param_to_f32(bv, base_name + ".biases", tmp);
        ctx.memcpy_h2d(dst.b.data(), tmp.data(), tmp.size() * sizeof(float));
        backbone_gpu_bytes_ += tmp.size() * sizeof(float);
    }

    MlxAffineWeightRef ref{};
    ref.name = base_name;
    ref.packed_weight = &dst.w;
    ref.scales = &dst.s;
    ref.biases = &dst.b;
    ref.bits = bits;
    ref.group_size = group_size;
    ref.out_features = wv.shape[0];
    ref.in_features = sv.shape[1] * group_size;
    return dst.lin.init(ctx, ref, error_message);
}

bool MistralLarge5Backend::LoadOwnedMlxF16Fused(Context& ctx,
                                                const ModelWeights& weights,
                                                const std::vector<std::string>& base_names,
                                                int bits,
                                                int group_size,
                                                OwnedMlx& dst,
                                                std::string* error_message) {
    if (base_names.empty()) {
        set_err(error_message, "MistralLarge5Backend: empty fused MLX base_names");
        return false;
    }
    struct Views {
        HostTensorView w, s, b;
    };
    std::vector<Views> parts;
    parts.reserve(base_names.size());
    int64_t total_out = 0;
    int64_t w_cols = 0, s_cols = 0, b_cols = 0;
    int s_dt = -1, b_dt = -1;
    for (const auto& name : base_names) {
        Views v{weights.host_view(name + ".weight"),
                weights.host_view(name + ".scales"),
                weights.host_view(name + ".biases")};
        if (!v.w.valid() || !v.s.valid() || !v.b.valid()) {
            set_err(error_message, "MistralLarge5Backend: missing MLX tensor group " + name);
            return false;
        }
        if (v.w.shape.size() != 2 || v.s.shape.size() != 2 || v.b.shape.size() != 2) {
            set_err(error_message, "MistralLarge5Backend: non-2D MLX tensor group " + name);
            return false;
        }
        if (parts.empty()) {
            w_cols = v.w.shape[1];
            s_cols = v.s.shape[1];
            b_cols = v.b.shape[1];
            s_dt = v.s.dtype;
            b_dt = v.b.dtype;
        } else if (v.w.shape[1] != w_cols || v.s.shape[1] != s_cols || v.b.shape[1] != b_cols ||
                   v.s.dtype != s_dt || v.b.dtype != b_dt) {
            set_err(error_message, "MistralLarge5Backend: incompatible fused MLX shapes/dtypes at " + name);
            return false;
        }
        if (v.s.shape[0] != v.w.shape[0] || v.b.shape[0] != v.w.shape[0]) {
            set_err(error_message, "MistralLarge5Backend: row count mismatch in MLX tensor group " + name);
            return false;
        }
        total_out += v.w.shape[0];
        parts.push_back(v);
    }

    const bool native_f16 = (bits == 8 && s_dt == DT_F16 && b_dt == DT_F16);
    const aila::DType p_dt = native_f16 ? aila::DType::f16 : aila::DType::f32;
    dst.w = Tensor::allocate(ctx, {total_out, w_cols}, aila::DType::u32);
    dst.s = Tensor::allocate(ctx, {total_out, s_cols}, p_dt);
    dst.b = Tensor::allocate(ctx, {total_out, b_cols}, p_dt);

    size_t w_off = 0, s_off = 0, b_off = 0;
    std::vector<float> tmp;
    for (size_t i = 0; i < parts.size(); ++i) {
        const auto& v = parts[i];
        ctx.memcpy_h2d(static_cast<uint8_t*>(dst.w.data()) + w_off, v.w.ptr, v.w.bytes);
        w_off += v.w.bytes;
        if (native_f16) {
            ctx.memcpy_h2d(static_cast<uint8_t*>(dst.s.data()) + s_off, v.s.ptr, v.s.bytes);
            ctx.memcpy_h2d(static_cast<uint8_t*>(dst.b.data()) + b_off, v.b.ptr, v.b.bytes);
            s_off += v.s.bytes;
            b_off += v.b.bytes;
        } else {
            convert_param_to_f32(v.s, base_names[i] + ".scales", tmp);
            const size_t sb = tmp.size() * sizeof(float);
            ctx.memcpy_h2d(static_cast<uint8_t*>(dst.s.data()) + s_off, tmp.data(), sb);
            s_off += sb;

            convert_param_to_f32(v.b, base_names[i] + ".biases", tmp);
            const size_t bb = tmp.size() * sizeof(float);
            ctx.memcpy_h2d(static_cast<uint8_t*>(dst.b.data()) + b_off, tmp.data(), bb);
            b_off += bb;
        }
    }
    backbone_gpu_bytes_ += w_off + s_off + b_off;

    MlxAffineWeightRef ref{};
    ref.name = base_names.front() + "+fused";
    ref.packed_weight = &dst.w;
    ref.scales = &dst.s;
    ref.biases = &dst.b;
    ref.bits = bits;
    ref.group_size = group_size;
    ref.out_features = total_out;
    ref.in_features = s_cols * group_size;
    return dst.lin.init(ctx, ref, error_message);
}

Tensor MistralLarge5Backend::LoadFusedBf16Tensor(Context& ctx,
                                                 const ModelWeights& weights,
                                                 const std::vector<std::string>& names) {
    if (names.empty()) {
        throw std::runtime_error("LoadFusedBf16Tensor: empty names");
    }
    std::vector<HostTensorView> views;
    views.reserve(names.size());
    int64_t total_rows = 0;
    int64_t cols = 0;
    for (const auto& name : names) {
        const auto hv = weights.host_view(name);
        if (!hv.valid()) throw std::runtime_error("Missing tensor: " + name);
        if (hv.shape.size() != 2 || hv.dtype != DT_BF16) {
            throw std::runtime_error("LoadFusedBf16Tensor expects 2D BF16 tensor: " + name);
        }
        if (views.empty()) cols = hv.shape[1];
        else if (hv.shape[1] != cols) {
            throw std::runtime_error("LoadFusedBf16Tensor column mismatch at: " + name);
        }
        total_rows += hv.shape[0];
        views.push_back(hv);
    }
    Tensor dst = Tensor::allocate(ctx, {total_rows, cols}, aila::DType::bf16);
    size_t off = 0;
    for (const auto& v : views) {
        ctx.memcpy_h2d(static_cast<uint8_t*>(dst.data()) + off, v.ptr, v.bytes);
        off += v.bytes;
    }
    backbone_gpu_bytes_ += off;
    return dst;
}

bool MistralLarge5Backend::load(Context& ctx,
                                ModelWeights& weights,
                                const ModelSpec& spec,
                                int max_seq_len,
                                std::string* error_message) {
    if (max_seq_len <= 0) {
        set_err(error_message, "MistralLarge5Backend: invalid max_seq_len");
        return false;
    }
    ctx_ = &ctx;
    cfg_ = spec.mistral_large5;
    max_seq_len_ = max_seq_len;
    backbone_gpu_bytes_ = 0;
    prefill_chunk_ = std::max(1, aila::config::ResolvePrefillChunkSize(1024, "AILA_ML5_PREFILL_CHUNK"));
    l0_decode_enabled_ = aila::env::read_flag("AILA_ML5_L0_DECODE", true);
    last_step_was_l0_ = false;
    last_l0_argmax_valid_ = false;
    last_l0_argmax_ = {};
    host_thread_pinned_ = false;
    profile_level_ = aila::env::read_int("AILA_ML5_PROFILE", 0);
    profile_enabled_ = (profile_level_ > 0);
    expert_cache_.SetProfileLevel(profile_level_);
    prof_decode_steps_ = 0;
    prof_router_down_ms_ = prof_attn_shared_ms_ = prof_gpu_moe_ms_ = 0.0;
    prof_cpu_join_ms_ = prof_up_add_ms_ = prof_lm_head_ms_ = prof_total_ms_ = 0.0;
    l0_plan_.reset();
    session_owner_ = std::make_shared<SessionOwner>();
    default_session_.reset();
    expert_cache_.Release();
    layers_.clear();

    try {
        auto upload_tensor = [&](const std::string& name, aila::DType dt) -> Tensor {
            const auto hv = weights.host_view(name);
            if (!hv.valid()) {
                throw std::runtime_error("Missing tensor: " + name);
            }
            Tensor t = Tensor::allocate(ctx, hv.shape, dt);
            ctx.memcpy_h2d(t.data(), hv.ptr, hv.bytes);
            backbone_gpu_bytes_ += hv.bytes;
            return t;
        };

        // 1. Copy 8-bit embed_tokens to Host RAM (0 VRAM, independent of shard mmaps).
        {
            const auto ew = weights.host_view("language_model.model.embed_tokens.weight");
            const auto es = weights.host_view("language_model.model.embed_tokens.scales");
            const auto eb = weights.host_view("language_model.model.embed_tokens.biases");
            if (!ew.valid() || !es.valid() || !eb.valid()) {
                set_err(error_message, "MistralLarge5Backend: missing embed_tokens MLX tensors");
                return false;
            }
            embed_host_.vocab = ew.shape[0];
            embed_host_.hidden = cfg_.hidden_size;
            embed_host_.group_size = static_cast<int>(cfg_.hidden_size / es.shape[1]);
            embed_host_.weight_bytes.assign(ew.ptr, ew.ptr + ew.bytes);
            embed_host_.scales_bytes.assign(es.ptr, es.ptr + es.bytes);
            embed_host_.biases_bytes.assign(eb.ptr, eb.ptr + eb.bytes);
            AILA_LOG_INFO("[MistralLarge5] Host 8-bit embed_tokens: %.1f MB (gs=%d, 0 VRAM)",
                          (ew.bytes + es.bytes + eb.bytes) / (1024.0 * 1024.0),
                          embed_host_.group_size);
        }

        // 2. Final readout, norm, and 8-bit lm_head (native F16 scales/biases).
        wide_readout_logit_ = upload_tensor("language_model.wide_readout_logit", aila::DType::bf16);
        final_norm_w_ = upload_tensor("language_model.norm_weight", aila::DType::bf16);
        if (!LoadOwnedMlxF16(ctx, weights, "language_model.lm_head", 8, 64, lm_head_, error_message)) {
            return false;
        }

        // 3. Load 40 non-expert layer backbones onto GPU with fused attention projections.
        layers_.resize(cfg_.blocks.size());
        std::vector<std::string> moe_prefixes;
        for (size_t i = 0; i < cfg_.blocks.size(); ++i) {
            const auto& blk = cfg_.blocks[i];
            auto& lw = layers_[i];
            lw.spec = blk;
            const std::string p = "language_model.model.layers." + std::to_string(i) + ".";

            lw.attn_read_logit = upload_tensor(p + "attn_read_logit", aila::DType::bf16);
            lw.attn_write_logit = upload_tensor(p + "attn_write_logit", aila::DType::bf16);
            lw.attn_ret_logit = upload_tensor(p + "attn_ret_logit", aila::DType::bf16);
            lw.input_ln_w = upload_tensor(p + "input_layernorm_weight", aila::DType::bf16);

            if (!LoadOwnedMlxF16(ctx, weights, p + "self_attn.wo", 8, 64, lw.wo, error_message)) {
                return false;
            }

            if (blk.mixer_type == "linear_attention") {
                if (!LoadOwnedMlxF16Fused(
                        ctx, weights,
                        {p + "self_attn.wq", p + "self_attn.wk", p + "self_attn.wv", p + "self_attn.wo_gate"},
                        8, 64, lw.qkvg, error_message)) {
                    return false;
                }
                lw.w_decay_beta_w = LoadFusedBf16Tensor(
                    ctx, weights,
                    {p + "self_attn.w_decay.weight", p + "self_attn.w_beta.weight"});
                lw.q_conv_w = upload_tensor(p + "self_attn.q_conv1d_weight", aila::DType::bf16);
                lw.k_conv_w = upload_tensor(p + "self_attn.k_conv1d_weight", aila::DType::bf16);
                lw.v_conv_w = upload_tensor(p + "self_attn.v_conv1d_weight", aila::DType::bf16);
                lw.a_log = upload_tensor(p + "self_attn.A_log", aila::DType::bf16);
                lw.dt_bias = upload_tensor(p + "self_attn.dt_bias", aila::DType::bf16);
                lw.o_norm_w = upload_tensor(p + "self_attn.o_norm_weight", aila::DType::bf16);
            } else {
                if (!LoadOwnedMlxF16Fused(
                        ctx, weights,
                        {p + "self_attn.wq", p + "self_attn.wk", p + "self_attn.wv", p + "self_attn.idx_wk"},
                        8, 64, lw.qkv_idxk, error_message) ||
                    !LoadOwnedMlxF16(ctx, weights, p + "self_attn.idx_wq_b", 8, 64, lw.idx_wq_b, error_message)) {
                    return false;
                }
                lw.idx_weights_proj_w = upload_tensor(p + "self_attn.idx_weights_proj.weight", aila::DType::bf16);
                lw.idx_q_norm_w = upload_tensor(p + "self_attn.idx_q_norm_w", aila::DType::bf16);
                lw.idx_q_norm_b = upload_tensor(p + "self_attn.idx_q_norm_b", aila::DType::bf16);
                lw.idx_k_norm_w = upload_tensor(p + "self_attn.idx_k_norm_w", aila::DType::bf16);
                lw.idx_k_norm_b = upload_tensor(p + "self_attn.idx_k_norm_b", aila::DType::bf16);
            }

            if (blk.ffn_type != "none") {
                lw.ffn_read_logit = upload_tensor(p + "ffn_read_logit", aila::DType::bf16);
                lw.ffn_write_logit = upload_tensor(p + "ffn_write_logit", aila::DType::bf16);
                lw.ffn_ret_logit = upload_tensor(p + "ffn_ret_logit", aila::DType::bf16);
                lw.post_attn_ln_w = upload_tensor(p + "post_attention_layernorm_weight", aila::DType::bf16);
                if (blk.ffn_type == "dense") {
                    if (!LoadOwnedMlxF16(ctx, weights, p + "mlp.w1", 8, 64, lw.dense_w1, error_message) ||
                        !LoadOwnedMlxF16(ctx, weights, p + "mlp.w2", 8, 64, lw.dense_w2, error_message)) {
                        return false;
                    }
                } else if (blk.ffn_type == "moe") {
                    lw.moe_idx = static_cast<int>(moe_prefixes.size());
                    moe_prefixes.push_back(p + "mlp.");
                    lw.shortcut_read_logit = upload_tensor(p + "mlp.shortcut_read_logit", aila::DType::bf16);
                    lw.shortcut_norm_w = upload_tensor(p + "mlp.shortcut_norm_weight", aila::DType::bf16);
                    lw.gate_weight = upload_tensor(p + "mlp.gate_weight", aila::DType::bf16);
                    lw.router_biases = upload_tensor(p + "mlp.router_biases", aila::DType::f32);
                    lw.routed_norm_w = upload_tensor(p + "mlp.routed_norm_weight", aila::DType::bf16);
                    if (!LoadOwnedMlxF16(ctx, weights, p + "mlp.down_proj", 8, 64, lw.down_proj, error_message) ||
                        !LoadOwnedMlxF16(ctx, weights, p + "mlp.up_proj", 8, 64, lw.up_proj, error_message) ||
                        !LoadOwnedMlxF16(ctx, weights, p + "mlp.shared_w1", 8, 64, lw.shared_w1, error_message) ||
                        !LoadOwnedMlxF16(ctx, weights, p + "mlp.shared_w2", 8, 64, lw.shared_w2, error_message)) {
                        return false;
                    }
                }
            }
        }
        ctx.synchronize();
        AILA_LOG_INFO("[MistralLarge5] Non-expert GPU backbone loaded (native F16 + fused): %.2f GB (%zu layers, %zu MoE layers)",
                      backbone_gpu_bytes_ / (1024.0 * 1024.0 * 1024.0),
                      layers_.size(), moe_prefixes.size());

        // Compute exact session KV/conv/SSM size + 96 MiB scratch/L0 headroom.
        size_t est_session_bytes = 0;
        {
            const size_t H = static_cast<size_t>(cfg_.linear_num_key_heads);
            const size_t nh = static_cast<size_t>(cfg_.linear_num_householder);
            const size_t kd = static_cast<size_t>(cfg_.linear_key_head_dim);
            const size_t vd = static_cast<size_t>(cfg_.linear_value_head_dim);
            const size_t Kc = static_cast<size_t>(std::max(1, cfg_.linear_conv_kernel_dim) - 1);
            const size_t lin_bytes = Kc * (H * kd + H * nh * kd + H * nh * vd) * sizeof(bf16) +
                                     H * vd * kd * sizeof(float);
            const size_t full_bytes = (2ULL * static_cast<size_t>(cfg_.num_key_value_heads) * max_seq_len * cfg_.head_dim +
                                       static_cast<size_t>(max_seq_len) * cfg_.index_head_dim) * sizeof(bf16);
            for (const auto& blk : cfg_.blocks) {
                est_session_bytes += (blk.mixer_type == "linear_attention") ? lin_bytes : full_bytes;
            }
        }
        const int init_chunk = std::min(prefill_chunk_, max_seq_len_);
        const size_t t_sz = static_cast<size_t>(init_chunk);
        const size_t D_sz = static_cast<size_t>(cfg_.hidden_size);
        const size_t S_sz = static_cast<size_t>(cfg_.num_residual_streams);
        const size_t q_dim = static_cast<size_t>(cfg_.linear_num_key_heads) * cfg_.linear_key_head_dim;
        const size_t k_dim = q_dim * cfg_.linear_num_householder;
        const size_t v_dim = static_cast<size_t>(cfg_.linear_num_key_heads) * cfg_.linear_num_householder * cfg_.linear_value_head_dim;
        const size_t o_dim = static_cast<size_t>(cfg_.linear_num_key_heads) * cfg_.linear_value_head_dim;
        const size_t mqa_q = static_cast<size_t>(cfg_.num_attention_heads) * cfg_.head_dim;
        const size_t mqa_kv = static_cast<size_t>(cfg_.num_key_value_heads) * cfg_.head_dim;
        const size_t L_sz = static_cast<size_t>(cfg_.moe_latent_size);
        const size_t Eh_sz = static_cast<size_t>(cfg_.moe_intermediate_size);
        const size_t K_sz = static_cast<size_t>(cfg_.num_experts_per_tok);
        const size_t est_act_bf16 = t_sz * (
            D_sz * (8 + S_sz) +
            2 * (q_dim + k_dim + v_dim + o_dim) +
            2 * (mqa_q + 2 * mqa_kv) + 3 * static_cast<size_t>(cfg_.index_head_dim) +
            static_cast<size_t>(cfg_.index_n_heads) * cfg_.index_head_dim +
            2 * static_cast<size_t>(cfg_.intermediate_size) +
            2 * Eh_sz + L_sz * 2);
        const size_t est_act_f32 = t_sz * (
            2 * (static_cast<size_t>(cfg_.linear_num_key_heads) * (1 + cfg_.linear_num_householder)) +
            static_cast<size_t>(cfg_.index_n_heads) + static_cast<size_t>(cfg_.index_topk) +
            static_cast<size_t>(cfg_.n_routed_experts) + 2 * K_sz + K_sz * L_sz);
        const size_t est_grp = t_sz * K_sz * (L_sz * 6 + Eh_sz * 2 + 8);
        const size_t est_idx_scores = static_cast<size_t>(kIdxScoreBatch) * static_cast<size_t>(max_seq_len) * sizeof(float);
        const size_t est_scratch_l0_bytes = est_act_bf16 * 2 + est_act_f32 * 4 + est_grp + est_idx_scores + (40ULL << 20);

        // 4. Load routed MXFP4 experts into GPU pool + complementary Host RAM arena.
        aila::MistralLarge5CacheConfig ccfg{};
        ccfg.num_moe_layers = static_cast<int>(moe_prefixes.size());
        ccfg.num_experts_per_layer = cfg_.n_routed_experts;
        ccfg.latent_size = cfg_.moe_latent_size;
        ccfg.intermediate_size = cfg_.moe_intermediate_size;
        ccfg.top_k = cfg_.num_experts_per_tok;
        ccfg.clamp_scale = cfg_.activation_tanh_clamp_scale;
        ccfg.num_gpu_slots = aila::env::read_int("AILA_ML5_GPU_SLOTS", -1);
        ccfg.staging_slots = std::max(1, aila::env::read_int("AILA_ML5_STAGING_SLOTS", 6));
        ccfg.vram_reserve_mb = aila::config::ResolveVramReserveMb(950, "AILA_ML5_VRAM_RESERVE_MB");
        ccfg.session_and_scratch_est_bytes = est_session_bytes + est_scratch_l0_bytes;
        ccfg.use_large_pages = aila::config::ResolveHostArenaLargePages(true, "AILA_ML5_HOST_ARENA_LARGE_PAGES");
        ccfg.enable_cpu_overlap = aila::env::read_flag("AILA_ML5_CPU_OVERLAP", true);
        ccfg.cpu_threads = aila::config::ResolveOptionalCpuThreads("AILA_ML5_CPU_THREADS").value_or(-1);
        ccfg.cpu_exact_f32 = aila::env::read_flag("AILA_ML5_CPU_EXACT_F32", false);
        ccfg.prefill_cpu_max_rows = read_nonneg_env_int("AILA_ML5_PREFILL_CPU_MAX_ROWS", 36);
        ccfg.adaptive_swap_freq = aila::env::read_int("AILA_ML5_ADAPTIVE_SWAP_FREQ", 8);
        ccfg.adaptive_max_swaps = aila::env::read_int("AILA_ML5_MAX_SWAPS", 4);
        ccfg.adaptive_swap_min_pos = aila::env::read_int("AILA_ML5_ADAPTIVE_SWAP_MIN_POS", 16);
        ccfg.init_router_biases.reserve(moe_prefixes.size());
        for (const auto& mp : moe_prefixes) {
            std::vector<float> rb;
            const auto hv = weights.host_view(mp + "router_biases");
            if (hv.valid()) convert_param_to_f32(hv, mp + "router_biases", rb);
            ccfg.init_router_biases.push_back(std::move(rb));
        }
        {
            const std::string dec_str = aila::env::read_string("AILA_ML5_ADAPTIVE_SWAP_DECAY", "");
            if (!dec_str.empty()) {
                const float parsed = std::strtof(dec_str.c_str(), nullptr);
                if (parsed > 0.0f && parsed <= 1.0f) ccfg.adaptive_swap_decay = parsed;
            }
        }
        if (!expert_cache_.LoadFromModelWeights(ctx, weights, moe_prefixes, ccfg, error_message)) {
            return false;
        }

        // Release any remaining safetensors shard mappings immediately to free OS cache pressure.
        const size_t released = weights.release_unused_shards({});
        AILA_LOG_INFO("[MistralLarge5] Remaining shards released=%zu; est_session=%.1fMB GPU pool=%.2f GB, staging=%.1f MB, Host arena=%.2f GB (large_pages=%d), cpu_overlap=%d (threads=%d, exact_f32=%d, prefill_cpu_max=%d), l0_decode=%d, swap_freq=%d max_swaps=%d min_pos=%d decay=%.2f",
                      released,
                      est_session_bytes / (1024.0 * 1024.0),
                      expert_cache_.GpuPoolBytes() / (1024.0 * 1024.0 * 1024.0),
                      expert_cache_.StagingVramBytes() / (1024.0 * 1024.0),
                      expert_cache_.HostArenaBytes() / (1024.0 * 1024.0 * 1024.0),
                      expert_cache_.UsingLargePages() ? 1 : 0,
                      expert_cache_.CpuOverlapEnabled() ? 1 : 0,
                      expert_cache_.CpuThreads(),
                      ccfg.cpu_exact_f32 ? 1 : 0,
                      ccfg.prefill_cpu_max_rows,
                      l0_decode_enabled_ ? 1 : 0,
                      ccfg.adaptive_swap_freq,
                      ccfg.adaptive_max_swaps,
                      ccfg.adaptive_swap_min_pos,
                      ccfg.adaptive_swap_decay);

        // Initialize unified BatchSlotManager & KvSlotLayout (GDP RecurrentLinear + DSA SparseFull).
        {
            aila::memory::BatchSlotManager::Config slot_cfg{};
            slot_cfg.max_batch_size = 1;
            slot_cfg.max_slots = 64;
            slot_cfg.vocab_size = cfg_.vocab_size;
            slot_cfg.conv_ring_size = std::max(0, cfg_.linear_conv_kernel_dim - 1);
            slot_cfg.sparse_threshold = cfg_.index_topk;
            std::vector<aila::memory::KvLayerSpec> specs;
            specs.reserve(cfg_.blocks.size());
            for (const auto& blk : cfg_.blocks) {
                aila::memory::KvLayerSpec ls{};
                if (blk.mixer_type == "linear_attention") {
                    ls.kind = aila::memory::KvLayerKind::RecurrentLinear;
                    ls.conv_ring_size = std::max(0, cfg_.linear_conv_kernel_dim - 1);
                } else {
                    ls.kind = aila::memory::KvLayerKind::SparseFull;
                    ls.kv_cap = max_seq_len_;
                }
                specs.push_back(ls);
            }
            slot_cfg.layout = aila::memory::KvSlotLayout(std::move(specs), slot_cfg.sparse_threshold);
            slot_manager_ = std::make_shared<aila::memory::BatchSlotManager>(std::move(slot_cfg));
        }

        // Allocate default session and initial scratch.
        default_session_ = CreateSession(ctx);
        EnsureScratch(ctx, std::min(prefill_chunk_, max_seq_len_));
        return true;
    } catch (const std::exception& e) {
        set_err(error_message, std::string("MistralLarge5Backend::load failed: ") + e.what());
        return false;
    }
}

std::unique_ptr<MistralLarge5Backend::Session> MistralLarge5Backend::CreateSession(Context& ctx) {
    auto session = std::unique_ptr<Session>(new Session(ctx, cfg_, max_seq_len_, session_owner_));
    if (slot_manager_) {
        aila::memory::KvSlotBinding binding{};
        binding.backend_tag = static_cast<uint64_t>(max_seq_len_);
        for (const auto& ls : session->layers_) {
            if (!ls.is_linear && binding.device_ptrs[0] == nullptr) {
                binding.device_ptrs[0] = ls.k_cache.data();
                binding.device_ptrs[1] = ls.v_cache.data();
            } else if (ls.is_linear && binding.device_ptrs[2] == nullptr) {
                binding.device_ptrs[2] = ls.ssm_state.data();
            }
        }
        session->slot_handle_ = slot_manager_->AcquireSlot(max_seq_len_, binding);
        session->slot_manager_ = slot_manager_;
        session->session_id_ = session->slot_handle_.session_id;
    }
    return session;
}

void MistralLarge5Backend::OnSessionDestroy(uint64_t sessionId) noexcept {
    if (sessionId == 0) return;
    if (l0_plan_ && l0_plan_->session_id == sessionId) {
        if (l0_plan_->actx) {
            try { l0_plan_->actx->sync_compute(); } catch (...) {}
        }
        l0_plan_.reset();
        last_step_was_l0_ = false;
        last_l0_argmax_valid_ = false;
    }
}

MistralLarge5Backend::Session& MistralLarge5Backend::DefaultSession(Context& ctx) {
    if (!default_session_) default_session_ = CreateSession(ctx);
    return *default_session_;
}

void MistralLarge5Backend::EnsureScratch(Context& ctx, int max_chunk) {
    if (max_chunk <= buf_cap_) return;
    l0_plan_.reset();
    last_step_was_l0_ = false;
    ctx.synchronize();
    ++scratch_gen_;
    buf_cap_ = std::max(max_chunk, 1);
    const int T = buf_cap_;
    const int D = cfg_.hidden_size;
    const int S = cfg_.num_residual_streams;
    const int H = cfg_.linear_num_key_heads;
    const int nh_h = cfg_.linear_num_householder;
    const int kd = cfg_.linear_key_head_dim;
    const int vd = cfg_.linear_value_head_dim;
    const int q_dim = H * kd;
    const int k_dim = H * nh_h * kd;
    const int v_dim = H * nh_h * vd;
    const int o_dim = H * vd;
    const int mqa_q_dim = cfg_.num_attention_heads * cfg_.head_dim;
    const int mqa_kv_dim = cfg_.num_key_value_heads * cfg_.head_dim;
    const int L = cfg_.moe_latent_size;
    const int Eh = cfg_.moe_intermediate_size;

    embed_buf_ = Tensor::allocate(ctx, {T, D}, aila::DType::bf16);
    streams_ = Tensor::allocate(ctx, {T, S, D}, aila::DType::bf16);
    x_mix_ = Tensor::allocate(ctx, {T, D}, aila::DType::bf16);
    x_sc_ = Tensor::allocate(ctx, {T, D}, aila::DType::bf16);
    u_mix_ = Tensor::allocate(ctx, {T, D}, aila::DType::bf16);
    x_ffn_ = Tensor::allocate(ctx, {T, D}, aila::DType::bf16);
    u_ffn_ = Tensor::allocate(ctx, {T, D}, aila::DType::bf16);
    h_out_ = Tensor::allocate(ctx, {T, D}, aila::DType::bf16);
    logits_ = Tensor::allocate(ctx, {1, cfg_.vocab_size}, aila::DType::bf16);

    gdp_qkvg_ = Tensor::allocate(ctx, {T, q_dim + k_dim + v_dim + o_dim}, aila::DType::bf16);
    gdp_q_ = Tensor::allocate(ctx, {T, q_dim}, aila::DType::bf16);
    gdp_k_ = Tensor::allocate(ctx, {T, k_dim}, aila::DType::bf16);
    gdp_v_ = Tensor::allocate(ctx, {T, v_dim}, aila::DType::bf16);
    gdp_gate_ = Tensor::allocate(ctx, {T, o_dim}, aila::DType::bf16);
    gdp_qc_ = Tensor::allocate(ctx, {T, q_dim}, aila::DType::bf16);
    gdp_kc_ = Tensor::allocate(ctx, {T, k_dim}, aila::DType::bf16);
    gdp_vc_ = Tensor::allocate(ctx, {T, v_dim}, aila::DType::bf16);
    gdp_decay_beta_ = Tensor::allocate(ctx, {T, H + H * nh_h}, aila::DType::f32);
    gdp_decay_ = Tensor::allocate(ctx, {T, H}, aila::DType::f32);
    gdp_beta_ = Tensor::allocate(ctx, {T, H * nh_h}, aila::DType::f32);
    gdp_o_ = Tensor::allocate(ctx, {T, o_dim}, aila::DType::bf16);
    gdp_o_norm_ = Tensor::allocate(ctx, {T, o_dim}, aila::DType::bf16);

    dsa_qkv_idxk_ = Tensor::allocate(ctx, {T, mqa_q_dim + 2 * mqa_kv_dim + cfg_.index_head_dim}, aila::DType::bf16);
    dsa_q_ = Tensor::allocate(ctx, {T, mqa_q_dim}, aila::DType::bf16);
    dsa_k_ = Tensor::allocate(ctx, {T, mqa_kv_dim}, aila::DType::bf16);
    dsa_v_ = Tensor::allocate(ctx, {T, mqa_kv_dim}, aila::DType::bf16);
    dsa_o_ = Tensor::allocate(ctx, {T, mqa_q_dim}, aila::DType::bf16);
    idx_qn_ = Tensor::allocate(ctx, {T, D}, aila::DType::bf16);
    idx_q_ = Tensor::allocate(ctx, {T, cfg_.index_n_heads * cfg_.index_head_dim}, aila::DType::bf16);
    idx_k_ = Tensor::allocate(ctx, {T, cfg_.index_head_dim}, aila::DType::bf16);
    idx_kn_ = Tensor::allocate(ctx, {T, cfg_.index_head_dim}, aila::DType::bf16);
    idx_w_ = Tensor::allocate(ctx, {T, cfg_.index_n_heads}, aila::DType::f32);
    idx_topk_ = Tensor::allocate(ctx, {T, cfg_.index_topk}, aila::DType::s32);
    idx_scores_ = Tensor::allocate(ctx, {kIdxScoreBatch, max_seq_len_}, aila::DType::f32);

    dense_h_ = Tensor::allocate(ctx, {T, cfg_.intermediate_size}, aila::DType::bf16);
    dense_act_ = Tensor::allocate(ctx, {T, cfg_.intermediate_size}, aila::DType::bf16);
    shared_h_ = Tensor::allocate(ctx, {T, Eh}, aila::DType::bf16);
    shared_act_ = Tensor::allocate(ctx, {T, Eh}, aila::DType::bf16);
    shared_out_ = Tensor::allocate(ctx, {T, D}, aila::DType::bf16);
    router_logits_ = Tensor::allocate(ctx, {T, cfg_.n_routed_experts}, aila::DType::f32);
    topk_ids_ = Tensor::allocate(ctx, {T, cfg_.num_experts_per_tok}, aila::DType::s32);
    topk_weights_ = Tensor::allocate(ctx, {T, cfg_.num_experts_per_tok}, aila::DType::f32);
    moe_z_ = Tensor::allocate(ctx, {T, L}, aila::DType::bf16);
    moe_rank_acc_ = Tensor::allocate(ctx, {T, cfg_.num_experts_per_tok, L}, aila::DType::f32);
    moe_y_lat_ = Tensor::allocate(ctx, {T, L}, aila::DType::bf16);
    moe_routed_out_ = Tensor::allocate(ctx, {T, D}, aila::DType::bf16);
}

void MistralLarge5Backend::EmbedTokensHostToPinned(const int* host_token_ids, int count, bf16* dst_host) {
    const int64_t D = embed_host_.hidden;
    const int gs = embed_host_.group_size;
    const int64_t gcols = D / gs;
    const auto* w_all = reinterpret_cast<const uint8_t*>(embed_host_.weight_bytes.data());
    const auto* s_all = reinterpret_cast<const uint16_t*>(embed_host_.scales_bytes.data());
    const auto* b_all = reinterpret_cast<const uint16_t*>(embed_host_.biases_bytes.data());

    for (int t = 0; t < count; ++t) {
        const int64_t tid = std::clamp<int64_t>(host_token_ids[t], 0, embed_host_.vocab - 1);
        const uint8_t* w_row = w_all + tid * D; // 8-bit: 1 byte per elem
        const uint16_t* s_row = s_all + tid * gcols;
        const uint16_t* b_row = b_all + tid * gcols;
        bf16* out_row = dst_host + static_cast<size_t>(t) * static_cast<size_t>(D);
        for (int64_t g = 0; g < gcols; ++g) {
            const float sc = fp16_bits_to_f32(s_row[g]);
            const float bs = fp16_bits_to_f32(b_row[g]);
            const int64_t base = g * gs;
            for (int j = 0; j < gs; ++j) {
                const float q = static_cast<float>(w_row[base + j]);
                out_row[base + j] = bf16(q * sc + bs);
            }
        }
    }
}

void MistralLarge5Backend::EmbedTokensHost(Context& ctx,
                                           const int* token_ids_dev,
                                           int count,
                                           const int* host_token_ids,
                                           Tensor& dst) {
    const int* ids = host_token_ids;
    if (!ids) {
        host_ids_buf_.resize(static_cast<size_t>(count));
        ctx.memcpy_d2h(host_ids_buf_.data(), token_ids_dev, static_cast<size_t>(count) * sizeof(int));
        ids = host_ids_buf_.data();
    }
    const int64_t D = embed_host_.hidden;
    host_embed_buf_.resize(static_cast<size_t>(count) * static_cast<size_t>(D));
    EmbedTokensHostToPinned(ids, count, host_embed_buf_.data());
    ctx.memcpy_h2d(dst.data(), host_embed_buf_.data(), host_embed_buf_.size() * sizeof(bf16));
}

bool MistralLarge5Backend::apply_lora(Context& ctx,
                                      const aila::lora::LoraAdapter& adapter,
                                      std::string* error_message) {
    if (layers_.empty()) {
        if (error_message) {
            *error_message = "MistralLarge5Backend: model must be loaded before applying LoRA";
        }
        return false;
    }

    const int H = cfg_.linear_num_key_heads;
    const int nh_h = cfg_.linear_num_householder;
    const int kd = cfg_.linear_key_head_dim;
    const int vd = cfg_.linear_value_head_dim;
    const int q_dim = H * kd;
    const int k_dim = H * nh_h * kd;
    const int v_dim = H * nh_h * vd;
    const int o_dim = H * vd;
    const int mqa_q_dim = cfg_.num_attention_heads * cfg_.head_dim;
    const int mqa_kv_dim = cfg_.num_key_value_heads * cfg_.head_dim;

    aila::lora::LoraTargetRegistry reg;
    const int num_layers = static_cast<int>(layers_.size());
    for (int i = 0; i < num_layers; ++i) {
        auto& lw = layers_[static_cast<size_t>(i)];
        reg.AddSingle(i, "self_attn.wo", &lw.wo.lin);
        if (lw.spec.mixer_type == "linear_attention") {
            reg.AddFused(i, &lw.qkvg.lin, {
                {"self_attn.wq", q_dim},
                {"self_attn.wk", k_dim},
                {"self_attn.wv", v_dim},
                {"self_attn.wo_gate", o_dim},
            });
        } else {
            reg.AddFused(i, &lw.qkv_idxk.lin, {
                {"self_attn.wq", mqa_q_dim},
                {"self_attn.wk", mqa_kv_dim},
                {"self_attn.wv", mqa_kv_dim},
                {"self_attn.idx_wk", cfg_.index_head_dim},
            });
            reg.AddSingle(i, "self_attn.idx_wq_b", &lw.idx_wq_b.lin);
        }
        if (lw.spec.ffn_type == "dense") {
            reg.AddSingle(i, "mlp.w1", &lw.dense_w1.lin);
            reg.AddSingle(i, "mlp.w2", &lw.dense_w2.lin);
        } else if (lw.spec.ffn_type == "moe") {
            reg.AddSingle(i, "mlp.down_proj", &lw.down_proj.lin);
            reg.AddSingle(i, "mlp.up_proj", &lw.up_proj.lin);
            reg.AddSingle(i, "mlp.shared_w1", &lw.shared_w1.lin);
            reg.AddSingle(i, "mlp.shared_w2", &lw.shared_w2.lin);
        }
    }
    if (lm_head_.lin.valid()) {
        reg.AddGlobal("lm_head", &lm_head_.lin);
    }

    aila::lora::LoraApplyOptions opts;
    opts.require_at_least_one = true;
    opts.log_tag = "MistralLarge5";
    aila::lora::LoraApplyResult res;
    if (!aila::lora::LoraApplier::Apply(ctx, adapter, reg, opts, &res, error_message)) {
        return false;
    }

    if (res.applied_pairs > 0) {
        l0_decode_enabled_ = false;
        l0_plan_.reset();
    }
    if (error_message) *error_message = "";
    return true;
}

bool MistralLarge5Backend::EnsureL0DecodePlan(Context& ctx, Session& session, bool use_sparse, std::string* error_message) {
    const int S = cfg_.num_residual_streams;
    const int D = cfg_.hidden_size;
    const int H = cfg_.linear_num_key_heads;
    const int nh_h = cfg_.linear_num_householder;
    const int kd = cfg_.linear_key_head_dim;
    const int vd = cfg_.linear_value_head_dim;
    const int K_conv = cfg_.linear_conv_kernel_dim;
    const int top_k = cfg_.num_experts_per_tok;
    const int L = cfg_.moe_latent_size;
    const int Eh = cfg_.moe_intermediate_size;
    const int E = cfg_.n_routed_experts;

    if (S <= 0 || S > 8 || K_conv <= 1 || K_conv > 8 ||
        top_k <= 0 || top_k > L0DecodePlan::kMaxTopK ||
        E <= 0 || E > 1024 ||
        cfg_.head_dim <= 0 || cfg_.head_dim > 256 || (cfg_.head_dim % 16) != 0 ||
        kd <= 0 || kd > 256 || (kd % 16) != 0 || nh_h <= 0 || nh_h > 8 ||
        !expert_cache_.SlotTableDevicePtr() ||
        !expert_cache_.ResidentDescsDevicePtr() ||
        !expert_cache_.DispatchHDevicePtr()) {
        set_err(error_message, "MistralLarge5 L0 decode: unsupported config geometry");
        return false;
    }

    int num_moe_layers = 0;
    for (const auto& lw : layers_) {
        if (lw.spec.ffn_type == "moe") ++num_moe_layers;
    }
    const bool plan_matches = l0_plan_ &&
        l0_plan_->session_id == session.session_id_ &&
        l0_plan_->session_gen == session.buffer_gen_ &&
        l0_plan_->scratch_gen == scratch_gen_ &&
        l0_plan_->num_moe_layers == num_moe_layers;
    if (plan_matches) {
        if (use_sparse && !l0_plan_->sparse_cl) {
            return RecordL0DecodeCL(ctx, session, *l0_plan_, /*use_sparse=*/true, error_message);
        }
        if (!use_sparse && !l0_plan_->full_cl) {
            return RecordL0DecodeCL(ctx, session, *l0_plan_, /*use_sparse=*/false, error_message);
        }
        return true;
    }

    l0_plan_.reset();
    auto plan = std::make_unique<L0DecodePlan>();
    auto& actx = ctx.aurex();
    auto& q = actx.sycl_queue();
    plan->owner_ctx = &ctx;
    plan->actx = &actx;
    plan->session_id = session.session_id_;
    plan->session_gen = session.buffer_gen_;
    plan->scratch_gen = scratch_gen_;
    plan->slot_table_gen = 0; // force sync_slots_cl on first execute
    plan->num_moe_layers = num_moe_layers;
    plan->top_k = top_k;
    plan->latent_size = L;
    plan->intermediate_size = Eh;
    plan->slot_table_bytes = expert_cache_.SlotTableBytes();

    try {
        plan->d_kv_pos = static_cast<int32_t*>(ctx.alloc_device(sizeof(int32_t)));
        plan->h_kv_pos = static_cast<int32_t*>(sycl::malloc_host(sizeof(int32_t), q));
        plan->d_argmax_scratch = static_cast<int32_t*>(ctx.alloc_device(320 * sizeof(int32_t)));
        plan->d_argmax_out = static_cast<aurex::ArgmaxMarginResult*>(
            ctx.alloc_device(sizeof(aurex::ArgmaxMarginResult)));
        plan->h_argmax_out = static_cast<aurex::ArgmaxMarginResult*>(
            sycl::malloc_host(sizeof(aurex::ArgmaxMarginResult), q));
        if (plan->slot_table_bytes > 0) {
            plan->h_slot_table = static_cast<int32_t*>(sycl::malloc_host(plan->slot_table_bytes, q));
        }
        plan->h_embed_pinned = static_cast<bf16*>(sycl::malloc_host(static_cast<size_t>(D) * sizeof(bf16), q));
        if (num_moe_layers > 0) {
            plan->h_topk_ids = static_cast<int32_t*>(sycl::malloc_host(
                static_cast<size_t>(num_moe_layers) * L0DecodePlan::kMaxTopK * sizeof(int32_t), q));
            plan->h_moe_z = static_cast<bf16*>(sycl::malloc_host(
                static_cast<size_t>(num_moe_layers) * L * sizeof(bf16), q));
            plan->h_gpu_w1_h = static_cast<bf16*>(sycl::malloc_host(
                static_cast<size_t>(num_moe_layers) * top_k * Eh * sizeof(bf16), q));
            plan->h_cpu_out = static_cast<float*>(sycl::malloc_host(
                static_cast<size_t>(num_moe_layers) * top_k * L * sizeof(float), q));
            plan->h_cpu_mask = static_cast<uint64_t*>(sycl::malloc_host(
                static_cast<size_t>(num_moe_layers) * sizeof(uint64_t), q));
            std::memset(plan->h_cpu_mask, 0, static_cast<size_t>(num_moe_layers) * sizeof(uint64_t));
        }
        if (!plan->d_kv_pos || !plan->h_kv_pos ||
            !plan->d_argmax_scratch || !plan->d_argmax_out || !plan->h_argmax_out ||
            (plan->slot_table_bytes > 0 && !plan->h_slot_table) ||
            !plan->h_embed_pinned ||
            (num_moe_layers > 0 && (!plan->h_topk_ids || !plan->h_moe_z || !plan->h_gpu_w1_h ||
                                    !plan->h_cpu_out || !plan->h_cpu_mask))) {
            throw std::runtime_error("failed to allocate L0 pinned/device staging buffers");
        }

        const uint32_t total_events = static_cast<uint32_t>(3 * num_moe_layers + 1);
        plan->events = std::make_unique<aurex::EventPool>(actx, total_events, /*host_visible=*/true);

        // 1. Static sync_slots_cl (runs only when expert_cache_.SlotTableGen() changes).
        plan->sync_slots_cl = create_regular_cl(actx);
        if (plan->slot_table_bytes > 0) {
            ml5_l0_check(zeCommandListAppendMemoryCopy(
                             plan->sync_slots_cl,
                             const_cast<int32_t*>(expert_cache_.SlotTableDevicePtr()),
                             plan->h_slot_table,
                             plan->slot_table_bytes,
                             nullptr, 0, nullptr),
                         "sync_slots memcpy");
        }
        ml5_l0_barrier(plan->sync_slots_cl);
        ml5_l0_check(zeCommandListClose(plan->sync_slots_cl), "close sync_slots_cl");

        if (!RecordL0DecodeCL(ctx, session, *plan, use_sparse, error_message)) {
            plan.reset();
            return false;
        }
        l0_plan_ = std::move(plan);
        return true;
    } catch (const std::exception& e) {
        set_err(error_message, std::string("MistralLarge5 L0 plan build failed: ") + e.what());
        plan.reset();
        return false;
    }
}

bool MistralLarge5Backend::RecordL0DecodeCL(Context& /*ctx*/, Session& session, L0DecodePlan& plan,
                                            bool use_sparse, std::string* error_message) {
    try {
        auto& actx = *plan.actx;
        const int S = cfg_.num_residual_streams;
        const int D = cfg_.hidden_size;
        const int H = cfg_.linear_num_key_heads;
        const int nh_h = cfg_.linear_num_householder;
        const int kd = cfg_.linear_key_head_dim;
        const int vd = cfg_.linear_value_head_dim;
        const int K_conv = cfg_.linear_conv_kernel_dim;
        const int top_k = cfg_.num_experts_per_tok;
        const int L = cfg_.moe_latent_size;
        const int Eh = cfg_.moe_intermediate_size;
        const int E = cfg_.n_routed_experts;

        ze_command_list_handle_t cl = create_regular_cl(actx);
        if (use_sparse) plan.sparse_cl = cl;
        else plan.full_cl = cl;

        const int q_dim = H * kd;
        const int k_dim = H * nh_h * kd;
        const int v_dim = H * nh_h * vd;
        const int o_dim = H * vd;
        const int mqa_q_dim = cfg_.num_attention_heads * cfg_.head_dim;
        const int mqa_kv_dim = cfg_.num_key_value_heads * cfg_.head_dim;
        const bool bias_on_logits = (cfg_.router_bias_space == "logit");
        const auto* resident_descs = expert_cache_.ResidentDescsDevicePtr();
        const auto* slot_table_dev = expert_cache_.SlotTableDevicePtr();
        bf16* disp_h_dev = expert_cache_.DispatchHDevicePtr();

        const bool fuse_scan_gn =
            (vd <= 128 && (vd % 16) == 0 && ((vd <= 64 && kd <= 256) || (vd <= 128 && kd <= 128)));

        auto append_fused_write_to_next = [&](size_t cur_li, const bf16* upd_a, const bf16* upd_b,
                                              const bf16* wl, const bf16* retl) {
            if (cur_li + 1 < layers_.size()) {
                const auto& next = layers_[cur_li + 1];
                if (next.spec.ffn_type == "moe") {
                    if (upd_b) {
                        ops::append_ml5_add_wide_write_and_dual_read_rms_norm_l0(
                            actx, cl, streams_.data_as<bf16>(), upd_a, upd_b, wl, retl,
                            next.shortcut_read_logit.data_as<bf16>(), next.shortcut_norm_w.data_as<bf16>(), x_sc_.data_as<bf16>(),
                            next.attn_read_logit.data_as<bf16>(), next.input_ln_w.data_as<bf16>(), x_mix_.data_as<bf16>(),
                            S, D, cfg_.wide_residual_max_forget, cfg_.rms_norm_eps);
                    } else {
                        ops::append_ml5_wide_write_and_dual_read_rms_norm_l0(
                            actx, cl, streams_.data_as<bf16>(), upd_a, wl, retl,
                            next.shortcut_read_logit.data_as<bf16>(), next.shortcut_norm_w.data_as<bf16>(), x_sc_.data_as<bf16>(),
                            next.attn_read_logit.data_as<bf16>(), next.input_ln_w.data_as<bf16>(), x_mix_.data_as<bf16>(),
                            S, D, cfg_.wide_residual_max_forget, cfg_.rms_norm_eps);
                    }
                } else {
                    if (upd_b) {
                        ops::append_ml5_add_wide_write_and_read_rms_norm_l0(
                            actx, cl, streams_.data_as<bf16>(), upd_a, upd_b, wl, retl,
                            next.attn_read_logit.data_as<bf16>(), next.input_ln_w.data_as<bf16>(), x_mix_.data_as<bf16>(),
                            S, D, cfg_.wide_residual_max_forget, cfg_.rms_norm_eps);
                    } else {
                        ops::append_ml5_wide_write_and_read_rms_norm_l0(
                            actx, cl, streams_.data_as<bf16>(), upd_a, wl, retl,
                            next.attn_read_logit.data_as<bf16>(), next.input_ln_w.data_as<bf16>(), x_mix_.data_as<bf16>(),
                            S, D, cfg_.wide_residual_max_forget, cfg_.rms_norm_eps);
                    }
                }
            } else {
                if (upd_b) {
                    ops::append_ml5_add_wide_write_and_read_rms_norm_l0(
                        actx, cl, streams_.data_as<bf16>(), upd_a, upd_b, wl, retl,
                        wide_readout_logit_.data_as<bf16>(), final_norm_w_.data_as<bf16>(), h_out_.data_as<bf16>(),
                        S, D, cfg_.wide_residual_max_forget, cfg_.rms_norm_eps);
                } else {
                    ops::append_ml5_wide_write_and_read_rms_norm_l0(
                        actx, cl, streams_.data_as<bf16>(), upd_a, wl, retl,
                        wide_readout_logit_.data_as<bf16>(), final_norm_w_.data_as<bf16>(), h_out_.data_as<bf16>(),
                        S, D, cfg_.wide_residual_max_forget, cfg_.rms_norm_eps);
                }
            }
            ml5_l0_barrier(cl);
        };

        // Copy token embedding & indirect kv_pos from pinned host mirrors.
        ml5_l0_check(zeCommandListAppendMemoryCopy(cl, plan.d_kv_pos, plan.h_kv_pos,
                                                   sizeof(int32_t), nullptr, 0, nullptr),
                     "copy d_kv_pos");
        ml5_l0_check(zeCommandListAppendMemoryCopy(cl, embed_buf_.data(), plan.h_embed_pinned,
                                                   static_cast<size_t>(D) * sizeof(bf16), nullptr, 0, nullptr),
                     "copy embed_buf");
        ml5_l0_barrier(cl);

        ops::append_ml5_wide_residual_init_l0(
            actx, cl, embed_buf_.data_as<bf16>(), streams_.data_as<bf16>(), S, D);
        ml5_l0_barrier(cl);

        if (!layers_.empty()) {
            const auto& l0 = layers_[0];
            if (l0.spec.ffn_type == "moe") {
                ops::append_ml5_wide_read_rms_norm_l0(
                    actx, cl, streams_.data_as<bf16>(),
                    l0.shortcut_read_logit.data_as<bf16>(), l0.shortcut_norm_w.data_as<bf16>(),
                    x_sc_.data_as<bf16>(), S, D, cfg_.rms_norm_eps);
            }
            ops::append_ml5_wide_read_rms_norm_l0(
                actx, cl, streams_.data_as<bf16>(),
                l0.attn_read_logit.data_as<bf16>(), l0.input_ln_w.data_as<bf16>(),
                x_mix_.data_as<bf16>(), S, D, cfg_.rms_norm_eps);
            ml5_l0_barrier(cl);
        } else {
            ops::append_ml5_wide_read_rms_norm_l0(
                actx, cl, streams_.data_as<bf16>(),
                wide_readout_logit_.data_as<bf16>(), final_norm_w_.data_as<bf16>(),
                h_out_.data_as<bf16>(), S, D, cfg_.rms_norm_eps);
            ml5_l0_barrier(cl);
        }

        for (size_t li = 0; li < layers_.size(); ++li) {
            auto& lw = layers_[li];
            auto& ls = session.layers_[li];
            const bool is_moe = (lw.spec.ffn_type == "moe");
            const int m = lw.moe_idx;

            if (is_moe) {
                ops::append_ml5_linear_bf16_w_out_l0(
                    actx, cl, x_sc_.data_as<bf16>(), lw.gate_weight.data_as<bf16>(),
                    router_logits_.data(), D, E, /*out_f32=*/true);
                append_mlx_gemv_l0(actx, cl, lw.down_proj.lin, x_sc_.data(), moe_z_.data());
                ml5_l0_barrier(cl);

                ops::append_ml5_moe_router_sigmoid_topk_f32_l0(
                    actx, cl, router_logits_.data_as<float>(), lw.router_biases.data_as<float>(),
                    topk_ids_.data_as<int32_t>(), topk_weights_.data_as<float>(),
                    E, top_k, cfg_.routed_scaling_factor, bias_on_logits);
                ml5_l0_check(zeCommandListAppendMemoryCopy(
                                 cl,
                                 plan.h_moe_z + static_cast<size_t>(m) * L,
                                 moe_z_.data(),
                                 static_cast<size_t>(L) * sizeof(bf16),
                                 nullptr, 0, nullptr),
                             "copy moe_z d2h");
                ml5_l0_barrier(cl);

                ml5_l0_check(zeCommandListAppendMemoryCopy(
                                 cl,
                                 plan.h_topk_ids + static_cast<size_t>(m) * L0DecodePlan::kMaxTopK,
                                 topk_ids_.data(),
                                 static_cast<size_t>(top_k) * sizeof(int32_t),
                                 plan.ev_route(m), 0, nullptr),
                             "copy topk_ids d2h");
                const int* layer_slot_map = slot_table_dev + static_cast<size_t>(m) * E;
                (void)aurex::detail::append_moe_mxfp4_w1_clamped_relu2_routed_bf16_l0(
                    actx, cl, resident_descs, layer_slot_map,
                    topk_ids_.data_as<int32_t>(), moe_z_.data_as<bf16>(), disp_h_dev,
                    /*num_tokens=*/1, top_k, L, Eh, cfg_.activation_tanh_clamp_scale);
                ml5_l0_barrier(cl);

                ml5_l0_check(zeCommandListAppendMemoryCopy(
                                 cl,
                                 plan.h_gpu_w1_h + static_cast<size_t>(m) * top_k * Eh,
                                 disp_h_dev,
                                 static_cast<size_t>(top_k) * Eh * sizeof(bf16),
                                 plan.ev_w1_done(m), 0, nullptr),
                             "copy gpu w1 h d2h");
            }

            if (ls.is_linear) {
                append_mlx_gemv_l0(actx, cl, lw.qkvg.lin, x_mix_.data(), gdp_qkvg_.data());
                ops::append_ml5_linear_bf16_w_out_l0(
                    actx, cl, x_mix_.data_as<bf16>(), lw.w_decay_beta_w.data_as<bf16>(),
                    gdp_decay_beta_.data(), D, H + H * nh_h, /*out_f32=*/true);
                ml5_l0_barrier(cl);

                ops::append_ml5_gdp_qkv_conv1d_silu_l0(
                    actx, cl,
                    gdp_qkvg_.data_as<bf16>(),
                    lw.q_conv_w.data_as<bf16>(), lw.k_conv_w.data_as<bf16>(), lw.v_conv_w.data_as<bf16>(),
                    ls.q_conv_state.data_as<bf16>(), ls.k_conv_state.data_as<bf16>(), ls.v_conv_state.data_as<bf16>(),
                    gdp_qc_.data_as<bf16>(), gdp_kc_.data_as<bf16>(), gdp_vc_.data_as<bf16>(),
                    q_dim, k_dim, v_dim, K_conv);
                ml5_l0_barrier(cl);

                if (fuse_scan_gn) {
                    ops::append_ml5_gdp_householder_scan_gated_norm_l0(
                        actx, cl,
                        gdp_qc_.data_as<bf16>(), gdp_kc_.data_as<bf16>(), gdp_vc_.data_as<bf16>(),
                        gdp_decay_beta_.data_as<float>(), gdp_decay_beta_.data_as<float>() + H,
                        lw.a_log.data_as<bf16>(), lw.dt_bias.data_as<bf16>(),
                        gdp_qkvg_.data_as<bf16>() + q_dim + k_dim + v_dim,
                        lw.o_norm_w.data_as<bf16>(),
                        ls.ssm_state.data_as<float>(), gdp_o_norm_.data_as<bf16>(),
                        H, nh_h, kd, vd, cfg_.has_linear_decay_lower_bound, cfg_.linear_decay_lower_bound,
                        cfg_.rms_norm_eps);
                    ml5_l0_barrier(cl);
                } else {
                    ops::append_ml5_gdp_householder_scan_l0(
                        actx, cl,
                        gdp_qc_.data_as<bf16>(), gdp_kc_.data_as<bf16>(), gdp_vc_.data_as<bf16>(),
                        gdp_decay_beta_.data_as<float>(), gdp_decay_beta_.data_as<float>() + H,
                        lw.a_log.data_as<bf16>(), lw.dt_bias.data_as<bf16>(),
                        ls.ssm_state.data_as<float>(), gdp_o_.data_as<bf16>(),
                        H, nh_h, kd, vd, cfg_.has_linear_decay_lower_bound, cfg_.linear_decay_lower_bound);
                    ml5_l0_barrier(cl);

                    ops::append_ml5_rms_norm_gated_group_bf16_l0(
                        actx, cl,
                        gdp_o_.data_as<bf16>(),
                        gdp_qkvg_.data_as<bf16>() + q_dim + k_dim + v_dim,
                        lw.o_norm_w.data_as<bf16>(),
                        gdp_o_norm_.data_as<bf16>(),
                        H, vd, cfg_.rms_norm_eps);
                    ml5_l0_barrier(cl);
                }

                append_mlx_gemv_l0(actx, cl, lw.wo.lin, gdp_o_norm_.data(), u_mix_.data());
                ml5_l0_barrier(cl);
            } else {
                append_mlx_gemv_l0(actx, cl, lw.qkv_idxk.lin, x_mix_.data(), dsa_qkv_idxk_.data());
                if (use_sparse) {
                    ops::append_ml5_layer_norm_bf16_l0(
                        actx, cl, x_mix_.data_as<bf16>(),
                        lw.idx_q_norm_w.data_as<bf16>(), lw.idx_q_norm_b.data_as<bf16>(),
                        idx_qn_.data_as<bf16>(), D, cfg_.indexer_norm_eps);
                    ops::append_ml5_linear_bf16_w_out_l0(
                        actx, cl, x_mix_.data_as<bf16>(), lw.idx_weights_proj_w.data_as<bf16>(),
                        idx_w_.data(), D, cfg_.index_n_heads, /*out_f32=*/true);
                }
                ml5_l0_barrier(cl);

                bf16* dsa_q_p = dsa_qkv_idxk_.data_as<bf16>();
                bf16* dsa_k_p = dsa_q_p + mqa_q_dim;
                bf16* dsa_v_p = dsa_k_p + mqa_kv_dim;
                bf16* idx_k_p = dsa_v_p + mqa_kv_dim;

                ops::append_ml5_layer_norm_bf16_l0(
                    actx, cl, idx_k_p,
                    lw.idx_k_norm_w.data_as<bf16>(), lw.idx_k_norm_b.data_as<bf16>(),
                    idx_kn_.data_as<bf16>(), cfg_.index_head_dim, cfg_.indexer_norm_eps);
                ops::append_ml5_dsa_kv_write_ctrl_l0(
                    actx, cl, dsa_k_p, dsa_v_p,
                    ls.k_cache.data_as<bf16>(), ls.v_cache.data_as<bf16>(),
                    plan.d_kv_pos,
                    cfg_.num_key_value_heads, cfg_.head_dim, session.max_seq_len_);
                if (use_sparse) {
                    append_mlx_gemv_l0(actx, cl, lw.idx_wq_b.lin, idx_qn_.data(), idx_q_.data());
                }
                ml5_l0_barrier(cl);

                ops::append_ml5_dsa_idx_k_write_ctrl_l0(
                    actx, cl, idx_kn_.data_as<bf16>(), ls.idx_k_cache.data_as<bf16>(),
                    plan.d_kv_pos, cfg_.index_head_dim);
                if (!use_sparse) {
                    ops::append_ml5_dsa_attn_ctrl_l0(
                        actx, cl, dsa_q_p,
                        ls.k_cache.data_as<bf16>(), ls.v_cache.data_as<bf16>(), dsa_o_.data_as<bf16>(),
                        plan.d_kv_pos,
                        cfg_.num_attention_heads, cfg_.num_key_value_heads, cfg_.head_dim, session.max_seq_len_);
                    ml5_l0_barrier(cl);
                } else {
                    ml5_l0_barrier(cl);
                    ops::append_ml5_dsa_idx_score_ctrl_l0(
                        actx, cl, idx_q_.data_as<bf16>(), ls.idx_k_cache.data_as<bf16>(),
                        idx_w_.data_as<float>(), idx_scores_.data_as<float>(),
                        plan.d_kv_pos, cfg_.index_n_heads, cfg_.index_head_dim);
                    ml5_l0_barrier(cl);
                    ops::append_ml5_dsa_idx_topk_ctrl_l0(
                        actx, cl, idx_scores_.data_as<float>(), idx_topk_.data_as<int32_t>(),
                        plan.d_kv_pos, cfg_.index_topk);
                    ml5_l0_barrier(cl);
                    ops::append_ml5_dsa_sparse_attn_ctrl_l0(
                        actx, cl, dsa_q_p,
                        ls.k_cache.data_as<bf16>(), ls.v_cache.data_as<bf16>(),
                        idx_topk_.data_as<int32_t>(), dsa_o_.data_as<bf16>(),
                        plan.d_kv_pos,
                        cfg_.num_attention_heads, cfg_.num_key_value_heads, cfg_.head_dim,
                        session.max_seq_len_, cfg_.index_topk);
                    ml5_l0_barrier(cl);
                }

                append_mlx_gemv_l0(actx, cl, lw.wo.lin, dsa_o_.data(), u_mix_.data());
                ml5_l0_barrier(cl);
            }

            if (lw.spec.ffn_type == "none") {
                append_fused_write_to_next(
                    li, u_mix_.data_as<bf16>(), nullptr,
                    lw.attn_write_logit.data_as<bf16>(), lw.attn_ret_logit.data_as<bf16>());
            } else {
                ops::append_ml5_wide_write_and_read_rms_norm_l0(
                    actx, cl, streams_.data_as<bf16>(), u_mix_.data_as<bf16>(),
                    lw.attn_write_logit.data_as<bf16>(), lw.attn_ret_logit.data_as<bf16>(),
                    lw.ffn_read_logit.data_as<bf16>(), lw.post_attn_ln_w.data_as<bf16>(),
                    x_ffn_.data_as<bf16>(),
                    S, D, cfg_.wide_residual_max_forget, cfg_.rms_norm_eps);
                ml5_l0_barrier(cl);

                if (lw.spec.ffn_type == "dense") {
                    append_mlx_gemv_l0(actx, cl, lw.dense_w1.lin, x_ffn_.data(), dense_h_.data());
                    ml5_l0_barrier(cl);
                    ops::append_ml5_clamped_relu2_bf16_l0(
                        actx, cl, dense_h_.data_as<bf16>(), dense_act_.data_as<bf16>(),
                        cfg_.intermediate_size, cfg_.activation_tanh_clamp_scale);
                    ml5_l0_barrier(cl);
                    append_mlx_gemv_l0(actx, cl, lw.dense_w2.lin, dense_act_.data(), u_ffn_.data());
                    ml5_l0_barrier(cl);
                    append_fused_write_to_next(
                        li, u_ffn_.data_as<bf16>(), nullptr,
                        lw.ffn_write_logit.data_as<bf16>(), lw.ffn_ret_logit.data_as<bf16>());
                } else {
                    append_mlx_gemv_l0(actx, cl, lw.shared_w1.lin, x_ffn_.data(), shared_h_.data());
                    ml5_l0_barrier(cl);

                    ops::append_ml5_clamped_relu2_bf16_l0(
                        actx, cl, shared_h_.data_as<bf16>(), shared_act_.data_as<bf16>(),
                        Eh, cfg_.activation_tanh_clamp_scale);
                    ml5_l0_barrier(cl);

                    append_mlx_gemv_l0(actx, cl, lw.shared_w2.lin, shared_act_.data(), shared_out_.data());
                    ze_event_handle_t ev_cpu = plan.ev_cpu_done(m);
                    ml5_l0_check(zeCommandListAppendWaitOnEvents(cl, 1, &ev_cpu), "WaitOnEvents(ev_cpu_done)");

                    ops::append_ml5_moe_weighted_sum_rmsnorm_hetero_indirect_bf16_l0(
                        actx, cl,
                        moe_rank_acc_.data_as<float>(),
                        plan.h_cpu_out + static_cast<size_t>(m) * top_k * L,
                        plan.h_cpu_mask + m,
                        topk_weights_.data_as<float>(),
                        lw.routed_norm_w.data_as<bf16>(),
                        moe_y_lat_.data_as<bf16>(),
                        top_k, L, cfg_.rms_norm_eps);
                    ml5_l0_barrier(cl);

                    append_mlx_gemv_l0(actx, cl, lw.up_proj.lin, moe_y_lat_.data(), moe_routed_out_.data());
                    ml5_l0_barrier(cl);

                    append_fused_write_to_next(
                        li, moe_routed_out_.data_as<bf16>(), shared_out_.data_as<bf16>(),
                        lw.ffn_write_logit.data_as<bf16>(), lw.ffn_ret_logit.data_as<bf16>());
                }
            }
        }

        append_mlx_gemv_l0(actx, cl, lm_head_.lin, h_out_.data(), logits_.data());
        ml5_l0_barrier(cl);
        (void)aurex::detail::append_argmax_margin_rows_bf16_l0(
            actx, cl,
            logits_.data_as<bf16>(),
            plan.d_argmax_scratch,
            plan.d_argmax_out,
            plan.h_argmax_out,
            /*rows=*/1,
            cfg_.vocab_size);
        ml5_l0_barrier(cl, plan.ev_head_done());
        ml5_l0_check(zeCommandListClose(cl), use_sparse ? "close sparse_cl" : "close full_cl");
        return true;
    } catch (const std::exception& e) {
        set_err(error_message, std::string("MistralLarge5 L0 CL record failed: ") + e.what());
        return false;
    }
}

void MistralLarge5Backend::ExecuteL0Decode(Context& ctx, Session& session,
                                           const int* host_token_ids, bool use_sparse) {
    using clk = std::chrono::steady_clock;
    auto ms_since = [](clk::time_point a, clk::time_point b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };
    const bool prof = profile_enabled_;
    const auto t_step0 = prof ? clk::now() : clk::time_point{};

    if (!last_step_was_l0_) {
        ctx.synchronize();
    }
    if (!host_thread_pinned_ && ops::cpu::TilePoolPinningEnabled()) {
        // Pin main thread to non-worker cores (0..1) so it NEVER collides with
        // prefill_cpu_th_/coord_thread_ (core 2) or CpuTilePool workers (cores 3..17)!
        ops::cpu::PinCurrentThreadToNonWorkerCores(ops::cpu::CpuWorkerCore(), expert_cache_.CpuThreads());
        host_thread_pinned_ = true;
    }

    auto& plan = *l0_plan_;
    auto& actx = ctx.aurex();
    const int top_k = cfg_.num_experts_per_tok;
    const int L = cfg_.moe_latent_size;
    const int Eh = cfg_.moe_intermediate_size;
    const int E = cfg_.n_routed_experts;
    const int n_moe = plan.num_moe_layers;

    EmbedTokensHostToPinned(host_token_ids, 1, plan.h_embed_pinned);
    *plan.h_kv_pos = session.current_len_;
    plan.events->reset_all();

    bool need_sync_slots = false;
    const uint64_t cur_gen = expert_cache_.SlotTableGen();
    if (plan.slot_table_gen != cur_gen) {
        if (plan.slot_table_bytes > 0) {
            std::memcpy(plan.h_slot_table, expert_cache_.SlotTableHostPtr(), plan.slot_table_bytes);
        }
        plan.slot_table_gen = cur_gen;
        need_sync_slots = true;
    }

    struct L0MonolithicGuard {
        int num_moe = 0;
        L0DecodePlan* plan_ptr = nullptr;
        bool active = false;
        ~L0MonolithicGuard() noexcept {
            if (active && plan_ptr && plan_ptr->events) {
                for (int m = 0; m < num_moe; ++m) {
                    (void)zeEventHostSignal(plan_ptr->ev_cpu_done(m));
                }
                (void)zeEventHostSynchronize(plan_ptr->ev_head_done(), 5000000000ULL);
            }
        }
    } mono_guard{n_moe, &plan, false};

    ze_command_list_handle_t batch[2]{};
    uint32_t batch_n = 0;
    if (need_sync_slots) batch[batch_n++] = plan.sync_slots_cl;
    batch[batch_n++] = use_sparse ? plan.sparse_cl : plan.full_cl;
    ml5_l0_check(zeCommandQueueExecuteCommandLists(actx.ze_compute_queue(), batch_n, batch, nullptr),
                 use_sparse ? "ExecuteCommandLists(sparse_cl)" : "ExecuteCommandLists(full_cl)");
    mono_guard.active = true;

    double route_wait_ms = 0.0;
    double cpu_run_ms = 0.0;
    std::array<int32_t, L0DecodePlan::kMaxTopK> miss_eids{};
    std::array<int32_t, L0DecodePlan::kMaxTopK> miss_ranks{};
    std::array<int32_t, L0DecodePlan::kMaxTopK> hit_eids{};
    std::array<int32_t, L0DecodePlan::kMaxTopK> hit_ranks{};

    for (int m = 0; m < n_moe; ++m) {
        const auto tr0 = prof ? clk::now() : clk::time_point{};
        ml5_l0_check(zeEventHostSynchronize(plan.ev_route(m), UINT64_MAX), "sync ev_route");
        if (prof) route_wait_ms += ms_since(tr0, clk::now());

        const int32_t* ids = plan.h_topk_ids + static_cast<size_t>(m) * L0DecodePlan::kMaxTopK;
        expert_cache_.ObserveRouting(m, ids, top_k, 1.0f);

        int miss_n = 0;
        int hit_n = 0;
        for (int r = 0; r < top_k; ++r) {
            const int32_t eid = ids[r];
            if (eid < 0 || eid >= E) continue;
            if (expert_cache_.GetSlot(m, eid) >= 0) {
                hit_eids[static_cast<size_t>(hit_n)] = eid;
                hit_ranks[static_cast<size_t>(hit_n)] = r;
                ++hit_n;
            } else {
                miss_eids[static_cast<size_t>(miss_n)] = eid;
                miss_ranks[static_cast<size_t>(miss_n)] = r;
                ++miss_n;
            }
        }
        expert_cache_.RecordDirectRouteStats(static_cast<uint64_t>(top_k), static_cast<uint64_t>(hit_n));

        uint64_t mask = 0ULL;
        const auto tc0 = prof ? clk::now() : clk::time_point{};
        if (miss_n > 0) {
            mask |= expert_cache_.RunCpuColdExpertsDirect(
                m,
                plan.h_moe_z + static_cast<size_t>(m) * L,
                miss_eids.data(),
                miss_ranks.data(),
                miss_n,
                top_k,
                plan.h_cpu_out + static_cast<size_t>(m) * top_k * L);
        }
        if (hit_n > 0) {
            ml5_l0_check(zeEventHostSynchronize(plan.ev_w1_done(m), UINT64_MAX), "sync ev_w1_done");
            mask |= expert_cache_.RunCpuW2ColDirect(
                m,
                plan.h_gpu_w1_h + static_cast<size_t>(m) * top_k * Eh,
                hit_eids.data(),
                hit_ranks.data(),
                hit_n,
                top_k,
                plan.h_cpu_out + static_cast<size_t>(m) * top_k * L);
        }
        if (prof && (miss_n > 0 || hit_n > 0)) cpu_run_ms += ms_since(tc0, clk::now());
        plan.h_cpu_mask[m] = mask;
        std::atomic_thread_fence(std::memory_order_release);
        ml5_l0_check(zeEventHostSignal(plan.ev_cpu_done(m)), "zeEventHostSignal(ev_cpu_done)");
    }

    const auto th0 = prof ? clk::now() : clk::time_point{};
    ml5_l0_check(zeEventHostSynchronize(plan.ev_head_done(), UINT64_MAX), "sync ev_head_done");
    const auto th1 = prof ? clk::now() : clk::time_point{};
    mono_guard.active = false;

    last_l0_argmax_ = *plan.h_argmax_out;
    last_l0_argmax_valid_ = true;
    session.current_len_ += 1;
    if (slot_manager_ && slot_manager_->IsValid(session.slot_handle_)) {
        slot_manager_->SyncPosition(session.slot_handle_, session.current_len_);
    }
    last_step_was_l0_ = true;
    expert_cache_.AdaptiveSwapIfDue(session.current_len_, nullptr);

    if (prof) {
        prof_router_down_ms_ += route_wait_ms;
        prof_cpu_join_ms_ += cpu_run_ms;
        prof_lm_head_ms_ += ms_since(th0, th1);
        prof_total_ms_ += ms_since(t_step0, th1);
        ++prof_decode_steps_;
        if ((prof_decode_steps_ % 32) == 0) {
            LogProfileSummary("l0-tick");
        }
    }
}

Tensor& MistralLarge5Backend::forward(Context& ctx, const int* token_ids_device, int seq_len) {
    return Forward(ctx, DefaultSession(ctx), token_ids_device, seq_len, ForwardOptions{});
}

Tensor& MistralLarge5Backend::forward(Context& ctx, const int* token_ids_device, int seq_len,
                                      const ForwardOptions& options) {
    return Forward(ctx, DefaultSession(ctx), token_ids_device, seq_len, options);
}

Tensor& MistralLarge5Backend::Forward(Context& ctx,
                                      Session& session,
                                      const int* token_ids_device,
                                      int count,
                                      const ForwardOptions& options) {
    if (slot_manager_ && session.slot_handle_.Valid()) {
        slot_manager_->ValidateHandle(session.slot_handle_, "MistralLarge5Backend::Forward");
    }
    if (count <= 0) return logits_;
    if (session.current_len_ + count > session.max_seq_len_) {
        throw std::out_of_range("MistralLarge5Backend: context length exceeded");
    }
    if (!host_thread_pinned_ && ops::cpu::TilePoolPinningEnabled()) {
        ops::cpu::PinCurrentThreadToNonWorkerCores(ops::cpu::CpuWorkerCore(), expert_cache_.CpuThreads());
        host_thread_pinned_ = true;
    }
    const int chunk = std::min(count, prefill_chunk_);
    EnsureScratch(ctx, chunk);

    // Ensure any adaptive swap from the previous step finishes before touching expert slots.
    expert_cache_.CompletePendingSwaps();

    // Fast path: monolithic single-submit native Level Zero decode graph (T = 1, dense or sparse DSA).
    if (count == 1 && options.need_logits &&
        expert_cache_.CpuOverlapEnabled() &&
        l0_decode_enabled_) {
        const bool use_sparse = (session.current_len_ + 1 > cfg_.index_topk);
        std::string l0_err;
        if (EnsureL0DecodePlan(ctx, session, use_sparse, &l0_err)) {
            const int* ids_host = options.host_token_ids;
            if (!ids_host) {
                host_ids_buf_.resize(1);
                ctx.memcpy_d2h(host_ids_buf_.data(), token_ids_device, sizeof(int));
                ids_host = host_ids_buf_.data();
            }
            ExecuteL0Decode(ctx, session, ids_host, use_sparse);
            return logits_;
        }
        AILA_LOG_WARN("[MistralLarge5] L0 decode disabled for this step, falling back to Eager: %s", l0_err.c_str());
        l0_decode_enabled_ = false;
    }

    last_step_was_l0_ = false;
    last_l0_argmax_valid_ = false;

    const int D = cfg_.hidden_size;
    const int S = cfg_.num_residual_streams;
    const int H = cfg_.linear_num_key_heads;
    const int nh_h = cfg_.linear_num_householder;
    const int kd = cfg_.linear_key_head_dim;
    const int vd = cfg_.linear_value_head_dim;
    const int q_dim = H * kd;
    const int k_dim = H * nh_h * kd;
    const int v_dim = H * nh_h * vd;
    const int o_dim = H * vd;
    const int mqa_q_dim = cfg_.num_attention_heads * cfg_.head_dim;
    const int mqa_kv_dim = cfg_.num_key_value_heads * cfg_.head_dim;
    const int K_conv = cfg_.linear_conv_kernel_dim;

    int offset = 0;
    while (offset < count) {
        const int T = std::min(chunk, count - offset);
        const int kv_pos = session.current_len_;
        const int* ids_dev = token_ids_device ? (token_ids_device + offset) : nullptr;
        const int* ids_host = options.host_token_ids ? (options.host_token_ids + offset) : nullptr;
        const bool is_decode_step = (T == 1 && options.need_logits);
        const bool prof = profile_enabled_ && is_decode_step;
        using clk = std::chrono::steady_clock;
        const auto t_step0 = prof ? clk::now() : clk::time_point{};
        auto ms_since = [](clk::time_point a, clk::time_point b) {
            return std::chrono::duration<double, std::milli>(b - a).count();
        };

        // 1. Host 8-bit embedding lookup -> 3-stream wide residual init
        EmbedTokensHost(ctx, ids_dev, T, ids_host, embed_buf_);
        ops::wide_residual_init(ctx, embed_buf_, streams_, T, S, D);

        // 2. Run 40 hybrid layers
        const bool bias_on_logits = (cfg_.router_bias_space == "logit");
        const bool is_prefill_chunk = (T > 4);
        const bool pf_detail = (profile_level_ >= 2) && is_prefill_chunk;
        if (profile_enabled_ && is_prefill_chunk) expert_cache_.ResetPrefillProfile();
        double pf_attn_shared_ms = 0.0;
        double pf_router_down_ms = 0.0, pf_gdp_gemm_ms = 0.0, pf_gdp_conv_ms = 0.0, pf_gdp_scan_ms = 0.0;
        double pf_dsa_proj_ms = 0.0, pf_dsa_attn_ms = 0.0, pf_dense_ffn_ms = 0.0, pf_shared_ffn_ms = 0.0;
        double pf_moe_up_ms = 0.0, pf_misc_ms = 0.0;
        auto sync_mark = [&](double& acc, clk::time_point& t_prev) {
            if (!pf_detail) return;
            ctx.synchronize();
            const auto now = clk::now();
            acc += ms_since(t_prev, now);
            t_prev = now;
        };
        const auto t_pf_total0 = (profile_enabled_ && is_prefill_chunk) ? clk::now() : clk::time_point{};
        if (pf_detail) ctx.synchronize();

        for (size_t li = 0; li < layers_.size(); ++li) {
            auto& lw = layers_[li];
            auto& ls = session.layers_[li];
            const bool use_async_moe = (lw.spec.ffn_type == "moe") && (T <= 4) &&
                                       expert_cache_.CpuOverlapEnabled();
            const bool use_prefill_async_moe = (lw.spec.ffn_type == "moe") && (T > 4);

            clk::time_point t_rd0{}, t_rd1{}, t_as1{}, t_gm1{}, t_cj1{}, t_ua1{}, t_pf_as0{};
            clk::time_point t_d = pf_detail ? clk::now() : clk::time_point{};
            if (use_async_moe) {
                if (prof) t_rd0 = clk::now();
                ops::wide_read_rms_norm(ctx, streams_, lw.shortcut_read_logit, lw.shortcut_norm_w,
                                        x_sc_, T, S, D, cfg_.rms_norm_eps);
                ops::linear_bf16_w_out(ctx, x_sc_, lw.gate_weight, router_logits_,
                                       T, D, cfg_.n_routed_experts);
                ops::moe_router_sigmoid_topk_f32(
                    ctx, router_logits_, lw.router_biases, topk_ids_, topk_weights_,
                    T, cfg_.n_routed_experts, cfg_.num_experts_per_tok,
                    cfg_.routed_scaling_factor, bias_on_logits);
                lw.down_proj.lin.forward(ctx, x_sc_, moe_z_, T);
                expert_cache_.StartDecodeLayerAsync(
                    ctx, lw.moe_idx, moe_z_.data_as<bf16>(), topk_ids_.data_as<int32_t>(), T);
                if (prof) t_rd1 = clk::now();
            } else if (use_prefill_async_moe) {
                ops::wide_read_rms_norm(ctx, streams_, lw.shortcut_read_logit, lw.shortcut_norm_w,
                                        x_sc_, T, S, D, cfg_.rms_norm_eps);
                ops::linear_bf16_w_out(ctx, x_sc_, lw.gate_weight, router_logits_,
                                       T, D, cfg_.n_routed_experts);
                ops::moe_router_sigmoid_topk_f32(
                    ctx, router_logits_, lw.router_biases, topk_ids_, topk_weights_,
                    T, cfg_.n_routed_experts, cfg_.num_experts_per_tok,
                    cfg_.routed_scaling_factor, bias_on_logits);
                lw.down_proj.lin.forward(ctx, x_sc_, moe_z_, T);
                sync_mark(pf_router_down_ms, t_d);
                expert_cache_.BeginPrefillLayerAsync(
                    ctx, lw.moe_idx, moe_z_.data_as<bf16>(), topk_ids_.data_as<int32_t>(), T);
                if (profile_enabled_) t_pf_as0 = clk::now();
            }

            ops::wide_read_rms_norm(ctx, streams_, lw.attn_read_logit, lw.input_ln_w,
                                    x_mix_, T, S, D, cfg_.rms_norm_eps);
            if (lw.spec.ffn_type == "moe" && !use_async_moe && !use_prefill_async_moe) {
                ops::wide_read_rms_norm(ctx, streams_, lw.shortcut_read_logit, lw.shortcut_norm_w,
                                        x_sc_, T, S, D, cfg_.rms_norm_eps);
            }
            sync_mark(pf_misc_ms, t_d);

            if (ls.is_linear) {
                lw.qkvg.lin.forward(ctx, x_mix_, gdp_qkvg_, T);
                ops::linear_bf16_w_out(ctx, x_mix_, lw.w_decay_beta_w, gdp_decay_beta_, T, D, H + H * nh_h);
                sync_mark(pf_gdp_gemm_ms, t_d);

                if (T == 1) {
                    auto* qp = gdp_qkvg_.data_as<bf16>();
                    Tensor q_v = Tensor::view(ctx, qp, {1, q_dim}, aila::DType::bf16);
                    Tensor k_v = Tensor::view(ctx, qp + q_dim, {1, k_dim}, aila::DType::bf16);
                    Tensor v_v = Tensor::view(ctx, qp + q_dim + k_dim, {1, v_dim}, aila::DType::bf16);
                    Tensor g_v = Tensor::view(ctx, qp + q_dim + k_dim + v_dim, {1, o_dim}, aila::DType::bf16);
                    auto* dbp = gdp_decay_beta_.data_as<float>();
                    Tensor dec_v = Tensor::view(ctx, dbp, {1, H}, aila::DType::f32);
                    Tensor bet_v = Tensor::view(ctx, dbp + H, {1, H * nh_h}, aila::DType::f32);
                    ops::gdp_conv1d_silu(ctx, q_v, lw.q_conv_w, ls.q_conv_state, gdp_qc_, 1, q_dim, K_conv);
                    ops::gdp_conv1d_silu(ctx, k_v, lw.k_conv_w, ls.k_conv_state, gdp_kc_, 1, k_dim, K_conv);
                    ops::gdp_conv1d_silu(ctx, v_v, lw.v_conv_w, ls.v_conv_state, gdp_vc_, 1, v_dim, K_conv);
                    ops::gdp_householder_scan(
                        ctx, gdp_qc_, gdp_kc_, gdp_vc_, dec_v, bet_v,
                        lw.a_log, lw.dt_bias, ls.ssm_state, gdp_o_,
                        1, H, nh_h, kd, vd, cfg_.has_linear_decay_lower_bound, cfg_.linear_decay_lower_bound);
                    ops::rms_norm_gated_group_bf16(
                        ctx, gdp_o_, g_v, lw.o_norm_w, gdp_o_norm_, 1, H, vd, cfg_.rms_norm_eps);
                } else {
                    ops::gdp_qkv_conv1d_silu_prefill(
                        ctx, gdp_qkvg_, lw.q_conv_w, lw.k_conv_w, lw.v_conv_w,
                        ls.q_conv_state, ls.k_conv_state, ls.v_conv_state,
                        gdp_qc_, gdp_kc_, gdp_vc_,
                        T, q_dim, k_dim, v_dim, o_dim, K_conv);
                    sync_mark(pf_gdp_conv_ms, t_d);
                    ops::gdp_householder_scan_gated_norm(
                        ctx, gdp_qc_, gdp_kc_, gdp_vc_, gdp_decay_beta_,
                        lw.a_log, lw.dt_bias,
                        gdp_qkvg_, q_dim + k_dim + v_dim + o_dim, q_dim + k_dim + v_dim,
                        lw.o_norm_w, ls.ssm_state, gdp_o_norm_,
                        T, H, nh_h, kd, vd, cfg_.has_linear_decay_lower_bound, cfg_.linear_decay_lower_bound,
                        cfg_.rms_norm_eps);
                    sync_mark(pf_gdp_scan_ms, t_d);
                }
                lw.wo.lin.forward(ctx, gdp_o_norm_, u_mix_, T);
                sync_mark(pf_gdp_gemm_ms, t_d);
            } else {
                lw.qkv_idxk.lin.forward(ctx, x_mix_, dsa_qkv_idxk_, T);

                Tensor q_v, k_v, v_v, ik_v;
                if (T == 1) {
                    auto* qp = dsa_qkv_idxk_.data_as<bf16>();
                    q_v = Tensor::view(ctx, qp, {1, mqa_q_dim}, aila::DType::bf16);
                    k_v = Tensor::view(ctx, qp + mqa_q_dim, {1, mqa_kv_dim}, aila::DType::bf16);
                    v_v = Tensor::view(ctx, qp + mqa_q_dim + mqa_kv_dim, {1, mqa_kv_dim}, aila::DType::bf16);
                    ik_v = Tensor::view(ctx, qp + mqa_q_dim + 2 * mqa_kv_dim, {1, cfg_.index_head_dim}, aila::DType::bf16);
                } else {
                    ops::split_4way_bf16(ctx, dsa_qkv_idxk_, dsa_q_, mqa_q_dim, dsa_k_, mqa_kv_dim,
                                         dsa_v_, mqa_kv_dim, idx_k_, cfg_.index_head_dim, T);
                    q_v = Tensor::view(ctx, dsa_q_.data(), {T, mqa_q_dim}, aila::DType::bf16);
                    k_v = Tensor::view(ctx, dsa_k_.data(), {T, mqa_kv_dim}, aila::DType::bf16);
                    v_v = Tensor::view(ctx, dsa_v_.data(), {T, mqa_kv_dim}, aila::DType::bf16);
                    ik_v = Tensor::view(ctx, idx_k_.data(), {T, cfg_.index_head_dim}, aila::DType::bf16);
                }

                ops::layer_norm_bf16(ctx, x_mix_, lw.idx_q_norm_w, lw.idx_q_norm_b,
                                     idx_qn_, T, D, cfg_.indexer_norm_eps);
                lw.idx_wq_b.lin.forward(ctx, idx_qn_, idx_q_, T);
                ops::layer_norm_bf16(ctx, ik_v, lw.idx_k_norm_w, lw.idx_k_norm_b,
                                     idx_kn_, T, cfg_.index_head_dim, cfg_.indexer_norm_eps);
                ops::linear_bf16_w_out(ctx, x_mix_, lw.idx_weights_proj_w, idx_w_, T, D, cfg_.index_n_heads);
                sync_mark(pf_dsa_proj_ms, t_d);

                ops::dsa_indexer_cache_and_topk(
                    ctx, idx_q_, idx_kn_, idx_w_, ls.idx_k_cache, idx_topk_, idx_scores_,
                    kv_pos, T, cfg_.index_n_heads, cfg_.index_head_dim,
                    session.max_seq_len_, cfg_.index_topk);

                ops::dsa_nope_mqa_attention(
                    ctx, q_v, k_v, v_v, ls.k_cache, ls.v_cache, dsa_o_,
                    kv_pos, T, cfg_.num_attention_heads, cfg_.num_key_value_heads, cfg_.head_dim,
                    session.max_seq_len_, (kv_pos + T > cfg_.index_topk) ? &idx_topk_ : nullptr,
                    cfg_.index_topk);
                sync_mark(pf_dsa_attn_ms, t_d);
                lw.wo.lin.forward(ctx, dsa_o_, u_mix_, T);
                sync_mark(pf_dsa_proj_ms, t_d);
            }

            ops::wide_write_inplace(ctx, streams_, u_mix_, lw.attn_write_logit, lw.attn_ret_logit,
                                    T, S, D, cfg_.wide_residual_max_forget);
            sync_mark(pf_misc_ms, t_d);

            if (lw.spec.ffn_type != "none") {
                ops::wide_read_rms_norm(ctx, streams_, lw.ffn_read_logit, lw.post_attn_ln_w,
                                        x_ffn_, T, S, D, cfg_.rms_norm_eps);
                if (lw.spec.ffn_type == "dense") {
                    lw.dense_w1.lin.forward(ctx, x_ffn_, dense_h_, T);
                    ops::clamped_relu2_bf16(ctx, dense_h_, dense_act_,
                                            static_cast<int64_t>(T) * cfg_.intermediate_size,
                                            cfg_.activation_tanh_clamp_scale);
                    lw.dense_w2.lin.forward(ctx, dense_act_, u_ffn_, T);
                    sync_mark(pf_dense_ffn_ms, t_d);
                } else {
                    lw.shared_w1.lin.forward(ctx, x_ffn_, shared_h_, T);
                    ops::clamped_relu2_bf16(ctx, shared_h_, shared_act_,
                                            static_cast<int64_t>(T) * cfg_.moe_intermediate_size,
                                            cfg_.activation_tanh_clamp_scale);
                    lw.shared_w2.lin.forward(ctx, shared_act_, shared_out_, T);
                    sync_mark(pf_shared_ffn_ms, t_d);

                    if (use_async_moe) {
                        if (prof) t_as1 = clk::now();
                        expert_cache_.SubmitDecodeGpuHits(
                            ctx, lw.moe_idx, moe_z_.data_as<bf16>(), moe_rank_acc_.data_as<float>());
                        if (prof) t_gm1 = clk::now();
                        const float* cpu_host_ptr = nullptr;
                        const uint64_t cpu_mask = expert_cache_.JoinDecodeCpuCold(&cpu_host_ptr);
                        if (prof) t_cj1 = clk::now();
                        ops::moe_weighted_sum_rmsnorm_hetero_bf16(
                            ctx, moe_rank_acc_, cpu_host_ptr, cpu_mask,
                            topk_weights_, lw.routed_norm_w, moe_y_lat_,
                            T, cfg_.num_experts_per_tok, cfg_.moe_latent_size, cfg_.rms_norm_eps);
                        if (cpu_mask != 0ULL) {
                            expert_cache_.RecordCpuOutConsumer(ctx);
                        }
                    } else if (use_prefill_async_moe) {
                        if (profile_enabled_) pf_attn_shared_ms += ms_since(t_pf_as0, clk::now());
                        expert_cache_.FinishPrefillLayer(
                            ctx, lw.moe_idx, moe_z_.data_as<bf16>(), moe_rank_acc_.data_as<float>(), T);
                        if (pf_detail) t_d = clk::now();
                        ops::moe_weighted_sum_rmsnorm_bf16(
                            ctx, moe_rank_acc_, topk_weights_, lw.routed_norm_w, moe_y_lat_,
                            T, cfg_.num_experts_per_tok, cfg_.moe_latent_size, cfg_.rms_norm_eps);
                    } else {
                        ops::linear_bf16_w_out(ctx, x_sc_, lw.gate_weight, router_logits_,
                                               T, D, cfg_.n_routed_experts);
                        ops::moe_router_sigmoid_topk_f32(
                            ctx, router_logits_, lw.router_biases, topk_ids_, topk_weights_,
                            T, cfg_.n_routed_experts, cfg_.num_experts_per_tok,
                            cfg_.routed_scaling_factor, bias_on_logits);
                        lw.down_proj.lin.forward(ctx, x_sc_, moe_z_, T);
                        expert_cache_.ForwardLayer(
                            ctx, lw.moe_idx,
                            moe_z_.data_as<bf16>(),
                            topk_ids_.data_as<int32_t>(),
                            moe_rank_acc_.data_as<float>(),
                            T);
                        ops::moe_weighted_sum_rmsnorm_bf16(
                            ctx, moe_rank_acc_, topk_weights_, lw.routed_norm_w, moe_y_lat_,
                            T, cfg_.num_experts_per_tok, cfg_.moe_latent_size, cfg_.rms_norm_eps);
                    }
                    lw.up_proj.lin.forward(ctx, moe_y_lat_, moe_routed_out_, T);
                    ops::bf16_add_out(ctx, moe_routed_out_, shared_out_, u_ffn_,
                                      static_cast<int64_t>(T) * D);
                    sync_mark(pf_moe_up_ms, t_d);
                    if (prof && use_async_moe) {
                        t_ua1 = clk::now();
                        prof_router_down_ms_ += ms_since(t_rd0, t_rd1);
                        prof_attn_shared_ms_ += ms_since(t_rd1, t_as1);
                        prof_gpu_moe_ms_ += ms_since(t_as1, t_gm1);
                        prof_cpu_join_ms_ += ms_since(t_gm1, t_cj1);
                        prof_up_add_ms_ += ms_since(t_cj1, t_ua1);
                    }
                }
                ops::wide_write_inplace(ctx, streams_, u_ffn_, lw.ffn_write_logit, lw.ffn_ret_logit,
                                        T, S, D, cfg_.wide_residual_max_forget);
                sync_mark(pf_misc_ms, t_d);
            }
        }
        if (profile_enabled_ && is_prefill_chunk) {
            ctx.synchronize();
            const double pf_tot = ms_since(t_pf_total0, clk::now());
            AILA_LOG_INFO("[ML5 PrefillChunk] T=%d pos=%d total=%.2fms attn_shared_submit=%.2fms",
                          T, kv_pos, pf_tot, pf_attn_shared_ms);
            if (pf_detail) {
                AILA_LOG_INFO("[ML5 PrefillBackbone] router_down=%.2fms gdp_gemm=%.2fms gdp_conv=%.2fms gdp_scan=%.2fms dsa_proj=%.2fms dsa_attn=%.2fms dense_ffn=%.2fms shared_ffn=%.2fms moe_up=%.2fms misc=%.2fms",
                              pf_router_down_ms, pf_gdp_gemm_ms, pf_gdp_conv_ms, pf_gdp_scan_ms,
                              pf_dsa_proj_ms, pf_dsa_attn_ms, pf_dense_ffn_ms, pf_shared_ffn_ms,
                              pf_moe_up_ms, pf_misc_ms);
            }
            expert_cache_.LogPrefillProfile("chunk");
        }

        session.current_len_ += T;
        if (slot_manager_ && slot_manager_->IsValid(session.slot_handle_)) {
            slot_manager_->SyncPosition(session.slot_handle_, session.current_len_);
        }
        offset += T;

        if (offset == count && options.need_logits) {
            if (is_decode_step) {
                sycl::event moe_done_ev = ctx.queue().ext_oneapi_submit_barrier();
                expert_cache_.AdaptiveSwapIfDue(session.current_len_, &moe_done_ev);
            }
            const auto t_lm0 = prof ? clk::now() : clk::time_point{};
            ops::wide_read_rms_norm(ctx, streams_, wide_readout_logit_, final_norm_w_,
                                    h_out_, T, S, D, cfg_.rms_norm_eps);
            Tensor last_h = Tensor::view(
                ctx,
                h_out_.data_as<bf16>() + static_cast<size_t>(T - 1) * D,
                {1, D}, aila::DType::bf16);
            lm_head_.lin.forward(ctx, last_h, logits_, 1);
            if (prof) {
                const auto t_lm1 = clk::now();
                prof_lm_head_ms_ += ms_since(t_lm0, t_lm1);
                prof_total_ms_ += ms_since(t_step0, t_lm1);
                ++prof_decode_steps_;
                if ((prof_decode_steps_ % 32) == 0) {
                    LogProfileSummary("tick");
                }
            }
        }
    }
    return logits_;
}

void MistralLarge5Backend::reset() {
    if (default_session_) Reset(*default_session_);
}

bool MistralLarge5Backend::ConsumeLastL0Argmax(int* out_token) {
    if (!last_l0_argmax_valid_) return false;
    const auto lr = last_l0_argmax_;
    last_l0_argmax_valid_ = false;
    if (lr.nonfinite || lr.index < 0 || lr.index >= cfg_.vocab_size) {
        throw std::runtime_error("MistralLarge5Backend returned nonfinite or invalid L0 greedy logits");
    }
    if (out_token) *out_token = lr.index;
    return true;
}

void MistralLarge5Backend::Reset(Session& session) {
    if (slot_manager_ && session.slot_handle_.Valid()) {
        slot_manager_->ValidateHandle(session.slot_handle_, "MistralLarge5Backend::Reset");
    }
    expert_cache_.CompletePendingSwaps();
    if (l0_plan_ && l0_plan_->actx) {
        try { l0_plan_->actx->sync_compute(); } catch (...) {}
    }
    if (ctx_) ctx_->synchronize();
    last_step_was_l0_ = false;
    last_l0_argmax_valid_ = false;
    for (auto& ls : session.layers_) {
        if (ls.is_linear) {
            ctx_->queue().memset(ls.q_conv_state.data(), 0, ls.q_conv_state.size_bytes());
            ctx_->queue().memset(ls.k_conv_state.data(), 0, ls.k_conv_state.size_bytes());
            ctx_->queue().memset(ls.v_conv_state.data(), 0, ls.v_conv_state.size_bytes());
            ctx_->queue().memset(ls.ssm_state.data(), 0, ls.ssm_state.size_bytes());
        }
    }
    if (ctx_) ctx_->synchronize();
    session.current_len_ = 0;
    if (slot_manager_ && slot_manager_->IsValid(session.slot_handle_)) {
        slot_manager_->ResetSlot(session.slot_handle_);
    }
}

int MistralLarge5Backend::Truncate(Session& session, int new_length) {
    if (new_length >= session.current_len_) {
        return session.current_len_;
    }
    Reset(session);
    return 0;
}

bool MistralLarge5Backend::truncate_kv_cache(int new_len) {
    if (!default_session_) return new_len == 0;
    if (new_len == default_session_->current_len_) return true;
    if (new_len == 0) {
        Reset(*default_session_);
        return true;
    }
    return false;
}

bool MistralLarge5Backend::ValidateAndEstimateSessionMemory(
    const ModelSpec& spec, int& maxSeqLen, size_t maxRecurrentSnapshots,
    bool useInt8Kv, int& outVocabSize,
    aila::memory::SessionMemoryReservation& outReservation,
    std::string* errorMessage) const {
    (void)maxRecurrentSnapshots;
    (void)useInt8Kv;
    const auto& config = spec.mistral_large5;
    if (config.vocab_size <= 0 || config.max_position_embeddings <= 0 || config.num_hidden_layers <= 0) {
        if (errorMessage) *errorMessage = "Invalid MistralLarge5 model dimensions";
        return false;
    }
    maxSeqLen = std::min(maxSeqLen, config.max_position_embeddings);
    outReservation = aila::memory::mistral_large5_session_memory(config, maxSeqLen);
    outVocabSize = config.vocab_size;
    return true;
}
