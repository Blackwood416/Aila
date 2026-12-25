#include "MistralLarge5Backend.hpp"
#include "../ops/MistralLarge5Ops.hpp"
#include "../profile/Profiling.hpp"
#include "../utils/EnvUtils.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace {

inline void set_err(std::string* err, const std::string& msg) {
    if (err) *err = msg;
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

} // namespace

MistralLarge5Backend::Session::Session(Context& ctx,
                                       const MistralLarge5TextConfig& cfg,
                                       int max_seq_len,
                                       std::shared_ptr<const SessionOwner> owner)
    : context_(&ctx), owner_(std::move(owner)), max_seq_len_(max_seq_len) {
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
    if (context_) {
        try { context_->synchronize(); } catch (...) {}
    }
}

MistralLarge5Backend::~MistralLarge5Backend() {
    if (profile_enabled_ && prof_decode_steps_ > 0) {
        LogProfileSummary("final");
    }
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

    auto upload_param_as_f32 = [&](const HostTensorView& pv) -> Tensor {
        const size_t n = static_cast<size_t>(pv.numel());
        Tensor t = Tensor::allocate(ctx, pv.shape, aila::DType::f32);
        std::vector<float> tmp(n);
        if (pv.dtype == DT_F16) {
            const auto* src = reinterpret_cast<const uint16_t*>(pv.ptr);
            for (size_t i = 0; i < n; ++i) tmp[i] = fp16_bits_to_f32(src[i]);
        } else if (pv.dtype == DT_F32) {
            std::memcpy(tmp.data(), pv.ptr, n * sizeof(float));
        } else if (pv.dtype == DT_BF16) {
            const auto* src = reinterpret_cast<const uint16_t*>(pv.ptr);
            for (size_t i = 0; i < n; ++i) {
                uint32_t u = static_cast<uint32_t>(src[i]) << 16;
                std::memcpy(&tmp[i], &u, sizeof(float));
            }
        } else {
            throw std::runtime_error("Unsupported MLX scale/bias dtype for " + base_name);
        }
        ctx.memcpy_h2d(t.data(), tmp.data(), n * sizeof(float));
        backbone_gpu_bytes_ += n * sizeof(float);
        return t;
    };

    dst.s = upload_param_as_f32(sv);
    dst.b = upload_param_as_f32(bv);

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
    prefill_chunk_ = std::max(1, aila::env::read_int("AILA_ML5_PREFILL_CHUNK", 128));
    profile_enabled_ = aila::env::read_flag("AILA_ML5_PROFILE", false);
    prof_decode_steps_ = 0;
    prof_router_down_ms_ = prof_attn_shared_ms_ = prof_gpu_moe_ms_ = 0.0;
    prof_cpu_join_ms_ = prof_up_add_ms_ = prof_lm_head_ms_ = prof_total_ms_ = 0.0;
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

        // 2. Final readout, norm, and 8-bit lm_head (F16 scales/biases -> F32).
        wide_readout_logit_ = upload_tensor("language_model.wide_readout_logit", aila::DType::bf16);
        final_norm_w_ = upload_tensor("language_model.norm_weight", aila::DType::bf16);
        if (!LoadOwnedMlxF16(ctx, weights, "language_model.lm_head", 8, 64, lm_head_, error_message)) {
            return false;
        }

        // 3. Load 40 non-expert layer backbones onto GPU.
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

            if (!LoadOwnedMlxF16(ctx, weights, p + "self_attn.wq", 8, 64, lw.wq, error_message) ||
                !LoadOwnedMlxF16(ctx, weights, p + "self_attn.wk", 8, 64, lw.wk, error_message) ||
                !LoadOwnedMlxF16(ctx, weights, p + "self_attn.wv", 8, 64, lw.wv, error_message) ||
                !LoadOwnedMlxF16(ctx, weights, p + "self_attn.wo", 8, 64, lw.wo, error_message)) {
                return false;
            }

            if (blk.mixer_type == "linear_attention") {
                if (!LoadOwnedMlxF16(ctx, weights, p + "self_attn.wo_gate", 8, 64, lw.wo_gate, error_message)) {
                    return false;
                }
                lw.w_decay_w = upload_tensor(p + "self_attn.w_decay.weight", aila::DType::bf16);
                lw.w_beta_w = upload_tensor(p + "self_attn.w_beta.weight", aila::DType::bf16);
                lw.q_conv_w = upload_tensor(p + "self_attn.q_conv1d_weight", aila::DType::bf16);
                lw.k_conv_w = upload_tensor(p + "self_attn.k_conv1d_weight", aila::DType::bf16);
                lw.v_conv_w = upload_tensor(p + "self_attn.v_conv1d_weight", aila::DType::bf16);
                lw.a_log = upload_tensor(p + "self_attn.A_log", aila::DType::bf16);
                lw.dt_bias = upload_tensor(p + "self_attn.dt_bias", aila::DType::bf16);
                lw.o_norm_w = upload_tensor(p + "self_attn.o_norm_weight", aila::DType::bf16);
            } else {
                if (!LoadOwnedMlxF16(ctx, weights, p + "self_attn.idx_wq_b", 8, 64, lw.idx_wq_b, error_message) ||
                    !LoadOwnedMlxF16(ctx, weights, p + "self_attn.idx_wk", 8, 64, lw.idx_wk, error_message)) {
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
        AILA_LOG_INFO("[MistralLarge5] Non-expert GPU backbone loaded: %.2f GB (%zu layers, %zu MoE layers)",
                      backbone_gpu_bytes_ / (1024.0 * 1024.0 * 1024.0),
                      layers_.size(), moe_prefixes.size());

        // 4. Load routed MXFP4 experts into GPU pool + complementary Host RAM arena.
        aila::MistralLarge5CacheConfig ccfg{};
        ccfg.num_moe_layers = static_cast<int>(moe_prefixes.size());
        ccfg.num_experts_per_layer = cfg_.n_routed_experts;
        ccfg.latent_size = cfg_.moe_latent_size;
        ccfg.intermediate_size = cfg_.moe_intermediate_size;
        ccfg.top_k = cfg_.num_experts_per_tok;
        ccfg.clamp_scale = cfg_.activation_tanh_clamp_scale;
        ccfg.num_gpu_slots = aila::env::read_int("AILA_ML5_GPU_SLOTS", -1);
        ccfg.staging_slots = std::max(1, aila::env::read_int("AILA_ML5_STAGING_SLOTS", 16));
        ccfg.vram_reserve_mb = aila::env::read_int("AILA_ML5_VRAM_RESERVE_MB", 1500);
        ccfg.use_large_pages = aila::env::read_flag("AILA_ML5_HOST_ARENA_LARGE_PAGES", true);
        ccfg.enable_cpu_overlap = aila::env::read_flag("AILA_ML5_CPU_OVERLAP", true);
        ccfg.cpu_threads = aila::env::read_int("AILA_ML5_CPU_THREADS", -1);
        ccfg.cpu_exact_f32 = aila::env::read_flag("AILA_ML5_CPU_EXACT_F32", false);
        ccfg.adaptive_swap_freq = aila::env::read_int("AILA_ML5_ADAPTIVE_SWAP_FREQ", 8);
        ccfg.adaptive_max_swaps = aila::env::read_int("AILA_ML5_MAX_SWAPS", 4);
        ccfg.adaptive_swap_min_pos = aila::env::read_int("AILA_ML5_ADAPTIVE_SWAP_MIN_POS", 16);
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
        AILA_LOG_INFO("[MistralLarge5] Remaining shards released=%zu; GPU pool=%.2f GB, staging=%.1f MB, Host arena=%.2f GB (large_pages=%d), cpu_overlap=%d (threads=%d, exact_f32=%d), swap_freq=%d max_swaps=%d min_pos=%d decay=%.2f",
                      released,
                      expert_cache_.GpuPoolBytes() / (1024.0 * 1024.0 * 1024.0),
                      expert_cache_.StagingVramBytes() / (1024.0 * 1024.0),
                      expert_cache_.HostArenaBytes() / (1024.0 * 1024.0 * 1024.0),
                      expert_cache_.UsingLargePages() ? 1 : 0,
                      expert_cache_.CpuOverlapEnabled() ? 1 : 0,
                      expert_cache_.CpuThreads(),
                      ccfg.cpu_exact_f32 ? 1 : 0,
                      ccfg.adaptive_swap_freq,
                      ccfg.adaptive_max_swaps,
                      ccfg.adaptive_swap_min_pos,
                      ccfg.adaptive_swap_decay);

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
    return std::unique_ptr<Session>(new Session(ctx, cfg_, max_seq_len_, session_owner_));
}

MistralLarge5Backend::Session& MistralLarge5Backend::DefaultSession(Context& ctx) {
    if (!default_session_) default_session_ = CreateSession(ctx);
    return *default_session_;
}

void MistralLarge5Backend::EnsureScratch(Context& ctx, int max_chunk) {
    if (max_chunk <= buf_cap_) return;
    ctx.synchronize();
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

    gdp_q_ = Tensor::allocate(ctx, {T, q_dim}, aila::DType::bf16);
    gdp_k_ = Tensor::allocate(ctx, {T, k_dim}, aila::DType::bf16);
    gdp_v_ = Tensor::allocate(ctx, {T, v_dim}, aila::DType::bf16);
    gdp_gate_ = Tensor::allocate(ctx, {T, o_dim}, aila::DType::bf16);
    gdp_qc_ = Tensor::allocate(ctx, {T, q_dim}, aila::DType::bf16);
    gdp_kc_ = Tensor::allocate(ctx, {T, k_dim}, aila::DType::bf16);
    gdp_vc_ = Tensor::allocate(ctx, {T, v_dim}, aila::DType::bf16);
    gdp_decay_ = Tensor::allocate(ctx, {T, H}, aila::DType::f32);
    gdp_beta_ = Tensor::allocate(ctx, {T, H * nh_h}, aila::DType::f32);
    gdp_o_ = Tensor::allocate(ctx, {T, o_dim}, aila::DType::bf16);
    gdp_o_norm_ = Tensor::allocate(ctx, {T, o_dim}, aila::DType::bf16);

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
    const int gs = embed_host_.group_size;
    const int64_t pcols = D / 4; // 8-bit U32 words per row
    const int64_t gcols = D / gs;
    const auto* w_all = reinterpret_cast<const uint8_t*>(embed_host_.weight_bytes.data());
    const auto* s_all = reinterpret_cast<const uint16_t*>(embed_host_.scales_bytes.data());
    const auto* b_all = reinterpret_cast<const uint16_t*>(embed_host_.biases_bytes.data());

    host_embed_buf_.resize(static_cast<size_t>(count) * static_cast<size_t>(D));
    for (int t = 0; t < count; ++t) {
        const int64_t tid = std::clamp<int64_t>(ids[t], 0, embed_host_.vocab - 1);
        const uint8_t* w_row = w_all + tid * D; // 8-bit: 1 byte per elem
        const uint16_t* s_row = s_all + tid * gcols;
        const uint16_t* b_row = b_all + tid * gcols;
        bf16* out_row = host_embed_buf_.data() + static_cast<size_t>(t) * static_cast<size_t>(D);
        for (int64_t g = 0; g < gcols; ++g) {
            const float sc = fp16_bits_to_f32(s_row[g]);
            const float bs = fp16_bits_to_f32(b_row[g]);
            const int64_t base = g * gs;
            for (int j = 0; j < gs; ++j) {
                const float q = static_cast<float>(w_row[base + j]);
                out_row[base + j] = bf16(q * sc + bs);
            }
        }
        (void)pcols;
    }
    ctx.memcpy_h2d(dst.data(), host_embed_buf_.data(), host_embed_buf_.size() * sizeof(bf16));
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
    if (count <= 0) return logits_;
    if (session.current_len_ + count > session.max_seq_len_) {
        throw std::out_of_range("MistralLarge5Backend: context length exceeded");
    }
    const int chunk = std::min(count, prefill_chunk_);
    EnsureScratch(ctx, chunk);

    const int D = cfg_.hidden_size;
    const int S = cfg_.num_residual_streams;
    const int H = cfg_.linear_num_key_heads;
    const int nh_h = cfg_.linear_num_householder;
    const int kd = cfg_.linear_key_head_dim;
    const int vd = cfg_.linear_value_head_dim;
    const int K_conv = cfg_.linear_conv_kernel_dim;

    // Ensure any adaptive swap from the previous step finishes before touching expert slots.
    expert_cache_.CompletePendingSwaps();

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
        for (size_t li = 0; li < layers_.size(); ++li) {
            auto& lw = layers_[li];
            auto& ls = session.layers_[li];
            const bool use_async_moe = (lw.spec.ffn_type == "moe") && (T <= 4) &&
                                       expert_cache_.CpuOverlapEnabled();

            clk::time_point t_rd0{}, t_rd1{}, t_as1{}, t_gm1{}, t_cj1{}, t_ua1{};
            if (use_async_moe) {
                // Pre-Mixer shortcut read -> Router -> Down -> kick off async CPU cold experts!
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
            }

            ops::wide_read_rms_norm(ctx, streams_, lw.attn_read_logit, lw.input_ln_w,
                                    x_mix_, T, S, D, cfg_.rms_norm_eps);
            // CRITICAL (sync/prefill path): read shortcut MoE input BEFORE mixer writes streams!
            if (lw.spec.ffn_type == "moe" && !use_async_moe) {
                ops::wide_read_rms_norm(ctx, streams_, lw.shortcut_read_logit, lw.shortcut_norm_w,
                                        x_sc_, T, S, D, cfg_.rms_norm_eps);
            }

            if (ls.is_linear) {
                lw.wq.lin.forward(ctx, x_mix_, gdp_q_, T);
                lw.wk.lin.forward(ctx, x_mix_, gdp_k_, T);
                lw.wv.lin.forward(ctx, x_mix_, gdp_v_, T);
                lw.wo_gate.lin.forward(ctx, x_mix_, gdp_gate_, T);
                ops::linear_bf16_w_out(ctx, x_mix_, lw.w_decay_w, gdp_decay_, T, D, H);
                ops::linear_bf16_w_out(ctx, x_mix_, lw.w_beta_w, gdp_beta_, T, D, H * nh_h);

                ops::gdp_conv1d_silu(ctx, gdp_q_, lw.q_conv_w, ls.q_conv_state, gdp_qc_, T, H * kd, K_conv);
                ops::gdp_conv1d_silu(ctx, gdp_k_, lw.k_conv_w, ls.k_conv_state, gdp_kc_, T, H * nh_h * kd, K_conv);
                ops::gdp_conv1d_silu(ctx, gdp_v_, lw.v_conv_w, ls.v_conv_state, gdp_vc_, T, H * nh_h * vd, K_conv);

                ops::gdp_householder_scan(
                    ctx, gdp_qc_, gdp_kc_, gdp_vc_, gdp_decay_, gdp_beta_,
                    lw.a_log, lw.dt_bias, ls.ssm_state, gdp_o_,
                    T, H, nh_h, kd, vd, cfg_.has_linear_decay_lower_bound, cfg_.linear_decay_lower_bound);
                ops::rms_norm_gated_group_bf16(
                    ctx, gdp_o_, gdp_gate_, lw.o_norm_w, gdp_o_norm_, T, H, vd, cfg_.rms_norm_eps);
                lw.wo.lin.forward(ctx, gdp_o_norm_, u_mix_, T);
            } else {
                lw.wq.lin.forward(ctx, x_mix_, dsa_q_, T);
                lw.wk.lin.forward(ctx, x_mix_, dsa_k_, T);
                lw.wv.lin.forward(ctx, x_mix_, dsa_v_, T);

                ops::layer_norm_bf16(ctx, x_mix_, lw.idx_q_norm_w, lw.idx_q_norm_b,
                                     idx_qn_, T, D, cfg_.indexer_norm_eps);
                lw.idx_wq_b.lin.forward(ctx, idx_qn_, idx_q_, T);
                lw.idx_wk.lin.forward(ctx, x_mix_, idx_k_, T);
                ops::layer_norm_bf16(ctx, idx_k_, lw.idx_k_norm_w, lw.idx_k_norm_b,
                                     idx_kn_, T, cfg_.index_head_dim, cfg_.indexer_norm_eps);
                ops::linear_bf16_w_out(ctx, x_mix_, lw.idx_weights_proj_w, idx_w_, T, D, cfg_.index_n_heads);

                ops::dsa_indexer_cache_and_topk(
                    ctx, idx_q_, idx_kn_, idx_w_, ls.idx_k_cache, idx_topk_,
                    kv_pos, T, cfg_.index_n_heads, cfg_.index_head_dim,
                    session.max_seq_len_, cfg_.index_topk);

                ops::dsa_nope_mqa_attention(
                    ctx, dsa_q_, dsa_k_, dsa_v_, ls.k_cache, ls.v_cache, dsa_o_,
                    kv_pos, T, cfg_.num_attention_heads, cfg_.num_key_value_heads, cfg_.head_dim,
                    session.max_seq_len_, (kv_pos + T > cfg_.index_topk) ? &idx_topk_ : nullptr,
                    cfg_.index_topk);
                lw.wo.lin.forward(ctx, dsa_o_, u_mix_, T);
            }

            ops::wide_write_inplace(ctx, streams_, u_mix_, lw.attn_write_logit, lw.attn_ret_logit,
                                    T, S, D, cfg_.wide_residual_max_forget);

            if (lw.spec.ffn_type != "none") {
                ops::wide_read_rms_norm(ctx, streams_, lw.ffn_read_logit, lw.post_attn_ln_w,
                                        x_ffn_, T, S, D, cfg_.rms_norm_eps);
                if (lw.spec.ffn_type == "dense") {
                    lw.dense_w1.lin.forward(ctx, x_ffn_, dense_h_, T);
                    ops::clamped_relu2_bf16(ctx, dense_h_, dense_act_,
                                            static_cast<int64_t>(T) * cfg_.intermediate_size,
                                            cfg_.activation_tanh_clamp_scale);
                    lw.dense_w2.lin.forward(ctx, dense_act_, u_ffn_, T);
                } else {
                    // Shared expert (runs on GPU concurrently with CPU cold experts when use_async_moe)
                    lw.shared_w1.lin.forward(ctx, x_ffn_, shared_h_, T);
                    ops::clamped_relu2_bf16(ctx, shared_h_, shared_act_,
                                            static_cast<int64_t>(T) * cfg_.moe_intermediate_size,
                                            cfg_.activation_tanh_clamp_scale);
                    lw.shared_w2.lin.forward(ctx, shared_act_, shared_out_, T);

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
                    } else {
                        // Sync/prefill path: router + latent down -> ForwardLayer -> reduce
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
            }
        }

        session.current_len_ += T;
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

void MistralLarge5Backend::Reset(Session& session) {
    expert_cache_.CompletePendingSwaps();
    if (ctx_) ctx_->synchronize();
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
