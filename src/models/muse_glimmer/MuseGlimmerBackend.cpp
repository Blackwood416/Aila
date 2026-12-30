#include "MuseGlimmerBackend.hpp"
#include "lora/LoraApplier.hpp"
#include "base/ResourceConfig.hpp"
#include "memory/SessionMemory.hpp"
#include "core/AurexBridge.hpp"
#include "base/LargePages.hpp"
#include "ops/muse_glimmer/MuseGlimmerL0Ops.hpp"
#include "ops/muse_glimmer/MuseGlimmerOps.hpp"
#include "base/Profiling.hpp"
#include "base/DxgiMemory.hpp"
#include "base/EnvUtils.hpp"

#include <aurex/aurex.hpp>
#include <aurex/ops.hpp>
#include <aurex/ops_mlx_quant.hpp>
#include <aurex/ops_norm_tensor.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#ifdef _WIN32
#include <malloc.h>
#else
#include <cstdlib>
#endif
#include <stdexcept>

namespace {
inline void* mg_aligned_alloc(size_t size, size_t alignment) {
#ifdef _WIN32
    return _aligned_malloc(size, alignment);
#else
    const size_t aligned_size = ((size + alignment - 1) / alignment) * alignment;
    return std::aligned_alloc(alignment, aligned_size > 0 ? aligned_size : alignment);
#endif
}
inline void mg_aligned_free(void* ptr) {
#ifdef _WIN32
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}
} // namespace


namespace {

constexpr int kMlpGroupSize = 64;
constexpr int kMlpSplitAlign = 256;
constexpr int kMaxChunkNeurons = 2048;
constexpr size_t kMaxL0Plans = 16;

std::atomic<uint64_t> g_next_mg_session_id{1};

inline void mg_ze_check(ze_result_t r, const char* what) {
    if (r != ZE_RESULT_SUCCESS) {
        throw std::runtime_error(std::string("MuseGlimmerBackend L0: ") + what + " failed");
    }
}

inline size_t align_up(size_t v, size_t a) noexcept {
    return (v + a - 1) & ~(a - 1);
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

inline size_t bytes_per_mlp_neuron(int H, int gs) noexcept {
    // 3 matrices (gate, up, down) * H elements:
    //   0.5 B/weight (4-bit) + (2 B scale + 2 B bias) / gs
    return static_cast<size_t>(3) * static_cast<size_t>(H) / 2 +
           static_cast<size_t>(3) * (static_cast<size_t>(H) / static_cast<size_t>(gs)) * 4;
}

} // namespace

size_t MuseGlimmerBackend::ComputeChunkLayout(int H, int ci,
                                              MatSlice& gu_out,
                                              MatSlice& dn_out,
                                              int bits, int gs) {
    const size_t gu_wb = static_cast<size_t>(2 * ci) * (static_cast<size_t>(H) / 8) * sizeof(uint32_t);
    const size_t gu_sb = static_cast<size_t>(2 * ci) * (static_cast<size_t>(H) / gs) * sizeof(bf16);
    const size_t dn_wb = static_cast<size_t>(H) * (static_cast<size_t>(ci) / 8) * sizeof(uint32_t);
    const size_t dn_sb = static_cast<size_t>(H) * (static_cast<size_t>(ci) / gs) * sizeof(bf16);

    size_t off = 0;
    gu_out.w_off = off; off = align_up(off + gu_wb, 64);
    gu_out.s_off = off; off = align_up(off + gu_sb, 64);
    gu_out.b_off = off; off = align_up(off + gu_sb, 64);
    gu_out.out_features = 2 * ci;
    gu_out.in_features = H;
    gu_out.bits = bits;
    gu_out.group_size = gs;

    dn_out.w_off = off; off = align_up(off + dn_wb, 64);
    dn_out.s_off = off; off = align_up(off + dn_sb, 64);
    dn_out.b_off = off; off = align_up(off + dn_sb, 64);
    dn_out.out_features = H;
    dn_out.in_features = ci;
    dn_out.bits = bits;
    dn_out.group_size = gs;

    return align_up(off, 64);
}

MuseGlimmerBackend::Session::Session(Context& ctx,
                                     const MuseGlimmerTextConfig& cfg,
                                     int max_seq_len,
                                     std::shared_ptr<const SessionOwner> owner)
    : context_(&ctx),
      owner_(std::move(owner)),
      session_id_(g_next_mg_session_id.fetch_add(1, std::memory_order_relaxed)),
      max_seq_len_(max_seq_len) {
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
    if (auto mgr = slot_manager_.lock()) {
        mgr->ReleaseSlot(slot_handle_);
    }
    if (context_) {
        try { context_->synchronize(); } catch (...) {}
    }
}

MuseGlimmerBackend::~MuseGlimmerBackend() {
    ReleaseAttachedCapabilities();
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

void MuseGlimmerBackend::DestroyL0Plans() noexcept {
    if (offload_ctx_) {
        try { offload_ctx_->aurex().sync_all(); } catch (...) {}
        try { offload_ctx_->synchronize(); } catch (...) {}
    }
    for (auto& plan : l0_plans_) {
        if (!plan) continue;
        for (ze_command_list_handle_t cl : plan->segments) {
            if (cl) {
                (void)zeCommandListDestroy(cl);
            }
        }
        plan->segments.clear();
        plan->events.reset();
    }
    l0_plans_.clear();
}

void MuseGlimmerBackend::DestroyOffloadResources() noexcept {
    for (int i = 0; i < 2; ++i) {
        if (cpu_out_h2d_pending_[i]) {
            try { cpu_out_h2d_ev_[i].wait(); } catch (...) {}
            cpu_out_h2d_pending_[i] = false;
        }
    }
    DestroyL0Plans();
    if (offload_ctx_) {
        try { offload_ctx_->aurex().sync_all(); } catch (...) {}
        try { offload_ctx_->synchronize(); } catch (...) {}
    }
    cpu_pool_.reset();
    copy_events_.reset();
    if (offload_ctx_) {
        if (d_start_pos_dev_) {
            sycl::free(d_start_pos_dev_, offload_ctx_->queue());
            d_start_pos_dev_ = nullptr;
        }
        if (h_start_pos_) {
            sycl::free(h_start_pos_, offload_ctx_->queue());
            h_start_pos_ = nullptr;
        }
        for (uint8_t* p : chunk_staging_dev_) {
            if (p) sycl::free(p, offload_ctx_->queue());
        }
        chunk_staging_dev_.clear();
        if (cpu_x_h_) {
            sycl::free(cpu_x_h_, offload_ctx_->queue());
            cpu_x_h_ = nullptr;
        }
        for (int i = 0; i < 2; ++i) {
            if (cpu_out_h_[i]) {
                sycl::free(cpu_out_h_[i], offload_ctx_->queue());
                cpu_out_h_[i] = nullptr;
            }
        }
    }
    for (auto& lw : layers_) {
        lw.host_chunks.clear();
    }
    for (auto& a : host_arenas_) {
        if (!a.ptr) continue;
        if (a.is_large_pages) {
            aila::memory::FreeLargePages(a.ptr, a.bytes);
        } else {
            mg_aligned_free(a.ptr);
        }
    }
    host_arenas_.clear();
    host_using_large_pages_ = false;
    num_chunk_staging_slots_ = 0;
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

    if (!spec.is_mlx_affine() || spec.quantization.bits != 4 || spec.quantization.group_size != kMlpGroupSize) {
        return fail("MuseGlimmerBackend currently requires MLX affine 4-bit (group_size=64) weights");
    }
    if (max_seq_len <= 0) {
        return fail("MuseGlimmerBackend: invalid max_seq_len");
    }

    DestroyOffloadResources();
    default_session_.reset();
    slot_manager_.reset();
    layers_.clear();
    session_owner_ = std::make_shared<SessionOwner>();
    offload_ctx_ = &ctx;
    cfg_ = spec.muse_glimmer;
    max_seq_len_ = max_seq_len;
    const int H = cfg_.hidden_size;
    const int I = cfg_.intermediate_size;
    const int L = cfg_.num_hidden_layers;
    if ((H % kMlpGroupSize) != 0 || (I % kMlpGroupSize) != 0) {
        return fail("MuseGlimmerBackend: hidden_size and intermediate_size must be multiples of 64");
    }
    q_dim_ = cfg_.num_attention_heads * cfg_.head_dim;
    kv_dim_ = cfg_.num_key_value_heads * cfg_.head_dim;
    qkvg_dim_ = 2 * q_dim_ + 2 * kv_dim_;
    gpu_weight_bytes_ = 0;
    host_offload_bytes_ = 0;
    max_chunk_bytes_ = 0;
    max_chunk_inter_ = 0;
    num_full_gpu_layers_ = 0;
    num_split_layers_ = 0;
    num_host_mlp_layers_ = 0;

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
        embed_host_.hidden = H;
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
        head_ref.in_features = H;
        std::string err;
        if (!lm_head_mlx_.init(ctx, head_ref, &err)) {
            return fail("MuseGlimmerBackend: lm_head init failed: " + err);
        }
    }

    // 3. Measure exact per-layer attention + MLP size and plan sub-layer MLP neuron split.
    auto sum_mat_bytes = [&](const std::string& base) -> size_t {
        const auto wv = weights.host_view(base + ".weight");
        const auto sv = weights.host_view(base + ".scales");
        const auto bv = weights.host_view(base + ".biases");
        if (!wv.valid() || !sv.valid() || !bv.valid()) return 0;
        return wv.bytes + sv.bytes + bv.bytes;
    };
    const std::string p0 = lm_prefix + "layers.0.";
    const size_t attn_bytes_0 =
        sum_mat_bytes(p0 + "self_attn.q_proj") + sum_mat_bytes(p0 + "self_attn.gate_proj") +
        sum_mat_bytes(p0 + "self_attn.k_proj") + sum_mat_bytes(p0 + "self_attn.v_proj") +
        sum_mat_bytes(p0 + "self_attn.o_proj") +
        weights.host_view(p0 + "input_layernorm.weight").bytes +
        weights.host_view(p0 + "post_attention_layernorm.weight").bytes +
        weights.host_view(p0 + "pre_feedforward_layernorm.weight").bytes +
        weights.host_view(p0 + "post_feedforward_layernorm.weight").bytes;
    const size_t mlp_bytes_0 =
        sum_mat_bytes(p0 + "mlp.gate_proj") + sum_mat_bytes(p0 + "mlp.up_proj") +
        sum_mat_bytes(p0 + "mlp.down_proj");
    const size_t per_layer_bytes = attn_bytes_0 + mlp_bytes_0;
    const size_t b_per_neuron = bytes_per_mlp_neuron(H, gs);
    if (attn_bytes_0 == 0 || mlp_bytes_0 == 0 || b_per_neuron == 0) {
        return fail("MuseGlimmerBackend: missing layer 0 MLX weights under " + lm_prefix);
    }

    size_t est_kv_bytes = 0;
    for (int l = 0; l < L; ++l) {
        const size_t cap = static_cast<size_t>(kv_cap_for_layer(cfg_, max_seq_len, l));
        est_kv_bytes += 2 * static_cast<size_t>(cfg_.num_key_value_heads) * cap *
                        static_cast<size_t>(cfg_.head_dim) * sizeof(bf16);
    }

    const int override_gpu_layers = aila::config::ResolveGpuLayers(-1, "AILA_MG_GPU_LAYERS");
    const int reserve_mb = aila::config::ResolveVramReserveMb(1400, "AILA_MG_VRAM_RESERVE_MB");
    const std::string df2_env = aila::env::read_string("AILA_DFLASH2_MODEL", "");
    const bool has_df2 = !df2_env.empty();
    const bool df2_bf16_scales = aila::env::read_flag("AILA_DFLASH2_FRACQ4_BF16_SCALES", true);
    // DFlash2 frac_q4 quantizes conv_proj as 4-bit MLX (g64) by default (~1320 MB VRAM total).
    const size_t df2_reserve_bytes = has_df2
        ? (static_cast<size_t>(df2_bf16_scales ? 1363 : 1403) << 20)
        : 0;
    const size_t scratch_reserve_bytes = static_cast<size_t>(260) << 20;
    const int req_split_layers = aila::env::read_int("AILA_MG_CPU_SPLIT_LAYERS", -1);
    l0_graph_enabled_ = aila::env::read_flag("AILA_MG_L0_GRAPH", true);
    const int req_chunk_slots = aila::env::read_int("AILA_MG_STAGING_SLOTS", 1);
    const int want_chunk_slots = std::clamp(req_chunk_slots, 1, 2);
    const int max_chunk_n = std::min(kMaxChunkNeurons, I);
    MatSlice dummy_gu{}, dummy_dn{};
    const size_t est_chunk_bytes = ComputeChunkLayout(H, max_chunk_n, dummy_gu, dummy_dn, bits, gs);

    int64_t total_host_neurons = 0;
    size_t avail_bytes = 0;
    if (override_gpu_layers >= 0) {
        const int clamped_gl = std::clamp(override_gpu_layers, 0, L);
        total_host_neurons = static_cast<int64_t>(L - clamped_gl) * I;
    } else {
        std::array<uint8_t, 8> luid{};
        aila::DxgiLocalVramInfo vram{};
        if (ctx.query_device_luid(luid)) {
            vram = aila::QueryDxgiLocalVramByLuid(luid.data());
        } else {
            vram = aila::QueryDxgiLocalVram();
        }
        avail_bytes = vram.valid
            ? static_cast<size_t>(vram.availableBytes)
            : (static_cast<size_t>(14) << 30);
        const size_t fixed_overhead = (static_cast<size_t>(reserve_mb) << 20) +
                                      est_kv_bytes + scratch_reserve_bytes + df2_reserve_bytes;
        const size_t budget_for_layers = (avail_bytes > fixed_overhead) ? (avail_bytes - fixed_overhead) : 0;
        const size_t full_stack_bytes = static_cast<size_t>(L) * per_layer_bytes;
        if (budget_for_layers >= full_stack_bytes) {
            total_host_neurons = 0;
        } else {
            const size_t staging_reserve = static_cast<size_t>(want_chunk_slots) * est_chunk_bytes;
            const size_t effective_budget = (budget_for_layers > staging_reserve)
                ? (budget_for_layers - staging_reserve) : 0;
            const size_t min_attn_stack = static_cast<size_t>(L) * attn_bytes_0;
            if (effective_budget < min_attn_stack) {
                return fail("MuseGlimmerBackend: insufficient VRAM to keep all 52 attention stacks GPU-resident");
            }
            const size_t deficit_bytes = (full_stack_bytes > effective_budget)
                ? (full_stack_bytes - effective_budget) : 0;
            const int64_t max_total_n = static_cast<int64_t>(L) * I;
            total_host_neurons = static_cast<int64_t>(
                align_up(static_cast<size_t>((deficit_bytes + b_per_neuron - 1) / b_per_neuron), kMlpSplitAlign));
            total_host_neurons = std::min(total_host_neurons, max_total_n);
        }
    }

    // Assign host_inter per layer (uniformly interleaved, 256-aligned for Aurex fast paths).
    std::vector<int> layer_host_inter(static_cast<size_t>(L), 0);
    std::vector<int> host_layer_indices;
    if (total_host_neurons > 0) {
        const int64_t total_groups = total_host_neurons / kMlpSplitAlign;
        const int64_t i_groups = I / kMlpSplitAlign;
        const int min_layers = static_cast<int>((total_groups + i_groups - 1) / i_groups);
        const int split_target = (req_split_layers > 0)
            ? std::clamp(req_split_layers, min_layers, L)
            : ((has_df2 && l0_graph_enabled_) ? L : min_layers);
        host_layer_indices.reserve(static_cast<size_t>(split_target));
        int prev = -1;
        for (int k = 0; k < split_target; ++k) {
            int idx = ((k + 1) * L) / (split_target + 1);
            if (idx <= prev) idx = prev + 1;
            const int max_allowed = L - (split_target - k);
            if (idx > max_allowed) idx = max_allowed;
            host_layer_indices.push_back(idx);
            prev = idx;
        }
        int64_t rem_groups = total_groups;
        for (int k = 0; k < split_target; ++k) {
            const int left = split_target - k;
            const int64_t take = std::min(i_groups, (rem_groups + left - 1) / left);
            layer_host_inter[static_cast<size_t>(host_layer_indices[static_cast<size_t>(k)])] =
                static_cast<int>(take * kMlpSplitAlign);
            rem_groups -= take;
        }
    }

    // Precompute total host arena bytes for a single Windows 2MB large-page allocation.
    size_t total_host_arena_bytes = 0;
    const size_t kArenaAlign = 4096;
    for (int l = 0; l < L; ++l) {
        int rem = layer_host_inter[static_cast<size_t>(l)];
        while (rem > 0) {
            const int ci = std::min(kMaxChunkNeurons, rem);
            MatSlice gu_s{}, dn_s{};
            const size_t cb = ComputeChunkLayout(H, ci, gu_s, dn_s, bits, gs);
            max_chunk_bytes_ = std::max(max_chunk_bytes_, cb);
            max_chunk_inter_ = std::max(max_chunk_inter_, ci);
            total_host_arena_bytes = align_up(total_host_arena_bytes + cb, kArenaAlign);
            rem -= ci;
        }
    }

    uint8_t* arena_cursor = nullptr;
    if (total_host_arena_bytes > 0) {
        bool use_lp = aila::config::ResolveHostArenaLargePages(true, "AILA_MG_LARGE_PAGES");
        if (use_lp) {
            try {
                const size_t rounded = aila::memory::LargePageAllocationSize(total_host_arena_bytes);
                void* p = aila::memory::AllocateLargePages(rounded);
                if (p) {
                    host_arenas_.push_back({static_cast<uint8_t*>(p), rounded, true});
                    host_using_large_pages_ = true;
                    arena_cursor = static_cast<uint8_t*>(p);
                }
            } catch (const std::exception& e) {
                AILA_LOG_INFO("[MuseGlimmer] LargePages unavailable (%s); falling back to aligned RAM", e.what());
            }
        }
        if (!arena_cursor) {
            void* p = mg_aligned_alloc(total_host_arena_bytes, 4096);
            if (!p) {
                return fail("MuseGlimmerBackend: failed to allocate host MLP arena (" +
                            std::to_string(total_host_arena_bytes) + " bytes)");
            }
            host_arenas_.push_back({static_cast<uint8_t*>(p), total_host_arena_bytes, false});
            arena_cursor = static_cast<uint8_t*>(p);
        }
    }

    // 4. Load all 52 layers (100% GPU attention + sub-layer split MLP).
    layers_.resize(static_cast<size_t>(L));
    std::vector<uint8_t> slice_tmp;
    const size_t packed_h = static_cast<size_t>(H) / 8;
    const size_t ng_h = static_cast<size_t>(H) / gs;
    const size_t packed_i = static_cast<size_t>(I) / 8;
    const size_t ng_i = static_cast<size_t>(I) / gs;

    for (int l = 0; l < L; ++l) {
        const std::string p = lm_prefix + "layers." + std::to_string(l) + ".";
        auto& lw = layers_[static_cast<size_t>(l)];
        lw.is_sliding = cfg_.is_sliding_layer(l) && cfg_.sliding_window > 0;
        lw.rope_theta = cfg_.rope_theta_for_layer(l);
        lw.host_inter = layer_host_inter[static_cast<size_t>(l)];
        lw.gpu_inter = I - lw.host_inter;
        if (lw.host_inter == 0) ++num_full_gpu_layers_;
        else if (lw.gpu_inter > 0) ++num_split_layers_;
        else ++num_host_mlp_layers_;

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
        if (lw.rope_theta > 0.0f) {
            const int half_d = cfg_.head_dim / 2;
            std::vector<float> inv_freq(static_cast<size_t>(half_d));
            const double d_theta = static_cast<double>(lw.rope_theta);
            for (int d = 0; d < half_d; ++d) {
                inv_freq[static_cast<size_t>(d)] = static_cast<float>(
                    std::pow(d_theta, -2.0 * static_cast<double>(d) / static_cast<double>(cfg_.head_dim)));
            }
            lw.inv_freq_dev = Tensor::allocate(ctx, {half_d}, aila::DType::f32);
            ctx.memcpy_h2d(lw.inv_freq_dev.data(), inv_freq.data(), inv_freq.size() * sizeof(float));
            gpu_weight_bytes_ += inv_freq.size() * sizeof(float);
        }

        auto erase_mlx = [&](const std::string& base) {
            weights.erase(base + ".weight");
            weights.erase(base + ".scales");
            weights.erase(base + ".biases");
        };

        // Attention is ALWAYS 100% GPU-resident.
        {
            auto load_ref = [&](const std::string& base, MlxAffineWeightRef& ref) {
                std::string err;
                if (!LoadMlxAffineWeightRef(ctx, weights, base + ".weight", ref, bits, gs, &err)) {
                    throw std::runtime_error("MuseGlimmerBackend: " + err);
                }
            };
            MlxAffineWeightRef qr, gr, kr, vr, or_;
            load_ref(p + "self_attn.q_proj", qr);
            load_ref(p + "self_attn.gate_proj", gr);
            load_ref(p + "self_attn.k_proj", kr);
            load_ref(p + "self_attn.v_proj", vr);
            load_ref(p + "self_attn.o_proj", or_);

            MlxAffineLinear ql, gl, kl, vl;
            std::string err;
            if (!ql.init(ctx, qr, &err) || !gl.init(ctx, gr, &err) ||
                !kl.init(ctx, kr, &err) || !vl.init(ctx, vr, &err) ||
                !lw.qkvg_proj.init_fused_rows(ctx, ql, gl, kl, vl, &err)) {
                throw std::runtime_error("MuseGlimmerBackend: fuse qkvg failed: " + err);
            }
            erase_mlx(p + "self_attn.q_proj");
            erase_mlx(p + "self_attn.gate_proj");
            erase_mlx(p + "self_attn.k_proj");
            erase_mlx(p + "self_attn.v_proj");
            if (!lw.o_proj.init(ctx, or_, &err)) {
                throw std::runtime_error("MuseGlimmerBackend: init o_proj failed: " + err);
            }
            auto sum_mlx = [](const MlxAffineLinear& m) -> size_t {
                return m.packed_weight_tensor()->size_bytes() +
                       m.scales_tensor()->size_bytes() +
                       m.biases_tensor()->size_bytes();
            };
            gpu_weight_bytes_ += sum_mlx(lw.qkvg_proj) + sum_mlx(lw.o_proj);
        }

        // MLP host views (used for exact GPU slicing and/or Host chunk packing).
        const auto mgw = weights.host_view(p + "mlp.gate_proj.weight");
        const auto mgs = weights.host_view(p + "mlp.gate_proj.scales");
        const auto mgb = weights.host_view(p + "mlp.gate_proj.biases");
        const auto muw = weights.host_view(p + "mlp.up_proj.weight");
        const auto mus = weights.host_view(p + "mlp.up_proj.scales");
        const auto mub = weights.host_view(p + "mlp.up_proj.biases");
        const auto dw = weights.host_view(p + "mlp.down_proj.weight");
        const auto ds = weights.host_view(p + "mlp.down_proj.scales");
        const auto db = weights.host_view(p + "mlp.down_proj.biases");
        if (!mgw.valid() || !mgs.valid() || !mgb.valid() ||
            !muw.valid() || !mus.valid() || !mub.valid() ||
            !dw.valid() || !ds.valid() || !db.valid()) {
            return fail("MuseGlimmerBackend: missing MLP tensors at layer " + std::to_string(l));
        }

        // GPU portion: neurons [0 .. lw.gpu_inter)
        if (lw.gpu_inter == I) {
            auto load_ref = [&](const std::string& base, MlxAffineWeightRef& ref) {
                std::string err;
                if (!LoadMlxAffineWeightRef(ctx, weights, base + ".weight", ref, bits, gs, &err)) {
                    throw std::runtime_error("MuseGlimmerBackend: " + err);
                }
            };
            MlxAffineWeightRef mgr, mur, dr;
            load_ref(p + "mlp.gate_proj", mgr);
            load_ref(p + "mlp.up_proj", mur);
            load_ref(p + "mlp.down_proj", dr);
            MlxAffineLinear mgl, mul;
            std::string err;
            if (!mgl.init(ctx, mgr, &err) || !mul.init(ctx, mur, &err) ||
                !lw.gate_up_proj.init_fused_rows(ctx, mgl, mul, &err)) {
                throw std::runtime_error("MuseGlimmerBackend: fuse gate_up failed: " + err);
            }
            erase_mlx(p + "mlp.gate_proj");
            erase_mlx(p + "mlp.up_proj");
            if (!lw.down_proj.init(ctx, dr, &err)) {
                throw std::runtime_error("MuseGlimmerBackend: init down_proj failed: " + err);
            }
            auto sum_mlx = [](const MlxAffineLinear& m) -> size_t {
                return m.packed_weight_tensor()->size_bytes() +
                       m.scales_tensor()->size_bytes() +
                       m.biases_tensor()->size_bytes();
            };
            gpu_weight_bytes_ += sum_mlx(lw.gate_up_proj) + sum_mlx(lw.down_proj);
        } else if (lw.gpu_inter > 0) {
            const int gi = lw.gpu_inter;
            const size_t gw_bytes = static_cast<size_t>(gi) * packed_h * sizeof(uint32_t);
            const size_t gs_bytes = static_cast<size_t>(gi) * ng_h * sizeof(bf16);
            lw.gpu_gu_owned.weight = Tensor::allocate(ctx, {2 * gi, static_cast<int64_t>(packed_h)}, aila::DType::u32);
            lw.gpu_gu_owned.scales = Tensor::allocate(ctx, {2 * gi, static_cast<int64_t>(ng_h)}, aila::DType::bf16);
            lw.gpu_gu_owned.biases = Tensor::allocate(ctx, {2 * gi, static_cast<int64_t>(ng_h)}, aila::DType::bf16);
            ctx.memcpy_h2d(lw.gpu_gu_owned.weight.data(), mgw.ptr, gw_bytes);
            ctx.memcpy_h2d(static_cast<uint8_t*>(lw.gpu_gu_owned.weight.data()) + gw_bytes, muw.ptr, gw_bytes);
            ctx.memcpy_h2d(lw.gpu_gu_owned.scales.data(), mgs.ptr, gs_bytes);
            ctx.memcpy_h2d(static_cast<uint8_t*>(lw.gpu_gu_owned.scales.data()) + gs_bytes, mus.ptr, gs_bytes);
            ctx.memcpy_h2d(lw.gpu_gu_owned.biases.data(), mgb.ptr, gs_bytes);
            ctx.memcpy_h2d(static_cast<uint8_t*>(lw.gpu_gu_owned.biases.data()) + gs_bytes, mub.ptr, gs_bytes);

            const size_t p_gi = static_cast<size_t>(gi) / 8;
            const size_t g_gi = static_cast<size_t>(gi) / gs;
            const size_t dw_bytes = static_cast<size_t>(H) * p_gi * sizeof(uint32_t);
            const size_t ds_bytes = static_cast<size_t>(H) * g_gi * sizeof(bf16);
            lw.gpu_down_owned.weight = Tensor::allocate(ctx, {H, static_cast<int64_t>(p_gi)}, aila::DType::u32);
            lw.gpu_down_owned.scales = Tensor::allocate(ctx, {H, static_cast<int64_t>(g_gi)}, aila::DType::bf16);
            lw.gpu_down_owned.biases = Tensor::allocate(ctx, {H, static_cast<int64_t>(g_gi)}, aila::DType::bf16);

            slice_tmp.resize(std::max(dw_bytes, ds_bytes));
            auto copy_col_slice_u32 = [&](const uint8_t* src, size_t src_cols, size_t dst_cols, void* dst_dev) {
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(src);
                uint32_t* d32 = reinterpret_cast<uint32_t*>(slice_tmp.data());
                for (int r = 0; r < H; ++r) {
                    std::memcpy(d32 + static_cast<size_t>(r) * dst_cols,
                                s32 + static_cast<size_t>(r) * src_cols,
                                dst_cols * sizeof(uint32_t));
                }
                ctx.memcpy_h2d(dst_dev, d32, static_cast<size_t>(H) * dst_cols * sizeof(uint32_t));
            };
            auto copy_col_slice_bf16 = [&](const uint8_t* src, size_t src_cols, size_t dst_cols, void* dst_dev) {
                const bf16* sb = reinterpret_cast<const bf16*>(src);
                bf16* db_t = reinterpret_cast<bf16*>(slice_tmp.data());
                for (int r = 0; r < H; ++r) {
                    std::memcpy(db_t + static_cast<size_t>(r) * dst_cols,
                                sb + static_cast<size_t>(r) * src_cols,
                                dst_cols * sizeof(bf16));
                }
                ctx.memcpy_h2d(dst_dev, db_t, static_cast<size_t>(H) * dst_cols * sizeof(bf16));
            };
            copy_col_slice_u32(dw.ptr, packed_i, p_gi, lw.gpu_down_owned.weight.data());
            copy_col_slice_bf16(ds.ptr, ng_i, g_gi, lw.gpu_down_owned.scales.data());
            copy_col_slice_bf16(db.ptr, ng_i, g_gi, lw.gpu_down_owned.biases.data());

            MlxAffineWeightRef gref{p + "mlp.gate_up_gpu", &lw.gpu_gu_owned.weight,
                                    &lw.gpu_gu_owned.scales, &lw.gpu_gu_owned.biases,
                                    bits, gs, 2 * gi, H};
            MlxAffineWeightRef dref{p + "mlp.down_gpu", &lw.gpu_down_owned.weight,
                                    &lw.gpu_down_owned.scales, &lw.gpu_down_owned.biases,
                                    bits, gs, H, gi};
            std::string err;
            if (!lw.gate_up_proj.init(ctx, gref, &err) || !lw.down_proj.init(ctx, dref, &err)) {
                throw std::runtime_error("MuseGlimmerBackend: init sliced GPU MLP failed: " + err);
            }
            gpu_weight_bytes_ += 2 * gw_bytes + 4 * gs_bytes + dw_bytes + 2 * ds_bytes;
        }

        // Host chunks: neurons [lw.gpu_inter .. I)
        if (lw.host_inter > 0) {
            int i0 = lw.gpu_inter;
            while (i0 < I) {
                const int ci = std::min(kMaxChunkNeurons, I - i0);
                HostMlpChunk ch{};
                ch.chunk_inter = ci;
                ch.total_bytes = ComputeChunkLayout(H, ci, ch.gate_up, ch.down, bits, gs);
                ch.host_ptr = arena_cursor;
                arena_cursor += align_up(ch.total_bytes, kArenaAlign);

                // Pack gate[i0..i0+ci) then up[i0..i0+ci)
                const size_t gw_bytes = static_cast<size_t>(ci) * packed_h * sizeof(uint32_t);
                const size_t gs_bytes = static_cast<size_t>(ci) * ng_h * sizeof(bf16);
                std::memcpy(ch.host_ptr + ch.gate_up.w_off,
                            mgw.ptr + static_cast<size_t>(i0) * packed_h * sizeof(uint32_t), gw_bytes);
                std::memcpy(ch.host_ptr + ch.gate_up.w_off + gw_bytes,
                            muw.ptr + static_cast<size_t>(i0) * packed_h * sizeof(uint32_t), gw_bytes);
                std::memcpy(ch.host_ptr + ch.gate_up.s_off,
                            mgs.ptr + static_cast<size_t>(i0) * ng_h * sizeof(bf16), gs_bytes);
                std::memcpy(ch.host_ptr + ch.gate_up.s_off + gs_bytes,
                            mus.ptr + static_cast<size_t>(i0) * ng_h * sizeof(bf16), gs_bytes);
                std::memcpy(ch.host_ptr + ch.gate_up.b_off,
                            mgb.ptr + static_cast<size_t>(i0) * ng_h * sizeof(bf16), gs_bytes);
                std::memcpy(ch.host_ptr + ch.gate_up.b_off + gs_bytes,
                            mub.ptr + static_cast<size_t>(i0) * ng_h * sizeof(bf16), gs_bytes);

                // Pack down columns [i0..i0+ci)
                const size_t p_ci = static_cast<size_t>(ci) / 8;
                const size_t g_ci = static_cast<size_t>(ci) / gs;
                const uint32_t* dw_src = reinterpret_cast<const uint32_t*>(dw.ptr);
                uint32_t* dw_dst = reinterpret_cast<uint32_t*>(ch.host_ptr + ch.down.w_off);
                const bf16* ds_src = reinterpret_cast<const bf16*>(ds.ptr);
                bf16* ds_dst = reinterpret_cast<bf16*>(ch.host_ptr + ch.down.s_off);
                const bf16* db_src = reinterpret_cast<const bf16*>(db.ptr);
                bf16* db_dst = reinterpret_cast<bf16*>(ch.host_ptr + ch.down.b_off);
                for (int r = 0; r < H; ++r) {
                    std::memcpy(dw_dst + static_cast<size_t>(r) * p_ci,
                                dw_src + static_cast<size_t>(r) * packed_i + (i0 / 8),
                                p_ci * sizeof(uint32_t));
                    std::memcpy(ds_dst + static_cast<size_t>(r) * g_ci,
                                ds_src + static_cast<size_t>(r) * ng_i + (i0 / gs),
                                g_ci * sizeof(bf16));
                    std::memcpy(db_dst + static_cast<size_t>(r) * g_ci,
                                db_src + static_cast<size_t>(r) * ng_i + (i0 / gs),
                                g_ci * sizeof(bf16));
                }

                ch.cpu_desc.gu_weight = reinterpret_cast<const uint32_t*>(ch.host_ptr + ch.gate_up.w_off);
                ch.cpu_desc.gu_scales = reinterpret_cast<const bf16*>(ch.host_ptr + ch.gate_up.s_off);
                ch.cpu_desc.gu_biases = reinterpret_cast<const bf16*>(ch.host_ptr + ch.gate_up.b_off);
                ch.cpu_desc.down_weight = dw_dst;
                ch.cpu_desc.down_scales = ds_dst;
                ch.cpu_desc.down_biases = db_dst;
                ch.cpu_desc.chunk_inter = ci;
                ch.cpu_desc.hidden = H;

                host_offload_bytes_ += ch.total_bytes;
                lw.host_chunks.push_back(ch);
                i0 += ci;
            }
        }
    }

    // 5. Initialize lightweight GPU chunk staging + CPU AVX2 pool if any MLP neurons are on Host.
    if (max_chunk_bytes_ > 0) {
        num_chunk_staging_slots_ = want_chunk_slots;
        chunk_staging_dev_.resize(static_cast<size_t>(num_chunk_staging_slots_), nullptr);
        for (int s = 0; s < num_chunk_staging_slots_; ++s) {
            chunk_staging_dev_[static_cast<size_t>(s)] =
                static_cast<uint8_t*>(sycl::malloc_device(max_chunk_bytes_, ctx.queue()));
            if (!chunk_staging_dev_[static_cast<size_t>(s)]) {
                DestroyOffloadResources();
                return fail("MuseGlimmerBackend: failed to allocate GPU chunk staging buffer");
            }
            gpu_weight_bytes_ += max_chunk_bytes_;
        }
        copy_events_ = std::make_unique<aurex::EventPool>(
            ctx.aurex(), static_cast<uint32_t>(num_chunk_staging_slots_),
            /*host_visible=*/true, /*kernel_timestamp=*/false);

        const int default_threads = std::min(16, std::max(1, ops::cpu::PhysicalCoreCount()));
        const int req_threads = aila::config::ResolveCpuThreads(default_threads, "AILA_MG_CPU_THREADS");
        cpu_threads_active_ = std::clamp(req_threads, 1, std::max(1, ops::cpu::PhysicalCoreCount()));
        cpu_exact_f32_ = aila::env::read_flag("AILA_MG_CPU_EXACT_F32", false);
        int max_layer_host_inter = 0;
        for (const auto& lw : layers_) {
            max_layer_host_inter = std::max(max_layer_host_inter, lw.host_inter);
        }
        cpu_pool_ = std::make_unique<ops::cpu::CpuTilePool>(cpu_threads_active_, 3);
        cpu_scratch_.Ensure(16, H, std::max(max_chunk_inter_, max_layer_host_inter));

        cpu_x_h_ = sycl::malloc_host<bf16>(static_cast<size_t>(16) * H, ctx.queue());
        cpu_out_h_[0] = sycl::malloc_host<bf16>(static_cast<size_t>(16) * H, ctx.queue());
        cpu_out_h_[1] = sycl::malloc_host<bf16>(static_cast<size_t>(16) * H, ctx.queue());
        if (!cpu_x_h_ || !cpu_out_h_[0] || !cpu_out_h_[1]) {
            DestroyOffloadResources();
            return fail("MuseGlimmerBackend: failed to allocate pinned CPU MLP buffers");
        }
        EnsurePartialMlpOutBuffer(ctx, 16);
    }

    // All required tensors are now in GPU memory or independent host buffers.
    weights.release_unused_shards({});

    d_start_pos_dev_ = sycl::malloc_device<int32_t>(1, ctx.queue());
    h_start_pos_ = sycl::malloc_host<int32_t>(1, ctx.queue());
    if (!d_start_pos_dev_ || !h_start_pos_) {
        DestroyOffloadResources();
        return fail("MuseGlimmerBackend: failed to allocate L0 start_pos control scalars");
    }
    *h_start_pos_ = 0;
    last_forward_was_eager_ = false;
    scratch_gen_ = 1;

    {
        aila::memory::BatchSlotManager::Config slot_cfg{};
        slot_cfg.max_batch_size = static_cast<int>(aila::memory::kMaxBatchDecodeRows);
        slot_cfg.max_slots = 256;
        slot_cfg.vocab_size = cfg_.vocab_size;
        std::vector<aila::memory::KvLayerSpec> specs;
        specs.reserve(static_cast<size_t>(L));
        for (int l = 0; l < L; ++l) {
            aila::memory::KvLayerSpec ls{};
            const bool sliding = cfg_.is_sliding_layer(l) && cfg_.sliding_window > 0;
            ls.kind = sliding ? aila::memory::KvLayerKind::SlidingWindow
                              : aila::memory::KvLayerKind::FullAttention;
            ls.kv_cap = kv_cap_for_layer(cfg_, max_seq_len, l);
            ls.sliding_window = sliding ? cfg_.sliding_window : 0;
            specs.push_back(ls);
        }
        slot_cfg.layout = aila::memory::KvSlotLayout(std::move(specs));
        slot_manager_ = std::make_shared<aila::memory::BatchSlotManager>(std::move(slot_cfg));
    }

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
    const double mlp_gpu_equiv = static_cast<double>(static_cast<int64_t>(L) * I - total_host_neurons) / I;

    AILA_LOG_INFO("[MuseGlimmer] Loaded MLX4 model: layers=%d gpu_attn=%d/%d (full_gpu=%d, split=%d, host_mlp=%d, mlp_gpu_equiv=%.2f) chunk_slots=%d(%.1fMB) host_mlp=%.1fMB large_pages=%d cpu_threads=%d exact_f32=%d gpu_w=%.1fMB kv_cap=%d kv_mb=%.1fMB dxgi_free=%.1fMB",
                  L, L, L, num_full_gpu_layers_, num_split_layers_, num_host_mlp_layers_,
                  mlp_gpu_equiv,
                  num_chunk_staging_slots_, max_chunk_bytes_ / (1024.0 * 1024.0),
                  host_offload_bytes_ / (1024.0 * 1024.0),
                  host_using_large_pages_ ? 1 : 0, cpu_threads_active_, cpu_exact_f32_ ? 1 : 0,
                  gpu_weight_bytes_ / (1024.0 * 1024.0),
                  max_seq_len_,
                  default_session_->CacheBytes() / (1024.0 * 1024.0),
                  post_free_mb);
    return true;
}

std::unique_ptr<MuseGlimmerBackend::Session> MuseGlimmerBackend::CreateSession(Context& ctx) {
    if (!session_owner_ || !slot_manager_) {
        throw std::logic_error("MuseGlimmerBackend::CreateSession: model is not loaded");
    }
    if (&ctx != offload_ctx_) {
        throw std::invalid_argument("MuseGlimmerBackend::CreateSession: context does not match loaded model");
    }
    auto session = std::unique_ptr<Session>(new Session(ctx, cfg_, max_seq_len_, session_owner_));
    aila::memory::KvSlotBinding binding{};
    binding.backend_tag = static_cast<uint64_t>(max_seq_len_);
    if (!session->layers_.empty()) {
        binding.device_ptrs[0] = session->layers_[0].k.data();
        binding.device_ptrs[1] = session->layers_[0].v.data();
    }
    session->slot_handle_ = slot_manager_->AcquireSlot(max_seq_len_, binding);
    session->slot_manager_ = slot_manager_;
    session->session_id_ = session->slot_handle_.session_id;
    return session;
}

void MuseGlimmerBackend::ValidateSession(const Session& session) const {
    if (!session_owner_ || !slot_manager_) {
        throw std::logic_error("MuseGlimmerBackend: model is not loaded");
    }
    if (session.owner_ != session_owner_ || session.context_ != offload_ctx_ ||
        !slot_manager_->IsValid(session.slot_handle_)) {
        throw std::invalid_argument("MuseGlimmerBackend: session does not belong to this loaded model");
    }
}

void MuseGlimmerBackend::OnSessionDestroy(uint64_t sessionId) noexcept {
    if (sessionId == 0 || l0_plans_.empty()) return;
    bool any = false;
    for (const auto& plan : l0_plans_) {
        if (plan && plan->key.session_id == sessionId) {
            any = true;
            break;
        }
    }
    if (!any) return;
    if (offload_ctx_) {
        try { offload_ctx_->aurex().sync_all(); } catch (...) {}
        try { offload_ctx_->synchronize(); } catch (...) {}
    }
    for (auto it = l0_plans_.begin(); it != l0_plans_.end(); ) {
        if (*it && (*it)->key.session_id == sessionId) {
            for (ze_command_list_handle_t cl : (*it)->segments) {
                if (cl) {
                    (void)zeCommandListDestroy(cl);
                }
            }
            (*it)->segments.clear();
            (*it)->events.reset();
            it = l0_plans_.erase(it);
        } else {
            ++it;
        }
    }
}

MuseGlimmerBackend::Session& MuseGlimmerBackend::DefaultSession(Context& ctx) {
    if (!default_session_) default_session_ = CreateSession(ctx);
    return *default_session_;
}

void MuseGlimmerBackend::reset() {
    if (default_session_) Reset(*default_session_);
}

void MuseGlimmerBackend::Reset(Session& session) {
    ValidateSession(session);
    for (int i = 0; i < 2; ++i) {
        if (cpu_out_h2d_pending_[i]) {
            try { cpu_out_h2d_ev_[i].wait(); } catch (...) {}
            cpu_out_h2d_pending_[i] = false;
        }
    }
    if (offload_ctx_) {
        offload_ctx_->aurex().sync_all();
    }
    if (session.context_) session.context_->synchronize();
    last_forward_was_eager_ = false;
    session.current_len_ = 0;
    slot_manager_->ResetSlot(session.slot_handle_);
}

bool MuseGlimmerBackend::truncate_kv_cache(int new_len) {
    if (!default_session_) return true;
    return Truncate(*default_session_, new_len) == new_len;
}

int MuseGlimmerBackend::Truncate(Session& session, int new_length) {
    ValidateSession(session);
    if (new_length < 0) new_length = 0;
    if (new_length > session.current_len_) return session.current_len_;
    if (session.current_len_ - new_length > 32 && new_length > 0 && cfg_.sliding_window > 0) {
        session.current_len_ = 0;
        slot_manager_->ResetSlot(session.slot_handle_);
        return 0;
    }
    session.current_len_ = new_length;
    slot_manager_->TruncateSlot(session.slot_handle_, new_length);
    return new_length;
}

void MuseGlimmerBackend::EnsureRuntimeBuffers(Context& ctx, int count) {
    if (count > buf_cap_) {
        ++scratch_gen_;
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
    if (host_offload_bytes_ > 0 && count > partial_out_cap_) {
        EnsurePartialMlpOutBuffer(ctx, count);
    }
    if (!sdpa_splitk_scratch_.valid() && cfg_.head_dim == 128 &&
        ((cfg_.num_attention_heads / cfg_.num_key_value_heads) % 4) == 0) {
        const int hq = cfg_.num_attention_heads;
        const size_t max_bytes = std::max({
            aurex::detail::sdpa_gqa_splitk_scratch_bytes(hq, 1, 64),
            aurex::detail::sdpa_gqa_splitk_scratch_bytes(hq, 4, 32),
            aurex::detail::sdpa_gqa_splitk_scratch_bytes(hq, 16, 16)
        });
        sdpa_splitk_scratch_ = Tensor::allocate(
            ctx, {static_cast<int64_t>(max_bytes)}, aila::DType::u8);
        ++scratch_gen_;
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

void MuseGlimmerBackend::EnsurePartialMlpOutBuffer(Context& ctx, int count) {
    if (count <= partial_out_cap_) return;
    ++scratch_gen_;
    partial_out_cap_ = std::max(count, std::max(partial_out_cap_ * 2, 16));
    partial_mlp_out_ = Tensor::allocate(ctx, {partial_out_cap_, cfg_.hidden_size}, aila::DType::bf16);
}

void MuseGlimmerBackend::EnsureEmbedHostScratch(Context& ctx, int count) {
    if (count <= host_embed_cap_) return;
    ++scratch_gen_;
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

void MuseGlimmerBackend::RunHostChunksOnGpu(Context& ctx,
                                            const LayerWeights& lw,
                                            int count,
                                            bool accumulate_into_proj_out,
                                            double& copy_wait_ms,
                                            double& slot_wait_ms) {
    const int n_chunks = static_cast<int>(lw.host_chunks.size());
    if (n_chunks == 0) return;
    const int H = cfg_.hidden_size;
    EnsurePartialMlpOutBuffer(ctx, count);
    if (count > 16) EnsureUnfusedMlpBuffers(ctx, count);

    using Clock = std::chrono::steady_clock;
    auto ms_since = [](Clock::time_point a, Clock::time_point b) -> double {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };
    static const bool s_mg_prof = aila::env::read_flag("AILA_MG_PROFILE", false);

    auto& actx = ctx.aurex();
    const bool double_buf = (num_chunk_staging_slots_ >= 2 && n_chunks >= 2 && copy_events_);
    sycl::event slot_done[2]{};
    bool slot_pending[2]{false, false};

    if (copy_events_) {
        copy_events_->reset(0);
        actx.copy_async(chunk_staging_dev_[0], lw.host_chunks[0].host_ptr,
                        lw.host_chunks[0].total_bytes, copy_events_->event(0));
        if (double_buf) {
            copy_events_->reset(1);
            actx.copy_async(chunk_staging_dev_[1], lw.host_chunks[1].host_ptr,
                            lw.host_chunks[1].total_bytes, copy_events_->event(1));
        }
    }

    for (int c = 0; c < n_chunks; ++c) {
        const auto& ch = lw.host_chunks[static_cast<size_t>(c)];
        const int cur_slot = double_buf ? (c & 1) : 0;
        const uint8_t* slab_dev = chunk_staging_dev_[static_cast<size_t>(cur_slot)];

        if (copy_events_) {
            if (double_buf && c >= 1 && c + 1 < n_chunks) {
                const int prev_slot = cur_slot ^ 1;
                if (slot_pending[prev_slot]) {
                    const auto ts0 = s_mg_prof ? Clock::now() : Clock::time_point{};
                    slot_done[prev_slot].wait();
                    if (s_mg_prof) slot_wait_ms += ms_since(ts0, Clock::now());
                    slot_pending[prev_slot] = false;
                }
                const auto& next_ch = lw.host_chunks[static_cast<size_t>(c + 1)];
                copy_events_->reset(static_cast<uint32_t>(prev_slot));
                actx.copy_async(chunk_staging_dev_[static_cast<size_t>(prev_slot)],
                                next_ch.host_ptr, next_ch.total_bytes,
                                copy_events_->event(static_cast<uint32_t>(prev_slot)));
            }
            const auto tc0 = s_mg_prof ? Clock::now() : Clock::time_point{};
            if (zeEventHostSynchronize(copy_events_->event(static_cast<uint32_t>(cur_slot)), UINT64_MAX) != ZE_RESULT_SUCCESS) {
                throw std::runtime_error("MuseGlimmerBackend: zeEventHostSynchronize failed waiting for chunk H2D");
            }
            if (s_mg_prof) copy_wait_ms += ms_since(tc0, Clock::now());
        } else {
            ctx.memcpy_h2d(chunk_staging_dev_[0], ch.host_ptr, ch.total_bytes);
        }

        const bool first_write = (!accumulate_into_proj_out && c == 0);
        bf16* down_dst = first_write ? proj_out_.data_as<bf16>() : partial_mlp_out_.data_as<bf16>();

        bool did_fused = RunMlxGateUpSwigluView(
            ctx, slab_dev, ch.gate_up,
            normed_.data_as<bf16>(), mlp_act_.data_as<bf16>(), ch.chunk_inter, count);
        if (!did_fused) {
            RunMlxView(ctx, slab_dev, ch.gate_up,
                       normed_.data_as<bf16>(), mlp_hidden_.data_as<bf16>(), count);
            ops::split_gate_up(ctx, mlp_hidden_, mlp_gate_, mlp_up_, count, ch.chunk_inter);
            ops::swiglu(ctx, mlp_gate_, mlp_up_, mlp_act_, count * ch.chunk_inter);
        }
        RunMlxView(ctx, slab_dev, ch.down, mlp_act_.data_as<bf16>(), down_dst, count);
        if (!first_write) {
            ops::residual_add(ctx, proj_out_, partial_mlp_out_, count * H);
        }

        if (copy_events_) {
            slot_done[cur_slot] = ctx.queue().ext_oneapi_submit_barrier();
            slot_pending[cur_slot] = true;
            if (!double_buf && c + 1 < n_chunks) {
                const auto ts0 = s_mg_prof ? Clock::now() : Clock::time_point{};
                slot_done[0].wait();
                if (s_mg_prof) slot_wait_ms += ms_since(ts0, Clock::now());
                slot_pending[0] = false;
                const auto& next_ch = lw.host_chunks[static_cast<size_t>(c + 1)];
                copy_events_->reset(0);
                actx.copy_async(chunk_staging_dev_[0], next_ch.host_ptr,
                                next_ch.total_bytes, copy_events_->event(0));
            }
        }
    }
    for (int s = 0; s < 2; ++s) {
        if (slot_pending[s]) {
            slot_done[s].wait();
            slot_pending[s] = false;
        }
    }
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

bool MuseGlimmerBackend::apply_lora(Context& ctx,
                                    const aila::lora::LoraAdapter& adapter,
                                    std::string* error_message) {
    if (layers_.empty()) {
        if (error_message) {
            *error_message = "MuseGlimmerBackend: model must be loaded before applying LoRA";
        }
        return false;
    }

    const int q_dim = cfg_.num_attention_heads * cfg_.head_dim;
    const int kv_dim = cfg_.num_key_value_heads * cfg_.head_dim;
    aila::lora::LoraTargetRegistry reg;
    const int num_layers = static_cast<int>(layers_.size());
    for (int i = 0; i < num_layers; ++i) {
        auto& lw = layers_[static_cast<size_t>(i)];
        reg.AddFused(i, &lw.qkvg_proj, {
            {"self_attn.q_proj", q_dim},
            {"self_attn.gate_proj", q_dim},
            {"self_attn.k_proj", kv_dim},
            {"self_attn.v_proj", kv_dim},
        });
        reg.AddSingle(i, "self_attn.o_proj", &lw.o_proj);
        if (lw.host_inter == 0 && lw.gate_up_proj.valid() && lw.down_proj.valid()) {
            reg.AddFused(i, &lw.gate_up_proj, {
                {"mlp.gate_proj", lw.gpu_inter},
                {"mlp.up_proj", lw.gpu_inter},
            });
            reg.AddSingle(i, "mlp.down_proj", &lw.down_proj);
        } else {
            const std::string reason = "split GPU/CPU MLP layer does not support runtime LoRA";
            reg.RejectSlice(i, "mlp.gate_proj", reason);
            reg.RejectSlice(i, "mlp.up_proj", reason);
            reg.RejectSlice(i, "mlp.down_proj", reason);
        }
    }

    aila::lora::LoraApplyOptions opts;
    opts.require_at_least_one = true;
    opts.log_tag = "MuseGlimmer";
    aila::lora::LoraApplyResult res;
    if (!aila::lora::LoraApplier::Apply(ctx, adapter, reg, opts, &res, error_message)) {
        return false;
    }

    has_any_lora_ = (res.applied_pairs > 0);
    DestroyL0Plans();
    if (error_message) *error_message = "";
    return true;
}

bool MuseGlimmerBackend::CanUseL0Segmented(int count) const noexcept {
    if (!l0_graph_enabled_ || has_any_lora_ || count < 1 || count > 16 || cfg_.head_dim != 128) return false;
    if ((cfg_.hidden_size % 256) != 0 || (cfg_.hidden_size & 7) != 0) return false;
    if (!d_start_pos_dev_ || !h_start_pos_) return false;
    for (const auto& lw : layers_) {
        if (lw.gpu_inter > 0 && (lw.gpu_inter % 256) != 0) return false;
        if (lw.host_inter > 0 && (!cpu_x_h_ || !cpu_out_h_[0] || !cpu_out_h_[1] || !cpu_pool_)) {
            return false;
        }
    }
    return true;
}

MuseGlimmerBackend::L0SegmentedPlan* MuseGlimmerBackend::GetOrBuildL0Plan(
    Context& ctx,
    Session& session,
    int count,
    bool need_logits,
    bool decode_verification,
    const std::vector<int>* cap_layers,
    bf16* cap_buf) {
    const bool has_capture = (cap_layers != nullptr && !cap_layers->empty() && cap_buf != nullptr);
    L0PlanKey key{};
    key.session_id = session.session_id_;
    key.buffer_gen = session.buffer_gen_;
    key.scratch_gen = scratch_gen_;
    key.count = count;
    key.need_logits = need_logits;
    key.decode_verification = decode_verification;
    key.has_capture = has_capture;
    key.aux_ptr = has_capture ? static_cast<const void*>(cap_buf) : nullptr;

    for (auto& p : l0_plans_) {
        if (p && p->key == key) {
            p->last_use = ++l0_use_clock_;
            return p.get();
        }
    }

    // Evict LRU plan if cache is full (sync first so no live CL is destroyed).
    if (l0_plans_.size() >= kMaxL0Plans) {
        size_t victim = 0;
        for (size_t i = 1; i < l0_plans_.size(); ++i) {
            if (l0_plans_[i]->last_use < l0_plans_[victim]->last_use) victim = i;
        }
        ctx.aurex().sync_all();
        auto& vp = l0_plans_[victim];
        for (ze_command_list_handle_t cl : vp->segments) {
            if (cl) (void)zeCommandListDestroy(cl);
        }
        vp->segments.clear();
        vp->events.reset();
        l0_plans_.erase(l0_plans_.begin() + static_cast<std::ptrdiff_t>(victim));
    }

    int num_splits = 0;
    for (const auto& lw : layers_) {
        if (lw.host_inter > 0) ++num_splits;
    }

    auto plan = std::make_unique<L0SegmentedPlan>();
    plan->key = key;
    plan->last_use = ++l0_use_clock_;
    plan->num_splits = num_splits;

    struct PlanCleanupGuard {
        L0SegmentedPlan* p = nullptr;
        bool committed = false;
        ~PlanCleanupGuard() {
            if (!committed && p) {
                for (ze_command_list_handle_t cl : p->segments) {
                    if (cl) (void)zeCommandListDestroy(cl);
                }
                p->segments.clear();
                p->events.reset();
            }
        }
    } guard{plan.get(), false};

    auto& actx = ctx.aurex();
    plan->events = std::make_unique<aurex::EventPool>(
        actx, static_cast<uint32_t>(num_splits + 1),
        /*host_visible=*/true, /*kernel_timestamp=*/false);
    plan->segments.resize(static_cast<size_t>(num_splits + 1), nullptr);

    ze_command_list_desc_t cld{ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC, nullptr, actx.compute_ordinal(), 0};
    for (int s = 0; s <= num_splits; ++s) {
        mg_ze_check(zeCommandListCreate(actx.ze_context(), actx.ze_device(), &cld,
                                        &plan->segments[static_cast<size_t>(s)]),
                    "zeCommandListCreate");
    }

    const int H = cfg_.hidden_size;
    const int L = cfg_.num_hidden_layers;
    const size_t act_bytes = static_cast<size_t>(count) * static_cast<size_t>(H) * sizeof(bf16);

    auto make_2d = [](const void* ptr, int r, int c, aurex::DType dt) {
        return aurex::TensorView::make_2d(const_cast<void*>(ptr), r, c, dt);
    };
    auto make_1d = [](const void* ptr, int n, aurex::DType dt) {
        return aurex::TensorView::make_1d(const_cast<void*>(ptr), n, dt);
    };
    auto barrier = [](ze_command_list_handle_t cl) {
        mg_ze_check(zeCommandListAppendBarrier(cl, nullptr, 0, nullptr), "zeCommandListAppendBarrier");
    };
    auto append_mlx_linear = [&](ze_command_list_handle_t cl,
                                 const MlxAffineLinear& m,
                                 const bf16* in_ptr, bf16* out_ptr, int rows) {
        const int out_dim = m.out_features();
        const int in_dim = m.in_features();
        const int bits = m.bits();
        const int gs = m.group_size();
        const aurex::DType sc_dt = (m.scales_tensor()->dtype() == aila::DType::bf16)
            ? aurex::DType::BF16 : aurex::DType::F32;
        const int packed_cols = static_cast<int>((static_cast<int64_t>(in_dim) * bits) / 32);
        const auto w_v = make_2d(m.packed_weight_tensor()->data(), out_dim, packed_cols, aurex::DType::U32);
        const auto s_v = make_2d(m.scales_tensor()->data(), out_dim, in_dim / gs, sc_dt);
        const auto b_v = make_2d(m.biases_tensor()->data(), out_dim, in_dim / gs, sc_dt);
        const bool gs_ok = (gs == 64) || (bits == 4 && gs == 256);
        const bool single_pass_row = (rows >= 1 && rows <= 4) || rows == 7 || rows == 8;
        if (single_pass_row && (in_dim % 256 == 0) && gs_ok) {
            const auto x_v = (rows == 1) ? make_1d(in_ptr, in_dim, aurex::DType::BF16)
                                         : make_2d(in_ptr, rows, in_dim, aurex::DType::BF16);
            const auto y_v = (rows == 1) ? make_1d(out_ptr, out_dim, aurex::DType::BF16)
                                         : make_2d(out_ptr, rows, out_dim, aurex::DType::BF16);
            aurex::detail::append_gemv_mlx_affine_bf16_l0(actx, cl, w_v, s_v, b_v, x_v, y_v, bits, gs);
        } else if (rows >= 5 && gs_ok && (in_dim % 64 == 0)) {
            const auto x_v = make_2d(in_ptr, rows, in_dim, aurex::DType::BF16);
            const auto y_v = make_2d(out_ptr, rows, out_dim, aurex::DType::BF16);
            aurex::detail::append_gemm_mlx_affine_bf16_l0(actx, cl, x_v, w_v, s_v, b_v, y_v, bits, gs);
        } else {
            for (int off = 0; off < rows; off += 4) {
                const int ch = std::min(4, rows - off);
                const auto x_v = (ch == 1)
                    ? make_1d(in_ptr + static_cast<size_t>(off) * in_dim, in_dim, aurex::DType::BF16)
                    : make_2d(in_ptr + static_cast<size_t>(off) * in_dim, ch, in_dim, aurex::DType::BF16);
                const auto y_v = (ch == 1)
                    ? make_1d(out_ptr + static_cast<size_t>(off) * out_dim, out_dim, aurex::DType::BF16)
                    : make_2d(out_ptr + static_cast<size_t>(off) * out_dim, ch, out_dim, aurex::DType::BF16);
                aurex::detail::append_gemv_mlx_affine_bf16_l0(actx, cl, w_v, s_v, b_v, x_v, y_v, bits, gs);
            }
        }
    };
    auto append_mlx_gu_swiglu = [&](ze_command_list_handle_t cl,
                                    const MlxAffineLinear& m,
                                    const bf16* in_ptr, bf16* out_ptr, int ff_dim, int rows) {
        const int in_dim = m.in_features();
        const int bits = m.bits();
        const int gs = m.group_size();
        const aurex::DType sc_dt = (m.scales_tensor()->dtype() == aila::DType::bf16)
            ? aurex::DType::BF16 : aurex::DType::F32;
        const int packed_cols = static_cast<int>((static_cast<int64_t>(in_dim) * bits) / 32);
        const auto w_v = make_2d(m.packed_weight_tensor()->data(), 2 * ff_dim, packed_cols, aurex::DType::U32);
        const auto s_v = make_2d(m.scales_tensor()->data(), 2 * ff_dim, in_dim / gs, sc_dt);
        const auto b_v = make_2d(m.biases_tensor()->data(), 2 * ff_dim, in_dim / gs, sc_dt);
        const bool gs_ok = (gs == 64) || (bits == 4 && gs == 256);
        const bool single_pass_row = (rows >= 1 && rows <= 4) || rows == 7 || rows == 8;
        if (single_pass_row && (in_dim % 256 == 0) && gs_ok) {
            const auto x_v = make_2d(in_ptr, rows, in_dim, aurex::DType::BF16);
            const auto y_v = make_2d(out_ptr, rows, ff_dim, aurex::DType::BF16);
            aurex::detail::append_gemv_mlx_affine_gate_up_swiglu_bf16_l0(
                actx, cl, w_v, s_v, b_v, x_v, y_v, bits, gs);
        } else if (rows >= 5 && rows <= 16 && gs_ok && (in_dim % 64 == 0) && (ff_dim % 64 == 0)) {
            const auto x_v = make_2d(in_ptr, rows, in_dim, aurex::DType::BF16);
            const auto y_v = make_2d(out_ptr, rows, ff_dim, aurex::DType::BF16);
            aurex::detail::append_gemm_mlx_affine_gate_up_swiglu_bf16_l0(
                actx, cl, x_v, w_v, s_v, b_v, y_v, bits, gs);
        } else {
            for (int off = 0; off < rows; off += 4) {
                const int ch = std::min(4, rows - off);
                const auto x_v = make_2d(in_ptr + static_cast<size_t>(off) * in_dim, ch, in_dim, aurex::DType::BF16);
                const auto y_v = make_2d(out_ptr + static_cast<size_t>(off) * ff_dim, ch, ff_dim, aurex::DType::BF16);
                aurex::detail::append_gemv_mlx_affine_gate_up_swiglu_bf16_l0(
                    actx, cl, w_v, s_v, b_v, x_v, y_v, bits, gs);
            }
        }
    };

    const auto hidden_v = make_2d(hidden_.data(), count, H, aurex::DType::BF16);
    const auto normed_v = make_2d(normed_.data(), count, H, aurex::DType::BF16);
    const auto proj_v = make_2d(proj_out_.data(), count, H, aurex::DType::BF16);
    const auto partial_v = make_2d(partial_mlp_out_.valid() ? partial_mlp_out_.data() : proj_out_.data(),
                                   count, H, aurex::DType::BF16);
    const auto final_w_v = make_1d(final_norm_w_.data(), H, aurex::DType::BF16);

    int seg_idx = 0;
    int split_k = 0;
    ze_command_list_handle_t cur_cl = plan->segments[0];

    // Segment 0 prologue: copy start_pos (4B) + raw host embeddings -> unweighted embed RMSNorm
    mg_ze_check(zeCommandListAppendMemoryCopy(cur_cl, d_start_pos_dev_, h_start_pos_, sizeof(int32_t),
                                              nullptr, 0, nullptr), "copy start_pos");
    mg_ze_check(zeCommandListAppendMemoryCopy(cur_cl, hidden_.data(), host_embed_scratch_, act_bytes,
                                              nullptr, 0, nullptr), "copy embeds");
    barrier(cur_cl);
    aurex::detail::append_rms_norm_unit_offset_bf16_l0(
        actx, cur_cl, hidden_v, nullptr, hidden_v, cfg_.rms_norm_eps, /*unit_offset=*/false);
    barrier(cur_cl);

    size_t next_cap_idx = 0;
    if (has_capture && next_cap_idx < cap_layers->size() && (*cap_layers)[next_cap_idx] == 0) {
        ops::append_muse_glimmer_tap_capture_l0(
            actx, cur_cl, hidden_.data_as<bf16>(), cap_buf,
            count, H, static_cast<int>(cap_layers->size()), static_cast<int>(next_cap_idx));
        barrier(cur_cl);
        ++next_cap_idx;
    }
    const auto ln0_w_v = make_1d(layers_[0].input_ln_w.data(), H, aurex::DType::BF16);
    aurex::detail::append_rms_norm_unit_offset_bf16_l0(
        actx, cur_cl, hidden_v, &ln0_w_v, normed_v, cfg_.rms_norm_eps, /*unit_offset=*/true);
    barrier(cur_cl);

    const bool fuse_final_norm = need_logits && (decode_verification || count == 1);

    auto append_post_ffn_3in1 = [&](ze_command_list_handle_t cl, int l, const LayerWeights& lw) {
        const auto post_ffn_w_v = make_1d(lw.post_ffn_ln_w.data(), H, aurex::DType::BF16);
        if (l + 1 < L) {
            const auto next_in_w_v = make_1d(layers_[static_cast<size_t>(l + 1)].input_ln_w.data(),
                                             H, aurex::DType::BF16);
            aurex::detail::append_post_norm_add_pre_norm_unit_offset_bf16_l0(
                actx, cl, proj_v, &post_ffn_w_v, hidden_v, &next_in_w_v, &normed_v,
                cfg_.post_norm_eps, cfg_.rms_norm_eps, true, true);
            barrier(cl);
        } else if (fuse_final_norm) {
            aurex::detail::append_post_norm_add_pre_norm_unit_offset_bf16_l0(
                actx, cl, proj_v, &post_ffn_w_v, hidden_v, &final_w_v, &normed_v,
                cfg_.post_norm_eps, cfg_.rms_norm_eps, true, false);
            barrier(cl);
        } else {
            aurex::detail::append_post_norm_add_pre_norm_unit_offset_bf16_l0(
                actx, cl, proj_v, &post_ffn_w_v, hidden_v, nullptr, nullptr,
                cfg_.post_norm_eps, cfg_.rms_norm_eps, true, false);
            barrier(cl);
            if (need_logits) {
                // !decode_verification && count > 1: norm only the last row into normed_[0].
                const auto last_h_v = make_2d(
                    hidden_.data_as<bf16>() + static_cast<size_t>(count - 1) * H,
                    1, H, aurex::DType::BF16);
                const auto normed1_v = make_2d(normed_.data_as<bf16>(), 1, H, aurex::DType::BF16);
                aurex::detail::append_rms_norm_unit_offset_bf16_l0(
                    actx, cl, last_h_v, &final_w_v, normed1_v, cfg_.rms_norm_eps, /*unit_offset=*/false);
                barrier(cl);
            }
        }
    };

    for (int l = 0; l < L; ++l) {
        if (l > 0 && has_capture && next_cap_idx < cap_layers->size() &&
            (*cap_layers)[next_cap_idx] == l) {
            ops::append_muse_glimmer_tap_capture_l0(
                actx, cur_cl, hidden_.data_as<bf16>(), cap_buf,
                count, H, static_cast<int>(cap_layers->size()), static_cast<int>(next_cap_idx));
            barrier(cur_cl);
            ++next_cap_idx;
        }

        const auto& lw = layers_[static_cast<size_t>(l)];
        auto& lkv = session.layers_[static_cast<size_t>(l)];

        // Attention block (100% GPU)
        append_mlx_linear(cur_cl, lw.qkvg_proj, normed_.data_as<bf16>(), qkvg_.data_as<bf16>(), count);
        barrier(cur_cl);
        ops::append_muse_glimmer_qk_norm_rope_kv_write_ctrl_l0(
            actx, cur_cl,
            qkvg_.data_as<bf16>(), q_buf_.data_as<bf16>(), gate_buf_.data_as<bf16>(),
            lkv.k.data_as<bf16>(), lkv.v.data_as<bf16>(),
            lw.inv_freq_dev.valid() ? lw.inv_freq_dev.data_as<float>() : nullptr,
            d_start_pos_dev_, count, lkv.kv_cap,
            cfg_.num_attention_heads, cfg_.num_key_value_heads, cfg_.head_dim,
            cfg_.rms_norm_eps, cfg_.qk_scale_factor, lkv.is_sliding ? 1 : 0);
        barrier(cur_cl);
        ops::append_muse_glimmer_attention_ctrl_l0(
            actx, cur_cl,
            q_buf_.data_as<bf16>(), gate_buf_.data_as<bf16>(),
            lkv.k.data_as<bf16>(), lkv.v.data_as<bf16>(), attn_out_.data_as<bf16>(),
            d_start_pos_dev_, count, lkv.kv_cap,
            cfg_.num_attention_heads, cfg_.num_key_value_heads, cfg_.head_dim,
            lkv.is_sliding ? cfg_.sliding_window : 0,
            sdpa_splitk_scratch_.valid() ? sdpa_splitk_scratch_.data() : nullptr);
        barrier(cur_cl);
        append_mlx_linear(cur_cl, lw.o_proj, attn_out_.data_as<bf16>(), proj_out_.data_as<bf16>(), count);
        barrier(cur_cl);
        const auto post_attn_w_v = make_1d(lw.post_attn_ln_w.data(), H, aurex::DType::BF16);
        const auto pre_ffn_w_v = make_1d(lw.pre_ffn_ln_w.data(), H, aurex::DType::BF16);
        aurex::detail::append_post_norm_add_pre_norm_unit_offset_bf16_l0(
            actx, cur_cl, proj_v, &post_attn_w_v, hidden_v, &pre_ffn_w_v, &normed_v,
            cfg_.post_norm_eps, cfg_.rms_norm_eps, true, true);
        barrier(cur_cl);

        if (lw.host_inter == 0) {
            append_mlx_gu_swiglu(cur_cl, lw.gate_up_proj, normed_.data_as<bf16>(),
                                 mlp_act_.data_as<bf16>(), lw.gpu_inter, count);
            barrier(cur_cl);
            append_mlx_linear(cur_cl, lw.down_proj, mlp_act_.data_as<bf16>(),
                              proj_out_.data_as<bf16>(), count);
            barrier(cur_cl);
            append_post_ffn_3in1(cur_cl, l, lw);
        } else {
            // Split/Host layer: emit D2H copy signaling events[split_k], then run GPU MLP slice
            // WITHOUT waiting for D2H so CPU and GPU execute concurrently!
            mg_ze_check(zeCommandListAppendMemoryCopy(
                            cur_cl, cpu_x_h_, normed_.data(), act_bytes,
                            plan->events->event(static_cast<uint32_t>(split_k)), 0, nullptr),
                        "split D2H copy");
            if (lw.gpu_inter > 0) {
                append_mlx_gu_swiglu(cur_cl, lw.gate_up_proj, normed_.data_as<bf16>(),
                                     mlp_act_.data_as<bf16>(), lw.gpu_inter, count);
                barrier(cur_cl);
                append_mlx_linear(cur_cl, lw.down_proj, mlp_act_.data_as<bf16>(),
                                  proj_out_.data_as<bf16>(), count);
                barrier(cur_cl);
            }
            mg_ze_check(zeCommandListClose(cur_cl), "zeCommandListClose(split)");

            // Advance to next segment: wait-implicit H2D of CPU partial output + add + 3-in-1.
            ++seg_idx;
            cur_cl = plan->segments[static_cast<size_t>(seg_idx)];
            const int buf_idx = split_k & 1;
            if (lw.gpu_inter == 0) {
                mg_ze_check(zeCommandListAppendMemoryCopy(
                                cur_cl, proj_out_.data(), cpu_out_h_[buf_idx], act_bytes,
                                nullptr, 0, nullptr),
                            "split H2D copy(full host)");
                barrier(cur_cl);
            } else {
                mg_ze_check(zeCommandListAppendMemoryCopy(
                                cur_cl, partial_mlp_out_.data(), cpu_out_h_[buf_idx], act_bytes,
                                nullptr, 0, nullptr),
                            "split H2D copy(partial)");
                barrier(cur_cl);
                aurex::detail::append_residual_add_bf16_l0(
                    actx, cur_cl, proj_v, partial_v, proj_v);
                barrier(cur_cl);
            }
            append_post_ffn_3in1(cur_cl, l, lw);
            ++split_k;
        }
    }

    if (need_logits) {
        const int logit_rows = decode_verification ? count : 1;
        bf16* dst_logits = (logit_rows == 1) ? logits_single_.data_as<bf16>() : logits_.data_as<bf16>();
        append_mlx_linear(cur_cl, lm_head_mlx_, normed_.data_as<bf16>(), dst_logits, logit_rows);
        barrier(cur_cl);
        ops::append_muse_glimmer_scale_softcap_bf16_l0(
            actx, cur_cl, dst_logits,
            cfg_.output_multiplier, cfg_.final_logit_softcapping, logit_rows * cfg_.vocab_size);
        barrier(cur_cl);
    }

    mg_ze_check(zeCommandListAppendSignalEvent(
                    cur_cl, plan->events->event(static_cast<uint32_t>(num_splits))),
                "signal final");
    mg_ze_check(zeCommandListClose(cur_cl), "zeCommandListClose(final)");

    guard.committed = true;
    auto* raw = plan.get();
    l0_plans_.push_back(std::move(plan));
    return raw;
}

bool MuseGlimmerBackend::TryForwardL0Segmented(Context& ctx,
                                               Session& session,
                                               const int* token_ids_device,
                                               int count,
                                               const ForwardOptions& options,
                                               Tensor*& out_logits) {
    if (!CanUseL0Segmented(count)) return false;

    static const bool s_mg_prof = aila::env::read_flag("AILA_MG_PROFILE", false);
    using Clock = std::chrono::steady_clock;
    auto ms_since = [](Clock::time_point a, Clock::time_point b) -> double {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };
    const auto tf0 = s_mg_prof ? Clock::now() : Clock::time_point{};

    EnsureRuntimeBuffers(ctx, count);
    EnsureEmbedHostScratch(ctx, count);
    const int logit_rows = options.decode_verification ? count : 1;
    if (options.need_logits && logit_rows > 1 && (!logits_.valid() || logits_.shape(0) < logit_rows)) {
        ++scratch_gen_;
        logits_ = Tensor::allocate(ctx, {std::max(logit_rows, 16), cfg_.vocab_size}, aila::DType::bf16);
    }

    const std::vector<int>* cap_layers = dflash2_capture_.capture_layer_indices;
    bf16* cap_buf = dflash2_capture_.aux_hidden_concat_dev;
    const bool active_cap = (cap_layers && !cap_layers->empty() && cap_buf && count <= dflash2_capture_.aux_max_rows);

    L0SegmentedPlan* plan = GetOrBuildL0Plan(
        ctx, session, count, options.need_logits, options.decode_verification,
        active_cap ? cap_layers : nullptr, active_cap ? cap_buf : nullptr);
    if (!plan) return false;

    if (last_forward_was_eager_) {
        ctx.synchronize();
        last_forward_was_eager_ = false;
    }
    for (int i = 0; i < 2; ++i) {
        if (cpu_out_h2d_pending_[i]) {
            cpu_out_h2d_ev_[i].wait();
            cpu_out_h2d_pending_[i] = false;
        }
    }

    const int32_t* ids = options.host_token_ids;
    if (!ids) {
        ctx.memcpy_d2h(host_ids_scratch_, token_ids_device, static_cast<size_t>(count) * sizeof(int));
        ids = host_ids_scratch_;
    }
    LookupRawEmbeddingsHost(ids, count, host_embed_scratch_);
    *h_start_pos_ = session.current_len_;
    const auto t_embed_end = s_mg_prof ? Clock::now() : Clock::time_point{};

    const int num_splits = plan->num_splits;
    for (int s = 0; s <= num_splits; ++s) {
        plan->events->reset(static_cast<uint32_t>(s));
    }

    auto& actx = ctx.aurex();
    ze_command_queue_handle_t cq = actx.ze_compute_queue();
    ze_command_list_handle_t cl0 = plan->segments[0];
    mg_ze_check(zeCommandQueueExecuteCommandLists(cq, 1, &cl0, nullptr), "exec seg0");

    double d2h_wait_ms = 0.0;
    double cpu_mlp_ms = 0.0;
    int split_k = 0;
    for (int l = 0; l < cfg_.num_hidden_layers && split_k < num_splits; ++l) {
        const auto& lw = layers_[static_cast<size_t>(l)];
        if (lw.host_inter <= 0) continue;

        const auto td0 = s_mg_prof ? Clock::now() : Clock::time_point{};
        mg_ze_check(zeEventHostSynchronize(plan->events->event(static_cast<uint32_t>(split_k)), UINT64_MAX),
                    "wait split D2H");
        if (s_mg_prof) d2h_wait_ms += ms_since(td0, Clock::now());

        cpu_descs_tmp_.resize(lw.host_chunks.size());
        for (size_t ci = 0; ci < lw.host_chunks.size(); ++ci) {
            cpu_descs_tmp_[ci] = lw.host_chunks[ci].cpu_desc;
        }
        const auto tc0 = s_mg_prof ? Clock::now() : Clock::time_point{};
        ops::cpu::mlx4_cpu_mlp_chunks_forward(
            cpu_descs_tmp_.data(), static_cast<int>(cpu_descs_tmp_.size()),
            cpu_x_h_, count, cpu_out_h_[split_k & 1], cpu_scratch_,
            cpu_pool_.get(), cpu_exact_f32_);
        if (s_mg_prof) cpu_mlp_ms += ms_since(tc0, Clock::now());

        ze_command_list_handle_t cl_next = plan->segments[static_cast<size_t>(split_k + 1)];
        mg_ze_check(zeCommandQueueExecuteCommandLists(cq, 1, &cl_next, nullptr), "exec seg_next");
        ++split_k;
    }

    const auto t_fin0 = s_mg_prof ? Clock::now() : Clock::time_point{};
    mg_ze_check(zeEventHostSynchronize(plan->events->event(static_cast<uint32_t>(num_splits)), UINT64_MAX),
                "wait final");
    if (s_mg_prof) {
        const auto t_end = Clock::now();
        AILA_LOG_INFO("[MG L0Prof] count=%d pos=%d segs=%d embed=%.2f d2h=%.2f cpu=%.2f fin=%.2f total=%.2f ms",
                      count, session.current_len_, num_splits + 1,
                      ms_since(tf0, t_embed_end), d2h_wait_ms, cpu_mlp_ms,
                      ms_since(t_fin0, t_end), ms_since(tf0, t_end));
    }

    session.current_len_ += count;
    slot_manager_->SyncPosition(session.slot_handle_, session.current_len_);
    out_logits = (!options.need_logits || logit_rows == 1) ? &logits_single_ : &logits_;
    return true;
}

void MuseGlimmerBackend::ExecuteMlpAndResidual(Context& ctx, LayerWeights& lw, int count,
                                               bool prof_enabled,
                                               double& d2h_wait_ms, double& cpu_mlp_ms,
                                               double& copy_wait_ms, double& slot_wait_ms) {
    using Clock = std::chrono::steady_clock;
    auto ms_since = [](Clock::time_point a, Clock::time_point b) -> double {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };
    const int H = cfg_.hidden_size;

    // 5. Pre-FFN zero-centered RMSNorm
    ops::rms_norm_unit_offset(ctx, hidden_, lw.pre_ffn_ln_w, cfg_.rms_norm_eps, normed_, count, H);

    const bool use_cpu_host = (lw.host_inter > 0 && count <= 16);
    const size_t act_bytes = static_cast<size_t>(count) * static_cast<size_t>(H) * sizeof(bf16);
    sycl::event d2h_ev{};
    if (use_cpu_host) {
        // Issue D2H of normed_ BEFORE launching GPU partial MLP so CPU waits while GPU starts.
        d2h_ev = ctx.queue().memcpy(cpu_x_h_, normed_.data(), act_bytes);
    }

    // 6a. Launch GPU-resident MLP slice [0 .. lw.gpu_inter)
    if (lw.gpu_inter > 0) {
        bool did_fused_swiglu = MlxAffineLinear::try_forward_decode_gate_up_swiglu(
            ctx, lw.gate_up_proj, normed_, mlp_act_, lw.gpu_inter, count);
        if (!did_fused_swiglu) {
            EnsureUnfusedMlpBuffers(ctx, count);
            lw.gate_up_proj.forward(ctx, normed_, mlp_hidden_, count);
            ops::split_gate_up(ctx, mlp_hidden_, mlp_gate_, mlp_up_, count, lw.gpu_inter);
            ops::swiglu(ctx, mlp_gate_, mlp_up_, mlp_act_, count * lw.gpu_inter);
        }
        lw.down_proj.forward(ctx, mlp_act_, proj_out_, count);
    }

    // 6b. Host MLP chunks [lw.gpu_inter .. I): CPU AVX2 (overlaps GPU 6a!) or GPU Copy Engine chunks
    if (lw.host_inter > 0) {
        if (use_cpu_host) {
            const auto td0 = prof_enabled ? Clock::now() : Clock::time_point{};
            d2h_ev.wait();
            if (prof_enabled) d2h_wait_ms += ms_since(td0, Clock::now());

            const int buf_idx = cpu_buf_toggle_ & 1;
            if (cpu_out_h2d_pending_[buf_idx]) {
                cpu_out_h2d_ev_[buf_idx].wait();
                cpu_out_h2d_pending_[buf_idx] = false;
            }

            cpu_descs_tmp_.resize(lw.host_chunks.size());
            for (size_t ci = 0; ci < lw.host_chunks.size(); ++ci) {
                cpu_descs_tmp_[ci] = lw.host_chunks[ci].cpu_desc;
            }
            const auto tc0 = prof_enabled ? Clock::now() : Clock::time_point{};
            ops::cpu::mlx4_cpu_mlp_chunks_forward(
                cpu_descs_tmp_.data(), static_cast<int>(cpu_descs_tmp_.size()),
                cpu_x_h_, count, cpu_out_h_[buf_idx], cpu_scratch_,
                cpu_pool_.get(), cpu_exact_f32_);
            if (prof_enabled) cpu_mlp_ms += ms_since(tc0, Clock::now());

            if (lw.gpu_inter == 0) {
                cpu_out_h2d_ev_[buf_idx] = ctx.queue().memcpy(
                    proj_out_.data(), cpu_out_h_[buf_idx], act_bytes);
            } else {
                cpu_out_h2d_ev_[buf_idx] = ctx.queue().memcpy(
                    partial_mlp_out_.data(), cpu_out_h_[buf_idx], act_bytes);
                ops::residual_add(ctx, proj_out_, partial_mlp_out_, count * H);
            }
            cpu_out_h2d_pending_[buf_idx] = true;
            ++cpu_buf_toggle_;
        } else {
            RunHostChunksOnGpu(ctx, lw, count, /*accumulate=*/(lw.gpu_inter > 0),
                               copy_wait_ms, slot_wait_ms);
        }
    }

    // 7. Post-FFN zero-centered RMSNorm (eps = post_norm_eps) + residual
    ops::rms_norm_unit_offset(ctx, proj_out_, lw.post_ffn_ln_w, cfg_.post_norm_eps, proj_out_, count, H);
    ops::residual_add(ctx, hidden_, proj_out_, count * H);
}

Tensor& MuseGlimmerBackend::Forward(Context& ctx,
                                    Session& session,
                                    const int* token_ids_device,
                                    int count,
                                    const ForwardOptions& options) {
    ValidateSession(session);
    if (&ctx != offload_ctx_) {
        throw std::invalid_argument("MuseGlimmerBackend::Forward: context does not match loaded model");
    }
    if (count <= 0) {
        throw std::invalid_argument("MuseGlimmerBackend::Forward: count must be > 0");
    }
    const int start_pos = session.current_len_;
    if (start_pos + count > session.max_seq_len_) {
        throw std::out_of_range("MuseGlimmerBackend::Forward: context exceeds max_seq_len");
    }

    // Sliding-window KV ring buffers cannot safely accept count > kv_cap in one
    // parallel launch (pos and pos + kv_cap would race on the same ring slot).
    if (cfg_.sliding_window > 0 && !options.decode_verification &&
        dflash2_capture_.capture_layer_indices == nullptr) {
        int min_sliding_cap = session.max_seq_len_;
        for (const auto& lkv : session.layers_) {
            if (lkv.is_sliding && lkv.kv_cap > 0) {
                min_sliding_cap = std::min(min_sliding_cap, lkv.kv_cap);
            }
        }
        if (count > min_sliding_cap) {
            Tensor* result = &logits_single_;
            for (int off = 0; off < count; off += min_sliding_cap) {
                const int sub = std::min(min_sliding_cap, count - off);
                ForwardOptions sub_opts = options;
                sub_opts.need_logits = options.need_logits && (off + sub == count);
                sub_opts.host_token_ids = options.host_token_ids ? (options.host_token_ids + off) : nullptr;
                const int* dev_ptr = token_ids_device ? (token_ids_device + off) : nullptr;
                result = &Forward(ctx, session, dev_ptr, sub, sub_opts);
            }
            return *result;
        }
    }

    Tensor* l0_out = nullptr;
    if (TryForwardL0Segmented(ctx, session, token_ids_device, count, options, l0_out)) {
        return *l0_out;
    }
    last_forward_was_eager_ = true;

    static const bool s_mg_prof = aila::env::read_flag("AILA_MG_PROFILE", false);
    using Clock = std::chrono::steady_clock;
    auto ms_since = [](Clock::time_point a, Clock::time_point b) -> double {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };
    const auto tf0 = s_mg_prof ? Clock::now() : Clock::time_point{};
    double copy_wait_ms = 0.0;
    double slot_wait_ms = 0.0;
    double cpu_mlp_ms = 0.0;
    double d2h_wait_ms = 0.0;

    EnsureRuntimeBuffers(ctx, count);
    const int H = cfg_.hidden_size;
    const int L = cfg_.num_hidden_layers;

    EmbedTokensNormalized(ctx, token_ids_device, count, options.host_token_ids, hidden_);
    const auto t_embed_end = s_mg_prof ? Clock::now() : Clock::time_point{};
    const double embed_ms = s_mg_prof ? ms_since(tf0, t_embed_end) : 0.0;

    const std::vector<int>* cap_layers = dflash2_capture_.capture_layer_indices;
    bf16* cap_buf = dflash2_capture_.aux_hidden_concat_dev;
    const int cap_max_rows = dflash2_capture_.aux_max_rows;
    size_t next_cap_idx = 0;

    for (int l = 0; l < L; ++l) {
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

        // 1. Pre-attention zero-centered RMSNorm + fused Q/Gate/K/V (100% GPU)
        ops::rms_norm_unit_offset(ctx, hidden_, lw.input_ln_w, cfg_.rms_norm_eps, normed_, count, H);
        lw.qkvg_proj.forward(ctx, normed_, qkvg_, count);

        // 2. Per-head weightless QK-norm + Q pre-scale + optional NEOX RoPE + KV cache write
        ops::muse_glimmer_qk_norm_rope_kv_write(
            ctx, qkvg_, q_buf_, gate_buf_, lkv.k, lkv.v,
            count, start_pos, lkv.kv_cap,
            cfg_.num_attention_heads, cfg_.num_key_value_heads, cfg_.head_dim,
            cfg_.rms_norm_eps, cfg_.qk_scale_factor, lw.rope_theta, lkv.is_sliding);

        // 3. Online-softmax causal GQA attention + fused sigmoid(gate)
        ops::muse_glimmer_attention(
            ctx, q_buf_, gate_buf_, lkv.k, lkv.v, attn_out_,
            count, start_pos, lkv.kv_cap,
            cfg_.num_attention_heads, cfg_.num_key_value_heads, cfg_.head_dim,
            lkv.is_sliding ? cfg_.sliding_window : 0);

        // 4. O proj + post-attention zero-centered RMSNorm + residual (100% GPU)
        lw.o_proj.forward(ctx, attn_out_, proj_out_, count);
        ops::rms_norm_unit_offset(ctx, proj_out_, lw.post_attn_ln_w, cfg_.post_norm_eps, proj_out_, count, H);
        ops::residual_add(ctx, hidden_, proj_out_, count * H);

        ExecuteMlpAndResidual(ctx, lw, count, s_mg_prof,
                              d2h_wait_ms, cpu_mlp_ms, copy_wait_ms, slot_wait_ms);
    }

    session.current_len_ += count;
    slot_manager_->SyncPosition(session.slot_handle_, session.current_len_);

    if (!options.need_logits) {
        if (s_mg_prof) {
            ctx.synchronize();
            const double tot_ms = ms_since(tf0, Clock::now());
            AILA_LOG_INFO("[MG Prof] count=%d pos=%d embed=%.2f d2h=%.2f cpu_mlp=%.2f copy_wait=%.2f slot_wait=%.2f lmhead=0.00 total=%.2f ms",
                          count, start_pos, embed_ms, d2h_wait_ms, cpu_mlp_ms, copy_wait_ms, slot_wait_ms, tot_ms);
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
            AILA_LOG_INFO("[MG Prof] count=%d pos=%d embed=%.2f d2h=%.2f cpu_mlp=%.2f copy_wait=%.2f slot_wait=%.2f lmhead=%.2f total=%.2f ms",
                          count, start_pos, embed_ms, d2h_wait_ms, cpu_mlp_ms, copy_wait_ms, slot_wait_ms,
                          ms_since(t_lm0, t_end), ms_since(tf0, t_end));
        }
        return logits_single_;
    }

    if (!logits_.valid() || logits_.shape(0) < logit_rows) {
        ++scratch_gen_;
        logits_ = Tensor::allocate(ctx, {std::max(logit_rows, 16), cfg_.vocab_size}, aila::DType::bf16);
    }
    Tensor logits_view = Tensor::view(ctx, logits_.data_as<bf16>(), {logit_rows, cfg_.vocab_size}, aila::DType::bf16);
    lm_head_mlx_.forward(ctx, final_normed, logits_view, logit_rows);
    ops::muse_glimmer_scale_softcap_bf16(
        ctx, logits_view, cfg_.output_multiplier, cfg_.final_logit_softcapping, logit_rows * cfg_.vocab_size);
    if (s_mg_prof) {
        ctx.synchronize();
        const auto t_end = Clock::now();
        AILA_LOG_INFO("[MG Prof] count=%d pos=%d embed=%.2f d2h=%.2f cpu_mlp=%.2f copy_wait=%.2f slot_wait=%.2f lmhead=%.2f total=%.2f ms",
                      count, start_pos, embed_ms, d2h_wait_ms, cpu_mlp_ms, copy_wait_ms, slot_wait_ms,
                      ms_since(t_lm0, t_end), ms_since(tf0, t_end));
    }
    return logits_;
}

Tensor& MuseGlimmerBackend::ForwardDecodeBatch(
    Context& ctx,
    const std::vector<Session*>& sessions,
    const int* token_ids_device,
    const int* host_token_ids) {
    if (!session_owner_ || !slot_manager_) {
        throw std::logic_error("MuseGlimmerBackend::ForwardDecodeBatch: model is not loaded");
    }
    if (&ctx != offload_ctx_) {
        throw std::invalid_argument("MuseGlimmerBackend::ForwardDecodeBatch: context does not match loaded model");
    }
    const int count = static_cast<int>(sessions.size());
    if (count < 1 || count > static_cast<int>(aila::memory::kMaxBatchDecodeRows)) {
        throw std::invalid_argument("MuseGlimmerBackend::ForwardDecodeBatch: batch size must be 1..4");
    }
    if (!token_ids_device && !host_token_ids) {
        throw std::invalid_argument("MuseGlimmerBackend::ForwardDecodeBatch: token IDs must be non-null");
    }

    std::array<aila::memory::BatchSlotHandle, aila::memory::kMaxBatchDecodeRows> handles{};
    for (int r = 0; r < count; ++r) {
        if (!sessions[static_cast<size_t>(r)]) {
            throw std::invalid_argument("MuseGlimmerBackend::ForwardDecodeBatch: null session");
        }
        ValidateSession(*sessions[static_cast<size_t>(r)]);
        handles[static_cast<size_t>(r)] = sessions[static_cast<size_t>(r)]->slot_handle_;
    }
    const auto prepared = slot_manager_->PrepareBatch(handles.data(), static_cast<size_t>(count));

    if (count == 1) {
        ForwardOptions opts{};
        opts.need_logits = true;
        opts.host_token_ids = host_token_ids;
        return Forward(ctx, *sessions[0], token_ids_device, 1, opts);
    }

    // Drain previous native L0 segmented queue before switching to SYCL batched eager kernels.
    if (!last_forward_was_eager_) {
        ctx.aurex().sync_all();
        last_forward_was_eager_ = true;
    }

    static const bool s_mg_prof = aila::env::read_flag("AILA_MG_PROFILE", false);
    using Clock = std::chrono::steady_clock;
    auto ms_since = [](Clock::time_point a, Clock::time_point b) -> double {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };
    const auto tf0 = s_mg_prof ? Clock::now() : Clock::time_point{};
    double copy_wait_ms = 0.0;
    double slot_wait_ms = 0.0;
    double cpu_mlp_ms = 0.0;
    double d2h_wait_ms = 0.0;

    EnsureRuntimeBuffers(ctx, count);
    if (!logits_.valid() || logits_.shape(0) < count) {
        ++scratch_gen_;
        logits_ = Tensor::allocate(ctx, {std::max(count, 16), cfg_.vocab_size}, aila::DType::bf16);
    }
    batch_logits_view_ = Tensor::view(
        ctx, logits_.data_as<bf16>(), {count, cfg_.vocab_size}, aila::DType::bf16);

    const int H = cfg_.hidden_size;
    const int L = cfg_.num_hidden_layers;

    EmbedTokensNormalized(ctx, token_ids_device, count, host_token_ids, hidden_);
    const auto t_embed_end = s_mg_prof ? Clock::now() : Clock::time_point{};
    const double embed_ms = s_mg_prof ? ms_since(tf0, t_embed_end) : 0.0;

    for (int l = 0; l < L; ++l) {
        auto& lw = layers_[static_cast<size_t>(l)];

        // 1. Batched pre-attention norm + fused Q/Gate/K/V projection (amortizes weight reads across B rows)
        ops::rms_norm_unit_offset(ctx, hidden_, lw.input_ln_w, cfg_.rms_norm_eps, normed_, count, H);
        lw.qkvg_proj.forward(ctx, normed_, qkvg_, count);

        // 2 & 3. Per-session QK-norm + RoPE + KV cache write + gated causal GQA attention
        for (int r = 0; r < count; ++r) {
            const auto& rowMeta = prepared.rows[static_cast<size_t>(r)];
            auto& lkv = sessions[static_cast<size_t>(r)]->layers_[static_cast<size_t>(l)];
            Tensor qkvg_r = Tensor::view(
                ctx, qkvg_.data_as<bf16>() + static_cast<size_t>(r) * qkvg_dim_,
                {1, qkvg_dim_}, aila::DType::bf16);
            Tensor q_r = Tensor::view(
                ctx, q_buf_.data_as<bf16>() + static_cast<size_t>(r) * q_dim_,
                {1, q_dim_}, aila::DType::bf16);
            Tensor gate_r = Tensor::view(
                ctx, gate_buf_.data_as<bf16>() + static_cast<size_t>(r) * q_dim_,
                {1, q_dim_}, aila::DType::bf16);
            Tensor attn_r = Tensor::view(
                ctx, attn_out_.data_as<bf16>() + static_cast<size_t>(r) * q_dim_,
                {1, q_dim_}, aila::DType::bf16);

            ops::muse_glimmer_qk_norm_rope_kv_write(
                ctx, qkvg_r, q_r, gate_r, lkv.k, lkv.v,
                /*seq_len=*/1, rowMeta.position, lkv.kv_cap,
                cfg_.num_attention_heads, cfg_.num_key_value_heads, cfg_.head_dim,
                cfg_.rms_norm_eps, cfg_.qk_scale_factor, lw.rope_theta, lkv.is_sliding);
            ops::muse_glimmer_attention(
                ctx, q_r, gate_r, lkv.k, lkv.v, attn_r,
                /*seq_len=*/1, rowMeta.position, lkv.kv_cap,
                cfg_.num_attention_heads, cfg_.num_key_value_heads, cfg_.head_dim,
                lkv.is_sliding ? cfg_.sliding_window : 0);
        }

        // 4. Batched O projection + post-attention norm + residual
        lw.o_proj.forward(ctx, attn_out_, proj_out_, count);
        ops::rms_norm_unit_offset(ctx, proj_out_, lw.post_attn_ln_w, cfg_.post_norm_eps, proj_out_, count, H);
        ops::residual_add(ctx, hidden_, proj_out_, count * H);

        // 5-7. Batched GPU + Host-Split MLP (amortizes host RAM & GPU MLP bandwidth across B rows)
        ExecuteMlpAndResidual(ctx, lw, count, s_mg_prof,
                              d2h_wait_ms, cpu_mlp_ms, copy_wait_ms, slot_wait_ms);
    }

    // Final RMSNorm + batched LM head + softcapping
    const auto t_lm0 = s_mg_prof ? Clock::now() : Clock::time_point{};
    Tensor final_in = Tensor::view(ctx, hidden_.data_as<bf16>(), {count, H}, aila::DType::bf16);
    Tensor final_normed = Tensor::view(ctx, normed_.data_as<bf16>(), {count, H}, aila::DType::bf16);
    ops::rms_norm(ctx, final_in, final_norm_w_, cfg_.rms_norm_eps, final_normed, count, H);
    lm_head_mlx_.forward(ctx, final_normed, batch_logits_view_, count);
    ops::muse_glimmer_scale_softcap_bf16(
        ctx, batch_logits_view_, cfg_.output_multiplier, cfg_.final_logit_softcapping, count * cfg_.vocab_size);

    for (auto* s : sessions) {
        s->current_len_ += 1;
    }
    slot_manager_->CommitBatch(prepared);

    if (s_mg_prof) {
        ctx.synchronize();
        const auto t_end = Clock::now();
        AILA_LOG_INFO("[MG BatchProf] B=%d max_len=%d embed=%.2f d2h=%.2f cpu_mlp=%.2f copy_wait=%.2f slot_wait=%.2f lmhead=%.2f total=%.2f ms",
                      count, prepared.max_attention_len, embed_ms, d2h_wait_ms, cpu_mlp_ms,
                      copy_wait_ms, slot_wait_ms, ms_since(t_lm0, t_end), ms_since(tf0, t_end));
    }
    return batch_logits_view_;
}

Tensor& MuseGlimmerBackend::ForwardDecodeBatchSessions(
    Context& ctx,
    const std::vector<IBackendSession*>& sessions,
    const int* tokenIdsDevice,
    const int* hostTokenIds,
    bool skipLogitsD2DIfL0Argmax) {
    (void)skipLogitsD2DIfL0Argmax;
    std::vector<Session*> typed;
    typed.reserve(sessions.size());
    for (auto* s : sessions) {
        typed.push_back(static_cast<Session*>(s));
    }
    return ForwardDecodeBatch(ctx, typed, tokenIdsDevice, hostTokenIds);
}

bool MuseGlimmerBackend::ValidateAndEstimateSessionMemory(
    const ModelSpec& spec, int& maxSeqLen, size_t maxRecurrentSnapshots,
    bool useInt8Kv, int& outVocabSize,
    aila::memory::SessionMemoryReservation& outReservation,
    std::string* errorMessage) const {
    (void)maxRecurrentSnapshots;
    (void)useInt8Kv;
    const auto& config = spec.muse_glimmer;
    if (config.vocab_size <= 0 || config.max_position_embeddings <= 0 || config.num_hidden_layers <= 0) {
        if (errorMessage) *errorMessage = "Invalid MuseGlimmer model dimensions";
        return false;
    }
    maxSeqLen = std::min(maxSeqLen, config.max_position_embeddings);
    outReservation = aila::memory::muse_glimmer_session_memory(config, maxSeqLen);
    outVocabSize = config.vocab_size;
    return true;
}
