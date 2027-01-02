#include "Qwen3Backend.hpp"
#include "lora/LoraApplier.hpp"
#include "memory/SessionMemory.hpp"
#include "core/AurexBridge.hpp"
#include "base/Profiling.hpp"
#include "base/EnvUtils.hpp"
#include <aurex/aurex.hpp>
#if defined(AILA_HAS_LEVEL_ZERO)
#include <level_zero/ze_api.h>
#endif
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <new>
#include <stdexcept>

using bf16 = sycl::ext::oneapi::bfloat16;

namespace {
int round_up_seq(int v, int granularity) {
    return ((v + granularity - 1) / granularity) * granularity;
}

enum class ProfileStage : int {
    EmbedNorm = 0,
    FullQkvProj,
    FullSplit,
    QkNormRope,
    KvCache,
    Attention,
    OProj,
    PostAttnNorm,
    FfnProj,
    FfnAct,
    DownProj,
    PostMlpNorm,
    LmHead,
    Count
};

struct StageProfileTotals {
    std::array<double, static_cast<size_t>(ProfileStage::Count)> stage_ms{};
    int calls = 0;
    int tokens = 0;

    void reset() {
        stage_ms.fill(0.0);
        calls = 0;
        tokens = 0;
    }
};

struct StageProfiler {
    Context& context;
    std::array<double, static_cast<size_t>(ProfileStage::Count)>& stageMs;
    bool enabled;
    bool hostOnly;

    template <typename Fn>
    void operator()(ProfileStage stage, Fn&& fn) const {
        if (!enabled) {
            fn();
            return;
        }
        auto t0 = std::chrono::high_resolution_clock::now();
        fn();
        if (!hostOnly) context.synchronize();
        auto t1 = std::chrono::high_resolution_clock::now();
        stageMs[static_cast<size_t>(stage)] +=
            std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
};
} // namespace

struct Qwen3Backend::LayerExecution {
    Context& context;
    Buffers& buffers;
    ProjectionScratch& linearScratch;
    ExecutionPhase phase;
    int startPosition;
    int tokenCount;
    int cachedLength;
    Tensor& keyCache;
    Tensor& valueCache;
    int cacheCapacity;
    const StageProfiler& profiler;
};

Qwen3Backend::Session::Session(Context& ctx, const Qwen3Config& config,
                               int capacity, bool quantizedKv,
                               std::shared_ptr<const SessionOwner> owner)
    : context_(&ctx), owner_(std::move(owner)) {
    cache_.init_with_quantized(ctx, config, capacity, quantizedKv);
    for (int i = 0; i < config.num_hidden_layers; ++i) {
        cacheBytes_ += cache_.k_cache(i).size_bytes();
        cacheBytes_ += cache_.v_cache(i).size_bytes();
    }
}

Qwen3Backend::Session::~Session() {
    InvalidateDecodeGraph();
    if (auto mgr = slotManager_.lock()) {
        mgr->ReleaseSlot(slotHandle_);
    }
    if (context_) {
        try { context_->synchronize(); } catch (...) {}
    }
}

void Qwen3Backend::Session::InvalidateDecodeGraph() {
    if (graphAurexCtx_) {
        try { graphAurexCtx_->sync_all(); } catch (...) {}
    }
    if (decodeGraph_ && context_) {
        try { context_->synchronize(); } catch (...) {}
    }
#if defined(AILA_HAS_LEVEL_ZERO)
    if (graphCtrlCmdList_) {
        (void)zeCommandListDestroy(graphCtrlCmdList_);
        graphCtrlCmdList_ = nullptr;
    }
#endif
    decodeGraph_.reset();
    decodeGraphWorkspace_.reset();
    graphAurexCtx_.reset();
    graphTokenIdDev_ = nullptr;
    graphHostBlock_ = nullptr;
    graphHasArgmax_ = false;
    graphNeedsSyclSync_ = true;
}

Qwen3Backend::~Qwen3Backend() {
    ReleaseAttachedCapabilities();
    defaultSession_.reset();
    if (context_) {
        try { context_->synchronize(); } catch (...) {}
    }
    buf_.decode_graph_workspace.reset();
}

std::unique_ptr<Qwen3Backend::Session>
Qwen3Backend::CreateSessionImpl(Context& ctx) {
    if (!sessionOwner_ || !slotManager_) {
        throw std::logic_error("Qwen3Backend::CreateSession: model is not loaded");
    }
    if (&ctx != context_) {
        throw std::invalid_argument("Qwen3Backend::CreateSession: context does not match the loaded model");
    }
    const bool kv_quant = policy_.kv_quant ||
        (!has_explicit_policy_ && aila::env::read_flag("AILA_KV_QUANT", false));
    auto session = std::unique_ptr<Session>(new Session(ctx, cfg_, max_seq_len_, kv_quant, sessionOwner_));
    aila::memory::KvSlotBinding binding{};
    if (cfg_.num_hidden_layers > 0) {
        binding.device_ptrs[0] = session->cache_.k_cache(0).data();
        binding.device_ptrs[1] = session->cache_.v_cache(0).data();
    }
    binding.backend_tag = static_cast<uint64_t>(max_seq_len_);
    session->slotHandle_ = slotManager_->AcquireSlot(max_seq_len_, binding);
    session->slotManager_ = slotManager_;
    return session;
}

std::unique_ptr<Qwen3Backend::Session>
Qwen3Backend::CreateSession(Context& ctx) {
    // Existing FP8 decode kernels are not valid for this shared-session path:
    // the JM reader assumes BF16 and the fused writer omits half of head128.
    const bool kv_quant = policy_.kv_quant ||
        (!has_explicit_policy_ && aila::env::read_flag("AILA_KV_QUANT", false));
    if (kv_quant) {
        throw std::invalid_argument(
            "Qwen3 shared sessions require BF16 KV; set AILA_KV_QUANT=0");
    }
    auto session = CreateSessionImpl(ctx);
    // Once published, existing cache state must not be mixed with replacement
    // weights or another adapter, even if every explicit Session is released.
    explicitSessionsCreated_ = true;
    return session;
}

void Qwen3Backend::ValidateSession(const Session& session) const {
    if (!sessionOwner_ || !slotManager_) {
        throw std::logic_error("Qwen3Backend: model is not loaded");
    }
    if (session.owner_ != sessionOwner_ || session.context_ != context_ ||
        !slotManager_->IsValid(session.slotHandle_)) {
        throw std::invalid_argument("Qwen3Backend: session does not belong to this loaded model");
    }
}

bool Qwen3Backend::apply_lora(Context& ctx, const aila::lora::LoraAdapter& adapter,
                              std::string* error_message) {
    if (explicitSessionsCreated_) {
        if (error_message) {
            *error_message = "Qwen3Backend: cannot change LoRA after explicit sessions have been created";
        }
        return false;
    }
    if (!sessionOwner_ || &ctx != context_) {
        if (error_message) {
            *error_message = "Qwen3Backend: LoRA requires a loaded model and its original context";
        }
        return false;
    }

    aila::lora::LoraTargetRegistry reg;
    const int num_layers = static_cast<int>(layers_.size());
    for (int i = 0; i < num_layers; ++i) {
        auto& layer = layers_[static_cast<size_t>(i)];
        reg.AddFused(i, &layer.qkv_proj, {
            {"self_attn.q_proj", q_dim_},
            {"self_attn.k_proj", kv_dim_},
            {"self_attn.v_proj", kv_dim_},
        });
        reg.AddSingle(i, "self_attn.o_proj", &layer.o_proj);
        reg.AddFused(i, &layer.gate_up_proj, {
            {"mlp.gate_proj", ff_dim_},
            {"mlp.up_proj", ff_dim_},
        });
        reg.AddSingle(i, "mlp.down_proj", &layer.down_proj);
    }
    if (lm_head_.Valid()) {
        reg.AddGlobal("lm_head", &lm_head_);
    }

    aila::lora::LoraApplyOptions opts;
    opts.require_at_least_one = true;
    opts.log_tag = "Qwen3";
    if (!aila::lora::LoraApplier::Apply(ctx, adapter, reg, opts, nullptr, error_message)) {
        return false;
    }
    if (defaultSession_) {
        defaultSession_->InvalidateDecodeGraph();
    }
    if (error_message) *error_message = "";
    return true;
}

void Qwen3Backend::ensure_runtime_buffers(Context& ctx, int seq_len) {
    if (seq_len <= runtime_seq_capacity_) return;

    // Another Session may have just submitted work using these allocations.
    // Tensor replacement frees USM immediately, so growth must drain first.
    if (buf_.hidden.valid()) ctx.synchronize();

    const int H = hidden_size_;
    // Decode batches contain independent rows: B may exceed a very small
    // per-Session context capacity. Existing single-sequence calls have
    // already validated seq_len <= max_seq_len_, so their capacity is intact.
    const int new_cap = std::max(seq_len, std::min(max_seq_len_, round_up_seq(seq_len, 64)));

    buf_.hidden   = Tensor::allocate(ctx, {(int64_t)new_cap, H});
    buf_.normed   = Tensor::allocate(ctx, {(int64_t)new_cap, H});
    buf_.qkv      = Tensor::allocate(ctx, {(int64_t)new_cap, (int64_t)fused_qkv_dim_});
    buf_.q        = Tensor::allocate(ctx, {(int64_t)new_cap, (int64_t)q_dim_});
    buf_.k        = Tensor::allocate(ctx, {(int64_t)new_cap, (int64_t)kv_dim_});
    buf_.v        = Tensor::allocate(ctx, {(int64_t)new_cap, (int64_t)kv_dim_});
    buf_.attn_out = Tensor::allocate(ctx, {(int64_t)new_cap, (int64_t)q_dim_});
    buf_.gate_up  = Tensor::allocate(ctx, {(int64_t)new_cap, (int64_t)(2 * ff_dim_)});
    // These buffers also hold attention/down projections of hidden width.
    // Their producers and consumers use the logical projection row stride.
    const int projection_capacity = std::max(ff_dim_, H);
    buf_.gate     = Tensor::allocate(ctx, {(int64_t)new_cap, (int64_t)projection_capacity});
    buf_.up       = Tensor::allocate(ctx, {(int64_t)new_cap, (int64_t)projection_capacity});

    runtime_seq_capacity_ = new_cap;
    AILA_LOG_INFO("[Qwen3] Runtime buffers resized: seq_cap=%d", runtime_seq_capacity_);
}

void Qwen3Backend::ensure_prefill_scores(Context& ctx, int seq_len) {
    if (seq_len <= prefill_scores_capacity_) return;

    if (buf_.scores.valid()) ctx.synchronize();

    const int new_cap = std::min(max_seq_len_, round_up_seq(seq_len, 64));
    buf_.scores = Tensor::allocate(ctx,
        {(int64_t)cfg_.num_attention_heads, (int64_t)new_cap, (int64_t)new_cap},
        aila::DType::f32);

    prefill_scores_capacity_ = new_cap;
    AILA_LOG_INFO("[Qwen3] Prefill score buffer resized: seq_cap=%d", prefill_scores_capacity_);
}

void Qwen3Backend::ensure_incr_prefill_scores(Context& ctx, int seq_len, int total_len) {
    if (seq_len <= incr_prefill_seq_cap_ && total_len <= incr_prefill_total_cap_) return;

    if (buf_.incr_scores.valid()) ctx.synchronize();

    int new_seq_cap = std::max(seq_len, incr_prefill_seq_cap_);
    int new_total_cap = std::max(total_len, incr_prefill_total_cap_);
    new_seq_cap = round_up_seq(new_seq_cap, 16);
    new_total_cap = round_up_seq(new_total_cap, 64);

    buf_.incr_scores = Tensor::allocate(ctx,
        {(int64_t)cfg_.num_attention_heads, (int64_t)new_seq_cap, (int64_t)new_total_cap},
        aila::DType::f32);

    incr_prefill_seq_cap_ = new_seq_cap;
    incr_prefill_total_cap_ = new_total_cap;
    AILA_LOG_INFO("[Qwen3] Incremental prefill score buffer resized: seq_cap=%d, total_cap=%d",
                  incr_prefill_seq_cap_, incr_prefill_total_cap_);
}

bool Qwen3Backend::load(Context& ctx, ModelWeights& weights, const ModelSpec& spec,
                        int max_seq_len, std::string* error_message) {
    if (explicitSessionsCreated_) {
        if (error_message) {
            *error_message = "Qwen3Backend: cannot reload a model after explicit sessions have been created";
        }
        return false;
    }
    if (spec.family != ModelFamily::Qwen3Dense) {
        if (error_message) *error_message = "Qwen3Backend: invalid model family";
        return false;
    }
    if (spec.is_quantized() && !spec.is_bitsandbytes_4bit() && !spec.is_mlx_affine()) {
        if (error_message) *error_message = "Qwen3Backend: unsupported quantization format";
        return false;
    }
    if (max_seq_len <= 0) {
        if (error_message) *error_message = "Qwen3Backend: max_seq_len must be positive";
        return false;
    }
    if (spec.qwen3.num_hidden_layers <= 0) {
        if (error_message) *error_message = "Qwen3Backend: model must contain at least one decoder layer";
        return false;
    }

    // Reload is still supported for the legacy facade before any explicit
    // Session is published. Discard every binding and allocation from the old
    // execution slot only after its queue has finished.
    if (context_) context_->synchronize();
    defaultSession_.reset();
    sessionOwner_.reset();
    slotManager_.reset();
    decoderPlan_.reset();
    layers_.clear();
    fused_weights_.clear();
    linear_scratch_ = ProjectionScratch();
    lm_head_ = Projection();
    embed_mlx_ = MlxAffineLinear();
    decodeBatchLogitsView_ = Tensor();
    buf_ = Buffers();
    runtime_seq_capacity_ = 0;
    prefill_scores_capacity_ = 0;
    incr_prefill_seq_cap_ = 0;
    incr_prefill_total_cap_ = 0;
    embed_weight_ = nullptr;
    final_norm_weight_ = nullptr;
    is_nf4_ = spec.is_bitsandbytes_4bit();
    is_mlx_ = spec.is_mlx_affine();
    context_ = &ctx;
    if (!has_explicit_policy_) {
        policy_ = aila::ExecutionPolicy::Resolve();
    }

    cfg_ = spec.qwen3;
    max_seq_len_ = max_seq_len;

    hidden_size_ = cfg_.hidden_size;
    q_dim_ = cfg_.num_attention_heads * cfg_.head_dim;
    kv_dim_ = cfg_.num_key_value_heads * cfg_.head_dim;
    fused_qkv_dim_ = q_dim_ + 2 * kv_dim_;
    ff_dim_ = cfg_.intermediate_size;

    auto transpose_weight = [&](const std::string& name) -> Tensor* {
        Tensor& src = weights.get(name);
        const int64_t out_f = src.shape(0);
        const int64_t in_f = src.shape(1);
        Tensor dst = Tensor::allocate(ctx, {in_f, out_f}, src.dtype());
        ops::transpose(ctx, src, dst);
        ctx.synchronize();
        weights.replace(name, std::move(dst));
        return &weights.get(name);
    };

    auto erase_weight = [&](const std::string& name) {
        if (weights.has(name)) {
            weights.erase(name);
        }
    };
    auto erase_bnb_weight = [&](const std::string& name) {
        erase_weight(name);
        erase_weight(name + ".quant_state.bitsandbytes__nf4");
        erase_weight(name + ".absmax.bitsandbytes__nf4");
        erase_weight(name + ".nested_absmax.bitsandbytes__nf4");
        erase_weight(name + ".nested_quant_map.bitsandbytes__nf4");
    };
    auto init_quant_proj = [&](const std::string& name, Projection& proj) -> bool {
        Bnb4BitWeightRef ref;
        std::string local_error;
        if (!LoadBnb4BitWeightRef(ctx, weights, name, ref, &local_error)) {
            if (error_message) *error_message = local_error;
            return false;
        }
        if (!proj.InitNf4(ctx, ref, &local_error)) {
            if (error_message) *error_message = local_error;
            return false;
        }
        return true;
    };
    auto erase_mlx_weight = [&](const std::string& name) {
        std::string prefix = name;
        const std::string suffix = ".weight";
        if (prefix.size() > suffix.size() &&
            prefix.compare(prefix.size() - suffix.size(), suffix.size(), suffix) == 0) {
            prefix.resize(prefix.size() - suffix.size());
        }
        erase_weight(prefix + ".weight");
        erase_weight(prefix + ".scales");
        erase_weight(prefix + ".biases");
    };
    auto init_mlx_proj = [&](const std::string& name, Projection& proj) -> bool {
        MlxAffineWeightRef ref;
        std::string local_error;
        if (!LoadMlxAffineWeightRef(ctx, weights, name, ref,
                                    spec.quantization.bits, spec.quantization.group_size,
                                    &local_error)) {
            if (error_message) *error_message = local_error;
            return false;
        }
        if (!proj.InitMlxAffine(ctx, ref, &local_error)) {
            if (error_message) *error_message = local_error;
            return false;
        }
        return true;
    };

    auto fuse_two_cols = [&](Tensor& a, Tensor& b) {
        const int64_t rows = a.shape(0);
        const int64_t a_cols = a.shape(1);
        const int64_t b_cols = b.shape(1);
        const int64_t total_cols = a_cols + b_cols;

        Tensor out = Tensor::allocate(ctx, {rows, total_cols}, a.dtype());
        const auto av = aurex::TensorView::make_2d(a.data(), rows, a_cols, aurex::DType::BF16);
        const auto bv = aurex::TensorView::make_2d(b.data(), rows, b_cols, aurex::DType::BF16);
        const auto ov = aurex::TensorView::make_2d(out.data(), rows, total_cols, aurex::DType::BF16);
        aurex::concat(ctx.aurex(), {av, bv}, ov, 1);
        return out;
    };

    auto fuse_three_cols = [&](Tensor& a, Tensor& b, Tensor& c) {
        const int64_t rows = a.shape(0);
        const int64_t a_cols = a.shape(1);
        const int64_t b_cols = b.shape(1);
        const int64_t c_cols = c.shape(1);
        const int64_t total_cols = a_cols + b_cols + c_cols;

        Tensor out = Tensor::allocate(ctx, {rows, total_cols}, a.dtype());
        const auto av = aurex::TensorView::make_2d(a.data(), rows, a_cols, aurex::DType::BF16);
        const auto bv = aurex::TensorView::make_2d(b.data(), rows, b_cols, aurex::DType::BF16);
        const auto cv = aurex::TensorView::make_2d(c.data(), rows, c_cols, aurex::DType::BF16);
        const auto ov = aurex::TensorView::make_2d(out.data(), rows, total_cols, aurex::DType::BF16);
        aurex::concat(ctx.aurex(), {av, bv, cv}, ov, 1);
        return out;
    };

    // --- Embedding ---
    const bool embed_is_mlx = is_mlx_ && weights.has("model.embed_tokens.scales");
    if (embed_is_mlx) {
        MlxAffineWeightRef embed_ref;
        std::string local_error;
        if (!LoadMlxAffineWeightRef(ctx, weights, "model.embed_tokens.weight", embed_ref,
                                    spec.quantization.bits, spec.quantization.group_size,
                                    &local_error) ||
            !embed_mlx_.init(ctx, embed_ref, &local_error)) {
            if (error_message) *error_message = local_error;
            return false;
        }
        embed_weight_ = nullptr;
        AILA_LOG_INFO("[Qwen3] embed_tokens loaded (mlx_%dbit, gs=%d)",
                      embed_mlx_.bits(), embed_mlx_.group_size());
    } else {
        embed_weight_ = &weights.get("model.embed_tokens.weight");
        AILA_LOG_INFO("[Qwen3] embed_tokens loaded (%s)", is_nf4_ ? "nf4" : "bf16");
    }

    // --- Layers ---
    layers_.resize(cfg_.num_hidden_layers);
    fused_weights_.reserve(static_cast<size_t>(cfg_.num_hidden_layers) * 2 + 1);

    for (int i = 0; i < cfg_.num_hidden_layers; ++i) {
        auto& layer = layers_[i];
        const std::string prefix = "model.layers." + std::to_string(i) + ".";
        std::vector<std::string> weights_to_erase;

        // Qwen3 uses direct RMSNorm weights (not plus-one like Qwen3.5).
        layer.input_ln_weight = &weights.get(prefix + "input_layernorm.weight");
        layer.post_attn_ln_weight = &weights.get(prefix + "post_attention_layernorm.weight");
        layer.q_norm_weight = &weights.get(prefix + "self_attn.q_norm.weight");
        layer.k_norm_weight = &weights.get(prefix + "self_attn.k_norm.weight");

        if (is_nf4_) {
            if (!init_quant_proj(prefix + "self_attn.o_proj.weight", layer.o_proj)) return false;

            Projection q_proj, k_proj, v_proj;
            if (!init_quant_proj(prefix + "self_attn.q_proj.weight", q_proj) ||
                !init_quant_proj(prefix + "self_attn.k_proj.weight", k_proj) ||
                !init_quant_proj(prefix + "self_attn.v_proj.weight", v_proj)) {
                return false;
            }
            std::string fused_qkv_error;
            if (!layer.qkv_proj.InitNf4FusedRows(ctx, q_proj, k_proj, v_proj, &fused_qkv_error)) {
                if (error_message) *error_message = fused_qkv_error;
                return false;
            }
            weights_to_erase.push_back(prefix + "self_attn.q_proj.weight");
            weights_to_erase.push_back(prefix + "self_attn.k_proj.weight");
            weights_to_erase.push_back(prefix + "self_attn.v_proj.weight");

            Projection gate_proj, up_proj;
            if (!init_quant_proj(prefix + "mlp.gate_proj.weight", gate_proj) ||
                !init_quant_proj(prefix + "mlp.up_proj.weight", up_proj) ||
                !init_quant_proj(prefix + "mlp.down_proj.weight", layer.down_proj)) {
                return false;
            }
            std::string fused_gate_up_error;
            if (!layer.gate_up_proj.InitNf4FusedRows(ctx, gate_proj, up_proj, &fused_gate_up_error)) {
                if (error_message) *error_message = fused_gate_up_error;
                return false;
            }
            weights_to_erase.push_back(prefix + "mlp.gate_proj.weight");
            weights_to_erase.push_back(prefix + "mlp.up_proj.weight");

            // Erase individual BNB4 tensors after fusion (keep quant_map — fused linears still reference it).
            if (!weights_to_erase.empty()) {
                ctx.synchronize();
                for (const auto& name : weights_to_erase) {
                    erase_bnb_weight(name);
                }
            }
        } else if (is_mlx_) {
            if (!init_mlx_proj(prefix + "self_attn.o_proj.weight", layer.o_proj)) return false;

            Projection q_proj, k_proj, v_proj;
            if (!init_mlx_proj(prefix + "self_attn.q_proj.weight", q_proj) ||
                !init_mlx_proj(prefix + "self_attn.k_proj.weight", k_proj) ||
                !init_mlx_proj(prefix + "self_attn.v_proj.weight", v_proj)) {
                return false;
            }
            std::string fused_qkv_error;
            if (!layer.qkv_proj.InitMlxAffineFusedRows(ctx, q_proj, k_proj, v_proj, &fused_qkv_error)) {
                if (error_message) *error_message = fused_qkv_error;
                return false;
            }
            weights_to_erase.push_back(prefix + "self_attn.q_proj.weight");
            weights_to_erase.push_back(prefix + "self_attn.k_proj.weight");
            weights_to_erase.push_back(prefix + "self_attn.v_proj.weight");

            Projection gate_proj, up_proj;
            if (!init_mlx_proj(prefix + "mlp.gate_proj.weight", gate_proj) ||
                !init_mlx_proj(prefix + "mlp.up_proj.weight", up_proj) ||
                !init_mlx_proj(prefix + "mlp.down_proj.weight", layer.down_proj)) {
                return false;
            }
            std::string fused_gate_up_error;
            if (!layer.gate_up_proj.InitMlxAffineFusedRows(ctx, gate_proj, up_proj, &fused_gate_up_error)) {
                if (error_message) *error_message = fused_gate_up_error;
                return false;
            }
            weights_to_erase.push_back(prefix + "mlp.gate_proj.weight");
            weights_to_erase.push_back(prefix + "mlp.up_proj.weight");

            if (!weights_to_erase.empty()) {
                ctx.synchronize();
                for (const auto& name : weights_to_erase) {
                    erase_mlx_weight(name);
                }
            }
        } else {
            Tensor* qw = transpose_weight(prefix + "self_attn.q_proj.weight");
            Tensor* kw = transpose_weight(prefix + "self_attn.k_proj.weight");
            Tensor* vw = transpose_weight(prefix + "self_attn.v_proj.weight");
            fused_weights_.push_back(fuse_three_cols(*qw, *kw, *vw));
            if (!layer.qkv_proj.InitBf16(ctx, fused_weights_.back(),
                                         hidden_size_, fused_qkv_dim_,
                                         /*preprocessed=*/true, /*prepare_gemv=*/true)) {
                if (error_message) *error_message = "Qwen3Backend: failed to initialize BF16 qkv_proj";
                return false;
            }
            weights_to_erase.push_back(prefix + "self_attn.q_proj.weight");
            weights_to_erase.push_back(prefix + "self_attn.k_proj.weight");
            weights_to_erase.push_back(prefix + "self_attn.v_proj.weight");

            Tensor* ow = transpose_weight(prefix + "self_attn.o_proj.weight");
            if (!layer.o_proj.InitBf16(ctx, *ow, q_dim_, hidden_size_,
                                       /*preprocessed=*/true, /*prepare_gemv=*/true)) {
                if (error_message) *error_message = "Qwen3Backend: failed to initialize BF16 o_proj";
                return false;
            }

            Tensor* gw = transpose_weight(prefix + "mlp.gate_proj.weight");
            Tensor* uw = transpose_weight(prefix + "mlp.up_proj.weight");
            fused_weights_.push_back(fuse_two_cols(*gw, *uw));
            if (!layer.gate_up_proj.InitBf16(ctx, fused_weights_.back(),
                                             hidden_size_, 2 * ff_dim_,
                                             /*preprocessed=*/true, /*prepare_gemv=*/true)) {
                if (error_message) *error_message = "Qwen3Backend: failed to initialize BF16 gate_up_proj";
                return false;
            }
            weights_to_erase.push_back(prefix + "mlp.gate_proj.weight");
            weights_to_erase.push_back(prefix + "mlp.up_proj.weight");

            Tensor* dw = transpose_weight(prefix + "mlp.down_proj.weight");
            if (!layer.down_proj.InitBf16(ctx, *dw, ff_dim_, hidden_size_,
                                          /*preprocessed=*/true, /*prepare_gemv=*/true)) {
                if (error_message) *error_message = "Qwen3Backend: failed to initialize BF16 down_proj";
                return false;
            }

            if (!weights_to_erase.empty()) {
                ctx.synchronize();
                for (const auto& name : weights_to_erase) {
                    erase_weight(name);
                }
            }
        }
    }
    const char* weight_tag = is_mlx_ ? "mlx_affine" : (is_nf4_ ? "nf4" : "bf16");
    AILA_LOG_INFO("[Qwen3] %d transformer layers loaded (%s)",
                  cfg_.num_hidden_layers, weight_tag);

    // --- Final norm ---
    final_norm_weight_ = &weights.get("model.norm.weight");

    // --- LM Head ---
    if (is_mlx_ && weights.has("lm_head.weight") && weights.has("lm_head.scales")) {
        if (!init_mlx_proj("lm_head.weight", lm_head_)) {
            return false;
        }
        AILA_LOG_INFO("[Qwen3] lm_head loaded (standalone mlx_%dbit)",
                      lm_head_.AsMlxAffine()->bits());
    } else if (weights.has("lm_head.weight") &&
               !weights.has("lm_head.weight.quant_state.bitsandbytes__nf4") &&
               weights.get("lm_head.weight").dtype() != aila::DType::u8 &&
               weights.get("lm_head.weight").dtype() != aila::DType::u32) {
        Tensor* lm_w = transpose_weight("lm_head.weight");
        if (!lm_head_.InitBf16(ctx, *lm_w, hidden_size_, cfg_.vocab_size, true)) {
            if (error_message) *error_message = "Qwen3Backend: failed to initialize standalone BF16 lm_head";
            return false;
        }
        AILA_LOG_INFO("[Qwen3] lm_head loaded (standalone dense)");
    } else if (embed_mlx_.valid()) {
        if (!init_mlx_proj("model.embed_tokens.weight", lm_head_)) {
            return false;
        }
        AILA_LOG_INFO("[Qwen3] lm_head (tied, zero-copy mlx_%dbit)",
                      lm_head_.AsMlxAffine()->bits());
    } else {
        // Tied: transpose copy of embed_weight_
        Tensor& src = *embed_weight_;
        Tensor dst = Tensor::allocate(ctx, {src.shape(1), src.shape(0)}, src.dtype());
        ops::transpose(ctx, src, dst);
        ctx.synchronize();
        weights.put("lm_head.weight_preprocessed", std::move(dst));
        if (!lm_head_.InitBf16(ctx, weights.get("lm_head.weight_preprocessed"),
                               hidden_size_, cfg_.vocab_size, true)) {
            if (error_message) *error_message = "Qwen3Backend: failed to initialize tied BF16 lm_head";
            return false;
        }
        AILA_LOG_INFO("[Qwen3] lm_head (tied, preprocessed copy)");
    }

    // --- Runtime buffers (lazy grow) ---
    runtime_seq_capacity_ = 0;
    prefill_scores_capacity_ = 0;
    ensure_runtime_buffers(ctx, 1);

    // --- Persistent buffers ---
    buf_.logits = Tensor::allocate(ctx, {1, (int64_t)cfg_.vocab_size});
    buf_.decode_scores = Tensor::allocate(ctx,
        {(int64_t)cfg_.num_attention_heads, (int64_t)max_seq_len},
        aila::DType::f32);
    buf_.rope_freq = Tensor::allocate(ctx,
        {(int64_t)(cfg_.head_dim / 2)},
        aila::DType::f32);
    {
        std::vector<float> rope_freq_host(static_cast<size_t>(cfg_.head_dim / 2));
        for (int d = 0; d < cfg_.head_dim / 2; ++d) {
            rope_freq_host[static_cast<size_t>(d)] =
                1.0f / std::pow(cfg_.rope_theta, (2.0f * d) / static_cast<float>(cfg_.head_dim));
        }
        ctx.memcpy_h2d(buf_.rope_freq.data(), rope_freq_host.data(),
                       rope_freq_host.size() * sizeof(float));
    }

    if (cfg_.head_dim == 256 || cfg_.head_dim == 128) {
        constexpr int kDecodeExactTile = 128;
        const int partial_stride = (cfg_.head_dim == 256) ? 272 : 144;
        const int max_tiles = (max_seq_len + kDecodeExactTile - 1) / kDecodeExactTile;
        // Per-sequence partials block: the decode batch bound is four rows, so
        // up to four independent sequences can merge in one launch and each row
        // reads only its own statistics.
        buf_.decode_attn_partials = Tensor::allocate(
            ctx,
            {4, (int64_t)cfg_.num_attention_heads, (int64_t)max_tiles,
             (int64_t)partial_stride},
            aila::DType::f32);
    }

    BuildDecoderPlan();
    for (auto& layer : layers_) {
        layer.qkv_proj.ApplyPolicy(policy_);
        layer.o_proj.ApplyPolicy(policy_);
        layer.gate_up_proj.ApplyPolicy(policy_);
        layer.down_proj.ApplyPolicy(policy_);
    }
    lm_head_.ApplyPolicy(policy_);
    {
        aila::memory::BatchSlotManager::Config slotCfg{};
        slotCfg.max_batch_size = static_cast<int>(aila::memory::kMaxBatchDecodeRows);
        slotCfg.max_slots = 256;
        slotCfg.vocab_size = cfg_.vocab_size;
        std::vector<aila::memory::KvLayerSpec> specs;
        specs.reserve(static_cast<size_t>(cfg_.num_hidden_layers));
        for (int i = 0; i < cfg_.num_hidden_layers; ++i) {
            aila::memory::KvLayerSpec ls{};
            ls.kind = aila::memory::KvLayerKind::FullAttention;
            ls.kv_cap = max_seq_len_;
            specs.push_back(ls);
        }
        slotCfg.layout = aila::memory::KvSlotLayout(std::move(specs));
        slotManager_ = std::make_shared<aila::memory::BatchSlotManager>(std::move(slotCfg));
    }
    sessionOwner_ = std::make_shared<const SessionOwner>();
    AILA_LOG_INFO("[Qwen3] Model fully loaded and initialized (%s)", weight_tag);
    return true;
}

void Qwen3Backend::EmbedTokens(Context& ctx, const int* token_ids_device,
                               int count, Tensor& dst) {
    if (embed_mlx_.valid()) {
        embed_mlx_.embedding_lookup(ctx, token_ids_device, count, dst);
    } else {
        ops::embedding_lookup(ctx, *embed_weight_, token_ids_device, count, dst, hidden_size_);
    }
}

void Qwen3Backend::SetExecutionPolicy(const aila::ExecutionPolicy& policy) {
    policy_ = policy;
    has_explicit_policy_ = true;
    for (auto& layer : layers_) {
        layer.qkv_proj.ApplyPolicy(policy_);
        layer.o_proj.ApplyPolicy(policy_);
        layer.gate_up_proj.ApplyPolicy(policy_);
        layer.down_proj.ApplyPolicy(policy_);
    }
    lm_head_.ApplyPolicy(policy_);
    if (defaultSession_) {
        defaultSession_->InvalidateDecodeGraph();
    }
}

bool Qwen3Backend::CanUseDecodeGraph(const Session& session) const {
    if (!policy_.q3_decode_graph || policy_.q3_profile_decode) {
        return false;
    }
    if (aila::env::read_int("AILA_ATTN_DECODE_WINDOW", 0) > 0) {
        return false;
    }
    const bool has_embed = embed_mlx_.valid() ||
        (embed_weight_ && embed_weight_->valid() && embed_weight_->dtype() == aila::DType::bf16);
    if (!decoderPlan_ || !has_embed) {
        return false;
    }
    const bool lm_ok = !lm_head_.HasLora() && (lm_head_.IsMlxAffine()
        ? lm_head_.AsMlxAffine()->supports_decode_graph()
        : (lm_head_.IsBf16() && lm_head_.AsBf16()->gemv_weight().valid() &&
           lm_head_.AsBf16()->enable_bf16_gemv()));
    if (!buf_.logits.valid() || !buf_.rope_freq.valid() || !lm_ok) {
        return false;
    }
    if (layers_.empty() || session.cache_.quantized()) {
        return false;
    }
    if (cfg_.head_dim <= 0 || (cfg_.head_dim % 2) != 0 ||
        cfg_.num_attention_heads <= 0 || cfg_.num_key_value_heads <= 0 ||
        (cfg_.num_attention_heads % cfg_.num_key_value_heads) != 0) {
        return false;
    }
    auto proj_ok = [](const Projection& proj) -> bool {
        if (!proj.Valid() || proj.HasLora()) return false;
        if (proj.IsBf16()) {
            const Linear* lin = proj.AsBf16();
            return lin && lin->gemv_weight().valid() && lin->enable_bf16_gemv();
        }
        if (proj.IsNf4()) {
            const Bnb4BitLinear* nf4 = proj.AsNf4();
            return nf4 && nf4->supports_decode_graph() &&
                   nf4->packed_weight_tensor() && nf4->packed_weight_tensor()->valid() &&
                   nf4->absmax_f32_tensor().valid() &&
                   nf4->quant_map_tensor() && nf4->quant_map_tensor()->valid() &&
                   nf4->blocksize() > 0;
        }
        if (proj.IsMlxAffine()) {
            const MlxAffineLinear* mlx = proj.AsMlxAffine();
            return mlx && mlx->supports_decode_graph();
        }
        return false;
    };
    for (const auto& layer : layers_) {
        if (!layer.q_norm_weight || !layer.k_norm_weight ||
            !layer.post_attn_ln_weight ||
            !proj_ok(layer.qkv_proj) || !proj_ok(layer.o_proj) ||
            !proj_ok(layer.gate_up_proj) || !proj_ok(layer.down_proj)) {
            return false;
        }
    }
    return true;
}

bool Qwen3Backend::EnsureDecodeGraph(Context& ctx, Session& session) {
    auto aurex_ctx = ctx.aurex_shared();
    if (session.decodeGraph_ && session.graphAurexCtx_.get() == aurex_ctx.get()) {
        return true;
    }
    if (session.decodeGraph_) {
        session.InvalidateDecodeGraph();
    }

    try {
        const size_t est_bytes = std::max<size_t>(
            512 * 1024,
            static_cast<size_t>(8) *
                (static_cast<size_t>(2 * ff_dim_ + fused_qkv_dim_ + hidden_size_) * sizeof(bf16) + 256) +
                4096);
        const size_t host_bytes = (sizeof(Session::DecodeGraphHostBlock) + 63u) & ~size_t(63u);
        auto ws = aila::aurex_bridge::DecodeGraphWorkspace::Acquire(
            ctx, buf_.decode_graph_workspace, aurex_ctx, est_bytes, host_bytes);
        auto* arena = ws->arena.get();
        auto* token_id_dev = static_cast<int32_t*>(arena->allocate(sizeof(int32_t), 64));
        auto* host_block = ws->host_block->as<Session::DecodeGraphHostBlock>();
        new (host_block) Session::DecodeGraphHostBlock{};

        aurex::GraphBuilder gb(*aurex_ctx, *arena);
        const int H = hidden_size_;
        const int cap = session.cache_.max_length();

        auto tTokenId = gb.bind_external(
            aurex::TensorView::make_1d(token_id_dev, 1, aurex::DType::I32));
        auto tRopeFreq = gb.bind_external(
            aurex::TensorView::make_1d(buf_.rope_freq.data(), cfg_.head_dim / 2, aurex::DType::F32));
        auto tInitNorm = gb.bind_external(
            aurex::TensorView::make_1d(decoderPlan_->initialNormWeight->data(), H, aurex::DType::BF16));

        auto record_proj = [&](const Projection& proj, aurex::TensorId x,
                               aurex::TensorId out = {}) -> aurex::TensorId {
            if (proj.IsBf16()) {
                const Linear* lin = proj.AsBf16();
                auto tW = gb.bind_external(aurex::TensorView::make_2d(
                    const_cast<void*>(lin->gemv_weight().data()),
                    proj.OutFeatures(), proj.InFeatures(), aurex::DType::BF16));
                return gb.gemv_bf16(tW, x, out);
            }
            if (proj.IsMlxAffine()) {
                const MlxAffineLinear* mlx = proj.AsMlxAffine();
                auto tW = gb.bind_external(aila::aurex_bridge::to_tensor_view(
                    *const_cast<Tensor*>(mlx->packed_weight_tensor())));
                auto tS = gb.bind_external(aila::aurex_bridge::to_tensor_view(
                    *const_cast<Tensor*>(mlx->scales_tensor())));
                auto tB = gb.bind_external(aila::aurex_bridge::to_tensor_view(
                    *const_cast<Tensor*>(mlx->biases_tensor())));
                return gb.gemv_mlx_affine_bf16(tW, tS, tB, x, mlx->bits(), mlx->group_size(), out);
            }
            const Bnb4BitLinear* nf4 = proj.AsNf4();
            const int bs = nf4->blocksize();
            auto tWp = gb.bind_external(aurex::TensorView::make_2d(
                const_cast<void*>(nf4->packed_weight_tensor()->data()),
                proj.OutFeatures(), proj.InFeatures() / 2, aurex::DType::U8));
            auto tAbs = gb.bind_external(aurex::TensorView::make_2d(
                const_cast<void*>(nf4->absmax_f32_tensor().data()),
                proj.OutFeatures(), proj.InFeatures() / bs, aurex::DType::F32));
            auto tQmap = gb.bind_external(aurex::TensorView::make_1d(
                const_cast<void*>(nf4->quant_map_tensor()->data()), 16, aurex::DType::F32));
            return gb.gemv_nf4_bf16(tWp, tAbs, x, bs, tQmap, out);
        };

        aurex::TensorId tHidden;
        if (embed_mlx_.valid()) {
            auto tEW = gb.bind_external(aila::aurex_bridge::to_tensor_view(
                *const_cast<Tensor*>(embed_mlx_.packed_weight_tensor())));
            auto tES = gb.bind_external(aila::aurex_bridge::to_tensor_view(
                *const_cast<Tensor*>(embed_mlx_.scales_tensor())));
            auto tEB = gb.bind_external(aila::aurex_bridge::to_tensor_view(
                *const_cast<Tensor*>(embed_mlx_.biases_tensor())));
            tHidden = gb.embedding_lookup_mlx_affine_bf16(
                tEW, tES, tEB, tTokenId, embed_mlx_.bits(), embed_mlx_.group_size());
        } else {
            auto tEmbed = gb.bind_external(
                aurex::TensorView::make_2d(embed_weight_->data(), cfg_.vocab_size, H, aurex::DType::BF16));
            tHidden = gb.embedding_lookup_bf16(tEmbed, tTokenId);
        }
        auto tNormed = gb.rmsnorm_bf16(tHidden, tInitNorm, cfg_.rms_norm_eps);

        for (const auto& plan : decoderPlan_->layers) {
            auto& layer = *plan.layer;
            auto& kCache = session.cache_.k_cache(plan.cacheIndex);
            auto& vCache = session.cache_.v_cache(plan.cacheIndex);

            auto tKCache = gb.bind_external(aurex::TensorView::make_3d(
                kCache.data(), cfg_.num_key_value_heads, cap, cfg_.head_dim, aurex::DType::BF16));
            auto tVCache = gb.bind_external(aurex::TensorView::make_3d(
                vCache.data(), cfg_.num_key_value_heads, cap, cfg_.head_dim, aurex::DType::BF16));
            auto tQNorm = gb.bind_external(aurex::TensorView::make_1d(
                layer.q_norm_weight->data(), cfg_.head_dim, aurex::DType::BF16));
            auto tKNorm = gb.bind_external(aurex::TensorView::make_1d(
                layer.k_norm_weight->data(), cfg_.head_dim, aurex::DType::BF16));
            auto tPostAttnNorm = gb.bind_external(aurex::TensorView::make_1d(
                layer.post_attn_ln_weight->data(), H, aurex::DType::BF16));
            auto tPostMlpNorm = gb.bind_external(aurex::TensorView::make_1d(
                plan.postMlpNormWeight->data(), H, aurex::DType::BF16));

            auto tQkv = record_proj(layer.qkv_proj, tNormed);
            auto tQ = gb.decode_prepare_qkv_bf16_ctrl(
                tQkv, tQNorm, tKNorm, tRopeFreq, tKCache, tVCache,
                cfg_.num_attention_heads, cfg_.num_key_value_heads,
                cfg_.head_dim, cfg_.rms_norm_eps);
            auto tAttnOut = gb.sdpa_decode_bf16_ctrl(
                tQ, tKCache, tVCache,
                cfg_.num_attention_heads, cfg_.num_key_value_heads, cap, 0.0f);
            auto tO = record_proj(layer.o_proj, tAttnOut);
            tNormed = gb.fused_add_rmsnorm_bf16(
                tHidden, tO, tPostAttnNorm, cfg_.rms_norm_eps, tHidden);

            aurex::TensorId tAct;
            if (layer.gate_up_proj.IsNf4()) {
                const Bnb4BitLinear* nf4 = layer.gate_up_proj.AsNf4();
                const int bs = nf4->blocksize();
                auto tWp = gb.bind_external(aurex::TensorView::make_2d(
                    const_cast<void*>(nf4->packed_weight_tensor()->data()),
                    layer.gate_up_proj.OutFeatures(), layer.gate_up_proj.InFeatures() / 2,
                    aurex::DType::U8));
                auto tAbs = gb.bind_external(aurex::TensorView::make_2d(
                    const_cast<void*>(nf4->absmax_f32_tensor().data()),
                    layer.gate_up_proj.OutFeatures(), layer.gate_up_proj.InFeatures() / bs,
                    aurex::DType::F32));
                auto tQmap = gb.bind_external(aurex::TensorView::make_1d(
                    const_cast<void*>(nf4->quant_map_tensor()->data()), 16, aurex::DType::F32));
                tAct = gb.gemv_nf4_gate_up_swiglu_bf16(tWp, tAbs, tNormed, bs, tQmap);
            } else if (layer.gate_up_proj.IsMlxAffine()) {
                const MlxAffineLinear* mlx = layer.gate_up_proj.AsMlxAffine();
                auto tW = gb.bind_external(aila::aurex_bridge::to_tensor_view(
                    *const_cast<Tensor*>(mlx->packed_weight_tensor())));
                auto tS = gb.bind_external(aila::aurex_bridge::to_tensor_view(
                    *const_cast<Tensor*>(mlx->scales_tensor())));
                auto tB = gb.bind_external(aila::aurex_bridge::to_tensor_view(
                    *const_cast<Tensor*>(mlx->biases_tensor())));
                tAct = gb.gemv_mlx_affine_gate_up_swiglu_bf16(
                    tW, tS, tB, tNormed, mlx->bits(), mlx->group_size());
            } else {
                auto tGateUp = record_proj(layer.gate_up_proj, tNormed);
                tAct = gb.fused_gate_up_swiglu_bf16(tGateUp);
            }
            auto tDown = record_proj(layer.down_proj, tAct);
            tNormed = gb.fused_add_rmsnorm_bf16(
                tHidden, tDown, tPostMlpNorm, cfg_.rms_norm_eps, tHidden);
        }

        auto tLogits = gb.bind_external(aurex::TensorView::make_2d(
            buf_.logits.data(), 1, cfg_.vocab_size, aurex::DType::BF16));
        record_proj(lm_head_, tNormed, tLogits);
        gb.argmax_bf16(tLogits, {}, &host_block->argmax_out);
        const bool has_argmax = true;

        auto exec = gb.compile(/*enable_fusion=*/true, /*enable_tier3_jit=*/false);

#if defined(AILA_HAS_LEVEL_ZERO)
        ze_command_list_handle_t ctrl_cl = nullptr;
        struct CtrlClGuard {
            ze_command_list_handle_t& cl;
            bool active = true;
            ~CtrlClGuard() {
                if (active && cl) {
                    (void)zeCommandListDestroy(cl);
                    cl = nullptr;
                }
            }
        } ctrl_cl_guard{ctrl_cl, true};

        if (exec.device_control_ptr() != nullptr) {
            ze_command_list_desc_t cl_desc{
                ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC, nullptr, aurex_ctx->compute_ordinal(), 0};
            if (zeCommandListCreate(aurex_ctx->ze_context(), aurex_ctx->ze_device(),
                                    &cl_desc, &ctrl_cl) != ZE_RESULT_SUCCESS) {
                throw std::runtime_error("EnsureDecodeGraph: zeCommandListCreate(ctrl) failed");
            }
            if (zeCommandListAppendMemoryCopy(ctrl_cl, exec.device_control_ptr(), &host_block->ctrl,
                                              sizeof(aurex::GraphControl), nullptr, 0, nullptr) != ZE_RESULT_SUCCESS) {
                throw std::runtime_error("EnsureDecodeGraph: ctrl H2D append failed");
            }
            if (token_id_dev != nullptr) {
                if (zeCommandListAppendMemoryCopy(ctrl_cl, token_id_dev, &host_block->token_id,
                                                  sizeof(int32_t), nullptr, 0, nullptr) != ZE_RESULT_SUCCESS) {
                    throw std::runtime_error("EnsureDecodeGraph: token_id H2D append failed");
                }
            }
            if (zeCommandListAppendBarrier(ctrl_cl, nullptr, 0, nullptr) != ZE_RESULT_SUCCESS) {
                throw std::runtime_error("EnsureDecodeGraph: ctrl barrier append failed");
            }
            if (zeCommandListClose(ctrl_cl) != ZE_RESULT_SUCCESS) {
                throw std::runtime_error("EnsureDecodeGraph: zeCommandListClose(ctrl) failed");
            }
        }
#endif

        const auto& st = exec.stats();
        AILA_LOG_INFO("[Qwen3] Compiled Aurex decode graph (%s%s): ops=%zu kernels=%zu arena=%.1fKB compile=%.2fms",
                      is_mlx_ ? "mlx_affine" : (is_nf4_ ? "nf4" : "bf16"),
                      has_argmax ? "+argmax" : "",
                      st.recorded_ops, st.lowered_kernels,
                      st.arena_bytes_used / 1024.0, st.compile_us / 1000.0);

        session.graphAurexCtx_ = std::move(aurex_ctx);
        session.decodeGraphWorkspace_ = std::move(ws);
        session.graphTokenIdDev_ = token_id_dev;
        session.graphHostBlock_ = host_block;
        session.graphHasArgmax_ = has_argmax;
        session.graphNeedsSyclSync_ = true;
        session.decodeGraph_ = std::make_unique<aurex::ExecutableGraph>(std::move(exec));
#if defined(AILA_HAS_LEVEL_ZERO)
        session.graphCtrlCmdList_ = ctrl_cl;
        ctrl_cl_guard.active = false;
#endif
        return true;
    } catch (const std::exception& e) {
        AILA_LOG_WARN("[Qwen3] Aurex decode graph compilation failed; falling back to eager: %s", e.what());
        session.InvalidateDecodeGraph();
        return false;
    }
}

void Qwen3Backend::BuildDecoderPlan() {
    auto plan = std::make_unique<DecoderPlan>();
    plan->initialNormWeight = layers_.front().input_ln_weight;
    plan->layers.reserve(layers_.size());
    for (size_t i = 0; i < layers_.size(); ++i) {
        // Preserve the existing cross-layer residual + input-norm fusion.
        // layers_ is never resized after binding its fused linear weights.
        Tensor* postMlpNorm = i + 1 < layers_.size()
            ? layers_[i + 1].input_ln_weight : final_norm_weight_;
        plan->layers.push_back({&layers_[i], postMlpNorm, static_cast<int>(i)});
    }
    decoderPlan_ = std::move(plan);
}

void Qwen3Backend::ExecuteLayer(const LayerPlan& plan,
                                const LayerExecution& execution) {
    auto& ctx = execution.context;
    auto& buf = execution.buffers;
    auto& linearScratch = execution.linearScratch;
    auto& layer = *plan.layer;
    const auto& time_stage = execution.profiler;
    const int seq_len = execution.tokenCount;
    const int start_pos = execution.startPosition;
    const bool decode = execution.phase == ExecutionPhase::Decode;
    const int H = hidden_size_;
    const int QD = q_dim_;
    const int KVD = kv_dim_;
    const int FF = ff_dim_;
    Tensor q_decode_view;
    Tensor* q_for_attn = &buf.q;

    // Entry: hidden carries the residual stream; normed is this layer's
    // normalized input. Exit: normed is prepared for the next layer / LM head.
    if (decode) {
        time_stage(ProfileStage::FullQkvProj, [&] {
            layer.qkv_proj.Forward(ctx, linearScratch, buf.normed, buf.qkv, 1);
        });
        bf16* qkv_ptr = static_cast<bf16*>(buf.qkv.data());
        q_decode_view = Tensor::view(ctx, qkv_ptr, {1, (int64_t)QD});
        Tensor k_view = Tensor::view(ctx, qkv_ptr + QD, {1, (int64_t)KVD});
        Tensor v_view = Tensor::view(ctx, qkv_ptr + QD + KVD, {1, (int64_t)KVD});
        q_for_attn = &q_decode_view;

        time_stage(ProfileStage::QkNormRope, [&] {
            ops::decode_prepare_qkv(ctx, q_decode_view, k_view, v_view, buf.rope_freq,
                                    *layer.q_norm_weight, *layer.k_norm_weight,
                                    execution.keyCache, execution.valueCache,
                                    start_pos,
                                    cfg_.num_attention_heads, cfg_.num_key_value_heads,
                                    cfg_.head_dim, cfg_.rms_norm_eps, cfg_.rope_theta);
        });
    } else {
        time_stage(ProfileStage::FullQkvProj, [&] {
            layer.qkv_proj.Forward(ctx, linearScratch, buf.normed, buf.qkv, seq_len);
        });
        time_stage(ProfileStage::FullSplit, [&] {
            ops::split_qkv(ctx, buf.qkv, buf.q, buf.k, buf.v, seq_len, QD, KVD);
        });

        time_stage(ProfileStage::QkNormRope, [&] {
            ops::head_rms_norm(ctx, buf.q, *layer.q_norm_weight,
                               cfg_.rms_norm_eps, seq_len,
                               cfg_.num_attention_heads, cfg_.head_dim);
            ops::head_rms_norm(ctx, buf.k, *layer.k_norm_weight,
                               cfg_.rms_norm_eps, seq_len,
                               cfg_.num_key_value_heads, cfg_.head_dim);

            ops::apply_rope(ctx, buf.q, buf.k, seq_len, start_pos,
                            cfg_.num_attention_heads, cfg_.num_key_value_heads,
                            cfg_.head_dim, cfg_.rope_theta);
        });

        time_stage(ProfileStage::KvCache, [&] {
            ops::copy_to_cache(ctx, buf.k, execution.keyCache,
                               seq_len, start_pos,
                               cfg_.num_key_value_heads, cfg_.head_dim,
                               execution.cacheCapacity);
            ops::copy_to_cache(ctx, buf.v, execution.valueCache,
                               seq_len, start_pos,
                               cfg_.num_key_value_heads, cfg_.head_dim,
                               execution.cacheCapacity);
        });
    }

    time_stage(ProfileStage::Attention, [&] {
        if (decode) {
            ops::attention_decode(ctx, *q_for_attn, execution.keyCache, execution.valueCache,
                                  buf.attn_out, buf.decode_scores,
                                  cfg_.num_attention_heads, cfg_.num_key_value_heads,
                                  cfg_.head_dim, execution.cachedLength,
                                  &buf.decode_attn_partials);
        } else if (start_pos == 0) {
            ops::attention_prefill(ctx, buf.q, buf.k, buf.v,
                                   buf.attn_out, buf.scores,
                                   seq_len,
                                   cfg_.num_attention_heads, cfg_.num_key_value_heads,
                                   cfg_.head_dim);
        } else {
            ops::attention_prefill_cached(ctx, buf.q,
                                          execution.keyCache, execution.valueCache,
                                          buf.attn_out, buf.incr_scores,
                                          seq_len, start_pos,
                                          cfg_.num_attention_heads, cfg_.num_key_value_heads,
                                          cfg_.head_dim, execution.cacheCapacity);
        }
    });

    time_stage(ProfileStage::OProj, [&] {
        layer.o_proj.Forward(ctx, linearScratch, buf.attn_out, buf.gate, seq_len);
    });

    time_stage(ProfileStage::PostAttnNorm, [&] {
        ops::fused_add_rms_norm(ctx, buf.hidden, buf.gate,
                                *layer.post_attn_ln_weight, cfg_.rms_norm_eps,
                                buf.normed, seq_len, H);
    });

    if (decode) {
        bool fused_ok = false;
        time_stage(ProfileStage::FfnProj, [&] {
            fused_ok = layer.gate_up_proj.TryForwardSwiGLU(
                ctx, buf.normed, buf.gate, FF, 1);
        });
        if (fused_ok) {
            time_stage(ProfileStage::FfnAct, [&] {});
        } else {
            time_stage(ProfileStage::FfnProj, [&] {
                layer.gate_up_proj.Forward(ctx, linearScratch, buf.normed, buf.gate_up, 1);
            });
            time_stage(ProfileStage::FfnAct, [&] {
                ops::fused_gate_up_swiglu(ctx, buf.gate_up, buf.gate, FF);
            });
        }
    } else {
        bool fused_ok = false;
        time_stage(ProfileStage::FfnProj, [&] {
            fused_ok = layer.gate_up_proj.TryForwardSwiGLU(
                ctx, buf.normed, buf.gate, FF, seq_len);
        });
        if (fused_ok) {
            time_stage(ProfileStage::FfnAct, [&] {});
        } else {
            time_stage(ProfileStage::FfnProj, [&] {
                layer.gate_up_proj.Forward(ctx, linearScratch, buf.normed, buf.gate_up, seq_len);
            });
            time_stage(ProfileStage::FfnAct, [&] {
                ops::split_gate_up(ctx, buf.gate_up, buf.gate, buf.up, seq_len, FF);
                ops::swiglu(ctx, buf.gate, buf.up, buf.gate, seq_len * FF);
            });
        }
    }

    time_stage(ProfileStage::DownProj, [&] {
        layer.down_proj.Forward(ctx, linearScratch, buf.gate, buf.up, seq_len);
    });

    time_stage(ProfileStage::PostMlpNorm, [&] {
        ops::fused_add_rms_norm(ctx, buf.hidden, buf.up,
                                *plan.postMlpNormWeight, cfg_.rms_norm_eps,
                                buf.normed, seq_len, H);
    });
}

Tensor& Qwen3Backend::forward(Context& ctx, const int* token_ids_device, int seq_len) {
    if (seq_len <= 0 || !token_ids_device) {
        throw std::invalid_argument("Qwen3Backend::forward: token IDs must be non-null and seq_len positive");
    }
    if (!defaultSession_) defaultSession_ = CreateSessionImpl(ctx);
    return Forward(ctx, *defaultSession_, token_ids_device, seq_len);
}

Tensor& Qwen3Backend::forward(Context& ctx, const int* token_ids_device, int seq_len,
                              const ForwardOptions& options) {
    if (seq_len <= 0 || !token_ids_device) {
        throw std::invalid_argument("Qwen3Backend::forward: token IDs must be non-null and seq_len positive");
    }
    if (!defaultSession_) defaultSession_ = CreateSessionImpl(ctx);
    return Forward(ctx, *defaultSession_, token_ids_device, seq_len, options);
}

bool Qwen3Backend::SupportsDecodeBatch() const noexcept {
    return decoderPlan_ && !policy_.q3_profile_decode;
}

Tensor& Qwen3Backend::ForwardDecodeBatch(
    Context& ctx, const std::vector<Session*>& sessions, const int* deviceTokenIds) {
    if (!sessionOwner_ || !slotManager_) {
        throw std::logic_error("Qwen3Backend::ForwardDecodeBatch: model is not loaded");
    }
    if (sessions.empty() || sessions.size() > aila::memory::kMaxBatchDecodeRows) {
        throw std::invalid_argument("Qwen3Backend::ForwardDecodeBatch: batch size must be 1..4");
    }
    if (!deviceTokenIds) {
        throw std::invalid_argument("Qwen3Backend::ForwardDecodeBatch: token IDs must be non-null");
    }
    if (&ctx != context_) {
        throw std::invalid_argument("Qwen3Backend::ForwardDecodeBatch: context does not match the loaded model");
    }

    const int batchSize = static_cast<int>(sessions.size());
    std::array<aila::memory::BatchSlotHandle, aila::memory::kMaxBatchDecodeRows> handles{};
    for (int row = 0; row < batchSize; ++row) {
        if (!sessions[row]) {
            throw std::invalid_argument("Qwen3Backend::ForwardDecodeBatch: Session must be non-null");
        }
        ValidateSession(*sessions[row]);
        handles[static_cast<size_t>(row)] = sessions[row]->slotHandle_;
    }
    const auto prepared = slotManager_->PrepareBatch(handles.data(), static_cast<size_t>(batchSize));
    if (batchSize == 1) {
        return Forward(ctx, *sessions.front(), deviceTokenIds, 1);
    }
    if (!SupportsDecodeBatch()) {
        throw std::invalid_argument("Qwen3 decode profiling configuration requires the original single-sequence path");
    }

    ctx.clear_precomputed_argmax();
    syclQueueDirtyForGraph_ = true;
    for (auto* session : sessions) {
        session->graphNeedsSyclSync_ = true;
    }

    // Reserve the row workspace before touching any Session's KV. These
    // tensors contain dense logical rows even when their allocation's second
    // dimension is larger than the width of the current projection.
    ensure_runtime_buffers(ctx, batchSize);
    if (!buf_.decode_batch_logits.valid()) {
        buf_.decode_batch_logits = Tensor::allocate(
            ctx, {4, static_cast<int64_t>(cfg_.vocab_size)});
    }
    decodeBatchLogitsView_ = Tensor::view(
        ctx, buf_.decode_batch_logits.data(),
        {batchSize, static_cast<int64_t>(cfg_.vocab_size)}, buf_.decode_batch_logits.dtype());

    auto row_view = [&](Tensor& tensor, int row, int width) {
        auto* pointer = tensor.data_as<bf16>() + static_cast<size_t>(row) * width;
        return Tensor::view(ctx, pointer, {1, static_cast<int64_t>(width)}, tensor.dtype());
    };
    auto normalize_rows = [&](Tensor& input, Tensor& weight, Tensor& output) {
        ops::rms_norm_decode_rows(ctx, input, weight, cfg_.rms_norm_eps, output, batchSize, hidden_size_);
    };
    auto add_normalize_rows = [&](Tensor& input, Tensor& residual, Tensor& weight, Tensor& output) {
        ops::fused_add_rms_norm_decode_rows(ctx, input, residual, weight, cfg_.rms_norm_eps,
                                            output, batchSize, hidden_size_);
    };

    EmbedTokens(ctx, deviceTokenIds, batchSize, buf_.hidden);
    normalize_rows(buf_.hidden, *decoderPlan_->initialNormWeight, buf_.normed);

    for (const auto& plan : decoderPlan_->layers) {
        auto& layer = *plan.layer;
        layer.qkv_proj.ForwardDecodeRows(ctx, linear_scratch_, buf_.normed, buf_.qkv, batchSize);
        ops::DecodePrepareQkvRow prepareRows[4];
        ops::DecodeRowGeometry attentionRows[4];
        const int maxAttentionLen = prepared.max_attention_len;
        for (int row = 0; row < batchSize; ++row) {
            const auto& rowMeta = prepared.rows[static_cast<size_t>(row)];
            auto& cache = sessions[row]->cache_;
            auto& keyCache = cache.k_cache(plan.cacheIndex);
            auto& valueCache = cache.v_cache(plan.cacheIndex);
            prepareRows[row].k_cache = &keyCache;
            prepareRows[row].v_cache = &valueCache;
            prepareRows[row].start_pos = rowMeta.position;
            attentionRows[row].k_cache = &keyCache;
            attentionRows[row].v_cache = &valueCache;
            attentionRows[row].cached_len = rowMeta.next_position;
        }
        bool allRowsUseAurex = true;
        for (int row = 0; row < batchSize; ++row) {
            if (!CanUseDecodeGraph(*sessions[row])) {
                allRowsUseAurex = false;
                break;
            }
        }
        if (allRowsUseAurex) {
            const auto qn_view = aurex::TensorView::make_1d(
                layer.q_norm_weight->data(), cfg_.head_dim, aurex::DType::BF16);
            const auto kn_view = aurex::TensorView::make_1d(
                layer.k_norm_weight->data(), cfg_.head_dim, aurex::DType::BF16);
            const auto rf_view = aurex::TensorView::make_1d(
                buf_.rope_freq.data(), cfg_.head_dim / 2, aurex::DType::F32);
            for (int row = 0; row < batchSize; ++row) {
                auto* q_ptr = buf_.qkv.data_as<bf16>() + static_cast<size_t>(row) * fused_qkv_dim_;
                auto* o_ptr = buf_.attn_out.data_as<bf16>() + static_cast<size_t>(row) * q_dim_;
                auto& cache = sessions[row]->cache_;
                auto& kCache = cache.k_cache(plan.cacheIndex);
                auto& vCache = cache.v_cache(plan.cacheIndex);
                const auto qkv_view = aurex::TensorView::make_2d(
                    q_ptr, 1, fused_qkv_dim_, aurex::DType::BF16);
                const auto q_view = aurex::TensorView::make_2d(
                    q_ptr, 1, q_dim_, aurex::DType::BF16);
                const auto k_view = aurex::TensorView::make_3d(
                    kCache.data(), cfg_.num_key_value_heads, cache.max_length(),
                    cfg_.head_dim, aurex::DType::BF16);
                const auto v_view = aurex::TensorView::make_3d(
                    vCache.data(), cfg_.num_key_value_heads, cache.max_length(),
                    cfg_.head_dim, aurex::DType::BF16);
                const auto o_view = aurex::TensorView::make_2d(
                    o_ptr, 1, q_dim_, aurex::DType::BF16);
                const auto& rowMeta = prepared.rows[static_cast<size_t>(row)];
                aurex::decode_prepare_qkv_bf16(
                    ctx.aurex(), qkv_view, qn_view, kn_view, rf_view,
                    k_view, v_view, q_view, rowMeta.position,
                    cfg_.num_attention_heads, cfg_.num_key_value_heads,
                    cfg_.head_dim, cfg_.rms_norm_eps);
                aurex::sdpa_decode_bf16(ctx.aurex(), q_view, k_view, v_view, o_view,
                                        cfg_.num_attention_heads, cfg_.num_key_value_heads,
                                        rowMeta.next_position, cache.max_length());
            }
        } else {
            ops::decode_prepare_qkv_rows(ctx, buf_.qkv, fused_qkv_dim_, buf_.rope_freq,
                                         *layer.q_norm_weight, *layer.k_norm_weight,
                                         prepareRows, batchSize,
                                         cfg_.num_attention_heads, cfg_.num_key_value_heads,
                                         cfg_.head_dim, cfg_.rms_norm_eps, cfg_.rope_theta);
            ops::attention_decode_rows(ctx, buf_.qkv, fused_qkv_dim_, buf_.attn_out,
                                       buf_.decode_scores, attentionRows, batchSize,
                                       cfg_.num_attention_heads, cfg_.num_key_value_heads,
                                       cfg_.head_dim, maxAttentionLen,
                                       &buf_.decode_attn_partials);
        }

        layer.o_proj.ForwardDecodeRows(ctx, linear_scratch_, buf_.attn_out, buf_.gate, batchSize);
        add_normalize_rows(buf_.hidden, buf_.gate, *layer.post_attn_ln_weight, buf_.normed);
        // Multi-row fused gate+up+SwiGLU reuses weight reads once across
        // all batch rows (NF4) while falling back cleanly for BF16/LoRA.
        if (!layer.gate_up_proj.TryForwardSwiGLU(
                ctx, buf_.normed, buf_.gate, ff_dim_, batchSize)) {
            for (int row = 0; row < batchSize; ++row) {
                auto normalized = row_view(buf_.normed, row, hidden_size_);
                auto gate = row_view(buf_.gate, row, ff_dim_);
                auto gateUp = row_view(buf_.gate_up, row, 2 * ff_dim_);
                layer.gate_up_proj.Forward(ctx, linear_scratch_, normalized, gateUp, 1);
                ops::fused_gate_up_swiglu(ctx, gateUp, gate, ff_dim_);
            }
        }
        layer.down_proj.ForwardDecodeRows(ctx, linear_scratch_, buf_.gate, buf_.up, batchSize);
        add_normalize_rows(buf_.hidden, buf_.up, *plan.postMlpNormWeight, buf_.normed);
    }

    // Batched LM head reads the vocabulary matrix once across all sequences
    // while keeping every row's single-row GEMV reduction order.
    lm_head_.ForwardDecodeRows(ctx, linear_scratch_, buf_.normed, buf_.decode_batch_logits, batchSize);
    // Publish logical lengths only after every row's complete forward has
    // been submitted. The caller drains/handles asynchronous device failures.
    for (auto* session : sessions) session->cache_.advance(1);
    slotManager_->CommitBatch(prepared);
    return decodeBatchLogitsView_;
}

Tensor& Qwen3Backend::Forward(Context& ctx, Session& session,
                              const int* token_ids_device, int seq_len,
                              const ForwardOptions& options) {
    return Forward(ctx, session, token_ids_device, seq_len, options.host_token_ids);
}

Tensor& Qwen3Backend::Forward(Context& ctx, Session& session,
                              const int* token_ids_device, int seq_len,
                              const int* host_token_ids) {
    ctx.clear_precomputed_argmax();
    ValidateSession(session);
    if (&ctx != context_) {
        throw std::invalid_argument("Qwen3Backend::Forward: context does not match the loaded model");
    }
    if (seq_len <= 0) {
        throw std::invalid_argument("Qwen3Backend::Forward: seq_len must be positive");
    }
    if (!token_ids_device) {
        throw std::invalid_argument("Qwen3Backend::Forward: token IDs must be non-null");
    }

    auto& kvCache = session.cache_;
    const int start_pos = kvCache.current_length();
    // Subtract before adding to reject oversized counts without signed overflow.
    if (seq_len > session.Capacity() - start_pos) {
        throw std::invalid_argument("Qwen3Backend::Forward: context window exceeded (start_pos=" +
                                    std::to_string(start_pos) + ", seq_len=" +
                                    std::to_string(seq_len) + ", capacity=" +
                                    std::to_string(session.Capacity()) + ")");
    }
    const int cached_len = start_pos + seq_len;

    if (seq_len == 1 && CanUseDecodeGraph(session) && EnsureDecodeGraph(ctx, session)) {
        aurex::GraphControl ctrl{};
        ctrl.step = start_pos;
        ctrl.seq_len = cached_len;
#if defined(AILA_HAS_LEVEL_ZERO)
        if (session.graphCtrlCmdList_ != nullptr && session.graphHostBlock_ != nullptr) {
            int token_id = 0;
            bool drained_sycl = false;
            if (host_token_ids != nullptr) {
                token_id = host_token_ids[0];
                ctx.clear_cached_device_token();
            } else if (!ctx.consume_cached_device_token(token_ids_device, &token_id)) {
                ctx.memcpy_d2h(&token_id, token_ids_device, sizeof(int));
                drained_sycl = true;
            }
            if (session.graphNeedsSyclSync_ || syclQueueDirtyForGraph_) {
                if (!drained_sycl) {
                    ctx.synchronize();
                }
            }
            if (token_id < 0 || token_id >= cfg_.vocab_size) {
                throw std::runtime_error("Qwen3Backend: token id " + std::to_string(token_id) +
                                         " outside vocabulary");
            }
            session.graphHostBlock_->token_id = token_id;
            session.graphHostBlock_->ctrl = ctrl;

            ze_command_list_handle_t cls[2] = {
                session.graphCtrlCmdList_,
                session.decodeGraph_->native_command_list()
            };
            const ze_result_t r_exec = zeCommandQueueExecuteCommandLists(
                session.graphAurexCtx_->ze_compute_queue(), 2, cls, nullptr);
            if (r_exec != ZE_RESULT_SUCCESS) {
                throw std::runtime_error("Qwen3Backend: L0 decode graph execute failed");
            }
            const ze_result_t r_sync = zeCommandQueueSynchronize(
                session.graphAurexCtx_->ze_compute_queue(), UINT64_MAX);
            if (r_sync != ZE_RESULT_SUCCESS) {
                throw std::runtime_error("Qwen3Backend: L0 decode graph sync failed");
            }
            session.graphNeedsSyclSync_ = false;
            syclQueueDirtyForGraph_ = false;
            if (session.graphHasArgmax_) {
                ctx.set_precomputed_argmax(
                    buf_.logits.data(), cfg_.vocab_size, session.graphHostBlock_->argmax_out);
            }
        } else
#endif
        {
            int token_id = 0;
            if (host_token_ids != nullptr) {
                token_id = host_token_ids[0];
                ctx.clear_cached_device_token();
                if (token_id < 0 || token_id >= cfg_.vocab_size) {
                    throw std::runtime_error("Qwen3Backend: token id " + std::to_string(token_id) +
                                             " outside vocabulary");
                }
                ctx.queue().memcpy(session.graphTokenIdDev_, &token_id, sizeof(int32_t));
            } else if (ctx.consume_cached_device_token(token_ids_device, &token_id)) {
                if (token_id < 0 || token_id >= cfg_.vocab_size) {
                    throw std::runtime_error("Qwen3Backend: token id " + std::to_string(token_id) +
                                             " outside vocabulary");
                }
                ctx.queue().memcpy(session.graphTokenIdDev_, &token_id, sizeof(int32_t));
            } else {
                ctx.queue().memcpy(session.graphTokenIdDev_, token_ids_device, sizeof(int32_t));
            }
            ctx.synchronize();
            session.decodeGraph_->update_control(ctrl);
            session.decodeGraph_->replay(/*sync=*/true);
            session.graphNeedsSyclSync_ = false;
            syclQueueDirtyForGraph_ = false;
            if (session.graphHasArgmax_ && session.graphHostBlock_ != nullptr) {
                ctx.set_precomputed_argmax(
                    buf_.logits.data(), cfg_.vocab_size, session.graphHostBlock_->argmax_out);
            }
        }
        kvCache.advance(1);
        slotManager_->SyncPosition(session.slotHandle_, kvCache.current_length());
        return buf_.logits;
    }

    session.graphNeedsSyclSync_ = true;
    syclQueueDirtyForGraph_ = true;

    const bool s_profile_decode = policy_.q3_profile_decode;
    const bool s_profile_prefill = policy_.q3_profile_prefill;
    const int s_decode_every = std::max(1, policy_.q3_profile_decode_every);
    const int s_prefill_every = std::max(1, policy_.q3_profile_prefill_every);
    const bool s_profile_host_only = policy_.q3_profile_host_only;
    const bool profile_decode = (seq_len == 1) && s_profile_decode;
    const bool profile_prefill = (seq_len > 1) && s_profile_prefill;
    const int profile_every = profile_decode ? s_decode_every : s_prefill_every;
    const bool profile_enabled = profile_decode || profile_prefill;
    std::array<double, static_cast<size_t>(ProfileStage::Count)> stage_ms{};
    const bool profile_host_only = profile_enabled && s_profile_host_only;
    const StageProfiler time_stage{ctx, stage_ms, profile_enabled, profile_host_only};

    const int H = hidden_size_;
    ensure_runtime_buffers(ctx, seq_len);
    if (seq_len > 1) {
        if (start_pos == 0) {
            ensure_prefill_scores(ctx, seq_len);
        } else {
            ensure_incr_prefill_scores(ctx, seq_len, start_pos + seq_len);
        }
    }

    time_stage(ProfileStage::EmbedNorm, [&] {
        // 1. Embedding lookup
        EmbedTokens(ctx, token_ids_device, seq_len, buf_.hidden);

        // 2. Initial norm for the first layer
        ops::rms_norm(ctx, buf_.hidden, *decoderPlan_->initialNormWeight,
                      cfg_.rms_norm_eps, buf_.normed, seq_len, H);
    });

    // A single-token prompt retains the existing decode kernel fast path.
    const auto phase = seq_len == 1 ? ExecutionPhase::Decode : ExecutionPhase::Prefill;
    for (const auto& layerPlan : decoderPlan_->layers) {
        const LayerExecution execution{
            ctx, buf_, linear_scratch_, phase, start_pos, seq_len, cached_len,
            kvCache.k_cache(layerPlan.cacheIndex), kvCache.v_cache(layerPlan.cacheIndex),
            kvCache.max_length(), time_stage
        };
        ExecuteLayer(layerPlan, execution);
    }

    time_stage(ProfileStage::LmHead, [&] {
        // LM Head: logits for the last token only
        if (seq_len > 1) {
            bf16* last_token_ptr = static_cast<bf16*>(buf_.normed.data()) + (seq_len - 1) * H;
            Tensor last_hidden = Tensor::view(ctx, last_token_ptr, {1, (int64_t)H});
            lm_head_.Forward(ctx, linear_scratch_, last_hidden, buf_.logits, 1);
        } else {
            lm_head_.Forward(ctx, linear_scratch_, buf_.normed, buf_.logits, 1);
        }
    });

    kvCache.advance(seq_len);
    slotManager_->SyncPosition(session.slotHandle_, kvCache.current_length());

    if (profile_enabled) {
        static StageProfileTotals decode_totals;
        static StageProfileTotals prefill_totals;
        StageProfileTotals& totals = profile_decode ? decode_totals : prefill_totals;
        for (size_t i = 0; i < stage_ms.size(); ++i) {
            totals.stage_ms[i] += stage_ms[i];
        }
        totals.calls += 1;
        totals.tokens += profile_decode ? 1 : seq_len;

        if (totals.calls >= profile_every) {
            auto avg = [&](ProfileStage stage) {
                return totals.stage_ms[static_cast<size_t>(stage)] /
                       static_cast<double>(std::max(1, totals.calls));
            };
            double total_ms = 0.0;
            for (double v : totals.stage_ms) total_ms += v;
            const char* tag = profile_decode ? "[Q3DecodeProfile]" : "[Q3PrefillProfile]";
            AILA_LOG_INFO(
                "%s tokens=%d total=%.3f embed=%.3f full_qkv=%.3f full_split=%.3f qk_rope=%.3f "
                "kv_copy=%.3f attn=%.3f o_proj=%.3f post_attn=%.3f ffn_proj=%.3f ffn_act=%.3f "
                "down=%.3f post_mlp=%.3f lm_head=%.3f",
                tag,
                totals.tokens,
                total_ms / static_cast<double>(std::max(1, totals.tokens)),
                avg(ProfileStage::EmbedNorm),
                avg(ProfileStage::FullQkvProj),
                avg(ProfileStage::FullSplit),
                avg(ProfileStage::QkNormRope),
                avg(ProfileStage::KvCache),
                avg(ProfileStage::Attention),
                avg(ProfileStage::OProj),
                avg(ProfileStage::PostAttnNorm),
                avg(ProfileStage::FfnProj),
                avg(ProfileStage::FfnAct),
                avg(ProfileStage::DownProj),
                avg(ProfileStage::PostMlpNorm),
                avg(ProfileStage::LmHead));
            totals.reset();
        }
    }

    return buf_.logits;
}

void Qwen3Backend::reset() {
    if (defaultSession_) Reset(*defaultSession_);
}

bool Qwen3Backend::truncate_kv_cache(int new_len) {
    if (new_len < 0) return false;
    // Keep the legacy no-op behavior when asked to truncate beyond the end.
    if (defaultSession_ && new_len < defaultSession_->CurrentLength()) {
        Truncate(*defaultSession_, new_len);
    }
    return true;
}

void Qwen3Backend::Reset(Session& session) {
    ValidateSession(session);
    session.cache_.reset();
    slotManager_->ResetSlot(session.slotHandle_);
    session.graphNeedsSyclSync_ = true;
}

int Qwen3Backend::Truncate(Session& session, int newLength) {
    ValidateSession(session);
    if (newLength < 0 || newLength > session.CurrentLength()) {
        throw std::invalid_argument("Qwen3Backend::Truncate: length must be between zero and the current length");
    }
    session.cache_.truncate(newLength);
    slotManager_->TruncateSlot(session.slotHandle_, session.CurrentLength());
    session.graphNeedsSyclSync_ = true;
    return session.CurrentLength();
}

bool Qwen3Backend::ValidateAndEstimateSessionMemory(
    const ModelSpec& spec, int& maxSeqLen, size_t maxRecurrentSnapshots,
    bool useInt8Kv, int& outVocabSize,
    aila::memory::SessionMemoryReservation& outReservation,
    std::string* errorMessage) const {
    (void)maxRecurrentSnapshots;
    (void)useInt8Kv;
    const auto& config = spec.qwen3;
    if (config.vocab_size <= 0 || config.hidden_size <= 0 ||
        config.num_attention_heads <= 0 || config.num_key_value_heads <= 0 ||
        config.num_attention_heads % config.num_key_value_heads != 0 ||
        config.max_position_embeddings <= 0) {
        if (errorMessage) *errorMessage = "Invalid Qwen3 model dimensions";
        return false;
    }
    maxSeqLen = std::min(maxSeqLen, config.max_position_embeddings);
    outReservation = aila::memory::qwen3_session_memory(config, maxSeqLen);
    outVocabSize = config.vocab_size;
    return true;
}

Tensor& Qwen3Backend::ForwardDecodeBatchSessions(
    Context& ctx, const std::vector<IBackendSession*>& sessions,
    const int* tokenIdsDevice, const int* hostTokenIds,
    bool skipLogitsD2DIfL0Argmax) {
    (void)hostTokenIds;
    (void)skipLogitsD2DIfL0Argmax;
    std::vector<Session*> typed;
    typed.reserve(sessions.size());
    for (auto* s : sessions) {
        typed.push_back(static_cast<Session*>(s));
    }
    return ForwardDecodeBatch(ctx, typed, tokenIdsDevice);
}

// ============================================================================
// IStateSnapshotCapability (Qwen3 Standard Transformer, Arbitrary Truncation)
// ============================================================================
namespace {
struct Qwen3SnapshotMainHeader {
    uint32_t num_layers;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t current_length;
    uint32_t quantized_kv;
    uint32_t elem_bytes;
    uint64_t reserved;
};
} // namespace

StateSnapshotDescriptor Qwen3Backend::DescribeStateSnapshot(const IBackendSession& baseSession) const {
    const auto& session = static_cast<const Session&>(baseSession);
    ValidateSession(session);
    StateSnapshotDescriptor desc;
    desc.supported = SupportsStateSnapshot();
    desc.supportsVisionMrope = false;
    desc.supportsPipelineParallel = false;
    desc.truncationMode = aila::state::StateTruncationMode::Arbitrary;
    desc.modelFamilyId = static_cast<uint32_t>(ModelFamily::Qwen3Dense);
    desc.familyCodecVersion = 1;
    desc.kvDtype = session.cache_.quantized()
        ? aila::state::StateKvDtype::Fp8E4M3
        : aila::state::StateKvDtype::Bf16;
    desc.numLayers = static_cast<uint32_t>(cfg_.num_hidden_layers);
    const size_t validToks = static_cast<size_t>(std::clamp(session.CurrentLength(), 0, session.Capacity()));
    const size_t elemBytes = session.cache_.quantized() ? 1u : sizeof(bf16);
    const size_t kvBytesPerLayer = size_t(2) * static_cast<size_t>(cfg_.num_key_value_heads) *
                                   validToks * static_cast<size_t>(cfg_.head_dim) * elemBytes;
    desc.estimatedPayloadBytes = sizeof(Qwen3SnapshotMainHeader) +
                                 static_cast<size_t>(cfg_.num_hidden_layers) * kvBytesPerLayer;
    return desc;
}

void Qwen3Backend::ExportModelSections(Context& ctx, IBackendSession& baseSession,
                                       aila::state::StateEnvelopeBuilder& builder) {
    auto& session = static_cast<Session&>(baseSession);
    ValidateSession(session);
    ctx.synchronize();

    const int validToks = std::clamp(session.CurrentLength(), 0, session.Capacity());
    const bool quantized = session.cache_.quantized();
    const size_t elemBytes = quantized ? 1u : sizeof(bf16);
    const size_t rowBytes = static_cast<size_t>(cfg_.head_dim) * elemBytes;
    const size_t headValidBytes = static_cast<size_t>(validToks) * rowBytes;
    const size_t headStrideBytes = static_cast<size_t>(session.Capacity()) * rowBytes;

    Qwen3SnapshotMainHeader hdr{};
    hdr.num_layers = static_cast<uint32_t>(cfg_.num_hidden_layers);
    hdr.num_kv_heads = static_cast<uint32_t>(cfg_.num_key_value_heads);
    hdr.head_dim = static_cast<uint32_t>(cfg_.head_dim);
    hdr.current_length = static_cast<uint32_t>(validToks);
    hdr.quantized_kv = quantized ? 1u : 0u;
    hdr.elem_bytes = static_cast<uint32_t>(elemBytes);

    builder.BeginSection(aila::state::StateSectionKind::MainLayerState);
    builder.WriteSectionPod(hdr);
    if (validToks > 0) {
        std::vector<uint8_t> headBuf(headValidBytes);
        for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
            const auto* kBase = static_cast<const uint8_t*>(session.cache_.k_cache(l).data());
            const auto* vBase = static_cast<const uint8_t*>(session.cache_.v_cache(l).data());
            for (int h = 0; h < cfg_.num_key_value_heads; ++h) {
                ctx.memcpy_d2h(headBuf.data(), kBase + static_cast<size_t>(h) * headStrideBytes, headValidBytes);
                builder.WriteSectionBytes(headBuf.data(), headValidBytes);
            }
            for (int h = 0; h < cfg_.num_key_value_heads; ++h) {
                ctx.memcpy_d2h(headBuf.data(), vBase + static_cast<size_t>(h) * headStrideBytes, headValidBytes);
                builder.WriteSectionBytes(headBuf.data(), headValidBytes);
            }
        }
    }
    builder.EndSection();
}

int Qwen3Backend::ImportModelSections(Context& ctx, IBackendSession& baseSession,
                                      const aila::state::StateEnvelopeReader& reader) {
    auto& session = static_cast<Session&>(baseSession);
    ValidateSession(session);
    const auto* sec = reader.FindSection(aila::state::StateSectionKind::MainLayerState);
    if (!sec || sec->storedBytes < sizeof(Qwen3SnapshotMainHeader)) {
        throw std::invalid_argument("Qwen3 snapshot missing MainLayerState section");
    }
    Qwen3SnapshotMainHeader hdr{};
    reader.ReadSectionSlice(*sec, 0, &hdr, sizeof(hdr));
    const bool quantized = session.cache_.quantized();
    const size_t elemBytes = quantized ? 1u : sizeof(bf16);
    if (hdr.num_layers != static_cast<uint32_t>(cfg_.num_hidden_layers) ||
        hdr.num_kv_heads != static_cast<uint32_t>(cfg_.num_key_value_heads) ||
        hdr.head_dim != static_cast<uint32_t>(cfg_.head_dim) ||
        hdr.quantized_kv != (quantized ? 1u : 0u) ||
        hdr.elem_bytes != static_cast<uint32_t>(elemBytes) ||
        hdr.current_length > static_cast<uint32_t>(session.Capacity())) {
        throw std::invalid_argument("Qwen3 snapshot geometry or quantization mismatch");
    }
    const size_t validToks = static_cast<size_t>(hdr.current_length);
    const size_t rowBytes = static_cast<size_t>(cfg_.head_dim) * elemBytes;
    const size_t headValidBytes = validToks * rowBytes;
    const size_t headStrideBytes = static_cast<size_t>(session.Capacity()) * rowBytes;
    const size_t expectedBytes = sizeof(hdr) +
        static_cast<size_t>(cfg_.num_hidden_layers) * size_t(2) *
        static_cast<size_t>(cfg_.num_key_value_heads) * headValidBytes;
    if (sec->storedBytes != expectedBytes) {
        throw std::invalid_argument("Qwen3 snapshot section byte length mismatch");
    }

    ctx.synchronize();
    session.InvalidateDecodeGraph();
    size_t offset = sizeof(hdr);
    if (validToks > 0) {
        const uint8_t* contiguous = reader.ContiguousSectionData(*sec);
        std::vector<uint8_t> headBuf;
        if (!contiguous) headBuf.resize(headValidBytes);
        for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
            auto* kBase = static_cast<uint8_t*>(session.cache_.k_cache(l).data());
            auto* vBase = static_cast<uint8_t*>(session.cache_.v_cache(l).data());
            for (int h = 0; h < cfg_.num_key_value_heads; ++h) {
                const uint8_t* srcPtr = contiguous ? (contiguous + offset) : headBuf.data();
                if (!contiguous) reader.ReadSectionSlice(*sec, offset, headBuf.data(), headValidBytes);
                ctx.memcpy_h2d(kBase + static_cast<size_t>(h) * headStrideBytes, srcPtr, headValidBytes);
                offset += headValidBytes;
            }
            for (int h = 0; h < cfg_.num_key_value_heads; ++h) {
                const uint8_t* srcPtr = contiguous ? (contiguous + offset) : headBuf.data();
                if (!contiguous) reader.ReadSectionSlice(*sec, offset, headBuf.data(), headValidBytes);
                ctx.memcpy_h2d(vBase + static_cast<size_t>(h) * headStrideBytes, srcPtr, headValidBytes);
                offset += headValidBytes;
            }
        }
    }
    session.cache_.reset();
    if (validToks > 0) session.cache_.advance(static_cast<int>(validToks));
    if (slotManager_) {
        slotManager_->TruncateSlot(session.slotHandle_, session.CurrentLength());
    }
    session.graphNeedsSyclSync_ = true;
    ctx.synchronize();
    return static_cast<int>(validToks);
}
