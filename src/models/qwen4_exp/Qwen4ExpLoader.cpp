#include "Qwen4ExpBnb4Backend.hpp"
#include "lora/LoraApplier.hpp"
#include "base/ResourceConfig.hpp"
#include "Qwen4ExpL0Decode.hpp"
#include "Qwen4ExpMtpRuntime.hpp"
#include "core/AurexBridge.hpp"
#include "core/GpuTopologyGuard.hpp"
#include "ops/CpuTilePool.hpp"
#include "memory/SessionMemory.hpp"
#include "ops/QsaIndexerOps.hpp"
#include "ops/Qwen4ExpAttentionPair.hpp"
#include "models/qwen4_exp/Qwen4ExpHotsetPolicy.hpp"
#include "models/qwen4_exp/Qwen4ExpMoeCopyQueue.hpp"
#include "base/EnvUtils.hpp"
#include "base/DxgiMemory.hpp"
#include "base/Profiling.hpp"
#include <sycl/sycl.hpp>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <optional>
#include <stdexcept>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace fs = std::filesystem;
using bf16 = sycl::ext::oneapi::bfloat16;
using aila::StagingBatch;
using aila::Qwen4ExpAdaptiveCache;
using aila::Qwen4ExpHostArena;

namespace {
// R1 expert-XMX plan staging: one compact block per chunk. The staging buffer
// is sized for this many chunks because a long prefill now splits hot experts
// into <=256-row bands (AILA_Q4E_PREFILL_EXPERT_XMX_MAX_M), which can push a
// single layer past the old 128-chunk bound. The per-chunk block (row bases
// plus slot descriptors) is small next to the shared rows/ranks region.
constexpr int kMaxXmxPlanChunks = 256;
}  // namespace

// ============================================================================
// Backend Construction & Lifecycle
// ============================================================================

Qwen4ExpBnb4Backend::Qwen4ExpBnb4Backend()
    : sessionOwner_(std::make_shared<SessionOwner>()) {}

Qwen4ExpBnb4Backend::~Qwen4ExpBnb4Backend() {
    ReleaseAttachedCapabilities();
    if (context_) (void)context_->drain_noexcept();
    for (auto& p : l0_batch_decode_plans_) p.reset();
    defaultSession_.reset();
    if (context_ && xmx_scratch_.impl) ops::moe_expert_xmx_scratch_destroy(*context_, xmx_scratch_);
    if (context_) {
        for (int b = 0; b < 2; ++b) {
            if (xmx_plan_pinned_[b]) context_->free_host(xmx_plan_pinned_[b]);
            if (xmx_plan_dev_[b]) context_->free_device(xmx_plan_dev_[b]);
            xmx_plan_pinned_[b] = nullptr;
            xmx_plan_dev_[b] = nullptr;
        }
    }
    if (export_enabled_ && !export_path_.empty()) {
        // P3 calibration: write the collected decode/prefill counts as a full
        // 24576-key profile in the legacy format before the caches go away.
        // In PP every follower observes only its own layer slice; merge those
        // counts into the head and disable the follower writers so Stage 1's
        // destructor cannot overwrite the combined file with only its layers.
        if (!pp_peers_.empty()) {
            bool merged_any = false;
            for (auto& peer : pp_peers_) {
                if (!peer.backend || !peer.backend->export_enabled_) continue;
                if (export_policy_.MergeFrom(peer.backend->export_policy_)) {
                    merged_any = true;
                } else {
                    AILA_LOG_WARN("[Q4E Hotset] adaptive export merge skipped for mismatched peer dimensions");
                }
                peer.backend->export_enabled_ = false;
            }
            if (merged_any) {
                AILA_LOG_INFO("[Q4E Hotset] merged PP follower export counts into head");
            }
        }
        try {
            export_policy_.Save(export_path_, export_identity_);
            AILA_LOG_INFO("[Q4E Hotset] adaptive export written: %s",
                export_path_.c_str());
        } catch (const std::exception& e) {
            AILA_LOG_ERROR("[Q4E Hotset] adaptive export failed: %s", e.what());
        }
        export_enabled_ = false;
        export_path_.clear();
    }
    if (pp_transport_) {
        pp_transport_->Abort("Qwen4ExpBnb4Backend shutting down");
        pp_transport_.reset();
    }
    pp_peers_.clear();
    expert_executor_.AbortResidentCold();
    free_pinned_host_buffers();
    if (resident_selected_host_ && context_) context_->free_host(resident_selected_host_);
    if (copy_q_) {
        try { copy_q_->wait(); } catch (...) {}
        copy_q_.reset();
    }
    adaptive_cache_.Release();
    host_arena_.Release();
    if (resident_embedding_) {
        if (resident_embedding_large_pages_) {
            if (context_) context_->free_host(resident_embedding_);
        } else {
#ifdef _WIN32
            VirtualFree(resident_embedding_, 0, MEM_RELEASE);
#else
            std::free(resident_embedding_);
#endif
        }
        resident_embedding_ = nullptr;
    }
}

void Qwen4ExpBnb4Backend::PrepareDecodeVerification(Context& ctx) {
    if (context_ != &ctx) {
        throw std::invalid_argument("Qwen4ExpBnb4Backend: verification requires the model Context");
    }
    // Called under the execution-domain lock before verification, never in its hot loop.
    // Keep the bundle alive until backend teardown has drained this Context.
    if (!verification_attention_pair_bundle_)
        verification_attention_pair_bundle_.emplace(ops::prepare_q4e_attention_pair(ctx));
    // Multi-row (2..4 token) CPU verifier scratch, allocated once here so the
    // verification window itself performs zero device allocations. Only the
    // arena verifier consumes these; ordinary decode never touches them.
    const int top_k = cfg_.num_experts_per_tok;
    if (!verify_down_.valid())
        verify_down_ = Tensor::allocate(ctx, {4LL * top_k * hidden_size_}, aila::DType::f32);
    if (!verify_weights_.valid())
        verify_weights_ = Tensor::allocate(ctx, {4LL * top_k}, aila::DType::f32);
    if (!buf_.logits.valid() || buf_.logits.shape(0) < 4)
        buf_.logits = Tensor::allocate(ctx, {4LL, static_cast<int64_t>(cfg_.vocab_size)}, aila::DType::bf16);
    if (is_pipeline_head()) {
        for (auto& peer : pp_peers_) {
            peer.backend->PrepareDecodeVerification(*peer.ctx);
        }
    }
}

void Qwen4ExpBnb4Backend::free_pinned_host_buffers() {
    if (!context_) return;
    // Buffer growth already checks Context errors before entering here. Teardown
    // must also release raw buffers after a forward fault without rethrowing the
    // latched async error from a destructor. Always drain the actual queue first.
    try { context_->queue().wait_and_throw(); } catch (...) {}
    if (router_host_ids_) context_->free_host(router_host_ids_);
    if (router_host_weights_) context_->free_host(router_host_weights_);
    router_host_ids_ = nullptr;
    router_host_weights_ = nullptr;
    if (esimd_moe_slots_host_) context_->free_host(esimd_moe_slots_host_);
    if (esimd_moe_ranks_host_) context_->free_host(esimd_moe_ranks_host_);
    if (esimd_moe_tokens_host_) context_->free_host(esimd_moe_tokens_host_);
    if (esimd_moe_r2r_host_) context_->free_host(esimd_moe_r2r_host_);
    if (esimd_moe_weights_host_) context_->free_host(esimd_moe_weights_host_);
    esimd_moe_slots_host_ = nullptr;
    esimd_moe_ranks_host_ = nullptr;
    esimd_moe_tokens_host_ = nullptr;
    esimd_moe_r2r_host_ = nullptr;
    esimd_moe_weights_host_ = nullptr;
    if (embed_host_ids_) context_->free_host(embed_host_ids_);
    if (embed_host_rows_) context_->free_host(embed_host_rows_);
    embed_host_ids_ = nullptr;
    embed_host_rows_ = nullptr;
    // The drain above retired the row upload; the event must not outlive the
    // pinned blocks it was reading.
    embed_h2d_event_ = sycl::event{};
    if (batch_weights_dev_) context_->free_device(batch_weights_dev_);
    batch_weights_dev_ = nullptr;

    if (expert_offsets_host_) context_->free_host(expert_offsets_host_);
    if (expert_counts_host_) context_->free_host(expert_counts_host_);
    if (expert_tiles_host_) context_->free_host(expert_tiles_host_);
    if (expert_curr_pos_host_) context_->free_host(expert_curr_pos_host_);
    if (expert_eight_pos_host_) context_->free_host(expert_eight_pos_host_);
    if (expert_quad_pos_host_) context_->free_host(expert_quad_pos_host_);
    if (expert_pair_pos_host_) context_->free_host(expert_pair_pos_host_);
    if (expert_single_pos_host_) context_->free_host(expert_single_pos_host_);
    if (expert_map_token_host_) context_->free_host(expert_map_token_host_);
    if (expert_map_rank_host_) context_->free_host(expert_map_rank_host_);
    if (expert_map_slot_host_) context_->free_host(expert_map_slot_host_);
    if (expert_map_token_dev_) context_->free_device(expert_map_token_dev_);
    if (expert_map_rank_dev_) context_->free_device(expert_map_rank_dev_);
    if (expert_map_slot_dev_) context_->free_device(expert_map_slot_dev_);
    expert_offsets_host_ = nullptr;
    expert_counts_host_ = nullptr;
    expert_tiles_host_ = nullptr;
    expert_curr_pos_host_ = nullptr;
    expert_eight_pos_host_ = nullptr;
    expert_quad_pos_host_ = nullptr;
    expert_pair_pos_host_ = nullptr;
    expert_single_pos_host_ = nullptr;
    expert_map_token_host_ = nullptr;
    expert_map_rank_host_ = nullptr;
    expert_map_slot_host_ = nullptr;
    expert_map_token_dev_ = nullptr;
    expert_map_rank_dev_ = nullptr;
    expert_map_slot_dev_ = nullptr;
    for (int b = 0; b < 2; ++b) {
        if (xmx_plan_pinned_[b]) context_->free_host(xmx_plan_pinned_[b]);
        if (xmx_plan_dev_[b]) context_->free_device(xmx_plan_dev_[b]);
        xmx_plan_pinned_[b] = nullptr;
        xmx_plan_dev_[b] = nullptr;
    }
}

// ============================================================================
// Load
// ============================================================================

bool Qwen4ExpBnb4Backend::load(
    Context& ctx, ModelWeights& weights, const ModelSpec& spec,
    int max_seq_len, std::string* error_message) {
    context_ = &ctx;
    if (!has_explicit_policy_) {
        policy_ = aila::ExecutionPolicy::Resolve();
    }
    // Opt-in load-phase timing (C7 deep dive): the ~116 s startup needs a
    // phase breakdown before any fill mechanism (batched reads, DirectStorage)
    // can be judged.
    const bool load_timing = aila::env::read_flag("AILA_Q4E_LOAD_TIMING", false);
    auto load_since = std::chrono::steady_clock::now();
    auto load_mark = [&](const char* what) {
        if (!load_timing) return;
        const auto now = std::chrono::steady_clock::now();
        AILA_LOG_WARN("[Q4E LoadTiming] %s: %.3f s", what,
                      std::chrono::duration<double>(now - load_since).count());
        load_since = now;
    };
    moe_compact_tile_ = 0; // adaptive prefill uses the existing ordered rank buffer
    if (moe_compact_tile_ && (moe_compact_tile_ != 256 && moe_compact_tile_ != 512 && moe_compact_tile_ != 1024))
        throw std::invalid_argument("AILA_Q4E_MOE_COMPACT_ACTS must be 0, 256, 512 or 1024");
    if (moe_compact_tile_ && (!aila::env::read_flag("AILA_Q4E_EXPERT_MAJOR_PREFILL", true) ||
        aila::env::read_int("AILA_Q4E_DEMAND_MICROBATCH",0) <= 0))
        throw std::invalid_argument("Compact MoE requires GPU ALU expert-major demand microbatches");
    prefill_attention_tile_ = aila::env::read_int("AILA_Q4E_PREFILL_ATTN_TILE", 0);
    if (prefill_attention_tile_ != 0 && prefill_attention_tile_ != 128 &&
        prefill_attention_tile_ != 256 && prefill_attention_tile_ != 512)
        throw std::invalid_argument("AILA_Q4E_PREFILL_ATTN_TILE must be 0, 128, 256 or 512");
    expert_histogram_enabled_ = aila::env::read_flag("AILA_Q4E_EXPERT_HISTOGRAM", false);
    gdn_chunk_mode_ = std::clamp(aila::env::read_int("AILA_Q4E_GDN_CHUNK_MODE", 1), 0, 1);
    spec_ = spec;
    cfg_ = spec.qwen4exp_text;
    is_mlx_ = spec.is_mlx_affine();
    weight_prefix_ = (weights.has_host("model.embed_tokens.weight") ||
                      weights.has_host("model.layers.0.mlp.gate.weight"))
        ? "model." : "model.language_model.";
    hidden_size_ = cfg_.hidden_size;
    max_seq_len_ = max_seq_len;

    // Pipeline Parallelism (PP) discovery on the head stage (stage_id == 0, default config).
    std::vector<int> pp_device_indices;
    std::vector<int> pp_layer_splits;
    if (!stage_cfg_.is_pipeline()) {
        const std::string pp_devs_raw = aila::env::read_string("AILA_PP_DEVICES", "");
        if (!pp_devs_raw.empty()) {
            size_t pos = 0;
            while (pos < pp_devs_raw.size()) {
                size_t comma = pp_devs_raw.find(',', pos);
                std::string tok = pp_devs_raw.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
                while (!tok.empty() && (tok.front() == ' ' || tok.front() == '	')) tok.erase(tok.begin());
                while (!tok.empty() && (tok.back() == ' ' || tok.back() == '	')) tok.pop_back();
                if (!tok.empty()) {
                    pp_device_indices.push_back(std::stoi(tok));
                }
                if (comma == std::string::npos) break;
                pos = comma + 1;
            }
            if (pp_device_indices.size() >= 2) {
                const auto all_gpus = Context::enumerate_gpu_devices(/*discrete_only=*/false);
                const auto all_profiles = Context::to_profiles(all_gpus);
                const auto topo = aila::multigpu::ValidatePpTopology(
                    pp_device_indices,
                    all_profiles,
                    aila::env::read_flag("AILA_ALLOW_UNSUPPORTED_GPU", false),
                    aila::env::read_flag("AILA_ALLOW_IGPU", false),
                    aila::env::read_flag("AILA_ALLOW_VIRTUAL_PP", false));
                if (!topo.ok) {
                    if (error_message) *error_message = topo.error;
                    return false;
                }
                for (const auto& w : topo.warnings) {
                    AILA_LOG_WARN("[Qwen4Exp PP] %s", w.c_str());
                }
                const int stages = static_cast<int>(pp_device_indices.size());
                const std::string pp_split_raw = aila::env::read_string("AILA_PP_SPLIT", "");
                if (!pp_split_raw.empty()) {
                    size_t spos = 0;
                    while (spos < pp_split_raw.size()) {
                        size_t comma = pp_split_raw.find(',', spos);
                        std::string tok = pp_split_raw.substr(spos, comma == std::string::npos ? std::string::npos : comma - spos);
                        while (!tok.empty() && (tok.front() == ' ' || tok.front() == '	')) tok.erase(tok.begin());
                        while (!tok.empty() && (tok.back() == ' ' || tok.back() == '	')) tok.pop_back();
                        if (!tok.empty()) pp_layer_splits.push_back(std::stoi(tok));
                        if (comma == std::string::npos) break;
                        spos = comma + 1;
                    }
                }
                if (static_cast<int>(pp_layer_splits.size()) != stages) {
                    std::vector<uint64_t> stage_vram(static_cast<size_t>(stages), 0);
                    for (int s = 0; s < stages; ++s) {
                        const int d = pp_device_indices[static_cast<size_t>(s)];
                        if (d >= 0 && static_cast<size_t>(d) < all_profiles.size()) {
                            stage_vram[static_cast<size_t>(s)] = all_profiles[static_cast<size_t>(d)].vram_bytes;
                        }
                    }
                    const bool auto_dflash2 = !aila::env::read_string("AILA_DFLASH2_MODEL", "").empty();
                    const bool auto_mtp = !auto_dflash2 &&
                        (aila::env::read_flag("AILA_Q4E_MTP_DRAFT", false) ||
                         aila::env::read_flag("AILA_Q4E_SERVER_MTP", false));
                    const bool heavy_spec_tail = auto_dflash2 ||
                        (auto_mtp && cfg_.num_experts <= 256);
                    pp_layer_splits = aila::multigpu::ComputeVramWeightedPpSplit(
                        cfg_.num_hidden_layers, stage_vram, heavy_spec_tail);
                    std::string split_str;
                    for (size_t s = 0; s < pp_layer_splits.size(); ++s) {
                        if (s > 0) split_str += ", ";
                        split_str += std::to_string(pp_layer_splits[s]);
                    }
                    AILA_LOG_INFO("[Qwen4Exp PP] Auto layer split (spec_tail=%s): [%s]",
                                  auto_dflash2 ? "DFlash2" : (auto_mtp ? "MTP" : "none"),
                                  split_str.c_str());
                }
                int sum_layers = 0;
                for (int n : pp_layer_splits) {
                    if (n <= 0) {
                        if (error_message) *error_message = "AILA_PP_SPLIT entries must be positive";
                        return false;
                    }
                    sum_layers += n;
                }
                if (sum_layers != cfg_.num_hidden_layers) {
                    if (error_message) {
                        *error_message = "AILA_PP_SPLIT sum (" + std::to_string(sum_layers) +
                                         ") does not match num_hidden_layers (" +
                                         std::to_string(cfg_.num_hidden_layers) + ")";
                    }
                    return false;
                }
                int share_count_0 = 0;
                for (int d : pp_device_indices) {
                    if (d == pp_device_indices[0]) ++share_count_0;
                }
                stage_cfg_.stage_id = 0;
                stage_cfg_.stage_count = stages;
                stage_cfg_.layer_begin = 0;
                stage_cfg_.layer_end = pp_layer_splits[0];
                stage_cfg_.vram_share_divisor = std::max(1, share_count_0);
                AILA_LOG_INFO("[Qwen4Exp PP] Head Stage 0/%d configured: layers=[%d,%d) dev=%d vram_divisor=%d",
                              stages, stage_cfg_.layer_begin, stage_cfg_.layer_end,
                              pp_device_indices[0], stage_cfg_.vram_share_divisor);
                for (int s = 0; s < stages; ++s) {
                    const int dev_idx = pp_device_indices[static_cast<size_t>(s)];
                    if (dev_idx >= 0 && static_cast<size_t>(dev_idx) < all_gpus.size() &&
                        all_gpus[static_cast<size_t>(dev_idx)].has_luid) {
                        AILA_LOG_INFO("[GpuTelemetry] pp_stage stage=%d l0_index=%d luid=%s",
                                      s, dev_idx,
                                      Context::format_luid_text(all_gpus[static_cast<size_t>(dev_idx)].luid).c_str());
                    }
                }
            }
        }
    }
    const int stage_l_begin = stage_layer_begin();
    const int stage_l_end = stage_layer_end();

    full_q_heads_ = cfg_.num_attention_heads;
    full_kv_heads_ = cfg_.num_key_value_heads;
    full_head_dim_ = cfg_.head_dim;
    full_q_dim_ = full_q_heads_ * full_head_dim_;
    full_kv_dim_ = full_kv_heads_ * full_head_dim_;
    full_q_proj_dim_ = 2 * full_q_dim_;
    full_fused_qkv_dim_ = full_q_proj_dim_ + 2 * full_kv_dim_;

    linear_q_heads_ = cfg_.linear_num_key_heads;
    linear_kv_heads_ = cfg_.linear_num_value_heads;
    linear_head_dim_ = cfg_.linear_key_head_dim;
    linear_q_dim_ = linear_q_heads_ * linear_head_dim_;
    linear_kv_dim_ = linear_kv_heads_ * cfg_.linear_value_head_dim;
    linear_qkv_dim_ = 2 * linear_q_dim_ + linear_kv_dim_;
    linear_z_dim_ = linear_kv_dim_;
    linear_all_dim_ = linear_qkv_dim_ + linear_z_dim_ + 2 * linear_kv_heads_;

    auto upload_bnb = [&](const std::string& weight_name) {
        if (weights.has_host(weight_name)) weights.upload(weight_name, ctx);
        if (weights.has_host(weight_name + ".absmax")) weights.upload(weight_name + ".absmax", ctx);
        if (weights.has_host(weight_name + ".quant_map")) weights.upload(weight_name + ".quant_map", ctx);
        if (weights.has_host(weight_name + ".nested_absmax")) weights.upload(weight_name + ".nested_absmax", ctx);
        if (weights.has_host(weight_name + ".nested_quant_map")) weights.upload(weight_name + ".nested_quant_map", ctx);
        if (weights.has_host(weight_name + ".quant_state.bitsandbytes__nf4")) weights.upload(weight_name + ".quant_state.bitsandbytes__nf4", ctx);
    };

    auto erase_bnb = [&](const std::string& weight_name) {
        if (weights.has(weight_name)) weights.erase(weight_name);
        if (weights.has(weight_name + ".absmax")) weights.erase(weight_name + ".absmax");
        if (weights.has(weight_name + ".nested_absmax")) weights.erase(weight_name + ".nested_absmax");
        if (weights.has(weight_name + ".nested_quant_map")) weights.erase(weight_name + ".nested_quant_map");
        if (weights.has(weight_name + ".quant_state.bitsandbytes__nf4")) weights.erase(weight_name + ".quant_state.bitsandbytes__nf4");
    };

    auto erase_quant = [&](const std::string& weight_name) {
        if (is_mlx_) {
            const std::string base = (weight_name.size() > 7 && weight_name.compare(weight_name.size() - 7, 7, ".weight") == 0)
                ? weight_name.substr(0, weight_name.size() - 7) : weight_name;
            if (weights.has(base + ".weight")) weights.erase(base + ".weight");
            if (weights.has(base + ".scales")) weights.erase(base + ".scales");
            if (weights.has(base + ".biases")) weights.erase(base + ".biases");
        } else {
            erase_bnb(weight_name);
        }
    };

    static const bool s_q4e_async_dequant = aila::env::read_flag("AILA_Q4E_ASYNC_DEQUANT", true);
    auto init_quant_linear = [&](const std::string& name, Projection& proj) -> bool {
        std::string local_error;
        if (is_mlx_) {
            MlxAffineWeightRef ref;
            if (!LoadMlxAffineWeightRef(ctx, weights, name, ref,
                                        spec_.quantization.bits > 0 ? spec_.quantization.bits : 4,
                                        spec_.quantization.group_size > 0 ? spec_.quantization.group_size : 64,
                                        &local_error)) {
                if (error_message) *error_message = local_error;
                return false;
            }
            if (!proj.InitMlxAffine(ctx, ref, &local_error)) {
                if (error_message) *error_message = local_error;
                return false;
            }
            return true;
        }
        upload_bnb(name);
        Bnb4BitWeightRef ref;
        if (!LoadBnb4BitWeightRef(ctx, weights, name, ref, &local_error)) {
            if (error_message) *error_message = local_error;
            return false;
        }
        if (!proj.InitNf4(ctx, ref, &local_error)) {
            if (error_message) *error_message = local_error;
            return false;
        }
        if (s_q4e_async_dequant) {
            proj.SetAllowAsyncDequant(true);
        }
        static const bool s_q4e_prefill_xmx =
            aila::env::read_flag("AILA_Q4E_PREFILL_XMX", true);
        static const bool s_direct_prefill_io =
            aila::env::read_flag("AILA_Q4E_DIRECT_PREFILL_IO", true);
        proj.SetDirectPrefillIo(s_direct_prefill_io);
        if (s_q4e_prefill_xmx) {
            proj.SetAllowDenseXmx(true);
        }
        return true;
    };

    auto dequant_mlx_to_bf16 = [&](const std::string& name) -> Tensor {
        MlxAffineWeightRef ref;
        std::string err;
        if (!LoadMlxAffineWeightRef(ctx, weights, name, ref,
                                    spec_.quantization.bits > 0 ? spec_.quantization.bits : 4,
                                    spec_.quantization.group_size > 0 ? spec_.quantization.group_size : 64,
                                    &err)) {
            throw std::runtime_error("Failed to load MLX weight for dequant: " + err);
        }
        Tensor out = Tensor::allocate(ctx, {ref.out_features, ref.in_features}, aila::DType::bf16);
        const auto w_v = aurex::TensorView::make_2d(
            ref.packed_weight->data(), ref.out_features, ref.packed_weight->shape(1),
            ref.packed_weight->dtype() == aila::DType::u32 ? aurex::DType::U32 : aurex::DType::U8);
        const auto s_v = aurex::TensorView::make_2d(
            ref.scales->data(), ref.out_features, ref.scales->shape(1),
            ref.scales->dtype() == aila::DType::bf16 ? aurex::DType::BF16 : aurex::DType::F32);
        const auto b_v = aurex::TensorView::make_2d(
            ref.biases->data(), ref.out_features, ref.biases->shape(1),
            ref.biases->dtype() == aila::DType::bf16 ? aurex::DType::BF16 : aurex::DType::F32);
        const auto o_v = aurex::TensorView::make_2d(
            out.data(), ref.out_features, ref.in_features, aurex::DType::BF16);
        aurex::dequant_mlx_affine_bf16(ctx.aurex(), w_v, s_v, b_v, o_v, ref.bits, ref.group_size, false);
        ctx.synchronize();
        erase_quant(name);
        return out;
    };

    auto ensure_f32 = [&](const std::string& name) -> Tensor* {
        if (!weights.has(name)) {
            weights.upload(name, ctx);
        }
        Tensor& src = weights.get(name);
        if (src.dtype() == aila::DType::f32) {
            return &src;
        }
        size_t n = static_cast<size_t>(src.numel());
        std::vector<bf16> host_bf16(n);
        std::vector<float> host_f32(n);
        ctx.memcpy_d2h(host_bf16.data(), src.data(), n * sizeof(bf16));
        for (size_t i = 0; i < n; ++i) {
            host_f32[i] = static_cast<float>(host_bf16[i]);
        }
        Tensor dst = Tensor::allocate(ctx, src.shape(), aila::DType::f32);
        ctx.memcpy_h2d(dst.data(), host_f32.data(), n * sizeof(float));
        weights.replace(name, std::move(dst));
        return &weights.get(name);
    };

    auto plus_one_norm = [&](const std::string& name) -> Tensor* {
        if (!weights.has(name)) {
            weights.upload(name, ctx);
        }
        Tensor& src = weights.get(name);
        size_t n = static_cast<size_t>(src.numel());
        std::vector<bf16> host(n);
        ctx.memcpy_d2h(host.data(), src.data(), n * sizeof(bf16));
        std::vector<float> host_f32(n);
        for (size_t i = 0; i < n; ++i) {
            host[i] = bf16(static_cast<float>(host[i]) + 1.0f);
        }
        Tensor dst = Tensor::allocate(ctx, src.shape(), aila::DType::bf16);
        ctx.memcpy_h2d(dst.data(), host.data(), n * sizeof(bf16));
        weights.replace(name, std::move(dst));
        return &weights.get(name);
    };

    auto load_norm_bf16 = [&](const std::string& name) -> Tensor* {
        if (is_mlx_) {
            if (!weights.has(name)) weights.upload(name, ctx);
            return &weights.get(name);
        }
        return plus_one_norm(name);
    };

    if (stage_cfg_.is_first_stage()) {
        AILA_LOG_INFO("[Qwen4Exp] Stage %d: loading embed_tokens...", stage_cfg_.stage_id);
        const std::string embed_base = weight_prefix_ + "embed_tokens";
        const std::string embed_name = embed_base + ".weight";
        if (is_mlx_ && weights.has_host(embed_base + ".scales") && weights.has_host(embed_base + ".biases")) {
            auto wv = weights.host_view(embed_name);
            auto sv = weights.host_view(embed_base + ".scales");
            auto bv = weights.host_view(embed_base + ".biases");
            if (!wv.valid() || !sv.valid() || !bv.valid() || wv.shape.size() != 2 ||
                wv.shape[1] != hidden_size_ / 8 || sv.shape[1] != hidden_size_ / 64) {
                if (error_message) *error_message = "Invalid MLX embed_tokens tensor layout";
                return false;
            }
            embed_mlx_host_.weight = reinterpret_cast<const uint32_t*>(wv.ptr);
            embed_mlx_host_.scales = reinterpret_cast<const bf16*>(sv.ptr);
            embed_mlx_host_.biases = reinterpret_cast<const bf16*>(bv.ptr);
            embed_mlx_host_.vocab = wv.shape[0];
            embed_mlx_host_.total_bytes = wv.bytes + sv.bytes + bv.bytes;
        } else {
            static const bool s_host_embed = aila::env::read_flag("AILA_Q4E_HOST_EMBED", true);
            embed_host_ = s_host_embed ? weights.host_view(embed_name) : HostTensorView{};
            if (!(embed_host_.valid() && embed_host_.dtype == DT_BF16 && embed_host_.shape.size() == 2 &&
                  embed_host_.shape[1] == hidden_size_)) {
                embed_host_ = {};
                embed_weight_ = &weights.upload(embed_name, ctx);
            }
        }
    }

    static const bool s_lm_head_nf4 = aila::env::read_flag("AILA_Q4E_LM_HEAD_NF4", false);
    static const bool s_lm_head_q8 = aila::env::read_flag("AILA_Q4E_LM_HEAD_Q8", true);
    static const bool s_bf16_absmax = aila::env::read_flag("AILA_Q4E_BF16_ABSMAX", true);
    static const bool s_attn_nf4_q8_load = aila::env::read_flag("AILA_Q4E_ATTN_NF4_Q8", false);
    if (stage_cfg_.is_last_stage()) {
    if (is_mlx_ && weights.has_host("lm_head.scales") && weights.has_host("lm_head.biases")) {
        MlxAffineWeightRef ref;
        std::string err;
        if (!LoadMlxAffineWeightRef(ctx, weights, "lm_head.weight", ref, 4, 64, &err) ||
            !lm_head_mlx_.init(ctx, ref, &err)) {
            if (error_message) *error_message = "Failed to load MLX lm_head: " + err;
            return false;
        }
        lmHeadMlxEnabled_ = true;
        AILA_LOG_INFO("[Q4E LM Head MLX4 Load] enabled=1 hidden=%d vocab=%d group=64 weight_mb=%.1f",
                      hidden_size_, cfg_.vocab_size,
                      (ref.packed_weight->size_bytes() + ref.scales->size_bytes() + ref.biases->size_bytes()) / (1024.0 * 1024.0));
    } else {
    const HostTensorView lm_head_host = weights.has_host("lm_head.weight") ? weights.host_view("lm_head.weight") : HostTensorView{};
    const bool use_nf4_head = s_lm_head_nf4 && (hidden_size_ % 256) == 0 && cfg_.vocab_size == 248320 &&
        lm_head_host.valid() && lm_head_host.dtype == DT_BF16 && lm_head_host.shape.size() == 2 &&
        lm_head_host.shape[0] == cfg_.vocab_size && lm_head_host.shape[1] == hidden_size_;
    const bool use_q8_head = !use_nf4_head && s_lm_head_q8 && (hidden_size_ % 64) == 0 && cfg_.vocab_size == 248320 &&
        lm_head_host.valid() && lm_head_host.dtype == DT_BF16 && lm_head_host.shape.size() == 2 &&
        lm_head_host.shape[0] == cfg_.vocab_size && lm_head_host.shape[1] == hidden_size_ &&
        ops::bf16_q8_head_supported(ctx, hidden_size_, cfg_.vocab_size);
    Tensor& raw_lm_head = weights.upload("lm_head.weight", ctx);
    if (use_nf4_head) {
        if (raw_lm_head.context() != &ctx || raw_lm_head.dtype() != aila::DType::bf16 ||
            raw_lm_head.ndim() != 2 || raw_lm_head.shape(0) != cfg_.vocab_size || raw_lm_head.shape(1) != hidden_size_)
            throw std::runtime_error("Qwen4Exp NF4 head requires raw BF16 [vocab,hidden] in model Context");
        lm_head_nf4_weight_ = Tensor::allocate(ctx, {cfg_.vocab_size, hidden_size_ / 2}, aila::DType::u8);
        lm_head_nf4_absmax_ = Tensor::allocate(ctx, {cfg_.vocab_size, hidden_size_ / 64},
                                               s_bf16_absmax ? aila::DType::bf16 : aila::DType::f32);
        aurex::quantize_bf16_to_nf4_64(
            ctx.aurex(), raw_lm_head.data_as<bf16>(),
            lm_head_nf4_weight_.data_as<uint8_t>(), lm_head_nf4_absmax_.data(),
            s_bf16_absmax ? aurex::DType::BF16 : aurex::DType::F32,
            cfg_.vocab_size, hidden_size_);
        ctx.synchronize();
        weights.erase("lm_head.weight");
        lmHeadNf4Enabled_ = true;
        AILA_LOG_INFO("[Q4E LM Head NF4 Load] enabled=1 hidden=%d vocab=%d block=64 weight_mb=%.1f absmax_mb=%.1f",
            hidden_size_, cfg_.vocab_size,
            lm_head_nf4_weight_.size_bytes() / (1024.0 * 1024.0),
            lm_head_nf4_absmax_.size_bytes() / (1024.0 * 1024.0));
    } else if (use_q8_head) {
        if (raw_lm_head.context() != &ctx || raw_lm_head.dtype() != aila::DType::bf16 ||
            raw_lm_head.ndim() != 2 || raw_lm_head.shape(0) != cfg_.vocab_size || raw_lm_head.shape(1) != hidden_size_)
            throw std::runtime_error("Qwen4Exp Q8 head requires raw BF16 [vocab,hidden] in model Context");
        lm_head_q8_weight_ = Tensor::allocate(ctx, {cfg_.vocab_size, hidden_size_}, aila::DType::s8);
        lm_head_q8_scale_ = Tensor::allocate(ctx, {cfg_.vocab_size, hidden_size_ / 64}, aila::DType::f32);
        ops::quantize_bf16_weights_q8_64(ctx, raw_lm_head, lm_head_q8_weight_, lm_head_q8_scale_);
        if (s_bf16_absmax) {
            Tensor scale_bf16 = Tensor::allocate(ctx, {cfg_.vocab_size, hidden_size_ / 64}, aila::DType::bf16);
            const int64_t scale_elems = lm_head_q8_scale_.numel();
            aurex::cast_tensor(
                ctx.aurex(),
                aurex::TensorView::make_1d(lm_head_q8_scale_.data(), scale_elems, aurex::DType::F32),
                aurex::TensorView::make_1d(scale_bf16.data(), scale_elems, aurex::DType::BF16));
            ctx.synchronize();
            lm_head_q8_scale_ = std::move(scale_bf16);
        } else {
            ctx.synchronize(); // Raw BF16 cannot be freed until conversion drains.
        }
        weights.erase("lm_head.weight"); // Keeps host mmap; no transposed BF16 or oneDNN head.
        lmHeadQ8Enabled_ = true;
        AILA_LOG_DEBUG("[Q4E LM Head Q8 Load] actual_enabled=1 hidden=%d vocab=%d block=64 weight_bytes=%llu scale_bytes=%llu saved_head_bytes=%llu host_original_bf16=1",
            hidden_size_, cfg_.vocab_size,
            static_cast<unsigned long long>(lm_head_q8_weight_.size_bytes()),
            static_cast<unsigned long long>(lm_head_q8_scale_.size_bytes()),
            static_cast<unsigned long long>(size_t(hidden_size_) * cfg_.vocab_size * sizeof(bf16) -
                lm_head_q8_weight_.size_bytes() - lm_head_q8_scale_.size_bytes()));
    } else {
        if (s_lm_head_q8) AILA_LOG_DEBUG("[Q4E LM Head Q8 Load] requested=1 actual_enabled=0 unsupported_shape_or_context=1");
        lm_head_weight_transposed_ = Tensor::allocate(ctx, {hidden_size_, cfg_.vocab_size}, aila::DType::bf16);
        ops::transpose(ctx, raw_lm_head, lm_head_weight_transposed_);
        ctx.synchronize();
        weights.erase("lm_head.weight");
        lm_head_.init(ctx, lm_head_weight_transposed_, hidden_size_, cfg_.vocab_size, /*preprocessed=*/true, /*prepare_gemv=*/false);
    }
    } // end non-MLX lm_head
    }

    // Hyper-Connection Mixer
    AILA_LOG_INFO("[Qwen4Exp] Loading hyper_connection_mixer...");
    const int hc_hidden = 4 * hidden_size_;
    const int hc_lowrank = cfg_.hc_lowrank > 0 ? cfg_.hc_lowrank : (hidden_size_ / 8);
    static const bool s_hc_w8a16 = aila::env::read_flag("AILA_Q4E_HC_W8A16", true);
    const bool use_hc_w8a16 = !is_mlx_ && s_hc_w8a16 && (hc_hidden % 256) == 0 &&
        (hc_lowrank == 256 || hc_lowrank == 320) &&
        ops::bf16_q8_head_supported(ctx, hc_hidden, hc_lowrank) &&
        ops::bf16_q8_head_supported(ctx, hc_lowrank, hc_hidden);
    auto quantize_hc_proj = [&](const std::string& name, int out_dim, int in_dim,
                                Tensor& out_q, Tensor& out_s) {
        Tensor& raw = weights.upload(name, ctx);
        out_q = Tensor::allocate(ctx, {out_dim, in_dim}, aila::DType::s8);
        Tensor s_f32 = Tensor::allocate(ctx, {out_dim, in_dim / 64}, aila::DType::f32);
        ops::quantize_bf16_weights_q8_64(ctx, raw, out_q, s_f32);
        if (s_bf16_absmax) {
            out_s = Tensor::allocate(ctx, {out_dim, in_dim / 64}, aila::DType::bf16);
            aurex::cast_tensor(
                ctx.aurex(),
                aurex::TensorView::make_1d(s_f32.data(), s_f32.numel(), aurex::DType::F32),
                aurex::TensorView::make_1d(out_s.data(), out_s.numel(), aurex::DType::BF16));
            ctx.synchronize();
        } else {
            ctx.synchronize();
            out_s = std::move(s_f32);
        }
        weights.erase(name);
    };
    auto load_hc = [&](const std::string& hc_prefix, Qwen4ExpHyperConnectionLayer& hc, bool with_inject) {
        weights.upload(hc_prefix + "hc_norm.weight", ctx);
        hc.hc_norm_weight = ensure_f32(hc_prefix + "hc_norm.weight");
        if (is_mlx_) {
            const std::string down_base = hc_prefix + "input_mix_weight_down";
            const std::string up_base = hc_prefix + "input_mix_weight_up";
            auto dw_v = weights.host_view(down_base + ".weight");
            auto ds_v = weights.host_view(down_base + ".scales");
            auto db_v = weights.host_view(down_base + ".biases");
            if (!dw_v.valid() || !ds_v.valid() || !db_v.valid() || dw_v.shape.size() != 2) {
                throw std::runtime_error("Missing MLX HC down weight: " + down_base);
            }
            const int64_t total_down_rows = dw_v.shape[0];
            const int64_t w_cols = dw_v.shape[1];
            const int64_t s_cols = ds_v.shape[1];
            const bool fused_inject = with_inject && (total_down_rows == hc_lowrank + 4);
            if (total_down_rows != hc_lowrank && !fused_inject) {
                throw std::runtime_error("Unexpected MLX HC down rows for " + down_base);
            }
            // Slice [0..hc_lowrank) directly into device tensors for mix_down_mlx
            Tensor d_w = Tensor::allocate(ctx, {hc_lowrank, w_cols}, aila::DType::u32);
            Tensor d_s = Tensor::allocate(ctx, {hc_lowrank, s_cols}, aila::DType::bf16);
            Tensor d_b = Tensor::allocate(ctx, {hc_lowrank, s_cols}, aila::DType::bf16);
            const size_t down_w_bytes = static_cast<size_t>(hc_lowrank) * static_cast<size_t>(w_cols) * sizeof(uint32_t);
            const size_t down_s_bytes = static_cast<size_t>(hc_lowrank) * static_cast<size_t>(s_cols) * sizeof(bf16);
            ctx.memcpy_h2d(d_w.data(), dw_v.ptr, down_w_bytes);
            ctx.memcpy_h2d(d_s.data(), ds_v.ptr, down_s_bytes);
            ctx.memcpy_h2d(d_b.data(), db_v.ptr, down_s_bytes);
            // Store into weights map under unique keys so MlxAffineLinear owns stable pointers
            const std::string k_dw = down_base + ".__slice_w";
            const std::string k_ds = down_base + ".__slice_s";
            const std::string k_db = down_base + ".__slice_b";
            weights.replace(k_dw, std::move(d_w));
            weights.replace(k_ds, std::move(d_s));
            weights.replace(k_db, std::move(d_b));
            MlxAffineWeightRef down_ref{};
            down_ref.packed_weight = &weights.get(k_dw);
            down_ref.scales = &weights.get(k_ds);
            down_ref.biases = &weights.get(k_db);
            down_ref.out_features = hc_lowrank;
            down_ref.in_features = hc_hidden;
            down_ref.bits = 4;
            down_ref.group_size = 64;
            std::string err;
            if (!hc.mix_down_mlx.init(ctx, down_ref, &err)) {
                throw std::runtime_error("Failed to init MLX HC down: " + err);
            }
            if (with_inject) {
                if (fused_inject) {
                    Tensor iw = Tensor::allocate(ctx, {4, w_cols}, aila::DType::u32);
                    Tensor is = Tensor::allocate(ctx, {4, s_cols}, aila::DType::bf16);
                    Tensor ib = Tensor::allocate(ctx, {4, s_cols}, aila::DType::bf16);
                    ctx.memcpy_h2d(iw.data(), dw_v.ptr + down_w_bytes, 4u * static_cast<size_t>(w_cols) * sizeof(uint32_t));
                    ctx.memcpy_h2d(is.data(), ds_v.ptr + down_s_bytes, 4u * static_cast<size_t>(s_cols) * sizeof(bf16));
                    ctx.memcpy_h2d(ib.data(), db_v.ptr + down_s_bytes, 4u * static_cast<size_t>(s_cols) * sizeof(bf16));
                    hc.owned_inject_w = Tensor::allocate(ctx, {4, hc_hidden}, aila::DType::bf16);
                    aurex::dequant_mlx_affine_bf16(
                        ctx.aurex(),
                        aurex::TensorView::make_2d(iw.data(), 4, w_cols, aurex::DType::U32),
                        aurex::TensorView::make_2d(is.data(), 4, s_cols, aurex::DType::BF16),
                        aurex::TensorView::make_2d(ib.data(), 4, s_cols, aurex::DType::BF16),
                        aurex::TensorView::make_2d(hc.owned_inject_w.data(), 4, hc_hidden, aurex::DType::BF16),
                        4, 64, false);
                    ctx.synchronize();
                    hc.inject_w = &hc.owned_inject_w;
                } else {
                    hc.owned_inject_w = dequant_mlx_to_bf16(hc_prefix + "block_inject_weight.weight");
                    hc.inject_w = &hc.owned_inject_w;
                }
                hc.block_inject_weight.init(ctx, *hc.inject_w, hc_hidden, 4, false);
            }
            MlxAffineWeightRef up_ref;
            if (!LoadMlxAffineWeightRef(ctx, weights, up_base + ".weight", up_ref, 4, 64, &err) ||
                !hc.mix_up_mlx.init(ctx, up_ref, &err)) {
                throw std::runtime_error("Failed to init MLX HC up: " + err);
            }
            hc.mlx4 = true;
            hc.w8a16 = false;
            hc.mix_down_w = nullptr;
            hc.mix_up_w = nullptr;
            return;
        }
        if (use_hc_w8a16) {
            quantize_hc_proj(hc_prefix + "input_mix_weight_down.weight", hc_lowrank, hc_hidden,
                             hc.mix_down_q8_w, hc.mix_down_q8_s);
            quantize_hc_proj(hc_prefix + "input_mix_weight_up.weight", hc_hidden, hc_lowrank,
                             hc.mix_up_q8_w, hc.mix_up_q8_s);
            hc.w8a16 = true;
            hc.mix_down_w = nullptr;
            hc.mix_up_w = nullptr;
        } else {
            hc.mix_down_w = &weights.upload(hc_prefix + "input_mix_weight_down.weight", ctx);
            hc.input_mix_weight_down.init(ctx, *hc.mix_down_w, hc_hidden, hc_lowrank, false);
            hc.mix_up_w = &weights.upload(hc_prefix + "input_mix_weight_up.weight", ctx);
            hc.input_mix_weight_up.init(ctx, *hc.mix_up_w, hc_lowrank, hc_hidden, false);
            hc.w8a16 = false;
        }
        if (with_inject) {
            hc.inject_w = &weights.upload(hc_prefix + "block_inject_weight.weight", ctx);
            hc.block_inject_weight.init(ctx, *hc.inject_w, hc_hidden, 4, false);
        }
    };
    if (stage_cfg_.is_last_stage()) {
        load_hc(weight_prefix_ + "hyper_connection_mixer.", mixer_, false);
    }

    // Layers
    AILA_LOG_INFO("[Qwen4Exp] Stage %d/%d: loading layers [%d, %d) of %d...",
                  stage_cfg_.stage_id, stage_cfg_.stage_count, stage_l_begin, stage_l_end, cfg_.num_hidden_layers);
    layers_.resize(cfg_.num_hidden_layers);
    for (int i = 0; i < cfg_.num_hidden_layers; ++i) {
        auto& layer = layers_[i];
        std::string prefix = weight_prefix_ + "layers." + std::to_string(i) + ".";

        bool is_linear = true;
        if (i < static_cast<int>(cfg_.layer_types.size())) {
            is_linear = (cfg_.layer_types[i] == "linear_attention");
        } else {
            is_linear = ((i + 1) % 4 != 0);
        }
        layer.is_linear = is_linear;
        if (i < stage_l_begin || i >= stage_l_end) continue;

        load_hc(prefix + "attn_hyper_connection.", layer.attn_hc, true);
        load_hc(prefix + "mlp_hyper_connection.", layer.mlp_hc, true);

        // Attention
        if (is_linear) {
            layer.geom = ops::DeltaNetGeometry::create(
                linear_q_heads_, linear_kv_heads_, linear_head_dim_, cfg_.linear_value_head_dim,
                cfg_.linear_conv_kernel_dim, cfg_.rms_norm_eps, ops::GateActivation::Sigmoid);

            if (!init_quant_linear(prefix + "linear_attn.out_proj.weight", layer.linear_o_proj)) {
                return false;
            }

            Projection linear_qkv_proj, linear_z_proj, linear_a_proj, linear_b_proj;
            if (!init_quant_linear(prefix + "linear_attn.in_proj_qkv.weight", linear_qkv_proj) ||
                !init_quant_linear(prefix + "linear_attn.in_proj_z.weight", linear_z_proj) ||
                !init_quant_linear(prefix + "linear_attn.in_proj_a.weight", linear_a_proj) ||
                !init_quant_linear(prefix + "linear_attn.in_proj_b.weight", linear_b_proj)) {
                return false;
            }
            std::string fused_error;
            const bool fused_ok = is_mlx_
                ? layer.linear_all_proj.InitMlxAffineFusedRows(ctx, linear_qkv_proj, linear_z_proj, linear_a_proj, linear_b_proj, &fused_error)
                : layer.linear_all_proj.InitNf4FusedRows(ctx, linear_qkv_proj, linear_z_proj, linear_a_proj, linear_b_proj, &fused_error);
            if (!fused_ok) {
                if (error_message) *error_message = fused_error;
                return false;
            }
            if (!is_mlx_ && s_bf16_absmax && !s_attn_nf4_q8_load) {
                layer.linear_o_proj.CompactAbsmaxToBf16(ctx);
                layer.linear_all_proj.CompactAbsmaxToBf16(ctx);
            }
            erase_quant(prefix + "linear_attn.in_proj_qkv.weight");
            erase_quant(prefix + "linear_attn.in_proj_z.weight");
            erase_quant(prefix + "linear_attn.in_proj_a.weight");
            erase_quant(prefix + "linear_attn.in_proj_b.weight");

            weights.upload(prefix + "linear_attn.norm.weight", ctx);
            layer.linear_norm_weight = ensure_f32(prefix + "linear_attn.norm.weight");
            weights.upload(prefix + "linear_attn.A_log", ctx);
            layer.linear_A_log = ensure_f32(prefix + "linear_attn.A_log");
            layer.linear_dt_bias = &weights.upload(prefix + "linear_attn.dt_bias", ctx);
            layer.linear_conv1d_weight = &weights.upload(prefix + "linear_attn.conv1d.weight", ctx);
        } else {
            if (!init_quant_linear(prefix + "self_attn.o_proj.weight", layer.o_proj)) {
                return false;
            }
            Projection q_proj, k_proj, v_proj;
            if (!init_quant_linear(prefix + "self_attn.q_proj.weight", q_proj) ||
                !init_quant_linear(prefix + "self_attn.k_proj.weight", k_proj) ||
                !init_quant_linear(prefix + "self_attn.v_proj.weight", v_proj)) {
                return false;
            }
            std::string fused_error;
            const bool fused_ok = is_mlx_
                ? layer.qkv_proj.InitMlxAffineFusedRows(ctx, q_proj, k_proj, v_proj, &fused_error)
                : layer.qkv_proj.InitNf4FusedRows(ctx, q_proj, k_proj, v_proj, &fused_error);
            if (!fused_ok) {
                if (error_message) *error_message = fused_error;
                return false;
            }
            if (!is_mlx_ && s_bf16_absmax && !s_attn_nf4_q8_load) {
                layer.o_proj.CompactAbsmaxToBf16(ctx);
                layer.qkv_proj.CompactAbsmaxToBf16(ctx);
            }
            erase_quant(prefix + "self_attn.q_proj.weight");
            erase_quant(prefix + "self_attn.k_proj.weight");
            erase_quant(prefix + "self_attn.v_proj.weight");

            layer.q_norm_weight = load_norm_bf16(prefix + "self_attn.q_norm.weight");
            layer.k_norm_weight = load_norm_bf16(prefix + "self_attn.k_norm.weight");

            // QSA Indexer (M2 & W2)
            const std::string index_qk_name = prefix + "self_attn.indexer.index_qk_proj.weight";
            if (weights.has_host(index_qk_name) || weights.has(index_qk_name)) {
                const int indexer_out_dim = (cfg_.indexer_n_heads + cfg_.indexer_kv_heads) * cfg_.indexer_head_dim;
                if (is_mlx_ && weights.has_host(prefix + "self_attn.indexer.index_qk_proj.scales")) {
                    layer.owned_index_qk_weight = dequant_mlx_to_bf16(index_qk_name);
                    layer.index_qk_weight = &layer.owned_index_qk_weight;
                } else {
                    layer.index_qk_weight = &weights.upload(index_qk_name, ctx);
                }
                layer.index_qk_proj.init(ctx, *layer.index_qk_weight, hidden_size_, indexer_out_dim, false);
                const int indexer_k_dim = cfg_.indexer_kv_heads * cfg_.indexer_head_dim;
                const size_t k_offset = static_cast<size_t>(cfg_.indexer_n_heads * cfg_.indexer_head_dim) * hidden_size_;
                layer.index_k_weight = Tensor::view(
                    ctx, layer.index_qk_weight->data_as<bf16>() + k_offset,
                    {indexer_k_dim, hidden_size_});
                layer.index_k_proj.init(ctx, layer.index_k_weight, hidden_size_, indexer_k_dim, false);
                layer.index_q_norm_weight = load_norm_bf16(prefix + "self_attn.indexer.q_layernorm.weight");
                layer.index_k_norm_weight = load_norm_bf16(prefix + "self_attn.indexer.k_layernorm.weight");
            }
        }

        // MoE Router & Shared Expert
        layer.router_w = &weights.upload(prefix + "mlp.gate.weight", ctx);
        layer.router_gate.init(ctx, *layer.router_w, hidden_size_, cfg_.num_experts, false);

        if (is_mlx_ && weights.has_host(prefix + "mlp.shared_expert_gate.scales")) {
            layer.owned_shared_expert_gate_w = dequant_mlx_to_bf16(prefix + "mlp.shared_expert_gate.weight");
            layer.shared_expert_gate_w = &layer.owned_shared_expert_gate_w;
        } else {
            layer.shared_expert_gate_w = &weights.upload(prefix + "mlp.shared_expert_gate.weight", ctx);
        }
        layer.shared_expert_gate.init(ctx, *layer.shared_expert_gate_w, hidden_size_, 1, false);

        Projection shared_gate_proj, shared_up_proj;
        if (!init_quant_linear(prefix + "mlp.shared_expert.gate_proj.weight", shared_gate_proj) ||
            !init_quant_linear(prefix + "mlp.shared_expert.up_proj.weight", shared_up_proj) ||
            !init_quant_linear(prefix + "mlp.shared_expert.down_proj.weight", layer.shared_down_proj)) {
            return false;
        }
        std::string fused_gate_up_error;
        const bool sh_fused_ok = is_mlx_
            ? layer.shared_gate_up_proj.InitMlxAffineFusedRows(ctx, shared_gate_proj, shared_up_proj, &fused_gate_up_error)
            : layer.shared_gate_up_proj.InitNf4FusedRows(ctx, shared_gate_proj, shared_up_proj, &fused_gate_up_error);
        if (!sh_fused_ok) {
            if (error_message) *error_message = fused_gate_up_error;
            return false;
        }
        if (!is_mlx_ && s_bf16_absmax) {
            layer.shared_down_proj.CompactAbsmaxToBf16(ctx);
            layer.shared_gate_up_proj.CompactAbsmaxToBf16(ctx);
        }
        erase_quant(prefix + "mlp.shared_expert.gate_proj.weight");
        erase_quant(prefix + "mlp.shared_expert.up_proj.weight");
    }

    // PLE (Layer 1): staging slots hold one forward slice (up to prefill chunk),
    // not the full retained context, avoiding >2.5 GB VRAM/pinned bloat at 262K.
    const int ple_chunk_cap = std::min(
        max_seq_len_,
        std::max(8192, aila::config::ResolvePrefillChunkSize(8192, "AILA_Q35_PREFILL_CHUNK")));
    if (stage_cfg_.is_first_stage()) {
        const int ple_embed_dim = cfg_.ple_embed_dim > 0 ? cfg_.ple_embed_dim : hidden_size_;
        AILA_LOG_INFO("[Qwen4Exp] Initializing PLE (Layer 1, embed_dim=%d, staging_cap=%d)...", ple_embed_dim, ple_chunk_cap);
        if (!ple_.init(ctx, weights, 1, ple_chunk_cap, cfg_.rms_norm_eps, error_message, ple_embed_dim, /*defer_host_ram_offload=*/true)) {
            return false;
        }
    }

    // Expert Cache: AILA_Q4E_EXPERT_CACHE_MB, or by default the VRAM left after static weights
    // minus headroom for session state, prefill workspace and the desktop. On a 16 GB A770
    // driving a display, ~1 GB free after warmup already slowed every kernel ~2x (WDDM paging);
    // ~2 GB free did not.
    size_t expert_cache_bytes = 0;
    // Keep the admission accounting on the same KV layout the session builder
    // allocates: bf16, or the opt-in int8 codes plus the two per-token F32
    // scale tensors. A single source lives in SessionMemory.
    const bool int8_kv = KvQuantInt8();
    const size_t kv_element_bytes = int8_kv ? 1 : sizeof(bf16);
    const int expert_cache_mb = aila::env::read_int("AILA_Q4E_EXPERT_CACHE_MB", 0);
    const bool dflash2_enabled = !aila::env::read_string("AILA_DFLASH2_MODEL", "").empty();
    const bool mtp_enabled = !dflash2_enabled &&
                             (aila::env::read_flag("AILA_Q4E_MTP_DRAFT", false) ||
                              aila::env::read_flag("AILA_Q4E_SERVER_MTP", false));
    const auto kv_stream_plan = aila::memory::qwen4exp_kv_stream_plan(max_seq_len_, 0, kv_element_bytes);
    const bool dxgi_budget_enabled = aila::env::read_flag("AILA_Q4E_DXGI_BUDGET", true);
    std::array<uint8_t, 8> dev_luid{};
    const bool has_dev_luid = ctx.query_device_luid(dev_luid);
    const auto dxgi_info = dxgi_budget_enabled
        ? (has_dev_luid ? aila::QueryDxgiLocalVramByLuid(dev_luid.data()) : aila::QueryDxgiLocalVram())
        : aila::DxgiLocalVramInfo{};
    size_t auto_vram_ceiling = 0;
    size_t auto_non_kv_reserve = 0;
    const int env_resident_sessions = aila::env::read_int("AILA_Q4E_RESIDENT_SESSIONS", 0);
    const size_t requested_resident_sessions = env_resident_sessions > 0
        ? static_cast<size_t>(env_resident_sessions)
        : std::max<size_t>(1, requested_resident_sessions_);
    reserved_resident_sessions_ = requested_resident_sessions;
    resolved_kv_resident_tokens_ = kv_stream_plan.enabled ? kv_stream_plan.residentTokens : 0;
    if (expert_cache_mb > 0) {
        expert_cache_bytes = static_cast<size_t>(expert_cache_mb) << 20;
    } else {
        size_t vram = ctx.queue().get_device().get_info<sycl::info::device::global_mem_size>();
        if (ctx.device_allocation_limit() > 0) vram = std::min(vram, ctx.device_allocation_limit());
        const size_t total_full_layers = std::max<size_t>(1, static_cast<size_t>(cfg_.num_hidden_layers) / 4u);
        size_t full_layers = 0;
        size_t linear_layers = 0;
        for (int l = stage_l_begin; l < stage_l_end; ++l) {
            if (layers_[static_cast<size_t>(l)].is_linear) ++linear_layers;
            else ++full_layers;
        }
        const size_t device_kv_cap = kv_stream_plan.enabled
            ? static_cast<size_t>(kv_stream_plan.residentTokens)
            : static_cast<size_t>(max_seq_len_);
        const auto kv_layout = aila::memory::qwen4exp_kv_bytes(
            cfg_, device_kv_cap, kv_element_bytes);
        const size_t kv_bytes = (kv_layout.kv / total_full_layers) * full_layers;
        const size_t kv_scale_bytes = (kv_layout.scales / total_full_layers) * full_layers;
        const size_t kv_stream_map_bytes = kv_stream_plan.enabled
            ? full_layers * aila::memory::qwen4exp_kv_stream_map_bytes_per_layer(
                kv_stream_plan.blockCount, kv_stream_plan.slotCount)
            : 0;
        const size_t indexer_k_bytes = full_layers * cfg_.indexer_head_dim * sizeof(bf16) * static_cast<size_t>(max_seq_len_);
        const bool tail_only_indexer_k = aila::memory::qwen4exp_tail_only_indexer_k(max_seq_len_, kv_stream_plan.enabled);
        const size_t device_indexer_k_bytes = tail_only_indexer_k
            ? (full_layers * 8u * cfg_.indexer_head_dim * sizeof(bf16))
            : (kv_stream_plan.enabled ? 0u : indexer_k_bytes);
        const size_t host_indexer_k_bytes = (kv_stream_plan.enabled && !tail_only_indexer_k) ? indexer_k_bytes : 0u;
        const size_t indexer_compressed_k_bytes = full_layers * (static_cast<size_t>(max_seq_len_) / 4) * cfg_.indexer_head_dim * sizeof(bf16);
        const size_t recurrent_bytes = linear_layers *
            (static_cast<size_t>(linear_kv_heads_) * 128u * 128u + 3u * static_cast<size_t>(linear_qkv_dim_)) * sizeof(float);
        const size_t non_kv_session_state = device_indexer_k_bytes + indexer_compressed_k_bytes + recurrent_bytes;
        const size_t total_session_state = kv_bytes + kv_scale_bytes + kv_stream_map_bytes + non_kv_session_state;
        const int raw_reserve_mb = aila::config::ResolveVramReserveMb(1050, "AILA_Q4E_VRAM_RESERVE_MB");
        const bool tail_only_reserve = aila::env::read_flag("AILA_Q4E_VRAM_RESERVE_TAIL_ONLY", false);
        const int effective_reserve_mb =
            (tail_only_reserve && stage_cfg_.is_pipeline() && !stage_cfg_.is_last_stage())
                ? 1050
                : raw_reserve_mb;
        const size_t max_reserve =
            static_cast<size_t>(std::max(0, effective_reserve_mb)) << 20;
        const int prefill_chunk_cap = std::min(
            max_seq_len_,
            std::max(64, aila::config::ResolvePrefillChunkSize(8192, "AILA_Q35_PREFILL_CHUNK")));
        size_t mtp_shared_reserve = 0;
        size_t mtp_session_bytes = 0;
        if (mtp_enabled) {
            const int mtp_cap = std::clamp(
                aila::env::read_int("AILA_Q4E_MTP_MAX_CONTEXT", 262144),
                2,
                std::max(2, max_seq_len_));
            const size_t ple_ckpt_floats = stage_cfg_.is_first_stage()
                ? (9u * static_cast<size_t>(hc_hidden)) : 0u;
            const size_t mtp_checkpoint_bytes =
                (linear_layers * (static_cast<size_t>(linear_kv_heads_) * 128u * 128u + 3u * static_cast<size_t>(linear_qkv_dim_)) +
                 ple_ckpt_floats) * sizeof(float);
            const size_t stage_layers_n = static_cast<size_t>(std::max(1, stage_layer_end() - stage_layer_begin()));
            const size_t mtp_stage_runtime_bytes =
                mtp_checkpoint_bytes +
                stage_layers_n * 4u * static_cast<size_t>(linear_all_dim_) * sizeof(bf16) +
                (static_cast<size_t>(2) << 20);
            if (stage_cfg_.is_last_stage()) {
                const int mtp_hidden_rows_cap = std::min(mtp_cap, 512);
                const size_t mtp_hidden_rows_bytes =
                    static_cast<size_t>(mtp_hidden_rows_cap) * static_cast<size_t>(hc_hidden) * sizeof(bf16);
                mtp_session_bytes = Qwen4ExpMtpRuntime::SessionBytes(mtp_cap, int8_kv);
                const int default_draft_slots = (cfg_.num_experts <= 256) ? cfg_.num_experts : 64;
                const int draft_slots = std::clamp(
                    aila::env::read_int("AILA_Q4E_MTP_DRAFT_SLOTS", default_draft_slots),
                    std::min(cfg_.num_experts, 64), cfg_.num_experts);
                const size_t extra_draft_slots = static_cast<size_t>(std::max(0, draft_slots - 64));
                const size_t draft_slot_bytes =
                    size_t(3) * static_cast<size_t>(cfg_.moe_intermediate_size) * static_cast<size_t>(hidden_size_ / 2) +
                    size_t(3) * static_cast<size_t>(cfg_.moe_intermediate_size) * static_cast<size_t>(hidden_size_ / 64);
                const size_t mtp_draft_base = ((cfg_.num_experts == 512)
                    ? (static_cast<size_t>(705) << 20)
                    : (static_cast<size_t>(160) << 20)) + extra_draft_slots * draft_slot_bytes;
                mtp_shared_reserve = mtp_draft_base + mtp_hidden_rows_bytes + mtp_stage_runtime_bytes +
                    size_t{4u} * static_cast<size_t>(cfg_.vocab_size) * sizeof(bf16);
            } else {
                mtp_shared_reserve = mtp_stage_runtime_bytes;
            }
        }
        // Estimate peak workspace allocated by ensure_runtime_buffers(prefill_chunk_cap)
        // plus WarmupPrefillKernels (linear_scratch_.weight_bf16 + xmx_scratch_)
        // and PLE staging_cap.
        const int ws_attn_cap = prefill_attention_tile_ ? std::min(prefill_chunk_cap, prefill_attention_tile_) : prefill_chunk_cap;
        constexpr int ws_dense_limit = 2052;
        const int ws_dense_cap = std::min(ws_attn_cap, ws_dense_limit);
        const int ws_dense_kv_cap = std::min(max_seq_len_, ws_dense_limit);
        const int ws_idx_out_dim = (cfg_.indexer_n_heads + cfg_.indexer_kv_heads) * cfg_.indexer_head_dim;
        const int ws_idx_q_dim = cfg_.indexer_n_heads * cfg_.indexer_head_dim;
        const size_t ws_qsa_base = std::max({
            size_t(ws_attn_cap) * size_t(full_fused_qkv_dim_) * sizeof(bf16),
            size_t(full_q_heads_) * size_t(ws_dense_cap) * size_t(ws_dense_cap) * sizeof(float),
            size_t(full_q_heads_) * size_t(ws_dense_cap) * size_t(ws_dense_kv_cap) * sizeof(float)});
        const size_t ws_qsa_tail =
            size_t(ws_attn_cap) * (size_t(full_q_dim_) * 2u + size_t(full_kv_dim_) * 2u +
                                   size_t(ws_idx_out_dim) + size_t(ws_idx_q_dim)) * sizeof(bf16);
        const size_t ws_kv_stage_half = kv_stream_plan.enabled
            ? size_t(full_kv_heads_) * size_t(max_seq_len_) * size_t(full_head_dim_) * kv_element_bytes
            : 0u;
        const size_t ws_kv_stage_scales = (kv_stream_plan.enabled && int8_kv)
            ? 2u * size_t(full_kv_heads_) * size_t(max_seq_len_) * sizeof(float)
            : 0u;
        const size_t ws_stage_peak = kv_stream_plan.enabled
            ? (std::max(ws_qsa_base, ws_kv_stage_half) + ws_qsa_tail + ws_kv_stage_half + ws_kv_stage_scales)
            : 0u;
        const size_t ws_gdn_peak = (gdn_chunk_mode_ > 0)
            ? (size_t(ws_attn_cap) * size_t(linear_all_dim_) * sizeof(bf16) +
               size_t(ws_attn_cap) * size_t(linear_kv_heads_) * 514u * sizeof(float))
            : size_t(ws_attn_cap) * size_t(linear_all_dim_) * sizeof(bf16);
        const size_t ws_phase_peak = std::max({
            ws_qsa_base + ws_qsa_tail,
            ws_stage_peak,
            ws_gdn_peak,
            size_t(prefill_chunk_cap) * (2u * static_cast<size_t>(hc_hidden) + static_cast<size_t>(hc_lowrank)) * sizeof(bf16),
            size_t(prefill_chunk_cap) * size_t(cfg_.num_experts_per_tok) * size_t(hidden_size_) * sizeof(float)});
        const bool ws_prefill_expert_xmx =
            aila::env::read_flag("AILA_Q4E_PREFILL_EXPERT_XMX", true);
        const bool ws_xmx_c1_f32 =
            aila::env::read_int("AILA_Q4E_PREFILL_EXPERT_XMX_W_F16", 0) != 0 ||
            aila::env::read_int("AILA_Q4E_PREFILL_EXPERT_XMX_C1_F32", 0) != 0;
        const size_t ws_xmx_gu_bytes =
            size_t(16) * 2u * static_cast<size_t>(cfg_.moe_intermediate_size) * static_cast<size_t>(hidden_size_) * sizeof(bf16);
        const size_t ws_xmx_dn_bytes =
            size_t(16) * static_cast<size_t>(hidden_size_) * static_cast<size_t>(cfg_.moe_intermediate_size) * sizeof(bf16);
        const size_t ws_xmx_act_bytes =
            size_t(4096) * (static_cast<size_t>(hidden_size_) * (sizeof(bf16) + sizeof(float)) +
                            static_cast<size_t>(cfg_.moe_intermediate_size) * sizeof(bf16) +
                            (ws_xmx_c1_f32 ? 2u * static_cast<size_t>(cfg_.moe_intermediate_size) * sizeof(float) : 0u));
        const size_t ws_xmx_scratch_bytes = ws_prefill_expert_xmx
            ? (2u * (ws_xmx_gu_bytes + ws_xmx_dn_bytes) + ws_xmx_act_bytes + (static_cast<size_t>(8) << 20))
            : 0u;
        const size_t ws_linear_scratch_bytes =
            size_t(linear_all_dim_) * size_t(hidden_size_) * sizeof(bf16);
        const size_t ws_ple_staging_bytes =
            2u * size_t(prefill_chunk_cap) * size_t(hidden_size_) * sizeof(bf16);
        const bool ws_has_qsa = layers_.size() > 3 && layers_[3].index_qk_weight != nullptr;
        const int ws_comp_ratio = cfg_.indexer_compress_ratio > 0 ? cfg_.indexer_compress_ratio : 4;
        const int ws_block_topk = (cfg_.indexer_budget > 0 ? cfg_.indexer_budget : 2048) / ws_comp_ratio;
        const int ws_decode_scores_cap = ws_has_qsa
            ? std::min(max_seq_len_, std::max(4096, ws_block_topk * ws_comp_ratio + 128))
            : max_seq_len_;
        const int ws_decode_tiles = ws_has_qsa
            ? std::max(68, (ws_decode_scores_cap + 127) / 128)
            : ((max_seq_len_ + 127) / 128);
        const size_t ws_persistent_bufs =
            size_t(prefill_chunk_cap) * (static_cast<size_t>(hc_hidden) + 2u * size_t(hidden_size_)) * sizeof(bf16) +
            size_t(ws_attn_cap) * size_t(full_q_dim_) * sizeof(bf16) +
            size_t(full_q_heads_) * size_t(ws_decode_scores_cap) * sizeof(float) +
            size_t(full_q_heads_) * size_t(ws_decode_tiles) * size_t(full_head_dim_ == 256 ? 272 : 144) * sizeof(float) +
            ws_xmx_scratch_bytes + ws_linear_scratch_bytes + ws_ple_staging_bytes +
            (static_cast<size_t>(160) << 20); // qsa_tile_* + indexer_* + expert_*_dev + L0 runtime headroom (Aurex native XMX eliminated oneDNN JIT scratch)
        size_t workspace_reserve = ws_phase_peak + ws_persistent_bufs;
        if (stage_cfg_.is_pipeline() && cfg_.num_experts >= 512) {
            // Probe D showed 512-expert PP prefill needs ~674 MiB beyond the
            // single-stage workspace estimate (sessions=1 or snapshot=0 at pp=4096).
            constexpr size_t kPpLargeMoePrefillHeadroom = static_cast<size_t>(768) << 20;
            workspace_reserve += kPpLargeMoePrefillHeadroom;
        }

        size_t effective_vram_ceiling = vram > max_reserve ? (vram - max_reserve) : 0;
        if (dxgi_info.valid && ctx.device_allocation_limit() == 0) {
            const uint64_t own_alloc = ctx.current_allocated_bytes();
            const uint64_t other_used = dxgi_info.currentUsageBytes > own_alloc
                ? (dxgi_info.currentUsageBytes - own_alloc) : 0;
            const size_t dxgi_avail_proc = dxgi_info.budgetBytes > other_used
                ? static_cast<size_t>(dxgi_info.budgetBytes - other_used) : 0;
            constexpr size_t kDxgiDriverSafetyMargin = static_cast<size_t>(512) << 20;
            const size_t dxgi_ceiling = dxgi_avail_proc > kDxgiDriverSafetyMargin
                ? (dxgi_avail_proc - kDxgiDriverSafetyMargin) : 0;
            effective_vram_ceiling = std::min(effective_vram_ceiling, dxgi_ceiling);
            AILA_LOG_INFO(
                "[Qwen4Exp] DXGI VRAM Budget: hw=%.0f MB budget=%.0f MB other_used=%.0f MB avail=%.0f MB ceiling=%.0f MB",
                vram / (1024.0 * 1024.0),
                dxgi_info.budgetBytes / (1024.0 * 1024.0),
                other_used / (1024.0 * 1024.0),
                dxgi_info.availableBytes / (1024.0 * 1024.0),
                effective_vram_ceiling / (1024.0 * 1024.0));
        }

        if (stage_cfg_.vram_share_divisor > 1) {
            effective_vram_ceiling /= static_cast<size_t>(stage_cfg_.vram_share_divisor);
        }
        const size_t min_bytes = static_cast<size_t>(1024) << 20;
        const size_t per_session_vram = total_session_state + mtp_session_bytes;
        const size_t fixed_reserve = mtp_shared_reserve + workspace_reserve;
        const auto residency_plan = aila::memory::qwen4exp_plan_session_residency(
            requested_resident_sessions,
            effective_vram_ceiling,
            ctx.current_allocated_bytes(),
            fixed_reserve,
            per_session_vram,
            min_bytes);
        reserved_resident_sessions_ = residency_plan.admittedSessions;
        expert_cache_bytes = residency_plan.expertCacheBytes;
        auto_vram_ceiling = effective_vram_ceiling;
        auto_non_kv_reserve =
            reserved_resident_sessions_ * (non_kv_session_state + mtp_session_bytes) +
            mtp_shared_reserve + workspace_reserve;

        if (residency_plan.capped) {
            AILA_LOG_WARN(
                "[Qwen4Exp] Resident session VRAM reservation capped: requested=%zu admitted=%zu "
                "per_session=%.1f MB (extra sessions will offload to host RAM when idle)",
                residency_plan.requestedSessions,
                residency_plan.admittedSessions,
                per_session_vram / (1024.0 * 1024.0));
        }

        AILA_LOG_INFO(
            "[Qwen4Exp] Memory Admission Accounting: Total VRAM=%.0f MB, Static Weights=%.1f MB, "
            "Session State=%zu x %.1f MB (KV=%.1f MB element_bytes=%zu kv_scales=%.1f MB, IndexerK=%.1f MB, "
            "IndexerCompressedK=%.1f MB, Recurrent=%.1f MB), MTP=%.1f MB, Workspace=%.1f MB, "
            "Reserve Headroom=%.0f MB, Expert Cache=%.0f MB",
            vram / (1024.0 * 1024.0),
            ctx.current_allocated_bytes() / (1024.0 * 1024.0),
            reserved_resident_sessions_,
            total_session_state / (1024.0 * 1024.0),
            kv_bytes / (1024.0 * 1024.0),
            kv_element_bytes,
            kv_scale_bytes / (1024.0 * 1024.0),
            device_indexer_k_bytes / (1024.0 * 1024.0),
            indexer_compressed_k_bytes / (1024.0 * 1024.0),
            recurrent_bytes / (1024.0 * 1024.0),
            (mtp_shared_reserve + reserved_resident_sessions_ * mtp_session_bytes) / (1024.0 * 1024.0),
            workspace_reserve / (1024.0 * 1024.0),
            max_reserve / (1024.0 * 1024.0),
            expert_cache_bytes / (1024.0 * 1024.0));
        if (kv_stream_plan.enabled) {
            const size_t host_kv_bytes = aila::memory::qwen4exp_kv_bytes(
                cfg_, static_cast<size_t>(max_seq_len_), kv_element_bytes).total();
            AILA_LOG_INFO(
                "[Qwen4Exp] KV Streaming: enabled=1 initial_resident_tokens=%d n_slots=%d logical_blocks=%d "
                "device_kv_mb=%.1f host_kv_mb=%.1f host_indexer_k_mb=%.1f",
                kv_stream_plan.residentTokens, kv_stream_plan.slotCount, kv_stream_plan.blockCount,
                (kv_bytes + kv_scale_bytes + kv_stream_map_bytes) / (1024.0 * 1024.0),
                host_kv_bytes / (1024.0 * 1024.0),
                host_indexer_k_bytes / (1024.0 * 1024.0));
        }
    }
    // GPU experts and native RAM experts are complementary owners. Keep
    // embed_tokens in pageable host memory by default (large-page lock is opt-in)
    // so 1.18 GiB does not stay pinned against PLE's mmap working set.
    if (embed_mlx_host_.valid()) {
        const size_t w_bytes = static_cast<size_t>(embed_mlx_host_.vocab) * static_cast<size_t>(hidden_size_ / 2);
        const size_t s_bytes = static_cast<size_t>(embed_mlx_host_.vocab) * static_cast<size_t>(hidden_size_ / 64) * sizeof(bf16);
        const size_t total = w_bytes + 2u * s_bytes;
#ifdef _WIN32
        resident_embedding_ = VirtualAlloc(nullptr, total, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
        if (!resident_embedding_) throw std::bad_alloc();
#else
        resident_embedding_ = std::malloc(total);
        if (!resident_embedding_) throw std::bad_alloc();
#endif
        resident_embedding_large_pages_ = false;
        auto* base = static_cast<uint8_t*>(resident_embedding_);
        std::memcpy(base, embed_mlx_host_.weight, w_bytes);
        std::memcpy(base + w_bytes, embed_mlx_host_.scales, s_bytes);
        std::memcpy(base + w_bytes + s_bytes, embed_mlx_host_.biases, s_bytes);
        embed_mlx_host_.weight = reinterpret_cast<const uint32_t*>(base);
        embed_mlx_host_.scales = reinterpret_cast<const bf16*>(base + w_bytes);
        embed_mlx_host_.biases = reinterpret_cast<const bf16*>(base + w_bytes + s_bytes);
    } else if (embed_host_.valid()) {
        static const bool s_embed_large_pages =
            aila::config::ResolveHostArenaLargePages(false, "AILA_Q4E_EMBED_LARGE_PAGES");
        if (s_embed_large_pages) {
            resident_embedding_ = ctx.alloc_large_host(embed_host_.bytes);
            resident_embedding_large_pages_ = true;
        } else {
#ifdef _WIN32
            resident_embedding_ = VirtualAlloc(nullptr, embed_host_.bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
            if (!resident_embedding_) throw std::bad_alloc();
#else
            resident_embedding_ = std::malloc(embed_host_.bytes);
            if (!resident_embedding_) throw std::bad_alloc();
#endif
            resident_embedding_large_pages_ = false;
        }
        std::memcpy(resident_embedding_, embed_host_.ptr, embed_host_.bytes);
        embed_host_.ptr = static_cast<const uint8_t*>(resident_embedding_);
    }
    aila::AdaptiveCacheConfig cache_cfg;
    cache_cfg.layer_begin = stage_l_begin;
    cache_cfg.layer_end = stage_l_end;
    cache_cfg.num_layers=cfg_.num_hidden_layers;
    cache_cfg.num_experts_per_layer=cfg_.num_experts;
    cache_cfg.hidden_size=hidden_size_;
    cache_cfg.moe_intermediate_size=cfg_.moe_intermediate_size;
    cache_cfg.is_mlx_affine = is_mlx_;
    cache_cfg.compact_nested = !is_mlx_;
    int staging_slots=aila::env::read_int_raw("AILA_Q4E_STAGING_SLOTS", 16);
    cache_cfg.staging_slots_per_buffer=std::clamp(
        staging_slots, 1, aila::AdaptiveCacheConfig::kMaxStagingSlots);
    const size_t slot_bytes = is_mlx_
        ? (size_t(3) * hidden_size_ * cfg_.moe_intermediate_size * 9 / 16)
        : (size_t(3) * hidden_size_ * cfg_.moe_intermediate_size * 33 / 64);
    // The 32K session and prefill projections reserve more VRAM than the CLI's
    // 4K smoke. Fit the cache after those reservations, including both banks.
    // The hard cap only guards against pathological budgets; raise it when a
    // smaller KV layout (AILA_KV_QUANT_FORMAT=int8) frees device bytes.
    // 3,456 = 72 slots/layer * 48 layers, so the auto VRAM budget (not the
    // guard) decides residency; the slot count still clamps to
    // expert_cache_bytes/slot_bytes minus the staging banks below.
    const int total_model_experts = cfg_.num_hidden_layers * cfg_.num_experts;
    const int stage_experts = std::max(1, stage_l_end - stage_l_begin) * cfg_.num_experts;
    const int default_max_gpu_slots = stage_cfg_.is_pipeline()
        ? stage_experts
        : ((cfg_.num_hidden_layers == 48 && cfg_.num_experts == 512)
            ? (mtp_enabled ? 3072 : (lmHeadQ8Enabled_ ? 3456 : 3360))
            : total_model_experts);
    const int max_gpu_slots = aila::env::read_int("AILA_Q4E_MAX_GPU_SLOTS", default_max_gpu_slots);
    // Reserve the staging banks by their configured depth (2 buffers).
    const int staging_reserve_slots = 2 * cache_cfg.staging_slots_per_buffer;
    cache_cfg.num_gpu_slots=std::min(
        stage_experts,
        std::min(max_gpu_slots, int(expert_cache_bytes/slot_bytes)-staging_reserve_slots));
    if (cache_cfg.num_gpu_slots<=0) {
        if (error_message) *error_message="Qwen4Exp resident cache exceeds the admitted VRAM budget";
        return false;
    }
    const auto hotset_profile_path=aila::env::read_string("AILA_Q4E_HOTSET_PROFILE","");
    const bool profile_hotset=!hotset_profile_path.empty();
    const auto hotset_export_path=aila::env::read_string("AILA_Q4E_HOTSET_EXPORT","");
    const bool export_hotset=!hotset_export_path.empty();
    std::vector<std::pair<int,int>> initial_ranked_profile;
    if (profile_hotset || export_hotset) {
        // Build the same source-byte identity used by the legacy cache. The
        // adaptive arena's expert payload is always compact nested NF4.
        std::vector<aila::ExpertLayerSource> profile_sources(cfg_.num_hidden_layers);
        for (int layer=0;layer<cfg_.num_hidden_layers;++layer) {
            const std::string prefix="model.language_model.layers."+std::to_string(layer)+".mlp.experts.";
            auto& source=profile_sources[layer];
            std::string detail;
            const auto gate_up_base=prefix+"gate_up_proj",down_base=prefix+"down_proj";
            const auto gate_up_name=weights.has_host(gate_up_base)?gate_up_base:gate_up_base+".weight";
            const auto down_name=weights.has_host(down_base)?down_base:down_base+".weight";
            if (!LoadBnb4BitHostRef(weights,gate_up_name,source.gate_up,&detail,hidden_size_) ||
                !LoadBnb4BitHostRef(weights,down_name,source.down,&detail,cfg_.moe_intermediate_size)) {
                if (error_message) *error_message="Cannot validate AILA_Q4E_HOTSET_PROFILE identity: "+detail;
                return false;
            }
            source.valid=true;
        }
        const std::string identity=Qwen4ExpHotsetPolicy::MakeIdentity(profile_sources,
            cfg_.num_hidden_layers,cfg_.num_experts,hidden_size_,cfg_.moe_intermediate_size,64,true);
        if (profile_hotset) {
            Qwen4ExpHotsetPolicy policy;
            policy.Init(cfg_.num_hidden_layers,cfg_.num_experts);
            try {
                policy.Load(hotset_profile_path,identity);
            } catch (const std::exception& e) {
                if (error_message) *error_message=e.what();
                return false;
            }
            const size_t resident_rank_count=static_cast<size_t>(
                std::max(0, cache_cfg.num_gpu_slots));
            initial_ranked_profile.reserve(std::min(resident_rank_count, policy.ranking.size()));
            for (const int key : policy.ranking) {
                if (initial_ranked_profile.size() >= resident_rank_count) break;
                if (key < 0) continue;
                const int layer = key / cfg_.num_experts;
                if (layer < stage_l_begin || layer >= stage_l_end) continue;
                initial_ranked_profile.emplace_back(layer, key % cfg_.num_experts);
            }
            AILA_LOG_INFO("[Q4E Adaptive Residency] profile=%s identity=%s profile_total_keys=%zu "
                          "ranked_keys=%zu admitted_slots=%d kv_element_bytes=%zu",
                hotset_profile_path.c_str(),identity.c_str(),policy.ranking.size(),
                initial_ranked_profile.size(),cache_cfg.num_gpu_slots,kv_element_bytes);
        }
        // P3: opt-in routing collector for offline hotset re-ranking. The
        // adaptive cache never re-ranks online, so a calibration run exports
        // the full 24576-key profile at teardown in the legacy format.
        if (export_hotset) {
            export_policy_.Init(cfg_.num_hidden_layers,cfg_.num_experts);
            export_identity_=identity;
            export_path_=hotset_export_path;
            export_enabled_=true;
            AILA_LOG_INFO("[Q4E Hotset] adaptive export enabled: path=%s decode+prefill counts -> full profile",
                export_path_.c_str());
        }
    }
    load_mark("weights+embedding prep (before adaptive allocate)");
    if (!adaptive_cache_.Allocate(ctx,cache_cfg,error_message)) return false;
    if (kv_stream_plan.enabled && auto_vram_ceiling > 0 &&
        aila::env::read_string("AILA_Q4E_KV_RESIDENT_TOKENS", "").empty()) {
        size_t stage_full = 0;
        for (int l = stage_l_begin; l < stage_l_end; ++l) {
            if (!layers_[static_cast<size_t>(l)].is_linear) ++stage_full;
        }
        const size_t total_full = std::max<size_t>(1, static_cast<size_t>(cfg_.num_hidden_layers) / 4u);
        // If full GPU-resident KV disables kv_stream, ensure_runtime_buffers won't need ws_kv_stage
        // (~1.04 GB at 512K INT8), so evaluate full-residency feasibility against reclaimed workspace too.
        const size_t committed_stream = ctx.current_allocated_bytes() + auto_non_kv_reserve;
        const size_t budget_stream = auto_vram_ceiling > committed_stream ? (auto_vram_ceiling - committed_stream) : 0;
        const size_t ws_kv_stage_est =
            2u * size_t(full_kv_heads_) * size_t(max_seq_len_) * size_t(full_head_dim_) * kv_element_bytes +
            (int8_kv ? 2u * size_t(full_kv_heads_) * size_t(max_seq_len_) * sizeof(float) : 0u);
        const size_t budget_full_check = budget_stream + ws_kv_stage_est;
        const size_t full_stage_kv_bytes =
            (aila::memory::qwen4exp_kv_bytes(cfg_, static_cast<size_t>(max_seq_len_), kv_element_bytes).total() / total_full) *
            stage_full;
        bool forced_stream = false;
        const bool has_stream_env = aila::env::read_flag_if_present("AILA_Q4E_KV_STREAM", &forced_stream);
        const size_t per_sess_full_budget = budget_full_check / std::max<size_t>(1, reserved_resident_sessions_);
        if (!(has_stream_env && forced_stream) && full_stage_kv_bytes <= per_sess_full_budget) {
            resolved_kv_resident_tokens_ = max_seq_len_;
            AILA_LOG_INFO(
                "[Qwen4Exp] KV Streaming AutoTier: FULL GPU-RESIDENT KV unlocked! "
                "stage_full_layers=%zu budget_mb=%.1f resident_sessions=%zu full_kv_per_sess_mb=%.1f (PCIe staging OFF)",
                stage_full, budget_full_check / (1024.0 * 1024.0),
                reserved_resident_sessions_, full_stage_kv_bytes / (1024.0 * 1024.0));
        } else {
            const size_t per_session_kv_budget =
                budget_stream / std::max<size_t>(1, reserved_resident_sessions_);
            resolved_kv_resident_tokens_ = aila::memory::qwen4exp_kv_stream_select_auto_resident_tokens(
                cfg_, max_seq_len_, per_session_kv_budget, kv_element_bytes, stage_full);
            const auto auto_plan = aila::memory::qwen4exp_kv_stream_plan(
                max_seq_len_, resolved_kv_resident_tokens_, kv_element_bytes);
            const size_t auto_kv_bytes =
                (aila::memory::qwen4exp_kv_bytes(cfg_, static_cast<size_t>(auto_plan.residentTokens), kv_element_bytes).total() / total_full) *
                stage_full;
            AILA_LOG_INFO(
                "[Qwen4Exp] KV Streaming AutoTier: stage_full_layers=%zu budget_for_kv_mb=%.1f resident_sessions=%zu "
                "per_session_kv_budget_mb=%.1f resident_tokens=%d n_slots=%d stage_device_kv_mb=%.1f",
                stage_full, budget_stream / (1024.0 * 1024.0),
                reserved_resident_sessions_,
                per_session_kv_budget / (1024.0 * 1024.0),
                auto_plan.residentTokens, auto_plan.slotCount,
                auto_kv_bytes / (1024.0 * 1024.0));
        }
    }
    auto gpu_owners=adaptive_cache_.InitializeResidency(
        profile_hotset ? &initial_ranked_profile : nullptr);
    load_mark("adaptive_cache.Allocate+InitializeResidency");
    aila::HostArenaConfig arena_cfg;
    arena_cfg.num_layers=cfg_.num_hidden_layers; arena_cfg.num_experts_per_layer=cfg_.num_experts;
    arena_cfg.layer_begin = stage_l_begin; arena_cfg.layer_end = stage_l_end;
    arena_cfg.hidden_size=hidden_size_; arena_cfg.moe_intermediate_size=cfg_.moe_intermediate_size;
    arena_cfg.is_mlx_affine = is_mlx_;
    arena_cfg.compact_nested = !is_mlx_;
    if (!host_arena_.Allocate(ctx,arena_cfg,error_message,gpu_owners)) return false;
    load_mark("host_arena.Allocate");
    AILA_LOG_INFO("[Qwen4Exp] Loading native RAM complement: %zu experts, %.2f GiB; GPU-only experts=%d (stage=%d)",
        host_arena_.ResidentExperts(),host_arena_.TotalAllocatedBytes()/double(1ULL<<30),adaptive_cache_.NumGpuSlots(), stage_cfg_.stage_id);
    if (!host_arena_.LoadFromModelWeights(weights,error_message)) return false;
    load_mark("host_arena.LoadFromModelWeights");
    if (stage_cfg_.is_first_stage() && ple_.maybe_offload_shards_to_host_ram()) {
        load_mark("ple.offload_shards_to_host_ram");
    }
    adaptive_cache_.FinishInitialLoad(ctx.queue());
    load_mark("FinishInitialLoad");
    copy_q_=std::make_unique<sycl::queue>(ctx.queue().get_context(),ctx.queue().get_device(),
        [](sycl::exception_list exceptions) noexcept {
            for (const auto& e : exceptions) {
                try {
                    if (e) std::rethrow_exception(e);
                } catch (const std::exception& ex) {
                    std::fprintf(stderr, "[copy_q_ async exception] %s\n", ex.what());
                } catch (...) {
                    std::fprintf(stderr, "[copy_q_ async exception] unknown\n");
                }
            }
        },
        sycl::property_list{sycl::property::queue::in_order()});
    prefill_expert_uses_.assign(cfg_.num_experts,0);
    prefill_unique_.reserve(cfg_.num_experts);
    adaptive_prefill_slots_.resize(cfg_.num_experts);
    AILA_LOG_INFO("[Qwen4Exp] Adaptive residency ready: expert_mmap_fallback=0 small_host_staging_mib=%.1f",
        adaptive_cache_.TotalStagingBytes()/double(1ULL<<20));

    ensure_runtime_buffers(ctx, 1);
    load_mark("runtime buffers (ensure_runtime_buffers)");
    cold_mode_ = aila::env::read_int("AILA_Q4E_COLD_MODE",0);
    if(profile_hotset && !cold_mode_)cold_mode_=1;
    resident_prefill_ = false;
    if(cold_mode_<0 || cold_mode_>2)throw std::invalid_argument("Cold mode must be 0/1/2");
    resident_decode_mode_ = cold_mode_ ? 2 : 0;
    if (resident_decode_mode_ < 0 || resident_decode_mode_ > 2) {
        if (error_message) *error_message = "Resident decode currently supports GPU-only mode 0/1/2";
        return false;
    }
    resident_down_ = Tensor::allocate(ctx, {cfg_.num_experts_per_tok, hidden_size_}, aila::DType::f32);
    resident_weights_ = Tensor::allocate(ctx, {cfg_.num_experts_per_tok}, aila::DType::f32);
    AILA_LOG_DEBUG("[Q4E ResidentDecode] mode=%d adaptive_pipeline=1", resident_decode_mode_);
    const auto stage_cpu_partition = stage_cfg_.is_pipeline()
        ? ops::cpu::ResolvePpStageCorePartition(stage_cfg_.stage_id, stage_cfg_.stage_count)
        : ops::cpu::CpuCorePartitionInfo();
    expert_executor_.init(ctx,1,cfg_.num_experts_per_tok,hidden_size_,cfg_.moe_intermediate_size,
                          stage_cpu_partition);
    expert_executor_.set_copy_queue(copy_q_.get());
    if (stage_cfg_.is_pipeline() && stage_cpu_partition.partitioned) {
        const int total_cores = ops::cpu::PhysicalCoreCount();
        AILA_LOG_INFO("[Q4E CpuPool] stage=%d/%d partition=[%d,%d)/%d worker_core=%d tile_threads=%d pin=%d",
                      stage_cfg_.stage_id, stage_cfg_.stage_count,
                      stage_cpu_partition.base, stage_cpu_partition.end, total_cores,
                      ops::cpu::detail::CpuWorkerCoreForPlan(stage_cpu_partition, total_cores),
                      ops::cpu::ConfiguredTilePoolThreadsForPlan(stage_cpu_partition),
                      ops::cpu::TilePoolPinningEnabled() ? 1 : 0);
    }

    // With K-only indexer projection (A2) the engine's 2-token warmup completes no QSA block, so
    // it launches no QsaIndexerOps kernel. The first request would then pay that module's JIT
    // (~1.2 s on A770) inside its first prefill; compress one dummy block here to move it to load.
    for (const auto& layer : layers_) {
        if (layer.is_linear || !layer.index_k_norm_weight) continue;
        const int k_dim = cfg_.indexer_kv_heads * cfg_.indexer_head_dim;
        const int ratio = cfg_.indexer_compress_ratio > 0 ? cfg_.indexer_compress_ratio : 4;
        Tensor dummy_k = Tensor::allocate(ctx, {ratio, k_dim}, aila::DType::bf16);
        Tensor dummy_compressed = Tensor::allocate(ctx, {1, k_dim}, aila::DType::bf16);
        ctx.queue().memset(dummy_k.data(), 0, static_cast<size_t>(ratio) * k_dim * sizeof(bf16));
        ops::qsa_compress_key_blocks(ctx, dummy_k, *layer.index_k_norm_weight, dummy_compressed,
                                     0, 1, cfg_.rope.rope_theta, false, nullptr, nullptr, nullptr,
                                     0, 0, cfg_.rope.mrope_section[0], cfg_.rope.mrope_section[1],
                                     cfg_.rope.mrope_section[2]);
        ctx.synchronize();
        break;
    }
    const bool s_pred_ids_only = aila::env::read_flag("AILA_Q4E_PRED_IDS_ONLY", true);
    const bool s_dense_xmx = aila::env::read_flag("AILA_Q4E_PREFILL_XMX", true);
    const bool s_direct_io = aila::env::read_flag("AILA_Q4E_DIRECT_PREFILL_IO", true);
    const char* prefill_mode = "expert-major";
    AILA_LOG_INFO("[Qwen4Exp] Prefill MoE mode: %s, Router pred: %s",
                  prefill_mode, s_pred_ids_only ? "ids-only" : "full-softmax");
    AILA_LOG_INFO("[Qwen4Exp] Prefill Dense Linear: %s (direct_io=%s)",
                  s_dense_xmx ? "XMX Joint Matrix" : "oneDNN on-demand",
                  s_direct_io ? "enabled" : "disabled");
    AILA_LOG_INFO("[Qwen4Exp] Backend successfully loaded (%d layers, hidden=%d, experts=%d, top_k=%d, max_seq_len=%d)",
                  cfg_.num_hidden_layers, hidden_size_, cfg_.num_experts, cfg_.num_experts_per_tok, max_seq_len_);
    const size_t resident_embed_bytes = !resident_embedding_ ? 0u
        : (is_mlx_ ? embed_mlx_host_.total_bytes
                   : (embed_host_.bytes ? aila::memory::LargePageAllocationSize(embed_host_.bytes) : 0u));
    AILA_LOG_DEBUG("[Q4E ExecutionConfig] chunk=%d native_ram_mib=%.1f slots=%d dense_xmx=%d direct_io=%d phase_scratch=%d staging_experts=%d checkpoint=%s attn_tile=%d compact_acts=%d",
        aila::config::ResolvePrefillChunkSize(8192, "AILA_Q35_PREFILL_CHUNK"),
        (host_arena_.TotalAllocatedBytes() + resident_embed_bytes) / double(1ULL<<20), adaptive_cache_.NumGpuSlots(),
        int(s_dense_xmx), int(s_direct_io), int(aila::env::read_flag("AILA_Q4E_PHASE_SCRATCH", true)),
        adaptive_cache_.StagingSlotsPerBuffer(),
        aila::env::read_string("AILA_Q4E_INLINE_CHECKPOINT", "1").c_str(), prefill_attention_tile_, moe_compact_tile_);
    // If this is the pipeline head, initialize follower stages (1..S-1) and InterGpuTransport.
    if (stage_cfg_.stage_id == 0 && pp_device_indices.size() >= 2) {
        auto gpus = Context::enumerate_gpu_devices(/*discrete_only=*/false);
        if (gpus.empty()) {
            if (error_message) *error_message = "Qwen4Exp PP: no Level Zero GPU devices found";
            return false;
        }
        std::vector<sycl::device> stage_devs;
        stage_devs.reserve(pp_device_indices.size());
        for (int dev_idx : pp_device_indices) {
            if (dev_idx < 0 || dev_idx >= static_cast<int>(gpus.size())) {
                if (error_message) {
                    *error_message = "Qwen4Exp PP: requested device index " + std::to_string(dev_idx) +
                                     " out of range (detected " + std::to_string(gpus.size()) + " GPU(s))";
                }
                return false;
            }
            stage_devs.push_back(gpus[static_cast<size_t>(dev_idx)].device);
        }

        // Reuse Stage 0's sycl::context whenever target_dev is already a member of
        // stage0_sycl_ctx (both single-card Virtual PP and real same-driver dual-GPU
        // created via Context::create_primary_context); fall back to peer contexts otherwise.
        const sycl::context stage0_sycl_ctx = ctx.queue().get_context();
        const auto stage0_ctx_devs = stage0_sycl_ctx.get_devices();
        std::vector<sycl::device> peer_devs(stage_devs.begin() + 1, stage_devs.end());
        auto peer_sycl_ctxs = Context::build_stage_sycl_contexts(peer_devs);

        pp_peers_.clear();
        pp_peers_.reserve(pp_device_indices.size() - 1);
        int cursor = pp_layer_splits[0];
        for (size_t s = 1; s < pp_device_indices.size(); ++s) {
            PeerStage peer;
            peer.device_index = pp_device_indices[s];
            const sycl::device& target_dev = stage_devs[s];
#ifdef _WIN32
            constexpr bool kDefaultSharedCtx = false;
#else
            constexpr bool kDefaultSharedCtx = true;
#endif
            const bool allow_shared_ctx = aila::env::read_flag("AILA_PP_SHARED_CTX", kDefaultSharedCtx);
            const bool in_stage0_ctx = allow_shared_ctx &&
                std::find(stage0_ctx_devs.begin(), stage0_ctx_devs.end(), target_dev) != stage0_ctx_devs.end();
            const sycl::context& target_sycl_ctx =
                in_stage0_ctx ? stage0_sycl_ctx : peer_sycl_ctxs[s - 1];
            peer.ctx = std::make_unique<Context>(target_sycl_ctx, target_dev);
            peer.weights.borrow_host_index_from(weights, peer.ctx.get());
            peer.backend = std::make_unique<Qwen4ExpBnb4Backend>();
            peer.worker = std::make_unique<StageWorker>();

            int share_div = 0;
            for (size_t k = s; k < pp_device_indices.size(); ++k) {
                if (pp_device_indices[k] == pp_device_indices[s]) ++share_div;
            }
            PipelineStageConfig pcfg{};
            pcfg.stage_id = static_cast<int>(s);
            pcfg.stage_count = static_cast<int>(pp_device_indices.size());
            pcfg.layer_begin = cursor;
            pcfg.layer_end = cursor + pp_layer_splits[s];
            pcfg.vram_share_divisor = std::max(1, share_div);
            cursor += pp_layer_splits[s];
            peer.backend->SetPipelineStageConfig(pcfg);
            peer.backend->SetRequestedResidentSessions(requested_resident_sessions_);
            if (has_explicit_policy_) {
                peer.backend->SetExecutionPolicy(policy_);
            }
            if (kv_quant_int8_override_.has_value()) {
                peer.backend->SetKvQuantInt8(*kv_quant_int8_override_);
            }

            AILA_LOG_INFO("[Qwen4Exp PP] Loading follower Stage %d/%d: layers=[%d,%d) dev=%d (%s) vram_divisor=%d",
                          pcfg.stage_id, pcfg.stage_count, pcfg.layer_begin, pcfg.layer_end,
                          peer.device_index, gpus[static_cast<size_t>(peer.device_index)].name.c_str(),
                          pcfg.vram_share_divisor);
            if (!peer.backend->load(*peer.ctx, peer.weights, spec, max_seq_len, error_message)) {
                pp_peers_.clear();
                return false;
            }
            if (ops::cpu::TilePoolPinningEnabled()) {
                const auto peer_cpu_partition =
                    peer.backend->expert_executor_.cpu_core_partition();
                peer.worker->Submit([peer_cpu_partition] {
                    ops::cpu::PinCurrentThreadToNonWorkerCoresForPlan(peer_cpu_partition);
                });
                if (auto pin_error = peer.worker->Wait()) {
                    (void)pin_error;
                    if (error_message) *error_message =
                        "Qwen4Exp PP: failed to pin follower stage worker thread";
                    return false;
                }
            }
            pp_peers_.push_back(std::move(peer));
        }
        if (!pp_peers_.empty() && resolved_kv_resident_tokens_ > 0) {
            int min_res = resolved_kv_resident_tokens_;
            for (const auto& peer : pp_peers_) {
                const int pr = peer.backend->ResolvedKvResidentTokens();
                if (pr > 0) min_res = std::min(min_res, pr);
            }
            resolved_kv_resident_tokens_ = min_res;
            for (auto& peer : pp_peers_) {
                peer.backend->SetResolvedKvResidentTokens(min_res);
            }
        }
        if (!pp_peers_.empty() && embed_host_.valid()) {
            // Share Stage 0's locked host embedding table read-only with the tail stage
            // so tail-mounted MTP / DFlash2 drafters reuse it at zero extra RAM/VRAM.
            pp_peers_.back().backend->SetSharedEmbedHost(embed_host_);
        }

        std::vector<Context*> all_ctxs;
        all_ctxs.reserve(1 + pp_peers_.size());
        all_ctxs.push_back(&ctx);
        for (auto& p : pp_peers_) all_ctxs.push_back(p.ctx.get());
        // Pre-allocate 256 KiB per slot (covers decode batch=4 hidden4 + aux; grows on demand for prefill)
        pp_transport_ = aila::multigpu::CreateHostPinnedTransport(all_ctxs, 256ull * 1024ull);
        AILA_LOG_INFO("[Qwen4Exp PP] Pipeline ready: stages=%zu transport=%s boundary0_shared_ctx=%d",
                      1 + pp_peers_.size(), pp_transport_->Name(),
                      pp_transport_->UsesSharedContext(0) ? 1 : 0);
        bool distinct_pp_devs = true;
        for (size_t i = 0; i < pp_device_indices.size(); ++i) {
            for (size_t j = i + 1; j < pp_device_indices.size(); ++j) {
                if (pp_device_indices[i] == pp_device_indices[j]) distinct_pp_devs = false;
            }
        }
        if (distinct_pp_devs && !aila::env::read_flag("AILA_SKIP_PCIE_PROBE", false)) {
            std::vector<aila::multigpu::PcieBandwidthSample> samples;
            samples.reserve(1 + pp_peers_.size());
            auto record_stage = [&](int dev_idx, Context& stage_ctx) {
                const auto& g = gpus[static_cast<size_t>(dev_idx)];
                const auto bw = stage_ctx.measure_host_bandwidth_gbps();
                AILA_LOG_INFO("[Qwen4Exp PP] PCIe probe GPU[%d] '%s' %s (%s) VRAM=%s H2D=%.2f GB/s D2H=%.2f GB/s",
                              dev_idx, g.name.c_str(),
                              aila::multigpu::FormatPciId(g.vendor_id, g.device_id).c_str(),
                              aila::multigpu::GpuArchName(g.arch),
                              aila::multigpu::FormatGiB(g.global_mem_bytes).c_str(),
                              bw.first, bw.second);
                samples.push_back({dev_idx, g.name, bw.first, bw.second});
            };
            record_stage(pp_device_indices[0], ctx);
            for (auto& peer : pp_peers_) {
                record_stage(peer.device_index, *peer.ctx);
            }
            for (const auto& w : aila::multigpu::EvaluatePcieAsymmetry(samples, "pp")) {
                AILA_LOG_WARN("[Qwen4Exp PP] %s", w.c_str());
            }
        }
    }
    return true;
}

// ============================================================================
// Runtime Buffers
// ============================================================================

void Qwen4ExpBnb4Backend::EnsureStageHidden4Capacity(Context& ctx, int count) {
    ensure_runtime_buffers(ctx, std::max(1, count));
}

void Qwen4ExpBnb4Backend::ensure_runtime_buffers(Context& ctx, int seq_len) {
    // Optional preallocation floor: pay the chunk-8192 phase-scratch growth and
    // first-touch once (warmup/first call) instead of inside the first real
    // request, where it costs ~55-90 s of host/alloc time on this machine.
    static const int s_runtime_min_cap =
        std::max(0, aila::env::read_int("AILA_Q4E_RUNTIME_MIN_CAP", 0));
    if (s_runtime_min_cap > seq_len) seq_len = std::min(s_runtime_min_cap, max_seq_len_);
    if (seq_len <= runtime_seq_capacity_) return;
    // The resize replaces resident scratch pointers. Invalidate before the
    // first mutation so even a failed allocation cannot leave an old key valid.
    ++runtime_generation_;
    int cap = std::max(seq_len, runtime_seq_capacity_ == 0 ? std::min(max_seq_len_, 64) : runtime_seq_capacity_ * 2);
    cap = std::min(cap, max_seq_len_);
    if (cap < seq_len) cap = seq_len;
    // Growth is outside decode's steady-state path. Drain readers before any
    // old tensor/view backing store is replaced (including oneDNN consumers).
    ctx.synchronize();
    static const bool s_phase_scratch = aila::env::read_flag("AILA_Q4E_PHASE_SCRATCH", true);
    const bool s_expert_major = true;
    constexpr int kDensePrefillLimit = 2052;
    const int attn_cap = prefill_attention_tile_ ? std::min(cap, prefill_attention_tile_) : cap;
    const int dense_cap = std::min(attn_cap, kDensePrefillLimit);
    const int dense_kv_cap = std::min(max_seq_len_, kDensePrefillLimit);
    const int down_rows = moe_compact_tile_ ? std::max(moe_compact_tile_, std::min(cap,4)*cfg_.num_experts_per_tok)
                                             : cap*cfg_.num_experts_per_tok;
    if (moe_compact_tile_) {
        buf_.moe_window_sum = Tensor::allocate(ctx,{int64_t(cap)*hidden_size_*int64_t(sizeof(int64_t))},aila::DType::u8);
        if(!buf_.moe_compact_invalid.valid())buf_.moe_compact_invalid=Tensor::allocate(ctx,{1},aila::DType::s32);
        buf_.moe_inverse_map = Tensor::allocate(ctx,{cap,cfg_.num_experts_per_tok},aila::DType::s32);
    } else { buf_.moe_window_sum=Tensor{};buf_.moe_inverse_map=Tensor{}; }
    const auto align256 = [](size_t n) { return (n + 255u) & ~size_t(255u); };
    const bool alias_prefill_phases = s_phase_scratch && cap > 64;
    const int hc_hidden = 4 * hidden_size_;
    const int hc_lowrank = cfg_.hc_lowrank > 0 ? cfg_.hc_lowrank : (hidden_size_ / 8);
    const int shared_inter = cfg_.shared_expert_intermediate_size > 0
        ? cfg_.shared_expert_intermediate_size
        : cfg_.moe_intermediate_size;
    const size_t hc_n_bytes = align256(size_t(cap) * size_t(hc_hidden) * sizeof(bf16));
    const size_t hc_down_bytes = align256(size_t(cap) * size_t(hc_lowrank) * sizeof(bf16));
    const size_t hc_up_bytes = align256(size_t(cap) * size_t(hc_hidden) * sizeof(bf16));
    const size_t hc_phase_bytes = hc_n_bytes + hc_down_bytes + hc_up_bytes;
    const size_t moe_down_bytes = align256(size_t(down_rows) * size_t(hidden_size_) * sizeof(float));
    const size_t moe_router_bytes = align256(size_t(cap) * size_t(cfg_.num_experts) * sizeof(bf16));
    const size_t moe_h_bytes = align256(size_t(cap) * size_t(cfg_.num_experts_per_tok) * size_t(cfg_.moe_intermediate_size) * sizeof(bf16));
    const size_t moe_sh_gu_bytes = align256(size_t(cap) * size_t(2 * shared_inter) * sizeof(bf16));
    const size_t moe_sh_in_bytes = align256(size_t(cap) * size_t(shared_inter) * sizeof(bf16));
    const size_t moe_sh_out_bytes = align256(size_t(cap) * size_t(hidden_size_) * sizeof(bf16));
    const size_t moe_phase_bytes = moe_down_bytes +
        (alias_prefill_phases ? (moe_router_bytes + moe_h_bytes + moe_sh_gu_bytes + moe_sh_in_bytes + moe_sh_out_bytes) : 0u);
    const int indexer_out_dim = (cfg_.indexer_n_heads + cfg_.indexer_kv_heads) * cfg_.indexer_head_dim;
    const int indexer_q_dim = cfg_.indexer_n_heads * cfg_.indexer_head_dim;
    const bool int8_kv = KvQuantInt8();
    const size_t kv_elem_bytes = int8_kv ? 1u : sizeof(bf16);
    const auto kv_stream_plan = aila::memory::qwen4exp_kv_stream_plan(max_seq_len_, resolved_kv_resident_tokens_, kv_elem_bytes);
    const size_t kv_stage_k_max = (alias_prefill_phases && kv_stream_plan.enabled)
        ? align256(size_t(full_kv_heads_) * size_t(max_seq_len_) * size_t(full_head_dim_) * kv_elem_bytes)
        : 0u;
    const size_t kv_stage_v_max = kv_stage_k_max;
    const size_t kv_stage_scale_max = (alias_prefill_phases && kv_stream_plan.enabled && int8_kv)
        ? align256(size_t(full_kv_heads_) * size_t(max_seq_len_) * sizeof(float))
        : 0u;
    const size_t kv_stage_dense_pair = (alias_prefill_phases && kv_stream_plan.enabled)
        ? (align256(size_t(full_kv_heads_) * size_t(dense_kv_cap) * size_t(full_head_dim_) * kv_elem_bytes) * 2u +
           (int8_kv ? align256(size_t(full_kv_heads_) * size_t(dense_kv_cap) * sizeof(float)) * 2u : 0u))
        : 0u;
    const size_t qsa_base_bytes_raw = align256(std::max({
        size_t(attn_cap) * size_t(full_fused_qkv_dim_) * sizeof(bf16),
        size_t(full_q_heads_) * size_t(dense_cap) * size_t(dense_cap) * sizeof(float),
        size_t(full_q_heads_) * size_t(dense_cap) * size_t(dense_kv_cap) * sizeof(float)}));
    const size_t qsa_base_bytes = std::max(qsa_base_bytes_raw, kv_stage_k_max);
    const size_t qsa_q_bytes = align256(size_t(attn_cap) * size_t(full_q_dim_) * sizeof(bf16));
    const size_t qsa_z_bytes = align256(size_t(attn_cap) * size_t(full_q_dim_) * sizeof(bf16));
    const size_t qsa_k_bytes = align256(size_t(attn_cap) * size_t(full_kv_dim_) * sizeof(bf16));
    const size_t qsa_v_bytes = align256(size_t(attn_cap) * size_t(full_kv_dim_) * sizeof(bf16));
    const size_t qsa_idx_qk_bytes = align256(size_t(attn_cap) * size_t(indexer_out_dim) * sizeof(bf16));
    const size_t qsa_idx_q_bytes = align256(size_t(attn_cap) * size_t(indexer_q_dim) * sizeof(bf16));
    const size_t qsa_tail_bytes = qsa_q_bytes + qsa_z_bytes + qsa_k_bytes + qsa_v_bytes + qsa_idx_qk_bytes + qsa_idx_q_bytes;
    const size_t qsa_stage_tail_bytes = (alias_prefill_phases && kv_stream_plan.enabled)
        ? std::max(kv_stage_v_max + 2u * kv_stage_scale_max, kv_stage_dense_pair)
        : 0u;
    buf_.kv_stream_stage_in_phase_scratch = (alias_prefill_phases && kv_stream_plan.enabled);
    buf_.kv_stream_stage_k_max_bytes = kv_stage_k_max;
    buf_.kv_stream_stage_v_max_bytes = kv_stage_v_max;
    buf_.kv_stream_stage_scale_bytes = kv_stage_scale_max;
    buf_.kv_stream_stage_v_offset = qsa_base_bytes + qsa_tail_bytes;
    buf_.kv_stream_stage_k_scale_offset = buf_.kv_stream_stage_v_offset + kv_stage_v_max;
    buf_.kv_stream_stage_v_scale_offset = buf_.kv_stream_stage_k_scale_offset + kv_stage_scale_max;
    if (s_phase_scratch) {
        // Disjoint per-layer lifetimes on the in-order compute queue:
        //   (0) Layer-1 PLE intermediates (key/val/norm/gv)
        //   (1) Hyper-Connection mixer intermediates (hc_N, hc_mix_down, hc_mix_up)
        //   (2) Attention (full_qkv / dense scores + q/z/k/v/indexer_qk/indexer_q, or GDN linear_all + raw + prepared)
        //   (3) MoE (moe_down_acc + router_scores + moe_h + shared expert intermediates)
        const size_t gdn_lin_bytes = align256(size_t(attn_cap)*linear_all_dim_*sizeof(bf16));
        const size_t gdn_raw_bytes = size_t(attn_cap)*size_t(linear_kv_heads_)*128u*sizeof(float);
        const size_t gdn_prep_bytes = size_t(attn_cap)*size_t(linear_kv_heads_)*386u*sizeof(float);
        const size_t bytes[] = {
            size_t(attn_cap)*full_fused_qkv_dim_*sizeof(bf16),
            (gdn_chunk_mode_ > 0)
                ? gdn_lin_bytes + gdn_raw_bytes + gdn_prep_bytes
                : size_t(attn_cap)*linear_all_dim_*sizeof(bf16),
            size_t(full_q_heads_)*dense_cap*dense_cap*sizeof(float),
            size_t(full_q_heads_)*dense_cap*dense_kv_cap*sizeof(float),
            s_expert_major ? moe_phase_bytes : 0,
            alias_prefill_phases ? hc_phase_bytes : 0,
            alias_prefill_phases ? (qsa_base_bytes + qsa_tail_bytes + qsa_stage_tail_bytes) : 0};
        size_t peak=0,total=0;for(size_t n:bytes){peak=std::max(peak,n);total+=n;}
        buf_.phase_scratch=Tensor::allocate(ctx,{int64_t(peak)},aila::DType::u8);
        AILA_LOG_DEBUG("[Q4E PhaseScratch] cap=%d bytes=%zu separate_bytes=%zu saved_bytes=%zu",
            cap,peak,total,total-peak);
    }
    auto phase = [&](const std::vector<int64_t>& shape,aila::DType type) {
        return s_phase_scratch ? Tensor::view(ctx,buf_.phase_scratch.data(),shape,type)
                               : Tensor::allocate(ctx,shape,type);
    };
    auto phase_at = [&](size_t byte_offset, const std::vector<int64_t>& shape, aila::DType type) {
        return alias_prefill_phases
            ? Tensor::view(ctx, buf_.phase_scratch.data_as<uint8_t>() + byte_offset, shape, type)
            : Tensor::allocate(ctx, shape, type);
    };

    buf_.hidden4 = Tensor::allocate(ctx, {cap, hc_hidden}, aila::DType::bf16);
    buf_.hc_N = phase_at(0, {cap, hc_hidden}, aila::DType::bf16);
    buf_.hc_mix_down = phase_at(hc_n_bytes, {cap, hc_lowrank}, aila::DType::bf16);
    buf_.hc_mix_up = phase_at(hc_n_bytes + hc_down_bytes, {cap, hc_hidden}, aila::DType::bf16);
    buf_.hc_inject_buf = Tensor::allocate(ctx, {cap, 4}, aila::DType::bf16);
    buf_.hc_inject_f32 = Tensor::allocate(ctx, {cap, 4}, aila::DType::f32);
    buf_.hc_inject_prev_f32 = Tensor::allocate(ctx, {cap, 4}, aila::DType::f32);
    buf_.x = Tensor::allocate(ctx, {cap, hidden_size_}, aila::DType::bf16);
    buf_.y = Tensor::allocate(ctx, {cap, hidden_size_}, aila::DType::bf16);

    // Full Attention buffers
    const size_t off_qsa_q = qsa_base_bytes;
    const size_t off_qsa_z = off_qsa_q + qsa_q_bytes;
    const size_t off_qsa_k = off_qsa_z + qsa_z_bytes;
    const size_t off_qsa_v = off_qsa_k + qsa_k_bytes;
    const size_t off_qsa_idx_qk = off_qsa_v + qsa_v_bytes;
    const size_t off_qsa_idx_q = off_qsa_idx_qk + qsa_idx_qk_bytes;
    buf_.full_qkv = phase({attn_cap, full_fused_qkv_dim_}, aila::DType::bf16);
    buf_.q = phase_at(off_qsa_q, {attn_cap, full_q_dim_}, aila::DType::bf16);
    buf_.z = phase_at(off_qsa_z, {attn_cap, full_q_dim_}, aila::DType::bf16);
    buf_.k = phase_at(off_qsa_k, {attn_cap, full_kv_dim_}, aila::DType::bf16);
    buf_.v = phase_at(off_qsa_v, {attn_cap, full_kv_dim_}, aila::DType::bf16);
    buf_.attn_out = Tensor::allocate(ctx, {attn_cap, full_q_dim_}, aila::DType::bf16);
    const bool has_qsa_buf = layers_.size() > 3 && layers_[3].index_qk_weight != nullptr;
    const int buf_comp_ratio = cfg_.indexer_compress_ratio > 0 ? cfg_.indexer_compress_ratio : 4;
    const int buf_block_topk = (cfg_.indexer_budget > 0 ? cfg_.indexer_budget : 2048) / buf_comp_ratio;
    const int decode_scores_cap = has_qsa_buf
        ? std::min(max_seq_len_, std::max(4096, buf_block_topk * buf_comp_ratio + 128))
        : max_seq_len_;
    buf_.decode_scores = Tensor::allocate(ctx, {full_q_heads_, decode_scores_cap}, aila::DType::f32);
    constexpr int kDecodeExactTile = 128;
    const int partial_stride = (full_head_dim_ == 256) ? 272 : 144;
    const int max_tiles = has_qsa_buf
        ? std::max(68, (decode_scores_cap + kDecodeExactTile - 1) / kDecodeExactTile)
        : ((max_seq_len_ + kDecodeExactTile - 1) / kDecodeExactTile);
    buf_.decode_attn_partials = Tensor::allocate(
        ctx,
        {(int64_t)full_q_heads_, (int64_t)max_tiles, (int64_t)partial_stride},
        aila::DType::f32);
    // D1: Limit dense attention scratchpads to the maximum dense prefill length (2052).
    // Prefill exceeding this threshold runs sparse QSA attention via decode_scores and
    // decode_attn_partials, eliminating the 6 GiB - 96 GiB incr_scores memory explosion.
    buf_.scores = phase({full_q_heads_, dense_cap, dense_cap}, aila::DType::f32);
    buf_.incr_scores = phase({full_q_heads_, dense_cap, dense_kv_cap}, aila::DType::f32);

    // QSA Indexer buffers (M2, A3, A4)
    buf_.indexer_qk = phase_at(off_qsa_idx_qk, {attn_cap, indexer_out_dim}, aila::DType::bf16);
    buf_.indexer_q = phase_at(off_qsa_idx_q, {attn_cap, indexer_q_dim}, aila::DType::bf16);
    if (aila::memory::qwen4exp_tail_only_indexer_k(max_seq_len_, kv_stream_plan.enabled)) {
        buf_.indexer_k_stage = Tensor::allocate(ctx, {attn_cap + 4, cfg_.indexer_head_dim}, aila::DType::bf16);
    } else {
        buf_.indexer_k_stage = Tensor{};
    }
    const int max_complete_blocks = (max_seq_len_ + 3) / 4;
    buf_.indexer_block_scores = Tensor::allocate(ctx, {max_complete_blocks}, aila::DType::f32);
    buf_.indexer_active_tokens = Tensor::allocate(ctx, {std::max(max_seq_len_, cfg_.indexer_budget + cfg_.indexer_compress_ratio)}, aila::DType::s32);
    const int block_topk = (cfg_.indexer_budget > 0 ? cfg_.indexer_budget : 2048) / (cfg_.indexer_compress_ratio > 0 ? cfg_.indexer_compress_ratio : 4);
    buf_.indexer_active_blocks = Tensor::allocate(ctx, {block_topk + 4}, aila::DType::s32);
    // Round 3 measurements on tools/prefill-bench.ps1 at 7878 tokens show the tile size is
    // worth real time because each tile is three kernel launches (block scores, top-k, sparse
    // attention) and a 64-row tile makes 123 launches per QSA layer:
    //   tile 64 (old default)  26,233 ms  300.3 tok/s
    //   tile 128               25,733 ms  306.1 tok/s
    //   tile 256               25,397 ms  310.2 tok/s
    //   tile 512               25,172 ms  313.0 tok/s
    //   tile 1024             25,128 ms  313.5 tok/s
    //   tile 4096              25,533 ms  308.5 tok/s
    // so the curve peaks near 1024. The buffer is bounded by a byte budget rather than a fixed
    // tile count, which keeps qsa_tile_block_scores at 16 MB whatever max_seq is; at max_seq 16384
    // that yields 1024 rows and at max_seq 4096 it yields 4096 rows, clamped to 1024.
    const int default_qsa_budget = (max_seq_len_ > 131072) ? (64 * 1024 * 1024) : (16 * 1024 * 1024);
    const int s_qsa_logits_budget =
        aila::env::read_int("AILA_QSA_LOGITS_BUDGET_BYTES", default_qsa_budget);
    const size_t row_bytes = static_cast<size_t>(max_complete_blocks) * sizeof(float);
    int default_tile = 64;
    if (row_bytes > 0) {
        default_tile = std::clamp(static_cast<int>(s_qsa_logits_budget / row_bytes), 16, 1024);
    }
    qsa_query_tile_ = aila::env::read_int("AILA_QSA_QUERY_TILE", default_tile);
    buf_.qsa_tile_block_scores = Tensor::allocate(ctx, {qsa_query_tile_, max_complete_blocks}, aila::DType::f32);
    // The per-tile selector buffers are sized for the largest query tile the
    // prefill loop may derive from the score budget (<= 1024 rows), not just for
    // the configured tile: at long context the score fit shrinks the tile, but
    // the buffer row count must stay independent of that choice.
    const int max_qsa_tile_rows = std::max(qsa_query_tile_, 1024);
    buf_.qsa_tile_active_blocks = Tensor::allocate(ctx, {max_qsa_tile_rows, block_topk + 4}, aila::DType::s32);
    buf_.qsa_tile_valid_counts = Tensor::allocate(ctx, {max_qsa_tile_rows, 2}, aila::DType::s32);
    if (kv_stream_plan.enabled && !buf_.qsa_resolved_blocks.valid()) {
        buf_.qsa_resolved_blocks = Tensor::allocate(ctx, {4, block_topk + 4}, aila::DType::s32);
        buf_.qsa_resolved_tail_indices = Tensor::allocate(ctx, {16}, aila::DType::s32);
    }


    // Linear Attention buffers
    buf_.linear_all = phase({attn_cap, linear_all_dim_}, aila::DType::bf16);
    static const bool s_attention_nf4_q8 = aila::env::read_flag("AILA_Q4E_ATTN_NF4_Q8", false);
    attentionNf4Q8Enabled_ = s_attention_nf4_q8;
    if (attentionNf4Q8Enabled_) {
        const int projection_input = std::max({hidden_size_, linear_kv_dim_, full_q_dim_});
        const int quantized_capacity = ((projection_input + 63) / 64) * 64;
        if (!buf_.attn_xq.valid() || buf_.attn_xq.numel() < quantized_capacity) {
            // Shared by successive decode projections on the in-order queue;
            // retain these fixed-size banks through prefill growth and trimming.
            buf_.attn_xq = Tensor::allocate(ctx, {quantized_capacity}, aila::DType::u8);
            buf_.attn_xs = Tensor::allocate(ctx, {quantized_capacity / 64}, aila::DType::f32);
        }
    }
    if (gdn_chunk_mode_ > 0) {
        void* ext_raw = nullptr;
        void* ext_prep = nullptr;
        const size_t lin_bytes = (size_t(attn_cap) * linear_all_dim_ * sizeof(bf16) + 255u) & ~size_t(255u);
        const size_t raw_bytes = size_t(attn_cap) * size_t(linear_kv_heads_) * 128u * sizeof(float);
        const size_t prep_bytes = size_t(attn_cap) * size_t(linear_kv_heads_) * 386u * sizeof(float);
        if (s_phase_scratch && buf_.phase_scratch.valid() &&
            lin_bytes + raw_bytes + prep_bytes <= buf_.phase_scratch.size_bytes()) {
            ext_raw = buf_.phase_scratch.data_as<uint8_t>() + lin_bytes;
            ext_prep = buf_.phase_scratch.data_as<uint8_t>() + lin_bytes + raw_bytes;
        }
        gdn_chunk_scratch_.Reserve(ctx, attn_cap, linear_kv_heads_, ext_raw, ext_prep);
    }

    // MoE buffers (aliased into the upper tail of phase_scratch after moe_down_acc when cap > 64)
    const size_t off_router = moe_down_bytes;
    const size_t off_moe_h = off_router + moe_router_bytes;
    const size_t off_sh_gu = off_moe_h + moe_h_bytes;
    const size_t off_sh_in = off_sh_gu + moe_sh_gu_bytes;
    const size_t off_sh_out = off_sh_in + moe_sh_in_bytes;
    buf_.router_scores = phase_at(off_router, {cap, cfg_.num_experts}, aila::DType::bf16);
    free_pinned_host_buffers();
    router_host_ids_ = static_cast<int*>(ctx.alloc_host(static_cast<size_t>(cap) * cfg_.num_experts_per_tok * sizeof(int)));
    router_host_weights_ = static_cast<float*>(ctx.alloc_host(static_cast<size_t>(cap) * cfg_.num_experts_per_tok * sizeof(float)));
    const size_t n_layers = std::max<size_t>(1, static_cast<size_t>(cfg_.num_hidden_layers));
    esimd_moe_slots_host_ = static_cast<aurex::MoeNf4NestedSlotDesc*>(
        ctx.alloc_host(n_layers * 8 * 16 * sizeof(aurex::MoeNf4NestedSlotDesc)));
    esimd_moe_ranks_host_ = static_cast<int*>(ctx.alloc_host(n_layers * 8 * 16 * sizeof(int)));
    esimd_moe_tokens_host_ = static_cast<int*>(ctx.alloc_host(n_layers * 8 * 16 * sizeof(int)));
    esimd_moe_r2r_host_ = static_cast<int*>(ctx.alloc_host(n_layers * 4 * 16 * sizeof(int)));
    esimd_moe_weights_host_ = static_cast<float*>(ctx.alloc_host(n_layers * 4 * 16 * sizeof(float)));
    embed_host_ids_ = static_cast<int*>(ctx.alloc_host(static_cast<size_t>(cap) * sizeof(int)));
    if (embed_host_.valid() || embed_mlx_host_.valid()) {
        embed_host_rows_ = static_cast<uint8_t*>(ctx.alloc_host(static_cast<size_t>(cap) * hidden_size_ * sizeof(bf16)));
    }
    if (s_expert_major) {
        batch_weights_dev_ = static_cast<float*>(
            ctx.alloc_device(static_cast<size_t>(cap) * cfg_.num_experts_per_tok * sizeof(float)));
    }
    buf_.moe_h = phase_at(off_moe_h, {cap, cfg_.num_experts_per_tok, cfg_.moe_intermediate_size}, aila::DType::bf16);
    moeFrontFusedGpu_ = ctx.queue().get_device().is_gpu();
    buf_.shared_gate_buf = Tensor::allocate(ctx, {cap, 1}, aila::DType::bf16);
    buf_.shared_gate_up_buf = phase_at(off_sh_gu, {cap, 2 * shared_inter}, aila::DType::bf16);
    buf_.shared_inter_buf = phase_at(off_sh_in, {cap, shared_inter}, aila::DType::bf16);
    buf_.shared_out_buf = phase_at(off_sh_out, {cap, hidden_size_}, aila::DType::bf16);

    if (s_expert_major) {
        buf_.moe_down_acc = phase({down_rows, hidden_size_}, aila::DType::f32);

        expert_offsets_host_ = static_cast<int*>(ctx.alloc_host((cfg_.num_experts + 1) * sizeof(int)));
        expert_counts_host_ = static_cast<int*>(ctx.alloc_host(cfg_.num_experts * sizeof(int)));
        // At most one descriptor per activation, including every padded expert tail.
        expert_tiles_host_ = static_cast<ops::MoeExpertTile*>(ctx.alloc_host(
            static_cast<size_t>(cap) * cfg_.num_experts_per_tok * sizeof(ops::MoeExpertTile)));
        expert_tiles_dev_ = Tensor::allocate(ctx, {cap, cfg_.num_experts_per_tok, 2}, aila::DType::s32);
        expert_curr_pos_host_ = static_cast<int*>(ctx.alloc_host(cfg_.num_experts * sizeof(int)));
        expert_eight_pos_host_ = static_cast<int*>(ctx.alloc_host(cfg_.num_experts * sizeof(int)));
        expert_quad_pos_host_ = static_cast<int*>(ctx.alloc_host(cfg_.num_experts * sizeof(int)));
        expert_pair_pos_host_ = static_cast<int*>(ctx.alloc_host(cfg_.num_experts * sizeof(int)));
        expert_single_pos_host_ = static_cast<int*>(ctx.alloc_host(cfg_.num_experts * sizeof(int)));
        expert_map_token_host_ = static_cast<int*>(
            ctx.alloc_host(static_cast<size_t>(cap) * cfg_.num_experts_per_tok * sizeof(int)));
        expert_map_rank_host_ = static_cast<int*>(
            ctx.alloc_host(static_cast<size_t>(cap) * cfg_.num_experts_per_tok * sizeof(int)));
        expert_map_slot_host_ = static_cast<ops::MoeExpertSlotDev*>(
            ctx.alloc_host(static_cast<size_t>(cap) * cfg_.num_experts_per_tok * sizeof(ops::MoeExpertSlotDev)));
        expert_map_token_dev_ = static_cast<int*>(
            ctx.alloc_device(static_cast<size_t>(cap) * cfg_.num_experts_per_tok * sizeof(int)));
        expert_map_rank_dev_ = static_cast<int*>(
            ctx.alloc_device(static_cast<size_t>(cap) * cfg_.num_experts_per_tok * sizeof(int)));
        expert_map_slot_dev_ = static_cast<ops::MoeExpertSlotDev*>(
            ctx.alloc_device(static_cast<size_t>(cap) * cfg_.num_experts_per_tok * sizeof(ops::MoeExpertSlotDev)));

        // R1 expert-XMX path (docs/plans/qwen38-r1-prefill-expert-xmx-plan-2026-10-16.md):
        // per-chunk plan staging (double buffered so host rewrites cannot race
        // the async H2D) plus the flag-only ops scratch. Everything here is
        // inert when AILA_Q4E_PREFILL_EXPERT_XMX is unset.
        {
            // Adopted default-on 2026-10-16 (owner waiver): the expert-XMX path
            // measured TTFT 63.99s vs 69.6-71.2s ALU (-8..-10%) and its
            // deviation is accumulation-order bound (KL 0.019 vs the 0.01
            // contract; two XMX variants differ 0.0099; fp16 storage tightened
            // the kernel 2.1x with no e2e change). AILA_Q4E_PREFILL_EXPERT_XMX=0
            // returns to the ALU path.
            //
            // Round 2 measurements on tools/prefill-bench.ps1, all at the shipped
            // 8192 chunk, show the choice depends entirely on the row count M:
            //   M=2026  XMX 13,396 ms vs ALU 11,838 ms   XMX loses 13%
            //   M=2995  XMX 15,641 ms vs ALU 15,412 ms   XMX loses  1%
            //   M=4952  XMX 19,971 ms vs ALU 22,483 ms   XMX wins  13%
            //   M=7878  XMX 26,159 ms vs ALU 33,042 ms   XMX wins  26%
            // A small M starves the systolic units, which is why an earlier
            // chunk-2048 measurement concluded this path was a net loss. With the
            // 8192 chunk the large-M case is common, so the path is enabled and
            // MIN_M (below) keeps small chunks on the ALU kernels.
            static const bool s_prefill_expert_xmx =
                aila::env::read_flag("AILA_Q4E_PREFILL_EXPERT_XMX", true);
            const size_t bases_bytes = size_t(17) * sizeof(int);
            const size_t rows_bytes = size_t(cap) * cfg_.num_experts_per_tok * sizeof(int);
            const size_t ranks_off = bases_bytes + rows_bytes;
            const size_t slots_off = (ranks_off + rows_bytes + 63u) & ~size_t(63u);
            const size_t slots_bytes = size_t(16) * sizeof(ops::MoeExpertSlotDev);
            const size_t per_chunk_hdr = ((bases_bytes + slots_bytes + 127u) & ~size_t(63u));
            xmx_plan_bytes_ = int(slots_off + slots_bytes + size_t(kMaxXmxPlanChunks) * per_chunk_hdr);
            xmx_tokens_off_ = int(bases_bytes);
            xmx_ranks_off_ = int(ranks_off);
            xmx_slots_off_ = int(slots_off);
            if (s_prefill_expert_xmx) {
                xmx_plan_pinned_[0] = static_cast<unsigned char*>(ctx.alloc_host(size_t(xmx_plan_bytes_)));
                xmx_plan_pinned_[1] = static_cast<unsigned char*>(ctx.alloc_host(size_t(xmx_plan_bytes_)));
                if (!xmx_plan_pinned_[0]) xmx_plan_host_[0].assign(size_t(xmx_plan_bytes_), 0);
                else xmx_plan_host_[0].clear();
                if (!xmx_plan_pinned_[1]) xmx_plan_host_[1].assign(size_t(xmx_plan_bytes_), 0);
                else xmx_plan_host_[1].clear();
                xmx_plan_dev_[0] = static_cast<unsigned char*>(ctx.alloc_device(size_t(xmx_plan_bytes_)));
                xmx_plan_dev_[1] = static_cast<unsigned char*>(ctx.alloc_device(size_t(xmx_plan_bytes_)));
                const bool scratch_ok = (xmx_scratch_.impl != nullptr) ||
                    ops::moe_expert_xmx_scratch_create(ctx, xmx_scratch_, 4096,
                        hidden_size_, cfg_.moe_intermediate_size);
                if (xmx_plan_dev_[0] && xmx_plan_dev_[1] && scratch_ok) {
                    prefill_expert_xmx_ = true;
                    const int c1_f32 = aila::env::read_int("AILA_Q4E_PREFILL_EXPERT_XMX_C1_F32", 0);
                    const int w_f16 = aila::env::read_int("AILA_Q4E_PREFILL_EXPERT_XMX_W_F16", 0);
                    AILA_LOG_DEBUG(
                        "[Q4E PrefillExpertXmx] enabled=1 max_chunk_rows=4096 channels=%d/%d "
                        "plan_bytes=%d c1_f32=%d w_f16=%d", hidden_size_, cfg_.moe_intermediate_size,
                        xmx_plan_bytes_, (c1_f32 != 0 || w_f16 != 0) ? 1 : 0, w_f16 != 0 ? 1 : 0);
                } else {
                    AILA_LOG_WARN("[Q4E PrefillExpertXmx] unavailable (plan or scratch allocation "
                                  "failed); falling back to the ALU path");
                }
            }
        }
    } else {
        buf_.moe_down_acc = Tensor{};
    }

    if (!buf_.logits.valid()) {
        buf_.logits = Tensor::allocate(ctx, {1, cfg_.vocab_size}, aila::DType::bf16);
    }

    runtime_seq_capacity_ = cap;
}


void Qwen4ExpBnb4Backend::TrimDecodeRuntimeBuffers(Context& ctx) {
    static const int explicit_trim_cap = aila::env::read_int_raw("AILA_Q4E_DECODE_TRIM_CAP", 0);
    if (explicit_trim_cap < 0)
        throw std::invalid_argument("AILA_Q4E_DECODE_TRIM_CAP requires 0 or a capacity of at least 64");
    int trim_cap = explicit_trim_cap;
    const char* trim_reason = "explicit";
    std::array<uint8_t, 8> dev_luid{};
    const bool has_dev_luid = ctx.query_device_luid(dev_luid);
    const auto query_dxgi = [&]() {
        return has_dev_luid ? aila::QueryDxgiLocalVramByLuid(dev_luid.data())
                            : aila::QueryDxgiLocalVram();
    };
    aila::DxgiLocalVramInfo dxgi_before{};
    if (trim_cap == 0) {
        static const bool s_auto_trim = aila::env::read_flag("AILA_Q4E_AUTO_DECODE_TRIM", true);
        if (!s_auto_trim || runtime_seq_capacity_ <= 256) return;
        dxgi_before = query_dxgi();
        const uint64_t trigger_bytes =
            static_cast<uint64_t>(std::max(128, aila::env::read_int("AILA_Q4E_DECODE_TRIM_TRIGGER_MB", 2048))) << 20;
        const uint64_t eff_trigger = (runtime_seq_capacity_ <= 1024)
            ? std::min<uint64_t>(trigger_bytes, 512ull << 20)
            : trigger_bytes;
        if (!dxgi_before.valid || dxgi_before.availableBytes >= eff_trigger) return;
        trim_cap = 64;
        trim_reason = "dxgi_low_headroom";
    }
    if (trim_cap < 64)
        throw std::invalid_argument("AILA_Q4E_DECODE_TRIM_CAP requires 0 or a capacity of at least 64");
    if (runtime_seq_capacity_ <= trim_cap) return;

    // This boundary follows the last explicit prefill forward, including its
    // logits/checkpoint consumers. Keep KV, recurrent state, weights, logits,
    // oneDNN scratch and resident tables; replace only capacity-sized runtime
    // scratch and its host mirrors. The next large prefill grows normally.
    expert_executor_.AbortResidentCold();
    ctx.synchronize();
    if (!dxgi_before.valid) dxgi_before = query_dxgi();
    const int old_cap = runtime_seq_capacity_;
    const uint64_t bytes_before = ctx.current_allocated_bytes();
    runtime_seq_capacity_ = 0;
    ensure_runtime_buffers(ctx, trim_cap);
    const uint64_t bytes_after = ctx.current_allocated_bytes();
    const auto dxgi_after = query_dxgi();
    AILA_LOG_INFO("[Q4E DecodeTrim] reason=%s cap=%d->%d usm_mb=%.1f->%.1f freed_mb=%.1f dxgi_used_mb=%.0f->%.0f/%.0f dxgi_avail_mb=%.0f->%.0f",
        trim_reason, old_cap, runtime_seq_capacity_,
        bytes_before / (1024.0 * 1024.0), bytes_after / (1024.0 * 1024.0),
        (bytes_before > bytes_after ? bytes_before - bytes_after : 0) / (1024.0 * 1024.0),
        dxgi_before.valid ? dxgi_before.currentUsageBytes / (1024.0 * 1024.0) : 0.0,
        dxgi_after.valid ? dxgi_after.currentUsageBytes / (1024.0 * 1024.0) : 0.0,
        dxgi_after.valid ? dxgi_after.dedicatedVideoMemoryBytes / (1024.0 * 1024.0) : 0.0,
        dxgi_before.valid ? dxgi_before.availableBytes / (1024.0 * 1024.0) : 0.0,
        dxgi_after.valid ? dxgi_after.availableBytes / (1024.0 * 1024.0) : 0.0);
    for (auto& peer : pp_peers_) {
        peer.backend->TrimDecodeRuntimeBuffers(*peer.ctx);
    }
}

void Qwen4ExpBnb4Backend::WarmupPrefillKernels(Context& ctx) {
    try {
        if (!buf_.phase_scratch.valid() || layers_.empty()) {
            AILA_LOG_WARN("[Warmup] Q4E prefill kernel warmup skipped (runtime buffers absent)");
            return;
        }
        const size_t scratch_bytes = buf_.phase_scratch.size_bytes();
        unsigned char* scratch = buf_.phase_scratch.data_as<uint8_t>();
        int dense_warmed = 0;
        int xmx_warmed = 0;

        // 1. Dense NF4 oneDNN prefill GEMM at M = 128 across all distinct Bnb4BitLinear shapes.
        //    Warming linear_all_proj (2560->16480) first pre-allocates linear_scratch_.weight_bf16
        //    to its maximum 84.4 MB size during warmup instead of inside GenerateMessages.
        constexpr int kWarmSeq = 128;
        int first_linear = -1;
        int first_full = -1;
        for (int l = stage_layer_begin(); l < stage_layer_end() && l < static_cast<int>(layers_.size()); ++l) {
            if (layers_[l].is_linear && first_linear < 0) first_linear = l;
            if (!layers_[l].is_linear && first_full < 0) first_full = l;
        }
        Projection* projections[5] = {
            first_linear >= 0 ? &layers_[first_linear].linear_all_proj : nullptr,
            first_linear >= 0 ? &layers_[first_linear].linear_o_proj : nullptr,
            first_linear >= 0 ? &layers_[first_linear].shared_gate_up_proj : nullptr,
            first_linear >= 0 ? &layers_[first_linear].shared_down_proj : nullptr,
            first_full >= 0 ? &layers_[first_full].qkv_proj : nullptr
        };
        for (Projection* projection : projections) {
            if (!projection || projection->InFeatures() <= 0 || projection->OutFeatures() <= 0) continue;
            const size_t in_bytes =
                size_t(kWarmSeq) * size_t(projection->InFeatures()) * sizeof(bf16);
            const size_t out_bytes =
                size_t(kWarmSeq) * size_t(projection->OutFeatures()) * sizeof(bf16);
            const size_t out_off = (in_bytes + 255u) & ~size_t(255u);
            if (out_off + out_bytes > scratch_bytes) continue;
            ctx.queue().memset(scratch, 0, out_off + out_bytes);
            Tensor warm_input = Tensor::view(ctx, scratch,
                {int64_t(kWarmSeq), int64_t(projection->InFeatures())},
                aila::DType::bf16);
            Tensor warm_output = Tensor::view(ctx, scratch + out_off,
                {int64_t(kWarmSeq), int64_t(projection->OutFeatures())},
                aila::DType::bf16);
            projection->Forward(ctx, linear_scratch_, warm_input, warm_output, kWarmSeq);
            ++dense_warmed;
        }

        if (prefill_expert_xmx_ && xmx_scratch_.impl != nullptr) {
            // Pre-populate the (B, M) oneDNN primitives the prefill chunk
            // scheduler targets so no JIT compilation happens mid-prefill.
            ops::moe_expert_xmx_warmup_primitives(ctx, xmx_scratch_, hidden_size_,
                cfg_.moe_intermediate_size);
        }

        // 2. Expert-XMX prefill chunk (AILA_Q4E_PREFILL_EXPERT_XMX).
        if (prefill_expert_xmx_ && xmx_scratch_.impl != nullptr &&
            adaptive_cache_.IsAllocated() && xmx_plan_dev_[0] != nullptr &&
            host_arena_.IsAllocated()) {
            const int warm_top_k = 1;
            const int rows_per_band = 192;
            const int hidden = hidden_size_;
            const int intermediate = cfg_.moe_intermediate_size;
            const size_t x_bytes = size_t(rows_per_band) * size_t(hidden) * sizeof(bf16);
            const size_t down_bytes =
                size_t(rows_per_band) * size_t(warm_top_k) * size_t(hidden) * sizeof(float);
            const size_t down_off = (x_bytes + 255u) & ~size_t(255u);
            int warm_layer = -1;
            int warm_slot = -1;
            for (int l = stage_layer_begin(); l < stage_layer_end() && warm_slot < 0; ++l) {
                for (int e = 0; e < cfg_.num_experts; ++e) {
                    const int slot = adaptive_cache_.GetSlot(l, e);
                    if (slot >= 0) { warm_layer = l; warm_slot = slot; break; }
                }
            }
            if (warm_slot >= 0 && down_off + down_bytes <= scratch_bytes) {
                unsigned char* plan_host = xmx_plan_pinned_[0] ? xmx_plan_pinned_[0] : xmx_plan_host_[0].data();
                const size_t plan_bytes = size_t(xmx_slots_off_) + sizeof(ops::MoeExpertSlotDev);
                std::memset(plan_host, 0, plan_bytes);
                auto* plan_bases = reinterpret_cast<int*>(plan_host);
                auto* plan_tokens = reinterpret_cast<int*>(plan_host + xmx_tokens_off_);
                auto* plan_ranks = reinterpret_cast<int*>(plan_host + xmx_ranks_off_);
                auto* plan_slots =
                    reinterpret_cast<ops::MoeExpertSlotDev*>(plan_host + xmx_slots_off_);
                plan_bases[0] = 0;
                plan_bases[1] = 1;
                plan_tokens[0] = 0;
                plan_ranks[0] = 0;
                plan_slots[0] = adaptive_cache_.GetResidentSlotDev(
                    warm_slot, &host_arena_.GetLayerNestedMetadata(warm_layer));
                ctx.queue().memcpy(xmx_plan_dev_[0], plan_host, plan_bytes);
                ops::MoeExpertXmxChunk chunk{};
                chunk.num_experts = 1;
                chunk.top_k = warm_top_k;
                chunk.rows_per_band = rows_per_band;
                chunk.member_row_base = reinterpret_cast<const int*>(xmx_plan_dev_[0]);
                chunk.member_token_ids =
                    reinterpret_cast<const int*>(xmx_plan_dev_[0] + xmx_tokens_off_);
                chunk.member_ranks =
                    reinterpret_cast<const int*>(xmx_plan_dev_[0] + xmx_ranks_off_);
                chunk.slots = reinterpret_cast<const ops::MoeExpertSlotDev*>(
                    xmx_plan_dev_[0] + xmx_slots_off_);
                chunk.is_mlx4 = is_mlx_;
                bf16* warm_x = reinterpret_cast<bf16*>(scratch);
                float* warm_down = reinterpret_cast<float*>(scratch + down_off);
                ctx.queue().memset(warm_x, 0, x_bytes);
                ctx.queue().memset(warm_down, 0, down_bytes);
                if (is_mlx_ && !xmx_scratch_.c1_f32 && !xmx_scratch_.w_kn && !xmx_scratch_.w_f16 &&
                    (intermediate % 64 == 0) && (hidden % 128 == 0)) {
                    const ops::MoeExpertSlotDev src_slot = plan_slots[0];
                    auto* mlx4_dst = reinterpret_cast<aurex::MoeMlx4SlotDesc*>(plan_host + xmx_slots_off_);
                    mlx4_dst[0] = aurex::MoeMlx4SlotDesc{
                        src_slot.mlx4_gu_weight(), src_slot.mlx4_gu_scales(), src_slot.mlx4_gu_biases(),
                        src_slot.mlx4_dn_weight(), src_slot.mlx4_dn_scales(), src_slot.mlx4_dn_biases()};
                    ctx.queue().memcpy(xmx_plan_dev_[0] + xmx_slots_off_, mlx4_dst, sizeof(aurex::MoeMlx4SlotDesc));
                    chunk.total_rows = 1;
                    chunk.mlx4_slots = xmx_plan_dev_[0] + xmx_slots_off_;
                    (void)ops::moe_expert_xmx_prefill_chunk(ctx, xmx_scratch_, chunk, 0, warm_x,
                                                            warm_down, hidden, intermediate, 64,
                                                            nullptr, nullptr);
                    xmx_warmed = 1;
                } else {
                    (void)ops::moe_expert_xmx_prefill_chunk(ctx, xmx_scratch_, chunk, 0, warm_x,
                                                            warm_down, hidden, intermediate, 64,
                                                            nullptr, nullptr);
                    // Also warm the 128-row band so LargeTile (BM=128) grouped_gemm_bf16 is pre-warmed.
                    chunk.rows_per_band = 128;
                    (void)ops::moe_expert_xmx_prefill_chunk(ctx, xmx_scratch_, chunk, 0, warm_x,
                                                            warm_down, hidden, intermediate, 64,
                                                            nullptr, nullptr);
                    xmx_warmed = 2;
                }
            }
        }

        ctx.synchronize();
        AILA_LOG_DEBUG("[Warmup] Q4E prefill kernels warmed (stage=%d/%d): dense_onednn=%d (M=%d weight_scratch=%zu B) "
                      "expert_xmx=%d phase_scratch=%zu B",
                      stage_cfg_.stage_id, stage_cfg_.stage_count,
                      dense_warmed, kWarmSeq, size_t(linear_scratch_.bnb4.weight_bf16.size_bytes()),
                      xmx_warmed, scratch_bytes);
    } catch (const std::exception& error) {
        AILA_LOG_WARN("[Warmup] Q4E prefill kernel warmup skipped: %s", error.what());
        try { ctx.queue().wait_and_throw(); } catch (...) {}
    }
    for (auto& peer : pp_peers_) {
        peer.backend->EnsureStageHidden4Capacity(*peer.ctx, 128);
        peer.backend->WarmupPrefillKernels(*peer.ctx);
    }
}

void Qwen4ExpBnb4Backend::PrepareKvStagingBuffers(
    Context& ctx, int stageLen, bool int8Kv, bool sparsePrefill,
    Tensor& stageK, Tensor& stageV, Tensor& stageKScale, Tensor& stageVScale) {
    const auto dtype = int8Kv ? aila::DType::s8 : aila::DType::bf16;
    const size_t elemBytes = int8Kv ? 1u : sizeof(bf16);
    const size_t kvBytes = static_cast<size_t>(full_kv_heads_) * stageLen * full_head_dim_ * elemBytes;
    const size_t scaleBytes = int8Kv ? (static_cast<size_t>(full_kv_heads_) * stageLen * sizeof(float)) : 0u;
    if (buf_.kv_stream_stage_in_phase_scratch && buf_.phase_scratch.valid()) {
        uint8_t* base = buf_.phase_scratch.data_as<uint8_t>();
        const size_t scratchBytes = buf_.phase_scratch.size_bytes();
        const size_t kvAligned = (kvBytes + 255u) & ~size_t(255u);
        const size_t scaleAligned = (scaleBytes + 255u) & ~size_t(255u);
        if (sparsePrefill && stageLen <= max_seq_len_ &&
            buf_.kv_stream_stage_v_offset + kvAligned + 2u * scaleAligned <= scratchBytes &&
            kvBytes <= buf_.kv_stream_stage_k_max_bytes) {
            stageK = Tensor::view(ctx, base, {full_kv_heads_, stageLen, full_head_dim_}, dtype);
            stageV = Tensor::view(ctx, base + buf_.kv_stream_stage_v_offset, {full_kv_heads_, stageLen, full_head_dim_}, dtype);
            if (int8Kv) {
                stageKScale = Tensor::view(ctx, base + buf_.kv_stream_stage_k_scale_offset, {full_kv_heads_, stageLen}, aila::DType::f32);
                stageVScale = Tensor::view(ctx, base + buf_.kv_stream_stage_v_scale_offset, {full_kv_heads_, stageLen}, aila::DType::f32);
            }
            return;
        }
        if (!sparsePrefill &&
            buf_.kv_stream_stage_v_offset + 2u * kvAligned + 2u * scaleAligned <= scratchBytes) {
            uint8_t* ptr = base + buf_.kv_stream_stage_v_offset;
            stageK = Tensor::view(ctx, ptr, {full_kv_heads_, stageLen, full_head_dim_}, dtype);
            stageV = Tensor::view(ctx, ptr + kvAligned, {full_kv_heads_, stageLen, full_head_dim_}, dtype);
            if (int8Kv) {
                stageKScale = Tensor::view(ctx, ptr + 2u * kvAligned, {full_kv_heads_, stageLen}, aila::DType::f32);
                stageVScale = Tensor::view(ctx, ptr + 2u * kvAligned + scaleAligned, {full_kv_heads_, stageLen}, aila::DType::f32);
            }
            return;
        }
    }
    if (!buf_.kv_stream_stage_k.valid() || buf_.kv_stream_stage_k.dtype() != dtype ||
        buf_.kv_stream_stage_k.shape(1) < stageLen) {
        buf_.kv_stream_stage_k = Tensor::allocate(ctx, {full_kv_heads_, max_seq_len_, full_head_dim_}, dtype);
        buf_.kv_stream_stage_v = Tensor::allocate(ctx, {full_kv_heads_, max_seq_len_, full_head_dim_}, dtype);
        if (int8Kv) {
            buf_.kv_stream_stage_k_scale = Tensor::allocate(ctx, {full_kv_heads_, max_seq_len_}, aila::DType::f32);
            buf_.kv_stream_stage_v_scale = Tensor::allocate(ctx, {full_kv_heads_, max_seq_len_}, aila::DType::f32);
        }
    }
    stageK = Tensor::view(ctx, buf_.kv_stream_stage_k.data(), {full_kv_heads_, stageLen, full_head_dim_}, dtype);
    stageV = Tensor::view(ctx, buf_.kv_stream_stage_v.data(), {full_kv_heads_, stageLen, full_head_dim_}, dtype);
    if (int8Kv) {
        stageKScale = Tensor::view(ctx, buf_.kv_stream_stage_k_scale.data(), {full_kv_heads_, stageLen}, aila::DType::f32);
        stageVScale = Tensor::view(ctx, buf_.kv_stream_stage_v_scale.data(), {full_kv_heads_, stageLen}, aila::DType::f32);
    }
}

bool Qwen4ExpBnb4Backend::apply_lora(Context& ctx,
                                     const aila::lora::LoraAdapter& adapter,
                                     std::string* error_message) {
    if (layers_.empty()) {
        if (error_message) {
            *error_message = "Qwen4ExpBnb4Backend: model must be loaded before applying LoRA";
        }
        return false;
    }

    aila::lora::LoraTargetRegistry reg;
    const int num_layers = static_cast<int>(layers_.size());
    for (int i = 0; i < num_layers; ++i) {
        if (!owns_layer(i)) continue;
        auto& layer = layers_[static_cast<size_t>(i)];
        if (layer.is_linear) {
            if (layer.linear_all_proj.Valid()) {
                reg.AddFused(i, &layer.linear_all_proj, {
                    {"linear_attn.in_proj_qkv", linear_qkv_dim_},
                    {"linear_attn.in_proj_z", linear_z_dim_},
                    {"linear_attn.in_proj_a", linear_kv_heads_},
                    {"linear_attn.in_proj_b", linear_kv_heads_},
                });
            }
            if (layer.linear_o_proj.Valid()) {
                reg.AddSingle(i, "linear_attn.out_proj", &layer.linear_o_proj);
            }
        } else {
            if (layer.qkv_proj.Valid()) {
                reg.AddFused(i, &layer.qkv_proj, {
                    {"self_attn.q_proj", full_q_proj_dim_},
                    {"self_attn.k_proj", full_kv_dim_},
                    {"self_attn.v_proj", full_kv_dim_},
                });
            }
            if (layer.o_proj.Valid()) {
                reg.AddSingle(i, "self_attn.o_proj", &layer.o_proj);
            }
        }
        if (layer.shared_gate_up_proj.Valid()) {
            const int shared_inter = layer.shared_gate_up_proj.OutFeatures() / 2;
            reg.AddFused(i, &layer.shared_gate_up_proj, {
                {"mlp.shared_expert.gate_proj", shared_inter},
                {"mlp.shared_expert.up_proj", shared_inter},
            });
        }
        if (layer.shared_down_proj.Valid()) {
            reg.AddSingle(i, "mlp.shared_expert.down_proj", &layer.shared_down_proj);
        }
    }

    aila::lora::LoraApplyOptions opts;
    opts.require_at_least_one = !is_pipeline_stage();
    opts.log_tag = "Qwen4Exp";
    aila::lora::LoraApplyResult local_res;
    if (!aila::lora::LoraApplier::Apply(ctx, adapter, reg, opts, &local_res, error_message)) {
        return false;
    }

    if (is_pipeline_head()) {
        for (auto& peer : pp_peers_) {
            if (!peer.backend || !peer.ctx) continue;
            std::string peer_err;
            if (!peer.backend->apply_lora(*peer.ctx, adapter, &peer_err)) {
                if (error_message) *error_message = peer_err;
                return false;
            }
        }
    }

    ++topology_generation_;
    if (defaultSession_) {
        for (auto& row_plans : defaultSession_->l0_decode_plans_) { for (auto& p_l0 : row_plans) { p_l0.reset(); } }
    }
    for (auto& plan : l0_batch_decode_plans_) {
        plan.reset();
    }
    if (error_message) *error_message = "";
    return true;
}
