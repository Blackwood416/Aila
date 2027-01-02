#include "Qwen4ExpBnb4Backend.hpp"
#include "base/ResourceConfig.hpp"
#include "Qwen4ExpL0Decode.hpp"
#include "Qwen4ExpStateDigest.hpp"
#include "vision/Qwen35VisionEncoder.hpp"
#include "core/AurexBridge.hpp"
#include "ops/CpuTilePool.hpp"
#include "memory/SessionMemory.hpp"
#include "ops/qwen4_exp/QsaIndexerOps.hpp"
#include "ops/qwen4_exp/Qwen4ExpAttentionPair.hpp"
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
#include <thread>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace fs = std::filesystem;
using bf16 = sycl::ext::oneapi::bfloat16;

// ============================================================================
// Session
// ============================================================================

bool Qwen4ExpBnb4Backend::KvQuantInt8() const noexcept {
    if (kv_quant_int8_override_.has_value()) {
        return *kv_quant_int8_override_;
    }
    if (has_explicit_policy_) {
        return policy_.kv_quant && policy_.kv_quant_int8;
    }
    const auto resolved = aila::ExecutionPolicy::Resolve();
    return resolved.kv_quant && resolved.kv_quant_int8;
}

Qwen4ExpBnb4Backend::Session::Session(
    Context& ctx, int capacity,
    std::shared_ptr<const SessionOwner> owner,
    std::size_t maxSnapshots, uint64_t instanceId,
    int kvStreamResidentTokens,
    int numLayers,
    int linearValueHeads,
    int linearConvChannels,
    int layerBegin,
    int layerEnd,
    std::optional<bool> kvQuantInt8)
    : context_(&ctx), owner_(std::move(owner)),
      session_instance_id_(instanceId),
      capacity_(capacity),
      kv_stream_resident_tokens_(kvStreamResidentTokens),
      linear_value_heads_(linearValueHeads),
      linear_conv_channels_(linearConvChannels),
      snapshots_(maxSnapshots) {
    // INT8 KV is opt-in and default-off; explicit backend policy takes precedence over env.
    const aila::ExecutionPolicy fallbackPolicy =
        kvQuantInt8.has_value() ? aila::ExecutionPolicy{} : aila::ExecutionPolicy::Resolve();
    const bool int8_kv = kvQuantInt8.has_value()
        ? *kvQuantInt8
        : (fallbackPolicy.kv_quant && fallbackPolicy.kv_quant_int8);
    kv_host_int8_ = int8_kv;
    if (int8_kv) {
        AILA_LOG_INFO("[Q4E KV] INT8 KV cache enabled");
    } else if (!kvQuantInt8.has_value() && fallbackPolicy.kv_quant) {
        AILA_LOG_INFO("[Q4E KV] AILA_KV_QUANT=1 format=fp8(ignored: Qwen4Exp keeps bf16 KV)");
    }
    graph_gdn_state_enabled_ = aila::env::read_flag(
        "AILA_Q4E_GRAPH_GDN_STATE", false);
    if (graph_gdn_state_enabled_) {
        gdn_conv_heads_dev_ = Tensor::allocate(
            ctx, {numLayers, ops::delta_net_conv_head_device_slots},
            aila::DType::s32);
        gdn_conv_heads_host_.assign(static_cast<size_t>(numLayers) * ops::delta_net_conv_head_device_slots, 0);
        ctx.queue().memset(gdn_conv_heads_dev_.data(), 0,
                           gdn_conv_heads_dev_.size_bytes());
    }
    const int effBegin = std::clamp(layerBegin, 0, numLayers);
    const int effEnd = (layerEnd < 0) ? numLayers : std::clamp(layerEnd, effBegin, numLayers);
    layerCaches_.resize(static_cast<size_t>(numLayers));
    for (int i = 0; i < numLayers; ++i) {
        if (i < effBegin || i >= effEnd) continue;
        bool is_linear = ((i + 1) % 4 != 0);
        auto& cache = layerCaches_[i];
        if (is_linear) {
            cache.linear_state = Tensor::allocate(ctx, {linearValueHeads, 128, 128}, aila::DType::f32);
            ctx.queue().memset(cache.linear_state.data(), 0, cache.linear_state.size_bytes());
            cache.host_linear_state.assign(static_cast<size_t>(linearValueHeads) * 128 * 128, 0.0f);

            cache.linear_conv_state = Tensor::allocate(ctx, {3, linearConvChannels}, aila::DType::f32);
            ctx.queue().memset(cache.linear_conv_state.data(), 0, cache.linear_conv_state.size_bytes());
            cache.host_linear_conv_state.assign(static_cast<size_t>(3) * linearConvChannels, 0.0f);
            cache.linear_conv_head = 0;
            cache.device_state_dirty = false;
            if (graph_gdn_state_enabled_) {
                cache.linear_conv_head_dev =
                    gdn_conv_heads_dev_.data_as<int>() +
                    i * ops::delta_net_conv_head_device_slots;
            }
        } else {
            const auto kv_dtype = int8_kv ? aila::DType::s8
                                          : aila::DType::bf16;
            const auto kv_stream_plan = aila::memory::qwen4exp_kv_stream_plan(
                capacity, kvStreamResidentTokens, int8_kv ? 1 : 2);
            if (kv_stream_plan.enabled) {
                cache.kv_stream_enabled = true;
                kv_host_int8_ = int8_kv;
                const int slot_tokens = kv_stream_plan.residentTokens;
                cache.k = Tensor::allocate(ctx, {2, slot_tokens, 256}, kv_dtype);
                cache.v = Tensor::allocate(ctx, {2, slot_tokens, 256}, kv_dtype);
                int seg_tokens = std::clamp(
                    aila::env::read_int("AILA_Q4E_KV_HOST_SEGMENT_TOKENS", 16384),
                    4096, std::max(4096, capacity));
                seg_tokens = ((seg_tokens + 3) / 4) * 4;
                const int min_seg = (((capacity + ops::QsaKvHostSegments::kMaxSegments - 1) /
                                      ops::QsaKvHostSegments::kMaxSegments + 3) / 4) * 4;
                seg_tokens = std::max(seg_tokens, min_seg);
                seg_tokens = std::min(seg_tokens, capacity);
                const int total_segs = (capacity + seg_tokens - 1) / seg_tokens;
                cache.kv_host_segment_tokens = seg_tokens;
                cache.kv_host_total_segments = total_segs;
                cache.kv_host_last_segment_tokens = capacity - (total_segs - 1) * seg_tokens;
                if (int8_kv) {
                    cache.k_scale = Tensor::allocate(ctx, {2, slot_tokens}, aila::DType::f32);
                    cache.v_scale = Tensor::allocate(ctx, {2, slot_tokens}, aila::DType::f32);
                }
                ops::qsa_kv_stream_init_map(ctx, cache.kv_stream_map, capacity, kv_stream_plan.slotCount);
                if (aila::env::read_flag("AILA_QSA_COMPRESSED_K", true)) {
                    cache.indexer_k_tail_only = true;
                    cache.indexer_k = Tensor::allocate(ctx, {8, 128}, aila::DType::bf16);
                } else {
                    cache.indexer_k = Tensor::allocate_host(ctx, {capacity, 128}, aila::DType::bf16);
                }
            } else {
                cache.k = Tensor::allocate(ctx, {2, capacity, 256}, kv_dtype);
                cache.v = Tensor::allocate(ctx, {2, capacity, 256}, kv_dtype);
                if (int8_kv) {
                    cache.k_scale = Tensor::allocate(ctx, {2, capacity}, aila::DType::f32);
                    cache.v_scale = Tensor::allocate(ctx, {2, capacity}, aila::DType::f32);
                }
                if (aila::memory::qwen4exp_tail_only_indexer_k(capacity, false)) {
                    cache.indexer_k_tail_only = true;
                    cache.indexer_k = Tensor::allocate(ctx, {8, 128}, aila::DType::bf16);
                } else {
                    cache.indexer_k = Tensor::allocate(ctx, {capacity, 128}, aila::DType::bf16);
                }
            }
            const int max_blocks = std::max(1, capacity / 4);
            cache.indexer_compressed_k = Tensor::allocate(ctx, {max_blocks, 128}, aila::DType::bf16);
            cache.num_compressed_blocks = 0;
        }
    }
    EnsureKvHostCapacity(ctx, 1);
}

void Qwen4ExpBnb4Backend::Session::EnsureKvHostCapacity(Context& ctx, int requiredTokens) {
    const int needed = std::min(capacity_, std::max(1, requiredTokens));
    if (needed <= kv_host_allocated_tokens_) return;
    int max_covered = capacity_;
    for (auto& cache : layerCaches_) {
        if (!cache.kv_stream_enabled) continue;
        const auto kv_dtype = kv_host_int8_ ? aila::DType::s8
                                            : aila::DType::bf16;
        const int seg_tokens = cache.kv_host_segment_tokens;
        const int total_segs = cache.kv_host_total_segments;
        const int target_segs = std::min(total_segs, (needed + seg_tokens - 1) / seg_tokens);
        while (static_cast<int>(cache.host_k_segs.size()) < target_segs) {
            const int s = static_cast<int>(cache.host_k_segs.size());
            const int rows = (s + 1 == total_segs) ? cache.kv_host_last_segment_tokens : seg_tokens;
            cache.host_k_segs.push_back(Tensor::allocate_host(ctx, {2, rows, 256}, kv_dtype));
            cache.host_v_segs.push_back(Tensor::allocate_host(ctx, {2, rows, 256}, kv_dtype));
            if (kv_host_int8_) {
                Tensor ks = Tensor::allocate_host(ctx, {2, rows}, aila::DType::f32);
                Tensor vs = Tensor::allocate_host(ctx, {2, rows}, aila::DType::f32);
                std::memset(ks.data(), 0, ks.size_bytes());
                std::memset(vs.data(), 0, vs.size_bytes());
                cache.host_k_scale_segs.push_back(std::move(ks));
                cache.host_v_scale_segs.push_back(std::move(vs));
            }
        }
        const int covered = (target_segs == total_segs) ? capacity_ : (target_segs * seg_tokens);
        max_covered = std::min(max_covered, covered);
    }
    kv_host_allocated_tokens_ = max_covered;
}

bool Qwen4ExpBnb4Backend::Session::VisionTextReplayEnabledStatic() noexcept {
#if defined(AUREX_HAS_QSA_ROPE_DELTA) && AUREX_HAS_QSA_ROPE_DELTA
    static const bool enabled = aila::env::read_flag("AILA_Q4E_VISION_TEXT_REPLAY", false);
    return enabled;
#else
    // Older Aurex kernels ignore the RoPE delta in GraphControl.
    return false;
#endif
}

bool Qwen4ExpBnb4Backend::Session::CanReplayTextSuffix() const noexcept {
    if (!HasVisionOrMrope()) return true;
    // Fused QSA rotates a complete four-token block with one scalar delta.
    // Any block containing explicit 3-axis positions needs the reference path.
    if (!VisionTextReplayEnabled() || mropePromptLength_ <= 0 ||
        !mropePosT_.valid() || !mropePosH_.valid() || !mropePosW_.valid() ||
        (currentLength_ & ~3) < mropePromptLength_) return false;
    return std::all_of(embeddingOverridePositions_.begin(), embeddingOverridePositions_.end(),
                       [this](int pos) { return pos >= 0 && pos < mropePromptLength_; });
}

Qwen4ExpBnb4Backend::Session::~Session() {
    if (context_) {
        (void)context_->drain_noexcept();
    }
    for (auto& ways : l0_decode_plans_) { for (auto& p : ways) p.reset(); }
    if (auto mgr = slot_manager_.lock()) {
        mgr->ReleaseSlot(slot_handle_);
    }
}

bool Qwen4ExpBnb4Backend::GdnDeviceHeadReadable(
    const Qwen4ExpLayerCache& cache) noexcept {
    return cache.linear_conv_head_dev != nullptr &&
           (cache.linear_conv_head_device_authority ||
            cache.linear_conv_head_device_synced);
}

void Qwen4ExpBnb4Backend::ValidateGdnHeadPath(
    const Session& session, int count) const {
    if (!session.graph_gdn_state_enabled_) return;
    if (count != 1) {
        for (const auto& cache : session.layerCaches_) {
            if (cache.linear_conv_head_device_authority) {
                throw std::invalid_argument(
                    "Qwen4Exp device-authoritative GDN state cannot switch to "
                    "a multi-row/prefill forward before an explicit head "
                    "synchronization");
            }
        }
        return;
    }
    int linear_rows = 0;
    int device_authority_rows = 0;
    for (const auto& cache : session.layerCaches_) {
        if (cache.linear_conv_head_dev == nullptr) continue;
        ++linear_rows;
        device_authority_rows += cache.linear_conv_head_device_authority ? 1 : 0;
    }
    if (device_authority_rows != 0 &&
        device_authority_rows != linear_rows) {
        throw std::invalid_argument(
            "Qwen4Exp graph GDN state has mixed host/device authority");
    }
}

void Qwen4ExpBnb4Backend::SynchronizeGdnDeviceHeadsToHost(
    Context& ctx, Session& session) {
    if (!session.gdn_conv_heads_dev_.valid()) return;
    sycl::event last_d2h{};
    bool have_last_d2h = false;
    for (size_t i = 0; i < session.layerCaches_.size(); ++i) {
        auto& cache = session.layerCaches_[i];
        if (cache.linear_conv_head_dev == nullptr ||
            !cache.linear_conv_head_device_authority) {
            continue;
        }
        int* host_row = session.gdn_conv_heads_host_.data() +
            i * ops::delta_net_conv_head_device_slots;
        last_d2h = ctx.memcpy_d2h_async(
            host_row, cache.linear_conv_head_dev, sizeof(int));
        have_last_d2h = true;
    }
    if (have_last_d2h) last_d2h.wait_and_throw();
    for (size_t i = 0; i < session.layerCaches_.size(); ++i) {
        auto& cache = session.layerCaches_[i];
        if (cache.linear_conv_head_dev == nullptr ||
            !cache.linear_conv_head_device_authority) {
            continue;
        }
        int* host_row = session.gdn_conv_heads_host_.data() +
            i * ops::delta_net_conv_head_device_slots;
        cache.linear_conv_head = host_row[0];
        cache.device_state_dirty = true;
        cache.linear_conv_head_device_authority = false;
        cache.linear_conv_head_device_synced = true;
    }
}

void Qwen4ExpBnb4Backend::PublishGdnHostHeadsToDevice(
    Context& ctx, Session& session) {
    if (!session.gdn_conv_heads_dev_.valid()) return;
    std::fill(session.gdn_conv_heads_host_.begin(),
              session.gdn_conv_heads_host_.end(), 0);
    for (size_t i = 0; i < session.layerCaches_.size(); ++i) {
        auto& cache = session.layerCaches_[i];
        if (cache.linear_conv_head_dev == nullptr) continue;
        int* host_row = session.gdn_conv_heads_host_.data() +
            i * ops::delta_net_conv_head_device_slots;
        host_row[ops::delta_net_conv_head_device_head_slot] =
            cache.linear_conv_head;
        host_row[ops::delta_net_conv_head_device_previous_slot] =
            cache.linear_conv_head;
        host_row[ops::delta_net_conv_head_device_arrivals_slot] = 0;
    }
    ctx.memcpy_h2d(session.gdn_conv_heads_dev_.data(),
                   session.gdn_conv_heads_host_.data(),
                   session.gdn_conv_heads_dev_.size_bytes());
    for (auto& cache : session.layerCaches_) {
        if (cache.linear_conv_head_dev == nullptr) continue;
        cache.linear_conv_head_device_authority = false;
        cache.linear_conv_head_device_synced = true;
    }
}

void Qwen4ExpBnb4Backend::PrepareGdnGraphState(
    Context& ctx, Session& session) {
    if (!session.gdn_conv_heads_dev_.valid()) {
        throw std::invalid_argument(
            "Qwen4Exp graph GDN state was not enabled for this session");
    }
    for (const auto& cache : session.layerCaches_) {
        if (cache.linear_conv_head_device_authority) {
            throw std::invalid_argument(
                "Qwen4Exp graph GDN capture requires host head authority; "
                "synchronize the device heads first");
        }
    }
    PublishGdnHostHeadsToDevice(ctx, session);
}

void Qwen4ExpBnb4Backend::MarkGdnGraphStateDirty(Session& session) {
    for (auto& cache : session.layerCaches_) {
        if (cache.linear_conv_head_dev == nullptr) continue;
        cache.linear_conv_head_device_authority = true;
        cache.linear_conv_head_device_synced = false;
        cache.device_state_dirty = true;
    }
}

void Qwen4ExpBnb4Backend::CommitStreamedIndexerTail(
    Context& ctx, Session& session, int prevLen, int committedLen) {
    if (committedLen <= prevLen) return;
    const int ratio = cfg_.indexer_compress_ratio > 0 ? cfg_.indexer_compress_ratio : 4;
    const int baseBlock = prevLen / ratio;
    const int committedBlock = committedLen / ratio;
    const int rem = committedLen % ratio;
    if (committedBlock <= baseBlock || rem <= 0) return;
    const int srcOff = (committedBlock - baseBlock) * ratio;
    for (size_t i = 0; i < session.layerCaches_.size(); ++i) {
        auto& cache = session.layerCaches_[i];
        if (!cache.indexer_k_tail_only || !cache.indexer_k.valid()) continue;
        ctx.queue().memcpy(
            cache.indexer_k.data(),
            cache.indexer_k.data_as<bf16>() + static_cast<size_t>(srcOff) * cfg_.indexer_head_dim,
            static_cast<size_t>(rem) * cfg_.indexer_head_dim * sizeof(bf16));
    }
}

// ============================================================================
// Snapshot & Rollback
// ============================================================================

Qwen4ExpBnb4Backend::StateSnapshot& Qwen4ExpBnb4Backend::ReserveSnapshot(Session& session, int nextLength) {
    auto& snapshots = session.snapshots_;
    auto slot = std::find_if(snapshots.begin(), snapshots.end(),
        [nextLength](const auto& snapshot) { return snapshot.length == nextLength; });
    if (slot == snapshots.end()) {
        slot = std::min_element(snapshots.begin(), snapshots.end(),
            [](const auto& left, const auto& right) { return left.length < right.length; });
    }
    auto& snapshot = *slot;
    snapshot.length = -1;
    return snapshot;
}

void Qwen4ExpBnb4Backend::CaptureSnapshot(
    Context& ctx, Session& session, int nextLength, int tokenCount,
    bool force) {
    if (session.snapshots_.empty()) return;
    int step = aila::env::read_int("AILA_Q4E_PREFILL_STEP", 64);
    if (step <= 0) step = 64;
    if (!force && tokenCount <= 1 && nextLength % step != 0) return;

    ctx.synchronize();
    SynchronizeGdnDeviceHeadsToHost(ctx, session);
    auto& snapshot = ReserveSnapshot(session, nextLength);
    try {
        sycl::event last_d2h_event{};
        bool have_last_d2h_event = false;
        for (size_t i = 0; i < layers_.size(); ++i) {
            if (!owns_layer(static_cast<int>(i)) || !layers_[i].is_linear) continue;
            auto& cache = session.layerCaches_[i];
            if (cache.device_state_dirty) {
                if (!cache.host_linear_state.empty() && cache.linear_state.valid()) {
                    last_d2h_event = ctx.memcpy_d2h_async(cache.host_linear_state.data(), cache.linear_state.data(),
                                                          cache.host_linear_state.size() * sizeof(float));
                    have_last_d2h_event = true;
                }
                if (!cache.host_linear_conv_state.empty() && cache.linear_conv_state.valid()) {
                    last_d2h_event = ctx.memcpy_d2h_async(cache.host_linear_conv_state.data(), cache.linear_conv_state.data(),
                                                          cache.host_linear_conv_state.size() * sizeof(float));
                    have_last_d2h_event = true;
                }
            }
        }
        if (have_last_d2h_event) {
            last_d2h_event.wait_and_throw();
        }
        for (size_t i = 0; i < layers_.size(); ++i) {
            if (!owns_layer(static_cast<int>(i))) continue;
            auto& cache = session.layerCaches_[i];
            if (layers_[i].is_linear) {
                std::copy(cache.host_linear_state.begin(), cache.host_linear_state.end(),
                          snapshot.layers[i].linear_state_host.begin());
                std::copy(cache.host_linear_conv_state.begin(), cache.host_linear_conv_state.end(),
                          snapshot.layers[i].linear_conv_state_host.begin());
                cache.device_state_dirty = false;
                snapshot.layers[i].linear_conv_head = cache.linear_conv_head;
            } else {
                snapshot.layers[i].num_compressed_blocks = cache.num_compressed_blocks;
                const int rem = nextLength % 4;
                if (cache.indexer_k_tail_only && rem > 0 && cache.indexer_k.valid()) {
                    snapshot.layers[i].indexer_k_tail.resize(static_cast<size_t>(rem) * 128u);
                    ctx.memcpy_d2h(snapshot.layers[i].indexer_k_tail.data(),
                                   cache.indexer_k.data(),
                                   snapshot.layers[i].indexer_k_tail.size() * sizeof(bf16));
                } else {
                    snapshot.layers[i].indexer_k_tail.clear();
                }
            }
        }
        if (stage_cfg_.is_first_stage()) ple_.capture_snapshot(ctx, session.ple_state_, snapshot.ple_snapshot);
        snapshot.length = nextLength;
    } catch (...) {
        ctx.synchronize();
        throw;
    }
}

int Qwen4ExpBnb4Backend::Truncate(Session& session, int newLength) {
    ValidateSession(session);
    last_forward_was_l0_ = false;
    consecutive_b1_decode_steps_ = 0;
    if (newLength < 0 || newLength > session.currentLength_) {
        return session.currentLength_;
    }
    session.context_->synchronize();
    if (newLength == 0) {
        Reset(session);
        return 0;
    }
    int target = -1;
    const StateSnapshot* selected = nullptr;
    for (const auto& snapshot : session.snapshots_) {
        if (snapshot.length <= newLength && snapshot.length > target) {
            target = snapshot.length;
            selected = &snapshot;
        }
    }
    if (target < 0) {
        Reset(session);
        return 0;
    }
    const auto& snapshot = *selected;
    sycl::event last_h2d_event{};
    for (size_t i = 0; i < layers_.size(); ++i) {
        if (!owns_layer(static_cast<int>(i))) continue;
        auto& cache = session.layerCaches_[i];
        const auto& snap_layer = snapshot.layers[i];
        if (layers_[i].is_linear) {
            // Submit async H2D directly from snapshot storage first so PCIe DMA
            // overlaps with the host mirror copy below; last_h2d_event waits before
            // snapshot storage can be modified.
            if (!snap_layer.linear_state_host.empty() && cache.linear_state.valid()) {
                last_h2d_event = session.context_->memcpy_h2d_async(cache.linear_state.data(), snap_layer.linear_state_host.data(),
                                                                    snap_layer.linear_state_host.size() * sizeof(float));
            }
            if (!snap_layer.linear_conv_state_host.empty() && cache.linear_conv_state.valid()) {
                last_h2d_event = session.context_->memcpy_h2d_async(cache.linear_conv_state.data(), snap_layer.linear_conv_state_host.data(),
                                                                    snap_layer.linear_conv_state_host.size() * sizeof(float));
            }
            std::copy(snap_layer.linear_state_host.begin(), snap_layer.linear_state_host.end(),
                      cache.host_linear_state.begin());
            std::copy(snap_layer.linear_conv_state_host.begin(), snap_layer.linear_conv_state_host.end(),
                      cache.host_linear_conv_state.begin());
            cache.linear_conv_head = snap_layer.linear_conv_head;
            cache.device_state_dirty = false;
        } else {
            cache.num_compressed_blocks = snap_layer.num_compressed_blocks;
            if (cache.indexer_k_tail_only && !snap_layer.indexer_k_tail.empty() && cache.indexer_k.valid()) {
                last_h2d_event = session.context_->memcpy_h2d_async(
                    cache.indexer_k.data(),
                    snap_layer.indexer_k_tail.data(),
                    snap_layer.indexer_k_tail.size() * sizeof(bf16));
            }
            if (cache.kv_stream_enabled) {
                ops::qsa_kv_stream_truncate(*session.context_, cache.kv_stream_map, target);
            }
        }
    }
    if (last_h2d_event != sycl::event{}) {
        last_h2d_event.wait_and_throw();
    }
    PublishGdnHostHeadsToDevice(*session.context_, session);
    if (stage_cfg_.is_first_stage()) ple_.restore_snapshot(*session.context_, session.ple_state_, snapshot.ple_snapshot);
    session.bump_generation();
    ple_ticket_.valid = false;
    ple_next_ticket_.valid = false;

    for (auto& entry : session.snapshots_) {
        if (entry.length > target) entry.length = -1;
    }
    session.currentLength_ = target;
    session.consecutive_no_miss_layers_ = 0;
    if (is_pipeline_head()) {
        for (size_t p = 0; p < pp_peers_.size() && p < session.peer_sessions_.size(); ++p) {
            if (session.peer_sessions_[p]) {
                pp_peers_[p].backend->Truncate(*session.peer_sessions_[p], target);
            }
        }
    }
    return target;
}

void Qwen4ExpBnb4Backend::Reset(Session& session) {
    ValidateSession(session);
    last_forward_was_l0_ = false;
    consecutive_b1_decode_steps_ = 0;
    if (session.gpu_suspended_) {
        session.consecutive_no_miss_layers_ = 0;
        session.embeddingOverridePositions_.clear();
        session.embeddingOverrideValues_.clear();
        session.embeddingOverrideHiddenSize_ = 0;
        session.mropePosT_ = Tensor();
        session.mropePosH_ = Tensor();
        session.mropePosW_ = Tensor();
        session.mropePromptLength_ = 0;
        session.mropeTextPositionDelta_ = 0;
        for (auto& snapshot : session.snapshots_) snapshot.length = -1;
        for (size_t i = 0; i < layers_.size(); ++i) {
            if (!owns_layer(static_cast<int>(i))) continue;
            auto& cache = session.layerCaches_[i];
            if (layers_[i].is_linear) {
                std::fill(cache.host_linear_state.begin(), cache.host_linear_state.end(), 0.0f);
                std::fill(cache.host_linear_conv_state.begin(), cache.host_linear_conv_state.end(), 0.0f);
                cache.device_state_dirty = false;
                cache.linear_conv_head = 0;
            } else {
                cache.num_compressed_blocks = 0;
                cache.suspended_kv_tokens = 0;
                std::vector<bf16>().swap(cache.suspended_indexer_k_tail);
                std::vector<bf16>().swap(cache.suspended_indexer_compressed_k);
                std::vector<uint8_t>().swap(cache.suspended_k);
                std::vector<uint8_t>().swap(cache.suspended_v);
                std::vector<float>().swap(cache.suspended_k_scale);
                std::vector<float>().swap(cache.suspended_v_scale);
                std::vector<bf16>().swap(cache.suspended_indexer_k);
            }
        }
        session.suspended_ple_snapshot_.conv_state.clear();
        session.ple_state_.prev_tokens = {Qwen4ExpPle::EOS_TOKEN_ID, Qwen4ExpPle::EOS_TOKEN_ID};
        session.ple_state_.conv_head = 0;
        session.bump_generation();
        session.bump_buffer_generation();
        ple_ticket_.valid = false;
        ple_next_ticket_.valid = false;
        session.currentLength_ = 0;
        return;
    }
    session.context_->synchronize();
    session.consecutive_no_miss_layers_ = 0;
    session.embeddingOverridePositions_.clear();
    session.embeddingOverrideValues_.clear();
    session.embeddingOverrideHiddenSize_ = 0;
    session.mropePosT_ = Tensor();
    session.mropePosH_ = Tensor();
    session.mropePosW_ = Tensor();
    session.mropePromptLength_ = 0;
    session.mropeTextPositionDelta_ = 0;
    for (auto& snapshot : session.snapshots_) snapshot.length = -1;
    for (size_t i = 0; i < layers_.size(); ++i) {
        if (!owns_layer(static_cast<int>(i))) continue;
        auto& cache = session.layerCaches_[i];
        if (layers_[i].is_linear) {
            if (cache.linear_state.valid()) {
                session.context_->queue().memset(
                    cache.linear_state.data(), 0, cache.linear_state.size_bytes());
            }
            if (cache.linear_conv_state.valid()) {
                session.context_->queue().memset(
                    cache.linear_conv_state.data(), 0, cache.linear_conv_state.size_bytes());
            }
            std::fill(cache.host_linear_state.begin(), cache.host_linear_state.end(), 0.0f);
            std::fill(cache.host_linear_conv_state.begin(), cache.host_linear_conv_state.end(), 0.0f);
            cache.device_state_dirty = false;
            cache.linear_conv_head = 0;
        } else {
            cache.num_compressed_blocks = 0;
            if (cache.kv_stream_enabled) {
                ops::qsa_kv_stream_reset(*session.context_, cache.kv_stream_map);
            }
        }
    }
    PublishGdnHostHeadsToDevice(*session.context_, session);
    if (stage_cfg_.is_first_stage()) ple_.init_state(*session.context_, session.ple_state_);
    session.bump_generation();
    ple_ticket_.valid = false;
    ple_next_ticket_.valid = false;
    session.currentLength_ = 0;
    session.context_->synchronize();
    if (is_pipeline_head()) {
        for (size_t p = 0; p < pp_peers_.size() && p < session.peer_sessions_.size(); ++p) {
            if (session.peer_sessions_[p]) pp_peers_[p].backend->Reset(*session.peer_sessions_[p]);
        }
    }
}

bool Qwen4ExpBnb4Backend::SuspendSession(Context& ctx, Session& session) {
    ValidateSession(session);
    if (session.gpu_suspended_ || session.HasVisionOrMrope()) return false;
    const size_t before_bytes = ctx.current_allocated_bytes();
    ctx.synchronize();
    SynchronizeGdnDeviceHeadsToHost(ctx, session);

    sycl::event last_d2h{};
    bool have_d2h = false;
    for (size_t i = 0; i < layers_.size(); ++i) {
        if (!owns_layer(static_cast<int>(i)) || !layers_[i].is_linear) continue;
        auto& cache = session.layerCaches_[i];
        if (cache.device_state_dirty) {
            if (!cache.host_linear_state.empty() && cache.linear_state.valid()) {
                last_d2h = ctx.memcpy_d2h_async(cache.host_linear_state.data(),
                                                cache.linear_state.data(),
                                                cache.host_linear_state.size() * sizeof(float));
                have_d2h = true;
            }
            if (!cache.host_linear_conv_state.empty() && cache.linear_conv_state.valid()) {
                last_d2h = ctx.memcpy_d2h_async(cache.host_linear_conv_state.data(),
                                                cache.linear_conv_state.data(),
                                                cache.host_linear_conv_state.size() * sizeof(float));
                have_d2h = true;
            }
        }
    }
    if (have_d2h) last_d2h.wait_and_throw();

    const int valid_toks = std::clamp(session.currentLength_, 0, session.capacity_);
    for (size_t i = 0; i < layers_.size(); ++i) {
        if (!owns_layer(static_cast<int>(i))) continue;
        auto& cache = session.layerCaches_[i];
        if (layers_[i].is_linear) {
            cache.device_state_dirty = false;
            cache.linear_conv_head_dev = nullptr;
            cache.linear_conv_head_device_authority = false;
            cache.linear_conv_head_device_synced = true;
            cache.linear_state = Tensor();
            cache.linear_conv_state = Tensor();
        } else {
            if (cache.num_compressed_blocks > 0 && cache.indexer_compressed_k.valid()) {
                const size_t elems = static_cast<size_t>(cache.num_compressed_blocks) * 128u;
                cache.suspended_indexer_compressed_k.resize(elems);
                ctx.memcpy_d2h(cache.suspended_indexer_compressed_k.data(),
                               cache.indexer_compressed_k.data(),
                               elems * sizeof(bf16));
            } else {
                cache.suspended_indexer_compressed_k.clear();
            }
            if (cache.kv_stream_enabled) {
                if (cache.indexer_k_tail_only && cache.indexer_k.valid() && valid_toks > 0) {
                    const size_t elems = static_cast<size_t>(cache.indexer_k.numel());
                    cache.suspended_indexer_k_tail.resize(elems);
                    ctx.memcpy_d2h(cache.suspended_indexer_k_tail.data(),
                                   cache.indexer_k.data(),
                                   elems * sizeof(bf16));
                } else {
                    cache.suspended_indexer_k_tail.clear();
                }
                if (cache.indexer_k_tail_only) {
                    cache.indexer_k = Tensor();
                }
                cache.kv_stream_map = ops::QsaKvStreamMap{};
            } else {
                cache.suspended_kv_tokens = valid_toks;
                if (valid_toks > 0 && cache.k.valid() && cache.v.valid()) {
                    const size_t elem_bytes = session.kv_host_int8_ ? 1u : sizeof(bf16);
                    const size_t row_bytes = 256u * elem_bytes;
                    const size_t head_stride_bytes = static_cast<size_t>(session.capacity_) * row_bytes;
                    cache.suspended_k.resize(2u * static_cast<size_t>(valid_toks) * row_bytes);
                    cache.suspended_v.resize(2u * static_cast<size_t>(valid_toks) * row_bytes);
                    for (int h = 0; h < 2; ++h) {
                        ctx.memcpy_d2h(
                            cache.suspended_k.data() + size_t(h) * size_t(valid_toks) * row_bytes,
                            static_cast<const uint8_t*>(cache.k.data()) + size_t(h) * head_stride_bytes,
                            size_t(valid_toks) * row_bytes);
                        ctx.memcpy_d2h(
                            cache.suspended_v.data() + size_t(h) * size_t(valid_toks) * row_bytes,
                            static_cast<const uint8_t*>(cache.v.data()) + size_t(h) * head_stride_bytes,
                            size_t(valid_toks) * row_bytes);
                    }
                    if (session.kv_host_int8_ && cache.k_scale.valid() && cache.v_scale.valid()) {
                        cache.suspended_k_scale.resize(2u * static_cast<size_t>(valid_toks));
                        cache.suspended_v_scale.resize(2u * static_cast<size_t>(valid_toks));
                        for (int h = 0; h < 2; ++h) {
                            ctx.memcpy_d2h(
                                cache.suspended_k_scale.data() + size_t(h) * size_t(valid_toks),
                                cache.k_scale.data_as<float>() + size_t(h) * size_t(session.capacity_),
                                size_t(valid_toks) * sizeof(float));
                            ctx.memcpy_d2h(
                                cache.suspended_v_scale.data() + size_t(h) * size_t(valid_toks),
                                cache.v_scale.data_as<float>() + size_t(h) * size_t(session.capacity_),
                                size_t(valid_toks) * sizeof(float));
                        }
                    }
                    if (cache.indexer_k.valid()) {
                        if (cache.indexer_k_tail_only) {
                            const size_t elems = static_cast<size_t>(cache.indexer_k.numel());
                            cache.suspended_indexer_k_tail.resize(elems);
                            ctx.memcpy_d2h(cache.suspended_indexer_k_tail.data(),
                                           cache.indexer_k.data(),
                                           elems * sizeof(bf16));
                        } else {
                            cache.suspended_indexer_k.resize(static_cast<size_t>(valid_toks) * 128u);
                            ctx.memcpy_d2h(cache.suspended_indexer_k.data(),
                                           cache.indexer_k.data(),
                                           static_cast<size_t>(valid_toks) * 128u * sizeof(bf16));
                        }
                    }
                } else {
                    cache.suspended_k.clear();
                    cache.suspended_v.clear();
                    cache.suspended_k_scale.clear();
                    cache.suspended_v_scale.clear();
                    cache.suspended_indexer_k.clear();
                }
                cache.indexer_k = Tensor();
            }
            cache.k = Tensor();
            cache.v = Tensor();
            cache.k_scale = Tensor();
            cache.v_scale = Tensor();
            cache.indexer_compressed_k = Tensor();
        }
    }
    session.gdn_conv_heads_dev_ = Tensor();
    if (session.ple_state_.conv_state.valid()) {
        session.suspended_ple_snapshot_.conv_state.assign(
            static_cast<size_t>(Qwen4ExpPleState::CONV_STATE_LEN) * static_cast<size_t>(ple_.hc_hidden_size()),
            0.0f);
        if (stage_cfg_.is_first_stage()) ple_.capture_snapshot(ctx, session.ple_state_, session.suspended_ple_snapshot_);
        session.ple_state_.conv_state = Tensor();
        session.ple_state_.conv_head_dev = Tensor();
    }
    for (auto& ways : session.l0_decode_plans_) { for (auto& p : ways) p.reset(); }
    InvalidateBatchL0PlansForSession(session.session_instance_id_);
    session.bump_buffer_generation();
    session.gpu_suspended_ = true;
    SyncSessionSlot(session);
    ple_ticket_.valid = false;
    ple_next_ticket_.valid = false;
    const size_t after_bytes = ctx.current_allocated_bytes();
    const double freed_mb = (before_bytes > after_bytes)
        ? static_cast<double>(before_bytes - after_bytes) / (1024.0 * 1024.0)
        : 0.0;
    AILA_LOG_INFO("[Q4E SessionOffload] suspend id=%llu len=%d freed_mb=%.1f usm_mb=%.1f",
                  static_cast<unsigned long long>(session.session_instance_id_),
                  session.currentLength_, freed_mb, after_bytes / (1024.0 * 1024.0));
    if (is_pipeline_head()) {
        for (size_t p = 0; p < pp_peers_.size() && p < session.peer_sessions_.size(); ++p) {
            if (session.peer_sessions_[p]) {
                (void)pp_peers_[p].backend->SuspendSession(*pp_peers_[p].ctx, *session.peer_sessions_[p]);
            }
        }
    }
    return true;
}

void Qwen4ExpBnb4Backend::ResumeSession(Context& ctx, Session& session) {
    ValidateSession(session);
    if (!session.gpu_suspended_) return;
    const size_t before_bytes = ctx.current_allocated_bytes();
    const int num_layers = static_cast<int>(layers_.size());
    if (session.graph_gdn_state_enabled_) {
        session.gdn_conv_heads_dev_ = Tensor::allocate(
            ctx, {num_layers, ops::delta_net_conv_head_device_slots}, aila::DType::s32);
        ctx.queue().memset(session.gdn_conv_heads_dev_.data(), 0,
                           session.gdn_conv_heads_dev_.size_bytes());
    }
    const bool int8_kv = session.kv_host_int8_;
    const auto kv_dtype = int8_kv ? aila::DType::s8 : aila::DType::bf16;
    const int max_blocks = std::max(1, session.capacity_ / 4);
    const auto kv_stream_plan = aila::memory::qwen4exp_kv_stream_plan(
        session.capacity_, session.kv_stream_resident_tokens_, int8_kv ? 1 : 2);
    sycl::event last_h2d{};
    bool have_h2d = false;
    for (int i = 0; i < num_layers; ++i) {
        if (!owns_layer(i)) continue;
        auto& cache = session.layerCaches_[static_cast<size_t>(i)];
        if (layers_[static_cast<size_t>(i)].is_linear) {
            cache.linear_state = Tensor::allocate(
                ctx, {session.linear_value_heads_, 128, 128}, aila::DType::f32);
            cache.linear_conv_state = Tensor::allocate(
                ctx, {3, session.linear_conv_channels_}, aila::DType::f32);
            if (session.currentLength_ > 0) {
                last_h2d = ctx.memcpy_h2d_async(cache.linear_state.data(),
                                                cache.host_linear_state.data(),
                                                cache.host_linear_state.size() * sizeof(float));
                last_h2d = ctx.memcpy_h2d_async(cache.linear_conv_state.data(),
                                                cache.host_linear_conv_state.data(),
                                                cache.host_linear_conv_state.size() * sizeof(float));
                have_h2d = true;
            } else {
                ctx.queue().memset(cache.linear_state.data(), 0, cache.linear_state.size_bytes());
                ctx.queue().memset(cache.linear_conv_state.data(), 0, cache.linear_conv_state.size_bytes());
            }
            cache.device_state_dirty = false;
            if (session.graph_gdn_state_enabled_) {
                cache.linear_conv_head_dev =
                    session.gdn_conv_heads_dev_.data_as<int>() +
                    i * ops::delta_net_conv_head_device_slots;
            }
        } else {
            if (cache.kv_stream_enabled) {
                const int slot_tokens = kv_stream_plan.residentTokens;
                cache.k = Tensor::allocate(ctx, {2, slot_tokens, 256}, kv_dtype);
                cache.v = Tensor::allocate(ctx, {2, slot_tokens, 256}, kv_dtype);
                if (int8_kv) {
                    cache.k_scale = Tensor::allocate(ctx, {2, slot_tokens}, aila::DType::f32);
                    cache.v_scale = Tensor::allocate(ctx, {2, slot_tokens}, aila::DType::f32);
                }
                ops::qsa_kv_stream_init_map(ctx, cache.kv_stream_map, session.capacity_, kv_stream_plan.slotCount);
                if (cache.indexer_k_tail_only) {
                    cache.indexer_k = Tensor::allocate(ctx, {8, 128}, aila::DType::bf16);
                    if (!cache.suspended_indexer_k_tail.empty()) {
                        ctx.memcpy_h2d(cache.indexer_k.data(),
                                       cache.suspended_indexer_k_tail.data(),
                                       cache.suspended_indexer_k_tail.size() * sizeof(bf16));
                    } else {
                        ctx.queue().memset(cache.indexer_k.data(), 0, cache.indexer_k.size_bytes());
                    }
                }
            } else {
                cache.k = Tensor::allocate(ctx, {2, session.capacity_, 256}, kv_dtype);
                cache.v = Tensor::allocate(ctx, {2, session.capacity_, 256}, kv_dtype);
                if (int8_kv) {
                    cache.k_scale = Tensor::allocate(ctx, {2, session.capacity_}, aila::DType::f32);
                    cache.v_scale = Tensor::allocate(ctx, {2, session.capacity_}, aila::DType::f32);
                }
                if (cache.indexer_k_tail_only) {
                    cache.indexer_k = Tensor::allocate(ctx, {8, 128}, aila::DType::bf16);
                    if (!cache.suspended_indexer_k_tail.empty()) {
                        ctx.memcpy_h2d(cache.indexer_k.data(),
                                       cache.suspended_indexer_k_tail.data(),
                                       cache.suspended_indexer_k_tail.size() * sizeof(bf16));
                    } else {
                        ctx.queue().memset(cache.indexer_k.data(), 0, cache.indexer_k.size_bytes());
                    }
                } else {
                    cache.indexer_k = Tensor::allocate(ctx, {session.capacity_, 128}, aila::DType::bf16);
                }
                const int valid_toks = cache.suspended_kv_tokens;
                if (valid_toks > 0 && !cache.suspended_k.empty()) {
                    const size_t elem_bytes = int8_kv ? 1u : sizeof(bf16);
                    const size_t row_bytes = 256u * elem_bytes;
                    const size_t head_stride_bytes = static_cast<size_t>(session.capacity_) * row_bytes;
                    for (int h = 0; h < 2; ++h) {
                        ctx.memcpy_h2d(
                            static_cast<uint8_t*>(cache.k.data()) + size_t(h) * head_stride_bytes,
                            cache.suspended_k.data() + size_t(h) * size_t(valid_toks) * row_bytes,
                            size_t(valid_toks) * row_bytes);
                        ctx.memcpy_h2d(
                            static_cast<uint8_t*>(cache.v.data()) + size_t(h) * head_stride_bytes,
                            cache.suspended_v.data() + size_t(h) * size_t(valid_toks) * row_bytes,
                            size_t(valid_toks) * row_bytes);
                    }
                    if (int8_kv && !cache.suspended_k_scale.empty()) {
                        for (int h = 0; h < 2; ++h) {
                            ctx.memcpy_h2d(
                                cache.k_scale.data_as<float>() + size_t(h) * size_t(session.capacity_),
                                cache.suspended_k_scale.data() + size_t(h) * size_t(valid_toks),
                                size_t(valid_toks) * sizeof(float));
                            ctx.memcpy_h2d(
                                cache.v_scale.data_as<float>() + size_t(h) * size_t(session.capacity_),
                                cache.suspended_v_scale.data() + size_t(h) * size_t(valid_toks),
                                size_t(valid_toks) * sizeof(float));
                        }
                    }
                    if (!cache.indexer_k_tail_only && !cache.suspended_indexer_k.empty()) {
                        ctx.memcpy_h2d(cache.indexer_k.data(),
                                       cache.suspended_indexer_k.data(),
                                       cache.suspended_indexer_k.size() * sizeof(bf16));
                    }
                }
            }
            cache.indexer_compressed_k = Tensor::allocate(ctx, {max_blocks, 128}, aila::DType::bf16);
            if (!cache.suspended_indexer_compressed_k.empty()) {
                ctx.memcpy_h2d(cache.indexer_compressed_k.data(),
                               cache.suspended_indexer_compressed_k.data(),
                               cache.suspended_indexer_compressed_k.size() * sizeof(bf16));
            }
            cache.suspended_kv_tokens = 0;
            std::vector<bf16>().swap(cache.suspended_indexer_k_tail);
            std::vector<bf16>().swap(cache.suspended_indexer_compressed_k);
            std::vector<uint8_t>().swap(cache.suspended_k);
            std::vector<uint8_t>().swap(cache.suspended_v);
            std::vector<float>().swap(cache.suspended_k_scale);
            std::vector<float>().swap(cache.suspended_v_scale);
            std::vector<bf16>().swap(cache.suspended_indexer_k);
        }
    }
    if (have_h2d) last_h2d.wait_and_throw();
    PublishGdnHostHeadsToDevice(ctx, session);
    if (stage_cfg_.is_first_stage()) {
        ple_.init_state(ctx, session.ple_state_);
        if (session.currentLength_ > 0 && !session.suspended_ple_snapshot_.conv_state.empty()) {
            ple_.restore_snapshot(ctx, session.ple_state_, session.suspended_ple_snapshot_);
        }
    }
    std::vector<float>().swap(session.suspended_ple_snapshot_.conv_state);
    session.bump_generation();
    session.bump_buffer_generation();
    session.gpu_suspended_ = false;
    if (slot_manager_ && slot_manager_->IsValid(session.slot_handle_)) {
        slot_manager_->UpdateBinding(session.slot_handle_, MakeSessionSlotBinding(session));
    }
    SyncSessionSlot(session);
    if (is_pipeline_head()) {
        for (size_t p = 0; p < pp_peers_.size() && p < session.peer_sessions_.size(); ++p) {
            if (session.peer_sessions_[p]) {
                pp_peers_[p].backend->ResumeSession(*pp_peers_[p].ctx, *session.peer_sessions_[p]);
            }
        }
    }
    ctx.synchronize();
    const size_t after_bytes = ctx.current_allocated_bytes();
    const double alloc_mb = (after_bytes > before_bytes)
        ? static_cast<double>(after_bytes - before_bytes) / (1024.0 * 1024.0)
        : 0.0;
    AILA_LOG_INFO("[Q4E SessionOffload] resume id=%llu len=%d alloc_mb=%.1f usm_mb=%.1f",
                  static_cast<unsigned long long>(session.session_instance_id_),
                  session.currentLength_, alloc_mb, after_bytes / (1024.0 * 1024.0));
}


namespace {

struct PdTransferHeader {
    char magic[8];
    uint32_t version;
    uint32_t flags;
    int32_t num_layers;
    int32_t current_length;
    int32_t kv_is_int8;
    int32_t linear_value_heads;
    int32_t linear_conv_channels;
    int32_t full_kv_heads;
    int32_t full_head_dim;
    int32_t indexer_dim;
    int32_t ple_conv_state_len;
    int32_t ple_conv_channels;
    uint64_t payload_bytes;
    uint64_t reserved[4];
};
static_assert(sizeof(PdTransferHeader) == 96, "PdTransferHeader layout must stay stable");

struct PdPleHeader {
    int32_t prev_tokens[2];
    int32_t conv_head;
    int32_t has_conv_state;
};

struct PdLayerLinearHeader {
    int32_t layer_index;
    int32_t linear_conv_head;
    uint64_t linear_state_floats;
    uint64_t linear_conv_floats;
};

struct PdLayerFullHeader {
    int32_t layer_index;
    int32_t num_compressed_blocks;
    int32_t indexer_k_is_tail_only;
    int32_t indexer_k_rows;
    int32_t valid_tokens;
    int32_t kv_is_int8;
};

constexpr char kPdMagic[8] = {'A', 'I', 'L', 'A', 'Q', '4', 'E', '1'};
constexpr uint32_t kPdVersion = 1;

size_t CheckedAdd(size_t a, size_t b) {
    if (b > (std::numeric_limits<size_t>::max)() - a) {
        throw std::overflow_error("PD state transfer byte size overflow");
    }
    return a + b;
}

class BinaryWriter {
public:
    BinaryWriter(void* base, size_t cap) : base_(static_cast<uint8_t*>(base)), cap_(cap) {}
    void Write(const void* src, size_t n) {
        if (n == 0) return;
        if (n > cap_ - pos_) throw std::runtime_error("PD state export buffer overflow");
        std::memcpy(base_ + pos_, src, n);
        pos_ += n;
    }
    template <typename T>
    void WritePod(const T& v) { Write(&v, sizeof(T)); }
    uint8_t* Reserve(size_t n) {
        if (n > cap_ - pos_) throw std::runtime_error("PD state export buffer overflow");
        uint8_t* p = base_ + pos_;
        pos_ += n;
        return p;
    }
    size_t Pos() const noexcept { return pos_; }
private:
    uint8_t* base_ = nullptr;
    size_t cap_ = 0;
    size_t pos_ = 0;
};

class BinaryReader {
public:
    BinaryReader(const void* base, size_t size) : base_(static_cast<const uint8_t*>(base)), size_(size) {}
    void Read(void* dst, size_t n) {
        if (n == 0) return;
        if (n > size_ - pos_) throw std::runtime_error("PD state import truncated payload");
        std::memcpy(dst, base_ + pos_, n);
        pos_ += n;
    }
    template <typename T>
    void ReadPod(T& v) { Read(&v, sizeof(T)); }
    const uint8_t* Consume(size_t n) {
        if (n > size_ - pos_) throw std::runtime_error("PD state import truncated payload");
        const uint8_t* p = base_ + pos_;
        pos_ += n;
        return p;
    }
    size_t Pos() const noexcept { return pos_; }
private:
    const uint8_t* base_ = nullptr;
    size_t size_ = 0;
    size_t pos_ = 0;
};

} // namespace

size_t Qwen4ExpBnb4Backend::EstimateStateTransferBytes(const Session& session) const {
    ValidateSession(session);
    if (is_pipeline_stage()) {
        throw std::runtime_error("PD state transfer is not supported on pipeline-parallel sessions");
    }
    if (session.HasVisionOrMrope()) {
        throw std::runtime_error("PD state transfer is not supported on vision/MRoPE sessions");
    }
    const int valid_toks = std::clamp(session.currentLength_, 0, session.capacity_);
    size_t total = sizeof(PdTransferHeader);
    if (valid_toks == 0) return total;

    total = CheckedAdd(total, sizeof(PdPleHeader));
    const int32_t pleConvChannels = (ple_.hc_hidden_size() > 0)
        ? ple_.hc_hidden_size()
        : Qwen4ExpPleState::CONV_CHANNELS;
    const size_t pleFloats = static_cast<size_t>(Qwen4ExpPleState::CONV_STATE_LEN) *
                             static_cast<size_t>(pleConvChannels);
    total = CheckedAdd(total, pleFloats * sizeof(float));

    const size_t elem_bytes = session.kv_host_int8_ ? 1u : sizeof(sycl::ext::oneapi::bfloat16);
    const size_t row_bytes = 256u * elem_bytes;

    for (size_t i = 0; i < layers_.size(); ++i) {
        const auto& cache = session.layerCaches_[i];
        if (layers_[i].is_linear) {
            total = CheckedAdd(total, sizeof(PdLayerLinearHeader));
            const size_t stateFloats = static_cast<size_t>(session.linear_value_heads_) * 128u * 128u;
            const size_t convFloats = 3u * static_cast<size_t>(session.linear_conv_channels_);
            total = CheckedAdd(total, stateFloats * sizeof(float));
            total = CheckedAdd(total, convFloats * sizeof(float));
        } else {
            total = CheckedAdd(total, sizeof(PdLayerFullHeader));
            const int compBlocks = std::max(0, cache.num_compressed_blocks);
            total = CheckedAdd(total, static_cast<size_t>(compBlocks) * 128u * sizeof(sycl::ext::oneapi::bfloat16));
            const int idxRows = cache.indexer_k_tail_only ? (valid_toks % 4) : valid_toks;
            total = CheckedAdd(total, static_cast<size_t>(idxRows) * 128u * sizeof(sycl::ext::oneapi::bfloat16));
            // K + V: each [2, valid_toks, 256]
            total = CheckedAdd(total, 2u * 2u * static_cast<size_t>(valid_toks) * row_bytes);
            if (session.kv_host_int8_) {
                // K_scale + V_scale: each [2, valid_toks] f32
                total = CheckedAdd(total, 2u * 2u * static_cast<size_t>(valid_toks) * sizeof(float));
            }
        }
    }
    return total;
}

namespace {

template <typename Fn>
void RunPdParallel(size_t count, size_t maxThreads, Fn&& fn) {
    if (count == 0) return;
    const size_t nThreads = std::min(maxThreads, count);
    if (nThreads <= 1) {
        for (size_t i = 0; i < count; ++i) fn(i);
        return;
    }
    std::vector<std::thread> threads;
    threads.reserve(nThreads - 1);
    std::atomic<size_t> next{0};
    std::exception_ptr firstErr;
    std::mutex errMu;
    auto worker = [&]() {
        try {
            for (;;) {
                const size_t i = next.fetch_add(1, std::memory_order_relaxed);
                if (i >= count) break;
                fn(i);
            }
        } catch (...) {
            std::lock_guard<std::mutex> lock(errMu);
            if (!firstErr) firstErr = std::current_exception();
        }
    };
    for (size_t t = 1; t < nThreads; ++t) threads.emplace_back(worker);
    worker();
    for (auto& th : threads) th.join();
    if (firstErr) std::rethrow_exception(firstErr);
}

inline size_t PdWorkerCores() {
    const auto partition = ops::cpu::CpuCorePartitionInfo();
    const int cores = partition.partitioned ? partition.count : ops::cpu::PhysicalCoreCount();
    return static_cast<size_t>(std::max(1, cores));
}

inline size_t PdCopyThreads(size_t bytes, size_t max_threads = 6) {
    if (bytes < (16ull << 20)) return 1;
    return std::max<size_t>(1, std::min<size_t>(max_threads, PdWorkerCores()));
}

inline size_t AlignUp64(size_t v) noexcept {
    return (v + 63u) & ~size_t(63u);
}

inline uint8_t* EnsurePdPinnedStagingBuffer(Context& ctx, Tensor& staging, size_t requiredBytes) {
    if (requiredBytes == 0) return nullptr;
    constexpr size_t kGranularity = 4ull << 20;
    if (!staging.valid() || staging.size_bytes() < requiredBytes) {
        const size_t allocBytes = ((requiredBytes + kGranularity - 1u) / kGranularity) * kGranularity;
        staging = Tensor::allocate_host(ctx, {static_cast<int64_t>(allocBytes)}, aila::DType::u8);
    }
    return static_cast<uint8_t*>(staging.data());
}

} // namespace

size_t Qwen4ExpBnb4Backend::ExportSessionState(
    Context& ctx, Session& session, void* dst, size_t capacity) {
    ValidateSession(session);
    if (is_pipeline_stage()) {
        throw std::runtime_error("PD state transfer is not supported on pipeline-parallel sessions");
    }
    if (session.HasVisionOrMrope()) {
        throw std::runtime_error("PD state transfer is not supported on vision/MRoPE sessions");
    }
    if (session.gpu_suspended_) {
        ResumeSession(ctx, session);
    }
    if (!dst) {
        throw std::invalid_argument("PD state export destination buffer is null");
    }

    const auto t0 = std::chrono::steady_clock::now();
    ctx.synchronize();
    SynchronizeGdnDeviceHeadsToHost(ctx, session);

    const int valid_toks = std::clamp(session.currentLength_, 0, session.capacity_);
    const size_t required = EstimateStateTransferBytes(session);
    if (capacity < required) {
        throw std::runtime_error("PD state export buffer smaller than required bytes");
    }

    PdTransferHeader hdr{};
    std::memcpy(hdr.magic, kPdMagic, sizeof(kPdMagic));
    hdr.version = kPdVersion;
    hdr.flags = 0;
    hdr.num_layers = static_cast<int32_t>(layers_.size());
    hdr.current_length = valid_toks;
    hdr.kv_is_int8 = session.kv_host_int8_ ? 1 : 0;
    hdr.linear_value_heads = session.linear_value_heads_;
    hdr.linear_conv_channels = session.linear_conv_channels_;
    hdr.full_kv_heads = 2;
    hdr.full_head_dim = 256;
    hdr.indexer_dim = 128;
    const int32_t pleConvChannels = (ple_.hc_hidden_size() > 0)
        ? ple_.hc_hidden_size()
        : Qwen4ExpPleState::CONV_CHANNELS;
    hdr.ple_conv_state_len = Qwen4ExpPleState::CONV_STATE_LEN;
    hdr.ple_conv_channels = pleConvChannels;
    hdr.payload_bytes = static_cast<uint64_t>(required);

    BinaryWriter writer(dst, capacity);
    writer.WritePod(hdr);
    if (valid_toks == 0) {
        return writer.Pos();
    }

    const size_t pleFloats = static_cast<size_t>(Qwen4ExpPleState::CONV_STATE_LEN) *
                             static_cast<size_t>(pleConvChannels);
    uint8_t* pleHdrPtr = writer.Reserve(sizeof(PdPleHeader));
    uint8_t* pleDataPtr = writer.Reserve(pleFloats * sizeof(float));

    const size_t elem_bytes = session.kv_host_int8_ ? 1u : sizeof(sycl::ext::oneapi::bfloat16);
    const size_t row_bytes = 256u * elem_bytes;
    bool anyKvStream = false;

    struct CopyOp {
        uint8_t* shmDst = nullptr;
        const void* devSrc = nullptr;
        const void* hostSrc = nullptr;
        size_t stagingOff = 0;
        size_t bytes = 0;
    };
    struct KvExportJob {
        size_t layerIdx = 0;
        uint8_t* kOut = nullptr;
        uint8_t* vOut = nullptr;
        uint8_t* ksOut = nullptr;
        uint8_t* vsOut = nullptr;
    };

    std::vector<CopyOp> devCopyOps;
    std::vector<CopyOp> hostLinCopyOps;
    std::vector<KvExportJob> kvStreamJobs;
    std::vector<KvExportJob> kvDevJobs;
    devCopyOps.reserve(layers_.size() * 2);
    size_t stagingBytes = 0;

    // Pass 1: write layer headers and compute exact SHM + pinned staging layout.
    for (size_t i = 0; i < layers_.size(); ++i) {
        auto& cache = session.layerCaches_[i];
        if (layers_[i].is_linear) {
            PdLayerLinearHeader lhdr{};
            lhdr.layer_index = static_cast<int32_t>(i);
            lhdr.linear_conv_head = cache.linear_conv_head;
            lhdr.linear_state_floats = static_cast<uint64_t>(cache.host_linear_state.size());
            lhdr.linear_conv_floats = static_cast<uint64_t>(cache.host_linear_conv_state.size());
            writer.WritePod(lhdr);

            const size_t stBytes = cache.host_linear_state.size() * sizeof(float);
            const size_t cvBytes = cache.host_linear_conv_state.size() * sizeof(float);
            uint8_t* stOut = writer.Reserve(stBytes);
            uint8_t* cvOut = writer.Reserve(cvBytes);
            if (cache.device_state_dirty && cache.linear_state.valid() && stBytes > 0) {
                devCopyOps.push_back({stOut, cache.linear_state.data(), nullptr, stagingBytes, stBytes});
                stagingBytes += AlignUp64(stBytes);
            } else if (stBytes > 0) {
                hostLinCopyOps.push_back({stOut, nullptr, cache.host_linear_state.data(), 0, stBytes});
            }
            if (cache.device_state_dirty && cache.linear_conv_state.valid() && cvBytes > 0) {
                devCopyOps.push_back({cvOut, cache.linear_conv_state.data(), nullptr, stagingBytes, cvBytes});
                stagingBytes += AlignUp64(cvBytes);
            } else if (cvBytes > 0) {
                hostLinCopyOps.push_back({cvOut, nullptr, cache.host_linear_conv_state.data(), 0, cvBytes});
            }
        } else {
            const int compBlocks = std::max(0, cache.num_compressed_blocks);
            const int idxRows = cache.indexer_k_tail_only ? (valid_toks % 4) : valid_toks;
            PdLayerFullHeader fhdr{};
            fhdr.layer_index = static_cast<int32_t>(i);
            fhdr.num_compressed_blocks = compBlocks;
            fhdr.indexer_k_is_tail_only = cache.indexer_k_tail_only ? 1 : 0;
            fhdr.indexer_k_rows = idxRows;
            fhdr.valid_tokens = valid_toks;
            fhdr.kv_is_int8 = session.kv_host_int8_ ? 1 : 0;
            writer.WritePod(fhdr);

            if (compBlocks > 0) {
                const size_t bytes = static_cast<size_t>(compBlocks) * 128u * sizeof(sycl::ext::oneapi::bfloat16);
                uint8_t* out = writer.Reserve(bytes);
                devCopyOps.push_back({out, cache.indexer_compressed_k.data(), nullptr, stagingBytes, bytes});
                stagingBytes += AlignUp64(bytes);
            }
            if (idxRows > 0) {
                const size_t bytes = static_cast<size_t>(idxRows) * 128u * sizeof(sycl::ext::oneapi::bfloat16);
                uint8_t* out = writer.Reserve(bytes);
                devCopyOps.push_back({out, cache.indexer_k.data(), nullptr, stagingBytes, bytes});
                stagingBytes += AlignUp64(bytes);
            }

            const size_t kvHeadBytes = static_cast<size_t>(valid_toks) * row_bytes;
            uint8_t* kOut = writer.Reserve(2u * kvHeadBytes);
            uint8_t* vOut = writer.Reserve(2u * kvHeadBytes);
            uint8_t* ksOut = session.kv_host_int8_
                ? writer.Reserve(2u * static_cast<size_t>(valid_toks) * sizeof(float))
                : nullptr;
            uint8_t* vsOut = session.kv_host_int8_
                ? writer.Reserve(2u * static_cast<size_t>(valid_toks) * sizeof(float))
                : nullptr;
            if (cache.kv_stream_enabled) {
                anyKvStream = true;
                kvStreamJobs.push_back({i, kOut, vOut, ksOut, vsOut});
            } else {
                kvDevJobs.push_back({i, kOut, vOut, ksOut, vsOut});
            }
        }
    }

    // Pass 2: queue ALL device D2H copies into reusable pinned staging buffer in one async batch.
    uint8_t* stagingBase = EnsurePdPinnedStagingBuffer(ctx, pd_pinned_staging_, stagingBytes);
    sycl::event last_d2h{};
    bool have_d2h = false;
    for (const auto& op : devCopyOps) {
        last_d2h = ctx.memcpy_d2h_async(stagingBase + op.stagingOff, op.devSrc, op.bytes);
        have_d2h = true;
    }

    Qwen4ExpPleSnapshot pleSnap;
    ple_.capture_snapshot(ctx, session.ple_state_, pleSnap);
    const auto t_kv0 = std::chrono::steady_clock::now();

    // Pass 3: overlap parallel CPU KV + clean linear host copies while GPU Copy Engine DMAs.
    if (!kvStreamJobs.empty()) {
        const size_t totalKvBytes = kvStreamJobs.size() * 4u * static_cast<size_t>(valid_toks) * row_bytes;
        const size_t kvThreads = PdCopyThreads(totalKvBytes);
        RunPdParallel(kvStreamJobs.size(), kvThreads, [&](size_t j) {
            const auto& job = kvStreamJobs[j];
            const auto& cache = session.layerCaches_[job.layerIdx];
            const size_t kvHeadBytes = static_cast<size_t>(valid_toks) * row_bytes;
            int copied = 0;
            for (size_t s = 0; s < cache.host_k_segs.size() && copied < valid_toks; ++s) {
                const int seg_rows = static_cast<int>(cache.host_k_segs[s].shape(1));
                const int take = std::min(seg_rows, valid_toks - copied);
                const size_t segHeadStride = static_cast<size_t>(seg_rows) * row_bytes;
                const size_t copyBytes = static_cast<size_t>(take) * row_bytes;
                const auto* kBase = static_cast<const uint8_t*>(cache.host_k_segs[s].data());
                const auto* vBase = static_cast<const uint8_t*>(cache.host_v_segs[s].data());
                for (int h = 0; h < 2; ++h) {
                    std::memcpy(job.kOut + size_t(h) * kvHeadBytes + size_t(copied) * row_bytes,
                                kBase + size_t(h) * segHeadStride, copyBytes);
                    std::memcpy(job.vOut + size_t(h) * kvHeadBytes + size_t(copied) * row_bytes,
                                vBase + size_t(h) * segHeadStride, copyBytes);
                }
                if (session.kv_host_int8_) {
                    const auto* ksBase = cache.host_k_scale_segs[s].data_as<float>();
                    const auto* vsBase = cache.host_v_scale_segs[s].data_as<float>();
                    const size_t scaleCopyBytes = static_cast<size_t>(take) * sizeof(float);
                    for (int h = 0; h < 2; ++h) {
                        std::memcpy(job.ksOut + (size_t(h) * size_t(valid_toks) + size_t(copied)) * sizeof(float),
                                    ksBase + size_t(h) * size_t(seg_rows), scaleCopyBytes);
                        std::memcpy(job.vsOut + (size_t(h) * size_t(valid_toks) + size_t(copied)) * sizeof(float),
                                    vsBase + size_t(h) * size_t(seg_rows), scaleCopyBytes);
                    }
                }
                copied += take;
            }
            if (copied != valid_toks) {
                throw std::runtime_error("PD state export: host KV segments shorter than valid_toks");
            }
        });
    }
    if (!hostLinCopyOps.empty()) {
        const size_t hostLinThreads = std::min<size_t>(4u, PdWorkerCores());
        RunPdParallel(hostLinCopyOps.size(), hostLinThreads, [&](size_t j) {
            const auto& op = hostLinCopyOps[j];
            std::memcpy(op.shmDst, op.hostSrc, op.bytes);
        });
    }
    double kvMs = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t_kv0).count();

    // Pass 4: wait for batched D2H and parallel-copy pinned staging -> SHM.
    const auto t_wait0 = std::chrono::steady_clock::now();
    if (have_d2h) last_d2h.wait_and_throw();
    const double d2hWaitMs = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t_wait0).count();

    const auto t_shm0 = std::chrono::steady_clock::now();
    PdPleHeader pleHdr{};
    pleHdr.prev_tokens[0] = pleSnap.prev_tokens[0];
    pleHdr.prev_tokens[1] = pleSnap.prev_tokens[1];
    pleHdr.conv_head = pleSnap.conv_head;
    pleHdr.has_conv_state = (pleSnap.conv_state.size() == pleFloats) ? 1 : 0;
    std::memcpy(pleHdrPtr, &pleHdr, sizeof(pleHdr));
    if (pleHdr.has_conv_state) {
        std::memcpy(pleDataPtr, pleSnap.conv_state.data(), pleFloats * sizeof(float));
    } else {
        std::memset(pleDataPtr, 0, pleFloats * sizeof(float));
    }

    if (!devCopyOps.empty()) {
        const size_t copyThreads = PdCopyThreads(stagingBytes);
        RunPdParallel(devCopyOps.size(), copyThreads, [&](size_t j) {
            const auto& op = devCopyOps[j];
            std::memcpy(op.shmDst, stagingBase + op.stagingOff, op.bytes);
        });
    }
    const double shmCopyMs = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t_shm0).count();

    if (!kvDevJobs.empty()) {
        constexpr size_t kKvDevChunkBytes = 64ull << 20;
        struct KvDevOp { const void* devSrc = nullptr; uint8_t* shmDst = nullptr; size_t bytes = 0; };
        std::vector<KvDevOp> ops;
        ops.reserve(kvDevJobs.size() * (session.kv_host_int8_ ? 8u : 4u));
        const size_t kvHeadBytes = static_cast<size_t>(valid_toks) * row_bytes;
        const size_t head_stride_bytes = static_cast<size_t>(session.capacity_) * row_bytes;
        const size_t scaleBytes = static_cast<size_t>(valid_toks) * sizeof(float);
        for (const auto& job : kvDevJobs) {
            const auto& cache = session.layerCaches_[job.layerIdx];
            const auto* kBase = static_cast<const uint8_t*>(cache.k.data());
            const auto* vBase = static_cast<const uint8_t*>(cache.v.data());
            for (int h = 0; h < 2; ++h) {
                ops.push_back({kBase + size_t(h) * head_stride_bytes,
                               job.kOut + size_t(h) * kvHeadBytes, kvHeadBytes});
                ops.push_back({vBase + size_t(h) * head_stride_bytes,
                               job.vOut + size_t(h) * kvHeadBytes, kvHeadBytes});
            }
            if (session.kv_host_int8_) {
                const auto* ksBase = cache.k_scale.data_as<float>();
                const auto* vsBase = cache.v_scale.data_as<float>();
                for (int h = 0; h < 2; ++h) {
                    ops.push_back({ksBase + size_t(h) * size_t(session.capacity_),
                                   job.ksOut + size_t(h) * scaleBytes, scaleBytes});
                    ops.push_back({vsBase + size_t(h) * size_t(session.capacity_),
                                   job.vsOut + size_t(h) * scaleBytes, scaleBytes});
                }
            }
        }
        struct Piece { const uint8_t* src = nullptr; uint8_t* dst = nullptr; size_t bytes = 0; };
        std::vector<Piece> pieces;
        pieces.reserve(ops.size());
        for (const auto& op : ops) {
            const auto* src = static_cast<const uint8_t*>(op.devSrc);
            size_t off = 0;
            while (off < op.bytes) {
                const size_t n = std::min(kKvDevChunkBytes, op.bytes - off);
                pieces.push_back({src + off, op.shmDst + off, n});
                off += n;
            }
        }
        std::vector<std::vector<size_t>> chunks;
        std::vector<size_t> chunkBytes;
        for (size_t i = 0; i < pieces.size(); ++i) {
            if (chunks.empty() || chunkBytes.back() + pieces[i].bytes > kKvDevChunkBytes) {
                chunks.emplace_back();
                chunkBytes.push_back(0);
            }
            chunks.back().push_back(i);
            chunkBytes.back() += pieces[i].bytes;
        }
        if (!chunks.empty()) {
            uint8_t* kvStaging = EnsurePdPinnedStagingBuffer(ctx, pd_pinned_staging_, 2 * kKvDevChunkBytes);
            const auto t_kvdev0 = std::chrono::steady_clock::now();
            std::vector<sycl::event> dmaEvents(chunks.size());
            auto slot = [&](size_t c) -> uint8_t* { return kvStaging + (c % 2) * kKvDevChunkBytes; };
            auto enqueue_dma = [&](size_t c) {
                uint8_t* dst = slot(c);
                size_t off = 0;
                sycl::event ev{};
                for (size_t pi : chunks[c]) {
                    const auto& p = pieces[pi];
                    ev = ctx.memcpy_d2h_async(dst + off, p.src, p.bytes);
                    off += p.bytes;
                }
                dmaEvents[c] = ev;
            };
            auto copy_chunk = [&](size_t c) {
                uint8_t* src = slot(c);
                const auto& idxs = chunks[c];
                std::vector<size_t> offs(idxs.size(), 0);
                size_t off = 0;
                for (size_t k = 0; k < idxs.size(); ++k) { offs[k] = off; off += pieces[idxs[k]].bytes; }
                const size_t threads = PdCopyThreads(chunkBytes[c]);
                RunPdParallel(idxs.size(), threads, [&](size_t k) {
                    const auto& p = pieces[idxs[k]];
                    std::memcpy(p.dst, src + offs[k], p.bytes);
                });
            };
            try {
                enqueue_dma(0);
                for (size_t c = 0; c < chunks.size(); ++c) {
                    if (c + 1 < chunks.size()) enqueue_dma(c + 1);
                    dmaEvents[c].wait_and_throw();
                    copy_chunk(c);
                }
            } catch (...) {
                try { ctx.synchronize(); } catch (...) {}
                throw;
            }
            kvMs += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t_kvdev0).count();
        }
    }

    const double ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();
    const double mb = static_cast<double>(writer.Pos()) / (1024.0 * 1024.0);
    const double gbps = (ms > 0.001) ? (mb / 1024.0) / (ms / 1000.0) : 0.0;
    AILA_LOG_INFO("[Q4E PDTransfer] export id=%llu len=%d mb=%.2f ms=%.2f bw=%.2fGB/s d2h_wait=%.2fms kv=%.2fms shm=%.2fms kv_stream=%d",
                  static_cast<unsigned long long>(session.session_instance_id_),
                  valid_toks, mb, ms, gbps, d2hWaitMs, kvMs, shmCopyMs, anyKvStream ? 1 : 0);
    return writer.Pos();
}

void Qwen4ExpBnb4Backend::PatchExportedStateHeaderStatic(
    void* dst, size_t totalBytes, uint32_t extraFlags, uint64_t draftBytes) {
    if (!dst || totalBytes < sizeof(PdTransferHeader)) {
        throw std::invalid_argument("PD state header patch buffer is invalid");
    }
    PdTransferHeader hdr{};
    std::memcpy(&hdr, dst, sizeof(hdr));
    if (std::memcmp(hdr.magic, kPdMagic, sizeof(kPdMagic)) != 0 || hdr.version != kPdVersion) {
        throw std::runtime_error("PD state header patch: invalid magic or version");
    }
    hdr.flags |= extraFlags;
    hdr.payload_bytes = static_cast<uint64_t>(totalBytes);
    hdr.reserved[0] = draftBytes;
    std::memcpy(dst, &hdr, sizeof(hdr));
}

void Qwen4ExpBnb4Backend::ImportSessionState(
    Context& ctx, Session& session, const void* src, size_t size,
    size_t* outBaseBytesConsumed, uint32_t* outHeaderFlags, uint64_t* outDraftBytes) {
    if (outBaseBytesConsumed) *outBaseBytesConsumed = 0;
    if (outHeaderFlags) *outHeaderFlags = 0;
    if (outDraftBytes) *outDraftBytes = 0;
    ValidateSession(session);
    if (is_pipeline_stage()) {
        throw std::runtime_error("PD state import is not supported on pipeline-parallel sessions");
    }
    if (!src || size < sizeof(PdTransferHeader)) {
        throw std::invalid_argument("PD state import buffer is invalid");
    }
    if (session.gpu_suspended_) {
        ResumeSession(ctx, session);
    }

    const auto t0 = std::chrono::steady_clock::now();
    ctx.synchronize();

    BinaryReader reader(src, size);
    PdTransferHeader hdr{};
    reader.ReadPod(hdr);
    if (std::memcmp(hdr.magic, kPdMagic, sizeof(kPdMagic)) != 0 || hdr.version != kPdVersion) {
        throw std::runtime_error("PD state import: invalid header magic or version");
    }
    if (outHeaderFlags) *outHeaderFlags = hdr.flags;
    if (outDraftBytes) *outDraftBytes = hdr.reserved[0];
    const int32_t pleConvChannels = (ple_.hc_hidden_size() > 0)
        ? ple_.hc_hidden_size()
        : Qwen4ExpPleState::CONV_CHANNELS;
    if (hdr.num_layers != static_cast<int32_t>(layers_.size()) ||
        hdr.full_kv_heads != 2 || hdr.full_head_dim != 256 || hdr.indexer_dim != 128 ||
        hdr.linear_value_heads != session.linear_value_heads_ ||
        hdr.linear_conv_channels != session.linear_conv_channels_ ||
        hdr.ple_conv_state_len != Qwen4ExpPleState::CONV_STATE_LEN ||
        hdr.ple_conv_channels != pleConvChannels) {
        throw std::runtime_error("PD state import: model geometry mismatch");
    }
    if (hdr.current_length < 0 || hdr.current_length > session.capacity_) {
        throw std::runtime_error("PD state import: length exceeds destination session capacity");
    }
    if ((hdr.kv_is_int8 != 0) != session.kv_host_int8_) {
        throw std::runtime_error("PD state import: KV dtype mismatch between Prefill and Decode workers");
    }

    // Invalidate transient decode/L0 plans and vision overrides before overwriting state.
    for (auto& ways : session.l0_decode_plans_) { for (auto& p : ways) p.reset(); }
    InvalidateBatchL0PlansForSession(session.session_instance_id_);
    session.embeddingOverridePositions_.clear();
    session.embeddingOverrideValues_.clear();
    session.embeddingOverrideHiddenSize_ = 0;
    session.mropePosT_ = Tensor();
    session.mropePosH_ = Tensor();
    session.mropePosW_ = Tensor();
    session.mropePromptLength_ = 0;
    session.mropeTextPositionDelta_ = 0;
    for (auto& snap : session.snapshots_) snap.length = -1;
    ple_ticket_.valid = false;
    ple_next_ticket_.valid = false;

    const int valid_toks = hdr.current_length;
    if (valid_toks == 0) {
        Reset(session);
        if (outBaseBytesConsumed) *outBaseBytesConsumed = reader.Pos();
        return;
    }

    const size_t pleFloats = static_cast<size_t>(Qwen4ExpPleState::CONV_STATE_LEN) *
                             static_cast<size_t>(pleConvChannels);
    PdPleHeader pleHdr{};
    reader.ReadPod(pleHdr);
    Qwen4ExpPleSnapshot pleSnap;
    pleSnap.prev_tokens = {pleHdr.prev_tokens[0], pleHdr.prev_tokens[1]};
    pleSnap.conv_head = pleHdr.conv_head;
    pleSnap.conv_state.resize(pleFloats);
    reader.Read(pleSnap.conv_state.data(), pleFloats * sizeof(float));
    if (pleHdr.has_conv_state == 0) {
        std::fill(pleSnap.conv_state.begin(), pleSnap.conv_state.end(), 0.0f);
    }

    session.EnsureKvHostCapacity(ctx, valid_toks);

    const size_t elem_bytes = session.kv_host_int8_ ? 1u : sizeof(sycl::ext::oneapi::bfloat16);
    const size_t row_bytes = 256u * elem_bytes;
    bool anyKvStream = false;

    struct StageToDevOp {
        const uint8_t* shmSrc = nullptr;
        void* devDst = nullptr;
        size_t stagingOff = 0;
        size_t bytes = 0;
    };
    struct LinearHostCopyJob {
        size_t layerIdx = 0;
        size_t stateOff = 0;
        size_t stateBytes = 0;
        size_t convOff = 0;
        size_t convBytes = 0;
    };
    struct KvImportJob {
        size_t layerIdx = 0;
        const uint8_t* kIn = nullptr;
        const uint8_t* vIn = nullptr;
        const uint8_t* ksIn = nullptr;
        const uint8_t* vsIn = nullptr;
    };
    struct TailSaveJob {
        size_t layerIdx = 0;
        const uint8_t* shmSrc = nullptr;
        size_t bytes = 0;
    };

    std::vector<StageToDevOp> devOps;
    std::vector<LinearHostCopyJob> linHostJobs;
    std::vector<KvImportJob> kvStreamJobs;
    std::vector<KvImportJob> kvDevJobs;
    std::vector<TailSaveJob> tailSaveJobs;
    devOps.reserve(layers_.size() * 2);
    size_t stagingBytes = 0;

    // Pass 1: parse & validate all 40 layer headers, compute staging offsets.
    for (size_t i = 0; i < layers_.size(); ++i) {
        auto& cache = session.layerCaches_[i];
        if (layers_[i].is_linear) {
            PdLayerLinearHeader lhdr{};
            reader.ReadPod(lhdr);
            if (lhdr.layer_index != static_cast<int32_t>(i) ||
                lhdr.linear_state_floats != cache.host_linear_state.size() ||
                lhdr.linear_conv_floats != cache.host_linear_conv_state.size()) {
                throw std::runtime_error("PD state import linear layer geometry mismatch");
            }
            const size_t stBytes = cache.host_linear_state.size() * sizeof(float);
            const size_t cvBytes = cache.host_linear_conv_state.size() * sizeof(float);
            const uint8_t* stPtr = reader.Consume(stBytes);
            const uint8_t* cvPtr = reader.Consume(cvBytes);
            cache.linear_conv_head = lhdr.linear_conv_head;
            cache.device_state_dirty = false;

            const size_t stOff = stagingBytes;
            devOps.push_back({stPtr, cache.linear_state.data(), stOff, stBytes});
            stagingBytes += AlignUp64(stBytes);
            const size_t cvOff = stagingBytes;
            devOps.push_back({cvPtr, cache.linear_conv_state.data(), cvOff, cvBytes});
            stagingBytes += AlignUp64(cvBytes);
            linHostJobs.push_back({i, stOff, stBytes, cvOff, cvBytes});
        } else {
            PdLayerFullHeader fhdr{};
            reader.ReadPod(fhdr);
            if (fhdr.layer_index != static_cast<int32_t>(i) ||
                fhdr.valid_tokens != valid_toks ||
                (fhdr.kv_is_int8 != 0) != session.kv_host_int8_) {
                throw std::runtime_error("PD state import full attention layer mismatch");
            }
            cache.num_compressed_blocks = fhdr.num_compressed_blocks;
            if (fhdr.num_compressed_blocks > 0) {
                const size_t bytes = static_cast<size_t>(fhdr.num_compressed_blocks) * 128u * sizeof(sycl::ext::oneapi::bfloat16);
                const uint8_t* ptr = reader.Consume(bytes);
                devOps.push_back({ptr, cache.indexer_compressed_k.data(), stagingBytes, bytes});
                stagingBytes += AlignUp64(bytes);
            }

            const size_t idxBytes = static_cast<size_t>(fhdr.indexer_k_rows) * 128u * sizeof(sycl::ext::oneapi::bfloat16);
            const uint8_t* idxPtr = reader.Consume(idxBytes);
            const int rem = valid_toks % 4;
            if (cache.indexer_k_tail_only) {
                if (rem > 0) {
                    const size_t remBytes = static_cast<size_t>(rem) * 128u * sizeof(sycl::ext::oneapi::bfloat16);
                    if (fhdr.indexer_k_is_tail_only) {
                        if (fhdr.indexer_k_rows < rem) {
                            throw std::runtime_error("PD state import indexer tail rows mismatch");
                        }
                        devOps.push_back({idxPtr, cache.indexer_k.data(), stagingBytes, remBytes});
                        stagingBytes += AlignUp64(remBytes);
                        tailSaveJobs.push_back({i, idxPtr, remBytes});
                    } else {
                        const size_t baseRow = static_cast<size_t>(fhdr.num_compressed_blocks) * 4u;
                        if (baseRow + static_cast<size_t>(rem) > static_cast<size_t>(fhdr.indexer_k_rows)) {
                            throw std::runtime_error("PD state import full indexer rows shorter than tail");
                        }
                        const size_t offBytes = baseRow * 128u * sizeof(sycl::ext::oneapi::bfloat16);
                        devOps.push_back({idxPtr + offBytes, cache.indexer_k.data(), stagingBytes, remBytes});
                        stagingBytes += AlignUp64(remBytes);
                        tailSaveJobs.push_back({i, idxPtr + offBytes, remBytes});
                    }
                }
            } else {
                if (!fhdr.indexer_k_is_tail_only) {
                    if (idxBytes > 0) {
                        devOps.push_back({idxPtr, cache.indexer_k.data(), stagingBytes, idxBytes});
                        stagingBytes += AlignUp64(idxBytes);
                    }
                } else {
                    if (!aila::env::read_flag("AILA_QSA_COMPRESSED_K", true) && valid_toks > 2051) {
                        throw std::runtime_error(
                            "PD state import: source used tail-only indexer_k while destination requires full indexer_k");
                    }
                    if (rem > 0 && fhdr.indexer_k_rows >= rem) {
                        const size_t baseRow = static_cast<size_t>(fhdr.num_compressed_blocks) * 4u;
                        const size_t dstOff = baseRow * 128u * sizeof(sycl::ext::oneapi::bfloat16);
                        const size_t remBytes = static_cast<size_t>(rem) * 128u * sizeof(sycl::ext::oneapi::bfloat16);
                        devOps.push_back({idxPtr, static_cast<uint8_t*>(cache.indexer_k.data()) + dstOff, stagingBytes, remBytes});
                        stagingBytes += AlignUp64(remBytes);
                    }
                }
            }

            const size_t kvHeadBytes = static_cast<size_t>(valid_toks) * row_bytes;
            const uint8_t* kIn = reader.Consume(2u * kvHeadBytes);
            const uint8_t* vIn = reader.Consume(2u * kvHeadBytes);
            const uint8_t* ksIn = session.kv_host_int8_
                ? reader.Consume(2u * static_cast<size_t>(valid_toks) * sizeof(float))
                : nullptr;
            const uint8_t* vsIn = session.kv_host_int8_
                ? reader.Consume(2u * static_cast<size_t>(valid_toks) * sizeof(float))
                : nullptr;
            if (cache.kv_stream_enabled) {
                anyKvStream = true;
                kvStreamJobs.push_back({i, kIn, vIn, ksIn, vsIn});
            } else {
                kvDevJobs.push_back({i, kIn, vIn, ksIn, vsIn});
            }
        }
    }

    // Pass 2: parallel copy SHM -> reusable pinned host staging for device tensors.
    const auto t_stage0 = std::chrono::steady_clock::now();
    uint8_t* stagingBase = EnsurePdPinnedStagingBuffer(ctx, pd_pinned_staging_, stagingBytes);
    if (!devOps.empty()) {
        const size_t copyThreads = PdCopyThreads(stagingBytes);
        RunPdParallel(devOps.size(), copyThreads, [&](size_t j) {
            const auto& op = devOps[j];
            std::memcpy(stagingBase + op.stagingOff, op.shmSrc, op.bytes);
        });
    }
    const double stageMs = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t_stage0).count();

    // Pass 3: queue ALL device H2D DMAs in one async batch from pinned staging.
    sycl::event last_h2d{};
    bool have_h2d = false;
    for (const auto& op : devOps) {
        last_h2d = ctx.memcpy_h2d_async(op.devDst, stagingBase + op.stagingOff, op.bytes);
        have_h2d = true;
    }

    // Pass 4: overlap parallel CPU KV import + linear host mirror population while GPU DMAs.
    const auto t_kv0 = std::chrono::steady_clock::now();
    if (!kvStreamJobs.empty()) {
        const size_t totalKvBytes = kvStreamJobs.size() * 4u * static_cast<size_t>(valid_toks) * row_bytes;
        const size_t kvThreads = PdCopyThreads(totalKvBytes);
        RunPdParallel(kvStreamJobs.size(), kvThreads, [&](size_t j) {
            const auto& job = kvStreamJobs[j];
            auto& cache = session.layerCaches_[job.layerIdx];
            const size_t kvHeadBytes = static_cast<size_t>(valid_toks) * row_bytes;
            int copied = 0;
            for (size_t s = 0; s < cache.host_k_segs.size() && copied < valid_toks; ++s) {
                const int seg_rows = static_cast<int>(cache.host_k_segs[s].shape(1));
                const int take = std::min(seg_rows, valid_toks - copied);
                const size_t segHeadStride = static_cast<size_t>(seg_rows) * row_bytes;
                const size_t copyBytes = static_cast<size_t>(take) * row_bytes;
                auto* kBase = static_cast<uint8_t*>(cache.host_k_segs[s].data());
                auto* vBase = static_cast<uint8_t*>(cache.host_v_segs[s].data());
                for (int h = 0; h < 2; ++h) {
                    std::memcpy(kBase + size_t(h) * segHeadStride,
                                job.kIn + size_t(h) * kvHeadBytes + size_t(copied) * row_bytes, copyBytes);
                    std::memcpy(vBase + size_t(h) * segHeadStride,
                                job.vIn + size_t(h) * kvHeadBytes + size_t(copied) * row_bytes, copyBytes);
                }
                if (session.kv_host_int8_) {
                    auto* ksBase = cache.host_k_scale_segs[s].data_as<float>();
                    auto* vsBase = cache.host_v_scale_segs[s].data_as<float>();
                    const size_t scaleCopyBytes = static_cast<size_t>(take) * sizeof(float);
                    for (int h = 0; h < 2; ++h) {
                        std::memcpy(ksBase + size_t(h) * size_t(seg_rows),
                                    job.ksIn + (size_t(h) * size_t(valid_toks) + size_t(copied)) * sizeof(float),
                                    scaleCopyBytes);
                        std::memcpy(vsBase + size_t(h) * size_t(seg_rows),
                                    job.vsIn + (size_t(h) * size_t(valid_toks) + size_t(copied)) * sizeof(float),
                                    scaleCopyBytes);
                    }
                }
                copied += take;
            }
            if (copied != valid_toks) {
                throw std::runtime_error("PD state import: destination host KV segments shorter than valid_toks");
            }
        });
        for (const auto& job : kvStreamJobs) {
            ops::qsa_kv_stream_reset(ctx, session.layerCaches_[job.layerIdx].kv_stream_map);
        }
    }
    if (!linHostJobs.empty()) {
        const size_t hostLinThreads = std::min<size_t>(4u, PdWorkerCores());
        RunPdParallel(linHostJobs.size(), hostLinThreads, [&](size_t j) {
            const auto& job = linHostJobs[j];
            auto& cache = session.layerCaches_[job.layerIdx];
            if (job.stateBytes > 0) {
                std::memcpy(cache.host_linear_state.data(), stagingBase + job.stateOff, job.stateBytes);
            }
            if (job.convBytes > 0) {
                std::memcpy(cache.host_linear_conv_state.data(), stagingBase + job.convOff, job.convBytes);
            }
        });
    }
    double kvMs = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t_kv0).count();

    // Pass 5: wait for H2D DMA and publish device heads / PLE / snapshot 0.
    const auto t_wait0 = std::chrono::steady_clock::now();
    if (have_h2d) last_h2d.wait_and_throw();
    const double h2dWaitMs = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t_wait0).count();

    if (!kvDevJobs.empty()) {
        constexpr size_t kKvDevChunkBytes = 64ull << 20;
        struct KvDevOp { const uint8_t* shmSrc = nullptr; void* devDst = nullptr; size_t bytes = 0; };
        std::vector<KvDevOp> ops;
        ops.reserve(kvDevJobs.size() * (session.kv_host_int8_ ? 8u : 4u));
        const size_t kvHeadBytes = static_cast<size_t>(valid_toks) * row_bytes;
        const size_t head_stride_bytes = static_cast<size_t>(session.capacity_) * row_bytes;
        const size_t scaleBytes = static_cast<size_t>(valid_toks) * sizeof(float);
        for (const auto& job : kvDevJobs) {
            auto& cache = session.layerCaches_[job.layerIdx];
            auto* kBase = static_cast<uint8_t*>(cache.k.data());
            auto* vBase = static_cast<uint8_t*>(cache.v.data());
            for (int h = 0; h < 2; ++h) {
                ops.push_back({job.kIn + size_t(h) * kvHeadBytes,
                               kBase + size_t(h) * head_stride_bytes, kvHeadBytes});
                ops.push_back({job.vIn + size_t(h) * kvHeadBytes,
                               vBase + size_t(h) * head_stride_bytes, kvHeadBytes});
            }
            if (session.kv_host_int8_) {
                auto* ksBase = cache.k_scale.data_as<float>();
                auto* vsBase = cache.v_scale.data_as<float>();
                for (int h = 0; h < 2; ++h) {
                    ops.push_back({job.ksIn + size_t(h) * scaleBytes,
                                   ksBase + size_t(h) * size_t(session.capacity_), scaleBytes});
                    ops.push_back({job.vsIn + size_t(h) * scaleBytes,
                                   vsBase + size_t(h) * size_t(session.capacity_), scaleBytes});
                }
            }
        }
        struct Piece { const uint8_t* src = nullptr; uint8_t* dst = nullptr; size_t bytes = 0; };
        std::vector<Piece> pieces;
        pieces.reserve(ops.size());
        for (const auto& op : ops) {
            auto* dst = static_cast<uint8_t*>(op.devDst);
            size_t off = 0;
            while (off < op.bytes) {
                const size_t n = std::min(kKvDevChunkBytes, op.bytes - off);
                pieces.push_back({op.shmSrc + off, dst + off, n});
                off += n;
            }
        }
        std::vector<std::vector<size_t>> chunks;
        std::vector<size_t> chunkBytes;
        for (size_t i = 0; i < pieces.size(); ++i) {
            if (chunks.empty() || chunkBytes.back() + pieces[i].bytes > kKvDevChunkBytes) {
                chunks.emplace_back();
                chunkBytes.push_back(0);
            }
            chunks.back().push_back(i);
            chunkBytes.back() += pieces[i].bytes;
        }
        if (!chunks.empty()) {
            uint8_t* kvStaging = EnsurePdPinnedStagingBuffer(ctx, pd_pinned_staging_, 2 * kKvDevChunkBytes);
            const auto t_kvdev0 = std::chrono::steady_clock::now();
            std::vector<sycl::event> dmaEvents(chunks.size());
            auto slot = [&](size_t c) -> uint8_t* { return kvStaging + (c % 2) * kKvDevChunkBytes; };
            auto copy_to_slot = [&](size_t c) {
                uint8_t* dst = slot(c);
                const auto& idxs = chunks[c];
                std::vector<size_t> offs(idxs.size(), 0);
                size_t off = 0;
                for (size_t k = 0; k < idxs.size(); ++k) { offs[k] = off; off += pieces[idxs[k]].bytes; }
                const size_t threads = PdCopyThreads(chunkBytes[c]);
                RunPdParallel(idxs.size(), threads, [&](size_t k) {
                    const auto& p = pieces[idxs[k]];
                    std::memcpy(dst + offs[k], p.src, p.bytes);
                });
            };
            auto enqueue_h2d = [&](size_t c) {
                uint8_t* src = slot(c);
                size_t off = 0;
                sycl::event ev{};
                for (size_t pi : chunks[c]) {
                    const auto& p = pieces[pi];
                    ev = ctx.memcpy_h2d_async(p.dst, src + off, p.bytes);
                    off += p.bytes;
                }
                dmaEvents[c] = ev;
            };
            try {
                copy_to_slot(0);
                enqueue_h2d(0);
                for (size_t c = 0; c < chunks.size(); ++c) {
                    if (c + 1 < chunks.size()) {
                        copy_to_slot(c + 1);
                        enqueue_h2d(c + 1);
                    }
                    dmaEvents[c].wait_and_throw();
                }
            } catch (...) {
                try { ctx.synchronize(); } catch (...) {}
                throw;
            }
            kvMs += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t_kvdev0).count();
        }
    }

    PublishGdnHostHeadsToDevice(ctx, session);
    if (stage_cfg_.is_first_stage()) {
        ple_.restore_snapshot(ctx, session.ple_state_, pleSnap);
    }
    session.currentLength_ = valid_toks;
    session.bump_generation();
    session.bump_buffer_generation();
    if (slot_manager_ && slot_manager_->IsValid(session.slot_handle_)) {
        slot_manager_->UpdateBinding(session.slot_handle_, MakeSessionSlotBinding(session));
    }
    SyncSessionSlot(session);

    if (!session.snapshots_.empty()) {
        auto& snap = session.snapshots_[0];
        snap.length = valid_toks;
        snap.ple_snapshot = std::move(pleSnap);
        for (size_t i = 0; i < layers_.size(); ++i) {
            const auto& cache = session.layerCaches_[i];
            if (layers_[i].is_linear) {
                snap.layers[i].linear_state_host = cache.host_linear_state;
                snap.layers[i].linear_conv_state_host = cache.host_linear_conv_state;
                snap.layers[i].linear_conv_head = cache.linear_conv_head;
            } else {
                snap.layers[i].num_compressed_blocks = cache.num_compressed_blocks;
                snap.layers[i].indexer_k_tail.clear();
            }
        }
        for (const auto& tj : tailSaveJobs) {
            auto& tail = snap.layers[tj.layerIdx].indexer_k_tail;
            tail.resize(tj.bytes / sizeof(sycl::ext::oneapi::bfloat16));
            std::memcpy(tail.data(), tj.shmSrc, tj.bytes);
        }
    }

    if (outBaseBytesConsumed) *outBaseBytesConsumed = reader.Pos();
    ctx.synchronize();
    const double ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();
    const double mb = static_cast<double>(reader.Pos()) / (1024.0 * 1024.0);
    const double gbps = (ms > 0.001) ? (mb / 1024.0) / (ms / 1000.0) : 0.0;
    AILA_LOG_INFO("[Q4E PDTransfer] import id=%llu len=%d mb=%.2f ms=%.2f bw=%.2fGB/s stage=%.2fms kv=%.2fms h2d_wait=%.2fms kv_stream=%d",
                  static_cast<unsigned long long>(session.session_instance_id_),
                  valid_toks, mb, ms, gbps, stageMs, kvMs, h2dWaitMs, anyKvStream ? 1 : 0);
}

bool Qwen4ExpBnb4Backend::truncate_kv_cache(int new_len) {
    if (new_len >= get_current_context_len()) return true;
    if (new_len <= 0) {
        reset();
        return false;
    }
    return Truncate(DefaultSession(*context_), new_len) > 0;
}

void Qwen4ExpBnb4Backend::reset() {
    if (defaultSession_) Reset(*defaultSession_);
}

aila::memory::KvSlotBinding Qwen4ExpBnb4Backend::MakeSessionSlotBinding(const Session& session) const noexcept {
    aila::memory::KvSlotBinding b{};
    b.backend_tag = static_cast<uint64_t>(session.Capacity());
    if (stage_cfg_.is_first_stage()) {
        b.device_ptrs[0] = session.ple_state_.conv_state.data();
    }
    const int l_begin = stage_layer_begin();
    const int l_end = stage_layer_end();
    for (int L = l_begin; L < l_end && L < static_cast<int>(layers_.size()) && L < static_cast<int>(session.layerCaches_.size()); ++L) {
        const auto& c = session.layerCaches_[static_cast<size_t>(L)];
        if (layers_[static_cast<size_t>(L)].is_linear) {
            if (!b.device_ptrs[1]) b.device_ptrs[1] = c.linear_state.data();
        } else {
            if (!b.device_ptrs[2]) {
                b.device_ptrs[2] = c.k.data();
                b.device_ptrs[3] = c.v.data();
                b.device_ptrs[4] = c.indexer_k.data();
                b.device_ptrs[5] = c.indexer_compressed_k.data();
                b.device_ptrs[6] = c.kv_stream_enabled ? c.kv_stream_map.page_table.data() : nullptr;
                b.device_ptrs[7] = c.k_scale.valid() ? c.k_scale.data() : nullptr;
            }
        }
    }
    return b;
}

void Qwen4ExpBnb4Backend::RegisterPeerSessionIds(
    uint64_t head_session_id, std::vector<uint64_t> peer_ids) {
    if (head_session_id == 0) return;
    std::lock_guard<std::mutex> lock(peer_session_ids_mu_);
    peer_session_ids_[head_session_id] = std::move(peer_ids);
}

void Qwen4ExpBnb4Backend::UnregisterPeerSessionIds(uint64_t head_session_id) noexcept {
    if (head_session_id == 0) return;
    try {
        std::lock_guard<std::mutex> lock(peer_session_ids_mu_);
        peer_session_ids_.erase(head_session_id);
    } catch (...) {}
}

void Qwen4ExpBnb4Backend::SyncSessionSlot(const Session& session) noexcept {
    if (!slot_manager_ || !slot_manager_->IsValid(session.slot_handle_)) return;
    try {
        slot_manager_->SetSuspended(session.slot_handle_, session.gpu_suspended_);
        const int clamped = std::clamp(session.currentLength_, 0, session.capacity_);
        slot_manager_->SyncPosition(session.slot_handle_, clamped);
    } catch (...) {}
}

std::unique_ptr<Qwen4ExpBnb4Backend::Session> Qwen4ExpBnb4Backend::CreateSession(
    Context& ctx, std::size_t maxSnapshots) {
    if (!slot_manager_) {
        ConfigureSlotManager();
    }
    auto handle = slot_manager_->AcquireSlot(max_seq_len_);
    struct SlotGuard {
        std::shared_ptr<aila::memory::BatchSlotManager> mgr;
        aila::memory::BatchSlotHandle handle;
        ~SlotGuard() {
            if (mgr && handle.Valid()) {
                mgr->ReleaseSlot(handle);
            }
        }
    } slot_guard{slot_manager_, handle};
    const uint64_t instanceId = handle.session_id;
    auto session = std::unique_ptr<Session>(
        new Session(ctx, max_seq_len_, sessionOwner_, maxSnapshots, instanceId,
                    resolved_kv_resident_tokens_,
                    cfg_.num_hidden_layers, linear_kv_heads_, linear_qkv_dim_,
                    stage_layer_begin(), stage_layer_end(), KvQuantInt8()));
    session->slot_handle_ = handle;
    session->slot_manager_ = slot_manager_;
    slot_guard.handle = {};
    if (stage_cfg_.is_first_stage()) {
        ple_.init_state(ctx, session->ple_state_);
    }
    if (!pd_pinned_staging_.valid() &&
        aila::env::read_string("AILA_MULTIGPU_MODE", "") == "pd" &&
        aila::env::read_int_raw("AILA_PD_PREWARM_DECODE_SESSIONS", 1) > 0) {
        (void)EnsurePdPinnedStagingBuffer(ctx, pd_pinned_staging_, 128ull << 20);
        AILA_LOG_INFO("[Q4E PDTransfer] prewarmed pinned staging buffer (128 MiB)");
    }
    // Exact device payload of the tensors this Session owns, matching
    // qwen4exp_session_memory's device reservation. Model weights, expert
    // cache and shared execution scratch are budgeted elsewhere.
    size_t cacheBytes = 0;
    for (const auto& cache : session->layerCaches_) {
        for (const Tensor* tensor : {&cache.k, &cache.v,
                                     &cache.indexer_compressed_k, &cache.linear_state,
                                     &cache.linear_conv_state, &cache.k_scale,
                                     &cache.v_scale,
                                     &cache.kv_stream_map.page_table,
                                     &cache.kv_stream_map.slot_block,
                                     &cache.kv_stream_map.slot_stamp,
                                     &cache.kv_stream_map.slot_ref,
                                     &cache.kv_stream_map.miss_block,
                                     &cache.kv_stream_map.miss_slot,
                                     &cache.kv_stream_map.ctl}) {
            cacheBytes = aila::memory::checked_memory_sum(cacheBytes, tensor->size_bytes());
        }
        if (!cache.kv_stream_enabled || cache.indexer_k_tail_only) {
            cacheBytes = aila::memory::checked_memory_sum(cacheBytes, cache.indexer_k.size_bytes());
        }
    }
    if (stage_cfg_.is_first_stage()) {
        cacheBytes = aila::memory::checked_memory_sum(
            cacheBytes, session->gdn_conv_heads_dev_.size_bytes());
    }
    session->cacheBytes_ = aila::memory::checked_memory_sum(
        cacheBytes, session->ple_state_.conv_state.size_bytes());
    session->cacheBytes_ = aila::memory::checked_memory_sum(
        session->cacheBytes_, session->ple_state_.conv_head_dev.size_bytes());
    for (auto& snapshot : session->snapshots_) {
        snapshot.layers.resize(layers_.size());
        if (stage_cfg_.is_first_stage()) {
            snapshot.ple_snapshot.conv_state.assign(
                static_cast<size_t>(Qwen4ExpPleState::CONV_STATE_LEN) * static_cast<size_t>(ple_.hc_hidden_size()), 0.0f);
        }
        for (size_t i = 0; i < layers_.size(); ++i) {
            if (!owns_layer(static_cast<int>(i)) || !layers_[i].is_linear) continue;
            const auto& cache = session->layerCaches_[i];
            snapshot.layers[i].linear_state_host.resize(cache.host_linear_state.size());
            snapshot.layers[i].linear_conv_state_host.resize(cache.host_linear_conv_state.size());
        }
    }
    slot_manager_->UpdateBinding(session->slot_handle_, MakeSessionSlotBinding(*session));
    if (is_pipeline_head()) {
        session->peer_sessions_.reserve(pp_peers_.size());
        std::vector<uint64_t> peerIds;
        peerIds.reserve(pp_peers_.size());
        for (auto& peer : pp_peers_) {
            auto peer_sess = peer.backend->CreateSession(*peer.ctx, maxSnapshots);
            peerIds.push_back(peer_sess->session_instance_id_);
            session->cacheBytes_ = aila::memory::checked_memory_sum(
                session->cacheBytes_, peer_sess->CacheBytes());
            session->peer_sessions_.push_back(std::move(peer_sess));
        }
        RegisterPeerSessionIds(instanceId, std::move(peerIds));
    }
    return session;
}

bool Qwen4ExpBnb4Backend::CanCaptureInteriorCheckpoint(
    const Session& session, int count, int checkpointAfter) const {
    const bool allow_long = aila::env::read_flag("AILA_Q4E_LONG_INLINE_CHECKPOINT", true) &&
                            prefill_attention_tile_ == 0;
    const int max_count = allow_long ? session.Capacity() : 64;
    if (count < 4 || count > max_count || checkpointAfter < 2 || checkpointAfter > count - 2 ||
        session.snapshots_.size() < 2 || count > session.Capacity() - session.CurrentLength() ||
        !session.embeddingOverridePositions_.empty() || session.mropePosT_.valid()) return false;
    if (allow_long) return true;
    // Match ForwardImpl's sparse-prefill predicate exactly. At the default ratio/budget,
    // 2052 is already sparse (513 complete blocks); the final dense position is 2051.
    const int ratio = cfg_.indexer_compress_ratio > 0 ? cfg_.indexer_compress_ratio : 4;
    const int blockTopK = (cfg_.indexer_budget > 0 ? cfg_.indexer_budget : 2048) / ratio;
    return (session.CurrentLength() + count) / ratio <= blockTopK;
}

bool Qwen4ExpBnb4Backend::supports_interior_checkpoint(int count, int checkpoint_after) const {
    if (!aila::env::read_flag("AILA_Q4E_INLINE_CHECKPOINT", true)) return false;
    auto* self = const_cast<Qwen4ExpBnb4Backend*>(this);
    if (!defaultSession_ && context_) {
        self->DefaultSession(*context_);
    }
    return defaultSession_ && CanCaptureInteriorCheckpoint(*defaultSession_, count, checkpoint_after);
}

Qwen4ExpBnb4Backend::Session& Qwen4ExpBnb4Backend::DefaultSession(Context& ctx) {
    if (!defaultSession_) {
        defaultSession_ = CreateSession(ctx);
    }
    return *defaultSession_;
}

void Qwen4ExpBnb4Backend::ValidateSession(const Session& session) const {
    if (session.owner_ != sessionOwner_ ||
        (slot_manager_ && session.slot_handle_.Valid() && !slot_manager_->IsValid(session.slot_handle_))) {
        throw std::invalid_argument("Qwen4ExpBnb4Backend: session belongs to another backend");
    }
}

bool Qwen4ExpBnb4Backend::PleTicketEpochMatches(
    const Session& session, const PleTicket& ticket) const noexcept {
    return ticket.valid && ticket.session_ptr == &session &&
        ticket.generation == session.generation() &&
        ticket.ticket_epoch == session.ple_ticket_epoch();
}

void Qwen4ExpBnb4Backend::SetEmbeddingOverrides(
    Session& session,
    const std::vector<int>& positions,
    const std::vector<sycl::ext::oneapi::bfloat16>& embeddings,
    int hidden_size) {
    ValidateSession(session);
    if (positions.empty() || hidden_size <= 0 ||
        embeddings.size() != positions.size() * static_cast<size_t>(hidden_size)) {
        ClearEmbeddingOverrides(session);
        return;
    }
    if (!session.embeddingOverrideValues_.empty()) {
        session.context_->synchronize();
    }
    session.embeddingOverridePositions_ = positions;
    session.embeddingOverrideValues_ = embeddings;
    session.embeddingOverrideHiddenSize_ = hidden_size;
}

void Qwen4ExpBnb4Backend::ClearEmbeddingOverrides(Session& session) {
    ValidateSession(session);
    if (!session.embeddingOverrideValues_.empty()) {
        session.context_->synchronize();
    }
    session.embeddingOverridePositions_.clear();
    session.embeddingOverrideValues_.clear();
    session.embeddingOverrideHiddenSize_ = 0;
}

void Qwen4ExpBnb4Backend::SetMropePositions(
    Context& ctx,
    Session& session,
    const std::vector<int>& pos_t,
    const std::vector<int>& pos_h,
    const std::vector<int>& pos_w,
    int text_pos_delta) {
    ValidateSession(session);
    if (pos_t.empty() || pos_h.empty() || pos_w.empty() ||
        pos_t.size() != pos_h.size() || pos_t.size() != pos_w.size()) {
        ClearMropePositions(session);
        return;
    }
    Tensor newT = Tensor::allocate(ctx, {static_cast<int64_t>(pos_t.size())}, aila::DType::s32);
    Tensor newH = Tensor::allocate(ctx, {static_cast<int64_t>(pos_h.size())}, aila::DType::s32);
    Tensor newW = Tensor::allocate(ctx, {static_cast<int64_t>(pos_w.size())}, aila::DType::s32);
    ctx.memcpy_h2d(newT.data(), pos_t.data(), pos_t.size() * sizeof(int));
    ctx.memcpy_h2d(newH.data(), pos_h.data(), pos_h.size() * sizeof(int));
    ctx.memcpy_h2d(newW.data(), pos_w.data(), pos_w.size() * sizeof(int));
    session.mropePosT_ = std::move(newT);
    session.mropePosH_ = std::move(newH);
    session.mropePosW_ = std::move(newW);
    session.mropePromptLength_ = static_cast<int>(pos_t.size());
    session.mropeTextPositionDelta_ = text_pos_delta;
}

void Qwen4ExpBnb4Backend::ClearMropePositions(Session& session) {
    ValidateSession(session);
    if (session.mropePosT_.valid() || session.mropePosH_.valid() || session.mropePosW_.valid()) {
        session.context_->synchronize();
    }
    session.mropePosT_ = Tensor();
    session.mropePosH_ = Tensor();
    session.mropePosW_ = Tensor();
    session.mropePromptLength_ = 0;
    session.mropeTextPositionDelta_ = 0;
}

void Qwen4ExpBnb4Backend::TrimVisionStateToLength(
    Session& session, int newLength, int newTextPosDelta) {
    ValidateSession(session);
    if (newLength <= 0) {
        ClearEmbeddingOverrides(session);
        ClearMropePositions(session);
        return;
    }
    if (!session.embeddingOverridePositions_.empty() ||
        session.mropePosT_.valid() || session.mropePosH_.valid() || session.mropePosW_.valid()) {
        session.context_->synchronize();
    }
    if (!session.embeddingOverridePositions_.empty() && session.embeddingOverrideHiddenSize_ > 0) {
        const size_t stride = static_cast<size_t>(session.embeddingOverrideHiddenSize_);
        std::vector<int> keptPositions;
        std::vector<sycl::ext::oneapi::bfloat16> keptValues;
        keptPositions.reserve(session.embeddingOverridePositions_.size());
        keptValues.reserve(session.embeddingOverrideValues_.size());
        for (size_t i = 0; i < session.embeddingOverridePositions_.size(); ++i) {
            if (session.embeddingOverridePositions_[i] < newLength) {
                keptPositions.push_back(session.embeddingOverridePositions_[i]);
                const auto* src = session.embeddingOverrideValues_.data() + i * stride;
                keptValues.insert(keptValues.end(), src, src + stride);
            }
        }
        session.embeddingOverridePositions_ = std::move(keptPositions);
        session.embeddingOverrideValues_ = std::move(keptValues);
        if (session.embeddingOverridePositions_.empty()) {
            session.embeddingOverrideHiddenSize_ = 0;
        }
    }
    if (session.mropePromptLength_ > newLength) {
        session.mropePromptLength_ = newLength;
    }
    session.mropeTextPositionDelta_ = newTextPosDelta;
}

void Qwen4ExpBnb4Backend::set_embedding_overrides(
    const std::vector<int>& positions,
    const std::vector<sycl::ext::oneapi::bfloat16>& embeddings,
    int hidden_size) {
    if (!defaultSession_) {
        if (!context_) return;
        DefaultSession(*context_);
    }
    SetEmbeddingOverrides(*defaultSession_, positions, embeddings, hidden_size);
}

void Qwen4ExpBnb4Backend::clear_embedding_overrides() {
    if (!defaultSession_) return;
    ClearEmbeddingOverrides(*defaultSession_);
}

void Qwen4ExpBnb4Backend::set_mrope_positions(
    Context& ctx,
    const std::vector<int>& pos_t,
    const std::vector<int>& pos_h,
    const std::vector<int>& pos_w,
    int text_pos_delta) {
    SetMropePositions(ctx, DefaultSession(ctx), pos_t, pos_h, pos_w, text_pos_delta);
}

void Qwen4ExpBnb4Backend::clear_mrope_positions() {
    if (!defaultSession_) return;
    ClearMropePositions(*defaultSession_);
}

bool Qwen4ExpBnb4Backend::ValidateAndEstimateSessionMemory(
    const ModelSpec& spec, int& maxSeqLen, size_t maxRecurrentSnapshots,
    bool useInt8Kv, int& outVocabSize,
    aila::memory::SessionMemoryReservation& outReservation,
    std::string* errorMessage) const {
    const auto& config = spec.qwen4exp_text;
    if (!is_exact_qwen4exp_text_spec(config)) {
        if (errorMessage) *errorMessage = "Unsupported Qwen4Exp dimensions";
        return false;
    }
    if (config.vocab_size <= 0 || config.max_position_embeddings <= 0) {
        if (errorMessage) *errorMessage = "Invalid Qwen4Exp vocabulary or context capacity";
        return false;
    }
    maxSeqLen = std::min(maxSeqLen, config.max_position_embeddings);
    const size_t kvElementBytes = useInt8Kv ? size_t{1} : sizeof(bf16);
    outReservation = aila::memory::qwen4exp_session_memory(
        config, maxSeqLen, maxRecurrentSnapshots, kvElementBytes);
    outVocabSize = config.vocab_size;
    return true;
}

void Qwen4ExpBnb4Backend::UpdatePostLoadSessionMemory(
    const ModelSpec& spec, int maxSeqLen, size_t maxRecurrentSnapshots,
    bool useInt8Kv, aila::memory::SessionMemoryReservation& ioReservation) const {
    const size_t kvElementBytes = useInt8Kv ? size_t{1} : sizeof(bf16);
    ioReservation = aila::memory::qwen4exp_session_memory(
        spec.qwen4exp_text, maxSeqLen, maxRecurrentSnapshots,
        kvElementBytes, ResolvedKvResidentTokens());
}

void Qwen4ExpBnb4Backend::LogSessionBoundary(
    Context& ctx, const IBackendSession& session,
    const ISpeculativeSessionState* specState,
    const char* phase, int count, int prefillRemaining,
    int sampledToken) const {
    (void)specState;
    static const bool enabled = aila::env::read_flag("AILA_Q4E_MTP_BOUNDARY_DUMP", false);
    if (!enabled) {
        return;
    }
    auto& q4eSession = const_cast<Session&>(static_cast<const Session&>(session));
    const int position = q4eSession.CurrentLength();
    const auto digest = aila::q4ediag::DigestSession(ctx, q4eSession);
    uint64_t slots = 0, routeQueries = 0, hits = 0, misses = 0;
    const auto& adaptive = adaptive_cache();
    if (adaptive.IsAllocated()) {
        slots = aila::q4ediag::DigestBytes(
            1469598103934665603ull, adaptive.HostSlotTable(),
            static_cast<size_t>(adaptive.NumLayers()) *
                static_cast<size_t>(adaptive.NumExpertsPerLayer()) * sizeof(int32_t));
        const auto& stats = adaptive.Stats();
        routeQueries = stats.route_queries;
        hits = stats.cache_hits;
        misses = stats.cache_misses;
    }
    const std::string sessionText = aila::q4ediag::DescribeSession(digest);
    AILA_LOG_INFO("[Q4E BND] phase=%s pos=%d n=%d rem=%d next=%d "
                  "slots=%s rq=%llu hits=%llu miss=%llu %s",
                  phase ? phase : "", position, count, prefillRemaining, sampledToken,
                  aila::q4ediag::Hex(slots).c_str(),
                  static_cast<unsigned long long>(routeQueries),
                  static_cast<unsigned long long>(hits),
                  static_cast<unsigned long long>(misses),
                  sessionText.c_str());
    AILA_LOG_INFO("[Q4E BNDL] phase=%s pos=%d layer=kv %s",
                  phase ? phase : "", position,
                  aila::q4ediag::DescribeLayerList(digest.kvLayers).c_str());
    AILA_LOG_INFO("[Q4E BNDL] phase=%s pos=%d layer=gdn %s",
                  phase ? phase : "", position,
                  aila::q4ediag::DescribeLayerList(digest.gdnLayers).c_str());
}

Tensor& Qwen4ExpBnb4Backend::ForwardDecodeBatchSessions(
    Context& ctx, const std::vector<IBackendSession*>& sessions,
    const int* tokenIdsDevice, const int* hostTokenIds,
    bool skipLogitsD2DIfL0Argmax) {
    std::vector<Session*> typed;
    typed.reserve(sessions.size());
    for (auto* s : sessions) {
        typed.push_back(static_cast<Session*>(s));
    }
    return ForwardDecodeBatch(ctx, typed, tokenIdsDevice, hostTokenIds, skipLogitsD2DIfL0Argmax);
}

void Qwen4ExpBnb4Backend::ConfigurePreLoadResidency(size_t maxSessions) {
    const bool twoChatCache = aila::env::read_flag("AILA_Q4E_TWO_CHAT_CACHE", false);
    SetRequestedResidentSessions(
        aila::memory::qwen4exp_default_requested_resident_sessions(maxSessions, twoChatCache));
}

void Qwen4ExpBnb4Backend::ConfigurePostLoadResidency(int maxSeqLen) {
    residency_max_resident_ = std::max<size_t>(1, ReservedResidentSessions());
    residency_idle_offload_enabled_ =
        aila::env::read_flag("AILA_Q4E_IDLE_SESSION_OFFLOAD", maxSeqLen >= 4096);
}

void Qwen4ExpBnb4Backend::RegisterSessionHook(IResidencySessionHook* hook) {
    if (!hook) return;
    residency_hooks_.push_back(hook);
    ++residency_resident_count_;
}

void Qwen4ExpBnb4Backend::UnregisterSessionHook(IResidencySessionHook* hook, bool wasSuspended) {
    auto it = std::find(residency_hooks_.begin(), residency_hooks_.end(), hook);
    if (it != residency_hooks_.end()) {
        residency_hooks_.erase(it);
    }
    if (!wasSuspended && residency_resident_count_ > 0) {
        --residency_resident_count_;
    }
}

void Qwen4ExpBnb4Backend::SuspendIdlePeersForNewSessionLocked() {
    if (!residency_idle_offload_enabled_) return;
    const size_t cap = std::max<size_t>(1, residency_max_resident_);
    while (residency_resident_count_ >= cap) {
        IResidencySessionHook* victim = nullptr;
        for (auto* candidate : residency_hooks_) {
            if (!candidate || candidate->IsGpuSuspended() || candidate->IsLeased() || candidate->ContextLength() <= 0) continue;
            if (!victim || candidate->ContextLength() > victim->ContextLength()) {
                victim = candidate;
            }
        }
        if (!victim || !victim->SuspendGpuStateLocked()) break;
        if (residency_resident_count_ > 0) {
            --residency_resident_count_;
        }
    }
}

void Qwen4ExpBnb4Backend::EnsureResidentAndEvictIdlePeersLocked(
    Context& ctx, IResidencySessionHook* active, IBackendSession& session,
    bool& ioGpuSuspended, ISpeculativeCapability* specCap,
    ISpeculativeSessionState* specState) {
    if (!residency_idle_offload_enabled_) return;
    const size_t cap = std::max<size_t>(1, residency_max_resident_);
    const size_t targetExisting = ioGpuSuspended ? (cap > 0 ? cap - 1 : 0) : cap;
    while (residency_resident_count_ > targetExisting) {
        IResidencySessionHook* victim = nullptr;
        for (auto* candidate : residency_hooks_) {
            if (!candidate || candidate == active ||
                candidate->IsGpuSuspended() || candidate->IsLeased() ||
                candidate->ContextLength() <= 0) {
                continue;
            }
            if (!victim || candidate->ContextLength() > victim->ContextLength()) {
                victim = candidate;
            }
        }
        if (!victim || !victim->SuspendGpuStateLocked()) break;
        if (residency_resident_count_ > 0) {
            --residency_resident_count_;
        }
    }
    if (ioGpuSuspended) {
        ResumeSession(ctx, static_cast<Session&>(session));
        if (specCap && specState) {
            specCap->ResumeState(ctx, *specState);
        }
        ioGpuSuspended = false;
        ++residency_resident_count_;
    }
}

bool Qwen4ExpBnb4Backend::LoadVisionEncoder(
    Context& ctx, ModelWeights& weights, const ModelSpec& spec,
    const std::string& modelDir, const char* logPrefix,
    bool requireImageTokenId) {
    ReleaseVisionEncoder();
    const char* prefix = (logPrefix && logPrefix[0] != '\0') ? logPrefix : "[Vision]";
    const bool skip = aila::config::ResolveSkipVision("AILA_Q4E_SKIP_VISION");
    if (skip) {
        AILA_LOG_INFO("%s Qwen4Exp vision encoder skipped via AILA_Q4E_SKIP_VISION=1", prefix);
        return false;
    }
    if (!spec.vision.enabled) {
        return false;
    }
    auto encoder = std::make_unique<aila::vision::Qwen35VisionEncoder>();
    std::string vision_error;
    try {
        const bool loaded = encoder->load(ctx, weights, spec, modelDir, &vision_error);
        const bool ready = loaded &&
            (!requireImageTokenId || (encoder->ready() && spec.vision.image_token_id >= 0));
        if (ready) {
            vision_encoder_ = std::move(encoder);
            vision_image_token_id_ = spec.vision.image_token_id;
            if (requireImageTokenId) {
                AILA_LOG_INFO("%s Qwen4Exp vision encoder ready (out_hidden=%d image_token_id=%d)",
                              prefix, vision_encoder_->out_hidden_size(), vision_image_token_id_);
            } else {
                AILA_LOG_INFO("%s Qwen4Exp vision encoder loaded (out_hidden=%d)",
                              prefix, vision_encoder_->out_hidden_size());
            }
            return true;
        }
        AILA_LOG_WARN("%s Qwen4Exp vision encoder unavailable, falling back to text-only: %s",
                      prefix, vision_error.empty() ? "invalid vision config" : vision_error.c_str());
        encoder.reset();
        ctx.synchronize();
        weights.erase_with_prefix("model.visual.");
        weights.erase_with_prefix("visual.");
    } catch (const sycl::exception&) {
        throw;
    } catch (const aurex::AurexException&) {
        throw;
    } catch (const std::exception& ex) {
        AILA_LOG_WARN("%s Qwen4Exp vision encoder load failed, falling back to text-only: %s",
                      prefix, ex.what());
        encoder.reset();
        ctx.synchronize();
        weights.erase_with_prefix("model.visual.");
        weights.erase_with_prefix("visual.");
    }
    return false;
}

bool Qwen4ExpBnb4Backend::IncludeVisualInLazyWeights(const ModelSpec& spec) const noexcept {
    return spec.vision.enabled && !aila::config::ResolveSkipVision("AILA_Q4E_SKIP_VISION");
}

size_t Qwen4ExpBnb4Backend::ReleaseUnusedWeightShards(ModelWeights& weights, bool hasMtp) const {
    std::vector<std::string> keep_prefixes;
    const std::string& w_prefix = WeightPrefix();
    if (!HasResidentPleShards()) {
        keep_prefixes.emplace_back(
            w_prefix + "layers.1.ple.ple_embedding.ngram_embedding.");
    }
    if (hasMtp) {
        keep_prefixes.emplace_back("mtp.layers.0.mlp.experts.");
    }
    if (!HasResidentEmbedding()) {
        keep_prefixes.emplace_back(w_prefix + "embed_tokens.");
    }
    const size_t released_shards = weights.release_unused_shards(keep_prefixes);
    if (released_shards > 0) {
        AILA_LOG_INFO("[Qwen4Exp] Released %zu unused safetensors shard mapping(s)",
                      released_shards);
    }
    return released_shards;
}

// ============================================================================
// IStateSnapshotCapability (Qwen4Exp Single-GPU + Multi-GPU PP Logical Layers)
// ============================================================================
namespace {

struct Q4eSnapMainHeader {
    uint32_t num_layers;
    uint32_t current_length;
    uint32_t kv_is_int8;
    uint32_t linear_value_heads;
    uint32_t linear_conv_channels;
    uint32_t full_kv_heads;
    uint32_t full_head_dim;
    uint32_t reserved;
};

struct Q4eSnapLayerHeader {
    uint32_t layer_index;
    uint32_t kind; // 0 = linear, 1 = full
    int32_t linear_conv_head;
    int32_t num_compressed_blocks;
    uint64_t state_elems; // linear_state floats OR indexer_k bf16 elements (rows * 128)
    uint64_t conv_elems;  // linear_conv floats OR compressed_k bf16 elements (blocks * 128)
    uint32_t indexer_k_tail_only;
    uint32_t kv_is_int8;
};

struct Q4eSnapPleHeader {
    int32_t prev_tokens[2];
    int32_t conv_head;
    int32_t has_conv_state;
    uint64_t conv_floats;
};

struct Q4eSnapCheckpointHeader {
    int32_t length;
    int32_t num_layers;
    int32_t ple_conv_floats;
    int32_t flags;
};

struct Q4eSnapCheckpointLayerHeader {
    uint32_t layer_index;
    uint32_t kind; // 0 = linear, 1 = full
    int32_t linear_conv_head;
    int32_t num_compressed_blocks;
    uint64_t state_elems; // linear_state floats OR indexer_k_tail bf16 elements
    uint64_t conv_elems;  // linear_conv floats
};

} // namespace

StateSnapshotDescriptor Qwen4ExpBnb4Backend::DescribeStateSnapshot(
    const IBackendSession& baseSession) const {
    const auto& session = static_cast<const Session&>(baseSession);
    ValidateSession(session);
    StateSnapshotDescriptor desc;
    desc.supported = SupportsStateSnapshot() && !session.HasVisionOrMrope();
    desc.supportsVisionMrope = false;
    desc.supportsPipelineParallel = true;
    desc.truncationMode = aila::state::StateTruncationMode::Checkpoints;
    desc.modelFamilyId = static_cast<uint32_t>(ModelFamily::Qwen4Exp);
    desc.familyCodecVersion = 1;
    desc.kvDtype = session.kv_host_int8_
        ? aila::state::StateKvDtype::Int8Sym
        : aila::state::StateKvDtype::Bf16;
    desc.numLayers = static_cast<uint32_t>(layers_.size());
    if (!desc.supported) return desc;

    const int valid_toks = std::clamp(session.currentLength_, 0, session.capacity_);
    const size_t kvElemBytes = session.kv_host_int8_ ? 1u : sizeof(sycl::ext::oneapi::bfloat16);
    const size_t rowBytes = 256u * kvElemBytes;

    // Collect valid checkpoint lengths strictly less than valid_toks present across all PP stages.
    auto peerHasCheckpoint = [&](int targetLen) -> bool {
        for (size_t p = 0; p < pp_peers_.size() && p < session.peer_sessions_.size(); ++p) {
            if (!session.peer_sessions_[p]) return false;
            bool found = false;
            for (const auto& ps : session.peer_sessions_[p]->snapshots_) {
                if (ps.length == targetLen) {
                    found = true;
                    break;
                }
            }
            if (!found) return false;
        }
        return true;
    };
    for (const auto& snap : session.snapshots_) {
        if (snap.length > 0 && snap.length < valid_toks && peerHasCheckpoint(snap.length)) {
            desc.checkpointLengths.push_back(static_cast<uint32_t>(snap.length));
        }
    }
    std::sort(desc.checkpointLengths.begin(), desc.checkpointLengths.end());
    desc.checkpointLengths.erase(
        std::unique(desc.checkpointLengths.begin(), desc.checkpointLengths.end()),
        desc.checkpointLengths.end());

    auto findOwnerConst = [&](int layerIdx) -> std::pair<const Qwen4ExpBnb4Backend*, const Session*> {
        if (owns_layer(layerIdx)) return {this, &session};
        for (size_t p = 0; p < pp_peers_.size() && p < session.peer_sessions_.size(); ++p) {
            if (pp_peers_[p].backend && session.peer_sessions_[p] &&
                pp_peers_[p].backend->owns_layer(layerIdx)) {
                return {pp_peers_[p].backend.get(), session.peer_sessions_[p].get()};
            }
        }
        return {this, &session};
    };

    size_t total = sizeof(Q4eSnapMainHeader) + sizeof(Q4eSnapPleHeader) +
                   static_cast<size_t>(Qwen4ExpPleState::CONV_STATE_LEN) * static_cast<size_t>(Qwen4ExpPleState::CONV_CHANNELS) * sizeof(float) + 256u;
    for (size_t i = 0; i < layers_.size(); ++i) {
        auto [ownerB, ownerS] = findOwnerConst(static_cast<int>(i));
        (void)ownerB;
        const auto& cache = ownerS->layerCaches_[i];
        total = aila::state::CheckedAddSize(total, sizeof(Q4eSnapLayerHeader));
        if (layers_[i].is_linear) {
            total = aila::state::CheckedAddSize(total, cache.host_linear_state.size() * sizeof(float));
            total = aila::state::CheckedAddSize(total, cache.host_linear_conv_state.size() * sizeof(float));
        } else {
            const int compBlocks = std::max(0, cache.num_compressed_blocks);
            total = aila::state::CheckedAddSize(
                total, static_cast<size_t>(compBlocks) * 128u * sizeof(sycl::ext::oneapi::bfloat16));
            const int idxRows = cache.indexer_k_tail_only ? (valid_toks % 4) : valid_toks;
            total = aila::state::CheckedAddSize(
                total, static_cast<size_t>(idxRows) * 128u * sizeof(sycl::ext::oneapi::bfloat16));
            total = aila::state::CheckedAddSize(total, size_t(4) * static_cast<size_t>(valid_toks) * rowBytes);
            if (session.kv_host_int8_) {
                total = aila::state::CheckedAddSize(total, size_t(4) * static_cast<size_t>(valid_toks) * sizeof(float));
            }
        }
    }
    for (uint32_t ckLen : desc.checkpointLengths) {
        total = aila::state::CheckedAddSize(total, sizeof(Q4eSnapCheckpointHeader) + sizeof(Q4eSnapPleHeader));
        for (const auto& snap : session.snapshots_) {
            if (snap.length == static_cast<int>(ckLen)) {
                total = aila::state::CheckedAddSize(
                    total, snap.ple_snapshot.conv_state.size() * sizeof(float));
                break;
            }
        }
        for (size_t i = 0; i < layers_.size(); ++i) {
            auto [ownerB, ownerS] = findOwnerConst(static_cast<int>(i));
            (void)ownerB;
            total = aila::state::CheckedAddSize(total, sizeof(Q4eSnapCheckpointLayerHeader));
            for (const auto& snap : ownerS->snapshots_) {
                if (snap.length == static_cast<int>(ckLen) && i < snap.layers.size()) {
                    if (layers_[i].is_linear) {
                        total = aila::state::CheckedAddSize(
                            total, snap.layers[i].linear_state_host.size() * sizeof(float));
                        total = aila::state::CheckedAddSize(
                            total, snap.layers[i].linear_conv_state_host.size() * sizeof(float));
                    } else {
                        total = aila::state::CheckedAddSize(
                            total, snap.layers[i].indexer_k_tail.size() * sizeof(sycl::ext::oneapi::bfloat16));
                    }
                    break;
                }
            }
        }
    }
    desc.estimatedPayloadBytes = total;
    return desc;
}

void Qwen4ExpBnb4Backend::ExportModelSections(
    Context& ctx, IBackendSession& baseSession,
    aila::state::StateEnvelopeBuilder& builder) {
    auto& session = static_cast<Session&>(baseSession);
    ValidateSession(session);
    if (!SupportsStateSnapshot()) {
        throw std::runtime_error("Qwen4Exp state snapshot must be invoked on single-GPU or PP head stage");
    }
    if (session.HasVisionOrMrope()) {
        throw std::runtime_error("Qwen4Exp state snapshot does not yet support vision/MRoPE sessions");
    }

    // Resume any suspended GPU state and synchronize head + all PP peer stages.
    if (session.gpu_suspended_) ResumeSession(ctx, session);
    ctx.synchronize();
    SynchronizeGdnDeviceHeadsToHost(ctx, session);
    for (size_t p = 0; p < pp_peers_.size() && p < session.peer_sessions_.size(); ++p) {
        auto& peer = pp_peers_[p];
        auto& peerSess = *session.peer_sessions_[p];
        if (peerSess.gpu_suspended_) peer.backend->ResumeSession(*peer.ctx, peerSess);
        peer.ctx->synchronize();
        peer.backend->SynchronizeGdnDeviceHeadsToHost(*peer.ctx, peerSess);
    }

    struct LayerOwner {
        Context* ctx = nullptr;
        Qwen4ExpBnb4Backend* backend = nullptr;
        Session* session = nullptr;
    };
    auto findOwner = [&](int layerIdx) -> LayerOwner {
        if (owns_layer(layerIdx)) return {&ctx, this, &session};
        for (size_t p = 0; p < pp_peers_.size() && p < session.peer_sessions_.size(); ++p) {
            if (pp_peers_[p].backend && session.peer_sessions_[p] &&
                pp_peers_[p].backend->owns_layer(layerIdx)) {
                return {pp_peers_[p].ctx.get(), pp_peers_[p].backend.get(), session.peer_sessions_[p].get()};
            }
        }
        throw std::runtime_error("Qwen4Exp PP snapshot: no stage owns layer " + std::to_string(layerIdx));
    };

    const int valid_toks = std::clamp(session.currentLength_, 0, session.capacity_);
    const size_t kvElemBytes = session.kv_host_int8_ ? 1u : sizeof(sycl::ext::oneapi::bfloat16);
    const size_t rowBytes = 256u * kvElemBytes;

    // 1. MainLayerState section (logical layer order 0..num_layers-1, PP-topology-independent).
    builder.BeginSection(aila::state::StateSectionKind::MainLayerState);
    Q4eSnapMainHeader mhdr{};
    mhdr.num_layers = static_cast<uint32_t>(layers_.size());
    mhdr.current_length = static_cast<uint32_t>(valid_toks);
    mhdr.kv_is_int8 = session.kv_host_int8_ ? 1u : 0u;
    mhdr.linear_value_heads = static_cast<uint32_t>(session.linear_value_heads_);
    mhdr.linear_conv_channels = static_cast<uint32_t>(session.linear_conv_channels_);
    mhdr.full_kv_heads = 2;
    mhdr.full_head_dim = 256;
    builder.WriteSectionPod(mhdr);

    std::vector<uint8_t> scratchBuf;
    for (size_t i = 0; i < layers_.size(); ++i) {
        auto owner = findOwner(static_cast<int>(i));
        auto& cache = owner.session->layerCaches_[i];
        Q4eSnapLayerHeader lhdr{};
        lhdr.layer_index = static_cast<uint32_t>(i);
        if (layers_[i].is_linear) {
            lhdr.kind = 0;
            lhdr.linear_conv_head = cache.linear_conv_head;
            lhdr.state_elems = static_cast<uint64_t>(cache.host_linear_state.size());
            lhdr.conv_elems = static_cast<uint64_t>(cache.host_linear_conv_state.size());
            if (cache.device_state_dirty) {
                if (!cache.host_linear_state.empty() && cache.linear_state.valid()) {
                    owner.ctx->memcpy_d2h(cache.host_linear_state.data(),
                                          cache.linear_state.data(),
                                          cache.host_linear_state.size() * sizeof(float));
                }
                if (!cache.host_linear_conv_state.empty() && cache.linear_conv_state.valid()) {
                    owner.ctx->memcpy_d2h(cache.host_linear_conv_state.data(),
                                          cache.linear_conv_state.data(),
                                          cache.host_linear_conv_state.size() * sizeof(float));
                }
                cache.device_state_dirty = false;
            }
            builder.WriteSectionPod(lhdr);
            if (lhdr.state_elems > 0) {
                builder.WriteSectionBytes(cache.host_linear_state.data(),
                                          static_cast<size_t>(lhdr.state_elems) * sizeof(float));
            }
            if (lhdr.conv_elems > 0) {
                builder.WriteSectionBytes(cache.host_linear_conv_state.data(),
                                          static_cast<size_t>(lhdr.conv_elems) * sizeof(float));
            }
        } else {
            lhdr.kind = 1;
            const int compBlocks = std::max(0, cache.num_compressed_blocks);
            const int idxRows = cache.indexer_k_tail_only ? (valid_toks % 4) : valid_toks;
            lhdr.num_compressed_blocks = compBlocks;
            lhdr.conv_elems = static_cast<uint64_t>(compBlocks) * 128u;
            lhdr.state_elems = static_cast<uint64_t>(idxRows) * 128u;
            lhdr.indexer_k_tail_only = cache.indexer_k_tail_only ? 1u : 0u;
            lhdr.kv_is_int8 = session.kv_host_int8_ ? 1u : 0u;
            builder.WriteSectionPod(lhdr);

            // Compressed indexer K
            if (compBlocks > 0) {
                const size_t bytes = static_cast<size_t>(compBlocks) * 128u * sizeof(sycl::ext::oneapi::bfloat16);
                scratchBuf.resize(bytes);
                owner.ctx->memcpy_d2h(scratchBuf.data(), cache.indexer_compressed_k.data(), bytes);
                builder.WriteSectionBytes(scratchBuf.data(), bytes);
            }
            // Indexer K (full or tail)
            if (idxRows > 0) {
                const size_t bytes = static_cast<size_t>(idxRows) * 128u * sizeof(sycl::ext::oneapi::bfloat16);
                scratchBuf.resize(bytes);
                owner.ctx->memcpy_d2h(scratchBuf.data(), cache.indexer_k.data(), bytes);
                builder.WriteSectionBytes(scratchBuf.data(), bytes);
            }
            // K and V: [2, valid_toks, 256] (+ scales if int8)
            if (valid_toks > 0) {
                const size_t headValidBytes = static_cast<size_t>(valid_toks) * rowBytes;
                const size_t kvTotalBytes = size_t(2) * headValidBytes;
                std::vector<uint8_t> kBuf(kvTotalBytes);
                std::vector<uint8_t> vBuf(kvTotalBytes);
                std::vector<float> ksBuf;
                std::vector<float> vsBuf;
                if (session.kv_host_int8_) {
                    ksBuf.resize(size_t(2) * static_cast<size_t>(valid_toks));
                    vsBuf.resize(size_t(2) * static_cast<size_t>(valid_toks));
                }
                if (cache.kv_stream_enabled) {
                    int copied = 0;
                    for (size_t s = 0; s < cache.host_k_segs.size() && copied < valid_toks; ++s) {
                        const int segRows = static_cast<int>(cache.host_k_segs[s].shape()[1]);
                        const int take = std::min(segRows, valid_toks - copied);
                        const size_t copyBytes = static_cast<size_t>(take) * rowBytes;
                        const size_t segHeadStride = static_cast<size_t>(segRows) * rowBytes;
                        const auto* kBase = static_cast<const uint8_t*>(cache.host_k_segs[s].data());
                        const auto* vBase = static_cast<const uint8_t*>(cache.host_v_segs[s].data());
                        for (int h = 0; h < 2; ++h) {
                            std::memcpy(kBuf.data() + size_t(h) * headValidBytes + size_t(copied) * rowBytes,
                                        kBase + size_t(h) * segHeadStride, copyBytes);
                            std::memcpy(vBuf.data() + size_t(h) * headValidBytes + size_t(copied) * rowBytes,
                                        vBase + size_t(h) * segHeadStride, copyBytes);
                        }
                        if (session.kv_host_int8_) {
                            const auto* ksBase = cache.host_k_scale_segs[s].data_as<float>();
                            const auto* vsBase = cache.host_v_scale_segs[s].data_as<float>();
                            for (int h = 0; h < 2; ++h) {
                                std::memcpy(ksBuf.data() + size_t(h) * size_t(valid_toks) + size_t(copied),
                                            ksBase + size_t(h) * size_t(segRows),
                                            static_cast<size_t>(take) * sizeof(float));
                                std::memcpy(vsBuf.data() + size_t(h) * size_t(valid_toks) + size_t(copied),
                                            vsBase + size_t(h) * size_t(segRows),
                                            static_cast<size_t>(take) * sizeof(float));
                            }
                        }
                        copied += take;
                    }
                    if (copied != valid_toks) {
                        throw std::runtime_error("Qwen4Exp snapshot export: host KV segments shorter than valid_toks");
                    }
                } else {
                    const size_t headStrideBytes = static_cast<size_t>(owner.session->capacity_) * rowBytes;
                    const auto* kBase = static_cast<const uint8_t*>(cache.k.data());
                    const auto* vBase = static_cast<const uint8_t*>(cache.v.data());
                    for (int h = 0; h < 2; ++h) {
                        owner.ctx->memcpy_d2h(kBuf.data() + size_t(h) * headValidBytes,
                                              kBase + size_t(h) * headStrideBytes, headValidBytes);
                        owner.ctx->memcpy_d2h(vBuf.data() + size_t(h) * headValidBytes,
                                              vBase + size_t(h) * headStrideBytes, headValidBytes);
                    }
                    if (session.kv_host_int8_) {
                        const auto* ksBase = cache.k_scale.data_as<float>();
                        const auto* vsBase = cache.v_scale.data_as<float>();
                        for (int h = 0; h < 2; ++h) {
                            owner.ctx->memcpy_d2h(ksBuf.data() + size_t(h) * size_t(valid_toks),
                                                  ksBase + size_t(h) * size_t(owner.session->capacity_),
                                                  static_cast<size_t>(valid_toks) * sizeof(float));
                            owner.ctx->memcpy_d2h(vsBuf.data() + size_t(h) * size_t(valid_toks),
                                                  vsBase + size_t(h) * size_t(owner.session->capacity_),
                                                  static_cast<size_t>(valid_toks) * sizeof(float));
                        }
                    }
                }
                builder.WriteSectionBytes(kBuf.data(), kBuf.size());
                builder.WriteSectionBytes(vBuf.data(), vBuf.size());
                if (session.kv_host_int8_) {
                    builder.WriteSectionBytes(ksBuf.data(), ksBuf.size() * sizeof(float));
                    builder.WriteSectionBytes(vsBuf.data(), vsBuf.size() * sizeof(float));
                }
            }
        }
    }

    // PLE state (always owned by head stage 0)
    Qwen4ExpPleSnapshot pleSnap;
    ple_.capture_snapshot(ctx, session.ple_state_, pleSnap);
    Q4eSnapPleHeader phdr{};
    phdr.prev_tokens[0] = pleSnap.prev_tokens[0];
    phdr.prev_tokens[1] = pleSnap.prev_tokens[1];
    phdr.conv_head = pleSnap.conv_head;
    phdr.has_conv_state = pleSnap.conv_state.empty() ? 0 : 1;
    phdr.conv_floats = static_cast<uint64_t>(pleSnap.conv_state.size());
    builder.WriteSectionPod(phdr);
    if (!pleSnap.conv_state.empty()) {
        builder.WriteSectionBytes(pleSnap.conv_state.data(),
                                  pleSnap.conv_state.size() * sizeof(float));
    }
    builder.EndSection();

    // 2. RecurrentCheckpoints section (for checkpoint-aware partial prefix restore)
    const auto& ckLens = builder.Checkpoints();
    if (!ckLens.empty()) {
        builder.BeginSection(aila::state::StateSectionKind::RecurrentCheckpoints);
        const uint32_t ckCount = static_cast<uint32_t>(ckLens.size());
        builder.WriteSectionPod(ckCount);
        for (uint32_t ckLen : ckLens) {
            const StateSnapshot* headSnap = nullptr;
            for (const auto& s : session.snapshots_) {
                if (s.length == static_cast<int>(ckLen)) {
                    headSnap = &s;
                    break;
                }
            }
            if (!headSnap) {
                throw std::runtime_error("Qwen4Exp snapshot export: missing head checkpoint length");
            }
            Q4eSnapCheckpointHeader chdr{};
            chdr.length = static_cast<int32_t>(ckLen);
            chdr.num_layers = static_cast<int32_t>(layers_.size());
            chdr.ple_conv_floats = static_cast<int32_t>(headSnap->ple_snapshot.conv_state.size());
            chdr.flags = 0;
            builder.WriteSectionPod(chdr);
            for (size_t i = 0; i < layers_.size(); ++i) {
                auto owner = findOwner(static_cast<int>(i));
                const StateSnapshot* ownerSnap = nullptr;
                for (const auto& s : owner.session->snapshots_) {
                    if (s.length == static_cast<int>(ckLen)) {
                        ownerSnap = &s;
                        break;
                    }
                }
                if (!ownerSnap || i >= ownerSnap->layers.size()) {
                    throw std::runtime_error("Qwen4Exp snapshot export: missing PP stage checkpoint layer");
                }
                const auto& ls = ownerSnap->layers[i];
                Q4eSnapCheckpointLayerHeader clh{};
                clh.layer_index = static_cast<uint32_t>(i);
                if (layers_[i].is_linear) {
                    clh.kind = 0;
                    clh.linear_conv_head = ls.linear_conv_head;
                    clh.state_elems = static_cast<uint64_t>(ls.linear_state_host.size());
                    clh.conv_elems = static_cast<uint64_t>(ls.linear_conv_state_host.size());
                    builder.WriteSectionPod(clh);
                    if (clh.state_elems > 0) {
                        builder.WriteSectionBytes(ls.linear_state_host.data(),
                                                  static_cast<size_t>(clh.state_elems) * sizeof(float));
                    }
                    if (clh.conv_elems > 0) {
                        builder.WriteSectionBytes(ls.linear_conv_state_host.data(),
                                                  static_cast<size_t>(clh.conv_elems) * sizeof(float));
                    }
                } else {
                    clh.kind = 1;
                    clh.num_compressed_blocks = ls.num_compressed_blocks;
                    clh.state_elems = static_cast<uint64_t>(ls.indexer_k_tail.size());
                    builder.WriteSectionPod(clh);
                    if (clh.state_elems > 0) {
                        builder.WriteSectionBytes(
                            ls.indexer_k_tail.data(),
                            static_cast<size_t>(clh.state_elems) * sizeof(sycl::ext::oneapi::bfloat16));
                    }
                }
            }
            Q4eSnapPleHeader cph{};
            cph.prev_tokens[0] = headSnap->ple_snapshot.prev_tokens[0];
            cph.prev_tokens[1] = headSnap->ple_snapshot.prev_tokens[1];
            cph.conv_head = headSnap->ple_snapshot.conv_head;
            cph.has_conv_state = headSnap->ple_snapshot.conv_state.empty() ? 0 : 1;
            cph.conv_floats = static_cast<uint64_t>(headSnap->ple_snapshot.conv_state.size());
            builder.WriteSectionPod(cph);
            if (!headSnap->ple_snapshot.conv_state.empty()) {
                builder.WriteSectionBytes(headSnap->ple_snapshot.conv_state.data(),
                                          headSnap->ple_snapshot.conv_state.size() * sizeof(float));
            }
        }
        builder.EndSection();
    }
}

int Qwen4ExpBnb4Backend::ImportModelSections(
    Context& ctx, IBackendSession& baseSession,
    const aila::state::StateEnvelopeReader& reader) {
    auto& session = static_cast<Session&>(baseSession);
    ValidateSession(session);
    if (!SupportsStateSnapshot()) {
        throw std::invalid_argument("Qwen4Exp state snapshot import requires single-GPU or PP head stage");
    }
    const auto* mainSec = reader.FindSection(aila::state::StateSectionKind::MainLayerState);
    if (!mainSec || mainSec->storedBytes < sizeof(Q4eSnapMainHeader)) {
        throw std::invalid_argument("Qwen4Exp snapshot missing MainLayerState section");
    }

    if (session.gpu_suspended_) ResumeSession(ctx, session);
    ctx.synchronize();
    for (size_t p = 0; p < pp_peers_.size() && p < session.peer_sessions_.size(); ++p) {
        auto& peer = pp_peers_[p];
        auto& peerSess = *session.peer_sessions_[p];
        if (peerSess.gpu_suspended_) peer.backend->ResumeSession(*peer.ctx, peerSess);
        peer.ctx->synchronize();
    }

    struct LayerOwner {
        Context* ctx = nullptr;
        Qwen4ExpBnb4Backend* backend = nullptr;
        Session* session = nullptr;
    };
    auto findOwner = [&](int layerIdx) -> LayerOwner {
        if (owns_layer(layerIdx)) return {&ctx, this, &session};
        for (size_t p = 0; p < pp_peers_.size() && p < session.peer_sessions_.size(); ++p) {
            if (pp_peers_[p].backend && session.peer_sessions_[p] &&
                pp_peers_[p].backend->owns_layer(layerIdx)) {
                return {pp_peers_[p].ctx.get(), pp_peers_[p].backend.get(), session.peer_sessions_[p].get()};
            }
        }
        throw std::runtime_error("Qwen4Exp PP snapshot import: no stage owns layer " + std::to_string(layerIdx));
    };

    size_t off = 0;
    auto readPod = [&](const aila::state::StateSectionDesc& sec, auto& pod) {
        reader.ReadSectionSlice(sec, off, &pod, sizeof(pod));
        off += sizeof(pod);
    };

    Q4eSnapMainHeader mhdr{};
    readPod(*mainSec, mhdr);
    if (mhdr.num_layers != static_cast<uint32_t>(layers_.size()) ||
        mhdr.current_length > static_cast<uint32_t>(session.capacity_) ||
        mhdr.kv_is_int8 != (session.kv_host_int8_ ? 1u : 0u) ||
        mhdr.linear_value_heads != static_cast<uint32_t>(session.linear_value_heads_) ||
        mhdr.linear_conv_channels != static_cast<uint32_t>(session.linear_conv_channels_) ||
        mhdr.full_kv_heads != 2 || mhdr.full_head_dim != 256) {
        throw std::invalid_argument("Qwen4Exp snapshot header geometry or KV dtype mismatch");
    }
    const int valid_toks = static_cast<int>(mhdr.current_length);
    const size_t kvElemBytes = session.kv_host_int8_ ? 1u : sizeof(sycl::ext::oneapi::bfloat16);
    const size_t rowBytes = 256u * kvElemBytes;

    // Clear transient decode/L0 plans, M-RoPE/vision overrides, and PLE prefetch tickets
    // on head + all PP peers before overwriting session state.
    auto clearTransientStageState = [](Qwen4ExpBnb4Backend& sBackend, Session& sSess) {
        for (auto& ways : sSess.l0_decode_plans_) {
            for (auto& p : ways) p.reset();
        }
        sBackend.InvalidateBatchL0PlansForSession(sSess.session_instance_id_);
        sSess.embeddingOverridePositions_.clear();
        sSess.embeddingOverrideValues_.clear();
        sSess.embeddingOverrideHiddenSize_ = 0;
        sSess.mropePosT_ = Tensor();
        sSess.mropePosH_ = Tensor();
        sSess.mropePosW_ = Tensor();
        sSess.mropePromptLength_ = 0;
        sSess.mropeTextPositionDelta_ = 0;
        sBackend.ple_ticket_.valid = false;
        sBackend.ple_next_ticket_.valid = false;
    };
    clearTransientStageState(*this, session);
    for (size_t p = 0; p < pp_peers_.size() && p < session.peer_sessions_.size(); ++p) {
        if (pp_peers_[p].backend && session.peer_sessions_[p]) {
            clearTransientStageState(*pp_peers_[p].backend, *session.peer_sessions_[p]);
        }
    }

    // Ensure KV host segments have capacity on head + peers if kv_stream_enabled.
    session.EnsureKvHostCapacity(ctx, valid_toks);
    for (size_t p = 0; p < pp_peers_.size() && p < session.peer_sessions_.size(); ++p) {
        session.peer_sessions_[p]->EnsureKvHostCapacity(*pp_peers_[p].ctx, valid_toks);
    }

    // Track indexer K tails for snapshot[0].
    std::vector<std::vector<sycl::ext::oneapi::bfloat16>> importedTails(layers_.size());
    std::vector<uint8_t> scratchBuf;
    for (size_t i = 0; i < layers_.size(); ++i) {
        auto owner = findOwner(static_cast<int>(i));
        auto& cache = owner.session->layerCaches_[i];
        Q4eSnapLayerHeader lhdr{};
        readPod(*mainSec, lhdr);
        if (lhdr.layer_index != static_cast<uint32_t>(i)) {
            throw std::invalid_argument("Qwen4Exp snapshot layer index out of order");
        }
        if (layers_[i].is_linear) {
            if (lhdr.kind != 0 ||
                lhdr.state_elems != cache.host_linear_state.size() ||
                lhdr.conv_elems != cache.host_linear_conv_state.size()) {
                throw std::invalid_argument("Qwen4Exp snapshot linear layer geometry mismatch");
            }
            if (lhdr.state_elems > 0) {
                const size_t bytes = static_cast<size_t>(lhdr.state_elems) * sizeof(float);
                reader.ReadSectionSlice(*mainSec, off, cache.host_linear_state.data(), bytes);
                off = aila::state::CheckedAddSize(off, bytes);
                owner.ctx->memcpy_h2d(cache.linear_state.data(), cache.host_linear_state.data(), bytes);
            }
            if (lhdr.conv_elems > 0) {
                const size_t bytes = static_cast<size_t>(lhdr.conv_elems) * sizeof(float);
                reader.ReadSectionSlice(*mainSec, off, cache.host_linear_conv_state.data(), bytes);
                off = aila::state::CheckedAddSize(off, bytes);
                owner.ctx->memcpy_h2d(cache.linear_conv_state.data(), cache.host_linear_conv_state.data(), bytes);
            }
            cache.linear_conv_head = lhdr.linear_conv_head;
            cache.device_state_dirty = false;
        } else {
            if (lhdr.kind != 1 || lhdr.kv_is_int8 != (session.kv_host_int8_ ? 1u : 0u)) {
                throw std::invalid_argument("Qwen4Exp snapshot full layer header mismatch");
            }
            const int compBlocks = lhdr.num_compressed_blocks;
            const int maxBlocks = std::max(1, owner.session->capacity_ / 4);
            const int expectedIdxRows = lhdr.indexer_k_tail_only ? (valid_toks % 4) : valid_toks;
            if (compBlocks < 0 || compBlocks > valid_toks / 4 || compBlocks > maxBlocks ||
                lhdr.conv_elems != static_cast<uint64_t>(compBlocks) * 128u ||
                lhdr.state_elems != static_cast<uint64_t>(expectedIdxRows) * 128u) {
                throw std::invalid_argument("Qwen4Exp snapshot full layer indexer geometry mismatch");
            }
            cache.num_compressed_blocks = compBlocks;
            if (compBlocks > 0) {
                const size_t bytes = static_cast<size_t>(compBlocks) * 128u * sizeof(sycl::ext::oneapi::bfloat16);
                if (off > mainSec->storedBytes || bytes > mainSec->storedBytes - off) {
                    throw std::invalid_argument("Qwen4Exp snapshot compressed_k slice out of bounds");
                }
                scratchBuf.resize(bytes);
                reader.ReadSectionSlice(*mainSec, off, scratchBuf.data(), bytes);
                off = aila::state::CheckedAddSize(off, bytes);
                owner.ctx->memcpy_h2d(cache.indexer_compressed_k.data(), scratchBuf.data(), bytes);
            }
            if (expectedIdxRows > 0) {
                const size_t bytes = static_cast<size_t>(expectedIdxRows) * 128u * sizeof(sycl::ext::oneapi::bfloat16);
                if (off > mainSec->storedBytes || bytes > mainSec->storedBytes - off) {
                    throw std::invalid_argument("Qwen4Exp snapshot indexer_k slice out of bounds");
                }
                scratchBuf.resize(bytes);
                reader.ReadSectionSlice(*mainSec, off, scratchBuf.data(), bytes);
                off = aila::state::CheckedAddSize(off, bytes);
                if (cache.indexer_k_tail_only) {
                    const int tailRows = valid_toks % 4;
                    const size_t tailBytes = static_cast<size_t>(tailRows) * 128u * sizeof(sycl::ext::oneapi::bfloat16);
                    const size_t srcTailOff = bytes - tailBytes;
                    if (tailBytes > 0) {
                        owner.ctx->memcpy_h2d(cache.indexer_k.data(), scratchBuf.data() + srcTailOff, tailBytes);
                        importedTails[i].resize(static_cast<size_t>(tailRows) * 128u);
                        std::memcpy(importedTails[i].data(), scratchBuf.data() + srcTailOff, tailBytes);
                    }
                } else {
                    if (lhdr.indexer_k_tail_only) {
                        throw std::invalid_argument(
                            "Qwen4Exp snapshot tail-only indexer_k cannot be imported into full indexer_k session");
                    }
                    owner.ctx->memcpy_h2d(cache.indexer_k.data(), scratchBuf.data(), bytes);
                    const int tailRows = valid_toks % 4;
                    if (tailRows > 0) {
                        const size_t tailBytes = static_cast<size_t>(tailRows) * 128u * sizeof(sycl::ext::oneapi::bfloat16);
                        const size_t srcTailOff = bytes - tailBytes;
                        importedTails[i].resize(static_cast<size_t>(tailRows) * 128u);
                        std::memcpy(importedTails[i].data(), scratchBuf.data() + srcTailOff, tailBytes);
                    }
                }
            }
            if (valid_toks > 0) {
                const size_t headValidBytes = static_cast<size_t>(valid_toks) * rowBytes;
                const size_t kvTotalBytes = size_t(2) * headValidBytes;
                std::vector<uint8_t> kBuf(kvTotalBytes);
                std::vector<uint8_t> vBuf(kvTotalBytes);
                reader.ReadSectionSlice(*mainSec, off, kBuf.data(), kvTotalBytes);
                off = aila::state::CheckedAddSize(off, kvTotalBytes);
                reader.ReadSectionSlice(*mainSec, off, vBuf.data(), kvTotalBytes);
                off = aila::state::CheckedAddSize(off, kvTotalBytes);
                std::vector<float> ksBuf;
                std::vector<float> vsBuf;
                if (session.kv_host_int8_) {
                    const size_t scaleTotalBytes = size_t(2) * static_cast<size_t>(valid_toks) * sizeof(float);
                    ksBuf.resize(size_t(2) * static_cast<size_t>(valid_toks));
                    vsBuf.resize(size_t(2) * static_cast<size_t>(valid_toks));
                    reader.ReadSectionSlice(*mainSec, off, ksBuf.data(), scaleTotalBytes);
                    off = aila::state::CheckedAddSize(off, scaleTotalBytes);
                    reader.ReadSectionSlice(*mainSec, off, vsBuf.data(), scaleTotalBytes);
                    off = aila::state::CheckedAddSize(off, scaleTotalBytes);
                }
                if (cache.kv_stream_enabled) {
                    int copied = 0;
                    for (size_t s = 0; s < cache.host_k_segs.size() && copied < valid_toks; ++s) {
                        const int segRows = static_cast<int>(cache.host_k_segs[s].shape()[1]);
                        const int take = std::min(segRows, valid_toks - copied);
                        const size_t copyBytes = static_cast<size_t>(take) * rowBytes;
                        const size_t segHeadStride = static_cast<size_t>(segRows) * rowBytes;
                        auto* kBase = static_cast<uint8_t*>(cache.host_k_segs[s].data());
                        auto* vBase = static_cast<uint8_t*>(cache.host_v_segs[s].data());
                        for (int h = 0; h < 2; ++h) {
                            std::memcpy(kBase + size_t(h) * segHeadStride,
                                        kBuf.data() + size_t(h) * headValidBytes + size_t(copied) * rowBytes,
                                        copyBytes);
                            std::memcpy(vBase + size_t(h) * segHeadStride,
                                        vBuf.data() + size_t(h) * headValidBytes + size_t(copied) * rowBytes,
                                        copyBytes);
                        }
                        if (session.kv_host_int8_) {
                            auto* ksBase = cache.host_k_scale_segs[s].data_as<float>();
                            auto* vsBase = cache.host_v_scale_segs[s].data_as<float>();
                            for (int h = 0; h < 2; ++h) {
                                std::memcpy(ksBase + size_t(h) * size_t(segRows),
                                            ksBuf.data() + size_t(h) * size_t(valid_toks) + size_t(copied),
                                            static_cast<size_t>(take) * sizeof(float));
                                std::memcpy(vsBase + size_t(h) * size_t(segRows),
                                            vsBuf.data() + size_t(h) * size_t(valid_toks) + size_t(copied),
                                            static_cast<size_t>(take) * sizeof(float));
                            }
                        }
                        copied += take;
                    }
                    ops::qsa_kv_stream_reset(*owner.ctx, cache.kv_stream_map);
                } else {
                    const size_t headStrideBytes = static_cast<size_t>(owner.session->capacity_) * rowBytes;
                    auto* kBase = static_cast<uint8_t*>(cache.k.data());
                    auto* vBase = static_cast<uint8_t*>(cache.v.data());
                    for (int h = 0; h < 2; ++h) {
                        owner.ctx->memcpy_h2d(kBase + size_t(h) * headStrideBytes,
                                              kBuf.data() + size_t(h) * headValidBytes, headValidBytes);
                        owner.ctx->memcpy_h2d(vBase + size_t(h) * headStrideBytes,
                                              vBuf.data() + size_t(h) * headValidBytes, headValidBytes);
                    }
                    if (session.kv_host_int8_) {
                        auto* ksBase = cache.k_scale.data_as<float>();
                        auto* vsBase = cache.v_scale.data_as<float>();
                        for (int h = 0; h < 2; ++h) {
                            owner.ctx->memcpy_h2d(ksBase + size_t(h) * size_t(owner.session->capacity_),
                                                  ksBuf.data() + size_t(h) * size_t(valid_toks),
                                                  static_cast<size_t>(valid_toks) * sizeof(float));
                            owner.ctx->memcpy_h2d(vsBase + size_t(h) * size_t(owner.session->capacity_),
                                                  vsBuf.data() + size_t(h) * size_t(valid_toks),
                                                  static_cast<size_t>(valid_toks) * sizeof(float));
                        }
                    }
                }
            }
        }
    }

    // PLE state
    Q4eSnapPleHeader phdr{};
    readPod(*mainSec, phdr);
    Qwen4ExpPleSnapshot pleSnap;
    pleSnap.prev_tokens = {phdr.prev_tokens[0], phdr.prev_tokens[1]};
    pleSnap.conv_head = phdr.conv_head;
    if (phdr.conv_floats > (1ull << 20)) {
        throw std::invalid_argument("Qwen4Exp snapshot PLE conv state too large");
    }
    pleSnap.conv_state.resize(static_cast<size_t>(phdr.conv_floats));
    if (phdr.conv_floats > 0) {
        const size_t bytes = static_cast<size_t>(phdr.conv_floats) * sizeof(float);
        reader.ReadSectionSlice(*mainSec, off, pleSnap.conv_state.data(), bytes);
        off = aila::state::CheckedAddSize(off, bytes);
    }

    // Reset all snapshot slots on head & peers before restoring RecurrentCheckpoints.
    auto resetAllSnapshots = [](Session& s) {
        for (auto& snap : s.snapshots_) {
            snap.length = -1;
        }
    };
    resetAllSnapshots(session);
    for (size_t p = 0; p < pp_peers_.size() && p < session.peer_sessions_.size(); ++p) {
        resetAllSnapshots(*session.peer_sessions_[p]);
    }

    // Reserve slot 0 for currentLength (`valid_toks`) only when all exported checkpoints
    // still fit in the remaining slots. When `ckCount >= snapshots_.size()`, keep the newest
    // `snapshots_.size()` checkpoints across slots [0..N-1] so every checkpoint advertised in
    // the envelope header remains truncatable after restore (matching live pre-export occupancy).
    bool storeCurrentInSlot0 = !session.snapshots_.empty();

    // Restore RecurrentCheckpoints section if present.
    if (const auto* ckSec = reader.FindSection(aila::state::StateSectionKind::RecurrentCheckpoints)) {
        off = 0;
        uint32_t ckCount = 0;
        readPod(*ckSec, ckCount);
        if (ckCount > aila::state::kMaxEnvelopeCheckpoints) {
            throw std::invalid_argument("Qwen4Exp snapshot invalid checkpoint count");
        }
        const size_t totalSlots = session.snapshots_.size();
        storeCurrentInSlot0 = (totalSlots > 0) && (static_cast<size_t>(ckCount) < totalSlots);
        const size_t slotBase = storeCurrentInSlot0 ? 1u : 0u;
        const size_t maxImported = storeCurrentInSlot0 ? (totalSlots - 1u) : totalSlots;
        // Retain the newest `maxImported` checkpoints (exported in ascending length order).
        const uint32_t keepStart = (ckCount > static_cast<uint32_t>(maxImported))
            ? (ckCount - static_cast<uint32_t>(maxImported))
            : 0u;
        constexpr uint64_t kMaxPleConvFloats =
            static_cast<uint64_t>(Qwen4ExpPleState::CONV_STATE_LEN) *
            static_cast<uint64_t>(Qwen4ExpPleState::CONV_CHANNELS);
        size_t storedIdx = 0;
        for (uint32_t c = 0; c < ckCount; ++c) {
            Q4eSnapCheckpointHeader chdr{};
            readPod(*ckSec, chdr);
            if (chdr.length <= 0 || chdr.length >= valid_toks ||
                chdr.num_layers != static_cast<int32_t>(layers_.size()) ||
                chdr.ple_conv_floats < 0 ||
                static_cast<uint64_t>(chdr.ple_conv_floats) > kMaxPleConvFloats) {
                throw std::invalid_argument("Qwen4Exp snapshot checkpoint header mismatch");
            }
            const bool store = (c >= keepStart) && (storedIdx < maxImported);
            const size_t slotIdx = slotBase + storedIdx;
            for (size_t i = 0; i < layers_.size(); ++i) {
                auto owner = findOwner(static_cast<int>(i));
                Q4eSnapCheckpointLayerHeader clh{};
                readPod(*ckSec, clh);
                if (clh.layer_index != static_cast<uint32_t>(i)) {
                    throw std::invalid_argument("Qwen4Exp snapshot checkpoint layer index mismatch");
                }
                const bool storeOwner = store && slotIdx < owner.session->snapshots_.size() &&
                                        i < owner.session->snapshots_[slotIdx].layers.size();
                if (layers_[i].is_linear) {
                    const auto& expectedCache = owner.session->layerCaches_[i];
                    if (clh.kind != 0 ||
                        clh.state_elems != expectedCache.host_linear_state.size() ||
                        clh.conv_elems != expectedCache.host_linear_conv_state.size()) {
                        throw std::invalid_argument("Qwen4Exp snapshot checkpoint linear layer size mismatch");
                    }
                    const size_t sBytes = static_cast<size_t>(clh.state_elems) * sizeof(float);
                    const size_t cBytes = static_cast<size_t>(clh.conv_elems) * sizeof(float);
                    if (storeOwner) {
                        auto& dstL = owner.session->snapshots_[slotIdx].layers[i];
                        dstL.linear_conv_head = clh.linear_conv_head;
                        dstL.linear_state_host.resize(static_cast<size_t>(clh.state_elems));
                        dstL.linear_conv_state_host.resize(static_cast<size_t>(clh.conv_elems));
                        if (sBytes > 0) reader.ReadSectionSlice(*ckSec, off, dstL.linear_state_host.data(), sBytes);
                        off = aila::state::CheckedAddSize(off, sBytes);
                        if (cBytes > 0) reader.ReadSectionSlice(*ckSec, off, dstL.linear_conv_state_host.data(), cBytes);
                        off = aila::state::CheckedAddSize(off, cBytes);
                    } else {
                        off = aila::state::CheckedAddSize(off, aila::state::CheckedAddSize(sBytes, cBytes));
                    }
                } else {
                    if (clh.kind != 1 || clh.state_elems > 4u * 128u || clh.num_compressed_blocks < 0) {
                        throw std::invalid_argument("Qwen4Exp snapshot checkpoint full layer geometry invalid");
                    }
                    const size_t tBytes = static_cast<size_t>(clh.state_elems) * sizeof(sycl::ext::oneapi::bfloat16);
                    if (storeOwner) {
                        auto& dstL = owner.session->snapshots_[slotIdx].layers[i];
                        dstL.num_compressed_blocks = clh.num_compressed_blocks;
                        dstL.indexer_k_tail.resize(static_cast<size_t>(clh.state_elems));
                        if (tBytes > 0) reader.ReadSectionSlice(*ckSec, off, dstL.indexer_k_tail.data(), tBytes);
                    }
                    off = aila::state::CheckedAddSize(off, tBytes);
                }
            }
            Q4eSnapPleHeader cph{};
            readPod(*ckSec, cph);
            if (cph.conv_floats > kMaxPleConvFloats) {
                throw std::invalid_argument("Qwen4Exp snapshot checkpoint PLE conv state too large");
            }
            const size_t pleBytes = static_cast<size_t>(cph.conv_floats) * sizeof(float);
            if (store) {
                auto& dstHead = session.snapshots_[slotIdx];
                dstHead.ple_snapshot.prev_tokens = {cph.prev_tokens[0], cph.prev_tokens[1]};
                dstHead.ple_snapshot.conv_head = cph.conv_head;
                dstHead.ple_snapshot.conv_state.resize(static_cast<size_t>(cph.conv_floats));
                if (pleBytes > 0) {
                    reader.ReadSectionSlice(*ckSec, off, dstHead.ple_snapshot.conv_state.data(), pleBytes);
                }
                dstHead.length = chdr.length;
                for (size_t p = 0; p < pp_peers_.size() && p < session.peer_sessions_.size(); ++p) {
                    if (slotIdx < session.peer_sessions_[p]->snapshots_.size()) {
                        session.peer_sessions_[p]->snapshots_[slotIdx].length = chdr.length;
                    }
                }
                ++storedIdx;
            }
            off = aila::state::CheckedAddSize(off, pleBytes);
        }
    }

    // Finalize head + every PP peer stage (device heads, PLE, snapshot[0], generations, L0 plans).
    auto finalizeStage = [&](Context& sCtx, Qwen4ExpBnb4Backend& sBackend, Session& sSess,
                             const Qwen4ExpPleSnapshot* stagePle) {
        sBackend.PublishGdnHostHeadsToDevice(sCtx, sSess);
        if (stagePle && sBackend.stage_cfg_.is_first_stage()) {
            sBackend.ple_.restore_snapshot(sCtx, sSess.ple_state_, *stagePle);
        }
        sSess.currentLength_ = valid_toks;
        sSess.bump_generation();
        sSess.bump_buffer_generation();
        if (sBackend.slot_manager_ && sBackend.slot_manager_->IsValid(sSess.slot_handle_)) {
            sBackend.slot_manager_->UpdateBinding(sSess.slot_handle_, sBackend.MakeSessionSlotBinding(sSess));
        }
        sBackend.SyncSessionSlot(sSess);
        if (storeCurrentInSlot0 && !sSess.snapshots_.empty()) {
            auto& snap = sSess.snapshots_[0];
            snap.length = valid_toks;
            if (stagePle) snap.ple_snapshot = *stagePle;
            for (size_t i = 0; i < sBackend.layers_.size(); ++i) {
                if (!sBackend.owns_layer(static_cast<int>(i))) continue;
                const auto& cache = sSess.layerCaches_[i];
                if (sBackend.layers_[i].is_linear) {
                    snap.layers[i].linear_state_host = cache.host_linear_state;
                    snap.layers[i].linear_conv_state_host = cache.host_linear_conv_state;
                    snap.layers[i].linear_conv_head = cache.linear_conv_head;
                } else {
                    snap.layers[i].num_compressed_blocks = cache.num_compressed_blocks;
                    snap.layers[i].indexer_k_tail = importedTails[i];
                }
            }
        }
        sCtx.synchronize();
    };
    finalizeStage(ctx, *this, session, &pleSnap);
    for (size_t p = 0; p < pp_peers_.size() && p < session.peer_sessions_.size(); ++p) {
        finalizeStage(*pp_peers_[p].ctx, *pp_peers_[p].backend, *session.peer_sessions_[p], nullptr);
    }
    return valid_toks;
}
