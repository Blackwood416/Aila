#include "Qwen4ExpBnb4Backend.hpp"
#include "../core/AurexBridge.hpp"
#include "../ops/CpuTilePool.hpp"
#include "../memory/SessionMemory.hpp"
#include "../ops/QsaIndexerOps.hpp"
#include "../ops/Qwen4ExpAttentionPair.hpp"
#include "Qwen4ExpTokenGraphStageProf.hpp"
#include "models/Qwen4ExpHotsetPolicy.hpp"
#include "models/Qwen4ExpMoeCopyQueue.hpp"
#include "Qwen4ExpDecodeFusion.hpp"
#include "../utils/EnvUtils.hpp"
#include "../utils/DxgiMemory.hpp"
#include "../profile/Profiling.hpp"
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

// ============================================================================
// Session
// ============================================================================

Qwen4ExpBnb4Backend::Session::Session(
    Context& ctx, int capacity,
    std::shared_ptr<const SessionOwner> owner,
    std::size_t maxSnapshots, uint64_t instanceId,
    aila::TokenGraphRuntime* tokenGraphRuntime,
    int kvStreamResidentTokens)
    : context_(&ctx), owner_(std::move(owner)),
      token_graph_runtime_(tokenGraphRuntime),
      session_instance_id_(instanceId),
      capacity_(capacity), snapshots_(maxSnapshots) {
    // INT8 KV is opt-in and default-off; both switches must be present.
    const bool int8_kv = aila::env::read_flag("AILA_KV_QUANT", false) &&
                         aila::env::kv_quant_format_is_int8();
    if (aila::env::read_flag("AILA_KV_QUANT", false)) {
        AILA_LOG_INFO("[Q4E KV] AILA_KV_QUANT=1 format=%s",
                      int8_kv ? "int8" : "fp8(ignored: Qwen4Exp keeps bf16 KV)");
    }
    const bool token_graph_requested =
        aila::env::read_flag("AILA_Q4E_TOKEN_GRAPH", false);
    graph_gdn_state_enabled_ = aila::env::read_flag(
        "AILA_Q4E_GRAPH_GDN_STATE", token_graph_requested);
    if (graph_gdn_state_enabled_) {
        gdn_conv_heads_dev_ = Tensor::allocate(
            ctx, {48, ops::delta_net_conv_head_device_slots},
            aila::DType::s32);
        gdn_conv_heads_host_.assign(48 * ops::delta_net_conv_head_device_slots, 0);
        ctx.queue().memset(gdn_conv_heads_dev_.data(), 0,
                           gdn_conv_heads_dev_.size_bytes());
    }
    layerCaches_.resize(48);
    for (int i = 0; i < 48; ++i) {
        bool is_linear = ((i + 1) % 4 != 0);
        auto& cache = layerCaches_[i];
        if (is_linear) {
            cache.linear_state = Tensor::allocate(ctx, {48, 128, 128}, aila::DType::f32);
            ctx.queue().memset(cache.linear_state.data(), 0, cache.linear_state.size_bytes());
            cache.host_linear_state.assign(48 * 128 * 128, 0.0f);

            cache.linear_conv_state = Tensor::allocate(ctx, {3, 10240}, aila::DType::f32);
            ctx.queue().memset(cache.linear_conv_state.data(), 0, cache.linear_conv_state.size_bytes());
            cache.host_linear_conv_state.assign(3 * 10240, 0.0f);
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
                cache.indexer_k = Tensor::allocate(ctx, {capacity, 128}, aila::DType::bf16);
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

Qwen4ExpBnb4Backend::Session::~Session() {
    if (token_graph_runtime_) {
        (void)token_graph_runtime_->RetireSession(this);
    }
    if (context_) {
        (void)context_->drain_noexcept();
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
    Context& ctx, Session& session, bool preserve_token_graph) {
    if (!session.gdn_conv_heads_dev_.valid()) return;
    if (!preserve_token_graph) {
        (void)AbortTokenGraph();
        session.InvalidateTokenGraphState();
    }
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
    (void)AbortTokenGraph();
    session.InvalidateTokenGraphState();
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
    (void)AbortTokenGraph();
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
    bool force, bool preserve_token_graph) {
    if (session.token_graph_poisoned()) {
        throw std::logic_error(
            "Qwen4Exp cannot checkpoint a poisoned token-graph session");
    }
    if (session.snapshots_.empty()) return;
    int step = aila::env::read_int("AILA_Q4E_PREFILL_STEP", 64);
    if (step <= 0) step = 64;
    if (!force && tokenCount <= 1 && nextLength % step != 0) return;

    ctx.synchronize();
    SynchronizeGdnDeviceHeadsToHost(
        ctx, session, preserve_token_graph);
    auto& snapshot = ReserveSnapshot(session, nextLength);
    try {
        sycl::event last_d2h_event{};
        bool have_last_d2h_event = false;
        for (size_t i = 0; i < layers_.size(); ++i) {
            if (!layers_[i].is_linear) continue;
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
        ple_.capture_snapshot(ctx, session.ple_state_, snapshot.ple_snapshot);
        snapshot.length = nextLength;
    } catch (...) {
        ctx.synchronize();
        throw;
    }
}

int Qwen4ExpBnb4Backend::Truncate(Session& session, int newLength) {
    ValidateSession(session);
    // Abort before touching graph-visible state. The synchronize below is the
    // caller-side drain; AbortTokenGraph() itself never waits.
    (void)AbortTokenGraph();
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
        auto& cache = session.layerCaches_[i];
        const auto& snap_layer = snapshot.layers[i];
        if (layers_[i].is_linear) {
            std::copy(snap_layer.linear_state_host.begin(), snap_layer.linear_state_host.end(),
                      cache.host_linear_state.begin());
            std::copy(snap_layer.linear_conv_state_host.begin(), snap_layer.linear_conv_state_host.end(),
                      cache.host_linear_conv_state.begin());
            cache.linear_conv_head = snap_layer.linear_conv_head;
            if (!cache.host_linear_state.empty() && cache.linear_state.valid()) {
                last_h2d_event = session.context_->memcpy_h2d_async(cache.linear_state.data(), cache.host_linear_state.data(),
                                                                    cache.host_linear_state.size() * sizeof(float));
            }
            if (!cache.host_linear_conv_state.empty() && cache.linear_conv_state.valid()) {
                last_h2d_event = session.context_->memcpy_h2d_async(cache.linear_conv_state.data(), cache.host_linear_conv_state.data(),
                                                                    cache.host_linear_conv_state.size() * sizeof(float));
            }
            cache.device_state_dirty = false;
        } else {
            cache.num_compressed_blocks = snap_layer.num_compressed_blocks;
            if (cache.indexer_k_tail_only && !snap_layer.indexer_k_tail.empty() && cache.indexer_k.valid()) {
                session.context_->memcpy_h2d(
                    cache.indexer_k.data(),
                    snap_layer.indexer_k_tail.data(),
                    snap_layer.indexer_k_tail.size() * sizeof(bf16));
            }
            if (cache.kv_stream_enabled) {
                ops::qsa_kv_stream_reset(*session.context_, cache.kv_stream_map);
            }
        }
    }
    if (last_h2d_event != sycl::event{}) {
        last_h2d_event.wait_and_throw();
    }
    PublishGdnHostHeadsToDevice(*session.context_, session);
    ple_.restore_snapshot(*session.context_, session.ple_state_, snapshot.ple_snapshot);
    session.bump_generation();
    ple_ticket_.valid = false;
    ple_next_ticket_.valid = false;

    for (auto& entry : session.snapshots_) {
        if (entry.length > target) entry.length = -1;
    }
    session.currentLength_ = target;
    session.consecutive_no_miss_layers_ = 0;
    return target;
}

void Qwen4ExpBnb4Backend::Reset(Session& session) {
    ValidateSession(session);
    // Abort first, then drain before mutating model-visible cache state.
    (void)AbortTokenGraph();
    session.context_->synchronize();
    session.consecutive_no_miss_layers_ = 0;
    for (auto& snapshot : session.snapshots_) snapshot.length = -1;
    for (size_t i = 0; i < layers_.size(); ++i) {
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
    ple_.init_state(*session.context_, session.ple_state_);
    session.bump_generation();
    ple_ticket_.valid = false;
    ple_next_ticket_.valid = false;
    session.currentLength_ = 0;
    session.context_->synchronize();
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

std::unique_ptr<Qwen4ExpBnb4Backend::Session> Qwen4ExpBnb4Backend::CreateSession(
    Context& ctx, std::size_t maxSnapshots) {
    if (next_session_instance_id_ == 0) {
        throw std::overflow_error("Qwen4Exp session instance id overflow");
    }
    const uint64_t instanceId = next_session_instance_id_++;
    auto session = std::unique_ptr<Session>(
        new Session(ctx, max_seq_len_, sessionOwner_, maxSnapshots, instanceId,
                    &token_graph_runtime_, resolved_kv_resident_tokens_));
    ple_.init_state(ctx, session->ple_state_);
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
    cacheBytes = aila::memory::checked_memory_sum(
        cacheBytes, session->gdn_conv_heads_dev_.size_bytes());
    session->cacheBytes_ = aila::memory::checked_memory_sum(
        cacheBytes, session->ple_state_.conv_state.size_bytes());
    session->cacheBytes_ = aila::memory::checked_memory_sum(
        session->cacheBytes_, session->ple_state_.conv_head_dev.size_bytes());
    for (auto& snapshot : session->snapshots_) {
        snapshot.layers.resize(layers_.size());
        for (size_t i = 0; i < layers_.size(); ++i) {
            if (!layers_[i].is_linear) continue;
            const auto& cache = session->layerCaches_[i];
            snapshot.layers[i].linear_state_host.resize(cache.host_linear_state.size());
            snapshot.layers[i].linear_conv_state_host.resize(cache.host_linear_conv_state.size());
        }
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
    if (session.owner_ != sessionOwner_) {
        throw std::invalid_argument("Qwen4ExpBnb4Backend: session belongs to another backend");
    }
}

bool Qwen4ExpBnb4Backend::PleTicketEpochMatches(
    const Session& session, const PleTicket& ticket) const noexcept {
    return ticket.valid && ticket.session_ptr == &session &&
        ticket.generation == session.generation() &&
        ticket.ticket_epoch == session.ple_ticket_epoch();
}

void Qwen4ExpBnb4Backend::ValidateTokenGraphLaunch(Session& session) {
    ValidateSession(session);
    const auto& key = token_graph_runtime_.key();
    if (key.body != aila::TokenGraphBody::WholeToken) {
        ValidateGdnHeadPath(session, 1);
        if (!session.graph_gdn_state_enabled_) return;
    } else if (!session.graph_gdn_state_enabled_) {
        throw std::invalid_argument(
            "Qwen4Exp whole-token graph requires device GDN state");
    }
    for (const auto& cache : session.layerCaches_) {
        if (cache.linear_state.valid() && !GdnDeviceHeadReadable(cache)) {
            throw std::invalid_argument(
                "Qwen4Exp token graph cannot launch before the host "
                "GDN heads are published to the device");
        }
    }
}

bool Qwen4ExpBnb4Backend::ReleaseQsaLayerGraph(
    Context* ctx, bool idle_confirmed) noexcept {
    if (!qsa_layer_graph_.executable) {
        qsa_layer_graph_.node_count = 0;
        return true;
    }

    bool safe = idle_confirmed ||
        token_graph_runtime_.event_status() ==
            aila::TokenGraphEventStatus::Done;
    if (!safe && ctx) {
        safe = ctx->drain_noexcept();
    }
    if (!safe) return false;

    qsa_layer_graph_.executable.reset();
    qsa_layer_graph_.node_count = 0;
    return true;
}

bool Qwen4ExpBnb4Backend::BeginCapture(
    Session& session, aila::TokenGraphBody body,
    aila::TokenGraphAttention attention, uint64_t topology_flags) {
    const auto key =
        MakeTokenGraphKey(session, body, attention, topology_flags);
    return token_graph_runtime_.BeginCapture(key);
}

bool Qwen4ExpBnb4Backend::MarkReady() noexcept {
    return token_graph_runtime_.MarkExecutableReady();
}

bool Qwen4ExpBnb4Backend::Launch(
    Session& session, uint32_t sequence, sycl::event event) {
    if (token_graph_runtime_.phase() != aila::TokenGraphPhase::Ready) {
        return false;
    }
    const auto& key = token_graph_runtime_.key();
    if (key.session != &session ||
        key.session_instance_id != session.session_instance_id()) {
        return false;
    }
    if (key.body == aila::TokenGraphBody::QsaLayerProof) {
        ValidateSession(session);
    } else {
        ValidateTokenGraphLaunch(session);
    }
    if (!token_graph_runtime_.Launch(sequence, std::move(event))) {
        return false;
    }
    if (key.body != aila::TokenGraphBody::QsaLayerProof) {
        MarkGdnGraphStateDirty(session);
    }
    return true;
}

bool Qwen4ExpBnb4Backend::Complete(
    uint32_t sequence, bool gate_valid) noexcept {
    return token_graph_runtime_.Complete(sequence, gate_valid);
}

bool Qwen4ExpBnb4Backend::AbortTokenGraph() noexcept {
    // Empty is the default direct-only state. Never turn it into Aborting.
    if (token_graph_runtime_.phase() == aila::TokenGraphPhase::Empty) {
        return false;
    }
    return token_graph_runtime_.Abort();
}

bool Qwen4ExpBnb4Backend::AbortAndPoisonTokenGraph(
    Session& session) noexcept {
    if (session.owner_ != sessionOwner_) return false;
    const bool changed = token_graph_runtime_.Poison();
    session.PoisonTokenGraph();
    return changed;
}

aila::TokenGraphKey Qwen4ExpBnb4Backend::MakeTokenGraphKey(
    const Session& session, aila::TokenGraphBody body,
    aila::TokenGraphAttention attention, uint64_t topology_flags) const {
    ValidateSession(session);
    if (session.token_graph_poisoned()) {
        throw std::logic_error(
            "Qwen4Exp token graph is poisoned; recreate the session");
    }
    if (body != aila::TokenGraphBody::WholeToken) {
        ValidateGdnHeadPath(session, 1);
    }
    if (session.mropePosT_.valid() || session.mropePosH_.valid() ||
        session.mropePosW_.valid() || session.mropePromptLength_ > 0 ||
        session.mropeTextPositionDelta_ != 0) {
        throw std::logic_error(
            "Qwen4Exp token graph key rejects mRoPE position state");
    }
    if (!session.embeddingOverridePositions_.empty() ||
        !session.embeddingOverrideValues_.empty() ||
        session.embeddingOverrideHiddenSize_ != 0) {
        throw std::logic_error(
            "Qwen4Exp token graph key rejects embedding overrides");
    }
    aila::TokenGraphKey key{};
    key.backend = this;
    key.session = &session;
    key.session_instance_id = session.session_instance_id();
    key.session_generation = session.generation();
    key.session_state_generation = session.token_graph_generation();
    key.runtime_generation = runtime_generation_;
    key.runtime_capacity = runtime_seq_capacity_;
    key.residency_generation = adaptive_cache_.ResidencyGeneration();
    key.descriptor_generation = adaptive_cache_.DescriptorGeneration();
    key.ple_workspace_generation = ple_.workspace_generation();
    key.ple_graph_view_generation = session.ple_state_.graph_view_generation;
    key.topology_generation = topology_generation_;
    key.topology_flags = topology_flags;
    key.body = body;
    key.attention = attention;
    return key;
}

void Qwen4ExpBnb4Backend::set_embedding_overrides(
    const std::vector<int>& positions,
    const std::vector<sycl::ext::oneapi::bfloat16>& embeddings,
    int hidden_size) {
    if (!defaultSession_) return;
    auto& session = *defaultSession_;
    (void)AbortTokenGraph();
    session.InvalidateTokenGraphState();
    session.embeddingOverridePositions_ = positions;
    session.embeddingOverrideValues_ = embeddings;
    session.embeddingOverrideHiddenSize_ = hidden_size;
}

void Qwen4ExpBnb4Backend::clear_embedding_overrides() {
    if (!defaultSession_) return;
    auto& session = *defaultSession_;
    (void)AbortTokenGraph();
    session.InvalidateTokenGraphState();
    session.embeddingOverridePositions_.clear();
    session.embeddingOverrideValues_.clear();
    session.embeddingOverrideHiddenSize_ = 0;
}

void Qwen4ExpBnb4Backend::set_mrope_positions(
    Context& ctx,
    const std::vector<int>& pos_t,
    const std::vector<int>& pos_h,
    const std::vector<int>& pos_w,
    int text_pos_delta) {
    auto& session = DefaultSession(ctx);
    if (pos_t.empty() || pos_h.empty() || pos_w.empty() ||
        pos_t.size() != pos_h.size() || pos_t.size() != pos_w.size()) {
        clear_mrope_positions();
        return;
    }
    (void)AbortTokenGraph();
    session.InvalidateTokenGraphState();
    session.mropePosT_ = Tensor::allocate(ctx, {static_cast<int64_t>(pos_t.size())}, aila::DType::s32);
    session.mropePosH_ = Tensor::allocate(ctx, {static_cast<int64_t>(pos_h.size())}, aila::DType::s32);
    session.mropePosW_ = Tensor::allocate(ctx, {static_cast<int64_t>(pos_w.size())}, aila::DType::s32);
    ctx.memcpy_h2d(session.mropePosT_.data(), pos_t.data(), pos_t.size() * sizeof(int));
    ctx.memcpy_h2d(session.mropePosH_.data(), pos_h.data(), pos_h.size() * sizeof(int));
    ctx.memcpy_h2d(session.mropePosW_.data(), pos_w.data(), pos_w.size() * sizeof(int));
    session.mropePromptLength_ = static_cast<int>(pos_t.size());
    session.mropeTextPositionDelta_ = text_pos_delta;
}

void Qwen4ExpBnb4Backend::clear_mrope_positions() {
    if (!defaultSession_) return;
    auto& session = *defaultSession_;
    (void)AbortTokenGraph();
    session.InvalidateTokenGraphState();
    session.mropePosT_ = Tensor();
    session.mropePosH_ = Tensor();
    session.mropePosW_ = Tensor();
    session.mropePromptLength_ = 0;
    session.mropeTextPositionDelta_ = 0;
}
