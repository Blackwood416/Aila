#include "Qwen4ExpMtpRuntime.hpp"
#include "memory/SessionMemory.hpp"
#include "ops/QsaKvStreamOps.hpp"
#include "utils/EnvUtils.hpp"
#include "profile/Profiling.hpp"
#include <aurex/aurex.hpp>
#include <algorithm>
#include <cstdlib>
#include <string>

using bf16 = sycl::ext::oneapi::bfloat16;

namespace {

constexpr int kMaxMtpLinearLayers = 36;

}  // namespace

struct Qwen4ExpMtpRuntime::RecurrentCheckpointPtrs {
    float* linear_state[kMaxMtpLinearLayers];
    float* linear_conv[kMaxMtpLinearLayers];
    int conv_heads[kMaxMtpLinearLayers];
    float* ple_conv;
    int ple_head;
};

struct Qwen4ExpMtpRuntime::L0CopyCapture {
    aurex::Context* actx = nullptr;
    ze_command_queue_handle_t copy_q = nullptr;
    ze_command_list_handle_t cl = nullptr;
    std::unique_ptr<aurex::EventPool> events;
    uint64_t session_id = 0;
    uint64_t session_gen = 0;
    const void* ckpt_ptr = nullptr;
    const void* state_ptr0 = nullptr;
    const void* ple_ptr = nullptr;
    bool pending = false;

    void wait_pending() {
        if (pending && events) {
            const ze_result_t r = zeEventHostSynchronize(events->event(0), UINT64_MAX);
            pending = false;
            if (r != ZE_RESULT_SUCCESS) {
                throw std::runtime_error("MTP L0 copy-engine capture sync failed (ze_result=" +
                                         std::to_string(static_cast<int>(r)) + ")");
            }
        }
    }

    void destroy() noexcept {
        if (pending && events) {
            (void)zeEventHostSynchronize(events->event(0), 5000000000ULL);
            pending = false;
        }
        if (copy_q) {
            (void)zeCommandQueueSynchronize(copy_q, 5000000000ULL);
        }
        if (cl) {
            (void)zeCommandListDestroy(cl);
            cl = nullptr;
        }
        events.reset();
        if (copy_q) {
            (void)zeCommandQueueDestroy(copy_q);
            copy_q = nullptr;
        }
        actx = nullptr;
    }

    ~L0CopyCapture() noexcept { destroy(); }
};

struct Qwen4ExpMtpRuntime::L0RollbackCache {
    aurex::Context* actx = nullptr;
    uint64_t session_id = 0;
    uint64_t session_gen = 0;
    const void* ckpt_ptr = nullptr;
    const void* lin_in_ptr = nullptr;
    const void* state_ptr0 = nullptr;
    const void* ple_ptr = nullptr;
    const void* dummy_out_ptr = nullptr;
    int* h_conv_heads = nullptr; // [kMaxMtpLinearLayers] pinned host
    int* d_conv_heads = nullptr; // [kMaxMtpLinearLayers] device
    std::array<ze_command_list_handle_t, 3> gdn_cl{}; // emitted = 1, 2, 3
    std::array<ze_command_list_handle_t, 9> ple_row_cl{}; // rows 0..8
    ze_command_list_handle_t signal_cl = nullptr;
    std::unique_ptr<aurex::EventPool> events;
    bool pending = false;

    void wait_pending() {
        if (pending && events) {
            const ze_result_t r = zeEventHostSynchronize(events->event(0), UINT64_MAX);
            pending = false;
            if (r != ZE_RESULT_SUCCESS) {
                throw std::runtime_error("MTP L0 rollback sync failed (ze_result=" +
                                         std::to_string(static_cast<int>(r)) + ")");
            }
        }
    }

    void destroy_cls() noexcept {
        if (actx) {
            try { actx->sync_compute(); } catch (...) {}
        }
        pending = false;
        for (auto& c : gdn_cl) {
            if (c) { (void)zeCommandListDestroy(c); c = nullptr; }
        }
        for (auto& c : ple_row_cl) {
            if (c) { (void)zeCommandListDestroy(c); c = nullptr; }
        }
        if (signal_cl) { (void)zeCommandListDestroy(signal_cl); signal_cl = nullptr; }
    }

    void destroy() noexcept {
        destroy_cls();
        events.reset();
        if (actx && actx->ze_context()) {
            if (h_conv_heads) { (void)zeMemFree(actx->ze_context(), h_conv_heads); h_conv_heads = nullptr; }
            if (d_conv_heads) { (void)zeMemFree(actx->ze_context(), d_conv_heads); d_conv_heads = nullptr; }
        }
        actx = nullptr;
    }

    ~L0RollbackCache() noexcept { destroy(); }
};

Qwen4ExpMtpRuntime::Qwen4ExpMtpRuntime(Context& c, Qwen4ExpBnb4Backend& b,
    ModelWeights& weights, int cap) : ctx(c), target(b), capacity(cap) {
    try {
        if (cap < 2 || cap > target.max_seq_len())
            throw std::invalid_argument("MTP requires a draft window within the sequence budget");
        numLayers_ = static_cast<int>(target.layers_.size());
        numLinearLayers_ = static_cast<int>(
            std::count_if(target.layers_.begin(), target.layers_.end(),
                          [](const Qwen4ExpLayer& l) { return l.is_linear; }));
        if (numLayers_ <= 0 || numLayers_ > 48 || numLinearLayers_ <= 0 || numLinearLayers_ > kMaxMtpLinearLayers)
            throw std::invalid_argument("MTP unsupported layer layout");
        hcHidden_ = 4 * target.hidden_size_;
        linearAllDim_ = target.linear_all_dim_;
        stateFloats_ = target.linear_kv_heads_ * 128 * 128;
        convFloats_ = 3 * target.linear_qkv_dim_;
        pleFloats_ = 9 * hcHidden_;
        stateChunks_ = stateFloats_ / 4;
        convChunks_ = convFloats_ / 4;
        layerChunks_ = (stateFloats_ + convFloats_) / 4;
        convRecurrentChunks_ = (numLinearLayers_ * convFloats_ + pleFloats_) / 4;
        recurrentChunks_ = (numLinearLayers_ * (stateFloats_ + convFloats_) + pleFloats_) / 4;
        const size_t checkpointBytes = static_cast<size_t>(recurrentChunks_) * 4u * sizeof(float);

        const int serverWidth = aila::env::read_int_raw("AILA_Q4E_SERVER_MTP_WIDTH", 0);
        const int widthDefault = (serverWidth >= 2 && serverWidth <= 4) ? serverWidth : 2;
        configuredWidth = std::clamp(aila::env::read_int_raw("AILA_Q4E_MTP_WIDTH", widthDefault), 2, 4);
        target.ensure_runtime_buffers(ctx, std::min(cap, 64));
        draft = std::make_unique<Qwen4ExpMtpDraft>(ctx, target, weights);
        const int hiddenRowsCap = std::min(cap, Qwen4ExpMtpDraft::kMtpBatchEmbedTile);
        hiddenRows = Tensor::allocate(ctx, {hiddenRowsCap, hcHidden_});
        checkpoint = Tensor::allocate(ctx, {static_cast<int64_t>(checkpointBytes)}, aila::DType::u8);
        linearInputs = Tensor::allocate(ctx, {numLayers_, 4, linearAllDim_});
        plePrefix = Tensor::allocate(ctx, {1, hcHidden_}, aila::DType::f32);
        ids = Tensor::allocate(ctx, {4}, aila::DType::s32);
        greedyPartials = Tensor::allocate(ctx, {4 * ops::GreedyGroups * int64_t(sizeof(ops::GreedyResult))}, aila::DType::u8);
        greedyResult = Tensor::allocate(ctx, {4 * int64_t(sizeof(ops::GreedyResult))}, aila::DType::u8);
        greedyResultHost = static_cast<ops::GreedyResult*>(ctx.alloc_host(4 * sizeof(ops::GreedyResult)));
        sampleIdsHost_ = static_cast<int32_t*>(ctx.alloc_host(4 * sizeof(int32_t)));
        draftTopkIdsHost_ = static_cast<int32_t*>(ctx.alloc_host(3 * 64 * sizeof(int32_t)));
        draftTopkProbsHost_ = static_cast<float*>(ctx.alloc_host(3 * 64 * sizeof(float)));
        targetTopkIdsHost_ = static_cast<int32_t*>(ctx.alloc_host(4 * 64 * sizeof(int32_t)));
        targetTopkProbsHost_ = static_cast<float*>(ctx.alloc_host(4 * 64 * sizeof(float)));
        (void)ctx.aurex().scratch_buffer(4u * 66048u);
        if (target.buf_.logits.shape(0) < 4)
            target.buf_.logits = Tensor::allocate(ctx, {4, target.vocab_size()});
        target.PrepareDecodeVerification(ctx);
        ctx.synchronize();
        AILA_LOG_INFO("[Q4E MTP] enabled=1 width=%d capacity=%d layers=%d linear=%d hc_hidden=%d draft_slots=%d",
                      configuredWidth, cap, numLayers_, numLinearLayers_, hcHidden_, draft->NumExpertSlots());
    } catch (...) {
        try { ctx.synchronize(); } catch (...) {}
        if (greedyResultHost) { ctx.free_host(greedyResultHost); greedyResultHost = nullptr; }
        if (sampleIdsHost_) { ctx.free_host(sampleIdsHost_); sampleIdsHost_ = nullptr; }
        if (draftTopkIdsHost_) { ctx.free_host(draftTopkIdsHost_); draftTopkIdsHost_ = nullptr; }
        if (draftTopkProbsHost_) { ctx.free_host(draftTopkProbsHost_); draftTopkProbsHost_ = nullptr; }
        if (targetTopkIdsHost_) { ctx.free_host(targetTopkIdsHost_); targetTopkIdsHost_ = nullptr; }
        if (targetTopkProbsHost_) { ctx.free_host(targetTopkProbsHost_); targetTopkProbsHost_ = nullptr; }
        throw;
    }
}
Qwen4ExpMtpRuntime::~Qwen4ExpMtpRuntime() {
    try { WaitPendingL0Capture(); } catch (...) {}
    try { WaitPendingL0Rollback(); } catch (...) {}
    try { if (draft) draft->FlushAsyncL0Kv(); } catch (...) {}
    l0Rollback_.reset();
    l0Capture_.reset();
    try { ctx.synchronize(); } catch (...) {}
    if (greedyResultHost) { ctx.free_host(greedyResultHost); greedyResultHost = nullptr; }
    if (sampleIdsHost_) { ctx.free_host(sampleIdsHost_); sampleIdsHost_ = nullptr; }
    if (draftTopkIdsHost_) { ctx.free_host(draftTopkIdsHost_); draftTopkIdsHost_ = nullptr; }
    if (draftTopkProbsHost_) { ctx.free_host(draftTopkProbsHost_); draftTopkProbsHost_ = nullptr; }
    if (targetTopkIdsHost_) { ctx.free_host(targetTopkIdsHost_); targetTopkIdsHost_ = nullptr; }
    if (targetTopkProbsHost_) { ctx.free_host(targetTopkProbsHost_); targetTopkProbsHost_ = nullptr; }
    AILA_LOG_DEBUG("[Q4E MTP] windows=%llu accepted=%llu",
        static_cast<unsigned long long>(windows), static_cast<unsigned long long>(accepted));
}
size_t Qwen4ExpMtpRuntime::SessionBytes(int cap) {
    return aila::memory::checked_memory_sum(
        Qwen4ExpMtpDraft::StateDeviceBytes(cap),
        size_t{10240} * sizeof(bf16));
}
int Qwen4ExpMtpRuntime::EffectiveCapacity(int maxSequenceLength) {
    // Streamed draft KV + tail-only indexer_k keeps full-262K draft VRAM below
    // 33 MB (INT8) / 49 MB (BF16), so MTP can cover the full context window by
    // default without dropping off at 32K.
    static const int requested = aila::env::read_int("AILA_Q4E_MTP_MAX_CONTEXT", 262144);
    return std::clamp(requested, 2, std::max(2, maxSequenceLength));
}
std::unique_ptr<Qwen4ExpMtpRuntime::State> Qwen4ExpMtpRuntime::CreateState() {
    auto state = std::make_unique<State>();
    try {
        state->draft = draft->CreateState(capacity);
        state->lastHidden = Tensor::allocate(ctx, {1, hcHidden_});
    } catch (...) { try { ctx.synchronize(); } catch (...) {} throw; }
    return state;
}
void Qwen4ExpMtpRuntime::SyncPendingL0() {
    WaitPendingL0Capture();
    WaitPendingL0Rollback();
    if (draft) draft->FlushAsyncL0Kv();
}
void Qwen4ExpMtpRuntime::SuspendState(State& state) {
    if (state.gpuSuspended) return;
    SyncPendingL0();
    state.syclQueueIdleAfterTail = false;
    if (state.lastHidden.valid() && state.length > 0) {
        state.suspendedLastHidden.resize(static_cast<size_t>(hcHidden_));
        ctx.memcpy_d2h(state.suspendedLastHidden.data(), state.lastHidden.data(),
                       state.suspendedLastHidden.size() * sizeof(bf16));
    } else {
        state.suspendedLastHidden.clear();
    }
    state.lastHidden = Tensor();
    if (state.draft) {
        draft->SuspendState(*state.draft, std::max(0, state.maxValidDraftLength - 1));
    }
    state.gpuSuspended = true;
}
void Qwen4ExpMtpRuntime::ResumeState(State& state) {
    if (!state.gpuSuspended) return;
    state.lastHidden = Tensor::allocate(ctx, {1, hcHidden_});
    if (!state.suspendedLastHidden.empty()) {
        ctx.memcpy_h2d(state.lastHidden.data(), state.suspendedLastHidden.data(),
                       state.suspendedLastHidden.size() * sizeof(bf16));
    }
    std::vector<bf16>().swap(state.suspendedLastHidden);
    if (state.draft) {
        draft->ResumeState(*state.draft);
    }
    state.gpuSuspended = false;
}
void Qwen4ExpMtpRuntime::SaveSnapshot(State& state) {
    if (!state.valid || state.length <= 0 || state.gpuSuspended || !state.lastHidden.valid()) return;
    WaitPendingL0Capture();
    WaitPendingL0Rollback();
    if (draft) draft->FlushAsyncL0Kv();
    constexpr size_t kMaxMtpSnapshots = 8;
    State::Snapshot* slot = nullptr;
    for (auto& snap : state.snapshots) {
        if (snap.length == state.length) {
            slot = &snap;
            break;
        }
    }
    if (!slot) {
        if (state.snapshots.size() < kMaxMtpSnapshots) {
            state.snapshots.emplace_back();
            slot = &state.snapshots.back();
        } else {
            slot = &(*std::min_element(state.snapshots.begin(), state.snapshots.end(),
                [](const State::Snapshot& a, const State::Snapshot& b) { return a.length < b.length; }));
        }
    }
    slot->length = state.length;
    slot->lastHidden.resize(static_cast<size_t>(hcHidden_));
    ctx.memcpy_d2h(slot->lastHidden.data(), state.lastHidden.data(),
                   slot->lastHidden.size() * sizeof(bf16));
    if (state.draft && state.draft->cache.indexer_k_tail_only && state.draft->cache.indexer_k.valid()) {
        slot->indexerKTail.resize(8u * 128u);
        ctx.memcpy_d2h(slot->indexerKTail.data(), state.draft->cache.indexer_k.data(),
                       slot->indexerKTail.size() * sizeof(bf16));
    } else {
        slot->indexerKTail.clear();
    }
}
bool Qwen4ExpMtpRuntime::RestoreSnapshot(State& state, int targetLen) {
    WaitPendingL0Capture();
    WaitPendingL0Rollback();
    if (draft) draft->FlushAsyncL0Kv();
    state.syclQueueIdleAfterTail = false;
    if (targetLen == 0) {
        state.length = 0;
        state.maxValidDraftLength = 0;
        state.valid = true;
        state.suspendedLastHidden.clear();
        if (state.draft) {
            state.draft->cache.num_compressed_blocks = 0;
            if (state.gpuSuspended) {
                state.draft->suspended_indexer_k_tail.clear();
                state.draft->suspended_indexer_compressed_k.clear();
                state.draft->suspended_k.clear();
                state.draft->suspended_v.clear();
                state.draft->suspended_indexer_k.clear();
                state.draft->suspended_token_count = 0;
            } else {
                if (state.draft->cache.kv_stream_enabled) {
                    ops::qsa_kv_stream_reset(ctx, state.draft->cache.kv_stream_map);
                }
                if (state.draft->cache.indexer_k_tail_only && state.draft->cache.indexer_k.valid()) {
                    ctx.queue().memset(state.draft->cache.indexer_k.data(), 0,
                                       state.draft->cache.indexer_k.size_bytes());
                }
            }
        }
        state.snapshots.clear();
        return true;
    }
    if (state.valid && targetLen == state.length) {
        return true;
    }
    if (targetLen < 0 || targetLen > state.maxValidDraftLength ||
        targetLen > capacity || !state.draft || state.gpuSuspended || !state.lastHidden.valid()) {
        state.length = targetLen;
        state.valid = false;
        return false;
    }
    const State::Snapshot* found = nullptr;
    for (const auto& snap : state.snapshots) {
        if (snap.length == targetLen && snap.lastHidden.size() == static_cast<size_t>(hcHidden_)) {
            found = &snap;
            break;
        }
    }
    if (!found) {
        state.length = targetLen;
        state.valid = false;
        return false;
    }
    ctx.memcpy_h2d(state.lastHidden.data(), found->lastHidden.data(),
                   found->lastHidden.size() * sizeof(bf16));
    if (state.draft->cache.indexer_k_tail_only && !found->indexerKTail.empty() &&
        state.draft->cache.indexer_k.valid()) {
        ctx.memcpy_h2d(state.draft->cache.indexer_k.data(), found->indexerKTail.data(),
                       found->indexerKTail.size() * sizeof(bf16));
    }
    const int draftKvTokens = std::max(0, targetLen - 1);
    state.draft->cache.num_compressed_blocks = draftKvTokens / 4;
    if (state.draft->cache.kv_stream_enabled) {
        ops::qsa_kv_stream_truncate(ctx, state.draft->cache.kv_stream_map, draftKvTokens);
    }
    state.length = targetLen;
    state.maxValidDraftLength = targetLen;
    state.valid = true;
    state.snapshots.erase(
        std::remove_if(state.snapshots.begin(), state.snapshots.end(),
                       [targetLen](const State::Snapshot& s) { return s.length > targetLen; }),
        state.snapshots.end());
    return true;
}
void Qwen4ExpMtpRuntime::AfterForward(State& state, int start, const std::vector<int>& tokens) {
    WaitPendingL0Capture();
    WaitPendingL0Rollback();
    if (draft) draft->FlushAsyncL0Kv();
    state.syclQueueIdleAfterTail = false;
    if (!state.valid || state.length != start) { state.valid = false; return; }
    const size_t count = tokens.size();
    if (start < 0 || int64_t(start) + int64_t(count) > int64_t(capacity)) {
        state.valid = false;
        state.length = start + int(count);
        return;
    }
    if (state.draft && state.draft->cache.kv_stream_enabled) {
        draft->EnsureKvHostCapacity(*state.draft, start + int(count));
    }
    static const bool s_batch_catchup = aila::env::read_flag("AILA_Q4E_MTP_BATCH_CATCHUP", true);
    const size_t capRows = static_cast<size_t>(std::max<int64_t>(1, hiddenRows.shape(0)));
    const size_t hcStride = static_cast<size_t>(hcHidden_);
    if (start) draft->Step(*state.draft, state.lastHidden.data_as<bf16>(), tokens.front(), start - 1, true);
    for (size_t base = 0; base < count; base += capRows) {
        const size_t slice = std::min(capRows, count - base);
        ctx.queue().memcpy(hiddenRows.data(),
                           target.buf_.hidden4.data_as<bf16>() + base * hcStride,
                           slice * hcStride * sizeof(bf16));
        const size_t stepEnd = std::min(slice, count - 1 - base);
        if (s_batch_catchup && stepEnd > 1) {
            draft->StepBatchKvOnly(*state.draft, hiddenRows.data_as<bf16>(),
                                   tokens.data() + base + 1, static_cast<int>(stepEnd),
                                   start + static_cast<int>(base));
        } else {
            for (size_t r = 0; r < stepEnd; ++r) {
                draft->Step(*state.draft, hiddenRows.data_as<bf16>() + r * hcStride,
                            tokens[base + r + 1], start + int(base + r), true);
            }
        }
        if (base + slice == count) {
            ctx.queue().memcpy(state.lastHidden.data(),
                               hiddenRows.data_as<bf16>() + (slice - 1) * hcStride,
                               hcStride * sizeof(bf16));
        }
    }
    state.length = start + int(count);
    state.maxValidDraftLength = state.length;
}
std::array<ops::GreedyResult, 4> Qwen4ExpMtpRuntime::Select(int rows) {
    ops::GreedyResult* dst = greedyResultHost ? greedyResultHost : greedyResult.data_as<ops::GreedyResult>();
    sycl::event ev = ops::greedy_bf16(ctx, target.buf_.logits.data_as<bf16>(), target.vocab_size(),
        greedyPartials.data_as<ops::GreedyResult>(), dst, rows);
    std::array<ops::GreedyResult, 4> result{};
    if (greedyResultHost) {
        ev.wait_and_throw();
        for (int r = 0; r < rows; ++r) result[r] = greedyResultHost[r];
    } else {
        ctx.memcpy_d2h(result.data(), greedyResult.data(), rows * sizeof(result[0]));
    }
    for (int r = 0; r < rows; ++r)
        if (result[r].nonfinite || result[r].index < 0 || result[r].index >= target.vocab_size())
            throw std::runtime_error("MTP nonfinite/invalid greedy logits");
    return result;
}
void Qwen4ExpMtpRuntime::BindRecurrentCheckpoint(Qwen4ExpBnb4Backend::Session& s,
                                                RecurrentCheckpointPtrs& ptrs) {
    if (static_cast<int>(s.layerCaches_.size()) != numLayers_)
        throw std::runtime_error("MTP recurrent checkpoint layer count changed");
    const size_t stateBytes = static_cast<size_t>(stateFloats_) * sizeof(float);
    const size_t convBytes = static_cast<size_t>(convFloats_) * sizeof(float);
    const size_t pleBytes = static_cast<size_t>(pleFloats_) * sizeof(float);
    ptrs = RecurrentCheckpointPtrs{};
    int linear = 0;
    for (size_t l = 0; l < s.layerCaches_.size(); ++l) {
        auto& c = s.layerCaches_[l];
        if (!c.linear_state.valid()) continue;
        if (linear >= numLinearLayers_ || !c.linear_conv_state.valid() ||
            c.linear_state.size_bytes() != stateBytes ||
            c.linear_conv_state.size_bytes() != convBytes) {
            throw std::runtime_error("MTP recurrent checkpoint geometry changed");
        }
        ptrs.linear_state[linear] = c.linear_state.data_as<float>();
        ptrs.linear_conv[linear] = c.linear_conv_state.data_as<float>();
        ptrs.conv_heads[linear] = convHeads[l] % 3;
        ++linear;
    }
    if (linear != numLinearLayers_ ||
        s.ple_state_.conv_state.size_bytes() != pleBytes) {
        throw std::runtime_error("MTP recurrent checkpoint geometry changed");
    }
    ptrs.ple_conv = s.ple_state_.conv_state.data_as<float>();
    ptrs.ple_head = pleHead % 9;
}

void Qwen4ExpMtpRuntime::SubmitRecurrentCheckpoint(const RecurrentCheckpointPtrs& ptrs,
                                                   bool capture, int keepPleRows,
                                                   bool skipLinearState) {
    using vec4 = sycl::vec<float, 4>;
    float* ckpt = checkpoint.data_as<float>();
    const int n_linear = numLinearLayers_;
    const int state_chunks = stateChunks_;
    const int conv_chunks = convChunks_;
    const int layer_chunks = layerChunks_;
    const int hc_hidden = hcHidden_;
    if (!capture && skipLinearState) {
        const int total_chunks = convRecurrentChunks_;
        const size_t global_sz = static_cast<size_t>((total_chunks + 255) / 256) * 256u;
        ctx.queue().submit([&](sycl::handler& cgh) {
            cgh.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(global_sz),
                                  sycl::range<1>(256)),
                [=](sycl::nd_item<1> item) {
                    const int idx = static_cast<int>(item.get_global_id(0));
                    if (idx >= total_chunks) return;
                    float* layer_ptr = nullptr;
                    const float* ckpt_ptr = nullptr;
                    if (idx < n_linear * conv_chunks) {
                        const int l = idx / conv_chunks;
                        const int rem = idx - l * conv_chunks;
                        layer_ptr = ptrs.linear_conv[l] + static_cast<size_t>(rem) * 4;
                        ckpt_ptr = ckpt + static_cast<size_t>(l * layer_chunks + state_chunks + rem) * 4;
                    } else {
                        const int ple_rem = idx - n_linear * conv_chunks;
                        const int ple_row = (ple_rem * 4) / hc_hidden;
                        const int rel_row = (ple_row - ptrs.ple_head + 9) % 9;
                        if (rel_row < keepPleRows) return;
                        layer_ptr = ptrs.ple_conv + static_cast<size_t>(ple_rem) * 4;
                        ckpt_ptr = ckpt + static_cast<size_t>(n_linear * layer_chunks + ple_rem) * 4;
                    }
                    *reinterpret_cast<vec4*>(layer_ptr) = *reinterpret_cast<const vec4*>(ckpt_ptr);
                });
        });
        return;
    }
    const int total_chunks = recurrentChunks_;
    const size_t global_sz = static_cast<size_t>((total_chunks + 255) / 256) * 256u;
    ctx.queue().submit([&](sycl::handler& cgh) {
        cgh.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(global_sz),
                              sycl::range<1>(256)),
            [=](sycl::nd_item<1> item) {
                const int idx = static_cast<int>(item.get_global_id(0));
                if (idx >= total_chunks) return;
                float* layer_ptr = nullptr;
                if (idx < n_linear * layer_chunks) {
                    const int l = idx / layer_chunks;
                    const int rem = idx - l * layer_chunks;
                    layer_ptr = rem < state_chunks
                        ? ptrs.linear_state[l] + static_cast<size_t>(rem) * 4
                        : ptrs.linear_conv[l] + static_cast<size_t>(rem - state_chunks) * 4;
                } else {
                    const int ple_rem = idx - n_linear * layer_chunks;
                    if (!capture) {
                        const int ple_row = (ple_rem * 4) / hc_hidden;
                        const int rel_row = (ple_row - ptrs.ple_head + 9) % 9;
                        if (rel_row < keepPleRows) return;
                    }
                    layer_ptr = ptrs.ple_conv + static_cast<size_t>(ple_rem) * 4;
                }
                float* ckpt_ptr = ckpt + static_cast<size_t>(idx) * 4;
                if (capture) {
                    *reinterpret_cast<vec4*>(ckpt_ptr) =
                        *reinterpret_cast<const vec4*>(layer_ptr);
                } else {
                    *reinterpret_cast<vec4*>(layer_ptr) =
                        *reinterpret_cast<const vec4*>(ckpt_ptr);
                }
            });
    });
}

bool Qwen4ExpMtpRuntime::TrySubmitL0CopyCapture(
    Qwen4ExpBnb4Backend::Session& s, const RecurrentCheckpointPtrs& ptrs) {
    static const bool s_l0_copy_capture = aila::env::read_flag("AILA_Q4E_MTP_L0_COPY_CAPTURE", true);
    if (!s_l0_copy_capture) return false;
    auto& actx = ctx.aurex();
    if (!actx.device_info().has_dedicated_copy_engine) return false;
    if (!l0Capture_) {
        l0Capture_ = std::make_unique<L0CopyCapture>();
        l0Capture_->actx = &actx;
        ze_command_queue_desc_t qd{
            ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC, nullptr,
            actx.copy_ordinal(), 0, 0,
            ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS,
            ZE_COMMAND_QUEUE_PRIORITY_NORMAL};
        if (zeCommandQueueCreate(actx.ze_context(), actx.ze_device(), &qd, &l0Capture_->copy_q) != ZE_RESULT_SUCCESS) {
            l0Capture_.reset();
            return false;
        }
        l0Capture_->events = std::make_unique<aurex::EventPool>(actx, 2, true, false);
    }
    auto& cap = *l0Capture_;
    cap.wait_pending();
    // Ensure any prior async L0 rollback on ordinal 0 has finished writing
    // linear_state / linear_conv_state / ple_conv before ordinal 1 reads them.
    WaitPendingL0Rollback();
    float* ckpt = checkpoint.data_as<float>();
    const bool valid_cl = cap.cl != nullptr &&
        cap.session_id == s.session_instance_id() &&
        cap.session_gen == s.buffer_generation() &&
        cap.ckpt_ptr == ckpt &&
        cap.state_ptr0 == ptrs.linear_state[0] &&
        cap.ple_ptr == ptrs.ple_conv;
    if (!valid_cl) {
        if (cap.cl) {
            (void)zeCommandQueueSynchronize(cap.copy_q, UINT64_MAX);
            (void)zeCommandListDestroy(cap.cl);
            cap.cl = nullptr;
        }
        ze_command_list_desc_t cld{ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC, nullptr, actx.copy_ordinal(), 0};
        if (zeCommandListCreate(actx.ze_context(), actx.ze_device(), &cld, &cap.cl) != ZE_RESULT_SUCCESS) {
            return false;
        }
        const size_t stateBytes = static_cast<size_t>(stateFloats_) * sizeof(float);
        const size_t convBytes = static_cast<size_t>(convFloats_) * sizeof(float);
        const size_t pleBytes = static_cast<size_t>(pleFloats_) * sizeof(float);
        for (int l = 0; l < numLinearLayers_; ++l) {
            float* dst_state = ckpt + static_cast<size_t>(l) * static_cast<size_t>(layerChunks_) * 4u;
            float* dst_conv = dst_state + static_cast<size_t>(stateChunks_) * 4u;
            if (zeCommandListAppendMemoryCopy(cap.cl, dst_state, ptrs.linear_state[l], stateBytes, nullptr, 0, nullptr) != ZE_RESULT_SUCCESS ||
                zeCommandListAppendMemoryCopy(cap.cl, dst_conv, ptrs.linear_conv[l], convBytes, nullptr, 0, nullptr) != ZE_RESULT_SUCCESS) {
                (void)zeCommandListDestroy(cap.cl);
                cap.cl = nullptr;
                return false;
            }
        }
        float* dst_ple = ckpt + static_cast<size_t>(numLinearLayers_) * static_cast<size_t>(layerChunks_) * 4u;
        if (zeCommandListAppendMemoryCopy(cap.cl, dst_ple, ptrs.ple_conv, pleBytes, nullptr, 0, nullptr) != ZE_RESULT_SUCCESS ||
            zeCommandListAppendBarrier(cap.cl, cap.events->event(0), 0, nullptr) != ZE_RESULT_SUCCESS ||
            zeCommandListClose(cap.cl) != ZE_RESULT_SUCCESS) {
            (void)zeCommandListDestroy(cap.cl);
            cap.cl = nullptr;
            return false;
        }
        cap.session_id = s.session_instance_id();
        cap.session_gen = s.buffer_generation();
        cap.ckpt_ptr = ckpt;
        cap.state_ptr0 = ptrs.linear_state[0];
        cap.ple_ptr = ptrs.ple_conv;
    }
    cap.events->reset(0);
    if (zeCommandQueueExecuteCommandLists(cap.copy_q, 1, &cap.cl, nullptr) != ZE_RESULT_SUCCESS) {
        return false;
    }
    cap.pending = true;
    return true;
}

void Qwen4ExpMtpRuntime::WaitPendingL0Capture() {
    if (l0Capture_) {
        l0Capture_->wait_pending();
    }
}

void Qwen4ExpMtpRuntime::WaitPendingL0Rollback() {
    if (l0Rollback_) {
        l0Rollback_->wait_pending();
    }
}

bool Qwen4ExpMtpRuntime::TrySubmitL0Rollback(Qwen4ExpBnb4Backend::Session& s, int emitted) {
    static const bool s_l0_rollback = aila::env::read_flag("AILA_Q4E_MTP_L0_ROLLBACK", true);
    if (!s_l0_rollback || emitted < 1 || emitted > 3) return false;
    if (s.ple_state_.conv_head_dev.valid() || s.graph_gdn_state_enabled_) return false;

    size_t max_gdn_v_dim = 0;
    for (size_t l = 0; l < target.layers_.size(); ++l) {
        const auto& layer = target.layers_[l];
        if (!layer.is_linear) continue;
        if (!ops::supports_default_grouped_linear_delta_fastpath(
                layer.geom.q_heads, layer.geom.v_heads,
                layer.geom.head_k_dim, layer.geom.head_v_dim,
                layer.geom.kernel, layer.geom.conv_rows)) {
            return false;
        }
        max_gdn_v_dim = std::max(max_gdn_v_dim,
                                 static_cast<size_t>(layer.geom.v_heads) * static_cast<size_t>(layer.geom.head_v_dim));
    }
    const size_t per_layer_dummy_elems = 3u * max_gdn_v_dim;
    const size_t total_dummy_bytes = static_cast<size_t>(numLinearLayers_) * per_layer_dummy_elems * sizeof(bf16);
    if (!target.buf_.logits.valid() || target.buf_.logits.size_bytes() < total_dummy_bytes) {
        return false;
    }

    RecurrentCheckpointPtrs ptrs{};
    BindRecurrentCheckpoint(s, ptrs);
    auto& actx = ctx.aurex();
    if (!l0Rollback_) {
        l0Rollback_ = std::make_unique<L0RollbackCache>();
        l0Rollback_->actx = &actx;
        ze_host_mem_alloc_desc_t hdesc{ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC, nullptr, 0};
        ze_device_mem_alloc_desc_t mdesc{ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC, nullptr, 0, 0};
        const size_t hbytes = static_cast<size_t>(kMaxMtpLinearLayers) * sizeof(int);
        if (zeMemAllocHost(actx.ze_context(), &hdesc, hbytes, 64,
                           reinterpret_cast<void**>(&l0Rollback_->h_conv_heads)) != ZE_RESULT_SUCCESS ||
            zeMemAllocDevice(actx.ze_context(), &mdesc, hbytes, 64, actx.ze_device(),
                             reinterpret_cast<void**>(&l0Rollback_->d_conv_heads)) != ZE_RESULT_SUCCESS) {
            l0Rollback_.reset();
            return false;
        }
        l0Rollback_->events = std::make_unique<aurex::EventPool>(actx, 2, true, false);
    }
    auto& rb = *l0Rollback_;
    float* ckpt = checkpoint.data_as<float>();
    bf16* dummy_base = target.buf_.logits.data_as<bf16>();
    const bool valid_cache =
        rb.session_id == s.session_instance_id() &&
        rb.session_gen == s.buffer_generation() &&
        rb.ckpt_ptr == ckpt &&
        rb.lin_in_ptr == linearInputs.data() &&
        rb.state_ptr0 == ptrs.linear_state[0] &&
        rb.ple_ptr == ptrs.ple_conv &&
        rb.dummy_out_ptr == dummy_base &&
        rb.ple_row_cl[0] != nullptr;
    if (!valid_cache) {
        rb.destroy_cls();
        ze_command_list_desc_t cld{ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC, nullptr, actx.compute_ordinal(), 0};
        const size_t pleRowBytes = static_cast<size_t>(hcHidden_) * sizeof(float);
        const float* ckpt_ple = ckpt + static_cast<size_t>(numLinearLayers_) * static_cast<size_t>(layerChunks_) * 4u;
        for (int r = 0; r < 9; ++r) {
            if (zeCommandListCreate(actx.ze_context(), actx.ze_device(), &cld, &rb.ple_row_cl[r]) != ZE_RESULT_SUCCESS ||
                zeCommandListAppendMemoryCopy(
                    rb.ple_row_cl[r],
                    ptrs.ple_conv + static_cast<size_t>(r) * static_cast<size_t>(hcHidden_),
                    ckpt_ple + static_cast<size_t>(r) * static_cast<size_t>(hcHidden_),
                    pleRowBytes, nullptr, 0, nullptr) != ZE_RESULT_SUCCESS ||
                zeCommandListClose(rb.ple_row_cl[r]) != ZE_RESULT_SUCCESS) {
                rb.destroy_cls();
                return false;
            }
        }
        if (zeCommandListCreate(actx.ze_context(), actx.ze_device(), &cld, &rb.signal_cl) != ZE_RESULT_SUCCESS ||
            zeCommandListAppendBarrier(rb.signal_cl, rb.events->event(0), 0, nullptr) != ZE_RESULT_SUCCESS ||
            zeCommandListClose(rb.signal_cl) != ZE_RESULT_SUCCESS) {
            rb.destroy_cls();
            return false;
        }
        rb.session_id = s.session_instance_id();
        rb.session_gen = s.buffer_generation();
        rb.ckpt_ptr = ckpt;
        rb.lin_in_ptr = linearInputs.data();
        rb.state_ptr0 = ptrs.linear_state[0];
        rb.ple_ptr = ptrs.ple_conv;
        rb.dummy_out_ptr = dummy_base;
    }

    ze_command_list_handle_t& gcl = rb.gdn_cl[emitted - 1];
    if (!gcl) {
        ze_command_list_desc_t cld{ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC, nullptr, actx.compute_ordinal(), 0};
        if (zeCommandListCreate(actx.ze_context(), actx.ze_device(), &cld, &gcl) != ZE_RESULT_SUCCESS) {
            gcl = nullptr;
            return false;
        }
        const size_t convBytes = static_cast<size_t>(convFloats_) * sizeof(float);
        const size_t headBytes = static_cast<size_t>(numLinearLayers_) * sizeof(int);
        if (zeCommandListAppendMemoryCopy(gcl, rb.d_conv_heads, rb.h_conv_heads, headBytes, nullptr, 0, nullptr) != ZE_RESULT_SUCCESS) {
            (void)zeCommandListDestroy(gcl); gcl = nullptr; return false;
        }
        for (int li = 0; li < numLinearLayers_; ++li) {
            const float* src_conv = ckpt + static_cast<size_t>(li * layerChunks_ + stateChunks_) * 4u;
            if (zeCommandListAppendMemoryCopy(gcl, ptrs.linear_conv[li], src_conv, convBytes, nullptr, 0, nullptr) != ZE_RESULT_SUCCESS) {
                (void)zeCommandListDestroy(gcl); gcl = nullptr; return false;
            }
        }
        if (zeCommandListAppendBarrier(gcl, nullptr, 0, nullptr) != ZE_RESULT_SUCCESS) {
            (void)zeCommandListDestroy(gcl); gcl = nullptr; return false;
        }
        int li = 0;
        for (size_t l = 0; l < target.layers_.size(); ++l) {
            const auto& layer = target.layers_[l];
            if (!layer.is_linear) continue;
            const float* ckpt_state = ckpt + static_cast<size_t>(li) * static_cast<size_t>(layerChunks_) * 4u;
            const bf16* lin_in = linearInputs.data_as<bf16>() + l * 4u * static_cast<size_t>(linearAllDim_);
            bf16* dummy_out = dummy_base + static_cast<size_t>(li) * per_layer_dummy_elems;
            if (emitted == 1) {
                aurex::detail::append_gdn_decode_esimd_bf16_l0(
                    actx, gcl, lin_in,
                    layer.linear_conv1d_weight->data_as<bf16>(),
                    layer.linear_norm_weight->data_as<float>(),
                    layer.linear_A_log->data_as<float>(),
                    layer.linear_dt_bias->data_as<bf16>(),
                    ptrs.linear_state[li], ptrs.linear_conv[li], dummy_out,
                    0, &rb.d_conv_heads[li],
                    layer.geom.q_heads, layer.geom.v_heads,
                    layer.geom.eps, layer.geom.scale,
                    /*sigmoid_gate=*/true, /*commit_history=*/true,
                    /*state_in=*/ckpt_state);
            } else if (emitted == 2) {
                aurex::detail::append_gdn_decode_2step_esimd_bf16_l0(
                    actx, gcl, lin_in,
                    layer.linear_conv1d_weight->data_as<bf16>(),
                    layer.linear_norm_weight->data_as<float>(),
                    layer.linear_A_log->data_as<float>(),
                    layer.linear_dt_bias->data_as<bf16>(),
                    ptrs.linear_state[li], ptrs.linear_conv[li], dummy_out,
                    0, &rb.d_conv_heads[li],
                    layer.geom.q_heads, layer.geom.v_heads,
                    layer.geom.eps, layer.geom.scale,
                    /*sigmoid_gate=*/true, /*commit_history=*/true,
                    /*state_in=*/ckpt_state);
            } else {
                aurex::detail::append_gdn_decode_3step_esimd_bf16_l0(
                    actx, gcl, lin_in,
                    layer.linear_conv1d_weight->data_as<bf16>(),
                    layer.linear_norm_weight->data_as<float>(),
                    layer.linear_A_log->data_as<float>(),
                    layer.linear_dt_bias->data_as<bf16>(),
                    ptrs.linear_state[li], ptrs.linear_conv[li], dummy_out,
                    0, &rb.d_conv_heads[li],
                    layer.geom.q_heads, layer.geom.v_heads,
                    layer.geom.eps, layer.geom.scale,
                    /*sigmoid_gate=*/true, /*commit_history=*/true,
                    /*state_in=*/ckpt_state);
            }
            ++li;
        }
        if (zeCommandListAppendBarrier(gcl, nullptr, 0, nullptr) != ZE_RESULT_SUCCESS ||
            zeCommandListClose(gcl) != ZE_RESULT_SUCCESS) {
            (void)zeCommandListDestroy(gcl); gcl = nullptr; return false;
        }
    }

    // Update host-side session rollback metadata (identical to Restore + GDN loop).
    s.InvalidateMtpRestoreState();
    int li = 0;
    for (size_t l = 0; l < s.layerCaches_.size(); ++l) {
        auto& c = s.layerCaches_[l];
        if (target.layers_[l].is_linear) {
            rb.h_conv_heads[li++] = convHeads[l] % 3;
            c.linear_conv_head = (convHeads[l] + emitted) % 3;
            c.device_state_dirty = true;
            if (c.linear_conv_head_dev != nullptr) {
                c.linear_conv_head_device_authority = false;
                c.linear_conv_head_device_synced = false;
            }
        } else {
            if (c.indexer_k_tail_only) {
                c.num_compressed_blocks = std::min(c.num_compressed_blocks, (length + emitted) / 4);
            } else {
                c.num_compressed_blocks = blocks[l];
            }
        }
    }
    s.ple_state_.prev_tokens = pleTokens;
    s.ple_state_.conv_head = (pleHead + emitted) % 9;

    ze_command_list_handle_t batch[11]{};
    uint32_t batch_n = 0;
    batch[batch_n++] = gcl;
    for (int k = emitted; k < 9; ++k) {
        batch[batch_n++] = rb.ple_row_cl[(pleHead + k) % 9];
    }
    batch[batch_n++] = rb.signal_cl;
    rb.events->reset(0);
    if (zeCommandQueueExecuteCommandLists(actx.ze_compute_queue(), batch_n, batch, nullptr) != ZE_RESULT_SUCCESS) {
        return false;
    }
    rb.pending = true;
    return true;
}

bool Qwen4ExpMtpRuntime::Capture(Qwen4ExpBnb4Backend::Session& s, bool syclAlreadyIdle) {
    length = s.currentLength_; noMiss = s.consecutive_no_miss_layers_;
    pleTokens = s.ple_state_.prev_tokens; pleHead = s.ple_state_.conv_head;
    const bool has_dev_heads = s.ple_state_.conv_head_dev.valid() || s.graph_gdn_state_enabled_;
    if (s.ple_state_.conv_head_dev.valid()) {
        ctx.memcpy_d2h(&pleHead, s.ple_state_.conv_head_dev.data(),
                       sizeof(pleHead));
    }
    target.SynchronizeGdnDeviceHeadsToHost(ctx, s);
    for (size_t l = 0; l < s.layerCaches_.size(); ++l) {
        auto& c = s.layerCaches_[l]; convHeads[l] = c.linear_conv_head; blocks[l] = c.num_compressed_blocks;
    }
    RecurrentCheckpointPtrs ptrs{};
    BindRecurrentCheckpoint(s, ptrs);
    if (syclAlreadyIdle && !has_dev_heads && TrySubmitL0CopyCapture(s, ptrs)) {
        return true;
    }
    SubmitRecurrentCheckpoint(ptrs, true);
    return false;
}
void Qwen4ExpMtpRuntime::Restore(Qwen4ExpBnb4Backend::Session& s, int keepPleRows,
                                 bool skipLinearState, bool publishGdnHeads) {
    // Roll back a rejected verification window without treating it as a new
    // session generation. The dedicated epoch rejects prefetch tickets that
    // were prepared against the speculative target state.
    s.InvalidateMtpRestoreState();
    for (size_t l = 0; l < s.layerCaches_.size(); ++l) {
        auto& c = s.layerCaches_[l]; c.linear_conv_head = convHeads[l];
        if (c.indexer_k_tail_only) {
            c.num_compressed_blocks = std::min(c.num_compressed_blocks, (length + keepPleRows) / 4);
        } else {
            c.num_compressed_blocks = blocks[l];
        }
        if (c.linear_state.valid()) c.device_state_dirty = true;
    }
    RecurrentCheckpointPtrs ptrs{};
    BindRecurrentCheckpoint(s, ptrs);
    SubmitRecurrentCheckpoint(ptrs, false, keepPleRows, skipLinearState);
    if (publishGdnHeads) {
        target.PublishGdnHostHeadsToDevice(ctx, s);
    }
    s.ple_state_.prev_tokens = pleTokens; s.ple_state_.conv_head = pleHead;
    if (publishGdnHeads && s.ple_state_.conv_head_dev.valid()) {
        ctx.memcpy_h2d(s.ple_state_.conv_head_dev.data(), &pleHead,
                       sizeof(pleHead));
    }
    s.currentLength_ = length; s.consecutive_no_miss_layers_ = noMiss;
}
aila::inference::DecodeWindowResult Qwen4ExpMtpRuntime::ForwardWindow(
    Qwen4ExpBnb4Backend::Session& s, State& state, int pending,
    const aila::inference::DecodeWindowSelector& acceptFirst, int maxWidth,
    const aila::inference::SamplingInput* sampling) {
    static const bool s_work_summary = aila::env::read_flag("AILA_Q4E_WORK_SUMMARY", false);
    const auto read_margin_threshold = [](const char* name) {
        const std::string raw = aila::env::read_string(name, "");
        return raw.empty() ? -1.0f : std::strtof(raw.c_str(), nullptr);
    };
    static const float s_margin_th1 = read_margin_threshold("AILA_Q4E_MTP_MARGIN_TH1");
    static const float s_margin_th2 = read_margin_threshold("AILA_Q4E_MTP_MARGIN_TH2");
    static const float s_verify_margin_th2 = read_margin_threshold("AILA_Q4E_MTP_VERIFY_MARGIN_TH2");
    static const float s_verify_margin_th3 = read_margin_threshold("AILA_Q4E_MTP_VERIFY_MARGIN_TH3");
    const bool do_sample = sampling != nullptr && sampling->config.do_sample &&
        !sampling->config.has_penalties() &&
        ops::can_use_device_sampling(target.vocab_size(), sampling->config);
    const bool apply_margin_gates = target.cold_epoch_enabled_ && !do_sample;
    using Clock = std::chrono::steady_clock;
    const auto t0 = s_work_summary ? Clock::now() : Clock::time_point{};
    const int start = s.CurrentLength();
    const int reqWidth = maxWidth > 0 ? maxWidth : configuredWidth;
    int width = std::clamp(reqWidth, 2, std::min(4, capacity - start));
    if (state.draft && state.draft->cache.kv_stream_enabled) {
        draft->EnsureKvHostCapacity(*state.draft, start + width);
    }
    const auto allocations = ctx.device_allocation_count();
    struct CaptureHook {
        Qwen4ExpMtpRuntime* self;
        Qwen4ExpBnb4Backend::Session* session;
        bool captured = false;
        bool used_l0_copy = false;
        static void Run(void* p) {
            auto* h = static_cast<CaptureHook*>(p);
            if (!h->captured) {
                // Inside TryStepL0, ctx.queue() is already idle (synced before submitting draft_cl),
                // so Capture can safely launch on L0 Main Copy Engine (ordinal 1) in true hardware
                // parallel with draft_cl on Compute Engine (ordinal 0).
                h->used_l0_copy = h->self->Capture(*h->session, /*syclAlreadyIdle=*/true);
                h->captured = true;
            }
        }
    } captureHook{this, &s, false, false};

    const int vocab = target.vocab_size();
    const std::vector<int>* banned = (sampling && sampling->bannedTokenIds && !sampling->bannedTokenIds->empty())
        ? sampling->bannedTokenIds : nullptr;
    const float inv_temp = do_sample ? (1.0f / std::max(sampling->config.temperature, 1e-6f)) : 1.0f;
    const int eff_k = do_sample
        ? ((sampling->config.top_k <= 0 || sampling->config.top_k > vocab) ? vocab : sampling->config.top_k)
        : 1;
    const float top_p = do_sample ? std::clamp(sampling->config.top_p, 1e-6f, 1.0f) : 1.0f;
    std::uniform_real_distribution<float> uniform(0.0f, 1.0f);

    std::array<int, 4> proposal{};
    proposal[0] = pending;
    int l0DraftArgmax = -1;
    float l0DraftMargin = -1.0f;
    const bool useL0DraftArgmax = (!do_sample && !banned);
    const bool entrySyclIdle = state.syclQueueIdleAfterTail;
    state.syclQueueIdleAfterTail = false;
    draft->Step(*state.draft, state.lastHidden.data_as<bf16>(), proposal[0], start - 1, false,
                &CaptureHook::Run, &captureHook,
                useL0DraftArgmax ? &l0DraftArgmax : nullptr,
                useL0DraftArgmax ? &l0DraftMargin : nullptr,
                entrySyclIdle);
    bool allDraftL0 = draft->LastStepUsedL0();
    if (allDraftL0 && l0Rollback_) l0Rollback_->pending = false;
    float margin1 = -1.0f;
    float margin2 = -1.0f;
    float margin3 = -1.0f;
    if (banned) {
        ops::mask_banned_logits_bf16(ctx, target.buf_.logits, 1, vocab, *banned);
    }
    if (do_sample) {
        const float u1 = uniform(sampling->rng);
        aurex::sample_topk_topp_bf16(
            ctx.aurex(), target.buf_.logits.data_as<bf16>(), vocab,
            inv_temp, eff_k, top_p, u1, sampleIdsHost_,
            draftTopkIdsHost_, draftTopkProbsHost_).wait_and_throw();
        proposal[1] = sampleIdsHost_[0];
        if (proposal[1] < 0 || proposal[1] >= vocab)
            throw std::runtime_error("MTP sampled invalid draft token");
    } else if (useL0DraftArgmax && l0DraftArgmax >= 0 && l0DraftArgmax < vocab) {
        proposal[1] = l0DraftArgmax;
        margin1 = l0DraftMargin;
    } else {
        const ops::GreedyResult sel1 = Select(1)[0];
        proposal[1] = sel1.index;
        margin1 = ops::greedy_margin(sel1);
    }
    const int savedDraftBlocksAfterStep1 = state.draft->cache.num_compressed_blocks;
    if (apply_margin_gates && width >= 3 && s_margin_th1 > 0.0f && margin1 < s_margin_th1) width = 2;
    for (int d = 2; d < width; ++d) {
        int l0ArgD = -1;
        float l0MarginD = -1.0f;
        draft->Step(*state.draft, target.buf_.hidden4.data_as<bf16>(), proposal[d - 1], start + d - 2, false,
                    nullptr, nullptr,
                    useL0DraftArgmax ? &l0ArgD : nullptr,
                    useL0DraftArgmax ? &l0MarginD : nullptr,
                    allDraftL0);
        allDraftL0 = allDraftL0 && draft->LastStepUsedL0();
        if (banned) {
            ops::mask_banned_logits_bf16(ctx, target.buf_.logits, 1, vocab, *banned);
        }
        if (do_sample) {
            const float uD = uniform(sampling->rng);
            aurex::sample_topk_topp_bf16(
                ctx.aurex(), target.buf_.logits.data_as<bf16>(), vocab,
                inv_temp, eff_k, top_p, uD, sampleIdsHost_,
                draftTopkIdsHost_ + static_cast<size_t>(d - 1) * 64u,
                draftTopkProbsHost_ + static_cast<size_t>(d - 1) * 64u).wait_and_throw();
            proposal[d] = sampleIdsHost_[0];
            if (proposal[d] < 0 || proposal[d] >= vocab)
                throw std::runtime_error("MTP sampled invalid draft token");
        } else {
            float mD = -1.0f;
            if (useL0DraftArgmax && l0ArgD >= 0 && l0ArgD < vocab) {
                proposal[d] = l0ArgD;
                mD = l0MarginD;
            } else {
                const ops::GreedyResult selD = Select(1)[0];
                proposal[d] = selD.index;
                mD = ops::greedy_margin(selD);
            }
            if (d == 2) {
                margin2 = mD;
                if (apply_margin_gates && width >= 4 && s_margin_th2 > 0.0f && margin2 < s_margin_th2) width = 3;
            }
            if (d == 3) margin3 = mD;
        }
    }
    if (apply_margin_gates && width == 3 && s_verify_margin_th2 > 0.0f && margin2 >= 0.0f && margin2 < s_verify_margin_th2) width = 2;
    if (apply_margin_gates && width == 4 && s_verify_margin_th3 > 0.0f && margin3 >= 0.0f && margin3 < s_verify_margin_th3) width = 3;
    if (!captureHook.captured) {
        captureHook.used_l0_copy = Capture(s, /*syclAlreadyIdle=*/false);
    }
    WaitPendingL0Capture();
    const auto t_draft = s_work_summary ? Clock::now() : Clock::time_point{};
    struct DeferSwapGuard {
        Qwen4ExpBnb4Backend& backend;
        Context& ctx;
        DeferSwapGuard(Qwen4ExpBnb4Backend& b, Context& c) : backend(b), ctx(c) {
            backend.defer_adaptive_swap_to_caller_ = true;
        }
        ~DeferSwapGuard() {
            backend.defer_adaptive_swap_to_caller_ = false;
            try { backend.RunPendingAdaptiveSwap(ctx); } catch (...) {}
        }
    } deferSwapGuard(target, ctx);
    {
        struct CaptureInputs {
            Qwen4ExpBnb4Backend& b;
            ~CaptureInputs() {
                b.verification_linear_inputs_for_test_ = nullptr;
                b.mtp_sycl_idle_for_l0_ = false;
            }
        } captureInputs{target};
        target.verification_linear_inputs_for_test_ = linearInputs.data_as<bf16>();
        target.mtp_sycl_idle_for_l0_ = (captureHook.used_l0_copy && allDraftL0 && !do_sample && !banned);
        ForwardOptions options{SnapshotPolicy::None, true}; options.decode_verification = true;
        options.host_token_ids = proposal.data();
        target.ForwardImpl(ctx, s, ids.data_as<int>(), width, false, options);
    }
    const auto t_verify = s_work_summary ? Clock::now() : Clock::time_point{};
    std::array<int, 4> finalTokens{};
    int emitted = 1;
    bool kvOnlyPreSubmitted = false;
    const size_t hcStride = static_cast<size_t>(hcHidden_);
    if (banned) {
        ops::mask_banned_logits_bf16(ctx, target.buf_.logits, width, vocab, *banned);
    }
    if (do_sample) {
        ctx.queue().memcpy(hiddenRows.data(), target.buf_.hidden4.data(),
                           size_t(width) * hcStride * sizeof(bf16));
        std::array<float, 4> u_target{};
        for (int r = 0; r < width; ++r) u_target[r] = uniform(sampling->rng);
        sycl::event verifySampleEv = aurex::sample_topk_topp_rows_bf16(
            ctx.aurex(), target.buf_.logits.data_as<bf16>(), width, vocab,
            inv_temp, eff_k, top_p, u_target.data(),
            sampleIdsHost_, targetTopkIdsHost_, targetTopkProbsHost_);
        try {
            (void)verifySampleEv.get_info<sycl::info::event::command_execution_status>();
        } catch (...) {}
        state.draft->cache.num_compressed_blocks = savedDraftBlocksAfterStep1;
        draft->Step(*state.draft, hiddenRows.data_as<bf16>(), proposal[1], start, true);
        kvOnlyPreSubmitted = true;
        try {
            (void)ctx.queue().ext_oneapi_submit_barrier()
                .get_info<sycl::info::event::command_execution_status>();
        } catch (...) {}
        target.RunPendingAdaptiveSwap(ctx);
        verifySampleEv.wait_and_throw();

        // Exact lossless speculative rejection sampling (Leviathan et al. 2023):
        // accept draft token x with prob min(1, p_target(x) / p_draft(x));
        // on reject, draw from exact normalized residual max(0, p_target - p_draft).
        for (int d = 1; d < width; ++d) {
            const int r = d - 1;
            const int x = proposal[d];
            const int32_t* t_ids = targetTopkIdsHost_ + static_cast<size_t>(r) * static_cast<size_t>(eff_k);
            const float* t_probs = targetTopkProbsHost_ + static_cast<size_t>(r) * static_cast<size_t>(eff_k);
            const int32_t* d_ids = draftTopkIdsHost_ + static_cast<size_t>(r) * 64u;
            const float* d_probs = draftTopkProbsHost_ + static_cast<size_t>(r) * 64u;

            float p_x = 0.0f;
            for (int i = 0; i < eff_k; ++i) {
                if (t_ids[i] == x) { p_x = t_probs[i]; break; }
            }
            float q_x = 0.0f;
            for (int i = 0; i < eff_k; ++i) {
                if (d_ids[i] == x) { q_x = d_probs[i]; break; }
            }
            const float alpha = (q_x > 0.0f) ? std::min(1.0f, p_x / q_x) : 0.0f;
            const float u_acc = uniform(sampling->rng);
            if (u_acc <= alpha) {
                finalTokens[r] = x;
                if (acceptFirst(x)) {
                    emitted = d + 1;
                } else {
                    break;
                }
            } else {
                float res_probs[64]{};
                float res_sum = 0.0f;
                for (int i = 0; i < eff_k; ++i) {
                    const int id = t_ids[i];
                    const float pv = (id >= 0) ? t_probs[i] : 0.0f;
                    float qv = 0.0f;
                    if (id >= 0 && pv > 0.0f) {
                        for (int j = 0; j < eff_k; ++j) {
                            if (d_ids[j] == id) { qv = d_probs[j]; break; }
                        }
                    }
                    const float rv = std::max(0.0f, pv - qv);
                    res_probs[i] = rv;
                    res_sum += rv;
                }
                int chosen = sampleIdsHost_[r];
                if (res_sum > 1e-12f) {
                    const float u_res = uniform(sampling->rng) * res_sum;
                    float cdf = 0.0f;
                    for (int i = 0; i < eff_k; ++i) {
                        if (res_probs[i] <= 0.0f) continue;
                        cdf += res_probs[i];
                        chosen = t_ids[i];
                        if (u_res <= cdf) break;
                    }
                }
                finalTokens[r] = chosen;
                break;
            }
        }
        if (emitted == width) {
            finalTokens[width - 1] = sampleIdsHost_[width - 1];
        }
        for (int r = 0; r < emitted; ++r) {
            if (finalTokens[r] < 0 || finalTokens[r] >= vocab)
                throw std::runtime_error("MTP sampled invalid target token");
        }
    } else {
        std::array<ops::GreedyResult, 4> selected{};
        if (!banned && target.last_l0_argmax_rows_ == width) {
            for (int r = 0; r < width; ++r) {
                const auto& lr = target.last_l0_argmax_[static_cast<size_t>(r)];
                if (lr.nonfinite || lr.index < 0 || lr.index >= vocab)
                    throw std::runtime_error("MTP nonfinite/invalid L0 greedy logits");
                selected[r].index = lr.index;
                selected[r].value = lr.top1;
                selected[r].nonfinite = lr.nonfinite;
            }
            target.RunPendingAdaptiveSwap(ctx);
        } else if (width >= 2 && width <= 4 && greedyResultHost != nullptr) {
            ctx.queue().memcpy(hiddenRows.data(), target.buf_.hidden4.data(),
                               size_t(width) * hcStride * sizeof(bf16));
            sycl::event verifyGreedyEv = ops::greedy_bf16(
                ctx, target.buf_.logits.data_as<bf16>(), vocab,
                greedyPartials.data_as<ops::GreedyResult>(), greedyResultHost, width);
            try {
                (void)verifyGreedyEv.get_info<sycl::info::event::command_execution_status>();
            } catch (...) {}
            state.draft->cache.num_compressed_blocks = savedDraftBlocksAfterStep1;
            draft->Step(*state.draft, hiddenRows.data_as<bf16>(), proposal[1], start, true);
            kvOnlyPreSubmitted = true;
            try {
                (void)ctx.queue().ext_oneapi_submit_barrier()
                    .get_info<sycl::info::event::command_execution_status>();
            } catch (...) {}
            target.RunPendingAdaptiveSwap(ctx);
            verifyGreedyEv.wait_and_throw();
            for (int r = 0; r < width; ++r) {
                selected[r] = greedyResultHost[r];
                if (selected[r].nonfinite || selected[r].index < 0 || selected[r].index >= vocab)
                    throw std::runtime_error("MTP nonfinite/invalid greedy logits");
            }
        } else {
            target.RunPendingAdaptiveSwap(ctx);
            selected = Select(width);
        }
        for (int r = 0; r < width; ++r) finalTokens[r] = selected[r].index;
        for (int d = 1; d < width; ++d) {
            if (proposal[d] == selected[d - 1].index && acceptFirst(selected[d - 1].index)) {
                emitted = d + 1;
            } else {
                break;
            }
        }
    }
    bool zeroSyclTailUsed = false;
    if (kvOnlyPreSubmitted) {
        ctx.queue().memcpy(state.lastHidden.data(),
                           hiddenRows.data_as<bf16>() + size_t(emitted - 1) * hcStride,
                           hcStride * sizeof(bf16));
        if (emitted == 1) {
            state.draft->cache.num_compressed_blocks = savedDraftBlocksAfterStep1;
        }
    } else if (!do_sample && !banned && target.last_l0_argmax_rows_ == width &&
               draft->TryCopyHiddenL0Async(
                   state.lastHidden.data_as<bf16>(),
                   target.buf_.hidden4.data_as<bf16>() + size_t(emitted - 1) * hcStride,
                   hcStride)) {
        state.draft->cache.num_compressed_blocks = savedDraftBlocksAfterStep1;
        zeroSyclTailUsed = true;
    } else {
        ctx.queue().memcpy(state.lastHidden.data(),
                           target.buf_.hidden4.data_as<bf16>() + size_t(emitted - 1) * hcStride,
                           hcStride * sizeof(bf16));
        state.draft->cache.num_compressed_blocks = savedDraftBlocksAfterStep1;
    }
    if (emitted < width) {
        static const bool verifyOrder = aila::env::read_flag("AILA_Q4E_VERIFY_GDN_ORDER", false);
        const bool l0RollbackOk = !verifyOrder && TrySubmitL0Rollback(s, emitted);
        if (!l0RollbackOk) {
            zeroSyclTailUsed = false;
            Restore(s, emitted, !verifyOrder, /*publishGdnHeads=*/false);
            const float* ckpt_base = checkpoint.data_as<float>();
            int linear_idx = 0;
            for (size_t l = 0; l < target.layers_.size(); ++l) {
                auto& layer = target.layers_[l]; auto& c = s.layerCaches_[l];
                if (!layer.is_linear) continue;
                const float* ckpt_state = !verifyOrder
                    ? (ckpt_base + static_cast<size_t>(linear_idx) * static_cast<size_t>(layerChunks_) * 4)
                    : nullptr;
                ++linear_idx;
                const bf16* lin_in = linearInputs.data_as<bf16>() + l * 4 * static_cast<size_t>(linearAllDim_);
                if (!verifyOrder && (emitted >= 1 && emitted <= 3) &&
                    ops::supports_default_grouped_linear_delta_fastpath(
                        layer.geom.q_heads, layer.geom.v_heads,
                        layer.geom.head_k_dim, layer.geom.head_v_dim,
                        layer.geom.kernel, layer.geom.conv_rows)) {
                    if (emitted == 1) {
                        aurex::gdn_decode_esimd_bf16(
                            ctx.aurex(), lin_in,
                            layer.linear_conv1d_weight->data_as<bf16>(),
                            layer.linear_norm_weight->data_as<float>(),
                            layer.linear_A_log->data_as<float>(),
                            layer.linear_dt_bias->data_as<bf16>(),
                            c.linear_state.data_as<float>(),
                            c.linear_conv_state.data_as<float>(),
                            target.buf_.attn_out.data_as<bf16>(),
                            c.linear_conv_head, nullptr,
                            layer.geom.q_heads, layer.geom.v_heads,
                            layer.geom.eps, layer.geom.scale,
                            /*sigmoid_gate=*/true, /*commit_history=*/true,
                            /*state_in=*/ckpt_state);
                    } else if (emitted == 2) {
                        aurex::gdn_decode_2step_esimd_bf16(
                            ctx.aurex(), lin_in,
                            layer.linear_conv1d_weight->data_as<bf16>(),
                            layer.linear_norm_weight->data_as<float>(),
                            layer.linear_A_log->data_as<float>(),
                            layer.linear_dt_bias->data_as<bf16>(),
                            c.linear_state.data_as<float>(),
                            c.linear_conv_state.data_as<float>(),
                            target.buf_.attn_out.data_as<bf16>(),
                            c.linear_conv_head, nullptr,
                            layer.geom.q_heads, layer.geom.v_heads,
                            layer.geom.eps, layer.geom.scale,
                            /*sigmoid_gate=*/true, /*commit_history=*/true,
                            /*state_in=*/ckpt_state);
                    } else {
                        aurex::gdn_decode_3step_esimd_bf16(
                            ctx.aurex(), lin_in,
                            layer.linear_conv1d_weight->data_as<bf16>(),
                            layer.linear_norm_weight->data_as<float>(),
                            layer.linear_A_log->data_as<float>(),
                            layer.linear_dt_bias->data_as<bf16>(),
                            c.linear_state.data_as<float>(),
                            c.linear_conv_state.data_as<float>(),
                            target.buf_.attn_out.data_as<bf16>(),
                            c.linear_conv_head, nullptr,
                            layer.geom.q_heads, layer.geom.v_heads,
                            layer.geom.eps, layer.geom.scale,
                            /*sigmoid_gate=*/true, /*commit_history=*/true,
                            /*state_in=*/ckpt_state);
                    }
                    c.linear_conv_head = (c.linear_conv_head + emitted) % 3;
                    c.device_state_dirty = true;
                } else {
                    ops::DeltaNetWeights weights{layer.linear_conv1d_weight->data_as<bf16>(), layer.linear_norm_weight->data_as<float>(),
                        layer.linear_A_log->data_as<float>(), layer.linear_dt_bias->data_as<bf16>()};
                    ops::DeltaNetState stateView{c.linear_state.data_as<float>(), c.linear_conv_state.data_as<float>(), c.linear_conv_head, true};
                    ops::run_linear_delta_prefill_gpu_batched(ctx, layer.geom, weights, stateView,
                        lin_in, target.buf_.attn_out.data_as<bf16>(),
                        emitted, verifyOrder, false, false, ckpt_state);
                    c.linear_conv_head = stateView.conv_head; c.device_state_dirty = stateView.device_state_dirty;
                }
                if (c.linear_conv_head_dev != nullptr) {
                    c.linear_conv_head_device_authority = false;
                    c.linear_conv_head_device_synced = false;
                }
            }
            s.ple_state_.conv_head = (pleHead + emitted) % 9;
            if (s.ple_state_.conv_head_dev.valid()) {
                ctx.memcpy_h2d(s.ple_state_.conv_head_dev.data(), &s.ple_state_.conv_head,
                               sizeof(s.ple_state_.conv_head));
            }
        }
        std::array<int64_t, 64> ngrams{}; std::array<int, 2> prev{};
        target.ple_.compute_ngram_ids_pure(s.ple_state_, proposal.data(), emitted, ngrams.data(), prev);
        s.ple_state_.prev_tokens = prev; s.currentLength_ = start + emitted; s.consecutive_no_miss_layers_ = 0;
    }
    target.CommitStreamedIndexerTail(ctx, s, start, start + emitted);
    bool streamedTailUsedSycl = false;
    {
        const int ratio = target.cfg_.indexer_compress_ratio > 0 ? target.cfg_.indexer_compress_ratio : 4;
        const int committedLen = start + emitted;
        if ((committedLen / ratio) > (start / ratio) && (committedLen % ratio) > 0) {
            for (const auto& lc : s.layerCaches_) {
                if (lc.indexer_k_tail_only && lc.indexer_k.valid()) {
                    streamedTailUsedSycl = true;
                    break;
                }
            }
        }
    }
    if (kvOnlyPreSubmitted) {
        for (int j = 1; j + 1 < emitted; ++j) {
            draft->Step(*state.draft, hiddenRows.data_as<bf16>() + size_t(j) * hcStride,
                        proposal[j + 1], start + j, true);
        }
    } else if (zeroSyclTailUsed) {
        bool allKvL0 = true;
        for (int j = 0; j + 1 < emitted; ++j) {
            draft->Step(*state.draft, target.buf_.hidden4.data_as<bf16>() + size_t(j) * hcStride,
                        proposal[j + 1], start + j, true,
                        nullptr, nullptr, nullptr, nullptr,
                        /*syclQueueIdle=*/(allKvL0 && !streamedTailUsedSycl), /*asyncKvSlot=*/j);
            allKvL0 = allKvL0 && draft->LastStepUsedL0();
        }
        state.syclQueueIdleAfterTail = allKvL0 && !streamedTailUsedSycl;
    } else if (emitted >= 2) {
        for (int j = 0; j + 1 < emitted; ++j) {
            draft->Step(*state.draft, target.buf_.hidden4.data_as<bf16>() + size_t(j) * hcStride,
                        proposal[j + 1], start + j, true);
        }
    }
    state.length = s.currentLength_;
    state.maxValidDraftLength = state.length;
    ++windows; accepted += (emitted > 1 ? 1 : 0);
    if (!state.syclQueueIdleAfterTail) {
        try {
            (void)ctx.queue().ext_oneapi_submit_barrier()
                .get_info<sycl::info::event::command_execution_status>();
        } catch (...) {}
    }
    if (s_work_summary) {
        const auto t_end = Clock::now();
        auto ms = [](Clock::time_point a, Clock::time_point b) {
            return std::chrono::duration<double, std::milli>(b - a).count();
        };
        AILA_LOG_INFO("[Q4E MtpWindow] pos=%d count=%d emitted=%d accepted=%d window_ms=%.3f draft_ms=%.3f verify_ms=%.3f tail_ms=%.3f m1=%.2f m2=%.2f m3=%.2f",
            start, width, emitted, emitted - 1,
            ms(t0, t_end), ms(t0, t_draft), ms(t_draft, t_verify), ms(t_verify, t_end),
            margin1, margin2, margin3);
    }
    if (ctx.device_allocation_count() != allocations)
        throw std::runtime_error("MTP window unexpectedly allocated device memory");
    aila::inference::DecodeWindowResult res{};
    res.tokenId = finalTokens[0];
    if (emitted >= 2) res.bonusTokenId = finalTokens[1];
    res.consumedInputs = emitted;
    res.cacheLength = s.currentLength_;
    res.firstTokenCached = (emitted >= 2);
    res.extraBonusCount = std::max(0, emitted - 2);
    for (int i = 0; i < res.extraBonusCount; ++i) {
        res.extraBonusTokenIds[i] = finalTokens[2 + i];
    }
    return res;
}
