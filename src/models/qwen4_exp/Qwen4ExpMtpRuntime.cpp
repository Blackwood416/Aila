#include "Qwen4ExpMtpRuntime.hpp"
#include "memory/SessionMemory.hpp"
#include "ops/qwen4_exp/QsaKvStreamOps.hpp"
#include "base/EnvUtils.hpp"
#include "base/Profiling.hpp"
#include <aurex/aurex.hpp>
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <exception>
#include <string>

using bf16 = sycl::ext::oneapi::bfloat16;

namespace {

constexpr int kMaxMtpLinearLayers = 36;

}  // namespace

struct Qwen4ExpMtpRuntime::RecurrentCheckpointPtrs {
    float* linear_state[kMaxMtpLinearLayers];
    float* linear_conv[kMaxMtpLinearLayers];
    int conv_heads[kMaxMtpLinearLayers];
    float* ple_conv = nullptr;
    int ple_head = 0;
};

struct Qwen4ExpMtpRuntime::L0CopyCapture {
    static constexpr int kMaxEntries = 8;
    struct Entry {
        ze_command_list_handle_t cl = nullptr;
        uint64_t last_used = 0;
        uint64_t session_id = 0;
        uint64_t session_gen = 0;
        const void* ckpt_ptr = nullptr;
        const void* state_ptr0 = nullptr;
        const void* ple_ptr = nullptr;
        const void* ring_ptr = nullptr;
    };
    aurex::Context* actx = nullptr;
    ze_command_queue_handle_t copy_q = nullptr;
    std::array<Entry, kMaxEntries> entries{};
    uint64_t use_clock = 0;
    std::unique_ptr<aurex::EventPool> events;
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

    void destroy_entry(Entry& e) noexcept {
        if (e.cl) {
            if (pending && events) {
                (void)zeEventHostSynchronize(events->event(0), 5000000000ULL);
                pending = false;
            }
            if (copy_q) {
                (void)zeCommandQueueSynchronize(copy_q, 5000000000ULL);
            }
            (void)zeCommandListDestroy(e.cl);
            e.cl = nullptr;
        }
        e.session_id = 0;
        e.last_used = 0;
    }

    void destroy() noexcept {
        if (pending && events) {
            (void)zeEventHostSynchronize(events->event(0), 5000000000ULL);
            pending = false;
        }
        if (copy_q) {
            (void)zeCommandQueueSynchronize(copy_q, 5000000000ULL);
        }
        for (auto& e : entries) {
            if (e.cl) { (void)zeCommandListDestroy(e.cl); e.cl = nullptr; }
            e.session_id = 0;
            e.last_used = 0;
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
    static constexpr int kMaxEntries = 8;
    struct Entry {
        uint64_t last_used = 0;
        uint64_t session_id = 0;
        uint64_t session_gen = 0;
        const void* ckpt_ptr = nullptr;
        const void* lin_in_ptr = nullptr;
        const void* state_ptr0 = nullptr;
        const void* ple_ptr = nullptr;
        const void* dummy_out_ptr = nullptr;
        std::array<ze_command_list_handle_t, 3> gdn_cl{}; // emitted = 1, 2, 3
        std::array<ze_command_list_handle_t, 9> ple_row_cl{}; // rows 0..8 (Stage 0 only)
        std::array<ze_command_list_handle_t, 3> ring_cl{};    // indexer-K ring slots to restore = 1, 2, 3
        const void* ring_ptr = nullptr;
        bool valid = false;
    };
    aurex::Context* actx = nullptr;
    std::array<Entry, kMaxEntries> entries{};
    uint64_t use_clock = 0;
    int* h_conv_heads = nullptr; // [kMaxMtpLinearLayers] pinned host
    int* d_conv_heads = nullptr; // [kMaxMtpLinearLayers] device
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

    void destroy_entry(Entry& e) noexcept {
        bool any = false;
        for (auto c : e.gdn_cl) if (c) any = true;
        for (auto c : e.ple_row_cl) if (c) any = true;
        for (auto c : e.ring_cl) if (c) any = true;
        if (any && actx) {
            try { actx->sync_compute(); } catch (...) {}
            pending = false;
        }
        for (auto& c : e.gdn_cl) {
            if (c) { (void)zeCommandListDestroy(c); c = nullptr; }
        }
        for (auto& c : e.ple_row_cl) {
            if (c) { (void)zeCommandListDestroy(c); c = nullptr; }
        }
        for (auto& c : e.ring_cl) {
            if (c) { (void)zeCommandListDestroy(c); c = nullptr; }
        }
        e.valid = false;
        e.session_id = 0;
        e.last_used = 0;
    }

    void destroy_cls() noexcept {
        if (actx) {
            try { actx->sync_compute(); } catch (...) {}
        }
        pending = false;
        for (auto& e : entries) {
            for (auto& c : e.gdn_cl) {
                if (c) { (void)zeCommandListDestroy(c); c = nullptr; }
            }
            for (auto& c : e.ple_row_cl) {
                if (c) { (void)zeCommandListDestroy(c); c = nullptr; }
            }
            for (auto& c : e.ring_cl) {
                if (c) { (void)zeCommandListDestroy(c); c = nullptr; }
            }
            e.valid = false;
            e.session_id = 0;
            e.last_used = 0;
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

struct Qwen4ExpMtpRuntime::StageState {
    Context* ctx = nullptr;
    Qwen4ExpBnb4Backend* backend = nullptr;
    bool is_first_stage = false;
    bool is_last_stage = false;
    int layer_begin = 0;
    int layer_end = 0;
    int num_stage_layers = 0;
    int num_stage_linear = 0;
    int conv_recurrent_chunks = 0;
    int recurrent_chunks = 0;
    Tensor checkpoint;
    Tensor linearInputs;
    Tensor rollbackDummy;
    // First three indexer-K ring slots of each full-attention layer, taken before the window. Checking three or
    // four rows may wrap the ring and overwrite them, although the accepted prefix still ends in the old block.
    Tensor indexerTail;
    bool verifiedOnL0 = false;
    std::array<int, 48> convHeads{};
    std::array<int, 48> blocks{};
    std::array<int, 2> pleTokens{};
    int pleHead = 0;
    int length = 0;
    int noMiss = 0;
    bool syclQueueIdle = false;
    std::unique_ptr<L0CopyCapture> l0Capture;
    std::unique_ptr<L0RollbackCache> l0Rollback;

    ~StageState() {
        try { if (l0Capture) l0Capture->wait_pending(); } catch (...) {}
        try { if (l0Rollback) l0Rollback->wait_pending(); } catch (...) {}
        l0Rollback.reset();
        l0Capture.reset();
    }
};

Qwen4ExpMtpRuntime::Qwen4ExpMtpRuntime(Context& context, Qwen4ExpBnb4Backend& backend,
                                       ModelWeights& weights, int cap)
    : headCtx(context), headTarget(backend), capacity(cap) {
    try {
        if (cap < 2 || cap > headTarget.max_seq_len())
            throw std::invalid_argument("MTP requires a draft window within the sequence budget");
        numLayers_ = static_cast<int>(headTarget.layers_.size());
        if (numLayers_ <= 0 || numLayers_ > 48)
            throw std::invalid_argument("MTP unsupported layer layout");

        hcHidden_ = 4 * headTarget.hidden_size_;
        linearAllDim_ = headTarget.linear_all_dim_;
        stateFloats_ = headTarget.linear_kv_heads_ * 128 * 128;
        convFloats_ = 3 * headTarget.linear_qkv_dim_;
        pleFloats_ = 9 * hcHidden_;
        stateChunks_ = stateFloats_ / 4;
        convChunks_ = convFloats_ / 4;
        layerChunks_ = (stateFloats_ + convFloats_) / 4;

        maxGdnVDim_ = 0;
        for (const auto& l : headTarget.layers_) {
            if (!l.is_linear) continue;
            maxGdnVDim_ = std::max(maxGdnVDim_,
                                   static_cast<size_t>(l.geom.v_heads) * static_cast<size_t>(l.geom.head_v_dim));
        }
        if (maxGdnVDim_ == 0) maxGdnVDim_ = static_cast<size_t>(headTarget.linear_kv_heads_) * 128u;

        // Build per-stage rollback state list (1 stage in single-GPU mode, P stages in PP mode).
        auto add_stage = [&](Context& sctx, Qwen4ExpBnb4Backend& sb) {
            auto st = std::make_unique<StageState>();
            st->ctx = &sctx;
            st->backend = &sb;
            st->is_first_stage = sb.pipeline_stage_config().is_first_stage();
            st->is_last_stage = sb.pipeline_stage_config().is_last_stage();
            st->layer_begin = sb.stage_layer_begin();
            st->layer_end = sb.stage_layer_end();
            st->num_stage_layers = st->layer_end - st->layer_begin;
            int nlin = 0;
            for (int l = st->layer_begin; l < st->layer_end; ++l) {
                if (sb.layers_[static_cast<size_t>(l)].is_linear) ++nlin;
            }
            if (st->num_stage_layers <= 0 || nlin > kMaxMtpLinearLayers) {
                throw std::invalid_argument("MTP unsupported stage linear layer layout");
            }
            st->num_stage_linear = nlin;
            const int stage_ple_floats = st->is_first_stage ? pleFloats_ : 0;
            st->conv_recurrent_chunks = (nlin * convFloats_ + stage_ple_floats) / 4;
            st->recurrent_chunks = (nlin * (stateFloats_ + convFloats_) + stage_ple_floats) / 4;
            const size_t ckptBytes = static_cast<size_t>(std::max(1, st->recurrent_chunks)) * 4u * sizeof(float);
            sb.ensure_runtime_buffers(sctx, std::min(cap, 64));
            st->checkpoint = Tensor::allocate(sctx, {static_cast<int64_t>(ckptBytes)}, aila::DType::u8);
            st->linearInputs = Tensor::allocate(sctx, {st->num_stage_layers, 4, linearAllDim_});
            const int64_t dummyElems = static_cast<int64_t>(std::max(1, nlin)) * 3LL * static_cast<int64_t>(maxGdnVDim_);
            st->rollbackDummy = Tensor::allocate(sctx, {dummyElems}, aila::DType::bf16);
            if (st->num_stage_layers > nlin && sb.cfg_.indexer_head_dim > 0) {
                st->indexerTail = Tensor::allocate(
                    sctx, {st->num_stage_layers - nlin, 3, sb.cfg_.indexer_head_dim}, aila::DType::bf16);
            }
            stages_.push_back(std::move(st));
        };

        add_stage(headCtx, headTarget);
        if (headTarget.is_pipeline_head()) {
            for (auto& peer : headTarget.pp_peers_) {
                add_stage(*peer.ctx, *peer.backend);
            }
        }

        // Bind draft execution to the tail stage (identical to head in single-GPU mode).
        draftCtx_ = stages_.back()->ctx;
        draftTarget_ = stages_.back()->backend;
        ModelWeights& draftWeights = headTarget.is_pipeline_head()
            ? headTarget.pp_peers_.back().weights
            : weights;

        configuredWidth = std::clamp(aila::env::read_int_raw("AILA_Q4E_MTP_WIDTH", 2), 2, 4);

        promptLookup_ = aila::env::read_flag("AILA_Q4E_MTP_PROMPT_LOOKUP", false);

        draft = std::make_unique<Qwen4ExpMtpDraft>(*draftCtx_, *draftTarget_, draftWeights);
        const int hiddenRowsCap = std::min(cap, Qwen4ExpMtpDraft::kMtpBatchEmbedTile);
        hiddenRows = Tensor::allocate(*draftCtx_, {hiddenRowsCap, hcHidden_});
        ids = Tensor::allocate(headCtx, {4}, aila::DType::s32);
        greedyPartials = Tensor::allocate(*draftCtx_, {4 * ops::GreedyGroups * int64_t(sizeof(ops::GreedyResult))}, aila::DType::u8);
        greedyResult = Tensor::allocate(*draftCtx_, {4 * int64_t(sizeof(ops::GreedyResult))}, aila::DType::u8);
        greedyResultHost = static_cast<ops::GreedyResult*>(draftCtx_->alloc_host(4 * sizeof(ops::GreedyResult)));
        sampleIdsHost_ = static_cast<int32_t*>(draftCtx_->alloc_host(4 * sizeof(int32_t)));
        draftTopkIdsHost_ = static_cast<int32_t*>(draftCtx_->alloc_host(3 * 64 * sizeof(int32_t)));
        draftTopkProbsHost_ = static_cast<float*>(draftCtx_->alloc_host(3 * 64 * sizeof(float)));
        targetTopkIdsHost_ = static_cast<int32_t*>(draftCtx_->alloc_host(4 * 64 * sizeof(int32_t)));
        targetTopkProbsHost_ = static_cast<float*>(draftCtx_->alloc_host(4 * 64 * sizeof(float)));
        (void)draftCtx_->aurex().scratch_buffer(4u * 66048u);
        if (draftTarget_->buf_.logits.shape(0) < 4) {
            draftTarget_->buf_.logits = Tensor::allocate(*draftCtx_, {4, draftTarget_->vocab_size()});
        }
        headTarget.PrepareDecodeVerification(headCtx);
        for (auto& st : stages_) {
            st->ctx->synchronize();
        }
        int totalLinear = 0;
        for (const auto& st : stages_) totalLinear += st->num_stage_linear;
        AILA_LOG_INFO("[Q4E MTP] enabled=1 width=%d capacity=%d layers=%d linear=%d hc_hidden=%d draft_slots=%d pp_stages=%zu",
                      configuredWidth, cap, numLayers_, totalLinear, hcHidden_,
                      draft->NumExpertSlots(), stages_.size());
    } catch (...) {
        for (auto& st : stages_) {
            try { if (st && st->ctx) st->ctx->synchronize(); } catch (...) {}
        }
        if (draftCtx_) {
            if (greedyResultHost) { draftCtx_->free_host(greedyResultHost); greedyResultHost = nullptr; }
            if (sampleIdsHost_) { draftCtx_->free_host(sampleIdsHost_); sampleIdsHost_ = nullptr; }
            if (draftTopkIdsHost_) { draftCtx_->free_host(draftTopkIdsHost_); draftTopkIdsHost_ = nullptr; }
            if (draftTopkProbsHost_) { draftCtx_->free_host(draftTopkProbsHost_); draftTopkProbsHost_ = nullptr; }
            if (targetTopkIdsHost_) { draftCtx_->free_host(targetTopkIdsHost_); targetTopkIdsHost_ = nullptr; }
            if (targetTopkProbsHost_) { draftCtx_->free_host(targetTopkProbsHost_); targetTopkProbsHost_ = nullptr; }
        }
        throw;
    }
}

Qwen4ExpMtpRuntime::~Qwen4ExpMtpRuntime() {
    try { WaitPendingL0Capture(); } catch (...) {}
    try { WaitPendingL0Rollback(); } catch (...) {}
    try { if (draft) draft->FlushAsyncL0Kv(); } catch (...) {}
    stage0_slot1_.reset();
    stages_.clear();
    if (draftCtx_) {
        try { draftCtx_->synchronize(); } catch (...) {}
        if (greedyResultHost) { draftCtx_->free_host(greedyResultHost); greedyResultHost = nullptr; }
        if (sampleIdsHost_) { draftCtx_->free_host(sampleIdsHost_); sampleIdsHost_ = nullptr; }
        if (draftTopkIdsHost_) { draftCtx_->free_host(draftTopkIdsHost_); draftTopkIdsHost_ = nullptr; }
        if (draftTopkProbsHost_) { draftCtx_->free_host(draftTopkProbsHost_); draftTopkProbsHost_ = nullptr; }
        if (targetTopkIdsHost_) { draftCtx_->free_host(targetTopkIdsHost_); targetTopkIdsHost_ = nullptr; }
        if (targetTopkProbsHost_) { draftCtx_->free_host(targetTopkProbsHost_); targetTopkProbsHost_ = nullptr; }
    }
    if (windows)
        AILA_LOG_INFO("[Q4E MTP] windows=%llu accepted=%llu rate=%.3f",
            (unsigned long long)windows, (unsigned long long)accepted, double(accepted) / double(windows));
    if (windows && promptLookup_)
        AILA_LOG_INFO("[Q4E MTP] prompt lookup windows=%llu proposed=%llu accepted=%llu",
            (unsigned long long)copyWindows_, (unsigned long long)copyProposed_, (unsigned long long)copyAccepted_);
}

void Qwen4ExpMtpRuntime::SyncPendingL0() {
    WaitPendingL0Capture();
    WaitPendingL0Rollback();
    if (draft) draft->FlushAsyncL0Kv();
}

void Qwen4ExpMtpRuntime::SyncDraftQueue() {
    if (draftCtx_ && draftCtx_ != &headCtx) {
        draftCtx_->synchronize();
    }
}

void Qwen4ExpMtpRuntime::InvalidateSession(uint64_t session_id, const State* state) noexcept {
    auto clear_stage = [session_id](StageState& st) {
        if (st.l0Capture) {
            try { st.l0Capture->wait_pending(); } catch (...) {}
            for (auto& e : st.l0Capture->entries) {
                if (e.session_id == session_id) st.l0Capture->destroy_entry(e);
            }
        }
        if (st.l0Rollback) {
            try { st.l0Rollback->wait_pending(); } catch (...) {}
            for (auto& e : st.l0Rollback->entries) {
                if (e.session_id == session_id) st.l0Rollback->destroy_entry(e);
            }
        }
    };
    for (auto& st : stages_) clear_stage(*st);
    if (stage0_slot1_) clear_stage(*stage0_slot1_);
    if (draft && state && state->draft) {
        draft->InvalidateState(state->draft->state_id);
    }
}

size_t Qwen4ExpMtpRuntime::SessionBytes(int cap, std::optional<bool> int8KvOverride) {
    return aila::memory::checked_memory_sum(
        Qwen4ExpMtpDraft::StateDeviceBytes(cap, int8KvOverride),
        size_t{10240} * sizeof(bf16));
}

int Qwen4ExpMtpRuntime::EffectiveCapacity(int maxSequenceLength) {
    if (maxSequenceLength < 2) return 0;
    static const int requested = aila::env::read_int("AILA_Q4E_MTP_MAX_CONTEXT", 262144);
    return std::min(maxSequenceLength, std::max(2, requested));
}

std::unique_ptr<Qwen4ExpMtpRuntime::State> Qwen4ExpMtpRuntime::CreateState() {
    auto state = std::make_unique<State>();
    state->draft = draft->CreateState(capacity);
    state->lastHidden = Tensor::allocate(*draftCtx_, {1, hcHidden_});
    return state;
}

void Qwen4ExpMtpRuntime::SuspendState(State& state) {
    if (state.gpuSuspended) return;
    WaitPendingL0Capture();
    WaitPendingL0Rollback();
    if (draft) draft->FlushAsyncL0Kv();
    state.syclQueueIdleAfterTail = false;
    if (state.lastHidden.valid()) {
        state.suspendedLastHidden.resize(static_cast<size_t>(hcHidden_));
        draftCtx_->memcpy_d2h(state.suspendedLastHidden.data(), state.lastHidden.data(),
                              state.suspendedLastHidden.size() * sizeof(bf16));
        state.lastHidden = Tensor{};
    }
    if (state.draft) {
        draft->SuspendState(*state.draft, std::max(0, state.maxValidDraftLength - 1));
    }
    state.gpuSuspended = true;
}

void Qwen4ExpMtpRuntime::ResumeState(State& state) {
    if (!state.gpuSuspended) return;
    state.syclQueueIdleAfterTail = false;
    state.lastHidden = Tensor::allocate(*draftCtx_, {1, hcHidden_});
    if (state.suspendedLastHidden.size() == static_cast<size_t>(hcHidden_)) {
        draftCtx_->memcpy_h2d(state.lastHidden.data(), state.suspendedLastHidden.data(),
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
    draftCtx_->memcpy_d2h(slot->lastHidden.data(), state.lastHidden.data(),
                          slot->lastHidden.size() * sizeof(bf16));
    if (state.draft && state.draft->cache.indexer_k_tail_only && state.draft->cache.indexer_k.valid()) {
        slot->indexerKTail.resize(8u * 128u);
        draftCtx_->memcpy_d2h(slot->indexerKTail.data(), state.draft->cache.indexer_k.data(),
                              slot->indexerKTail.size() * sizeof(bf16));
    } else {
        slot->indexerKTail.clear();
    }
}

bool Qwen4ExpMtpRuntime::RestoreSnapshot(State& state, int targetLen) {
    state.history.Truncate(targetLen);
    WaitPendingL0Capture();
    WaitPendingL0Rollback();
    if (draft) draft->FlushAsyncL0Kv();
    state.syclQueueIdleAfterTail = false;
    for (auto& st : stages_) st->syclQueueIdle = false;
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
                    ops::qsa_kv_stream_reset(*draftCtx_, state.draft->cache.kv_stream_map);
                }
                if (state.draft->cache.indexer_k_tail_only && state.draft->cache.indexer_k.valid()) {
                    draftCtx_->queue().memset(state.draft->cache.indexer_k.data(), 0,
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
    draftCtx_->memcpy_h2d(state.lastHidden.data(), found->lastHidden.data(),
                          found->lastHidden.size() * sizeof(bf16));
    if (state.draft->cache.indexer_k_tail_only && !found->indexerKTail.empty() &&
        state.draft->cache.indexer_k.valid()) {
        draftCtx_->memcpy_h2d(state.draft->cache.indexer_k.data(), found->indexerKTail.data(),
                              found->indexerKTail.size() * sizeof(bf16));
    }
    const int draftKvTokens = std::max(0, targetLen - 1);
    state.draft->cache.num_compressed_blocks = draftKvTokens / 4;
    if (state.draft->cache.kv_stream_enabled) {
        ops::qsa_kv_stream_truncate(*draftCtx_, state.draft->cache.kv_stream_map, draftKvTokens);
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

void Qwen4ExpMtpRuntime::ConsumePipelinedPrefillChunk(
    State& state, int baseStart, const int* allTokens, int totalCount,
    int chunkOffset, int chunkLen, bool isLastChunk) {
    if (chunkLen <= 0 || !allTokens) return;
    if (chunkOffset == 0) {
        WaitPendingL0Capture();
        WaitPendingL0Rollback();
        if (draft) draft->FlushAsyncL0Kv();
        state.syclQueueIdleAfterTail = false;
        for (auto& st : stages_) st->syclQueueIdle = false;
        if (!state.valid || state.length != baseStart) {
            state.valid = false;
            return;
        }
        if (baseStart < 0 || int64_t(baseStart) + int64_t(totalCount) > int64_t(capacity)) {
            state.valid = false;
            state.length = baseStart + totalCount;
            return;
        }
        if (state.draft && state.draft->cache.kv_stream_enabled) {
            draft->EnsureKvHostCapacity(*state.draft, baseStart + totalCount);
        }
        if (baseStart > 0) {
            draft->Step(*state.draft, state.lastHidden.data_as<bf16>(), allTokens[0], baseStart - 1, true);
        }
    }
    if (!state.valid) return;

    static const bool s_batch_catchup = aila::env::read_flag("AILA_Q4E_MTP_BATCH_CATCHUP", true);
    const size_t capRows = static_cast<size_t>(std::max<int64_t>(1, hiddenRows.shape(0)));
    const size_t hcStride = static_cast<size_t>(hcHidden_);
    const size_t count = static_cast<size_t>(chunkLen);
    for (size_t base = 0; base < count; base += capRows) {
        const size_t slice = std::min(capRows, count - base);
        draftCtx_->queue().memcpy(hiddenRows.data(),
                                  draftTarget_->buf_.hidden4.data_as<bf16>() + base * hcStride,
                                  slice * hcStride * sizeof(bf16));
        const size_t stepEnd = isLastChunk
            ? std::min(slice, count - 1 - base)
            : slice;
        if (s_batch_catchup && stepEnd > 1) {
            draft->StepBatchKvOnly(*state.draft, hiddenRows.data_as<bf16>(),
                                   allTokens + chunkOffset + static_cast<int>(base) + 1,
                                   static_cast<int>(stepEnd),
                                   baseStart + chunkOffset + static_cast<int>(base));
        } else {
            for (size_t r = 0; r < stepEnd; ++r) {
                draft->Step(*state.draft, hiddenRows.data_as<bf16>() + r * hcStride,
                            allTokens[chunkOffset + static_cast<int>(base + r) + 1],
                            baseStart + chunkOffset + static_cast<int>(base + r), true);
            }
        }
        if (isLastChunk && base + slice == count) {
            draftCtx_->queue().memcpy(state.lastHidden.data(),
                                      hiddenRows.data_as<bf16>() + (slice - 1) * hcStride,
                                      hcStride * sizeof(bf16));
        }
    }
    if (isLastChunk) {
        state.length = baseStart + totalCount;
        state.maxValidDraftLength = state.length;
    }
}

void Qwen4ExpMtpRuntime::AfterForward(State& state, int start, const std::vector<int>& tokens) {
    const size_t count = tokens.size();
    if (promptLookup_ && state.history.Size() == start) {
        for (const int token : tokens) state.history.Append(token);
    }
    // If ForwardPrefillPipelined already streamed every micro-chunk into the draft KV via
    // ConsumePipelinedPrefillChunk, state.length has already advanced to start + count.
    if (count > 0 && state.valid && state.length == start + static_cast<int>(count)) {
        return;
    }
    WaitPendingL0Capture();
    WaitPendingL0Rollback();
    if (draft) draft->FlushAsyncL0Kv();
    state.syclQueueIdleAfterTail = false;
    for (auto& st : stages_) st->syclQueueIdle = false;
    if (!state.valid || state.length != start) { state.valid = false; return; }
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
        draftCtx_->queue().memcpy(hiddenRows.data(),
                                  draftTarget_->buf_.hidden4.data_as<bf16>() + base * hcStride,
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
            draftCtx_->queue().memcpy(state.lastHidden.data(),
                                      hiddenRows.data_as<bf16>() + (slice - 1) * hcStride,
                                      hcStride * sizeof(bf16));
        }
    }
    state.length = start + int(count);
    state.maxValidDraftLength = state.length;
}

std::array<ops::GreedyResult, 4> Qwen4ExpMtpRuntime::Select(int rows) {
    ops::GreedyResult* dst = greedyResultHost ? greedyResultHost : greedyResult.data_as<ops::GreedyResult>();
    sycl::event ev = ops::greedy_bf16(*draftCtx_, draftTarget_->buf_.logits.data_as<bf16>(), draftTarget_->vocab_size(),
        greedyPartials.data_as<ops::GreedyResult>(), dst, rows);
    std::array<ops::GreedyResult, 4> result{};
    if (greedyResultHost) {
        ev.wait_and_throw();
        for (int r = 0; r < rows; ++r) result[r] = greedyResultHost[r];
    } else {
        draftCtx_->memcpy_d2h(result.data(), greedyResult.data(), rows * sizeof(result[0]));
    }
    for (int r = 0; r < rows; ++r)
        if (result[r].nonfinite || result[r].index < 0 || result[r].index >= draftTarget_->vocab_size())
            throw std::runtime_error("MTP nonfinite/invalid greedy logits");
    return result;
}

Qwen4ExpBnb4Backend::Session& Qwen4ExpMtpRuntime::StageSession(
    Qwen4ExpBnb4Backend::Session& headSess, size_t stageIdx) {
    if (stageIdx == 0) return headSess;
    if (stageIdx - 1 >= headSess.peer_sessions_.size() || !headSess.peer_sessions_[stageIdx - 1]) {
        throw std::runtime_error("MTP PP peer session missing");
    }
    return *headSess.peer_sessions_[stageIdx - 1];
}

void Qwen4ExpMtpRuntime::BindStageCheckpoint(StageState& st, Qwen4ExpBnb4Backend::Session& s,
                                             RecurrentCheckpointPtrs& ptrs) {
    if (static_cast<int>(s.layerCaches_.size()) != numLayers_)
        throw std::runtime_error("MTP recurrent checkpoint layer count changed");
    const size_t stateBytes = static_cast<size_t>(stateFloats_) * sizeof(float);
    const size_t convBytes = static_cast<size_t>(convFloats_) * sizeof(float);
    const size_t pleBytes = static_cast<size_t>(pleFloats_) * sizeof(float);
    ptrs = RecurrentCheckpointPtrs{};
    int linear = 0;
    for (int l = st.layer_begin; l < st.layer_end; ++l) {
        auto& c = s.layerCaches_[static_cast<size_t>(l)];
        if (!c.linear_state.valid()) continue;
        if (linear >= st.num_stage_linear || !c.linear_conv_state.valid() ||
            c.linear_state.size_bytes() != stateBytes ||
            c.linear_conv_state.size_bytes() != convBytes) {
            throw std::runtime_error("MTP recurrent checkpoint geometry changed");
        }
        ptrs.linear_state[linear] = c.linear_state.data_as<float>();
        ptrs.linear_conv[linear] = c.linear_conv_state.data_as<float>();
        ptrs.conv_heads[linear] = st.convHeads[static_cast<size_t>(l)] % 3;
        ++linear;
    }
    if (linear != st.num_stage_linear) {
        throw std::runtime_error("MTP recurrent checkpoint stage linear count mismatch");
    }
    if (st.is_first_stage) {
        if (s.ple_state_.conv_state.size_bytes() != pleBytes) {
            throw std::runtime_error("MTP recurrent checkpoint PLE geometry changed");
        }
        ptrs.ple_conv = s.ple_state_.conv_state.data_as<float>();
        ptrs.ple_head = st.pleHead % 9;
    } else {
        ptrs.ple_conv = nullptr;
        ptrs.ple_head = 0;
    }
}

std::vector<std::pair<bf16*, bf16*>> Qwen4ExpMtpRuntime::IndexerTails(StageState& st, Qwen4ExpBnb4Backend::Session& s) {
    std::vector<std::pair<bf16*, bf16*>> tails;
    if (!st.indexerTail.valid()) return tails;
    const size_t stride = 3u * static_cast<size_t>(st.backend->cfg_.indexer_head_dim);
    size_t full = 0;
    for (int l = st.layer_begin; l < st.layer_end; ++l) {
        if (st.backend->layers_[static_cast<size_t>(l)].is_linear) continue;
        auto& c = s.layerCaches_[static_cast<size_t>(l)];
        if (c.indexer_k_tail_only && c.indexer_k.valid())
            tails.emplace_back(st.indexerTail.data_as<bf16>() + full * stride, c.indexer_k.data_as<bf16>());
        ++full;
    }
    return tails;
}

void Qwen4ExpMtpRuntime::SubmitStageCheckpoint(StageState& st, const RecurrentCheckpointPtrs& ptrs,
                                               bool capture, int keepPleRows, bool skipLinearState) {
    using vec4 = sycl::vec<float, 4>;
    float* ckpt = st.checkpoint.data_as<float>();
    const int n_linear = st.num_stage_linear;
    const int state_chunks = stateChunks_;
    const int conv_chunks = convChunks_;
    const int layer_chunks = layerChunks_;
    const int hc_hidden = hcHidden_;
    const bool has_ple = st.is_first_stage;
    if (!capture && skipLinearState) {
        const int total_chunks = st.conv_recurrent_chunks;
        if (total_chunks <= 0) return;
        const size_t global_sz = static_cast<size_t>((total_chunks + 255) / 256) * 256u;
        st.ctx->queue().submit([&](sycl::handler& cgh) {
            cgh.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(global_sz), sycl::range<1>(256)),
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
                    } else if (has_ple) {
                        const int ple_rem = idx - n_linear * conv_chunks;
                        const int ple_row = (ple_rem * 4) / hc_hidden;
                        const int rel_row = (ple_row - ptrs.ple_head + 9) % 9;
                        if (rel_row < keepPleRows) return;
                        layer_ptr = ptrs.ple_conv + static_cast<size_t>(ple_rem) * 4;
                        ckpt_ptr = ckpt + static_cast<size_t>(n_linear * layer_chunks + ple_rem) * 4;
                    } else {
                        return;
                    }
                    *reinterpret_cast<vec4*>(layer_ptr) = *reinterpret_cast<const vec4*>(ckpt_ptr);
                });
        });
        return;
    }
    const int total_chunks = st.recurrent_chunks;
    if (total_chunks <= 0) return;
    const size_t global_sz = static_cast<size_t>((total_chunks + 255) / 256) * 256u;
    st.ctx->queue().submit([&](sycl::handler& cgh) {
        cgh.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(global_sz), sycl::range<1>(256)),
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
                } else if (has_ple) {
                    const int ple_rem = idx - n_linear * layer_chunks;
                    if (!capture) {
                        const int ple_row = (ple_rem * 4) / hc_hidden;
                        const int rel_row = (ple_row - ptrs.ple_head + 9) % 9;
                        if (rel_row < keepPleRows) return;
                    }
                    layer_ptr = ptrs.ple_conv + static_cast<size_t>(ple_rem) * 4;
                } else {
                    return;
                }
                float* ckpt_ptr = ckpt + static_cast<size_t>(idx) * 4;
                if (capture) {
                    *reinterpret_cast<vec4*>(ckpt_ptr) = *reinterpret_cast<const vec4*>(layer_ptr);
                } else {
                    *reinterpret_cast<vec4*>(layer_ptr) = *reinterpret_cast<const vec4*>(ckpt_ptr);
                }
            });
    });
}

bool Qwen4ExpMtpRuntime::TrySubmitStageL0CopyCapture(StageState& st, Qwen4ExpBnb4Backend::Session& s,
                                                     const RecurrentCheckpointPtrs& ptrs) {
    static const bool s_l0_copy_capture = aila::env::read_flag("AILA_Q4E_MTP_L0_COPY_CAPTURE", true);
    if (!s_l0_copy_capture) return false;
    if (st.num_stage_linear == 0 && !st.is_first_stage) return true;
    auto& actx = st.ctx->aurex();
    if (!actx.device_info().has_dedicated_copy_engine) return false;
    if (!st.l0Capture) {
        auto cap = std::make_unique<L0CopyCapture>();
        cap->actx = &actx;
        ze_command_queue_desc_t qd{ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC, nullptr,
                                   actx.copy_ordinal(), 0, 0,
                                   ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS,
                                   ZE_COMMAND_QUEUE_PRIORITY_NORMAL};
        if (zeCommandQueueCreate(actx.ze_context(), actx.ze_device(), &qd, &cap->copy_q) != ZE_RESULT_SUCCESS) {
            return false;
        }
        cap->events = std::make_unique<aurex::EventPool>(actx, 2, true, false);
        st.l0Capture = std::move(cap);
    }
    auto& cap = *st.l0Capture;
    cap.wait_pending();
    float* ckpt = st.checkpoint.data_as<float>();
    const void* state_ptr0 = (st.num_stage_linear > 0) ? ptrs.linear_state[0] : nullptr;
    const auto tails = IndexerTails(st, s);
    const void* ring_ptr = tails.empty() ? nullptr : tails.front().second;
    int slot = -1;
    int empty_slot = -1;
    int lru_slot = 0;
    uint64_t lru_clock = UINT64_MAX;
    for (int i = 0; i < L0CopyCapture::kMaxEntries; ++i) {
        const auto& e = cap.entries[static_cast<size_t>(i)];
        if (e.cl != nullptr &&
            e.session_id == s.session_instance_id() &&
            e.session_gen == s.buffer_generation() &&
            e.ckpt_ptr == ckpt &&
            e.state_ptr0 == state_ptr0 &&
            e.ring_ptr == ring_ptr &&
            e.ple_ptr == ptrs.ple_conv) {
            slot = i;
            break;
        }
        if (e.cl == nullptr && empty_slot < 0) empty_slot = i;
        if (e.last_used < lru_clock) { lru_clock = e.last_used; lru_slot = i; }
    }
    if (slot < 0) {
        slot = (empty_slot >= 0) ? empty_slot : lru_slot;
        auto& e = cap.entries[static_cast<size_t>(slot)];
        cap.destroy_entry(e);
        ze_command_list_desc_t cld{ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC, nullptr, actx.copy_ordinal(), 0};
        if (zeCommandListCreate(actx.ze_context(), actx.ze_device(), &cld, &e.cl) != ZE_RESULT_SUCCESS) {
            return false;
        }
        const size_t stateBytes = static_cast<size_t>(stateFloats_) * sizeof(float);
        const size_t convBytes = static_cast<size_t>(convFloats_) * sizeof(float);
        for (int l = 0; l < st.num_stage_linear; ++l) {
            float* dst_state = ckpt + static_cast<size_t>(l) * static_cast<size_t>(layerChunks_) * 4u;
            float* dst_conv = dst_state + static_cast<size_t>(stateChunks_) * 4u;
            if (zeCommandListAppendMemoryCopy(e.cl, dst_state, ptrs.linear_state[l], stateBytes, nullptr, 0, nullptr) != ZE_RESULT_SUCCESS ||
                zeCommandListAppendMemoryCopy(e.cl, dst_conv, ptrs.linear_conv[l], convBytes, nullptr, 0, nullptr) != ZE_RESULT_SUCCESS) {
                (void)zeCommandListDestroy(e.cl);
                e.cl = nullptr;
                return false;
            }
        }
        if (st.is_first_stage) {
            const size_t pleBytes = static_cast<size_t>(pleFloats_) * sizeof(float);
            float* dst_ple = ckpt + static_cast<size_t>(st.num_stage_linear) * static_cast<size_t>(layerChunks_) * 4u;
            if (zeCommandListAppendMemoryCopy(e.cl, dst_ple, ptrs.ple_conv, pleBytes, nullptr, 0, nullptr) != ZE_RESULT_SUCCESS) {
                (void)zeCommandListDestroy(e.cl);
                e.cl = nullptr;
                return false;
            }
        }
        for (const auto& [saved, live] : tails) {
            if (zeCommandListAppendMemoryCopy(e.cl, saved, live,
                    3u * static_cast<size_t>(st.backend->cfg_.indexer_head_dim) * sizeof(bf16),
                    nullptr, 0, nullptr) != ZE_RESULT_SUCCESS) {
                (void)zeCommandListDestroy(e.cl);
                e.cl = nullptr;
                return false;
            }
        }
        if (zeCommandListAppendBarrier(e.cl, cap.events->event(0), 0, nullptr) != ZE_RESULT_SUCCESS ||
            zeCommandListClose(e.cl) != ZE_RESULT_SUCCESS) {
            (void)zeCommandListDestroy(e.cl);
            e.cl = nullptr;
            return false;
        }
        e.session_id = s.session_instance_id();
        e.session_gen = s.buffer_generation();
        e.ckpt_ptr = ckpt;
        e.state_ptr0 = state_ptr0;
        e.ring_ptr = ring_ptr;
        e.ple_ptr = ptrs.ple_conv;
    }
    auto& active_entry = cap.entries[static_cast<size_t>(slot)];
    active_entry.last_used = ++cap.use_clock;
    cap.events->reset(0);
    if (zeCommandQueueExecuteCommandLists(cap.copy_q, 1, &active_entry.cl, nullptr) != ZE_RESULT_SUCCESS) {
        return false;
    }
    cap.pending = true;
    return true;
}

void Qwen4ExpMtpRuntime::WaitStageL0Capture(StageState& st) {
    if (st.l0Capture) st.l0Capture->wait_pending();
}

void Qwen4ExpMtpRuntime::WaitStageL0Rollback(StageState& st) {
    if (st.l0Rollback) st.l0Rollback->wait_pending();
}

void Qwen4ExpMtpRuntime::WaitPendingL0Capture() {
    for (auto& st : stages_) WaitStageL0Capture(*st);
    if (stage0_slot1_) WaitStageL0Capture(*stage0_slot1_);
}

void Qwen4ExpMtpRuntime::WaitPendingL0Rollback() {
    for (auto& st : stages_) WaitStageL0Rollback(*st);
    if (stage0_slot1_) WaitStageL0Rollback(*stage0_slot1_);
}

bool Qwen4ExpMtpRuntime::TrySubmitStageL0Rollback(StageState& st, Qwen4ExpBnb4Backend::Session& s, int emitted,
                                                  int ringSlots) {
    static const bool s_l0_rollback = aila::env::read_flag("AILA_Q4E_MTP_L0_ROLLBACK", true);
    if (!s_l0_rollback || emitted < 1 || emitted > 3) return false;
    if ((st.is_first_stage && s.ple_state_.conv_head_dev.valid()) || s.graph_gdn_state_enabled_) return false;

    for (int l = st.layer_begin; l < st.layer_end; ++l) {
        const auto& layer = st.backend->layers_[static_cast<size_t>(l)];
        if (!layer.is_linear) continue;
        if (!ops::supports_default_grouped_linear_delta_fastpath(
                layer.geom.q_heads, layer.geom.v_heads,
                layer.geom.head_k_dim, layer.geom.head_v_dim,
                layer.geom.kernel, layer.geom.conv_rows)) {
            return false;
        }
    }
    const size_t per_layer_dummy_elems = 3u * maxGdnVDim_;
    const size_t total_dummy_bytes = static_cast<size_t>(std::max(1, st.num_stage_linear)) * per_layer_dummy_elems * sizeof(bf16);
    if (!st.rollbackDummy.valid() || st.rollbackDummy.size_bytes() < total_dummy_bytes) {
        return false;
    }

    RecurrentCheckpointPtrs ptrs{};
    BindStageCheckpoint(st, s, ptrs);
    auto& actx = st.ctx->aurex();
    if (!st.l0Rollback) {
        st.l0Rollback = std::make_unique<L0RollbackCache>();
        st.l0Rollback->actx = &actx;
        ze_host_mem_alloc_desc_t hdesc{ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC, nullptr, 0};
        ze_device_mem_alloc_desc_t mdesc{ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC, nullptr, 0, 0};
        const size_t hbytes = static_cast<size_t>(kMaxMtpLinearLayers) * sizeof(int);
        if (zeMemAllocHost(actx.ze_context(), &hdesc, hbytes, 64,
                           reinterpret_cast<void**>(&st.l0Rollback->h_conv_heads)) != ZE_RESULT_SUCCESS ||
            zeMemAllocDevice(actx.ze_context(), &mdesc, hbytes, 64, actx.ze_device(),
                             reinterpret_cast<void**>(&st.l0Rollback->d_conv_heads)) != ZE_RESULT_SUCCESS) {
            st.l0Rollback.reset();
            return false;
        }
        st.l0Rollback->events = std::make_unique<aurex::EventPool>(actx, 2, true, false);
    }
    auto& rb = *st.l0Rollback;
    float* ckpt = st.checkpoint.data_as<float>();
    bf16* dummy_base = st.rollbackDummy.data_as<bf16>();
    const auto tails = IndexerTails(st, s);
    const void* ring_ptr = tails.empty() ? nullptr : tails.front().second;
    const void* state_ptr0 = (st.num_stage_linear > 0) ? ptrs.linear_state[0] : nullptr;
    if (!rb.signal_cl) {
        ze_command_list_desc_t cld{ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC, nullptr, actx.compute_ordinal(), 0};
        if (zeCommandListCreate(actx.ze_context(), actx.ze_device(), &cld, &rb.signal_cl) != ZE_RESULT_SUCCESS ||
            zeCommandListAppendBarrier(rb.signal_cl, rb.events->event(0), 0, nullptr) != ZE_RESULT_SUCCESS ||
            zeCommandListClose(rb.signal_cl) != ZE_RESULT_SUCCESS) {
            if (rb.signal_cl) { (void)zeCommandListDestroy(rb.signal_cl); rb.signal_cl = nullptr; }
            return false;
        }
    }
    int slot = -1;
    int empty_slot = -1;
    int lru_slot = 0;
    uint64_t lru_clock = UINT64_MAX;
    for (int i = 0; i < L0RollbackCache::kMaxEntries; ++i) {
        const auto& e = rb.entries[static_cast<size_t>(i)];
        if (e.valid &&
            e.session_id == s.session_instance_id() &&
            e.session_gen == s.buffer_generation() &&
            e.ckpt_ptr == ckpt &&
            e.lin_in_ptr == st.linearInputs.data() &&
            e.state_ptr0 == state_ptr0 &&
            e.ple_ptr == ptrs.ple_conv &&
            e.dummy_out_ptr == dummy_base &&
            e.ring_ptr == ring_ptr &&
            (!st.is_first_stage || e.ple_row_cl[0] != nullptr)) {
            slot = i;
            break;
        }
        if (!e.valid && empty_slot < 0) empty_slot = i;
        if (e.last_used < lru_clock) { lru_clock = e.last_used; lru_slot = i; }
    }
    if (slot < 0) {
        slot = (empty_slot >= 0) ? empty_slot : lru_slot;
        auto& e = rb.entries[static_cast<size_t>(slot)];
        rb.destroy_entry(e);
        ze_command_list_desc_t cld{ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC, nullptr, actx.compute_ordinal(), 0};
        if (st.is_first_stage) {
            const size_t pleRowBytes = static_cast<size_t>(hcHidden_) * sizeof(float);
            const float* ckpt_ple = ckpt + static_cast<size_t>(st.num_stage_linear) * static_cast<size_t>(layerChunks_) * 4u;
            for (int r = 0; r < 9; ++r) {
                if (zeCommandListCreate(actx.ze_context(), actx.ze_device(), &cld, &e.ple_row_cl[r]) != ZE_RESULT_SUCCESS ||
                    zeCommandListAppendMemoryCopy(
                        e.ple_row_cl[r],
                        ptrs.ple_conv + static_cast<size_t>(r) * static_cast<size_t>(hcHidden_),
                        ckpt_ple + static_cast<size_t>(r) * static_cast<size_t>(hcHidden_),
                        pleRowBytes, nullptr, 0, nullptr) != ZE_RESULT_SUCCESS ||
                    zeCommandListClose(e.ple_row_cl[r]) != ZE_RESULT_SUCCESS) {
                    rb.destroy_entry(e);
                    return false;
                }
            }
        }
        e.session_id = s.session_instance_id();
        e.session_gen = s.buffer_generation();
        e.ckpt_ptr = ckpt;
        e.lin_in_ptr = st.linearInputs.data();
        e.state_ptr0 = state_ptr0;
        e.ple_ptr = ptrs.ple_conv;
        e.dummy_out_ptr = dummy_base;
        e.ring_ptr = ring_ptr;
        e.valid = true;
    }
    auto& entry = rb.entries[static_cast<size_t>(slot)];
    entry.last_used = ++rb.use_clock;

    ze_command_list_handle_t& gcl = entry.gdn_cl[emitted - 1];
    if (!gcl) {
        ze_command_list_desc_t cld{ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC, nullptr, actx.compute_ordinal(), 0};
        if (zeCommandListCreate(actx.ze_context(), actx.ze_device(), &cld, &gcl) != ZE_RESULT_SUCCESS) {
            gcl = nullptr;
            return false;
        }
        if (st.num_stage_linear > 0) {
            const size_t convBytes = static_cast<size_t>(convFloats_) * sizeof(float);
            const size_t headBytes = static_cast<size_t>(st.num_stage_linear) * sizeof(int);
            if (zeCommandListAppendMemoryCopy(gcl, rb.d_conv_heads, rb.h_conv_heads, headBytes, nullptr, 0, nullptr) != ZE_RESULT_SUCCESS) {
                (void)zeCommandListDestroy(gcl); gcl = nullptr; return false;
            }
            for (int li = 0; li < st.num_stage_linear; ++li) {
                const float* src_conv = ckpt + static_cast<size_t>(li * layerChunks_ + stateChunks_) * 4u;
                if (zeCommandListAppendMemoryCopy(gcl, ptrs.linear_conv[li], src_conv, convBytes, nullptr, 0, nullptr) != ZE_RESULT_SUCCESS) {
                    (void)zeCommandListDestroy(gcl); gcl = nullptr; return false;
                }
            }
            if (zeCommandListAppendBarrier(gcl, nullptr, 0, nullptr) != ZE_RESULT_SUCCESS) {
                (void)zeCommandListDestroy(gcl); gcl = nullptr; return false;
            }
            int li = 0;
            for (int l = st.layer_begin; l < st.layer_end; ++l) {
                const auto& layer = st.backend->layers_[static_cast<size_t>(l)];
                if (!layer.is_linear) continue;
                const float* ckpt_state = ckpt + static_cast<size_t>(li) * static_cast<size_t>(layerChunks_) * 4u;
                const bf16* lin_in = st.linearInputs.data_as<bf16>() +
                    static_cast<size_t>(l - st.layer_begin) * 4u * static_cast<size_t>(linearAllDim_);
                bf16* dummy_out = dummy_base + static_cast<size_t>(li) * per_layer_dummy_elems;
                if (emitted == 1) {
                    aurex::l0::append_gdn_decode_esimd_bf16_l0(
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
                    aurex::l0::append_gdn_decode_2step_esimd_bf16_l0(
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
                    aurex::l0::append_gdn_decode_3step_esimd_bf16_l0(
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
            if (zeCommandListAppendBarrier(gcl, nullptr, 0, nullptr) != ZE_RESULT_SUCCESS) {
                (void)zeCommandListDestroy(gcl); gcl = nullptr; return false;
            }
        }
        if (zeCommandListClose(gcl) != ZE_RESULT_SUCCESS) {
            (void)zeCommandListDestroy(gcl); gcl = nullptr; return false;
        }
    }

    if (tails.empty()) ringSlots = 0;
    if (ringSlots > 0 && !entry.ring_cl[static_cast<size_t>(ringSlots - 1)]) {
        ze_command_list_handle_t rcl = nullptr;
        ze_command_list_desc_t cld{ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC, nullptr, actx.compute_ordinal(), 0};
        bool ok = zeCommandListCreate(actx.ze_context(), actx.ze_device(), &cld, &rcl) == ZE_RESULT_SUCCESS;
        const size_t bytes = static_cast<size_t>(ringSlots) *
            static_cast<size_t>(st.backend->cfg_.indexer_head_dim) * sizeof(bf16);
        for (const auto& [saved, live] : tails) {
            ok = ok && zeCommandListAppendMemoryCopy(rcl, live, saved, bytes, nullptr, 0, nullptr) == ZE_RESULT_SUCCESS;
        }
        ok = ok && zeCommandListClose(rcl) == ZE_RESULT_SUCCESS;
        if (!ok) {
            if (rcl) (void)zeCommandListDestroy(rcl);
            return false;
        }
        entry.ring_cl[static_cast<size_t>(ringSlots - 1)] = rcl;
    }

    s.InvalidateMtpRestoreState();
    int li = 0;
    for (int l = st.layer_begin; l < st.layer_end; ++l) {
        auto& c = s.layerCaches_[static_cast<size_t>(l)];
        if (st.backend->layers_[static_cast<size_t>(l)].is_linear) {
            rb.h_conv_heads[li++] = st.convHeads[static_cast<size_t>(l)] % 3;
            c.linear_conv_head = (st.convHeads[static_cast<size_t>(l)] + emitted) % 3;
            c.device_state_dirty = true;
            if (c.linear_conv_head_dev != nullptr) {
                c.linear_conv_head_device_authority = false;
                c.linear_conv_head_device_synced = false;
            }
        } else {
            if (c.indexer_k_tail_only) {
                c.num_compressed_blocks = std::min(c.num_compressed_blocks, (st.length + emitted) / 4);
            } else {
                c.num_compressed_blocks = st.blocks[static_cast<size_t>(l)];
            }
        }
    }
    if (st.is_first_stage) {
        s.ple_state_.prev_tokens = st.pleTokens;
        s.ple_state_.conv_head = (st.pleHead + emitted) % 9;
    }

    ze_command_list_handle_t batch[12]{};
    uint32_t batch_n = 0;
    batch[batch_n++] = gcl;
    if (st.is_first_stage) {
        for (int k = emitted; k < 9; ++k) {
            batch[batch_n++] = entry.ple_row_cl[(st.pleHead + k) % 9];
        }
    }
    if (ringSlots > 0) batch[batch_n++] = entry.ring_cl[static_cast<size_t>(ringSlots - 1)];
    batch[batch_n++] = rb.signal_cl;
    rb.events->reset(0);
    if (zeCommandQueueExecuteCommandLists(actx.ze_compute_queue(), batch_n, batch, nullptr) != ZE_RESULT_SUCCESS) {
        return false;
    }
    rb.pending = true;
    return true;
}

bool Qwen4ExpMtpRuntime::CaptureStage(StageState& st, Qwen4ExpBnb4Backend::Session& s, bool syclAlreadyIdle) {
    // Ensure any previous step's asynchronous L0 rollback on this stage has retired
    // before reading state buffers on the Copy Engine.
    WaitStageL0Rollback(st);
    st.length = s.currentLength_;
    st.noMiss = s.consecutive_no_miss_layers_;
    bool has_dev_heads = s.graph_gdn_state_enabled_;
    if (st.is_first_stage) {
        st.pleTokens = s.ple_state_.prev_tokens;
        st.pleHead = s.ple_state_.conv_head;
        has_dev_heads = has_dev_heads || s.ple_state_.conv_head_dev.valid();
        if (s.ple_state_.conv_head_dev.valid()) {
            st.ctx->memcpy_d2h(&st.pleHead, s.ple_state_.conv_head_dev.data(), sizeof(st.pleHead));
        }
    }
    st.backend->SynchronizeGdnDeviceHeadsToHost(*st.ctx, s);
    for (int l = st.layer_begin; l < st.layer_end; ++l) {
        auto& c = s.layerCaches_[static_cast<size_t>(l)];
        st.convHeads[static_cast<size_t>(l)] = c.linear_conv_head;
        st.blocks[static_cast<size_t>(l)] = c.num_compressed_blocks;
    }
    RecurrentCheckpointPtrs ptrs{};
    BindStageCheckpoint(st, s, ptrs);
    if (syclAlreadyIdle && !has_dev_heads && TrySubmitStageL0CopyCapture(st, s, ptrs)) {
        return true;
    }
    SubmitStageCheckpoint(st, ptrs, true);
    for (const auto& [saved, live] : IndexerTails(st, s)) {
        st.ctx->queue().memcpy(saved, live,
            3u * static_cast<size_t>(st.backend->cfg_.indexer_head_dim) * sizeof(bf16));
    }
    return false;
}

bool Qwen4ExpMtpRuntime::CaptureAll(Qwen4ExpBnb4Backend::Session& headSess, bool tailSyclAlreadyIdle,
                                    std::vector<bool>& stageUsedL0Copy) {
    const size_t n = stages_.size();
    stageUsedL0Copy.assign(n, false);
    if (n == 1) {
        const bool ok = CaptureStage(*stages_[0], headSess, tailSyclAlreadyIdle);
        stageUsedL0Copy[0] = ok;
        return ok;
    }
    // Launch follower stages on their persistent StageWorkers in parallel with Stage 0.
    for (size_t s = 1; s < n; ++s) {
        auto& peer = headTarget.pp_peers_[s - 1];
        const bool stage_idle = (s == n - 1) ? tailSyclAlreadyIdle : stages_[s]->syclQueueIdle;
        auto& peer_sess = StageSession(headSess, s);
        peer.worker->Submit([&, s, stage_idle]() {
            stageUsedL0Copy[s] = CaptureStage(*stages_[s], peer_sess, stage_idle);
        });
    }
    std::exception_ptr first_err;
    try {
        stageUsedL0Copy[0] = CaptureStage(*stages_[0], headSess, stages_[0]->syclQueueIdle);
    } catch (...) {
        first_err = std::current_exception();
    }
    for (size_t s = 1; s < n; ++s) {
        std::exception_ptr err = headTarget.pp_peers_[s - 1].worker->Wait();
        if (!first_err && err) first_err = err;
    }
    if (first_err) std::rethrow_exception(first_err);
    bool all_l0 = true;
    for (bool v : stageUsedL0Copy) all_l0 = all_l0 && v;
    return all_l0;
}

void Qwen4ExpMtpRuntime::RestoreStage(StageState& st, Qwen4ExpBnb4Backend::Session& s,
                                      int keepPleRows, bool skipLinearState, bool publishGdnHeads) {
    s.InvalidateMtpRestoreState();
    for (int l = st.layer_begin; l < st.layer_end; ++l) {
        auto& c = s.layerCaches_[static_cast<size_t>(l)];
        c.linear_conv_head = st.convHeads[static_cast<size_t>(l)];
        if (c.indexer_k_tail_only) {
            c.num_compressed_blocks = std::min(c.num_compressed_blocks, (st.length + keepPleRows) / 4);
        } else {
            c.num_compressed_blocks = st.blocks[static_cast<size_t>(l)];
        }
        if (c.linear_state.valid()) c.device_state_dirty = true;
    }
    RecurrentCheckpointPtrs ptrs{};
    BindStageCheckpoint(st, s, ptrs);
    SubmitStageCheckpoint(st, ptrs, false, keepPleRows, skipLinearState);
    if (publishGdnHeads) {
        st.backend->PublishGdnHostHeadsToDevice(*st.ctx, s);
    }
    if (st.is_first_stage) {
        s.ple_state_.prev_tokens = st.pleTokens;
        s.ple_state_.conv_head = st.pleHead;
        if (publishGdnHeads && s.ple_state_.conv_head_dev.valid()) {
            st.ctx->memcpy_h2d(s.ple_state_.conv_head_dev.data(), &st.pleHead, sizeof(st.pleHead));
        }
    }
    s.currentLength_ = st.length;
    s.consecutive_no_miss_layers_ = st.noMiss;
}

bool Qwen4ExpMtpRuntime::RollbackStage(StageState& st, Qwen4ExpBnb4Backend::Session& s,
                                       const std::array<int, 4>& proposal, int start, int emitted,
                                       bool verifyOrder, int width) {
    // The L0 check compacts the ring as soon as the window crosses a block. If the accepted prefix does not
    // cross it, the slots in front of the window hold rejected tokens and must come back from the checkpoint.
    const int ratio = st.backend->cfg_.indexer_compress_ratio > 0 ? st.backend->cfg_.indexer_compress_ratio : 4;
    const int used = start % ratio;
    const int ringSlots = (st.verifiedOnL0 && used + width > ratio && used + emitted < ratio) ? used : 0;
    const bool l0RollbackOk = !verifyOrder && TrySubmitStageL0Rollback(st, s, emitted, ringSlots);
    if (!l0RollbackOk) {
        RestoreStage(st, s, emitted, !verifyOrder, /*publishGdnHeads=*/false);
        if (ringSlots > 0) {
            for (const auto& [saved, live] : IndexerTails(st, s)) {
                st.ctx->queue().memcpy(live, saved, static_cast<size_t>(ringSlots) *
                    static_cast<size_t>(st.backend->cfg_.indexer_head_dim) * sizeof(bf16));
            }
        }
        const float* ckpt_base = st.checkpoint.data_as<float>();
        int linear_idx = 0;
        for (int l = st.layer_begin; l < st.layer_end; ++l) {
            auto& layer = st.backend->layers_[static_cast<size_t>(l)];
            auto& c = s.layerCaches_[static_cast<size_t>(l)];
            if (!layer.is_linear) continue;
            const float* ckpt_state = !verifyOrder
                ? (ckpt_base + static_cast<size_t>(linear_idx) * static_cast<size_t>(layerChunks_) * 4)
                : nullptr;
            ++linear_idx;
            const bf16* lin_in = st.linearInputs.data_as<bf16>() +
                static_cast<size_t>(l - st.layer_begin) * 4u * static_cast<size_t>(linearAllDim_);
            if (!verifyOrder && (emitted >= 1 && emitted <= 3) &&
                ops::supports_default_grouped_linear_delta_fastpath(
                    layer.geom.q_heads, layer.geom.v_heads,
                    layer.geom.head_k_dim, layer.geom.head_v_dim,
                    layer.geom.kernel, layer.geom.conv_rows)) {
                if (emitted == 1) {
                    aurex::gdn_decode_esimd_bf16(
                        st.ctx->aurex(), lin_in,
                        layer.linear_conv1d_weight->data_as<bf16>(),
                        layer.linear_norm_weight->data_as<float>(),
                        layer.linear_A_log->data_as<float>(),
                        layer.linear_dt_bias->data_as<bf16>(),
                        c.linear_state.data_as<float>(),
                        c.linear_conv_state.data_as<float>(),
                        st.backend->buf_.attn_out.data_as<bf16>(),
                        c.linear_conv_head, nullptr,
                        layer.geom.q_heads, layer.geom.v_heads,
                        layer.geom.eps, layer.geom.scale,
                        /*sigmoid_gate=*/true, /*commit_history=*/true,
                        /*state_in=*/ckpt_state);
                } else if (emitted == 2) {
                    aurex::gdn_decode_2step_esimd_bf16(
                        st.ctx->aurex(), lin_in,
                        layer.linear_conv1d_weight->data_as<bf16>(),
                        layer.linear_norm_weight->data_as<float>(),
                        layer.linear_A_log->data_as<float>(),
                        layer.linear_dt_bias->data_as<bf16>(),
                        c.linear_state.data_as<float>(),
                        c.linear_conv_state.data_as<float>(),
                        st.backend->buf_.attn_out.data_as<bf16>(),
                        c.linear_conv_head, nullptr,
                        layer.geom.q_heads, layer.geom.v_heads,
                        layer.geom.eps, layer.geom.scale,
                        /*sigmoid_gate=*/true, /*commit_history=*/true,
                        /*state_in=*/ckpt_state);
                } else {
                    aurex::gdn_decode_3step_esimd_bf16(
                        st.ctx->aurex(), lin_in,
                        layer.linear_conv1d_weight->data_as<bf16>(),
                        layer.linear_norm_weight->data_as<float>(),
                        layer.linear_A_log->data_as<float>(),
                        layer.linear_dt_bias->data_as<bf16>(),
                        c.linear_state.data_as<float>(),
                        c.linear_conv_state.data_as<float>(),
                        st.backend->buf_.attn_out.data_as<bf16>(),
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
                ops::run_linear_delta_prefill_gpu_batched(*st.ctx, layer.geom, weights, stateView,
                    lin_in, st.backend->buf_.attn_out.data_as<bf16>(),
                    emitted, verifyOrder, false, false, ckpt_state);
                c.linear_conv_head = stateView.conv_head;
                c.device_state_dirty = stateView.device_state_dirty;
            }
            if (c.linear_conv_head_dev != nullptr) {
                c.linear_conv_head_device_authority = false;
                c.linear_conv_head_device_synced = false;
            }
        }
        if (st.is_first_stage) {
            s.ple_state_.conv_head = (st.pleHead + emitted) % 9;
            if (s.ple_state_.conv_head_dev.valid()) {
                st.ctx->memcpy_h2d(s.ple_state_.conv_head_dev.data(), &s.ple_state_.conv_head,
                                   sizeof(s.ple_state_.conv_head));
            }
        }
    }
    if (st.is_first_stage) {
        std::array<int64_t, 64> ngrams{};
        std::array<int, 2> prev{};
        st.backend->ple_.compute_ngram_ids_pure(s.ple_state_, proposal.data(), emitted, ngrams.data(), prev);
        s.ple_state_.prev_tokens = prev;
    }
    s.currentLength_ = start + emitted;
    s.consecutive_no_miss_layers_ = 0;
    if (!l0RollbackOk) {
        st.syclQueueIdle = false;
    }
    return l0RollbackOk;
}

bool Qwen4ExpMtpRuntime::RollbackAll(Qwen4ExpBnb4Backend::Session& headSess,
                                     const std::array<int, 4>& proposal, int start, int emitted,
                                     bool verifyOrder, int width) {
    const size_t n = stages_.size();
    if (n == 1) {
        return RollbackStage(*stages_[0], headSess, proposal, start, emitted, verifyOrder, width);
    }
    std::vector<bool> ok(n, false);
    for (size_t s = 1; s < n; ++s) {
        auto& peer = headTarget.pp_peers_[s - 1];
        auto& peer_sess = StageSession(headSess, s);
        peer.worker->Submit([&, s]() {
            ok[s] = RollbackStage(*stages_[s], peer_sess, proposal, start, emitted, verifyOrder, width);
        });
    }
    std::exception_ptr first_err;
    try {
        ok[0] = RollbackStage(*stages_[0], headSess, proposal, start, emitted, verifyOrder, width);
    } catch (...) {
        first_err = std::current_exception();
    }
    for (size_t s = 1; s < n; ++s) {
        std::exception_ptr err = headTarget.pp_peers_[s - 1].worker->Wait();
        if (!first_err && err) first_err = err;
    }
    if (first_err) std::rethrow_exception(first_err);
    return ok.back();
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
    // AILA_Q4E_MTP_PROMPT_LOOKUP: when the current ending has occurred before in this session, the window grows with the
    // tokens that followed it there. The decision looks only at earlier tokens, never at the tokens it adds, so the
    // sampled distribution stays exact.
    constexpr int kLookupMin = 5;      // matching tokens before copied tokens may follow the model's own draft
    constexpr int kLookupSure = 12;    // matching tokens that also replace the model's draft
    const bool do_sample = sampling != nullptr && sampling->config.do_sample &&
        !sampling->config.has_penalties() &&
        ops::can_use_device_sampling(draftTarget_->vocab_size(), sampling->config);
    const bool apply_margin_gates = draftTarget_->cold_epoch_enabled_ && !do_sample;
    using Clock = std::chrono::steady_clock;
    const auto t0 = s_work_summary ? Clock::now() : Clock::time_point{};
    const int start = s.CurrentLength();
    const int reqWidth = maxWidth > 0 ? maxWidth : MaxWidth();
    const int limit = std::clamp(reqWidth, 2, std::min(4, capacity - start));
    const bool lookup = promptLookup_ && forcedWidth_ == 0;
    int width = forcedWidth_ > 0 ? std::min(forcedWidth_, limit) : lookup ? std::min(configuredWidth, limit) : limit;
    if (state.draft && state.draft->cache.kv_stream_enabled) {
        draft->EnsureKvHostCapacity(*state.draft, start + limit);
    }
    const auto headAllocations = headCtx.device_allocation_count();
    const auto draftAllocations = draftCtx_->device_allocation_count();

    struct CaptureHook {
        Qwen4ExpMtpRuntime* self;
        Qwen4ExpBnb4Backend::Session* session;
        bool captured = false;
        bool used_l0_copy = false;
        std::vector<bool> stage_used_l0;
        static void Run(void* p) {
            auto* h = static_cast<CaptureHook*>(p);
            if (!h->captured) {
                // Inside TryStepL0 on the tail stage, draftCtx_->queue() is already idle,
                // so all stages can launch L0 Copy Engine capture in hardware parallel with draft_cl.
                h->used_l0_copy = h->self->CaptureAll(*h->session, /*tailSyclAlreadyIdle=*/true, h->stage_used_l0);
                h->captured = true;
            }
        }
    } captureHook{this, &s, false, false, {}};

    const int vocab = draftTarget_->vocab_size();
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
    int copiedFrom = 0;
    int copyLength = 0;
    const auto appendCopy = [&](int from, int least) {
        if (!lookup || from >= limit || state.history.Size() != start) return false;
        const auto match = state.history.Find(proposal.data(), from);
        if (match.length < least) return false;
        const int taken = state.history.Take(match, proposal.data(), from, limit - from);
        if (taken <= 0) return false;
        for (int d = from; do_sample && d < from + taken; ++d) {     // a copied token is a certain draft
            const size_t at = static_cast<size_t>(d - 1) * 64u;
            std::fill_n(draftTopkIdsHost_ + at, 64, -1);
            std::fill_n(draftTopkProbsHost_ + at, 64, 0.0f);
            draftTopkIdsHost_[at] = proposal[static_cast<size_t>(d)];
            draftTopkProbsHost_[at] = 1.0f;
        }
        copiedFrom = from;
        copyLength = match.length;
        width = from + taken;
        return true;
    };
    // After a long match even the first token is copied; the draft model then only records its key and value.
    const bool sureCopy = limit > 2 && appendCopy(1, kLookupSure);
    if (sureCopy) {
        draft->Step(*state.draft, state.lastHidden.data_as<bf16>(), proposal[0], start - 1, true);
    } else {
        draft->Step(*state.draft, state.lastHidden.data_as<bf16>(), proposal[0], start - 1, false,
                    &CaptureHook::Run, &captureHook,
                    useL0DraftArgmax ? &l0DraftArgmax : nullptr,
                    useL0DraftArgmax ? &l0DraftMargin : nullptr,
                    entrySyclIdle);
    }
    bool allDraftL0 = !sureCopy && draft->LastStepUsedL0();
    // Only the tail stage's compute queue was synchronized by draft->Step L0 execution.
    if (allDraftL0 && stages_.back()->l0Rollback) stages_.back()->l0Rollback->pending = false;
    float margin1 = -1.0f;
    float margin2 = -1.0f;
    float margin3 = -1.0f;
    if (banned && !sureCopy) {
        ops::mask_banned_logits_bf16(*draftCtx_, draftTarget_->buf_.logits, 1, vocab, *banned);
    }
    if (sureCopy) {
        // proposal[1..] is already filled in
    } else if (do_sample) {
        const float u1 = uniform(sampling->rng);
        aurex::sample_topk_topp_bf16(
            draftCtx_->aurex(), draftTarget_->buf_.logits.data_as<bf16>(), vocab,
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
    for (int d = 2; !sureCopy && d < width; ++d) {
        int l0ArgD = -1;
        float l0MarginD = -1.0f;
        draft->Step(*state.draft, draftTarget_->buf_.hidden4.data_as<bf16>(), proposal[d - 1], start + d - 2, false,
                    nullptr, nullptr,
                    useL0DraftArgmax ? &l0ArgD : nullptr,
                    useL0DraftArgmax ? &l0MarginD : nullptr,
                    allDraftL0);
        allDraftL0 = allDraftL0 && draft->LastStepUsedL0();
        if (banned) {
            ops::mask_banned_logits_bf16(*draftCtx_, draftTarget_->buf_.logits, 1, vocab, *banned);
        }
        if (do_sample) {
            const float uD = uniform(sampling->rng);
            aurex::sample_topk_topp_bf16(
                draftCtx_->aurex(), draftTarget_->buf_.logits.data_as<bf16>(), vocab,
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
    if (!sureCopy) (void)appendCopy(width, kLookupMin);
    if (!captureHook.captured) {
        captureHook.used_l0_copy = CaptureAll(s, /*tailSyclAlreadyIdle=*/false, captureHook.stage_used_l0);
    }
    WaitPendingL0Capture();
    const auto t_draft = s_work_summary ? Clock::now() : Clock::time_point{};

    auto run_all_pending_swaps = [&]() {
        for (auto& st : stages_) {
            st->backend->RunPendingAdaptiveSwap(*st->ctx);
        }
    };

    struct DeferSwapGuard {
        std::vector<std::unique_ptr<StageState>>& stages;
        explicit DeferSwapGuard(std::vector<std::unique_ptr<StageState>>& s_vec) : stages(s_vec) {
            for (auto& st : stages) st->backend->defer_adaptive_swap_to_caller_ = true;
        }
        ~DeferSwapGuard() {
            for (auto& st : stages) {
                st->backend->defer_adaptive_swap_to_caller_ = false;
                try { st->backend->RunPendingAdaptiveSwap(*st->ctx); } catch (...) {}
            }
        }
    } deferSwapGuard(stages_);

    {
        struct CaptureInputsGuard {
            std::vector<std::unique_ptr<StageState>>& stages;
            ~CaptureInputsGuard() {
                for (auto& st : stages) {
                    st->backend->verification_linear_inputs_for_test_ = nullptr;
                    st->backend->mtp_sycl_idle_for_l0_ = false;
                    st->backend->dflash2_capture_.indexer_tail_rollback_safe = false;
                }
            }
        } captureInputs{stages_};

        for (size_t si = 0; si < stages_.size(); ++si) {
            auto& st = *stages_[si];
            st.backend->verification_linear_inputs_for_test_ = st.linearInputs.data_as<bf16>();
            st.backend->dflash2_capture_.indexer_tail_rollback_safe = st.indexerTail.valid();
            const bool st_cap_l0 = si < captureHook.stage_used_l0.size() && captureHook.stage_used_l0[si];
            const bool st_sycl_idle = (si == stages_.size() - 1) ? allDraftL0 : st.syclQueueIdle;
            st.backend->mtp_sycl_idle_for_l0_ = (st_cap_l0 && st_sycl_idle && !do_sample && !banned);
        }
        ForwardOptions options{SnapshotPolicy::None, true};
        options.decode_verification = true;
        options.host_token_ids = proposal.data();
        options.keep_logits_on_tail_stage = headTarget.is_pipeline_head();
        headTarget.ForwardImpl(headCtx, s, ids.data_as<int>(), width, false, options);
    }
    for (auto& st : stages_) st->verifiedOnL0 = st->backend->last_forward_was_l0_;

    // Track whether non-tail stages stayed off SYCL during verification (for next step's L0 Copy Capture).
    for (size_t si = 0; si + 1 < stages_.size(); ++si) {
        stages_[si]->syclQueueIdle = stages_[si]->backend->last_forward_was_l0_;
    }

    const auto t_verify = s_work_summary ? Clock::now() : Clock::time_point{};
    std::array<int, 4> finalTokens{};
    int emitted = 1;
    bool kvOnlyPreSubmitted = false;
    const size_t hcStride = static_cast<size_t>(hcHidden_);
    if (banned) {
        ops::mask_banned_logits_bf16(*draftCtx_, draftTarget_->buf_.logits, width, vocab, *banned);
    }
    if (do_sample) {
        draftCtx_->queue().memcpy(hiddenRows.data(), draftTarget_->buf_.hidden4.data(),
                                  size_t(width) * hcStride * sizeof(bf16));
        std::array<float, 4> u_target{};
        for (int r = 0; r < width; ++r) u_target[r] = uniform(sampling->rng);
        sycl::event verifySampleEv = aurex::sample_topk_topp_rows_bf16(
            draftCtx_->aurex(), draftTarget_->buf_.logits.data_as<bf16>(), width, vocab,
            inv_temp, eff_k, top_p, u_target.data(),
            sampleIdsHost_, targetTopkIdsHost_, targetTopkProbsHost_);
        try {
            (void)verifySampleEv.get_info<sycl::info::event::command_execution_status>();
        } catch (...) {}
        state.draft->cache.num_compressed_blocks = savedDraftBlocksAfterStep1;
        draft->Step(*state.draft, hiddenRows.data_as<bf16>(), proposal[1], start, true);
        kvOnlyPreSubmitted = true;
        try {
            (void)draftCtx_->queue().ext_oneapi_submit_barrier()
                .get_info<sycl::info::event::command_execution_status>();
        } catch (...) {}
        run_all_pending_swaps();
        verifySampleEv.wait_and_throw();
        for (int r = 0; r < width; ++r) {
            if (sampleIdsHost_[r] < 0 || sampleIdsHost_[r] >= vocab) {
                throw std::runtime_error("MTP target verification returned nonfinite or invalid logits");
            }
        }

        // Exact lossless speculative rejection sampling (Leviathan et al. 2023).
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
        if (!banned && draftTarget_->last_l0_argmax_rows_ == width) {
            for (int r = 0; r < width; ++r) {
                const auto& lr = draftTarget_->last_l0_argmax_[static_cast<size_t>(r)];
                if (lr.nonfinite || lr.index < 0 || lr.index >= vocab)
                    throw std::runtime_error("MTP nonfinite/invalid L0 greedy logits");
                selected[r].index = lr.index;
                selected[r].value = lr.top1;
                selected[r].nonfinite = lr.nonfinite;
            }
            run_all_pending_swaps();
        } else if (width >= 2 && width <= 4 && greedyResultHost != nullptr) {
            draftCtx_->queue().memcpy(hiddenRows.data(), draftTarget_->buf_.hidden4.data(),
                                      size_t(width) * hcStride * sizeof(bf16));
            sycl::event verifyGreedyEv = ops::greedy_bf16(
                *draftCtx_, draftTarget_->buf_.logits.data_as<bf16>(), vocab,
                greedyPartials.data_as<ops::GreedyResult>(), greedyResultHost, width);
            try {
                (void)verifyGreedyEv.get_info<sycl::info::event::command_execution_status>();
            } catch (...) {}
            state.draft->cache.num_compressed_blocks = savedDraftBlocksAfterStep1;
            draft->Step(*state.draft, hiddenRows.data_as<bf16>(), proposal[1], start, true);
            kvOnlyPreSubmitted = true;
            try {
                (void)draftCtx_->queue().ext_oneapi_submit_barrier()
                    .get_info<sycl::info::event::command_execution_status>();
            } catch (...) {}
            run_all_pending_swaps();
            verifyGreedyEv.wait_and_throw();
            for (int r = 0; r < width; ++r) {
                selected[r] = greedyResultHost[r];
                if (selected[r].nonfinite || selected[r].index < 0 || selected[r].index >= vocab)
                    throw std::runtime_error("MTP nonfinite/invalid greedy logits");
            }
        } else {
            run_all_pending_swaps();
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
        draftCtx_->queue().memcpy(state.lastHidden.data(),
                                  hiddenRows.data_as<bf16>() + size_t(emitted - 1) * hcStride,
                                  hcStride * sizeof(bf16));
        if (emitted == 1) {
            state.draft->cache.num_compressed_blocks = savedDraftBlocksAfterStep1;
        }
    } else if (!do_sample && !banned && draftTarget_->last_l0_argmax_rows_ == width &&
               draft->TryCopyHiddenL0Async(
                   state.lastHidden.data_as<bf16>(),
                   draftTarget_->buf_.hidden4.data_as<bf16>() + size_t(emitted - 1) * hcStride,
                   hcStride, state.draft ? state.draft->state_id : 0u)) {
        state.draft->cache.num_compressed_blocks = savedDraftBlocksAfterStep1;
        zeroSyclTailUsed = true;
    } else {
        draftCtx_->queue().memcpy(state.lastHidden.data(),
                                  draftTarget_->buf_.hidden4.data_as<bf16>() + size_t(emitted - 1) * hcStride,
                                  hcStride * sizeof(bf16));
        state.draft->cache.num_compressed_blocks = savedDraftBlocksAfterStep1;
    }
    if (emitted < width) {
        static const bool verifyOrder = aila::env::read_flag("AILA_Q4E_VERIFY_GDN_ORDER", false);
        const bool tailL0RollbackOk = RollbackAll(s, proposal, start, emitted, verifyOrder, width);
        if (!tailL0RollbackOk) {
            zeroSyclTailUsed = false;
        }
    }
    bool streamedTailUsedSycl = false;
    {
        const int ratio = headTarget.cfg_.indexer_compress_ratio > 0 ? headTarget.cfg_.indexer_compress_ratio : 4;
        const int committedLen = start + emitted;
        const bool crossedBlock = (committedLen / ratio) > (start / ratio) && (committedLen % ratio) > 0;
        for (size_t si = 0; si < stages_.size(); ++si) {
            auto& st = *stages_[si];
            auto& st_sess = StageSession(s, si);
            if (st.verifiedOnL0) continue;   // the L0 check has already compacted the ring
            st.backend->CommitStreamedIndexerTail(*st.ctx, st_sess, start, committedLen);
            if (crossedBlock) {
                for (int l = st.layer_begin; l < st.layer_end; ++l) {
                    const auto& lc = st_sess.layerCaches_[static_cast<size_t>(l)];
                    if (lc.indexer_k_tail_only && lc.indexer_k.valid()) {
                        st.syclQueueIdle = false;
                        if (si == stages_.size() - 1) streamedTailUsedSycl = true;
                        break;
                    }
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
            draft->Step(*state.draft, draftTarget_->buf_.hidden4.data_as<bf16>() + size_t(j) * hcStride,
                        proposal[j + 1], start + j, true,
                        nullptr, nullptr, nullptr, nullptr,
                        /*syclQueueIdle=*/(allKvL0 && !streamedTailUsedSycl), /*asyncKvSlot=*/j);
            allKvL0 = allKvL0 && draft->LastStepUsedL0();
        }
        state.syclQueueIdleAfterTail = allKvL0 && !streamedTailUsedSycl;
    } else if (emitted >= 2) {
        for (int j = 0; j + 1 < emitted; ++j) {
            draft->Step(*state.draft, draftTarget_->buf_.hidden4.data_as<bf16>() + size_t(j) * hcStride,
                        proposal[j + 1], start + j, true);
        }
    }
    state.length = s.currentLength_;
    state.maxValidDraftLength = state.length;
    if (promptLookup_ && state.history.Size() == start) {
        for (int d = 0; d < emitted; ++d) state.history.Append(proposal[static_cast<size_t>(d)]);
    }
    ++windows; accepted += (emitted > 1 ? 1 : 0);
    if (copiedFrom > 0) {
        ++copyWindows_; copyProposed_ += width - copiedFrom; copyAccepted_ += std::max(0, emitted - copiedFrom);
    }
    if (!state.syclQueueIdleAfterTail) {
        try {
            (void)draftCtx_->queue().ext_oneapi_submit_barrier()
                .get_info<sycl::info::event::command_execution_status>();
        } catch (...) {}
    }
    if (s_work_summary) {
        const auto t_end = Clock::now();
        auto ms = [](Clock::time_point a, Clock::time_point b) {
            return std::chrono::duration<double, std::milli>(b - a).count();
        };
        AILA_LOG_INFO("[Q4E MtpWindow] pos=%d count=%d emitted=%d accepted=%d window_ms=%.3f draft_ms=%.3f verify_ms=%.3f tail_ms=%.3f m1=%.2f m2=%.2f m3=%.2f copy_from=%d copy_len=%d l0=%d",
            start, width, emitted, emitted - 1,
            ms(t0, t_end), ms(t0, t_draft), ms(t_draft, t_verify), ms(t_verify, t_end),
            margin1, margin2, margin3, copiedFrom, copyLength, stages_.back()->verifiedOnL0 ? 1 : 0);
    }
    if (headCtx.device_allocation_count() != headAllocations ||
        draftCtx_->device_allocation_count() != draftAllocations) {
        throw std::runtime_error("MTP window unexpectedly allocated device memory");
    }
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

Qwen4ExpMtpRuntime::StageState& Qwen4ExpMtpRuntime::GetStage0Slot(uint32_t slot) {
    if (slot == 0 || stages_.empty()) {
        return *stages_[0];
    }
    if (!stage0_slot1_) {
        const auto& src = *stages_[0];
        auto& sctx = *src.ctx;
        auto st = std::make_unique<StageState>();
        st->ctx = src.ctx;
        st->backend = src.backend;
        st->is_first_stage = src.is_first_stage;
        st->is_last_stage = src.is_last_stage;
        st->layer_begin = src.layer_begin;
        st->layer_end = src.layer_end;
        st->num_stage_layers = src.num_stage_layers;
        st->num_stage_linear = src.num_stage_linear;
        st->conv_recurrent_chunks = src.conv_recurrent_chunks;
        st->recurrent_chunks = src.recurrent_chunks;
        const size_t ckptBytes = static_cast<size_t>(std::max(1, st->recurrent_chunks)) * 4u * sizeof(float);
        st->checkpoint = Tensor::allocate(sctx, {static_cast<int64_t>(ckptBytes)}, aila::DType::u8);
        st->linearInputs = Tensor::allocate(sctx, {st->num_stage_layers, 4, linearAllDim_});
        const int64_t dummyElems = static_cast<int64_t>(std::max(1, st->num_stage_linear)) *
                                   3LL * static_cast<int64_t>(maxGdnVDim_);
        st->rollbackDummy = Tensor::allocate(sctx, {dummyElems}, aila::DType::bf16);
        stage0_slot1_ = std::move(st);
    }
    return *stage0_slot1_;
}

void Qwen4ExpMtpRuntime::DraftForSpecPingPong(
    Qwen4ExpBnb4Backend::Session& s, State& state, int pending, int maxWidth,
    const aila::inference::SamplingInput* sampling, SpecSessionCtx& outCtx) {
    outCtx = SpecSessionCtx{};
    auto& tailSess = StageSession(s, stages_.size() - 1);
    const int start = tailSess.CurrentLength();
    const int reqWidth = maxWidth > 0 ? maxWidth : configuredWidth;
    int width = std::clamp(reqWidth, 2, std::min(4, capacity - start));
    if (state.draft && state.draft->cache.kv_stream_enabled) {
        draft->EnsureKvHostCapacity(*state.draft, start + width);
    }

    const int vocab = draftTarget_->vocab_size();
    const bool do_sample = sampling != nullptr && sampling->config.do_sample &&
        !sampling->config.has_penalties() &&
        ops::can_use_device_sampling(vocab, sampling->config);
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
                nullptr, nullptr,
                useL0DraftArgmax ? &l0DraftArgmax : nullptr,
                useL0DraftArgmax ? &l0DraftMargin : nullptr,
                entrySyclIdle);
    bool allDraftL0 = draft->LastStepUsedL0();
    if (allDraftL0 && stages_.back()->l0Rollback) stages_.back()->l0Rollback->pending = false;

    if (banned) {
        ops::mask_banned_logits_bf16(*draftCtx_, draftTarget_->buf_.logits, 1, vocab, *banned);
    }
    if (do_sample) {
        const float u1 = uniform(sampling->rng);
        aurex::sample_topk_topp_bf16(
            draftCtx_->aurex(), draftTarget_->buf_.logits.data_as<bf16>(), vocab,
            inv_temp, eff_k, top_p, u1, sampleIdsHost_,
            draftTopkIdsHost_, draftTopkProbsHost_).wait_and_throw();
        proposal[1] = sampleIdsHost_[0];
        if (proposal[1] < 0 || proposal[1] >= vocab)
            throw std::runtime_error("MTP PP-Spec sampled invalid draft token");
        std::copy_n(draftTopkIdsHost_, 64, outCtx.draftTopkIds.data());
        std::copy_n(draftTopkProbsHost_, 64, outCtx.draftTopkProbs.data());
    } else if (useL0DraftArgmax && l0DraftArgmax >= 0 && l0DraftArgmax < vocab) {
        proposal[1] = l0DraftArgmax;
    } else {
        proposal[1] = Select(1)[0].index;
    }
    const int savedDraftBlocksAfterStep1 = state.draft->cache.num_compressed_blocks;

    for (int d = 2; d < width; ++d) {
        int l0ArgD = -1;
        float l0MarginD = -1.0f;
        draft->Step(*state.draft, draftTarget_->buf_.hidden4.data_as<bf16>(), proposal[d - 1], start + d - 2, false,
                    nullptr, nullptr,
                    useL0DraftArgmax ? &l0ArgD : nullptr,
                    useL0DraftArgmax ? &l0MarginD : nullptr,
                    allDraftL0);
        allDraftL0 = allDraftL0 && draft->LastStepUsedL0();
        if (banned) {
            ops::mask_banned_logits_bf16(*draftCtx_, draftTarget_->buf_.logits, 1, vocab, *banned);
        }
        if (do_sample) {
            const float uD = uniform(sampling->rng);
            aurex::sample_topk_topp_bf16(
                draftCtx_->aurex(), draftTarget_->buf_.logits.data_as<bf16>(), vocab,
                inv_temp, eff_k, top_p, uD, sampleIdsHost_,
                draftTopkIdsHost_ + static_cast<size_t>(d - 1) * 64u,
                draftTopkProbsHost_ + static_cast<size_t>(d - 1) * 64u).wait_and_throw();
            proposal[d] = sampleIdsHost_[0];
            if (proposal[d] < 0 || proposal[d] >= vocab)
                throw std::runtime_error("MTP PP-Spec sampled invalid draft token");
            std::copy_n(draftTopkIdsHost_ + static_cast<size_t>(d - 1) * 64u, 64,
                        outCtx.draftTopkIds.data() + static_cast<size_t>(d - 1) * 64u);
            std::copy_n(draftTopkProbsHost_ + static_cast<size_t>(d - 1) * 64u, 64,
                        outCtx.draftTopkProbs.data() + static_cast<size_t>(d - 1) * 64u);
        } else if (useL0DraftArgmax && l0ArgD >= 0 && l0ArgD < vocab) {
            proposal[d] = l0ArgD;
        } else {
            proposal[d] = Select(1)[0].index;
        }
    }

    // Keep draft block counter clean in case the session exits before verify.
    state.draft->cache.num_compressed_blocks = savedDraftBlocksAfterStep1;
    outCtx.session = &s;
    outCtx.state = &state;
    outCtx.proposal = proposal;
    outCtx.width = width;
    outCtx.start = start;
    outCtx.savedDraftBlocksAfterStep1 = savedDraftBlocksAfterStep1;
    outCtx.effK = eff_k;
    outCtx.doSample = do_sample;
    outCtx.allDraftL0 = allDraftL0;
    outCtx.hasDraft = true;
}

void Qwen4ExpMtpRuntime::FlushSpecStage0Rollback(uint32_t slot, PendingStage0Rollback& rb) {
    if (!rb.valid || !rb.session) {
        rb.valid = false;
        return;
    }
    auto& st0 = GetStage0Slot(slot);
    if (rb.emitted < rb.width) {
        static const bool verifyOrder = aila::env::read_flag("AILA_Q4E_VERIFY_GDN_ORDER", false);
        (void)RollbackStage(st0, *rb.session, rb.proposal, rb.start, rb.emitted, verifyOrder);
        WaitStageL0Rollback(st0);
    }
    st0.backend->CommitStreamedIndexerTail(*st0.ctx, *rb.session, rb.start, rb.start + rb.emitted);
    rb.valid = false;
}

void Qwen4ExpMtpRuntime::RunSpecStage0(
    Qwen4ExpBnb4Backend::Session& s, const SpecSessionCtx& sctx, uint32_t slot,
    const PendingStage0Rollback* prevRb) {
    auto& st0 = GetStage0Slot(slot);
    if (prevRb && prevRb->valid && prevRb->session) {
        PendingStage0Rollback rbCopy = *prevRb;
        FlushSpecStage0Rollback(slot, rbCopy);
    }
    const bool capL0 = CaptureStage(st0, s, /*syclAlreadyIdle=*/st0.syclQueueIdle);
    WaitStageL0Capture(st0);

    if (!headTarget.embed_host_.valid()) {
        headCtx.memcpy_h2d(ids.data(), sctx.proposal.data(), static_cast<size_t>(sctx.width) * sizeof(int));
    }

    struct Stage0Guard {
        Qwen4ExpBnb4Backend* b;
        ~Stage0Guard() {
            b->verification_linear_inputs_for_test_ = nullptr;
            b->mtp_sycl_idle_for_l0_ = false;
            b->defer_adaptive_swap_to_caller_ = false;
        }
    } guard{st0.backend};

    st0.backend->defer_adaptive_swap_to_caller_ = true;
    st0.backend->verification_linear_inputs_for_test_ = st0.linearInputs.data_as<bf16>();
    st0.backend->mtp_sycl_idle_for_l0_ = (capL0 && st0.syclQueueIdle && !sctx.doSample);

    headTarget.ForwardVerifyStage0(
        headCtx, s,
        headTarget.embed_host_.valid() ? nullptr : ids.data_as<int>(),
        sctx.proposal.data(), sctx.width, slot, nullptr, 0);

    st0.syclQueueIdle = st0.backend->last_forward_was_l0_;
}

aila::inference::DecodeWindowResult Qwen4ExpMtpRuntime::RunSpecStageTailAndDraft(
    Qwen4ExpBnb4Backend::Session& s, State& state, SpecSessionCtx& sctx, uint32_t slot,
    const aila::inference::DecodeWindowSelector& acceptFirst,
    const aila::inference::SamplingInput* sampling,
    PendingStage0Rollback& outStage0Rb,
    bool draftNext, int nextPendingLimit, const aila::inference::SamplingInput* nextSampling) {
    outStage0Rb = {};
    auto& stTail = *stages_.back();
    auto& tailSess = StageSession(s, stages_.size() - 1);
    const int width = sctx.width;
    const int start = sctx.start;
    const int vocab = draftTarget_->vocab_size();
    const bool do_sample = sctx.doSample && sampling != nullptr && sampling->config.do_sample;
    const std::vector<int>* banned = (sampling && sampling->bannedTokenIds && !sampling->bannedTokenIds->empty())
        ? sampling->bannedTokenIds : nullptr;
    const float inv_temp = do_sample ? (1.0f / std::max(sampling->config.temperature, 1e-6f)) : 1.0f;
    const int eff_k = sctx.effK;
    const float top_p = do_sample ? std::clamp(sampling->config.top_p, 1e-6f, 1.0f) : 1.0f;
    std::uniform_real_distribution<float> uniform(0.0f, 1.0f);

    const bool capL0 = CaptureStage(stTail, tailSess, /*syclAlreadyIdle=*/sctx.allDraftL0);
    WaitStageL0Capture(stTail);

    int tailArgmaxRows = 0;
    std::array<aurex::ArgmaxMarginResult, 4> tailArgmax{};
    {
        struct TailGuard {
            Qwen4ExpBnb4Backend* b;
            ~TailGuard() {
                b->verification_linear_inputs_for_test_ = nullptr;
                b->mtp_sycl_idle_for_l0_ = false;
                b->defer_adaptive_swap_to_caller_ = false;
            }
        } guard{stTail.backend};

        stTail.backend->defer_adaptive_swap_to_caller_ = true;
        stTail.backend->verification_linear_inputs_for_test_ = stTail.linearInputs.data_as<bf16>();
        stTail.backend->mtp_sycl_idle_for_l0_ = (capL0 && sctx.allDraftL0 && !do_sample && !banned);

        (void)headTarget.ForwardVerifyStageTail(
            s, width, slot, nullptr, 0, &tailArgmaxRows, &tailArgmax);
    }

    std::array<int, 4> finalTokens{};
    int emitted = 1;
    const size_t hcStride = static_cast<size_t>(hcHidden_);
    if (banned) {
        ops::mask_banned_logits_bf16(*draftCtx_, draftTarget_->buf_.logits, width, vocab, *banned);
    }
    if (do_sample) {
        std::array<float, 4> u_target{};
        for (int r = 0; r < width; ++r) u_target[r] = uniform(sampling->rng);
        aurex::sample_topk_topp_rows_bf16(
            draftCtx_->aurex(), draftTarget_->buf_.logits.data_as<bf16>(), width, vocab,
            inv_temp, eff_k, top_p, u_target.data(),
            sampleIdsHost_, targetTopkIdsHost_, targetTopkProbsHost_).wait_and_throw();
        for (int r = 0; r < width; ++r) {
            if (sampleIdsHost_[r] < 0 || sampleIdsHost_[r] >= vocab) {
                throw std::runtime_error("MTP PP target verification returned nonfinite or invalid logits");
            }
        }

        for (int d = 1; d < width; ++d) {
            const int r = d - 1;
            const int x = sctx.proposal[d];
            const int32_t* t_ids = targetTopkIdsHost_ + static_cast<size_t>(r) * static_cast<size_t>(eff_k);
            const float* t_probs = targetTopkProbsHost_ + static_cast<size_t>(r) * static_cast<size_t>(eff_k);
            const int32_t* d_ids = sctx.draftTopkIds.data() + static_cast<size_t>(r) * 64u;
            const float* d_probs = sctx.draftTopkProbs.data() + static_cast<size_t>(r) * 64u;
            float p_x = 0.0f;
            for (int i = 0; i < eff_k; ++i) { if (t_ids[i] == x) { p_x = t_probs[i]; break; } }
            float q_x = 0.0f;
            for (int i = 0; i < eff_k; ++i) { if (d_ids[i] == x) { q_x = d_probs[i]; break; } }
            const float alpha = (q_x > 0.0f) ? std::min(1.0f, p_x / q_x) : 0.0f;
            if (uniform(sampling->rng) <= alpha) {
                finalTokens[r] = x;
                if (acceptFirst(x)) { emitted = d + 1; } else { break; }
            } else {
                float res_probs[64]{};
                float res_sum = 0.0f;
                for (int i = 0; i < eff_k; ++i) {
                    const int id = t_ids[i];
                    const float pv = (id >= 0) ? t_probs[i] : 0.0f;
                    float qv = 0.0f;
                    if (id >= 0 && pv > 0.0f) {
                        for (int j = 0; j < eff_k; ++j) { if (d_ids[j] == id) { qv = d_probs[j]; break; } }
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
        if (emitted == width) finalTokens[width - 1] = sampleIdsHost_[width - 1];
    } else {
        std::array<ops::GreedyResult, 4> selected{};
        if (!banned && tailArgmaxRows == width) {
            for (int r = 0; r < width; ++r) {
                const auto& lr = tailArgmax[static_cast<size_t>(r)];
                if (lr.nonfinite || lr.index < 0 || lr.index >= vocab)
                    throw std::runtime_error("MTP PP-Spec nonfinite/invalid L0 greedy logits");
                selected[r].index = lr.index;
                selected[r].value = lr.top1;
                selected[r].nonfinite = lr.nonfinite;
            }
        } else {
            selected = Select(width);
        }
        for (int r = 0; r < width; ++r) finalTokens[r] = selected[r].index;
        for (int d = 1; d < width; ++d) {
            if (sctx.proposal[d] == selected[d - 1].index && acceptFirst(selected[d - 1].index)) {
                emitted = d + 1;
            } else {
                break;
            }
        }
    }

    // Update lastHidden & draft KV cache on Tail GPU.
    bool zeroSyclTailUsed = false;
    if (!do_sample && !banned && tailArgmaxRows == width &&
        draft->TryCopyHiddenL0Async(
            state.lastHidden.data_as<bf16>(),
            draftTarget_->buf_.hidden4.data_as<bf16>() + size_t(emitted - 1) * hcStride,
            hcStride, state.draft ? state.draft->state_id : 0u)) {
        state.draft->cache.num_compressed_blocks = sctx.savedDraftBlocksAfterStep1;
        zeroSyclTailUsed = true;
    } else {
        draftCtx_->queue().memcpy(
            state.lastHidden.data(),
            draftTarget_->buf_.hidden4.data_as<bf16>() + size_t(emitted - 1) * hcStride,
            hcStride * sizeof(bf16));
        state.draft->cache.num_compressed_blocks = sctx.savedDraftBlocksAfterStep1;
    }

    // Rollback Stage 1 locally & defer Stage 0 rollback to GPU 0!
    if (emitted < width) {
        static const bool verifyOrder = aila::env::read_flag("AILA_Q4E_VERIFY_GDN_ORDER", false);
        if (!RollbackStage(stTail, tailSess, sctx.proposal, start, emitted, verifyOrder)) {
            zeroSyclTailUsed = false;
        }
    }
    const int committedLen = start + emitted;
    stTail.backend->CommitStreamedIndexerTail(*stTail.ctx, tailSess, start, committedLen);
    WaitStageL0Rollback(stTail);

    // Always schedule Stage 0 completion (rollback if emitted < width, plus CommitStreamedIndexerTail).
    outStage0Rb.valid = true;
    outStage0Rb.session = &s;
    outStage0Rb.proposal = sctx.proposal;
    outStage0Rb.start = start;
    outStage0Rb.width = width;
    outStage0Rb.emitted = emitted;

    // Advance draft KV for accepted intermediate tokens (j = 0..emitted-2).
    if (emitted > 1) {
        if (zeroSyclTailUsed) {
            bool allKvL0 = true;
            for (int j = 0; j + 1 < emitted; ++j) {
                draft->Step(*state.draft,
                            draftTarget_->buf_.hidden4.data_as<bf16>() + size_t(j) * hcStride,
                            sctx.proposal[j + 1], start + j, /*kvOnly=*/true,
                            nullptr, nullptr, nullptr, nullptr,
                            /*syclQueueIdle=*/allKvL0, /*asyncKvSlot=*/j);
                allKvL0 = allKvL0 && draft->LastStepUsedL0();
            }
            zeroSyclTailUsed = allKvL0;
        } else {
            draftCtx_->queue().memcpy(hiddenRows.data(), draftTarget_->buf_.hidden4.data(),
                                      size_t(emitted - 1) * hcStride * sizeof(bf16));
            for (int j = 0; j + 1 < emitted; ++j) {
                draft->Step(*state.draft,
                            hiddenRows.data_as<bf16>() + size_t(j) * hcStride,
                            sctx.proposal[j + 1], start + j, /*kvOnly=*/true);
            }
        }
    }

    state.length = committedLen;
    state.maxValidDraftLength = committedLen;
    state.syclQueueIdleAfterTail = zeroSyclTailUsed;
    ++windows;
    accepted += (emitted > 1 ? 1 : 0);

    aila::inference::DecodeWindowResult res{};
    res.tokenId = finalTokens[0];
    if (emitted >= 2) res.bonusTokenId = finalTokens[1];
    res.consumedInputs = emitted;
    res.cacheLength = committedLen;
    res.firstTokenCached = (emitted >= 2);
    res.extraBonusCount = std::max(0, emitted - 2);
    for (int i = 0; i < res.extraBonusCount; ++i) {
        res.extraBonusTokenIds[i] = finalTokens[2 + i];
    }

    sctx.hasDraft = false;
    const int nextAnchor = finalTokens[emitted - 1];
    const int remAfter = nextPendingLimit - emitted;
    if (draftNext && remAfter >= 2 && committedLen + 2 <= capacity &&
        acceptFirst(nextAnchor)) {
        const int nextMaxW = std::min(remAfter, configuredWidth);
        DraftForSpecPingPong(s, state, nextAnchor, nextMaxW, nextSampling, sctx);
    }
    return res;
}

namespace {

struct PdMtpDraftHeader {
    char magic[8];
    uint32_t version;
    int32_t length;
    int32_t kv_tokens;
    int32_t kv_is_int8;
    int32_t hc_hidden;
    int32_t num_compressed_blocks;
    int32_t indexer_k_is_tail_only;
    int32_t indexer_k_rows;
    uint64_t payload_bytes;
};
static_assert(sizeof(PdMtpDraftHeader) == 48, "PdMtpDraftHeader layout must stay stable");
constexpr char kPdMtpMagic[8] = {'A', 'I', 'L', 'A', 'M', 'T', 'P', '1'};
constexpr uint32_t kPdMtpVersion = 1;
constexpr char kPdMtpSnapshotsMagic[4] = {'S', 'N', 'P', 'S'};
constexpr uint32_t kPdMtpMaxSerializedSnapshots = 8;

struct PdMtpSnapshotsTailHeader {
    char magic[4];
    uint32_t count;
};
struct PdMtpSnapshotRecordHeader {
    int32_t length;
    uint32_t hidden_elems;
    uint32_t idx_tail_elems;
    uint32_t reserved;
};
static_assert(sizeof(PdMtpSnapshotsTailHeader) == 8, "PdMtpSnapshotsTailHeader size");
static_assert(sizeof(PdMtpSnapshotRecordHeader) == 16, "PdMtpSnapshotRecordHeader size");

size_t CheckedAddMtp(size_t a, size_t b) {
    if (b > (std::numeric_limits<size_t>::max)() - a) {
        throw std::overflow_error("PD MTP draft transfer byte size overflow");
    }
    return a + b;
}

} // namespace

size_t Qwen4ExpMtpRuntime::EstimatePdDraftBytes(const State& state) const {
    if (!draft || !state.valid || state.length <= 0 || state.gpuSuspended || !state.draft) {
        return 0;
    }
    const auto& cache = state.draft->cache;
    const int kv_tokens = std::max(0, state.length - 1);
    const int comp_blocks = std::max(0, cache.num_compressed_blocks);
    const bool tail_only = cache.indexer_k_tail_only;
    const int idx_rows = tail_only ? (kv_tokens > 0 ? 8 : 0) : kv_tokens;
    const size_t elem_bytes = state.draft->kv_host_int8 ? 1u : sizeof(bf16);
    const size_t row_bytes = 256u * elem_bytes;

    size_t total = sizeof(PdMtpDraftHeader);
    total = CheckedAddMtp(total, static_cast<size_t>(hcHidden_) * sizeof(bf16));
    if (comp_blocks > 0) {
        total = CheckedAddMtp(total, static_cast<size_t>(comp_blocks) * 128u * sizeof(bf16));
    }
    if (idx_rows > 0) {
        total = CheckedAddMtp(total, static_cast<size_t>(idx_rows) * 128u * sizeof(bf16));
    }
    if (kv_tokens > 0) {
        total = CheckedAddMtp(total, 2u * 2u * static_cast<size_t>(kv_tokens) * row_bytes);
        if (state.draft->kv_host_int8) {
            total = CheckedAddMtp(total, 2u * 2u * static_cast<size_t>(kv_tokens) * sizeof(float));
        }
    }
    uint32_t extraSnaps = 0;
    size_t extraSnapBytes = 0;
    for (const auto& snap : state.snapshots) {
        if (extraSnaps >= kPdMtpMaxSerializedSnapshots) break;
        if (snap.length <= 0 || snap.length >= state.length) continue;
        if (snap.lastHidden.size() != static_cast<size_t>(hcHidden_)) continue;
        const size_t idxElems = snap.indexerKTail.size();
        if (idxElems != 0 && idxElems != 8u * 128u) continue;
        extraSnapBytes = CheckedAddMtp(extraSnapBytes, sizeof(PdMtpSnapshotRecordHeader));
        extraSnapBytes = CheckedAddMtp(extraSnapBytes, snap.lastHidden.size() * sizeof(bf16));
        extraSnapBytes = CheckedAddMtp(extraSnapBytes, idxElems * sizeof(bf16));
        ++extraSnaps;
    }
    if (extraSnaps > 0) {
        total = CheckedAddMtp(total, sizeof(PdMtpSnapshotsTailHeader));
        total = CheckedAddMtp(total, extraSnapBytes);
    }
    return total;
}

size_t Qwen4ExpMtpRuntime::ExportPdDraftState(State& state, void* dst, size_t capacity) {
    if (!draft || !state.valid || state.length <= 0 || state.gpuSuspended || !state.draft ||
        !state.lastHidden.valid() || !dst) {
        return 0;
    }
    const auto t0 = std::chrono::steady_clock::now();
    WaitPendingL0Capture();
    WaitPendingL0Rollback();
    draft->FlushAsyncL0Kv();
    draftCtx_->synchronize();

    const size_t required = EstimatePdDraftBytes(state);
    if (required == 0 || capacity < required) {
        return 0;
    }

    const auto& cache = state.draft->cache;
    const int kv_tokens = std::max(0, state.length - 1);
    const int comp_blocks = std::max(0, cache.num_compressed_blocks);
    const bool tail_only = cache.indexer_k_tail_only;
    const int idx_rows = tail_only ? (kv_tokens > 0 ? 8 : 0) : kv_tokens;
    const size_t elem_bytes = state.draft->kv_host_int8 ? 1u : sizeof(bf16);
    const size_t row_bytes = 256u * elem_bytes;

    PdMtpDraftHeader hdr{};
    std::memcpy(hdr.magic, kPdMtpMagic, sizeof(kPdMtpMagic));
    hdr.version = kPdMtpVersion;
    hdr.length = state.length;
    hdr.kv_tokens = kv_tokens;
    hdr.kv_is_int8 = state.draft->kv_host_int8 ? 1 : 0;
    hdr.hc_hidden = hcHidden_;
    hdr.num_compressed_blocks = comp_blocks;
    hdr.indexer_k_is_tail_only = tail_only ? 1 : 0;
    hdr.indexer_k_rows = idx_rows;
    hdr.payload_bytes = static_cast<uint64_t>(required);

    uint8_t* out = static_cast<uint8_t*>(dst);
    size_t pos = 0;
    std::memcpy(out + pos, &hdr, sizeof(hdr));
    pos += sizeof(hdr);

    const size_t hiddenBytes = static_cast<size_t>(hcHidden_) * sizeof(bf16);
    draftCtx_->memcpy_d2h(out + pos, state.lastHidden.data(), hiddenBytes);
    pos += hiddenBytes;

    if (comp_blocks > 0) {
        const size_t compBytes = static_cast<size_t>(comp_blocks) * 128u * sizeof(bf16);
        if (!cache.indexer_compressed_k.valid()) return 0;
        draftCtx_->memcpy_d2h(out + pos, cache.indexer_compressed_k.data(), compBytes);
        pos += compBytes;
    }
    if (idx_rows > 0) {
        const size_t idxBytes = static_cast<size_t>(idx_rows) * 128u * sizeof(bf16);
        if (!cache.indexer_k.valid()) return 0;
        draftCtx_->memcpy_d2h(out + pos, cache.indexer_k.data(), idxBytes);
        pos += idxBytes;
    }
    if (kv_tokens > 0) {
        const size_t kvHeadBytes = static_cast<size_t>(kv_tokens) * row_bytes;
        uint8_t* kOut = out + pos;
        pos += 2u * kvHeadBytes;
        uint8_t* vOut = out + pos;
        pos += 2u * kvHeadBytes;
        uint8_t* ksOut = nullptr;
        uint8_t* vsOut = nullptr;
        if (state.draft->kv_host_int8) {
            const size_t scaleHeadBytes = static_cast<size_t>(kv_tokens) * sizeof(float);
            ksOut = out + pos;
            pos += 2u * scaleHeadBytes;
            vsOut = out + pos;
            pos += 2u * scaleHeadBytes;
        }
        if (cache.kv_stream_enabled) {
            int copied = 0;
            for (size_t s = 0; s < cache.host_k_segs.size() && copied < kv_tokens; ++s) {
                const int seg_rows = static_cast<int>(cache.host_k_segs[s].shape(1));
                const int take = std::min(seg_rows, kv_tokens - copied);
                const size_t segHeadStride = static_cast<size_t>(seg_rows) * row_bytes;
                const size_t copyBytes = static_cast<size_t>(take) * row_bytes;
                const auto* kBase = static_cast<const uint8_t*>(cache.host_k_segs[s].data());
                const auto* vBase = static_cast<const uint8_t*>(cache.host_v_segs[s].data());
                for (int h = 0; h < 2; ++h) {
                    std::memcpy(kOut + size_t(h) * kvHeadBytes + size_t(copied) * row_bytes,
                                kBase + size_t(h) * segHeadStride, copyBytes);
                    std::memcpy(vOut + size_t(h) * kvHeadBytes + size_t(copied) * row_bytes,
                                vBase + size_t(h) * segHeadStride, copyBytes);
                }
                if (state.draft->kv_host_int8) {
                    const auto* ksBase = cache.host_k_scale_segs[s].data_as<float>();
                    const auto* vsBase = cache.host_v_scale_segs[s].data_as<float>();
                    const size_t scaleCopyBytes = static_cast<size_t>(take) * sizeof(float);
                    for (int h = 0; h < 2; ++h) {
                        std::memcpy(ksOut + (size_t(h) * size_t(kv_tokens) + size_t(copied)) * sizeof(float),
                                    ksBase + size_t(h) * size_t(seg_rows), scaleCopyBytes);
                        std::memcpy(vsOut + (size_t(h) * size_t(kv_tokens) + size_t(copied)) * sizeof(float),
                                    vsBase + size_t(h) * size_t(seg_rows), scaleCopyBytes);
                    }
                }
                copied += take;
            }
            if (copied != kv_tokens) return 0;
        } else {
            const size_t head_stride_bytes = static_cast<size_t>(state.draft->capacity) * row_bytes;
            for (int h = 0; h < 2; ++h) {
                draftCtx_->memcpy_d2h(kOut + size_t(h) * kvHeadBytes,
                                      static_cast<const uint8_t*>(cache.k.data()) + size_t(h) * head_stride_bytes,
                                      kvHeadBytes);
                draftCtx_->memcpy_d2h(vOut + size_t(h) * kvHeadBytes,
                                      static_cast<const uint8_t*>(cache.v.data()) + size_t(h) * head_stride_bytes,
                                      kvHeadBytes);
            }
        }
    }

    // Append lightweight intermediate MTP snapshots (~10 KiB each) so partial checkpoint restore
    // across Worker restart / VRAM Yield preserves MTP speculative decoding without falling back to T1.
    std::vector<const State::Snapshot*> extraSnaps;
    extraSnaps.reserve(kPdMtpMaxSerializedSnapshots);
    for (const auto& snap : state.snapshots) {
        if (extraSnaps.size() >= kPdMtpMaxSerializedSnapshots) break;
        if (snap.length <= 0 || snap.length >= state.length) continue;
        if (snap.lastHidden.size() != static_cast<size_t>(hcHidden_)) continue;
        if (!snap.indexerKTail.empty() && snap.indexerKTail.size() != 8u * 128u) continue;
        extraSnaps.push_back(&snap);
    }
    if (!extraSnaps.empty()) {
        PdMtpSnapshotsTailHeader th{};
        std::memcpy(th.magic, kPdMtpSnapshotsMagic, sizeof(kPdMtpSnapshotsMagic));
        th.count = static_cast<uint32_t>(extraSnaps.size());
        if (pos + sizeof(th) <= capacity) {
            std::memcpy(out + pos, &th, sizeof(th));
            pos += sizeof(th);
            for (const auto* snap : extraSnaps) {
                PdMtpSnapshotRecordHeader rh{};
                rh.length = snap->length;
                rh.hidden_elems = static_cast<uint32_t>(snap->lastHidden.size());
                rh.idx_tail_elems = static_cast<uint32_t>(snap->indexerKTail.size());
                const size_t hBytes = snap->lastHidden.size() * sizeof(bf16);
                const size_t iBytes = snap->indexerKTail.size() * sizeof(bf16);
                if (pos + sizeof(rh) + hBytes + iBytes > capacity) return 0;
                std::memcpy(out + pos, &rh, sizeof(rh));
                pos += sizeof(rh);
                std::memcpy(out + pos, snap->lastHidden.data(), hBytes);
                pos += hBytes;
                if (iBytes > 0) {
                    std::memcpy(out + pos, snap->indexerKTail.data(), iBytes);
                    pos += iBytes;
                }
            }
        }
    }
    hdr.payload_bytes = static_cast<uint64_t>(pos);
    std::memcpy(out, &hdr, sizeof(hdr));

    const double ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();
    AILA_LOG_INFO("[Q4E PDTransfer] export_mtp len=%d kv=%d snaps=%zu mb=%.2f ms=%.2f",
                  state.length, kv_tokens, extraSnaps.size(), static_cast<double>(pos) / (1024.0 * 1024.0), ms);
    return pos;
}

bool Qwen4ExpMtpRuntime::ImportPdDraftState(
    State& state, const void* src, size_t size, int expectedTargetLength) {
    if (!draft || !state.draft || state.gpuSuspended || !state.lastHidden.valid() ||
        !src || size < sizeof(PdMtpDraftHeader)) {
        return false;
    }
    const auto t0 = std::chrono::steady_clock::now();
    state.history.Clear();   // the transfer carries no token ids
    WaitPendingL0Capture();
    WaitPendingL0Rollback();
    draft->FlushAsyncL0Kv();
    draftCtx_->synchronize();

    PdMtpDraftHeader hdr{};
    std::memcpy(&hdr, src, sizeof(hdr));
    if (std::memcmp(hdr.magic, kPdMtpMagic, sizeof(kPdMtpMagic)) != 0 ||
        hdr.version != kPdMtpVersion) {
        AILA_LOG_WARN("[Q4E PDTransfer] import_mtp rejected: magic/version mismatch");
        return false;
    }
    const int expectedKvTokens = std::max(0, expectedTargetLength - 1);
    if (hdr.length != expectedTargetLength || hdr.length <= 0 || hdr.length > capacity ||
        hdr.kv_tokens != expectedKvTokens || hdr.hc_hidden != hcHidden_ ||
        hdr.num_compressed_blocks < 0 || hdr.indexer_k_rows < 0 ||
        hdr.payload_bytes < sizeof(PdMtpDraftHeader) || hdr.payload_bytes > size) {
        AILA_LOG_WARN("[Q4E PDTransfer] import_mtp rejected: geometry mismatch (len=%d expected=%d kv=%d hc=%d payload=%llu size=%zu)",
                      hdr.length, expectedTargetLength, hdr.kv_tokens, hdr.hc_hidden,
                      static_cast<unsigned long long>(hdr.payload_bytes), size);
        return false;
    }
    const bool dstInt8 = state.draft->kv_host_int8;
    if ((hdr.kv_is_int8 != 0) != dstInt8) {
        AILA_LOG_WARN("[Q4E PDTransfer] import_mtp rejected: KV dtype mismatch (src_int8=%d dst_int8=%d)",
                      hdr.kv_is_int8, dstInt8 ? 1 : 0);
        return false;
    }

    auto& cache = state.draft->cache;
    const size_t elem_bytes = dstInt8 ? 1u : sizeof(bf16);
    const size_t row_bytes = 256u * elem_bytes;
    const size_t hiddenBytes = static_cast<size_t>(hcHidden_) * sizeof(bf16);
    const size_t compBytes = static_cast<size_t>(hdr.num_compressed_blocks) * 128u * sizeof(bf16);
    const size_t idxBytes = static_cast<size_t>(hdr.indexer_k_rows) * 128u * sizeof(bf16);
    const size_t kvHeadBytes = static_cast<size_t>(hdr.kv_tokens) * row_bytes;
    const size_t scaleHeadBytes = dstInt8 ? (static_cast<size_t>(hdr.kv_tokens) * sizeof(float)) : 0u;

    size_t expectedBytes = sizeof(PdMtpDraftHeader);
    expectedBytes = CheckedAddMtp(expectedBytes, hiddenBytes);
    expectedBytes = CheckedAddMtp(expectedBytes, compBytes);
    expectedBytes = CheckedAddMtp(expectedBytes, idxBytes);
    expectedBytes = CheckedAddMtp(expectedBytes, 4u * kvHeadBytes);
    expectedBytes = CheckedAddMtp(expectedBytes, 4u * scaleHeadBytes);
    if (expectedBytes > hdr.payload_bytes || expectedBytes > size) {
        AILA_LOG_WARN("[Q4E PDTransfer] import_mtp rejected: truncated payload (%zu > %zu)", expectedBytes, size);
        return false;
    }
    if (hdr.num_compressed_blocks > std::max(1, state.draft->capacity / 4)) {
        AILA_LOG_WARN("[Q4E PDTransfer] import_mtp rejected: compressed blocks exceed capacity");
        return false;
    }

    const uint8_t* in = static_cast<const uint8_t*>(src);
    size_t pos = sizeof(PdMtpDraftHeader);
    draftCtx_->memcpy_h2d(state.lastHidden.data(), in + pos, hiddenBytes);
    pos += hiddenBytes;

    cache.num_compressed_blocks = hdr.num_compressed_blocks;
    if (compBytes > 0) {
        if (!cache.indexer_compressed_k.valid()) return false;
        draftCtx_->memcpy_h2d(cache.indexer_compressed_k.data(), in + pos, compBytes);
        pos += compBytes;
    }

    const uint8_t* idxPtr = in + pos;
    pos += idxBytes;
    if (cache.indexer_k_tail_only) {
        if (!cache.indexer_k.valid()) return false;
        draftCtx_->queue().memset(cache.indexer_k.data(), 0, cache.indexer_k.size_bytes());
        if (hdr.kv_tokens > 0) {
            if (hdr.indexer_k_is_tail_only) {
                const size_t copyBytes = std::min<size_t>(idxBytes, 8u * 128u * sizeof(bf16));
                if (copyBytes > 0) {
                    draftCtx_->memcpy_h2d(cache.indexer_k.data(), idxPtr, copyBytes);
                }
            } else {
                const int lastPos = hdr.kv_tokens - 1;
                const int idxBase = ((lastPos / 4) & ~1) * 4;
                const int validTail = std::clamp(hdr.kv_tokens - idxBase, 0, 8);
                if (validTail > 0 && idxBase + validTail <= hdr.indexer_k_rows) {
                    draftCtx_->memcpy_h2d(cache.indexer_k.data(),
                                          idxPtr + static_cast<size_t>(idxBase) * 128u * sizeof(bf16),
                                          static_cast<size_t>(validTail) * 128u * sizeof(bf16));
                }
            }
        }
    } else if (hdr.kv_tokens > 0) {
        if (hdr.indexer_k_is_tail_only || hdr.indexer_k_rows < hdr.kv_tokens || !cache.indexer_k.valid()) {
            AILA_LOG_WARN("[Q4E PDTransfer] import_mtp rejected: non-tail dst requires full indexer_k");
            return false;
        }
        draftCtx_->memcpy_h2d(cache.indexer_k.data(), idxPtr,
                              static_cast<size_t>(hdr.kv_tokens) * 128u * sizeof(bf16));
    }

    if (hdr.kv_tokens > 0) {
        const uint8_t* kIn = in + pos;
        pos += 2u * kvHeadBytes;
        const uint8_t* vIn = in + pos;
        pos += 2u * kvHeadBytes;
        const uint8_t* ksIn = nullptr;
        const uint8_t* vsIn = nullptr;
        if (dstInt8) {
            ksIn = in + pos;
            pos += 2u * scaleHeadBytes;
            vsIn = in + pos;
            pos += 2u * scaleHeadBytes;
        }
        if (cache.kv_stream_enabled) {
            draft->EnsureKvHostCapacity(*state.draft, std::max(1, hdr.kv_tokens));
            int copied = 0;
            for (size_t s = 0; s < cache.host_k_segs.size() && copied < hdr.kv_tokens; ++s) {
                const int seg_rows = static_cast<int>(cache.host_k_segs[s].shape(1));
                const int take = std::min(seg_rows, hdr.kv_tokens - copied);
                const size_t segHeadStride = static_cast<size_t>(seg_rows) * row_bytes;
                const size_t copyBytes = static_cast<size_t>(take) * row_bytes;
                auto* kBase = static_cast<uint8_t*>(cache.host_k_segs[s].data());
                auto* vBase = static_cast<uint8_t*>(cache.host_v_segs[s].data());
                for (int h = 0; h < 2; ++h) {
                    std::memcpy(kBase + size_t(h) * segHeadStride,
                                kIn + size_t(h) * kvHeadBytes + size_t(copied) * row_bytes, copyBytes);
                    std::memcpy(vBase + size_t(h) * segHeadStride,
                                vIn + size_t(h) * kvHeadBytes + size_t(copied) * row_bytes, copyBytes);
                }
                if (dstInt8) {
                    auto* ksBase = cache.host_k_scale_segs[s].data_as<float>();
                    auto* vsBase = cache.host_v_scale_segs[s].data_as<float>();
                    const size_t scaleCopyBytes = static_cast<size_t>(take) * sizeof(float);
                    for (int h = 0; h < 2; ++h) {
                        std::memcpy(ksBase + size_t(h) * size_t(seg_rows),
                                    ksIn + (size_t(h) * size_t(hdr.kv_tokens) + size_t(copied)) * sizeof(float),
                                    scaleCopyBytes);
                        std::memcpy(vsBase + size_t(h) * size_t(seg_rows),
                                    vsIn + (size_t(h) * size_t(hdr.kv_tokens) + size_t(copied)) * sizeof(float),
                                    scaleCopyBytes);
                    }
                }
                copied += take;
            }
            if (copied != hdr.kv_tokens) {
                AILA_LOG_WARN("[Q4E PDTransfer] import_mtp rejected: destination host KV segments shorter than kv_tokens");
                return false;
            }
            ops::qsa_kv_stream_reset(*draftCtx_, cache.kv_stream_map);
        } else {
            const size_t head_stride_bytes = static_cast<size_t>(state.draft->capacity) * row_bytes;
            for (int h = 0; h < 2; ++h) {
                draftCtx_->memcpy_h2d(static_cast<uint8_t*>(cache.k.data()) + size_t(h) * head_stride_bytes,
                                      kIn + size_t(h) * kvHeadBytes, kvHeadBytes);
                draftCtx_->memcpy_h2d(static_cast<uint8_t*>(cache.v.data()) + size_t(h) * head_stride_bytes,
                                      vIn + size_t(h) * kvHeadBytes, kvHeadBytes);
            }
        }
    }

    state.length = hdr.length;
    state.maxValidDraftLength = hdr.length;
    state.valid = true;
    state.syclQueueIdleAfterTail = false;
    state.snapshots.clear();

    // Restore optional intermediate MTP checkpoint snapshots appended after the main KV body.
    if (pos + sizeof(PdMtpSnapshotsTailHeader) <= hdr.payload_bytes) {
        PdMtpSnapshotsTailHeader th{};
        std::memcpy(&th, in + pos, sizeof(th));
        if (std::memcmp(th.magic, kPdMtpSnapshotsMagic, sizeof(kPdMtpSnapshotsMagic)) == 0) {
            pos += sizeof(th);
            if (th.count > kPdMtpMaxSerializedSnapshots) {
                AILA_LOG_WARN("[Q4E PDTransfer] import_mtp rejected: snapshot count %u exceeds max", th.count);
                return false;
            }
            for (uint32_t si = 0; si < th.count; ++si) {
                if (pos + sizeof(PdMtpSnapshotRecordHeader) > hdr.payload_bytes) {
                    AILA_LOG_WARN("[Q4E PDTransfer] import_mtp rejected: truncated snapshot record header");
                    return false;
                }
                PdMtpSnapshotRecordHeader rh{};
                std::memcpy(&rh, in + pos, sizeof(rh));
                pos += sizeof(rh);
                if (rh.length <= 0 || rh.length >= hdr.length ||
                    rh.hidden_elems != static_cast<uint32_t>(hcHidden_) ||
                    (rh.idx_tail_elems != 0 && rh.idx_tail_elems != 8u * 128u)) {
                    AILA_LOG_WARN("[Q4E PDTransfer] import_mtp rejected: invalid snapshot record geometry");
                    return false;
                }
                const size_t hBytes = static_cast<size_t>(rh.hidden_elems) * sizeof(bf16);
                const size_t iBytes = static_cast<size_t>(rh.idx_tail_elems) * sizeof(bf16);
                if (hBytes > hdr.payload_bytes - pos || iBytes > hdr.payload_bytes - pos - hBytes) {
                    AILA_LOG_WARN("[Q4E PDTransfer] import_mtp rejected: truncated snapshot payload");
                    return false;
                }
                State::Snapshot snap;
                snap.length = rh.length;
                snap.lastHidden.resize(rh.hidden_elems);
                std::memcpy(snap.lastHidden.data(), in + pos, hBytes);
                pos += hBytes;
                if (iBytes > 0) {
                    snap.indexerKTail.resize(rh.idx_tail_elems);
                    std::memcpy(snap.indexerKTail.data(), in + pos, iBytes);
                    pos += iBytes;
                }
                state.snapshots.push_back(std::move(snap));
            }
        }
    }

    for (auto& st : stages_) st->syclQueueIdle = false;
    ++state.draft->buffer_gen;
    draft->InvalidateState(state.draft->state_id);
    draftCtx_->synchronize();
    SaveSnapshot(state);

    const double ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();
    AILA_LOG_INFO("[Q4E PDTransfer] import_mtp len=%d kv=%d mb=%.2f ms=%.2f ok=1",
                  hdr.length, hdr.kv_tokens, static_cast<double>(pos) / (1024.0 * 1024.0), ms);
    return true;
}
