#include "MuseGlimmerBnb4Backend.hpp"
#include "MuseGlimmerW4A8Prefill.hpp"
#include "memory/SessionMemory.hpp"
#include "ops/AttentionOps.hpp"
#include "ops/speculative/DFlash2Ops.hpp"
#include "ops/muse_glimmer/MuseGlimmerBnb4L0Ops.hpp"
#include "ops/muse_glimmer/MuseGlobalKvInt8.hpp"
#include "vision/MuseGlimmerVisionEncoder.hpp"
#include "base/Profiling.hpp"
#include "base/EnvUtils.hpp"

#include <aurex/aurex.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

using bf16 = sycl::ext::oneapi::bfloat16;

namespace {

// Test/diagnostic hidden-state capture. Null in production, so each capture
// point is a predictable null check and adds no synchronization or allocation.
// Deliberately plain statics: installing it from concurrent forwards is not
// supported (see the header comment).
MuseGlimmerBnb4Backend::DebugHiddenCallback g_debug_hidden_callback = nullptr;
void* g_debug_hidden_user = nullptr;
// Serializes PP debug captures if a callback is installed while stages run.
std::mutex g_debug_hidden_mutex;

int round_up_seq(int v, int granularity) {
    return ((v + granularity - 1) / granularity) * granularity;
}

// Rows processed per internal prefill chunk. The sliding-window prefill mask
// is [rows, window - 1 + rows] f32, so one 65K-row call would ask for ~17.8 GB;
// capping the chunk bounds the mask at roughly 512 * (2048 + 511) * 4 = 5 MB.
// Residual rows are independent and each chunk's K/V lands at its sequential
// positions, so chunking is numerically the same computation as any external
// chunked prefill (only the GEMM row tiling changes).
constexpr int kMaxPrefillRowsPerChunk = 512;

int prefill_row_chunk_cap() noexcept {
    static const int s_cap = []() {
        const int env_cap = aila::env::read_int_raw("AILA_MUSE_PREFILL_CHUNK", -1);
        if (env_cap >= 64) return std::min(env_cap, 4096);
        return aila::muse::w4a8_int4sym_prefill_enabled() ? 2048 : kMaxPrefillRowsPerChunk;
    }();
    return s_cap;
}

// Explicit PP prefill chunk schedule. Empty means "uniform micro_chunk with the
// remainder as the last chunk" (the historical behaviour). A non-empty schedule
// carries the same total `count` with a short final chunk, so the drain phase of
// the two-stage pipeline (stage 1 running the last chunk while stage 0 has no
// work left) costs a small chunk instead of a full one.
int pp_prefill_chunk_offset(const std::vector<int>& lens, int micro_chunk, int c) {
    if (lens.empty()) return c * micro_chunk;
    int off = 0;
    for (int i = 0; i < c; ++i) off += lens[static_cast<std::size_t>(i)];
    return off;
}

int pp_prefill_chunk_len(const std::vector<int>& lens, int micro_chunk, int count, int c) {
    if (lens.empty()) return std::min(micro_chunk, count - c * micro_chunk);
    return lens[static_cast<std::size_t>(c)];
}

std::vector<int> build_pp_prefill_chunk_lens(int count, int micro_chunk, int tail_chunk) {
    std::vector<int> lens;
    if (tail_chunk <= 0 || count <= 0) return lens;
    lens.reserve(static_cast<std::size_t>((count + micro_chunk - 1) / micro_chunk) + 1);
    int off = 0;
    while (off < count) {
        const int remaining = count - off;
        if (remaining > tail_chunk && remaining <= micro_chunk + tail_chunk &&
            remaining - tail_chunk >= 128) {
            lens.push_back(remaining - tail_chunk);
            off += remaining - tail_chunk;
            continue;
        }
        const int len = std::min(micro_chunk, remaining);
        lens.push_back(len);
        off += len;
    }
    return lens;
}

// Copies cache rows [slice_start, slice_start + slice_len) into a dense
// [slice_len, kv_heads * head_dim] buffer. Used only by the sliding-window
// prefill path, where the visible prefix is a bounded tail slice.
void gather_kv_from_cache(Context& ctx, Tensor& dst, const Tensor& cache,
                          int slice_start, int slice_len, int kv_heads,
                          int head_dim, int max_seq_len) {
    bf16* dst_ptr = static_cast<bf16*>(dst.data());
    const bf16* cache_ptr = static_cast<const bf16*>(cache.data());
    const int kv_dim = kv_heads * head_dim;
    ctx.queue().parallel_for(
        sycl::range<1>(static_cast<size_t>(slice_len) * kv_dim),
        [=](sycl::id<1> idx) {
            const int e = static_cast<int>(idx[0]);
            const int d = e % head_dim;
            const int h = (e / head_dim) % kv_heads;
            const int j = e / kv_dim;
            dst_ptr[e] = cache_ptr[static_cast<size_t>(h) * max_seq_len * head_dim +
                                   static_cast<size_t>(slice_start + j) * head_dim + d];
        });
}

// Copies rows [rows, kv_dim] of a per-chunk K/V buffer into a token-major
// slice [slice_len, kv_dim] at row row_offset. Sliding-window prefill uses it
// to append the current chunk after the prefix gathered from the ring.
void copy_rows_into_slice(Context& ctx, const Tensor& src, Tensor& slice,
                          int row_offset, int rows, int kv_dim) {
    const bf16* src_ptr = static_cast<const bf16*>(src.data());
    bf16* dst_ptr = static_cast<bf16*>(slice.data()) +
                    static_cast<size_t>(row_offset) * kv_dim;
    const size_t count = static_cast<size_t>(rows) * kv_dim;
    ctx.queue().parallel_for(sycl::range<1>(count), [=](sycl::id<1> idx) {
        dst_ptr[idx[0]] = src_ptr[idx[0]];
    });
}

// ExecutionPolicy fields that actually reach this backend: the Linear and
// Bnb4BitLinear projections (ApplyPolicy / apply_policy) and the lm_head GEMV
// form, plus the KV policy CreateSession validates. A change to any of them can
// alter the kernels an L0 decode command list baked in, so it has to retire the
// cached plans; q3/q35-only fields never affect Muse Glimmer decode.
bool policy_affects_muse_decode(const aila::ExecutionPolicy& a,
                                const aila::ExecutionPolicy& b) {
    return a.bf16_gemv != b.bf16_gemv ||
           a.kv_quant != b.kv_quant ||
           a.bnb4_fused_prefill_mode != b.bnb4_fused_prefill_mode ||
           a.bnb4_gemm_xmx != b.bnb4_gemm_xmx ||
           a.bnb4_onednn_min_m != b.bnb4_onednn_min_m;
}

// Writes chunk rows [rows, kv_heads * head_dim] into a sliding-window ring
// [kv_heads, ring_rows, head_dim] at slot (start_pos + row) % ring_rows.
// Only the newest min(rows, ring_rows) rows are stored: when one chunk spans
// the whole ring, earlier rows share slots with later ones and must not race
// in the same parallel_for.
void ring_store_rows(Context& ctx, const Tensor& src, Tensor& ring,
                     int rows, int start_pos, int kv_heads, int head_dim,
                     int ring_rows) {
    const bf16* src_ptr = static_cast<const bf16*>(src.data());
    bf16* ring_ptr = static_cast<bf16*>(ring.data());
    const int kv_dim = kv_heads * head_dim;
    const int store_rows = std::min(rows, ring_rows);
    const int first_row = rows - store_rows;
    const size_t count = static_cast<size_t>(store_rows) * kv_dim;
    ctx.queue().parallel_for(sycl::range<1>(count), [=](sycl::id<1> idx) {
        const int e = static_cast<int>(idx[0]);
        const int d = e % head_dim;
        const int h = (e / head_dim) % kv_heads;
        const int r = e / kv_dim;  // 0 .. store_rows - 1
        const int row = first_row + r;
        const int slot = (start_pos + row) % ring_rows;
        ring_ptr[(static_cast<size_t>(h) * ring_rows + slot) * head_dim + d] =
            src_ptr[static_cast<size_t>(row) * kv_dim + h * head_dim + d];
    });
}

// Gathers ring positions [first_pos, first_pos + count) in ascending order
// into a token-major [count, kv_heads * head_dim] slice (prefill prefix).
void ring_gather_prefix(Context& ctx, Tensor& slice, const Tensor& ring,
                        int first_pos, int count, int kv_heads, int head_dim,
                        int ring_rows) {
    const bf16* ring_ptr = static_cast<const bf16*>(ring.data());
    bf16* dst_ptr = static_cast<bf16*>(slice.data());
    const int kv_dim = kv_heads * head_dim;
    const size_t total = static_cast<size_t>(count) * kv_dim;
    ctx.queue().parallel_for(sycl::range<1>(total), [=](sycl::id<1> idx) {
        const int e = static_cast<int>(idx[0]);
        const int d = e % head_dim;
        const int h = (e / head_dim) % kv_heads;
        const int j = e / kv_dim;
        const int slot = (first_pos + j) % ring_rows;
        dst_ptr[e] =
            ring_ptr[(static_cast<size_t>(h) * ring_rows + slot) * head_dim + d];
    });
}

// Gathers the visible decode rows from a ring into a dense head-major
// [kv_heads, scratch_rows, head_dim] cache starting at row dst_row_offset,
// ordered oldest to newest. attention_decode then reads rows
// [dst_row_offset, dst_row_offset + vis) through its tail_start path, which
// keeps the same baseline kernel as the former full-cache decode window.
void ring_gather_decode(Context& ctx, Tensor& dst, const Tensor& ring,
                        int first_pos, int vis, int scratch_rows,
                        int dst_row_offset, int kv_heads, int head_dim,
                        int ring_rows) {
    const bf16* ring_ptr = static_cast<const bf16*>(ring.data());
    bf16* dst_ptr = static_cast<bf16*>(dst.data());
    const size_t total = static_cast<size_t>(kv_heads) * vis * head_dim;
    ctx.queue().parallel_for(sycl::range<1>(total), [=](sycl::id<1> idx) {
        const int e = static_cast<int>(idx[0]);
        const int d = e % head_dim;
        const int h = (e / head_dim) % kv_heads;
        const int j = e / (kv_heads * head_dim);
        const int slot = (first_pos + j) % ring_rows;
        dst_ptr[(static_cast<size_t>(h) * scratch_rows + dst_row_offset + j) *
                    head_dim + d] =
            ring_ptr[(static_cast<size_t>(h) * ring_rows + slot) * head_dim + d];
    });
}

// Additive f32 mask for a sliding_attention chunk over the KV slice that starts
// at slice_start. A key is visible when it is causal (kv <= q) and inside the
// window tail (kv > q - window), which is exactly the reference mask.
void fill_sliding_mask(Context& ctx, Tensor& mask, int q_len, int slice_len,
                       int start_pos, int slice_start, int window) {
    float* mask_ptr = static_cast<float*>(mask.data());
    ctx.queue().parallel_for(
        sycl::range<2>(static_cast<size_t>(q_len), static_cast<size_t>(slice_len)),
        [=](sycl::id<2> idx) {
            const int q = static_cast<int>(idx[0]);
            const int j = static_cast<int>(idx[1]);
            const int abs_q = start_pos + q;
            const int abs_kv = slice_start + j;
            const bool allowed = abs_kv <= abs_q && abs_kv > abs_q - window;
            mask_ptr[static_cast<size_t>(q) * slice_len + j] =
                allowed ? 0.0f : -1.0e30f;
        });
}

} // namespace

void MuseGlimmerBnb4Backend::SetDebugHiddenCapture(DebugHiddenCallback callback,
                                                   void* user) {
    g_debug_hidden_callback = callback;
    g_debug_hidden_user = user;
}

void MuseGlimmerBnb4Backend::capture_debug_hidden(Context& ctx, const char* label,
                                                  int index, const void* data,
                                                  size_t count) {
    if (!g_debug_hidden_callback) return;
    char name[40];
    if (index >= 0) {
        std::snprintf(name, sizeof(name), "%s_%d", label, index);
    } else {
        std::snprintf(name, sizeof(name), "%s", label);
    }
    // The callback reads the buffer on the host, so drain first.
    ctx.synchronize();
    std::lock_guard<std::mutex> lock(g_debug_hidden_mutex);
    g_debug_hidden_callback(g_debug_hidden_user, ctx, name, data, count);
}

MuseGlimmerBnb4Backend::Session::Session(Context& ctx,
                                         const MuseGlimmerTextConfig& config,
                                         int capacity,
                                         int cacheLayerCount,
                                         int layerBegin,
                                         std::shared_ptr<const SessionOwner> owner)
    : context_(&ctx), owner_(std::move(owner)),
      capacity_(capacity), cacheLayerCount_(std::max(1, cacheLayerCount)) {
    // Sliding-window layers keep a ring of min(capacity, 2 * window) rows
    // (window live set + one rewind window for Truncate replay) in exact BF16;
    // full (NoPE) layers keep [0, capacity) in BF16 or symmetric INT8 when
    // AILA_MUSE_GLOBAL_KV_INT8=1.
    const bool enable_global_i8 =
        ops::muse_global_kv_int8_enabled() &&
        config.head_dim == 128 &&
        config.num_key_value_heads > 0 &&
        config.num_attention_heads == 16 * config.num_key_value_heads;
    const bool host_global_kv =
        enable_global_i8 && aila::env::read_flag("AILA_MUSE_GLOBAL_KV_HOST", false);
    kvLayers_.reserve(static_cast<size_t>(cacheLayerCount_));
    size_t fullBytes = 0;
    size_t hostFullBytes = 0;
    size_t ringBytes = 0;
    int slidingLayers = 0;
    int int8GlobalLayers = 0;
    int hostGlobalLayers = 0;
    for (int i = 0; i < cacheLayerCount_; ++i) {
        const int globalLayer = layerBegin + i;
        const bool sliding =
            config.sliding_window > 0 && config.is_sliding_layer(globalLayer);
        KvLayer layer;
        layer.rows = aila::memory::muse_glimmer_layer_kv_rows(config, capacity, globalLayer);
        layer.window = sliding ? config.sliding_window : 0;
        layer.ring = sliding && layer.rows < capacity;
        layer.int8_kv = !sliding && enable_global_i8;
        const bool on_host = layer.int8_kv && host_global_kv;
        layer.on_host = on_host;
        const aila::DType kv_dtype = layer.int8_kv ? aila::DType::s8 : aila::DType::bf16;
        auto alloc_kv = [&](const std::vector<int64_t>& shape, aila::DType dt) {
            return on_host ? Tensor::allocate_host(ctx, shape, dt)
                           : Tensor::allocate(ctx, shape, dt);
        };
        layer.k = alloc_kv(
            {static_cast<int64_t>(config.num_key_value_heads),
             static_cast<int64_t>(layer.rows),
             static_cast<int64_t>(config.head_dim)},
            kv_dtype);
        layer.v = alloc_kv(
            {static_cast<int64_t>(config.num_key_value_heads),
             static_cast<int64_t>(layer.rows),
             static_cast<int64_t>(config.head_dim)},
            kv_dtype);
        size_t layerBytes = layer.k.size_bytes() + layer.v.size_bytes();
        if (layer.int8_kv) {
            layer.k_scale = alloc_kv(
                {static_cast<int64_t>(config.num_key_value_heads),
                 static_cast<int64_t>(layer.rows)},
                aila::DType::f32);
            layer.v_scale = alloc_kv(
                {static_cast<int64_t>(config.num_key_value_heads),
                 static_cast<int64_t>(layer.rows)},
                aila::DType::f32);
            layerBytes += layer.k_scale.size_bytes() + layer.v_scale.size_bytes();
            ++int8GlobalLayers;
        }
        if (on_host) {
            hostFullBytes += layerBytes;
            ++hostGlobalLayers;
        } else {
            cacheBytes_ += layerBytes;
            if (layer.ring) {
                ringBytes += layerBytes;
                ++slidingLayers;
            } else {
                fullBytes += layerBytes;
            }
        }
        kvLayers_.push_back(std::move(layer));
    }
    AILA_LOG_INFO(
        "[MuseGlimmer] KV pool: %d layers (full=%d, int8_global=%d, host_global=%d, sliding_ring=%d), "
        "capacity=%d, window=%d: full=%.2f MiB + ring=%.2f MiB = %.2f MiB vram (host=%.2f MiB)",
        cacheLayerCount_, cacheLayerCount_ - slidingLayers, int8GlobalLayers, hostGlobalLayers, slidingLayers,
        capacity, config.sliding_window,
        static_cast<double>(fullBytes) / (1024.0 * 1024.0),
        static_cast<double>(ringBytes) / (1024.0 * 1024.0),
        static_cast<double>(cacheBytes_) / (1024.0 * 1024.0),
        static_cast<double>(hostFullBytes) / (1024.0 * 1024.0));
}

std::size_t MuseGlimmerBnb4Backend::Session::TotalCacheBytes() const {
    return cacheBytes_;
}

MuseGlimmerBnb4Backend::Session::~Session() {
    DestroyL0Plan();
    if (context_) {
        try { context_->synchronize(); } catch (...) {}
    }
}

void MuseGlimmerBnb4Backend::free_host_embed_buffers() noexcept {
    if (context_) {
        try {
            if (embed_h2d_event_ != sycl::event{}) embed_h2d_event_.wait();
        } catch (...) {}
        if (embed_host_ids_) {
            try { context_->free_host(embed_host_ids_); } catch (...) {}
            embed_host_ids_ = nullptr;
        }
        if (embed_host_rows_) {
            try { context_->free_host(embed_host_rows_); } catch (...) {}
            embed_host_rows_ = nullptr;
        }
    }
    embed_host_cap_ = 0;
    embed_h2d_event_ = sycl::event{};
}

bool MuseGlimmerBnb4Backend::ensure_pp_decode_slots(Context& ctx) {
    const std::size_t n = pp_peers_.size();
    if (n == 0 || !pp_transport_) return false;
    const std::size_t want_bytes = StageHiddenBytes(1);
    if (pp_decode_slots_.size() == n) {
        bool ok = true;
        for (const auto& s : pp_decode_slots_) {
            if (!s.host || !s.zctx || s.bytes != want_bytes) { ok = false; break; }
        }
        if (ok) return true;
    }
    free_pp_decode_slots();
    auto& actx = ctx.aurex();
    auto zctx = actx.ze_context();
    if (!zctx || want_bytes == 0) return false;
    pp_decode_slots_.resize(n);
    ze_host_mem_alloc_desc_t hd{ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC, nullptr, 0};
    for (std::size_t p = 0; p < n; ++p) {
        void* ptr = nullptr;
        const ze_result_t rc = zeMemAllocHost(zctx, &hd, want_bytes, 64, &ptr);
        if (rc != ZE_RESULT_SUCCESS || !ptr) {
            AILA_LOG_WARN("[MuseGlimmer PP] zeMemAllocHost decode relay slot failed (0x%x); using transport",
                          static_cast<unsigned>(rc));
            free_pp_decode_slots();
            return false;
        }
        pp_decode_slots_[p] = PpDecodeSlot{ptr, want_bytes, zctx};
    }
    return true;
}

void MuseGlimmerBnb4Backend::free_pp_decode_slots() noexcept {
    if (pp_decode_slots_.empty()) return;
    try {
        if (context_ && context_->has_aurex() && context_->aurex().ze_compute_queue()) {
            (void)zeCommandQueueSynchronize(context_->aurex().ze_compute_queue(), UINT64_MAX);
        }
        for (auto& peer : pp_peers_) {
            if (peer.ctx && peer.ctx->has_aurex() && peer.ctx->aurex().ze_compute_queue()) {
                (void)zeCommandQueueSynchronize(peer.ctx->aurex().ze_compute_queue(), UINT64_MAX);
            }
        }
        for (auto& s : pp_decode_slots_) {
            if (s.host && s.zctx) { zeMemFree(s.zctx, s.host); }
            s.host = nullptr;
            s.bytes = 0;
            s.zctx = nullptr;
        }
    } catch (...) {}
    pp_decode_slots_.clear();
}

MuseGlimmerBnb4Backend::~MuseGlimmerBnb4Backend() {
    ReleaseAttachedCapabilities();
    // Same teardown order as load(): drain the head context, release the host
    // embedding buffers, abort the boundary transport so follower workers
    // never block on a boundary whose peer is being released, then destroy the
    // head session while the follower contexts it holds peer sessions for are
    // still alive. ~Session tears down its L0 plan and synchronizes each
    // session's context, so pp_peers_ must not be cleared first even though the
    // member declaration order would destroy it first.
    if (context_) {
        try { context_->synchronize(); } catch (...) {}
    }
    free_host_embed_buffers();
    if (pp_transport_) {
        pp_transport_->Abort("MuseGlimmerBnb4Backend shutting down");
        pp_transport_.reset();
    }
    defaultSession_.reset();
    free_pp_decode_slots();
    pp_peers_.clear();
}

std::unique_ptr<MuseGlimmerBnb4Backend::Session>
MuseGlimmerBnb4Backend::CreateSession(Context& ctx) {
    return CreateSessionInternal(ctx, /*markExplicit=*/true);
}

std::unique_ptr<MuseGlimmerBnb4Backend::Session>
MuseGlimmerBnb4Backend::CreateSessionInternal(Context& ctx, bool markExplicit) {
    if (!sessionOwner_) {
        throw std::logic_error("MuseGlimmerBnb4Backend::CreateSession: model is not loaded");
    }
    if (&ctx != context_) {
        throw std::invalid_argument(
            "MuseGlimmerBnb4Backend::CreateSession: context does not match the loaded model");
    }
    const bool kv_quant = policy_.kv_quant ||
        (!has_explicit_policy_ && aila::env::read_flag("AILA_KV_QUANT", false));
    if (kv_quant) {
        throw std::invalid_argument(
            "Muse Glimmer shared sessions require BF16 KV; set AILA_KV_QUANT=0");
    }
    if (max_seq_len_ > kMaxContextTokens) {
        throw std::invalid_argument(
            "MuseGlimmerBnb4Backend::CreateSession: loaded context limit " +
            std::to_string(max_seq_len_) + " exceeds the supported ceiling of " +
            std::to_string(kMaxContextTokens) + " tokens");
    }
    auto session = std::unique_ptr<Session>(
        new Session(ctx, cfg_, max_seq_len_, stage_layer_count(),
                    stage_layer_begin(), sessionOwner_));
    if (is_pipeline_head()) {
        session->peer_sessions_.reserve(pp_peers_.size());
        for (auto& peer : pp_peers_) {
            auto peer_session = peer.backend->CreateSessionInternal(*peer.ctx, markExplicit);
            session->cacheBytes_ = aila::memory::checked_memory_sum(
                session->cacheBytes_, peer_session->CacheBytes());
            session->peer_sessions_.push_back(std::move(peer_session));
        }
    }
    if (markExplicit) explicitSessionsCreated_ = true;
    return session;
}

void MuseGlimmerBnb4Backend::ValidateSession(const Session& session) const {
    if (!sessionOwner_) {
        throw std::logic_error("MuseGlimmerBnb4Backend: model is not loaded");
    }
    if (session.owner_ != sessionOwner_ || session.context_ != context_) {
        throw std::invalid_argument(
            "MuseGlimmerBnb4Backend: session does not belong to this loaded model");
    }
}

bool MuseGlimmerBnb4Backend::load(Context& ctx, ModelWeights& weights,
                                  const ModelSpec& spec, int max_seq_len,
                                  std::string* error_message) {
    auto set_error = [&](const std::string& message) {
        if (error_message) *error_message = message;
    };

    if (explicitSessionsCreated_) {
        set_error("MuseGlimmerBnb4Backend: cannot reload a model after explicit sessions have been created");
        return false;
    }
    if (spec.family != ModelFamily::MuseGlimmer) {
        set_error("MuseGlimmerBnb4Backend: invalid model family");
        return false;
    }
    const bool is_spec_int4sym = (spec.quantization.quant_method == "aila_int4sym");
    if (!is_spec_int4sym) {
        if (!spec.is_bitsandbytes_4bit()) {
            set_error("MuseGlimmerBnb4Backend: requires bitsandbytes NF4 or aila_int4sym weights");
            return false;
        }
        if (spec.quantization.bnb_4bit_quant_type != "nf4") {
            set_error("MuseGlimmerBnb4Backend: only nf4 quantisation is supported");
            return false;
        }
    }
    if (max_seq_len <= 0) {
        set_error("MuseGlimmerBnb4Backend: max_seq_len must be positive");
        return false;
    }
    if (max_seq_len > kMaxContextTokens) {
        set_error("MuseGlimmerBnb4Backend: max_sequence_length " +
                  std::to_string(max_seq_len) + " exceeds the supported ceiling of " +
                  std::to_string(kMaxContextTokens) + " tokens");
        return false;
    }

    const MuseGlimmerTextConfig& cfg = spec.muse_glimmer;
    if (cfg.max_position_embeddings > 0 &&
        max_seq_len > cfg.max_position_embeddings) {
        set_error("MuseGlimmerBnb4Backend: max_sequence_length " +
                  std::to_string(max_seq_len) +
                  " exceeds the model max_position_embeddings " +
                  std::to_string(cfg.max_position_embeddings));
        return false;
    }
    // Kernel cache row addressing is 32-bit: keep the worst-case KV element
    // index (all kv heads over the full capacity) inside int32.
    {
        const int64_t kvElems = static_cast<int64_t>(cfg.num_key_value_heads) *
                                static_cast<int64_t>(max_seq_len) *
                                static_cast<int64_t>(cfg.head_dim);
        if (kvElems > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
            set_error("MuseGlimmerBnb4Backend: KV cache geometry exceeds 32-bit "
                      "element addressing at max_sequence_length " +
                      std::to_string(max_seq_len));
            return false;
        }
    }
    if (cfg.sliding_window < 0) {
        set_error("MuseGlimmerBnb4Backend: sliding_window must be non-negative");
        return false;
    }
    if (cfg.sliding_window > kMaxContextTokens) {
        // 2 * sliding_window sizes the ring cache stride; keep it far from the
        // int range and inside the advertised context ceiling.
        set_error("MuseGlimmerBnb4Backend: sliding_window exceeds the context ceiling");
        return false;
    }
    if (cfg.hidden_size <= 0 || cfg.intermediate_size <= 0 ||
        cfg.num_attention_heads <= 0 || cfg.num_key_value_heads <= 0 ||
        cfg.head_dim <= 0 || cfg.vocab_size <= 0 ||
        cfg.num_hidden_layers <= 0 ||
        cfg.num_attention_heads % cfg.num_key_value_heads != 0) {
        set_error("MuseGlimmerBnb4Backend: invalid model dimensions");
        return false;
    }
    if (cfg.attention_bias) {
        set_error("MuseGlimmerBnb4Backend: attention bias is not supported");
        return false;
    }
    if ((cfg.head_dim & 1) != 0) {
        set_error("MuseGlimmerBnb4Backend: head_dim must be even for RoPE");
        return false;
    }
    if (cfg.rms_norm_eps <= 0.0f || cfg.post_norm_eps <= 0.0f) {
        set_error("MuseGlimmerBnb4Backend: normalization eps must be positive");
        return false;
    }
    if (!(cfg.qk_scale_factor > 0.0f)) {
        set_error("MuseGlimmerBnb4Backend: qk_scale_factor must be positive");
        return false;
    }
    if (!cfg.gated_attention || !cfg.qk_norm_weightless || !cfg.embed_norm_weightless) {
        set_error("unsupported Muse Glimmer variant: this backend implements only "
                  "gated_attention with weightless QK-norm and weightless embedding norm");
        return false;
    }
    if (cfg.layer_types.size() != static_cast<size_t>(cfg.num_hidden_layers)) {
        set_error("unsupported Muse Glimmer variant: layer_types must list one entry per "
                  "decoder layer (" + std::to_string(cfg.layer_types.size()) + " entries for " +
                  std::to_string(cfg.num_hidden_layers) + " layers)");
        return false;
    }
    for (size_t i = 0; i < cfg.layer_types.size(); ++i) {
        if (cfg.layer_types[i] != "sliding_attention" &&
            cfg.layer_types[i] != "full_attention") {
            set_error("unsupported Muse Glimmer variant: layer_types[" +
                      std::to_string(i) + "] = \"" + cfg.layer_types[i] +
                      "\" (expected sliding_attention or full_attention)");
            return false;
        }
    }
    if (cfg.layer_rope_theta.size() > static_cast<size_t>(cfg.num_hidden_layers)) {
        set_error("Muse Glimmer has more layer rope thetas than decoder layers");
        return false;
    }

    // Reload is still supported for the legacy facade before any explicit
    // Session is published. Discard every binding and allocation from the old
    // execution slot only after its queue has finished.
    if (context_) context_->synchronize();
    free_host_embed_buffers();
    // Pipeline state from a previous load is part of the old execution slot
    // too. Abort the boundary transport first so no follower stage worker stays
    // blocked on a handshake with a peer that is about to go away, then drop
    // the head session (its peer_sessions_ still point at the follower
    // contexts) before tearing the follower stages down.
    if (pp_transport_) {
        pp_transport_->Abort("MuseGlimmerBnb4Backend reloading");
        pp_transport_.reset();
    }
    defaultSession_.reset();
    free_pp_decode_slots();
    pp_peers_.clear();
    last_l0_argmax_rows_ = 0;
    sessionOwner_.reset();
    layers_.clear();
    qk_norm_ones_ = Tensor();
    q_norm_scaled_ = Tensor();
    linear_scratch_ = ProjectionScratch();
    lm_head_ = Linear();
    lm_head_q8_weight_ = Tensor();
    lm_head_q8_scale_ = Tensor();
    lm_head_q8_enabled_ = false;
    lm_head_nf4_weight_ = Tensor();
    lm_head_nf4_absmax_ = Tensor();
    lm_head_nf4_enabled_ = false;
    lm_head_int4sym_enabled_ = false;
    lm_head_int4sym_s4_ba_ = false;
    pending_default_override_positions_.clear();
    pending_default_override_values_.clear();
    pending_default_override_hidden_size_ = 0;
    w4a8_scratch_.reset();
    logitsView_ = Tensor();
    buf_ = Buffers();
    runtime_seq_capacity_ = 0;
    runtime_hidden_capacity_ = 0;
    verify_logits_rows_ = 0;
    verify_logits_bf16_ = Tensor();
    verify_logits_f32_ = Tensor();
    verifyLogitsView_ = Tensor();
    verify_attn_partials_rows_ = 0;
    verify_attn_partials_ = Tensor();
    mask_q_capacity_ = 0;
    mask_kv_capacity_ = 0;
    kv_full_capacity_ = 0;
    ring_scratch_rows_ = 0;
    // A follower stage receives its PipelineStageSpec from the head before
    // this load() runs (stage_id > 0), so that config is live input and stays.
    // The head's own config is re-discovered from the environment below, so
    // whatever the previous load left behind must not survive: a reload without
    // PP would otherwise keep the old stage_count and layer split with no
    // follower stages behind it.
    if (stage_cfg_.stage_id == 0) {
        stage_cfg_ = PipelineStageSpec{};
    }
    embed_weight_ = nullptr;
    embed_host_ = {};
    final_norm_weight_ = nullptr;
    context_ = &ctx;
    is_int4sym_ = false;
    if (!has_explicit_policy_) {
        policy_ = aila::ExecutionPolicy::Resolve();
    }

    cfg_ = cfg;
    max_seq_len_ = max_seq_len;
    hidden_size_ = cfg.hidden_size;
    q_dim_ = cfg.num_attention_heads * cfg.head_dim;
    kv_dim_ = cfg.num_key_value_heads * cfg.head_dim;
    fused_qkv_dim_ = q_dim_ + 2 * kv_dim_;
    ff_dim_ = cfg.intermediate_size;

    // Pipeline Parallelism (PP) stage discovery happens once on the head stage
    // (default config: stage_count == 1). A follower stage receives its
    // PipelineStageSpec from the head before this load() runs.
    std::vector<int> pp_device_indices;
    std::vector<int> pp_layer_splits;
    // PP needs the lazy safetensors index so follower stages can borrow host
    // rows and each stage uploads only its own layers; eager legacy weights
    // (no host index) stay on the single-device path.
    if (!stage_cfg_.is_pipeline() && weights.host_size() > 0) {
        std::string plan_error;
        const auto pp_cfg = aila::pipeline::PipelineConfig::FromEnv();
        if (pp_cfg.IsMultiStageRequested()) {
            const auto gpus = Context::enumerate_gpu_devices(/*discrete_only=*/false);
            std::vector<aila::multigpu::GpuDeviceProfile> profiles;
            profiles.reserve(gpus.size());
            for (const auto& g : gpus) {
                profiles.push_back(g.to_profile());
            }
            const auto plan_res = aila::pipeline::BuildPipelinePlan(
                pp_cfg, cfg.num_hidden_layers, /*layer_alignment=*/4,
                /*has_speculative_tail=*/false, profiles);
            if (!plan_res.ok) {
                set_error(plan_res.error);
                return false;
            }
            stage_cfg_ = plan_res.plan.Head();
            for (const auto& st : plan_res.plan.stages) {
                pp_device_indices.push_back(st.device_index);
                pp_layer_splits.push_back(st.layer_count(cfg.num_hidden_layers));
            }
        }
    }
    const int stage_l_begin = stage_layer_begin();
    const int stage_l_end = stage_layer_end();
    const auto load_t0 = std::chrono::steady_clock::now();
    const bool parallel_load = aila::env::read_flag("AILA_MUSE_PARALLEL_LOAD", true);

    // Parallel PP Stage Load: prepare follower stage contexts on the main thread
    // (avoiding driver/context-init races) and kick off follower backend->load()
    // threads immediately so Stage 0 and Stage 1..S-1 upload concurrently.
    struct PendingFollowerLoad {
        std::thread thread;
        std::string err;
        bool ok = false;
    };
    std::vector<PendingFollowerLoad> pending_followers;
    auto join_followers = [&]() {
        for (auto& pf : pending_followers) {
            if (pf.thread.joinable()) pf.thread.join();
        }
    };
    struct FollowerJoinGuard {
        decltype(join_followers)& fn;
        ~FollowerJoinGuard() { fn(); }
    } follower_guard{join_followers};

    if (parallel_load && stage_cfg_.stage_id == 0 && pp_device_indices.size() >= 2) {
        auto gpus = Context::enumerate_gpu_devices(/*discrete_only=*/false);
        if (gpus.empty()) {
            set_error("MuseGlimmer PP: no Level Zero GPU devices found");
            return false;
        }
        std::vector<sycl::device> stage_devs;
        stage_devs.reserve(pp_device_indices.size());
        for (int dev_idx : pp_device_indices) {
            if (dev_idx < 0 || dev_idx >= static_cast<int>(gpus.size())) {
                set_error("MuseGlimmer PP: requested device index " + std::to_string(dev_idx) +
                          " out of range (detected " + std::to_string(gpus.size()) + " GPU(s))");
                return false;
            }
            stage_devs.push_back(gpus[static_cast<size_t>(dev_idx)].device);
        }
        const sycl::context stage0_sycl_ctx = ctx.queue().get_context();
        const auto stage0_ctx_devs = stage0_sycl_ctx.get_devices();
        std::vector<sycl::device> peer_devs(stage_devs.begin() + 1, stage_devs.end());
        auto peer_sycl_ctxs = Context::build_stage_sycl_contexts(peer_devs);

#ifdef _WIN32
        constexpr bool kDefaultSharedCtx = true;
#else
        constexpr bool kDefaultSharedCtx = true;
#endif
        const bool allow_shared_ctx = aila::env::read_flag("AILA_PP_SHARED_CTX", kDefaultSharedCtx);
        pp_peers_.clear();
        pp_peers_.reserve(pp_device_indices.size() - 1);
        pending_followers.resize(pp_device_indices.size() - 1);
        int cursor = pp_layer_splits[0];
        for (size_t s = 1; s < pp_device_indices.size(); ++s) {
            PeerStage peer;
            peer.device_index = pp_device_indices[s];
            const sycl::device& target_dev = stage_devs[s];
            const bool in_stage0_ctx = allow_shared_ctx &&
                std::find(stage0_ctx_devs.begin(), stage0_ctx_devs.end(), target_dev) !=
                    stage0_ctx_devs.end();
            const sycl::context& target_sycl_ctx =
                in_stage0_ctx ? stage0_sycl_ctx : peer_sycl_ctxs[s - 1];
            peer.ctx = std::make_unique<Context>(target_sycl_ctx, target_dev);
            peer.weights.borrow_host_index_from(weights, peer.ctx.get());
            peer.backend = std::make_unique<MuseGlimmerBnb4Backend>();
            peer.worker = std::make_unique<StageWorker>();

            int share_div = 0;
            for (size_t k = s; k < pp_device_indices.size(); ++k) {
                if (pp_device_indices[k] == pp_device_indices[s]) ++share_div;
            }
            PipelineStageSpec pcfg{};
            pcfg.stage_id = static_cast<int>(s);
            pcfg.stage_count = static_cast<int>(pp_device_indices.size());
            pcfg.layer_begin = cursor;
            pcfg.layer_end = cursor + pp_layer_splits[s];
            pcfg.vram_share_divisor = std::max(1, share_div);
            cursor += pp_layer_splits[s];
            peer.backend->SetPipelineStageSpec(pcfg);
            AILA_LOG_INFO("[MuseGlimmer PP] Loading follower Stage %d/%d (parallel): layers=[%d,%d) dev=%d (%s)",
                          pcfg.stage_id, pcfg.stage_count, pcfg.layer_begin, pcfg.layer_end,
                          peer.device_index, gpus[static_cast<size_t>(peer.device_index)].name.c_str());
            pp_peers_.push_back(std::move(peer));
        }
        // pp_peers_ is now fixed-size; safe for worker threads to reference each element.
        for (size_t idx = 0; idx < pp_peers_.size(); ++idx) {
            PeerStage* p = &pp_peers_[idx];
            PendingFollowerLoad* pf = &pending_followers[idx];
            pf->thread = std::thread([p, pf, &spec, max_seq_len]() {
                try {
                    pf->ok = p->backend->load(*p->ctx, p->weights, spec, max_seq_len, &pf->err);
                } catch (const std::exception& e) {
                    pf->ok = false;
                    pf->err = e.what();
                } catch (...) {
                    pf->ok = false;
                    pf->err = "unknown exception during parallel follower stage load";
                }
            });
        }
    }

    const std::string text_prefix = "model.language_model.";

    // --- Tensor validation / transformation helpers ---
    // Lazy safetensors index: materialize each owned tensor on this stage's
    // context on first use (a no-op for eagerly loaded legacy weights). This is
    // what keeps unowned pipeline layers out of this GPU's VRAM entirely.
    auto ensure_uploaded = [&](const std::string& name) {
        if (!weights.has(name) && weights.has_host(name)) weights.upload(name, ctx);
    };
    auto require_bf16 = [&](const std::string& name, int64_t rows, int64_t cols) -> Tensor* {
        ensure_uploaded(name);
        if (!weights.has(name)) {
            set_error("Muse Glimmer: missing tensor " + name);
            return nullptr;
        }
        Tensor& tensor = weights.get(name);
        if (tensor.dtype() != aila::DType::bf16) {
            set_error("Muse Glimmer: tensor must be BF16: " + name);
            return nullptr;
        }
        if ((rows > 0 || cols > 0) && (tensor.ndim() != 2 ||
                                      tensor.shape(0) != rows || tensor.shape(1) != cols)) {
            set_error("Muse Glimmer: tensor " + name + " must have shape [" +
                      std::to_string(rows) + ", " + std::to_string(cols) + "]");
            return nullptr;
        }
        return &tensor;
    };

    // Muse Glimmer block RMSNorm weights are centered: the model multiplies by
    // (1 + w) with w initialized to zeros, so the kernel weight is synthesized
    // as bf16(1 + w). When available in host mmap, transform on CPU directly
    // (skipping H2D -> D2H -> H2D round-trip).
    auto centered_norm_weight = [&](const std::string& name) -> Tensor* {
        if (parallel_load && !weights.has(name) && weights.has_host(name)) {
            const HostTensorView hv = weights.host_view(name);
            if (hv.valid() && hv.dtype == DT_BF16 && hv.shape.size() == 1 &&
                hv.shape[0] == hidden_size_) {
                const size_t n = static_cast<size_t>(hidden_size_);
                std::vector<bf16> host(n);
                const auto* src_bf16 = reinterpret_cast<const bf16*>(hv.data());
                for (size_t i = 0; i < n; ++i) {
                    host[i] = bf16(static_cast<float>(src_bf16[i]) + 1.0f);
                }
                Tensor dst = Tensor::allocate(ctx, hv.shape, aila::DType::bf16);
                ctx.memcpy_h2d(dst.data(), host.data(), n * sizeof(bf16));
                weights.replace(name, std::move(dst));
                return &weights.get(name);
            }
        }
        Tensor* src = require_bf16(name, 0, 0);
        if (!src) return nullptr;
        if (src->ndim() != 1 || src->shape(0) != hidden_size_) {
            set_error("Muse Glimmer: RMSNorm weight " + name + " must have shape [" +
                      std::to_string(hidden_size_) + "]");
            return nullptr;
        }
        const size_t n = static_cast<size_t>(src->numel());
        std::vector<bf16> host(n);
        ctx.memcpy_d2h(host.data(), src->data(), n * sizeof(bf16));
        for (size_t i = 0; i < n; ++i) {
            host[i] = bf16(static_cast<float>(host[i]) + 1.0f);
        }
        Tensor dst = Tensor::allocate(ctx, src->shape(), aila::DType::bf16);
        ctx.memcpy_h2d(dst.data(), host.data(), n * sizeof(bf16));
        weights.replace(name, std::move(dst));
        return &weights.get(name);
    };

    // Weightless QK-norm: keep K on constant bf16 ones and fold qk_scale_factor
    // (3.87) into a SEPARATE Q vector (RoPE is linear, so scaling Q before RoPE
    // matches scaling afterwards without touching K).
    {
        std::vector<bf16> ones(static_cast<size_t>(cfg.head_dim), bf16(1.0f));
        qk_norm_ones_ = Tensor::allocate(ctx, {static_cast<int64_t>(cfg.head_dim)},
                                         aila::DType::bf16);
        ctx.memcpy_h2d(qk_norm_ones_.data(), ones.data(), ones.size() * sizeof(bf16));

        std::vector<bf16> qscaled(static_cast<size_t>(cfg.head_dim), bf16(cfg.qk_scale_factor));
        q_norm_scaled_ = Tensor::allocate(ctx, {static_cast<int64_t>(cfg.head_dim)},
                                          aila::DType::bf16);
        ctx.memcpy_h2d(q_norm_scaled_.data(), qscaled.data(), qscaled.size() * sizeof(bf16));
    }

    auto erase_weight = [&](const std::string& name) {
        if (weights.has(name)) weights.erase(name);
    };
    auto erase_bnb_weight = [&](const std::string& name) {
        erase_weight(name);
        erase_weight(name + ".quant_state.bitsandbytes__nf4");
        erase_weight(name + ".absmax.bitsandbytes__nf4");
        erase_weight(name + ".nested_absmax.bitsandbytes__nf4");
        erase_weight(name + ".nested_quant_map.bitsandbytes__nf4");
        // NOTE: ".quant_map" (and ".absmax") are NOT erased: InitNf4FusedRows
        // keeps a pointer to the source quant_map tensor (see
        // Bnb4BitLinear::init_fused_rows), it does not copy it.
    };
    auto init_quant_proj = [&](const std::string& name, Projection& proj,
                               int64_t expected_in, int64_t expected_out) -> bool {
        static const char* const kHostSuffixes[] = {
            "", ".absmax", ".quant_map", ".nested_absmax",
            ".nested_quant_map", ".quant_state.bitsandbytes__nf4"};
        for (const char* suffix : kHostSuffixes) {
            const std::string tensor_name = name + suffix;
            if (!weights.has(tensor_name) && weights.has_host(tensor_name)) {
                weights.upload(tensor_name, ctx);
            }
        }
        Bnb4BitWeightRef ref;
        std::string local_error;
        if (!LoadBnb4BitWeightRef(ctx, weights, name, ref, &local_error)) {
            set_error(local_error);
            return false;
        }
        if (ref.logical_in_features() != expected_in ||
            ref.logical_out_features() != expected_out) {
            set_error("Muse Glimmer: weight " + name + " has logical shape [" +
                      std::to_string(ref.logical_out_features()) + ", " +
                      std::to_string(ref.logical_in_features()) + "], expected [" +
                      std::to_string(expected_out) + ", " + std::to_string(expected_in) + "]");
            return false;
        }
        if (!proj.InitNf4(ctx, ref, &local_error)) {
            set_error(local_error);
            return false;
        }
        return true;
    };
    // Auto-detect Aurex INT4Sym checkpoint (U8 packed weights + BF16/F32 ".scales").
    {
        const std::string probe_scales = text_prefix + "layers.0.self_attn.q_proj.scales";
        is_int4sym_ = weights.has(probe_scales) || weights.has_host(probe_scales);
    }
    // Commit 2 fast loader: direct mmap -> pinned staging -> ordinal 1 Copy Engine DMA
    // straight into the final (possibly fused) VRAM tensor (1x copy instead of 3x),
    // with Win32 PrefetchVirtualMemory for layer i+1 and a single batched sync per stage.
    size_t stage_h2d_bytes = 0;
    uint8_t* stage_pinned[2] = {nullptr, nullptr};
    constexpr size_t kLoadStageBytes = 32ull << 20;
    aurex::Context* load_ce = nullptr;
    if (parallel_load && is_int4sym_) {
        // Initialize Aurex lazily if needed so we actually get the dedicated ordinal 1 Copy Engine.
        if (auto ac = ctx.aurex_shared()) {
            if (ac->ze_copy_imm_list() && ac->copy_ordinal() != ac->compute_ordinal()) {
                load_ce = ac.get();
            }
        }
        stage_pinned[0] = static_cast<uint8_t*>(ctx.alloc_host(kLoadStageBytes));
        stage_pinned[1] = static_cast<uint8_t*>(ctx.alloc_host(kLoadStageBytes));
    }
    struct LoadPinnedGuard {
        Context& ctx;
        uint8_t* p[2];
        ~LoadPinnedGuard() {
            if (p[0]) { try { sycl::free(p[0], ctx.queue()); } catch (...) {} }
            if (p[1]) { try { sycl::free(p[1], ctx.queue()); } catch (...) {} }
        }
    } load_pinned_guard{ctx, {stage_pinned[0], stage_pinned[1]}};

    auto fast_h2d_upload = [&](void* dst_dev, const uint8_t* src_host, size_t bytes) {
        if (bytes == 0) return;
        stage_h2d_bytes += bytes;
        if (stage_pinned[0] && load_ce) {
            for (size_t off = 0; off < bytes; off += kLoadStageBytes) {
                const size_t n = std::min(kLoadStageBytes, bytes - off);
                std::memcpy(stage_pinned[0], src_host + off, n);
                load_ce->copy_sync(static_cast<uint8_t*>(dst_dev) + off, stage_pinned[0], n);
            }
            return;
        }
        ctx.memcpy_h2d(dst_dev, src_host, bytes);
    };

    auto prefetch_layer_mmap = [&](int layer_idx) {
#ifdef _WIN32
        if (!parallel_load || !is_int4sym_ || layer_idx >= stage_l_end) return;
        const std::string pfx = text_prefix + "layers." + std::to_string(layer_idx) + ".";
        static const char* const kProjs[] = {
            "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
            "self_attn.gate_proj", "self_attn.o_proj",
            "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"
        };
        WIN32_MEMORY_RANGE_ENTRY entries[16];
        ULONG count = 0;
        for (const char* proj : kProjs) {
            for (const char* suf : {".weight", ".scales"}) {
                const std::string key = pfx + proj + suf;
                if (weights.has_host(key)) {
                    const HostTensorView hv = weights.host_view(key);
                    if (hv.valid() && hv.bytes > 0 && count < 16) {
                        entries[count].VirtualAddress = const_cast<uint8_t*>(hv.data());
                        entries[count].NumberOfBytes = hv.bytes;
                        ++count;
                    }
                }
            }
        }
        if (count > 0) {
            PrefetchVirtualMemory(GetCurrentProcess(), count, entries, 0);
        }
#else
        (void)layer_idx;
#endif
    };

    auto check_int4sym_host_pair = [&](const std::string& name, int64_t expected_in, int64_t expected_out,
                                       HostTensorView& out_wp, HostTensorView& out_sc,
                                       aila::DType& out_sc_dt, int& out_gs) -> bool {
        const std::string base = name.substr(0, name.size() - std::strlen(".weight"));
        const std::string s_name = base + ".scales";
        if (!weights.has_host(name) || !weights.has_host(s_name)) return false;
        out_wp = weights.host_view(name);
        out_sc = weights.host_view(s_name);
        if (!out_wp.valid() || !out_sc.valid()) return false;
        if (out_wp.dtype != DT_U8 || out_wp.shape.size() != 2 ||
            out_wp.shape[0] != expected_out || out_wp.shape[1] * 2 != expected_in) {
            return false;
        }
        if ((out_sc.dtype != DT_BF16 && out_sc.dtype != DT_F32) ||
            out_sc.shape.size() != 2 || out_sc.shape[0] != expected_out ||
            out_sc.shape[1] <= 0 || (expected_in % out_sc.shape[1]) != 0) {
            return false;
        }
        out_sc_dt = (out_sc.dtype == DT_BF16) ? aila::DType::bf16 : aila::DType::f32;
        out_gs = static_cast<int>(expected_in / out_sc.shape[1]);
        return true;
    };

    auto load_int4sym_proj = [&](const std::string& name, MuseGlimmerLayer::Int4SymProj& dst,
                                 int64_t expected_in, int64_t expected_out) -> bool {
        if (parallel_load && !weights.has(name)) {
            HostTensorView wp_hv, sc_hv;
            aila::DType sc_dt = aila::DType::bf16;
            int gs = 0;
            if (check_int4sym_host_pair(name, expected_in, expected_out, wp_hv, sc_hv, sc_dt, gs)) {
                dst.packed = Tensor::allocate(ctx, wp_hv.shape, aila::DType::u8);
                dst.scales = Tensor::allocate(ctx, sc_hv.shape, sc_dt);
                fast_h2d_upload(dst.packed.data(), wp_hv.data(), wp_hv.bytes);
                fast_h2d_upload(dst.scales.data(), sc_hv.data(), sc_hv.bytes);
                dst.in_features = static_cast<int>(expected_in);
                dst.out_features = static_cast<int>(expected_out);
                dst.group_size = gs;
                return true;
            }
        }
        const std::string base = name.substr(0, name.size() - std::strlen(".weight"));
        const std::string s_name = base + ".scales";
        ensure_uploaded(name);
        ensure_uploaded(s_name);
        if (!weights.has(name) || !weights.has(s_name)) {
            set_error("Muse Glimmer INT4Sym: missing tensor " + name + " or " + s_name);
            return false;
        }
        Tensor& wp = weights.get(name);
        Tensor& sc = weights.get(s_name);
        if (wp.dtype() != aila::DType::u8 || wp.ndim() != 2 ||
            wp.shape(0) != expected_out || wp.shape(1) * 2 != expected_in) {
            set_error("Muse Glimmer INT4Sym: unexpected packed weight shape/dtype for " + name);
            return false;
        }
        if ((sc.dtype() != aila::DType::bf16 && sc.dtype() != aila::DType::f32) ||
            sc.ndim() != 2 || sc.shape(0) != expected_out || sc.shape(1) <= 0 ||
            (expected_in % sc.shape(1)) != 0) {
            set_error("Muse Glimmer INT4Sym: unexpected scales shape/dtype for " + s_name);
            return false;
        }
        dst.packed = Tensor::allocate(ctx, wp.shape(), wp.dtype());
        ctx.queue().memcpy(dst.packed.data(), wp.data(), wp.size_bytes());
        dst.scales = Tensor::allocate(ctx, sc.shape(), sc.dtype());
        ctx.queue().memcpy(dst.scales.data(), sc.data(), sc.size_bytes());
        ctx.synchronize();
        dst.in_features = static_cast<int>(expected_in);
        dst.out_features = static_cast<int>(expected_out);
        dst.group_size = static_cast<int>(expected_in / sc.shape(1));
        erase_weight(name);
        erase_weight(s_name);
        return true;
    };

    struct FusedPartSpec {
        std::string name;
        int64_t expected_out;
    };
    auto load_int4sym_fused_direct = [&](const std::vector<FusedPartSpec>& parts,
                                         int64_t expected_in,
                                         MuseGlimmerLayer::Int4SymProj& dst) -> bool {
        if (!parallel_load || parts.empty()) return false;
        std::vector<HostTensorView> wps(parts.size()), scs(parts.size());
        aila::DType sc_dt = aila::DType::bf16;
        int gs = 0;
        int64_t total_out = 0;
        for (size_t k = 0; k < parts.size(); ++k) {
            aila::DType k_dt = aila::DType::bf16;
            int k_gs = 0;
            if (weights.has(parts[k].name) ||
                !check_int4sym_host_pair(parts[k].name, expected_in, parts[k].expected_out,
                                         wps[k], scs[k], k_dt, k_gs)) {
                return false;
            }
            if (k == 0) { sc_dt = k_dt; gs = k_gs; }
            else if (k_dt != sc_dt || k_gs != gs) return false;
            total_out += parts[k].expected_out;
        }
        const int64_t half_k = expected_in / 2;
        const int64_t n_grp = expected_in / gs;
        dst.packed = Tensor::allocate(ctx, {total_out, half_k}, aila::DType::u8);
        dst.scales = Tensor::allocate(ctx, {total_out, n_grp}, sc_dt);
        size_t w_off = 0, s_off = 0;
        for (size_t k = 0; k < parts.size(); ++k) {
            fast_h2d_upload(static_cast<uint8_t*>(dst.packed.data()) + w_off, wps[k].data(), wps[k].bytes);
            fast_h2d_upload(static_cast<uint8_t*>(dst.scales.data()) + s_off, scs[k].data(), scs[k].bytes);
            w_off += wps[k].bytes;
            s_off += scs[k].bytes;
        }
        dst.in_features = static_cast<int>(expected_in);
        dst.out_features = static_cast<int>(total_out);
        dst.group_size = gs;
        return true;
    };
    auto fuse_int4sym_rows = [&](const std::vector<MuseGlimmerLayer::Int4SymProj*>& parts,
                                 MuseGlimmerLayer::Int4SymProj& dst) -> bool {
        if (parts.empty()) return false;
        int64_t total_out = 0;
        const int in_f = parts[0]->in_features;
        const int gs = parts[0]->group_size;
        const auto s_dt = parts[0]->scales.dtype();
        for (const auto* p : parts) {
            if (!p || !p->valid() || p->in_features != in_f ||
                p->group_size != gs || p->scales.dtype() != s_dt) {
                set_error("Muse Glimmer INT4Sym: incompatible projections for row fusion");
                return false;
            }
            total_out += p->out_features;
        }
        const int64_t half_k = in_f / 2;
        const int64_t n_grp = in_f / gs;
        dst.packed = Tensor::allocate(ctx, {total_out, half_k}, aila::DType::u8);
        dst.scales = Tensor::allocate(ctx, {total_out, n_grp}, s_dt);
        size_t w_off = 0, s_off = 0;
        for (const auto* p : parts) {
            const size_t wb = p->packed.size_bytes();
            const size_t sb = p->scales.size_bytes();
            ctx.queue().memcpy(static_cast<uint8_t*>(dst.packed.data()) + w_off, p->packed.data(), wb);
            ctx.queue().memcpy(static_cast<uint8_t*>(dst.scales.data()) + s_off, p->scales.data(), sb);
            w_off += wb;
            s_off += sb;
        }
        ctx.synchronize();
        dst.in_features = in_f;
        dst.out_features = static_cast<int>(total_out);
        dst.group_size = gs;
        return true;
    };

    // --- Embedding (BF16, [vocab, hidden]), first stage only ---
    const bool large_model_embed = (hidden_size_ >= 4096 || cfg.num_hidden_layers >= 48);
    const bool use_host_embed = aila::env::read_flag("AILA_MUSE_HOST_EMBED", large_model_embed);
    const bool has_untied_head = weights.has("lm_head.weight") ||
                                 weights.has_host("lm_head.weight") ||
                                 weights.has(text_prefix + "lm_head.weight") ||
                                 weights.has_host(text_prefix + "lm_head.weight");
    if (stage_cfg_.is_first_stage()) {
        const std::string embed_name = text_prefix + "embed_tokens.weight";
        const HostTensorView host_view =
            (use_host_embed && has_untied_head && weights.has_host(embed_name))
                ? weights.host_view(embed_name)
                : HostTensorView{};
        if (host_view.valid() && host_view.dtype == DT_BF16 &&
            host_view.shape.size() == 2 &&
            host_view.shape[0] == cfg.vocab_size &&
            host_view.shape[1] == hidden_size_) {
            embed_host_ = host_view;
            embed_weight_ = nullptr;
            embed_host_cap_ = prefill_row_chunk_cap();
            embed_host_ids_ = static_cast<int*>(
                ctx.alloc_host(static_cast<size_t>(embed_host_cap_) * sizeof(int)));
            embed_host_rows_ = static_cast<uint8_t*>(
                ctx.alloc_host(static_cast<size_t>(embed_host_cap_) *
                               static_cast<size_t>(hidden_size_) * sizeof(bf16)));
            if (!embed_host_ids_ || !embed_host_rows_) {
                free_host_embed_buffers();
                set_error("Muse Glimmer: failed to allocate pinned host embedding buffers");
                return false;
            }
            AILA_LOG_INFO("[MuseGlimmer] embed_tokens kept on host mmap (saved %.1f MiB VRAM)",
                          (static_cast<double>(cfg.vocab_size) * hidden_size_ * sizeof(bf16)) /
                              (1024.0 * 1024.0));
        } else {
            embed_host_ = {};
            embed_weight_ = require_bf16(embed_name, cfg.vocab_size, hidden_size_);
            if (!embed_weight_) return false;
            AILA_LOG_INFO("[MuseGlimmer] embed_tokens loaded (bf16)");
        }
    } else {
        embed_weight_ = nullptr;
        embed_host_ = {};
    }

    // --- Decoder layers owned by this stage only ---
    layers_.resize(static_cast<size_t>(cfg.num_hidden_layers));
    for (int i = stage_l_begin; i < stage_l_end; ++i) {
        auto& layer = layers_[static_cast<size_t>(i)];
        const std::string prefix = text_prefix + "layers." + std::to_string(i) + ".";

        layer.input_ln_weight = centered_norm_weight(prefix + "input_layernorm.weight");
        layer.pre_ff_ln_weight = centered_norm_weight(prefix + "pre_feedforward_layernorm.weight");
        layer.post_attn_ln_weight = centered_norm_weight(prefix + "post_attention_layernorm.weight");
        layer.post_ff_ln_weight = centered_norm_weight(prefix + "post_feedforward_layernorm.weight");
        if (!layer.input_ln_weight || !layer.pre_ff_ln_weight ||
            !layer.post_attn_ln_weight || !layer.post_ff_ln_weight) {
            return false;
        }
        layer.q_norm_weight = &q_norm_scaled_;
        layer.k_norm_weight = &qk_norm_ones_;

        layer.cacheIndex = i;
        layer.sliding = cfg.is_sliding_layer(i) && cfg.sliding_window > 0;
        if (cfg.has_rope_for_layer(i)) {
            // The reference builds one shared rotary embedding from the global
            // rope_theta and only treats layer_rope_theta == 0 as a NoPE switch.
            layer.ropeTheta = cfg.rope_theta > 0.0f
                ? cfg.rope_theta
                : cfg.layer_rope_theta[static_cast<size_t>(i)];
        } else {
            layer.ropeTheta = 0.0f;
        }

        if (is_int4sym_) {
            prefetch_layer_mmap(i + 1);
            if (!load_int4sym_fused_direct(
                    {{prefix + "self_attn.q_proj.weight", q_dim_},
                     {prefix + "self_attn.k_proj.weight", kv_dim_},
                     {prefix + "self_attn.v_proj.weight", kv_dim_}},
                    hidden_size_, layer.int4_qkv_proj)) {
                MuseGlimmerLayer::Int4SymProj iq, ik, iv;
                if (!load_int4sym_proj(prefix + "self_attn.q_proj.weight", iq, hidden_size_, q_dim_) ||
                    !load_int4sym_proj(prefix + "self_attn.k_proj.weight", ik, hidden_size_, kv_dim_) ||
                    !load_int4sym_proj(prefix + "self_attn.v_proj.weight", iv, hidden_size_, kv_dim_) ||
                    !fuse_int4sym_rows({&iq, &ik, &iv}, layer.int4_qkv_proj)) {
                    return false;
                }
            }
            if (!load_int4sym_proj(prefix + "self_attn.gate_proj.weight", layer.int4_attn_gate_proj,
                                   hidden_size_, q_dim_) ||
                !load_int4sym_proj(prefix + "self_attn.o_proj.weight", layer.int4_o_proj,
                                   q_dim_, hidden_size_)) {
                return false;
            }
            if (!load_int4sym_fused_direct(
                    {{prefix + "mlp.gate_proj.weight", ff_dim_},
                     {prefix + "mlp.up_proj.weight", ff_dim_}},
                    hidden_size_, layer.int4_gate_up_proj)) {
                MuseGlimmerLayer::Int4SymProj ig, iu;
                if (!load_int4sym_proj(prefix + "mlp.gate_proj.weight", ig, hidden_size_, ff_dim_) ||
                    !load_int4sym_proj(prefix + "mlp.up_proj.weight", iu, hidden_size_, ff_dim_) ||
                    !fuse_int4sym_rows({&ig, &iu}, layer.int4_gate_up_proj)) {
                    return false;
                }
            }
            if (!load_int4sym_proj(prefix + "mlp.down_proj.weight", layer.int4_down_proj,
                                   ff_dim_, hidden_size_)) {
                return false;
            }
            if (!parallel_load) {
                ctx.synchronize();
            }
            continue;
        }

        Projection q_proj, k_proj, v_proj;
        if (!init_quant_proj(prefix + "self_attn.q_proj.weight", q_proj, hidden_size_, q_dim_) ||
            !init_quant_proj(prefix + "self_attn.k_proj.weight", k_proj, hidden_size_, kv_dim_) ||
            !init_quant_proj(prefix + "self_attn.v_proj.weight", v_proj, hidden_size_, kv_dim_)) {
            return false;
        }
        std::string fused_error;
        if (!layer.qkv_proj.InitNf4FusedRows(ctx, q_proj, k_proj, v_proj, &fused_error)) {
            set_error(fused_error);
            return false;
        }
        if (!init_quant_proj(prefix + "self_attn.gate_proj.weight", layer.attn_gate_proj,
                             hidden_size_, q_dim_) ||
            !init_quant_proj(prefix + "self_attn.o_proj.weight", layer.o_proj,
                             q_dim_, hidden_size_)) {
            return false;
        }

        Projection gate_proj, up_proj;
        if (!init_quant_proj(prefix + "mlp.gate_proj.weight", gate_proj, hidden_size_, ff_dim_) ||
            !init_quant_proj(prefix + "mlp.up_proj.weight", up_proj, hidden_size_, ff_dim_) ||
            !init_quant_proj(prefix + "mlp.down_proj.weight", layer.down_proj,
                             ff_dim_, hidden_size_)) {
            return false;
        }
        if (!layer.gate_up_proj.InitNf4FusedRows(ctx, gate_proj, up_proj, &fused_error)) {
            set_error(fused_error);
            return false;
        }

        // Individual BNB4 tensors fused into the row-fused projections are no
        // longer referenced (keep quant_map — fused linears still use it).
        ctx.synchronize();
        erase_bnb_weight(prefix + "self_attn.q_proj.weight");
        erase_bnb_weight(prefix + "self_attn.k_proj.weight");
        erase_bnb_weight(prefix + "self_attn.v_proj.weight");
        erase_bnb_weight(prefix + "mlp.gate_proj.weight");
        erase_bnb_weight(prefix + "mlp.up_proj.weight");
    }
    if (parallel_load && is_int4sym_) {
        // Single drain for all batched async H2D uploads launched across this stage.
        ctx.synchronize();
        const double st_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - load_t0).count();
        const double mib = static_cast<double>(stage_h2d_bytes) / (1024.0 * 1024.0);
        const double gb_s = (st_ms > 0.0) ? (static_cast<double>(stage_h2d_bytes) / (st_ms * 1.0e6)) : 0.0;
        AILA_LOG_INFO("[MuseGlimmer Load] stage=%d/%d layers=[%d,%d) wall_ms=%.1f h2d=%.1fMiB bw=%.2fGB/s ce=%d",
                      stage_cfg_.stage_id, stage_cfg_.stage_count, stage_l_begin, stage_l_end,
                      st_ms, mib, gb_s, load_ce ? 1 : 0);
    }
    AILA_LOG_INFO("[MuseGlimmer] Stage %d/%d: %d decoder layers loaded [%d,%d) (%s, %d sliding)",
                  stage_cfg_.stage_id, stage_cfg_.stage_count, stage_l_end - stage_l_begin,
                  stage_l_begin, stage_l_end, is_int4sym_ ? "int4sym" : "nf4",
                  [&] {
                      int sliding = 0;
                      for (int i = stage_l_begin; i < stage_l_end; ++i) {
                          sliding += layers_[static_cast<size_t>(i)].sliding ? 1 : 0;
                      }
                      return sliding;
                  }());

    // --- Final weighted RMSNorm + LM head, last stage only ---
    if (stage_cfg_.is_last_stage()) {
        final_norm_weight_ = require_bf16(text_prefix + "norm.weight", 0, 0);
        if (!final_norm_weight_) return false;
        if (final_norm_weight_->ndim() != 1 || final_norm_weight_->shape(0) != hidden_size_) {
            set_error("Muse Glimmer: final norm weight must have shape [" +
                      std::to_string(hidden_size_) + "]");
            return false;
        }

        // --- LM head (untied BF16 [vocab, hidden]) ---
        ensure_uploaded("lm_head.weight");
        ensure_uploaded(text_prefix + "lm_head.weight");
        std::string lm_head_name;
        if (weights.has("lm_head.weight")) {
            lm_head_name = "lm_head.weight";
        } else if (weights.has(text_prefix + "lm_head.weight")) {
            lm_head_name = text_prefix + "lm_head.weight";
        }
        // The checkpoint stores the head in the NT layout [vocab, hidden] that
        // Linear::gemv_bf16 / gemm_bf16_nt consume directly. Handing that tensor to
        // Linear with preprocessed=false, prepare_gemv=false avoids both the
        // transpose copy into a [hidden, vocab] matrix and the eager GEMV weight
        // copy (2 x 2.69 GB at the real 151k vocab) - see Qwen35HybridBackend.
        if (!lm_head_name.empty()) {
            Tensor* lm_w = require_bf16(lm_head_name, cfg.vocab_size, hidden_size_);
            if (!lm_w) return false;
            const bool bf16_scales = aila::env::read_flag("AILA_MUSE_BF16_ABSMAX", true);
            const bool want_int4sym_head = aila::env::read_flag("AILA_MUSE_LM_HEAD_INT4SYM", true);
            const bool want_nf4_head = !want_int4sym_head && aila::env::read_flag("AILA_MUSE_LM_HEAD_NF4", false);
            const bool want_q8_head = !want_int4sym_head && !want_nf4_head &&
                aila::env::read_flag("AILA_MUSE_LM_HEAD_Q8", large_model_embed);
            const size_t bf16_bytes =
                static_cast<size_t>(cfg.vocab_size) * static_cast<size_t>(hidden_size_) * sizeof(bf16);
            if (want_int4sym_head && (hidden_size_ % 256) == 0 && (cfg.vocab_size % 16) == 0) {
                lm_head_nf4_weight_ = Tensor::allocate(
                    ctx, {cfg.vocab_size, hidden_size_ / 2}, aila::DType::u8);
                lm_head_nf4_absmax_ = Tensor::allocate(
                    ctx, {cfg.vocab_size, hidden_size_ / 64},
                    bf16_scales ? aila::DType::bf16 : aila::DType::f32);
                aurex::quantize_bf16_to_int4_sym_64(
                    ctx.aurex(), lm_w->data_as<bf16>(),
                    lm_head_nf4_weight_.data_as<uint8_t>(), lm_head_nf4_absmax_.data(),
                    bf16_scales ? aurex::DType::BF16 : aurex::DType::F32,
                    cfg.vocab_size, hidden_size_);
                ctx.synchronize();
                weights.erase(lm_head_name);
                lm_head_nf4_enabled_ = true;
                lm_head_int4sym_enabled_ = true;
                const size_t i4_bytes =
                    lm_head_nf4_weight_.size_bytes() + lm_head_nf4_absmax_.size_bytes();
                AILA_LOG_INFO("[MuseGlimmer] lm_head quantized to INT4Sym group-64 (%s scales, %.1f MiB, saved %.1f MiB VRAM)",
                              bf16_scales ? "bf16" : "f32",
                              i4_bytes / (1024.0 * 1024.0),
                              (bf16_bytes > i4_bytes ? bf16_bytes - i4_bytes : 0) / (1024.0 * 1024.0));
            } else if (want_nf4_head && (hidden_size_ % 256) == 0 && (cfg.vocab_size % 16) == 0) {
                lm_head_nf4_weight_ = Tensor::allocate(
                    ctx, {cfg.vocab_size, hidden_size_ / 2}, aila::DType::u8);
                lm_head_nf4_absmax_ = Tensor::allocate(
                    ctx, {cfg.vocab_size, hidden_size_ / 64},
                    bf16_scales ? aila::DType::bf16 : aila::DType::f32);
                aurex::quantize_bf16_to_nf4_64(
                    ctx.aurex(), lm_w->data_as<bf16>(),
                    lm_head_nf4_weight_.data_as<uint8_t>(), lm_head_nf4_absmax_.data(),
                    bf16_scales ? aurex::DType::BF16 : aurex::DType::F32,
                    cfg.vocab_size, hidden_size_);
                ctx.synchronize();
                weights.erase(lm_head_name);
                lm_head_nf4_enabled_ = true;
                const size_t nf4_bytes =
                    lm_head_nf4_weight_.size_bytes() + lm_head_nf4_absmax_.size_bytes();
                AILA_LOG_INFO("[MuseGlimmer] lm_head quantized to NF4 group-64 (%s scales, %.1f MiB, saved %.1f MiB VRAM)",
                              bf16_scales ? "bf16" : "f32",
                              nf4_bytes / (1024.0 * 1024.0),
                              (bf16_bytes > nf4_bytes ? bf16_bytes - nf4_bytes : 0) / (1024.0 * 1024.0));
            } else if (want_q8_head && (hidden_size_ % 64) == 0 && (cfg.vocab_size % 16) == 0 &&
                       ops::bf16_q8_head_supported(ctx, hidden_size_, cfg.vocab_size)) {
                lm_head_q8_weight_ = Tensor::allocate(
                    ctx, {cfg.vocab_size, hidden_size_}, aila::DType::s8);
                lm_head_q8_scale_ = Tensor::allocate(
                    ctx, {cfg.vocab_size, hidden_size_ / 64}, aila::DType::f32);
                ops::quantize_bf16_weights_q8_64(ctx, *lm_w, lm_head_q8_weight_, lm_head_q8_scale_);
                if (bf16_scales) {
                    Tensor scale_bf16 = Tensor::allocate(
                        ctx, {cfg.vocab_size, hidden_size_ / 64}, aila::DType::bf16);
                    const int64_t scale_elems = lm_head_q8_scale_.numel();
                    aurex::cast_tensor(
                        ctx.aurex(),
                        aurex::TensorView::make_1d(lm_head_q8_scale_.data(), scale_elems, aurex::DType::F32),
                        aurex::TensorView::make_1d(scale_bf16.data(), scale_elems, aurex::DType::BF16));
                    ctx.synchronize();
                    lm_head_q8_scale_ = std::move(scale_bf16);
                } else {
                    ctx.synchronize();
                }
                weights.erase(lm_head_name);
                lm_head_q8_enabled_ = true;
                const size_t q8_bytes =
                    lm_head_q8_weight_.size_bytes() + lm_head_q8_scale_.size_bytes();
                AILA_LOG_INFO("[MuseGlimmer] lm_head quantized to Q8 group-64 (%s scales, %.1f MiB, saved %.1f MiB VRAM)",
                              bf16_scales ? "bf16" : "f32",
                              q8_bytes / (1024.0 * 1024.0),
                              (bf16_bytes > q8_bytes ? bf16_bytes - q8_bytes : 0) / (1024.0 * 1024.0));
            } else {
                lm_head_.init(ctx, *lm_w, hidden_size_, cfg.vocab_size, /*preprocessed=*/false,
                              /*prepare_gemv=*/false);
                AILA_LOG_INFO("[MuseGlimmer] lm_head loaded (untied dense bf16, zero-copy NT)");
            }
        } else {
            // Tied fallback: reuse the BF16 embedding table [vocab, hidden] as-is.
            // Use the tensor require_bf16 resolves, not embed_weight_: on a
            // follower last stage embed_weight_ stays null (the embedding is
            // loaded by the first stage) while the tied table still resolves
            // from the shared weights map; on the first stage both are the
            // same tensor.
            Tensor* tied_lm_head = require_bf16(text_prefix + "embed_tokens.weight",
                                                cfg.vocab_size, hidden_size_);
            if (tied_lm_head == nullptr) {
                return false;
            }
            lm_head_.init(ctx, *tied_lm_head, hidden_size_, cfg.vocab_size,
                          /*preprocessed=*/false, /*prepare_gemv=*/false);
            AILA_LOG_INFO("[MuseGlimmer] lm_head (tied with embed_tokens, zero-copy NT)");
        }
    } else {
        final_norm_weight_ = nullptr;
    }

    // --- Persistent buffers ---
    buf_.logits = Tensor::allocate(
        ctx, {16, static_cast<int64_t>(cfg.vocab_size)}, aila::DType::bf16);
    buf_.logits_f32 = Tensor::allocate(
        ctx, {16, static_cast<int64_t>(cfg.vocab_size)}, aila::DType::f32);
    buf_.scores_placeholder = Tensor::allocate(ctx, {1}, aila::DType::f32);

    runtime_seq_capacity_ = 0;
    const int env_micro_chunk = aila::env::read_int_raw("AILA_PP_PREFILL_MICRO_CHUNK", -1);
    const int default_presize = (env_micro_chunk > 0) ? env_micro_chunk : 768;
    const int presize_env = aila::env::read_int_raw("AILA_MUSE_PRESIZE_ROWS", default_presize);
    const int presize_rows = (presize_env > 0)
        ? std::min(max_seq_len_, std::min(prefill_row_chunk_cap(), std::max(16, presize_env)))
        : 1;
    ensure_runtime_buffers(ctx, presize_rows, presize_rows);
    if (presize_rows > 16) {
        const int presize_kv = std::min(
            max_seq_len_,
            ((cfg.sliding_window > 0 ? cfg.sliding_window : 2048) + presize_rows));
        ensure_prefill_workspace(ctx, presize_rows, presize_kv);
        if (stage_cfg_.is_last_stage()) {
            ensure_verify_logits(ctx, 16);
        }
    }

    const bool compact_absmax = aila::env::read_flag("AILA_MUSE_BF16_ABSMAX", true);
    int compacted_projs = 0;
    size_t saved_absmax_bytes = 0;
    for (int i = stage_l_begin; i < stage_l_end; ++i) {
        auto& layer = layers_[static_cast<size_t>(i)];
        layer.qkv_proj.ApplyPolicy(policy_);
        layer.attn_gate_proj.ApplyPolicy(policy_);
        layer.o_proj.ApplyPolicy(policy_);
        layer.gate_up_proj.ApplyPolicy(policy_);
        layer.down_proj.ApplyPolicy(policy_);
        if (compact_absmax) {
            for (Projection* proj : {&layer.qkv_proj, &layer.attn_gate_proj,
                                     &layer.o_proj, &layer.gate_up_proj,
                                     &layer.down_proj}) {
                auto* bnb = proj->AsNf4();
                if (!bnb || bnb->has_bf16_absmax() || !bnb->absmax_f32_tensor().valid()) continue;
                const size_t f32_bytes = bnb->absmax_f32_tensor().size_bytes();
                if (bnb->compact_absmax_to_bf16(ctx)) {
                    ++compacted_projs;
                    saved_absmax_bytes += f32_bytes / 2;
                }
            }
        }
    }
    if (compact_absmax && compacted_projs > 0) {
        AILA_LOG_INFO("[MuseGlimmer] Stage %d/%d: compacted %d NF4 absmax tables F32->BF16 (saved %.1f MiB VRAM)",
                      stage_cfg_.stage_id, stage_cfg_.stage_count, compacted_projs,
                      saved_absmax_bytes / (1024.0 * 1024.0));
    }
    lm_head_.set_enable_bf16_gemv(policy_.bf16_gemv);

    // If this is the pipeline head, initialize follower stages (1..S-1) and
    // the host-pinned boundary transport.
    if (stage_cfg_.stage_id == 0 && pp_device_indices.size() >= 2) {
        if (!pending_followers.empty()) {
            const double s0_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - load_t0).count();
            AILA_LOG_INFO("[MuseGlimmer Load] stage=0/%d layers=[%d,%d) wall_ms=%.1f parallel=1",
                          stage_cfg_.stage_count, stage_l_begin, stage_l_end, s0_ms);
            join_followers();
            for (const auto& pf : pending_followers) {
                if (!pf.ok) {
                    set_error(pf.err.empty() ? "MuseGlimmer PP: parallel follower stage load failed" : pf.err);
                    pp_peers_.clear();
                    return false;
                }
            }
            const double total_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - load_t0).count();
            AILA_LOG_INFO("[MuseGlimmer Load] all %zu PP stages ready wall_ms=%.1f parallel=1",
                          1 + pp_peers_.size(), total_ms);
        } else {
        auto gpus = Context::enumerate_gpu_devices(/*discrete_only=*/false);
        if (gpus.empty()) {
            set_error("MuseGlimmer PP: no Level Zero GPU devices found");
            return false;
        }
        std::vector<sycl::device> stage_devs;
        stage_devs.reserve(pp_device_indices.size());
        for (int dev_idx : pp_device_indices) {
            if (dev_idx < 0 || dev_idx >= static_cast<int>(gpus.size())) {
                set_error("MuseGlimmer PP: requested device index " + std::to_string(dev_idx) +
                          " out of range (detected " + std::to_string(gpus.size()) + " GPU(s))");
                return false;
            }
            stage_devs.push_back(gpus[static_cast<size_t>(dev_idx)].device);
        }
        // Reuse Stage 0's sycl::context when the peer device is already a
        // member of it (virtual PP on one card, or same-driver dual GPU).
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
            constexpr bool kDefaultSharedCtx = true;
#else
            constexpr bool kDefaultSharedCtx = true;
#endif
            const bool allow_shared_ctx = aila::env::read_flag("AILA_PP_SHARED_CTX", kDefaultSharedCtx);
            const bool in_stage0_ctx = allow_shared_ctx &&
                std::find(stage0_ctx_devs.begin(), stage0_ctx_devs.end(), target_dev) !=
                    stage0_ctx_devs.end();
            const sycl::context& target_sycl_ctx =
                in_stage0_ctx ? stage0_sycl_ctx : peer_sycl_ctxs[s - 1];
            peer.ctx = std::make_unique<Context>(target_sycl_ctx, target_dev);
            peer.weights.borrow_host_index_from(weights, peer.ctx.get());
            peer.backend = std::make_unique<MuseGlimmerBnb4Backend>();
            peer.worker = std::make_unique<StageWorker>();

            int share_div = 0;
            for (size_t k = s; k < pp_device_indices.size(); ++k) {
                if (pp_device_indices[k] == pp_device_indices[s]) ++share_div;
            }
            PipelineStageSpec pcfg{};
            pcfg.stage_id = static_cast<int>(s);
            pcfg.stage_count = static_cast<int>(pp_device_indices.size());
            pcfg.layer_begin = cursor;
            pcfg.layer_end = cursor + pp_layer_splits[s];
            pcfg.vram_share_divisor = std::max(1, share_div);
            cursor += pp_layer_splits[s];
            peer.backend->SetPipelineStageSpec(pcfg);

            AILA_LOG_INFO("[MuseGlimmer PP] Loading follower Stage %d/%d: layers=[%d,%d) dev=%d (%s)",
                          pcfg.stage_id, pcfg.stage_count, pcfg.layer_begin, pcfg.layer_end,
                          peer.device_index, gpus[static_cast<size_t>(peer.device_index)].name.c_str());
            if (!peer.backend->load(*peer.ctx, peer.weights, spec, max_seq_len, error_message)) {
                pp_peers_.clear();
                return false;
            }
            pp_peers_.push_back(std::move(peer));
        }
            const double total_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - load_t0).count();
            AILA_LOG_INFO("[MuseGlimmer Load] all %zu PP stages ready wall_ms=%.1f parallel=0",
                          1 + pp_peers_.size(), total_ms);
        }

        std::vector<Context*> all_ctxs;
        all_ctxs.reserve(1 + pp_peers_.size());
        all_ctxs.push_back(&ctx);
        for (auto& p : pp_peers_) all_ctxs.push_back(p.ctx.get());
        // 256 KiB covers decode hidden [1, hidden] bf16; grows on demand for prefill.
        pp_transport_ = aila::multigpu::CreateHostPinnedTransport(all_ctxs, 256ull * 1024ull);
        AILA_LOG_INFO("[MuseGlimmer PP] Pipeline ready: stages=%zu transport=%s boundary0_shared_ctx=%d",
                      1 + pp_peers_.size(), pp_transport_->Name(),
                      pp_transport_->UsesSharedContext(0) ? 1 : 0);
    }
    // Optional C12-2 KVQSA-13Global sparse attention adapter (opt-in via AILA_MUSE_KVQSA_MODEL).
    const std::string kvqsa_path = aila::env::read_string("AILA_MUSE_KVQSA_MODEL", "");
    if (!kvqsa_path.empty()) {
        const int topk = aila::env::read_int_raw("AILA_MUSE_KVQSA_TOPK", 512);
        const int min_pos = aila::env::read_int_raw("AILA_MUSE_KVQSA_MIN_POS", 4096);
        const int sink_p = aila::env::read_int_raw("AILA_MUSE_KVQSA_SINK_PAGES", 2);
        const int rec_p = aila::env::read_int_raw("AILA_MUSE_KVQSA_RECENT_PAGES", 4);
        kvqsa_ = ops::MuseKvqsa13Global::Load(
            ctx.queue(), kvqsa_path, cfg.hidden_size, stage_l_begin, stage_l_end,
            topk, min_pos, sink_p, rec_p);
    }
    // C11-2: Optional Host-RAM 64-token-block Radix Prefix Cache (0.00 MiB VRAM).
    // Coordinates budget with unified Server SessionStateStore when server cache is active.
    if (stage_cfg_.is_first_stage() && aila::env::read_flag("AILA_MUSE_PREFIX_CACHE", false)) {
        const int mb = std::max(64, aila::env::read_int_raw("AILA_MUSE_PREFIX_CACHE_MB", 4096));
        prefix_cache_ = std::make_unique<aila::muse::MusePrefixCache>(
            static_cast<size_t>(mb) * 1024ull * 1024ull);
        AILA_LOG_INFO("[MuseGlimmer] C11-2 PrefixCache enabled: budget=%d MiB Host RAM (64t chained blocks)", mb);
    } else {
        prefix_cache_.reset();
    }
    sessionOwner_ = std::make_shared<const SessionOwner>();
    AILA_LOG_INFO("[MuseGlimmer] Model fully loaded and initialized (%s)",
                  is_int4sym_ ? "int4sym" : "nf4");
    return true;
}

void MuseGlimmerBnb4Backend::SetExecutionPolicy(const aila::ExecutionPolicy& policy) {
    const bool changed = policy_affects_muse_decode(policy_, policy);
    policy_ = policy;
    has_explicit_policy_ = true;
    const int layer_end = std::min(stage_layer_end(), static_cast<int>(layers_.size()));
    for (int i = stage_layer_begin(); i < layer_end; ++i) {
        auto& layer = layers_[static_cast<size_t>(i)];
        layer.qkv_proj.ApplyPolicy(policy_);
        layer.attn_gate_proj.ApplyPolicy(policy_);
        layer.o_proj.ApplyPolicy(policy_);
        layer.gate_up_proj.ApplyPolicy(policy_);
        layer.down_proj.ApplyPolicy(policy_);
    }
    lm_head_.set_enable_bf16_gemv(policy_.bf16_gemv);
    if (!changed) return;
    // A cached L0 command list is a closed plan compiled under the previous
    // policy: it bakes in the per-projection kernel form and the lm_head GEMV
    // path, and it is keyed only on activation buffers, never on the policy.
    // Bump the epoch so every Session (including the explicit ones the caller
    // owns and this backend cannot enumerate) rebuilds on its next decode, and
    // drop the plans we can reach right now so the stale lists are released.
    ++policy_epoch_;
    if (defaultSession_) {
        InvalidateL0DecodePlan(*defaultSession_);
        for (auto& peer_session : defaultSession_->peer_sessions_) {
            if (peer_session) InvalidateL0DecodePlan(*peer_session);
        }
    }
    AILA_LOG_INFO("[MuseGlimmer] Execution policy changed: retired cached L0 decode plans (epoch=%llu)",
                  static_cast<unsigned long long>(policy_epoch_));
}

void MuseGlimmerBnb4Backend::ensure_runtime_buffers(Context& ctx, int seq_len, int scratch_seq) {
    const int want_scratch = scratch_seq > 0 ? scratch_seq : seq_len;
    const bool need_hidden = seq_len > runtime_hidden_capacity_;
    const bool need_scratch = want_scratch > runtime_seq_capacity_;
    if (!need_hidden && !need_scratch) return;

    // Another Session may have just submitted work using these allocations.
    // Tensor replacement frees USM immediately, so growth must drain first.
    if (buf_.hidden.valid() || buf_.normed.valid()) ctx.synchronize();

    const int H = hidden_size_;
    // Decode batches contain independent rows: B may exceed a very small
    // per-Session context capacity.
    const auto grow_cap = [&](int want) {
        return std::max(want, std::min(max_seq_len_, round_up_seq(want, 64)));
    };

    if (need_hidden) {
        // buf_.hidden is the one buffer a PP boundary transport writes into
        // directly ([rows, H]), so it keeps the full call row count.
        runtime_hidden_capacity_ = grow_cap(seq_len);
        buf_.hidden = Tensor::allocate(ctx, {runtime_hidden_capacity_, H});
    }
    if (need_scratch) {
        // Every other per-row buffer is layer scratch: chunked prefills only
        // ever touch kMaxPrefillRowsPerChunk rows at a time.
        runtime_seq_capacity_ = grow_cap(want_scratch);
        buf_.normed = Tensor::allocate(ctx, {runtime_seq_capacity_, H});
        buf_.qkv = Tensor::allocate(ctx, {runtime_seq_capacity_, fused_qkv_dim_});
        buf_.q = Tensor::allocate(ctx, {runtime_seq_capacity_, q_dim_});
        buf_.k = Tensor::allocate(ctx, {runtime_seq_capacity_, kv_dim_});
        buf_.v = Tensor::allocate(ctx, {runtime_seq_capacity_, kv_dim_});
        buf_.attn_gate = Tensor::allocate(ctx, {runtime_seq_capacity_, q_dim_});
        buf_.attn_out = Tensor::allocate(ctx, {runtime_seq_capacity_, q_dim_});
        buf_.proj_out = Tensor::allocate(ctx, {runtime_seq_capacity_, H});
        buf_.norm_scratch = Tensor::allocate(ctx, {runtime_seq_capacity_, H});
        buf_.gate_up = Tensor::allocate(ctx, {runtime_seq_capacity_, 2 * ff_dim_});
        buf_.gate = Tensor::allocate(ctx, {runtime_seq_capacity_, ff_dim_});
        buf_.up = Tensor::allocate(ctx, {runtime_seq_capacity_, ff_dim_});
    }
    AILA_LOG_INFO("[MuseGlimmer] Runtime buffers resized: hidden_cap=%d scratch_cap=%d",
                  runtime_hidden_capacity_, runtime_seq_capacity_);
}

void MuseGlimmerBnb4Backend::ensure_prefill_workspace(Context& ctx, int q_len,
                                                     int kv_slice_len) {
    if (kv_slice_len <= 0) return;
    const bool need_mask = q_len > mask_q_capacity_ || kv_slice_len > mask_kv_capacity_;
    const bool need_kv = kv_slice_len > kv_full_capacity_;
    if (!need_mask && !need_kv) return;

    if (buf_.mask.valid() || buf_.k_full.valid()) ctx.synchronize();

    if (need_mask) {
        const int q_cap = std::max(q_len, round_up_seq(q_len, 64));
        const int kv_cap = std::max(kv_slice_len,
                                    std::max(mask_kv_capacity_, round_up_seq(kv_slice_len, 256)));
        buf_.mask = Tensor::allocate(ctx, {q_cap, kv_cap}, aila::DType::f32);
        mask_q_capacity_ = q_cap;
        mask_kv_capacity_ = kv_cap;
    }
    if (need_kv) {
        const int kv_cap = std::max(kv_slice_len, round_up_seq(kv_slice_len, 256));
        buf_.k_full = Tensor::allocate(ctx, {kv_cap, kv_dim_});
        buf_.v_full = Tensor::allocate(ctx, {kv_cap, kv_dim_});
        kv_full_capacity_ = kv_cap;
    }
    AILA_LOG_INFO("[MuseGlimmer] Prefill workspace resized: mask=[%d,%d] kv_slice_cap=%d",
                  mask_q_capacity_, mask_kv_capacity_, kv_full_capacity_);
}

void MuseGlimmerBnb4Backend::ensure_ring_scratch(Context& ctx, int rows) {
    if (rows <= 0 || rows <= ring_scratch_rows_) return;
    if (buf_.k_ring.valid() || buf_.v_ring.valid()) ctx.synchronize();
    buf_.k_ring = Tensor::allocate(
        ctx, {static_cast<int64_t>(cfg_.num_key_value_heads),
              static_cast<int64_t>(rows),
              static_cast<int64_t>(cfg_.head_dim)});
    buf_.v_ring = Tensor::allocate(
        ctx, {static_cast<int64_t>(cfg_.num_key_value_heads),
              static_cast<int64_t>(rows),
              static_cast<int64_t>(cfg_.head_dim)});
    ring_scratch_rows_ = rows;
}

void MuseGlimmerBnb4Backend::execute_layer(Context& ctx, MuseGlimmerLayer& layer,
                                           int layerIndex, Session& session,
                                           int start_pos, int rows, bool decode,
                                           Tensor& hidden_state,
                                           bool skip_input_norm,
                                           const Tensor* next_input_ln_weight,
                                           bool use_fused_norm) {
    // KV tensors are indexed by the stage-local layer order.
    const int cacheIndex = layerIndex - stage_layer_begin();
    Session::KvLayer& kvLayer = session.kv(static_cast<std::size_t>(cacheIndex));
    Tensor& k_cache = kvLayer.k;
    Tensor& v_cache = kvLayer.v;
    // Non-ring layers are plain [capacity] linear caches; ring sliding layers
    // use a matching 2 * window row stride.
    const int cacheCapacity = kvLayer.rows;
    const bool ringLayer = kvLayer.ring;
    const int window = kvLayer.window;
    const int H = hidden_size_;
    const int headDim = cfg_.head_dim;
    const int nHeads = cfg_.num_attention_heads;
    const int nKv = cfg_.num_key_value_heads;
    const int FF = ff_dim_;

    // 1. Centered input RMSNorm (1 + w already synthesized, eps = rms_norm_eps).
    static const bool s_prof_verify = aila::env::read_flag("AILA_MUSE_PROFILE_VERIFY", false);
    const bool prof = s_prof_verify && (rows >= 2 && rows <= 2048);
    using ProfClock = std::chrono::steady_clock;
    auto prof_ms = [](ProfClock::time_point a, ProfClock::time_point b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };
    struct VerifyProf {
        double norm = 0, qkv_gate = 0, attn_prep = 0, attn_sdpa = 0, o_proj = 0, mlp_gu = 0, mlp_down = 0;
        int layers = 0, last_pos = 0, last_rows = 0;
    };
    static thread_local VerifyProf s_vp{};
    ProfClock::time_point pt0, pt1;
    if (prof) { ctx.synchronize(); pt0 = ProfClock::now(); }
    if (!skip_input_norm) {
        ops::rms_norm(ctx, hidden_state, *layer.input_ln_weight, cfg_.rms_norm_eps,
                      buf_.normed, rows, H);
    }
    if (prof) { ctx.synchronize(); pt1 = ProfClock::now(); s_vp.norm += prof_ms(pt0, pt1); pt0 = pt1; }

    auto forward_proj = [&](Projection& nf4_proj, MuseGlimmerLayer::Int4SymProj& i4_proj,
                            Tensor& in, Tensor& out, bool reuse_q_src = false) {
        if (i4_proj.valid()) {
            const auto w_v = aurex::TensorView::make_2d(
                i4_proj.packed.data(), i4_proj.out_features, i4_proj.in_features / 2, aurex::DType::U8);
            const auto s_v = aurex::TensorView::make_2d(
                i4_proj.scales.data(), i4_proj.out_features, i4_proj.in_features / i4_proj.group_size,
                i4_proj.scales.dtype() == aila::DType::bf16 ? aurex::DType::BF16 : aurex::DType::F32);
            const auto x_v = (rows == 1)
                ? aurex::TensorView::make_1d(in.data(), i4_proj.in_features, aurex::DType::BF16)
                : aurex::TensorView::make_2d(in.data(), rows, i4_proj.in_features, aurex::DType::BF16);
            const auto y_v = (rows == 1)
                ? aurex::TensorView::make_1d(out.data(), i4_proj.out_features, aurex::DType::BF16)
                : aurex::TensorView::make_2d(out.data(), rows, i4_proj.out_features, aurex::DType::BF16);
            if (rows <= 4) {
                aurex::gemv_int4_bf16(ctx.aurex(), w_v, s_v, x_v, y_v, i4_proj.group_size, i4_proj.s4_ba);
            } else {
                if (!w4a8_scratch_) w4a8_scratch_ = std::make_unique<aila::muse::W4A8Scratch>();
                if (!aila::muse::try_w4a8_int4sym_gemm(
                        ctx, *w4a8_scratch_, in, i4_proj.packed, i4_proj.scales, out,
                        rows, i4_proj.out_features, i4_proj.in_features, i4_proj.group_size,
                        reuse_q_src, /*min_rows=*/16)) {
                    aurex::gemm_int4_bf16(ctx.aurex(), x_v, w_v, s_v, y_v, i4_proj.group_size, i4_proj.s4_ba);
                }
            }
            return;
        }
        nf4_proj.Forward(ctx, linear_scratch_, in, out, rows);
    };

    // 2. QKV and the attention output gate share the same normalized input.
    forward_proj(layer.qkv_proj, layer.int4_qkv_proj, buf_.normed, buf_.qkv);
    forward_proj(layer.attn_gate_proj, layer.int4_attn_gate_proj, buf_.normed, buf_.attn_gate,
                 /*reuse_q_src=*/true);
    if (prof) { ctx.synchronize(); pt1 = ProfClock::now(); s_vp.qkv_gate += prof_ms(pt0, pt1); pt0 = pt1; }

    if (decode) {
        bf16* qkv_ptr = buf_.qkv.data_as<bf16>();
        Tensor q_view = Tensor::view(ctx, qkv_ptr, {1, static_cast<int64_t>(q_dim_)});
        Tensor k_view = Tensor::view(ctx, qkv_ptr + q_dim_, {1, static_cast<int64_t>(kv_dim_)});
        Tensor v_view = Tensor::view(ctx, qkv_ptr + q_dim_ + kv_dim_,
                                     {1, static_cast<int64_t>(kv_dim_)});
        // Weightless QK-norm + RoPE (theta == 0 keeps the NoPE layers unrotated)
        // + KV cache write. The Q rotation is linear, so scaling Q afterwards by
        // qk_scale_factor matches the reference order; K is not scaled.
        if (ringLayer) {
            const int ringRows = kvLayer.rows;
            const int slot = start_pos % ringRows;
            ops::decode_prepare_qkv_partial_ring(
                ctx, q_view, k_view, v_view, *layer.q_norm_weight,
                *layer.k_norm_weight, k_cache, v_cache, start_pos, slot,
                nHeads, nKv, headDim, cfg_.rms_norm_eps, headDim,
                layer.ropeTheta);
            const int vis = std::min(start_pos + 1, window);
            const int firstPos = start_pos + 1 - vis;
            static const bool s_direct_ring =
                aila::env::read_flag("AILA_MUSE_DIRECT_RING_SDPA", true);
            if (s_direct_ring &&
                (headDim == 32 || headDim == 64 || headDim == 128 || headDim == 256)) {
                ops::attention_decode_ring_bf16(
                    ctx, q_view, k_cache, v_cache, buf_.attn_out, &buf_.attn_gate,
                    nHeads, nKv, headDim, firstPos, vis, ringRows);
            } else {
                ensure_ring_scratch(ctx, 2 * window);
                ring_gather_decode(ctx, buf_.k_ring, k_cache, firstPos, vis,
                                   2 * window, window, nKv, headDim, ringRows);
                ring_gather_decode(ctx, buf_.v_ring, v_cache, firstPos, vis,
                                   2 * window, window, nKv, headDim, ringRows);
                const ops::DecodeAttnWindow ringWindow{vis, 0, -1};
                ops::attention_decode(ctx, q_view, buf_.k_ring, buf_.v_ring,
                                      buf_.attn_out, buf_.scores_placeholder, nHeads,
                                      nKv, headDim, window + vis,
                                      /*exact_partials_buf=*/nullptr,
                                      /*gate_buf=*/&buf_.attn_gate, nullptr, 0, nullptr,
                                      0, nullptr, nullptr, &ringWindow);
            }
        } else if (kvLayer.int8_kv) {
            ops::head_rms_norm(ctx, q_view, *layer.q_norm_weight, cfg_.rms_norm_eps,
                               1, nHeads, headDim);
            ops::head_rms_norm(ctx, k_view, *layer.k_norm_weight, cfg_.rms_norm_eps,
                               1, nKv, headDim);
            ops::store_global_kv_int8_d128(
                ctx.queue(),
                k_view.data_as<bf16>(), v_view.data_as<bf16>(),
                k_cache.data_as<int8_t>(), v_cache.data_as<int8_t>(),
                kvLayer.k_scale.data_as<float>(), kvLayer.v_scale.data_as<float>(),
                1, start_pos, nKv, cacheCapacity);
            bool kvqsa_handled = false;
            if (kvqsa_) {
                const int gi = kvqsa_->GlobalIndex(layerIndex);
                if (gi >= 0) {
                    if (!session.kvqsa_state_) {
                        session.kvqsa_state_ = kvqsa_->CreateSessionState(ctx.queue(), session.capacity_);
                    }
                    if (kvqsa_->DecodeUpdateAndSelect(
                            ctx.queue(), *session.kvqsa_state_, gi,
                            start_pos, buf_.normed.data_as<bf16>())) {
                        kvqsa_handled = kvqsa_->SparseAttentionDecodeInt8D128(
                            ctx.queue(), *session.kvqsa_state_,
                            q_view.data_as<bf16>(),
                            k_cache.data_as<int8_t>(), v_cache.data_as<int8_t>(),
                            kvLayer.k_scale.data_as<float>(), kvLayer.v_scale.data_as<float>(),
                            buf_.attn_gate.data_as<bf16>(), buf_.attn_out.data_as<bf16>(),
                            start_pos, nHeads, nKv, cacheCapacity);
                    }
                }
            }
            if (!kvqsa_handled) {
                if (verify_attn_partials_rows_ < 1) {
                    const size_t bytes = ops::muse_attn_verify_partials_bytes(16, nHeads, headDim);
                    verify_attn_partials_ = Tensor::allocate(
                        ctx, {static_cast<int64_t>(bytes / sizeof(float))}, aila::DType::f32);
                    verify_attn_partials_rows_ = 16;
                }
                if (!ops::attention_decode_global_int8_d128(
                        ctx.queue(),
                        q_view.data_as<bf16>(),
                        k_cache.data_as<int8_t>(), v_cache.data_as<int8_t>(),
                        kvLayer.k_scale.data_as<float>(), kvLayer.v_scale.data_as<float>(),
                        buf_.attn_gate.data_as<bf16>(), buf_.attn_out.data_as<bf16>(),
                        verify_attn_partials_.data_as<float>(),
                        start_pos, nHeads, nKv, cacheCapacity)) {
                    throw std::runtime_error("attention_decode_global_int8_d128 failed");
                }
            }
        } else {
            ops::decode_prepare_qkv_partial(ctx, q_view, k_view, v_view,
                                            *layer.q_norm_weight, *layer.k_norm_weight,
                                            k_cache, v_cache, start_pos,
                                            nHeads, nKv, headDim, cfg_.rms_norm_eps,
                                            headDim, layer.ropeTheta, /*interleaved=*/false);
            const ops::DecodeAttnWindow windowSpec{layer.sliding ? cfg_.sliding_window : 0, 0, -1};
            // gate_buf applies sigmoid(gate) to every head before o_proj.
            ops::attention_decode(ctx, q_view, k_cache, v_cache, buf_.attn_out,
                                  buf_.scores_placeholder, nHeads, nKv, headDim,
                                  start_pos + 1, /*exact_partials_buf=*/nullptr,
                                  /*gate_buf=*/&buf_.attn_gate,
                                  nullptr, 0, nullptr, 0, nullptr, nullptr, &windowSpec);
        }
    } else {
        const int kv_len = start_pos + rows;
        static const bool s_fast_verify_attn =
            aila::env::read_flag("AILA_MUSE_FAST_VERIFY_ATTN", true);
        const bool can_fast_verify_attn =
            s_fast_verify_attn && rows >= 2 && rows <= 16 && headDim == 128 &&
            nHeads == 16 * nKv &&
            (reinterpret_cast<std::uintptr_t>(buf_.q.data()) & 15u) == 0 &&
            (reinterpret_cast<std::uintptr_t>(buf_.attn_out.data()) & 15u) == 0 &&
            (reinterpret_cast<std::uintptr_t>(buf_.attn_gate.data()) & 15u) == 0;
        static const bool s_fast_prefill_attn =
            aila::env::read_flag("AILA_MUSE_FAST_PREFILL_ATTN", true);
        const bool can_fast_prefill_attn =
            s_fast_prefill_attn && rows >= 17 && headDim == 128 &&
            nHeads == 16 * nKv &&
            (reinterpret_cast<std::uintptr_t>(buf_.q.data()) & 15u) == 0 &&
            (reinterpret_cast<std::uintptr_t>(buf_.attn_out.data()) & 15u) == 0 &&
            (reinterpret_cast<std::uintptr_t>(buf_.attn_gate.data()) & 15u) == 0;
        static const bool s_fused_prefill_prep =
            aila::env::read_flag("AILA_MUSE_FUSED_PREFILL_PREP", true);
        const bool can_direct_kv_write =
            s_fused_prefill_prep && !kvLayer.int8_kv && headDim == 128 &&
            ((!ringLayer && kv_len <= cacheCapacity) ||
             (ringLayer && ((can_fast_verify_attn && rows <= kvLayer.rows && (window <= 0 || rows <= window)) ||
                            (can_fast_prefill_attn && (window <= 0 || window + rows <= kvLayer.rows)))));
        bool kv_already_stored = false;
        if (can_direct_kv_write) {
            kv_already_stored = ops::prepare_qkv_d128_bf16(
                ctx.queue(),
                buf_.qkv.data_as<bf16>(), buf_.q.data_as<bf16>(),
                layer.q_norm_weight->data_as<bf16>(), layer.k_norm_weight->data_as<bf16>(),
                k_cache.data_as<bf16>(), v_cache.data_as<bf16>(),
                rows, start_pos, nHeads, nKv, cacheCapacity, ringLayer,
                cfg_.rms_norm_eps, layer.ropeTheta);
        }
        if (!kv_already_stored) {
            ops::split_qkv(ctx, buf_.qkv, buf_.q, buf_.k, buf_.v, rows, q_dim_, kv_dim_);
            ops::head_rms_norm(ctx, buf_.q, *layer.q_norm_weight, cfg_.rms_norm_eps,
                               rows, nHeads, headDim);
            ops::head_rms_norm(ctx, buf_.k, *layer.k_norm_weight, cfg_.rms_norm_eps,
                               rows, nKv, headDim);
            ops::apply_rope_partial(ctx, buf_.q, buf_.k, rows, start_pos, nHeads, nKv,
                                    headDim, headDim, layer.ropeTheta, /*interleaved=*/false);
        }
        if (prof) { ctx.synchronize(); pt1 = ProfClock::now(); s_vp.attn_prep += prof_ms(pt0, pt1); pt0 = pt1; }

        if (can_fast_verify_attn && verify_attn_partials_rows_ < rows) {
            const size_t bytes = ops::muse_attn_verify_partials_bytes(16, nHeads, headDim);
            verify_attn_partials_ = Tensor::allocate(
                ctx, {static_cast<int64_t>(bytes / sizeof(float))}, aila::DType::f32);
            verify_attn_partials_rows_ = 16;
        }
        if (ringLayer) {
            const int ringRows = kvLayer.rows;
            if (can_fast_verify_attn && rows <= ringRows && (window <= 0 || rows <= window)) {
                if (!kv_already_stored) {
                    ring_store_rows(ctx, buf_.k, k_cache, rows, start_pos, nKv, headDim,
                                    ringRows);
                    ring_store_rows(ctx, buf_.v, v_cache, rows, start_pos, nKv, headDim,
                                    ringRows);
                }
                ops::attention_verify_gqa16_bf16(
                    ctx.queue(),
                    buf_.q.data_as<bf16>(),
                    k_cache.data_as<bf16>(),
                    v_cache.data_as<bf16>(),
                    buf_.attn_gate.data_as<bf16>(),
                    buf_.attn_out.data_as<bf16>(),
                    verify_attn_partials_.data_as<float>(),
                    rows, start_pos, nHeads, nKv, headDim, ringRows,
                    window, /*is_ring=*/true);
            } else if (can_fast_prefill_attn && (window <= 0 || window + rows <= ringRows)) {
                // Direct ring-aware GQA-16 prefill attention: zero gather, zero
                // slice copy, zero 5.2 MB sliding mask tensor.
                if (!kv_already_stored) {
                    ring_store_rows(ctx, buf_.k, k_cache, rows, start_pos, nKv, headDim,
                                    ringRows);
                    ring_store_rows(ctx, buf_.v, v_cache, rows, start_pos, nKv, headDim,
                                    ringRows);
                }
                if (!ops::attention_prefill_ring_int8_xmx_d128(
                        ctx.queue(),
                        buf_.q.data_as<bf16>(),
                        k_cache.data_as<bf16>(),
                        v_cache.data_as<bf16>(),
                        buf_.attn_gate.data_as<bf16>(),
                        buf_.attn_out.data_as<bf16>(),
                        rows, start_pos, nHeads, nKv, ringRows, window)) {
                    ops::attention_prefill_gqa16_bf16(
                        ctx.queue(),
                        buf_.q.data_as<bf16>(),
                        k_cache.data_as<bf16>(),
                        v_cache.data_as<bf16>(),
                        buf_.attn_gate.data_as<bf16>(),
                        buf_.attn_out.data_as<bf16>(),
                        rows, start_pos, nHeads, nKv, headDim, ringRows,
                        window, /*is_ring=*/true);
                }
            } else if (kv_len <= window) {
                // No ring wrap yet (positions < window < ringRows): the first
                // rows of the ring are the linear prefix.
                ring_store_rows(ctx, buf_.k, k_cache, rows, start_pos, nKv, headDim,
                                ringRows);
                ring_store_rows(ctx, buf_.v, v_cache, rows, start_pos, nKv, headDim,
                                ringRows);
                ops::attention_prefill_cached(ctx, buf_.q, k_cache, v_cache,
                                              buf_.attn_out, buf_.scores_placeholder,
                                              rows, start_pos, nHeads, nKv, headDim,
                                              ringRows, &buf_.attn_gate);
            } else {
                // Sliding window over the ring: the visible KV slice is the
                // ring prefix [slice_start, start_pos) followed by this chunk's
                // K/V. Gather the prefix before the chunk write can overwrite
                // those ring slots.
                const int slice_start = std::max(0, start_pos - window + 1);
                const int prefix_len = start_pos - slice_start;
                const int slice_len = kv_len - slice_start;
                Tensor k_slice = Tensor::view(ctx, buf_.k_full.data(),
                                              {slice_len, static_cast<int64_t>(kv_dim_)});
                Tensor v_slice = Tensor::view(ctx, buf_.v_full.data(),
                                              {slice_len, static_cast<int64_t>(kv_dim_)});
                Tensor mask_view = Tensor::view(ctx, buf_.mask.data(),
                                                {rows, static_cast<int64_t>(slice_len)},
                                                aila::DType::f32);
                if (prefix_len > 0) {
                    ring_gather_prefix(ctx, k_slice, k_cache, slice_start, prefix_len,
                                       nKv, headDim, ringRows);
                    ring_gather_prefix(ctx, v_slice, v_cache, slice_start, prefix_len,
                                       nKv, headDim, ringRows);
                }
                ring_store_rows(ctx, buf_.k, k_cache, rows, start_pos, nKv, headDim,
                                ringRows);
                ring_store_rows(ctx, buf_.v, v_cache, rows, start_pos, nKv, headDim,
                                ringRows);
                copy_rows_into_slice(ctx, buf_.k, k_slice, prefix_len, rows, kv_dim_);
                copy_rows_into_slice(ctx, buf_.v, v_slice, prefix_len, rows, kv_dim_);
                fill_sliding_mask(ctx, mask_view, rows, slice_len, start_pos,
                                  slice_start, window);
                const float attnScale = 1.0f / std::sqrt(static_cast<float>(headDim));
                ops::attention_prefill_masked(ctx, buf_.q, k_slice, v_slice, mask_view,
                                              buf_.attn_out, buf_.scores_placeholder,
                                              rows, slice_len, nHeads, nKv, headDim,
                                              attnScale, &buf_.attn_gate);
            }
        } else if (kvLayer.int8_kv) {
            if (kvqsa_) {
                const int gi = kvqsa_->GlobalIndex(layerIndex);
                if (gi >= 0) {
                    if (!session.kvqsa_state_) {
                        session.kvqsa_state_ = kvqsa_->CreateSessionState(ctx.queue(), session.capacity_);
                    }
                    kvqsa_->PrefillKeys(ctx.queue(), *session.kvqsa_state_, gi,
                                        start_pos, rows, buf_.normed.data_as<bf16>());
                }
            }
            ops::store_global_kv_int8_d128(
                ctx.queue(),
                buf_.k.data_as<bf16>(), buf_.v.data_as<bf16>(),
                k_cache.data_as<int8_t>(), v_cache.data_as<int8_t>(),
                kvLayer.k_scale.data_as<float>(), kvLayer.v_scale.data_as<float>(),
                rows, start_pos, nKv, cacheCapacity);
            if (rows <= 16) {
                if (verify_attn_partials_rows_ < rows) {
                    const size_t bytes = ops::muse_attn_verify_partials_bytes(16, nHeads, headDim);
                    verify_attn_partials_ = Tensor::allocate(
                        ctx, {static_cast<int64_t>(bytes / sizeof(float))}, aila::DType::f32);
                    verify_attn_partials_rows_ = 16;
                }
                if (!ops::attention_verify_global_int8_d128(
                        ctx.queue(),
                        buf_.q.data_as<bf16>(),
                        k_cache.data_as<int8_t>(), v_cache.data_as<int8_t>(),
                        kvLayer.k_scale.data_as<float>(), kvLayer.v_scale.data_as<float>(),
                        buf_.attn_gate.data_as<bf16>(), buf_.attn_out.data_as<bf16>(),
                        verify_attn_partials_.data_as<float>(),
                        rows, start_pos, nHeads, nKv, cacheCapacity)) {
                    throw std::runtime_error("attention_verify_global_int8_d128 failed");
                }
            } else {
                static const bool s_kvqsa_prefill = aila::env::read_flag("AILA_MUSE_KVQSA_PREFILL", false);
                static const int s_kvqsa_prefill_min_pos =
                    aila::env::read_int_raw("AILA_MUSE_KVQSA_PREFILL_MIN_POS", 16384);
                const int gi_pf = kvqsa_ ? kvqsa_->GlobalIndex(layerIndex) : -1;
                const bool did_sparse_prefill =
                    s_kvqsa_prefill && gi_pf >= 0 && session.kvqsa_state_ &&
                    start_pos >= s_kvqsa_prefill_min_pos &&
                    kvqsa_->PrefillSparseAttentionInt8D128(
                        ctx.queue(), *session.kvqsa_state_, gi_pf,
                        buf_.normed.data_as<bf16>(), buf_.q.data_as<bf16>(),
                        k_cache.data_as<int8_t>(), v_cache.data_as<int8_t>(),
                        kvLayer.k_scale.data_as<float>(), kvLayer.v_scale.data_as<float>(),
                        buf_.attn_gate.data_as<bf16>(), buf_.attn_out.data_as<bf16>(),
                        rows, start_pos, nHeads, nKv, cacheCapacity, kvLayer.on_host);
                if (!did_sparse_prefill) {
                    const int8_t* prefill_k = k_cache.data_as<int8_t>();
                    const int8_t* prefill_v = v_cache.data_as<int8_t>();
                    const float* prefill_ks = kvLayer.k_scale.data_as<float>();
                    const float* prefill_vs = kvLayer.v_scale.data_as<float>();
                    int prefill_rows = cacheCapacity;
                    if (kvLayer.on_host) {
                        const int end_pos = start_pos + rows;
                        if (host_kv_stage_rows_ < end_pos) {
                            ctx.queue().wait();
                            const int grow = std::min(cacheCapacity, ((end_pos + 65535) / 65536) * 65536);
                            host_kv_stage_k_ = Tensor::allocate(ctx, {nKv, grow, headDim}, aila::DType::s8);
                            host_kv_stage_v_ = Tensor::allocate(ctx, {nKv, grow, headDim}, aila::DType::s8);
                            host_kv_stage_ks_ = Tensor::allocate(ctx, {nKv, grow}, aila::DType::f32);
                            host_kv_stage_vs_ = Tensor::allocate(ctx, {nKv, grow}, aila::DType::f32);
                            host_kv_stage_rows_ = grow;
                            AILA_LOG_INFO("[MuseGlimmer] C12-2c host KV prefill stage resized: rows=%d (%.2f MiB VRAM)",
                                          grow,
                                          static_cast<double>(host_kv_stage_k_.size_bytes() + host_kv_stage_v_.size_bytes() +
                                                              host_kv_stage_ks_.size_bytes() + host_kv_stage_vs_.size_bytes()) /
                                              (1024.0 * 1024.0));
                        }
                        auto& q = ctx.queue();
                        const size_t kv_bytes = static_cast<size_t>(end_pos) * static_cast<size_t>(headDim);
                        const size_t sc_bytes = static_cast<size_t>(end_pos) * sizeof(float);
                        for (int h = 0; h < nKv; ++h) {
                            const size_t src_off = static_cast<size_t>(h) * static_cast<size_t>(cacheCapacity);
                            const size_t dst_off = static_cast<size_t>(h) * static_cast<size_t>(host_kv_stage_rows_);
                            q.memcpy(host_kv_stage_k_.data_as<int8_t>() + dst_off * headDim,
                                     prefill_k + src_off * headDim, kv_bytes);
                            q.memcpy(host_kv_stage_v_.data_as<int8_t>() + dst_off * headDim,
                                     prefill_v + src_off * headDim, kv_bytes);
                            q.memcpy(host_kv_stage_ks_.data_as<float>() + dst_off,
                                     prefill_ks + src_off, sc_bytes);
                            q.memcpy(host_kv_stage_vs_.data_as<float>() + dst_off,
                                     prefill_vs + src_off, sc_bytes);
                        }
                        prefill_k = host_kv_stage_k_.data_as<int8_t>();
                        prefill_v = host_kv_stage_v_.data_as<int8_t>();
                        prefill_ks = host_kv_stage_ks_.data_as<float>();
                        prefill_vs = host_kv_stage_vs_.data_as<float>();
                        prefill_rows = host_kv_stage_rows_;
                    }
                    if (!ops::attention_prefill_global_int8_xmx_d128(
                            ctx.queue(),
                            buf_.q.data_as<bf16>(),
                            prefill_k, prefill_v, prefill_ks, prefill_vs,
                            buf_.attn_gate.data_as<bf16>(), buf_.attn_out.data_as<bf16>(),
                            rows, start_pos, nHeads, nKv, prefill_rows)) {
                        throw std::runtime_error("attention_prefill_global_int8_xmx_d128 failed");
                    }
                }
            }
        } else {
            if (!kv_already_stored) {
                ops::copy_to_cache(ctx, buf_.k, k_cache, rows, start_pos, nKv, headDim, cacheCapacity);
                ops::copy_to_cache(ctx, buf_.v, v_cache, rows, start_pos, nKv, headDim, cacheCapacity);
            }

            if (can_fast_verify_attn && kv_len <= cacheCapacity) {
                ops::attention_verify_gqa16_bf16(
                    ctx.queue(),
                    buf_.q.data_as<bf16>(),
                    k_cache.data_as<bf16>(),
                    v_cache.data_as<bf16>(),
                    buf_.attn_gate.data_as<bf16>(),
                    buf_.attn_out.data_as<bf16>(),
                    verify_attn_partials_.data_as<float>(),
                    rows, start_pos, nHeads, nKv, headDim, cacheCapacity,
                    layer.sliding ? cfg_.sliding_window : 0, /*is_ring=*/false);
            } else if (can_fast_prefill_attn && kv_len <= cacheCapacity) {
                ops::attention_prefill_gqa16_bf16(
                    ctx.queue(),
                    buf_.q.data_as<bf16>(),
                    k_cache.data_as<bf16>(),
                    v_cache.data_as<bf16>(),
                    buf_.attn_gate.data_as<bf16>(),
                    buf_.attn_out.data_as<bf16>(),
                    rows, start_pos, nHeads, nKv, headDim, cacheCapacity,
                    layer.sliding ? cfg_.sliding_window : 0, /*is_ring=*/false);
            } else if (!layer.sliding || kv_len <= cfg_.sliding_window) {
                // Pure causal attention over the cache we just wrote.
                ops::attention_prefill_cached(ctx, buf_.q, k_cache, v_cache, buf_.attn_out,
                                              buf_.scores_placeholder, rows, start_pos,
                                              nHeads, nKv, headDim, cacheCapacity,
                                              &buf_.attn_gate);
            } else {
                // Sliding window: only the tail slice [q - window + 1, q] is visible,
                // so the mask and the gathered KV span at most window + rows keys.
                const int slice_start = std::max(0, start_pos - cfg_.sliding_window + 1);
                const int slice_len = kv_len - slice_start;
                Tensor k_slice = Tensor::view(ctx, buf_.k_full.data(),
                                              {slice_len, static_cast<int64_t>(kv_dim_)});
                Tensor v_slice = Tensor::view(ctx, buf_.v_full.data(),
                                              {slice_len, static_cast<int64_t>(kv_dim_)});
                Tensor mask_view = Tensor::view(ctx, buf_.mask.data(),
                                                {rows, static_cast<int64_t>(slice_len)},
                                                aila::DType::f32);
                gather_kv_from_cache(ctx, k_slice, k_cache, slice_start, slice_len,
                                     nKv, headDim, cacheCapacity);
                gather_kv_from_cache(ctx, v_slice, v_cache, slice_start, slice_len,
                                     nKv, headDim, cacheCapacity);
                fill_sliding_mask(ctx, mask_view, rows, slice_len, start_pos,
                                  slice_start, cfg_.sliding_window);
                const float attnScale = 1.0f / std::sqrt(static_cast<float>(headDim));
                ops::attention_prefill_masked(ctx, buf_.q, k_slice, v_slice, mask_view,
                                              buf_.attn_out, buf_.scores_placeholder,
                                              rows, slice_len, nHeads, nKv, headDim,
                                              attnScale, &buf_.attn_gate);
            }
        }
    }

    // 3. o_proj + centered post-attention norm (eps = post_norm_eps) applied to
    //    the sublayer output before the residual add.
    if (prof) { ctx.synchronize(); pt1 = ProfClock::now(); s_vp.attn_sdpa += prof_ms(pt0, pt1); pt0 = pt1; }
    forward_proj(layer.o_proj, layer.int4_o_proj, buf_.attn_out, buf_.proj_out);
    if (prof) { ctx.synchronize(); pt1 = ProfClock::now(); s_vp.o_proj += prof_ms(pt0, pt1); pt0 = pt1; }
    bool swiglu_q_ready = false;
    if (use_fused_norm && layer.int4_gate_up_proj.valid()) {
        const auto& gu = layer.int4_gate_up_proj;
        const int sw_min = aila::muse::w4a8_int4sym_swiglu_min_rows(81);
        const bool gu_w4a8_ok =
            aila::muse::w4a8_int4sym_prefill_enabled() &&
            rows > 4 && rows >= sw_min && gu.group_size == 64 && gu.in_features == H && (H % 64) == 0 &&
            (gu.scales.dtype() == aila::DType::bf16 || gu.scales.dtype() == aila::DType::f32);
        if (gu_w4a8_ok) {
            if (!w4a8_scratch_) w4a8_scratch_ = std::make_unique<aila::muse::W4A8Scratch>();
            int8_t* s8_ptr = nullptr;
            float* sc_ptr = nullptr;
            if (aila::muse::prepare_w4a8_quant_buffers(ctx, *w4a8_scratch_, rows, H, s8_ptr, sc_ptr) &&
                ops::post_norm_residual_and_rmsnorm_quant_s8_rows_bf16(
                    ctx.queue(),
                    hidden_state.data_as<bf16>(), buf_.proj_out.data_as<bf16>(),
                    layer.post_attn_ln_weight->data_as<bf16>(),
                    layer.pre_ff_ln_weight->data_as<bf16>(),
                    /*norm_out=*/nullptr, s8_ptr, sc_ptr,
                    rows, H, cfg_.post_norm_eps, cfg_.rms_norm_eps)) {
                aila::muse::mark_w4a8_quantized(*w4a8_scratch_, buf_.normed.data(), rows, H);
                swiglu_q_ready = true;
            }
        }
    }
    if (!swiglu_q_ready &&
        (!use_fused_norm ||
         !ops::post_norm_residual_and_rmsnorm_rows_bf16(
             ctx.queue(),
             hidden_state.data_as<bf16>(), buf_.proj_out.data_as<bf16>(),
             layer.post_attn_ln_weight->data_as<bf16>(),
             layer.pre_ff_ln_weight->data_as<bf16>(),
             buf_.normed.data_as<bf16>(),
             rows, H, cfg_.post_norm_eps, cfg_.rms_norm_eps))) {
        ops::post_norm_residual(ctx, hidden_state, buf_.proj_out, *layer.post_attn_ln_weight,
                                cfg_.post_norm_eps, buf_.norm_scratch, rows, H);

        // 4. Centered pre-FFN norm (eps = rms_norm_eps).
        ops::rms_norm(ctx, hidden_state, *layer.pre_ff_ln_weight, cfg_.rms_norm_eps,
                      buf_.normed, rows, H);
    }
    if (prof) { ctx.synchronize(); pt1 = ProfClock::now(); s_vp.norm += prof_ms(pt0, pt1); pt0 = pt1; }

    // 5. SwiGLU MLP: down(silu(gate(x)) * up(x)).
    bool swiglu_done = false;
    if (layer.int4_gate_up_proj.valid() && rows <= 4 &&
        layer.int4_gate_up_proj.group_size == 64 &&
        (layer.int4_gate_up_proj.in_features % 256) == 0) {
        const auto& gu = layer.int4_gate_up_proj;
        const auto w_v = aurex::TensorView::make_2d(
            const_cast<void*>(gu.packed.data()), gu.out_features, gu.in_features / 2, aurex::DType::U8);
        const auto s_v = aurex::TensorView::make_2d(
            const_cast<void*>(gu.scales.data()), gu.out_features, gu.in_features / gu.group_size,
            gu.scales.dtype() == aila::DType::bf16 ? aurex::DType::BF16 : aurex::DType::F32);
        const auto x_v = (rows == 1)
            ? aurex::TensorView::make_1d(buf_.normed.data(), gu.in_features, aurex::DType::BF16)
            : aurex::TensorView::make_2d(buf_.normed.data(), rows, gu.in_features, aurex::DType::BF16);
        const auto y_v = (rows == 1)
            ? aurex::TensorView::make_1d(buf_.gate.data(), FF, aurex::DType::BF16)
            : aurex::TensorView::make_2d(buf_.gate.data(), rows, FF, aurex::DType::BF16);
        aurex::gemv_int4_gate_up_swiglu_bf16(ctx.aurex(), w_v, s_v, x_v, y_v, gu.group_size, gu.s4_ba);
        swiglu_done = true;
    } else if (layer.int4_gate_up_proj.valid()) {
        const auto& gu = layer.int4_gate_up_proj;
        if (!w4a8_scratch_) w4a8_scratch_ = std::make_unique<aila::muse::W4A8Scratch>();
        if (aila::muse::try_w4a8_int4sym_gate_up_swiglu(
                ctx, *w4a8_scratch_, buf_.normed, gu.packed, gu.scales, buf_.gate,
                rows, FF, gu.in_features, gu.group_size,
                /*reuse_quantized_src=*/swiglu_q_ready, /*min_rows=*/81)) {
            swiglu_done = true;
        } else if (rows <= kMaxPrefillRowsPerChunk &&
                   gu.group_size == 64 &&
                   (gu.out_features % 256) == 0 &&
                   (gu.in_features % 64) == 0 &&
                   (reinterpret_cast<std::uintptr_t>(buf_.normed.data()) & 63u) == 0 &&
                   (reinterpret_cast<std::uintptr_t>(gu.packed.data()) & 31u) == 0 &&
                   (reinterpret_cast<std::uintptr_t>(buf_.gate.data()) & 31u) == 0) {
            const auto w_v = aurex::TensorView::make_2d(
                const_cast<void*>(gu.packed.data()), gu.out_features, gu.in_features / 2, aurex::DType::U8);
            const auto s_v = aurex::TensorView::make_2d(
                const_cast<void*>(gu.scales.data()), gu.out_features, gu.in_features / gu.group_size,
                gu.scales.dtype() == aila::DType::bf16 ? aurex::DType::BF16 : aurex::DType::F32);
            const auto x_v = aurex::TensorView::make_2d(
                buf_.normed.data(), rows, gu.in_features, aurex::DType::BF16);
            const auto y_v = aurex::TensorView::make_2d(
                buf_.gate.data(), rows, FF, aurex::DType::BF16);
            aurex::gemm_int4_gate_up_swiglu_bf16(ctx.aurex(), x_v, w_v, s_v, y_v, gu.group_size, gu.s4_ba);
            swiglu_done = true;
        }
    } else {
        swiglu_done = layer.gate_up_proj.TryForwardSwiGLU(ctx, buf_.normed, buf_.gate, FF, rows);
    }
    if (!swiglu_done) {
        forward_proj(layer.gate_up_proj, layer.int4_gate_up_proj, buf_.normed, buf_.gate_up);
        if (rows == 1) {
            ops::fused_gate_up_swiglu(ctx, buf_.gate_up, buf_.gate, FF);
        } else {
            ops::split_gate_up(ctx, buf_.gate_up, buf_.gate, buf_.up, rows, FF);
            ops::swiglu(ctx, buf_.gate, buf_.up, buf_.gate, rows * FF);
        }
    }
    if (prof) { ctx.synchronize(); pt1 = ProfClock::now(); s_vp.mlp_gu += prof_ms(pt0, pt1); pt0 = pt1; }
    forward_proj(layer.down_proj, layer.int4_down_proj, buf_.gate, buf_.proj_out);
    if (prof) { ctx.synchronize(); pt1 = ProfClock::now(); s_vp.mlp_down += prof_ms(pt0, pt1); pt0 = pt1; }

    // 6. Centered post-FFN norm (eps = post_norm_eps) before the residual add,
    //    optionally fused with the next layer's input RMSNorm (C6-4a).
    const bool fused_post_ff =
        use_fused_norm &&
        (next_input_ln_weight
             ? ops::post_norm_residual_and_rmsnorm_rows_bf16(
                   ctx.queue(),
                   hidden_state.data_as<bf16>(), buf_.proj_out.data_as<bf16>(),
                   layer.post_ff_ln_weight->data_as<bf16>(),
                   next_input_ln_weight->data_as<bf16>(),
                   buf_.normed.data_as<bf16>(),
                   rows, H, cfg_.post_norm_eps, cfg_.rms_norm_eps)
             : ops::post_norm_residual_rows_bf16(
                   ctx.queue(),
                   hidden_state.data_as<bf16>(), buf_.proj_out.data_as<bf16>(),
                   layer.post_ff_ln_weight->data_as<bf16>(),
                   rows, H, cfg_.post_norm_eps));
    if (!fused_post_ff) {
        ops::post_norm_residual(ctx, hidden_state, buf_.proj_out, *layer.post_ff_ln_weight,
                                cfg_.post_norm_eps, buf_.norm_scratch, rows, H);
    }
    if (prof) {
        ctx.synchronize();
        pt1 = ProfClock::now();
        s_vp.norm += prof_ms(pt0, pt1);
        s_vp.layers += 1;
        s_vp.last_pos = start_pos;
        s_vp.last_rows = rows;
        if (layerIndex + 1 == stage_layer_end()) {
            AILA_LOG_INFO("[VerifyProf] stage=[%d,%d) pos=%d rows=%d layers=%d: "
                          "norm=%.2f qkv_gate=%.2f attn_prep=%.2f attn_sdpa=%.2f "
                          "o_proj=%.2f mlp_gu=%.2f mlp_down=%.2f sum=%.2f ms",
                          stage_layer_begin(), stage_layer_end(), s_vp.last_pos, s_vp.last_rows, s_vp.layers,
                          s_vp.norm, s_vp.qkv_gate, s_vp.attn_prep, s_vp.attn_sdpa,
                          s_vp.o_proj, s_vp.mlp_gu, s_vp.mlp_down,
                          s_vp.norm + s_vp.qkv_gate + s_vp.attn_prep + s_vp.attn_sdpa +
                              s_vp.o_proj + s_vp.mlp_gu + s_vp.mlp_down);
            s_vp = {};
        }
    }
}

void MuseGlimmerBnb4Backend::apply_logits_epilogue(Context& ctx, int rows) {
    apply_logits_epilogue_tensors(ctx, buf_.logits, buf_.logits_f32, rows);
}

void MuseGlimmerBnb4Backend::apply_logits_epilogue_tensors(Context& ctx, Tensor& logits_bf16_t,
                                                           Tensor& logits_f32_t, int rows) {
    (void)logits_f32_t;
    const int64_t n = static_cast<int64_t>(rows) * cfg_.vocab_size;
    // Fused fp32 epilogue: bf16 -> f32 * output_multiplier -> optional softcap -> bf16.
    ops::logits_scale_softcap_bf16_inplace(
        ctx, logits_bf16_t, cfg_.output_multiplier, cfg_.final_logit_softcapping, n);
}

void MuseGlimmerBnb4Backend::ensure_verify_logits(Context& ctx, int rows) {
    if (rows <= verify_logits_rows_) return;
    // Growth replaces USM allocations, so drain any in-flight forward first.
    if (verify_logits_bf16_.valid()) ctx.synchronize();
    const int cap = std::max(rows, 16);
    verify_logits_bf16_ = Tensor::allocate(
        ctx, {cap, static_cast<int64_t>(cfg_.vocab_size)}, aila::DType::bf16);
    verify_logits_f32_ = Tensor::allocate(
        ctx, {cap, static_cast<int64_t>(cfg_.vocab_size)}, aila::DType::f32);
    verify_logits_rows_ = cap;
}

MuseGlimmerBnb4Backend::Session& MuseGlimmerBnb4Backend::DefaultSession(Context& ctx) {
    if (!defaultSession_) {
        defaultSession_ = CreateSessionInternal(ctx, /*markExplicit=*/false);
        if (!pending_default_override_positions_.empty()) {
            SetEmbeddingOverrides(*defaultSession_, pending_default_override_positions_,
                                  pending_default_override_values_, pending_default_override_hidden_size_);
            pending_default_override_positions_.clear();
            pending_default_override_values_.clear();
            pending_default_override_hidden_size_ = 0;
        }
    }
    return *defaultSession_;
}

void MuseGlimmerBnb4Backend::run_embed_lookup(Context& ctx, const int* token_ids_device,
                                              int count, Tensor& dst,
                                              const int* host_token_ids) {
    if (!embed_host_.valid()) {
        if (!embed_weight_) {
            throw std::logic_error("MuseGlimmerBnb4Backend: embedding is not resident");
        }
        ops::embedding_lookup(ctx, *embed_weight_, token_ids_device, count, dst, hidden_size_);
        return;
    }
    const size_t row_bytes = static_cast<size_t>(hidden_size_) * sizeof(bf16);
    const int64_t vocab_rows = embed_host_.shape[0];
    bf16* dst_base = dst.data_as<bf16>();
    for (int off = 0; off < count; off += embed_host_cap_) {
        const int chunk = std::min(embed_host_cap_, count - off);
        const int* ids_ptr = nullptr;
        if (host_token_ids != nullptr) {
            // Host IDs already available: skip blocking D2H readback! Drain only the prior
            // async H2D from embed_host_rows_ before overwriting the pinned staging buffer.
            if (embed_h2d_event_.get_info<sycl::info::event::command_execution_status>() !=
                sycl::info::event_command_status::complete) {
                embed_h2d_event_.wait_and_throw();
            }
            ids_ptr = host_token_ids + off;
        } else {
            // Blocking readback also drains any previous async h2d from embed_host_rows_.
            ctx.memcpy_d2h(embed_host_ids_, token_ids_device + off,
                           static_cast<size_t>(chunk) * sizeof(int));
            ids_ptr = embed_host_ids_;
        }
        for (int t = 0; t < chunk; ++t) {
            const int id = ids_ptr[t];
            if (id < 0 || id >= vocab_rows) {
                throw std::runtime_error("MuseGlimmerBnb4Backend: token id " +
                                         std::to_string(id) + " outside embedding table");
            }
            std::memcpy(embed_host_rows_ + static_cast<size_t>(t) * row_bytes,
                        embed_host_.ptr + static_cast<size_t>(id) * row_bytes,
                        row_bytes);
        }
        embed_h2d_event_ = ctx.memcpy_h2d_async(
            dst_base + static_cast<size_t>(off) * static_cast<size_t>(hidden_size_),
            embed_host_rows_, static_cast<size_t>(chunk) * row_bytes);
    }
}

void MuseGlimmerBnb4Backend::run_lm_head(Context& ctx, Tensor& input, Tensor& output, int rows) {
    if (lm_head_nf4_enabled_) {
        const auto w_v = aurex::TensorView::make_2d(
            lm_head_nf4_weight_.data(), cfg_.vocab_size, hidden_size_ / 2, aurex::DType::U8);
        const auto s_v = aurex::TensorView::make_2d(
            lm_head_nf4_absmax_.data(), cfg_.vocab_size, hidden_size_ / 64,
            lm_head_nf4_absmax_.dtype() == aila::DType::bf16 ? aurex::DType::BF16 : aurex::DType::F32);
        if (lm_head_int4sym_enabled_) {
            if (rows >= 16) {
                if (!w4a8_scratch_) w4a8_scratch_ = std::make_unique<aila::muse::W4A8Scratch>();
                if (aila::muse::try_w4a8_int4sym_gemm(
                        ctx, *w4a8_scratch_, input, lm_head_nf4_weight_, lm_head_nf4_absmax_, output,
                        rows, cfg_.vocab_size, hidden_size_, 64,
                        /*reuse_quantized_src=*/false, /*min_rows=*/16)) {
                    return;
                }
            }
            const auto x_v = (rows == 1)
                ? aurex::TensorView::make_1d(input.data(), hidden_size_, aurex::DType::BF16)
                : aurex::TensorView::make_2d(input.data(), rows, hidden_size_, aurex::DType::BF16);
            const auto y_v = (rows == 1)
                ? aurex::TensorView::make_1d(output.data(), cfg_.vocab_size, aurex::DType::BF16)
                : aurex::TensorView::make_2d(output.data(), rows, cfg_.vocab_size, aurex::DType::BF16);
            if (rows == 1) {
                aurex::gemv_int4_bf16(ctx.aurex(), w_v, s_v, x_v, y_v, 64, lm_head_int4sym_s4_ba_);
            } else {
                aurex::gemm_int4_bf16(ctx.aurex(), x_v, w_v, s_v, y_v, 64, lm_head_int4sym_s4_ba_);
            }
            return;
        }
        if (rows <= 4) {
            const auto x_v = (rows == 1)
                ? aurex::TensorView::make_1d(input.data(), hidden_size_, aurex::DType::BF16)
                : aurex::TensorView::make_2d(input.data(), rows, hidden_size_, aurex::DType::BF16);
            const auto y_v = (rows == 1)
                ? aurex::TensorView::make_1d(output.data(), cfg_.vocab_size, aurex::DType::BF16)
                : aurex::TensorView::make_2d(output.data(), rows, cfg_.vocab_size, aurex::DType::BF16);
            aurex::gemv_nf4_bf16(ctx.aurex(), w_v, s_v, x_v, y_v, 64, nullptr);
        } else {
            const bool gemm_ok =
                ((hidden_size_ & 63) == 0) &&
                ((reinterpret_cast<std::uintptr_t>(input.data()) & 63u) == 0) &&
                ((reinterpret_cast<std::uintptr_t>(lm_head_nf4_weight_.data()) & 31u) == 0) &&
                ((reinterpret_cast<std::uintptr_t>(output.data()) & 31u) == 0);
            if (gemm_ok) {
                const auto x_v = aurex::TensorView::make_2d(
                    input.data(), rows, hidden_size_, aurex::DType::BF16);
                const auto y_v = aurex::TensorView::make_2d(
                    output.data(), rows, cfg_.vocab_size, aurex::DType::BF16);
                aurex::gemm_nf4_bf16(ctx.aurex(), x_v, w_v, s_v, y_v, 64, nullptr);
            } else {
                for (int off = 0; off < rows; off += 4) {
                    const int chunk = std::min(4, rows - off);
                    const auto xc = (chunk == 1)
                        ? aurex::TensorView::make_1d(
                              input.data_as<bf16>() + static_cast<size_t>(off) * hidden_size_,
                              hidden_size_, aurex::DType::BF16)
                        : aurex::TensorView::make_2d(
                              input.data_as<bf16>() + static_cast<size_t>(off) * hidden_size_,
                              chunk, hidden_size_, aurex::DType::BF16);
                    const auto yc = (chunk == 1)
                        ? aurex::TensorView::make_1d(
                              output.data_as<bf16>() + static_cast<size_t>(off) * cfg_.vocab_size,
                              cfg_.vocab_size, aurex::DType::BF16)
                        : aurex::TensorView::make_2d(
                              output.data_as<bf16>() + static_cast<size_t>(off) * cfg_.vocab_size,
                              chunk, cfg_.vocab_size, aurex::DType::BF16);
                    aurex::gemv_nf4_bf16(ctx.aurex(), w_v, s_v, xc, yc, 64, nullptr);
                }
            }
        }
        return;
    }
    if (lm_head_q8_enabled_) {
        const auto w_v = aurex::TensorView::make_2d(
            lm_head_q8_weight_.data(), cfg_.vocab_size, hidden_size_, aurex::DType::I8);
        const auto s_v = aurex::TensorView::make_2d(
            lm_head_q8_scale_.data(), cfg_.vocab_size, hidden_size_ / 64,
            lm_head_q8_scale_.dtype() == aila::DType::bf16 ? aurex::DType::BF16 : aurex::DType::F32);
        const bool wide_aligned = ((hidden_size_ & 255) == 0) && (cfg_.vocab_size >= 512) &&
            ((reinterpret_cast<std::uintptr_t>(lm_head_q8_weight_.data()) & 63u) == 0) &&
            ((reinterpret_cast<std::uintptr_t>(input.data()) & 63u) == 0);
        if (rows <= 4 || (wide_aligned && (rows == 8 || rows == 15 || rows == 16))) {
            const auto x_v = aurex::TensorView::make_2d(
                input.data(), rows, hidden_size_, aurex::DType::BF16);
            const auto y_v = aurex::TensorView::make_2d(
                output.data(), rows, cfg_.vocab_size, aurex::DType::BF16);
            aurex::gemv_w8a16_bf16(ctx.aurex(), w_v, s_v, x_v, y_v, 64);
        } else if (rows <= 16) {
            int off = 0;
            if (wide_aligned && rows > 8) {
                const auto xc = aurex::TensorView::make_2d(
                    input.data_as<bf16>(), 8, hidden_size_, aurex::DType::BF16);
                const auto yc = aurex::TensorView::make_2d(
                    output.data_as<bf16>(), 8, cfg_.vocab_size, aurex::DType::BF16);
                aurex::gemv_w8a16_bf16(ctx.aurex(), w_v, s_v, xc, yc, 64);
                off = 8;
            }
            for (; off < rows; off += 4) {
                const int chunk = std::min(4, rows - off);
                const auto xc = aurex::TensorView::make_2d(
                    input.data_as<bf16>() + static_cast<size_t>(off) * hidden_size_,
                    chunk, hidden_size_, aurex::DType::BF16);
                const auto yc = aurex::TensorView::make_2d(
                    output.data_as<bf16>() + static_cast<size_t>(off) * cfg_.vocab_size,
                    chunk, cfg_.vocab_size, aurex::DType::BF16);
                aurex::gemv_w8a16_bf16(ctx.aurex(), w_v, s_v, xc, yc, 64);
            }
        } else {
            const auto x_v = aurex::TensorView::make_2d(
                input.data(), rows, hidden_size_, aurex::DType::BF16);
            const auto y_v = aurex::TensorView::make_2d(
                output.data(), rows, cfg_.vocab_size, aurex::DType::BF16);
            aurex::gemm_w8a16_bf16(ctx.aurex(), x_v, w_v, s_v, y_v, 64);
        }
        return;
    }
    if (rows <= 4) {
        lm_head_.ForwardDecodeRows(ctx, input, output, rows);
    } else {
        lm_head_.forward(ctx, input, output, rows);
    }
}

void MuseGlimmerBnb4Backend::EmbedTokens(Context& ctx, const int* token_ids_device,
                                         int count, Tensor& dst) {
    if (&ctx != context_) {
        throw std::invalid_argument(
            "MuseGlimmerBnb4Backend::EmbedTokens: context does not match the loaded model");
    }
    if (!embed_weight_ && !embed_host_.valid()) {
        throw std::logic_error("MuseGlimmerBnb4Backend::EmbedTokens: embedding is not resident");
    }
    if (count <= 0 || !token_ids_device) {
        throw std::invalid_argument(
            "MuseGlimmerBnb4Backend::EmbedTokens: token IDs must be non-null and count positive");
    }
    if (!dst.valid() || dst.shape(0) < static_cast<int64_t>(count) ||
        dst.shape(1) != static_cast<int64_t>(hidden_size_)) {
        throw std::invalid_argument(
            "MuseGlimmerBnb4Backend::EmbedTokens: dst must be [>=count, hidden] bf16");
    }
    // Raw embed_tokens rows: no post-embedding RMSNorm (the DFlash 2 draft
    // conditions on the untransformed target embeddings, like Qwen3.5).
    run_embed_lookup(ctx, token_ids_device, count, dst);
}

void MuseGlimmerBnb4Backend::ForwardLmHead(Context& ctx, Tensor& input, Tensor& output,
                                           int rows) {
    if (&ctx != context_) {
        throw std::invalid_argument(
            "MuseGlimmerBnb4Backend::ForwardLmHead: context does not match the loaded model");
    }
    if (rows <= 0 || !input.valid() || !output.valid()) {
        throw std::invalid_argument(
            "MuseGlimmerBnb4Backend::ForwardLmHead: rows must be positive and tensors valid");
    }
    // Raw BF16 lm_head logits without the target epilogue: the draft selector
    // applies the draft config's own output_multiplier / final_logit_softcapping.
    run_lm_head(ctx, input, output, rows);
}

Tensor& MuseGlimmerBnb4Backend::ForwardLegacyLogits(Context& ctx, Session& session,
                                                    const int* token_ids_device, int count,
                                                    const int* host_token_ids) {
    ValidateSession(session);
    if (&ctx != context_) {
        throw std::invalid_argument(
            "MuseGlimmerBnb4Backend::ForwardLegacyLogits: context does not match the loaded model");
    }
    if (count <= 0 || !token_ids_device) {
        throw std::invalid_argument(
            "MuseGlimmerBnb4Backend::ForwardLegacyLogits: token IDs must be non-null and count positive");
    }
    if (is_pipeline_head()) {
        return ForwardVerifyPipelined(ctx, session, token_ids_device, count, host_token_ids);
    }
    if (!stage_cfg_.is_first_stage() || !stage_cfg_.is_last_stage()) {
        throw std::logic_error(
            "MuseGlimmerBnb4Backend::ForwardLegacyLogits: multi-row logits require a single-stage or PP-head model");
    }
    const int V = cfg_.vocab_size;
    ensure_verify_logits(ctx, count);
    ForwardStage(ctx, session, token_ids_device, count, /*input_is_hidden=*/false,
                 /*emit_logits=*/true, /*emit_all_rows_logits=*/true,
                 /*advance_session=*/true, /*explicit_start_pos=*/-1, host_token_ids);
    verifyLogitsView_ = Tensor::view(ctx, verify_logits_bf16_.data_as<bf16>(),
                                     {count, static_cast<int64_t>(V)});
    return verifyLogitsView_;
}

Tensor& MuseGlimmerBnb4Backend::Forward(Context& ctx, Session& session,
                                        const int* token_ids_device, int seq_len,
                                        const int* host_token_ids,
                                        bool skip_logits_d2d_if_l0_argmax,
                                        bool keep_logits_on_tail_stage,
                                        bool save_prefix_checkpoint) {
    ValidateSession(session);
    if (&ctx != context_) {
        throw std::invalid_argument(
            "MuseGlimmerBnb4Backend::Forward: context does not match the loaded model");
    }
    if (seq_len <= 0) {
        throw std::invalid_argument("MuseGlimmerBnb4Backend::Forward: seq_len must be positive");
    }
    if (!token_ids_device) {
        throw std::invalid_argument("MuseGlimmerBnb4Backend::Forward: token IDs must be non-null");
    }
    const int start_pos_hist = session.CurrentLength();
    Tensor* out_logits = nullptr;
    if (is_pipeline_head()) {
        out_logits = &ForwardPipelineHead(ctx, session, token_ids_device, seq_len,
                                          host_token_ids, skip_logits_d2d_if_l0_argmax,
                                          keep_logits_on_tail_stage);
    } else {
        ForwardStage(ctx, session, token_ids_device, seq_len, /*input_is_hidden=*/false,
                     /*emit_logits=*/stage_cfg_.is_last_stage(),
                     /*emit_all_rows_logits=*/false, /*advance_session=*/true,
                     /*explicit_start_pos=*/-1, host_token_ids, nullptr, nullptr);
        logitsView_ = Tensor::view(ctx, buf_.logits.data(),
                                   {1, static_cast<int64_t>(cfg_.vocab_size)});
        out_logits = &logitsView_;
    }
    if (host_token_ids && static_cast<int>(session.token_history_.size()) == start_pos_hist) {
        session.token_history_.insert(session.token_history_.end(), host_token_ids, host_token_ids + seq_len);
    }
    if (prefix_cache_ && prefix_cache_->Enabled() && save_prefix_checkpoint && host_token_ids &&
        session.CurrentLength() >= aila::muse::MusePrefixCache::kMinSaveTokens &&
        static_cast<int>(session.token_history_.size()) == session.CurrentLength()) {
        const auto views = BuildPrefixCacheViews(session);
        prefix_cache_->SaveCheckpoint(session.token_history_, session.CurrentLength(), views,
                                      aila::muse::MusePrefixCache::DraftKvBlob{});
    }
    return *out_logits;
}

// Executes this stage's owned decoder layers for `rows` tokens. The first
// stage starts from embed_tokens + the weightless input RMSNorm; later stages
// read hidden rows already placed in buf_.hidden by the boundary transport.
// The last stage finalizes the last row (final RMSNorm -> lm_head -> epilogue)
// when `emit_logits` is set. Advances this stage's KV cache length unless the
// caller commits the advance itself (pipeline-parallel orchestration).
void MuseGlimmerBnb4Backend::ForwardStage(Context& ctx, Session& session,
                                          const int* token_ids_device, int rows,
                                          bool input_is_hidden, bool emit_logits,
                                          bool emit_all_rows_logits, bool advance_session,
                                          int explicit_start_pos,
                                          const int* host_token_ids,
                                          const L0DecodeRelay* relay,
                                          bool* used_l0) {
    if (used_l0) *used_l0 = false;
    last_l0_argmax_rows_ = 0;
    ValidateSession(session);
    if (&ctx != context_) {
        throw std::invalid_argument(
            "MuseGlimmerBnb4Backend::ForwardStage: context does not match this stage");
    }
    if (rows <= 0) {
        throw std::invalid_argument("MuseGlimmerBnb4Backend::ForwardStage: rows must be positive");
    }
    if (!input_is_hidden && !token_ids_device) {
        throw std::invalid_argument("MuseGlimmerBnb4Backend::ForwardStage: token IDs must be non-null");
    }

    const int start_pos = explicit_start_pos >= 0 ? explicit_start_pos : session.CurrentLength();
    // Subtract before adding to reject oversized counts without signed overflow.
    if (rows > session.Capacity() - start_pos) {
        throw std::invalid_argument(
            "MuseGlimmerBnb4Backend::ForwardStage: context window exceeded (start_pos=" +
            std::to_string(start_pos) + ", rows=" + std::to_string(rows) +
            ", capacity=" + std::to_string(session.Capacity()) + ")");
    }

    const bool decode = (rows == 1);
    const int H = hidden_size_;
    const int V = cfg_.vocab_size;

    // Rows are processed in chunks of at most kMaxPrefillRowsPerChunk (see the
    // constant comment): a single huge prefill call keeps the sliding-window
    // mask and the layer scratch bounded instead of growing with rows.
    const int chunk_cap = std::min(rows, prefill_row_chunk_cap());
    const bool last_stage_logits = stage_cfg_.is_last_stage() && emit_logits;
    // A DFlash 2 tap capture needs aux_hidden_concat_dev to hold every row of
    // this call. Dropping the taps silently would leave the drafter reading
    // stale rows, so an oversize call is rejected explicitly instead.
    const bool dflash_capture_requested = dflash2_capture_.aux_hidden_concat_dev &&
        dflash2_capture_.capture_layer_indices;
    if (dflash_capture_requested &&
        dflash2_capture_.aux_row_offset + rows > dflash2_capture_.aux_max_rows) {
        throw std::invalid_argument(
            "MuseGlimmerBnb4Backend::ForwardStage: DFlash 2 tap capture requires " +
            std::to_string(dflash2_capture_.aux_row_offset + rows) +
            " rows but the aux buffer holds " +
            std::to_string(dflash2_capture_.aux_max_rows));
    }
    const bool dflash_capture = dflash_capture_requested;
    // buf_.hidden holds every row when a caller consumes the whole stack of
    // rows at once: a PP boundary transport (Send/Recv of [rows, H]) or a
    // DFlash 2 multi-row tap capture. Otherwise the chunk slot is reused.
    const bool full_hidden = rows <= chunk_cap || is_pipeline_stage() || dflash_capture;
    ensure_runtime_buffers(ctx, full_hidden ? rows : chunk_cap, chunk_cap);

    if (last_stage_logits && !final_norm_weight_) {
        throw std::logic_error("MuseGlimmerBnb4Backend::ForwardStage: missing final norm");
    }
    if (!input_is_hidden &&
        (!stage_cfg_.is_first_stage() || (!embed_weight_ && !embed_host_.valid()))) {
        throw std::logic_error(
            "MuseGlimmerBnb4Backend::ForwardStage: non-first stage requires hidden input");
    }

    const bool has_embed_ov_in_range = [&]() {
        if (session.embeddingOverridePositions_.empty()) return false;
        const int end_pos = start_pos + rows;
        for (int p : session.embeddingOverridePositions_) {
            if (p >= start_pos && p < end_pos) return true;
        }
        return false;
    }();
    if (!has_embed_ov_in_range && decode && !emit_all_rows_logits && !dflash_capture && !g_debug_hidden_callback) {
        if (TryForwardL0DecodeStage(ctx, session, token_ids_device, input_is_hidden,
                                   emit_logits, start_pos, host_token_ids, relay)) {
            if (used_l0) *used_l0 = true;
            if (advance_session) {
                session.advance(rows);
            }
            return;
        }
    }
    if (!has_embed_ov_in_range && !decode && rows >= 2 && rows <= 16 && !g_debug_hidden_callback &&
        (emit_all_rows_logits || !emit_logits)) {
        if (TryForwardL0VerifyStage(ctx, session, token_ids_device, rows, input_is_hidden,
                                    emit_logits, emit_all_rows_logits, start_pos, host_token_ids,
                                    pending_tree_ctrl_)) {
            if (used_l0) *used_l0 = true;
            if (advance_session) {
                session.advance(rows);
            }
            return;
        }
    }

    // Eager fallback: if a caller expected the baked L0 relay to copy hidden
    // rows into buf_.hidden, perform the H2D copy now before reading them.
    if (relay && relay->in_hidden_dev && relay->slot_host && relay->bytes > 0) {
        ctx.memcpy_h2d(buf_.hidden.data(), relay->slot_host, relay->bytes);
    }
    // Every path past here submits work onto ctx.queue() (SYCL), so the next
    // L0 replay must drain ctx.queue() once before launching ze_compute_queue.
    mark_sycl_dirty();

    bf16* hidden_rows = buf_.hidden.data_as<bf16>();
    for (int row_begin = 0; row_begin < rows; row_begin += chunk_cap) {
        const int chunk = std::min(chunk_cap, rows - row_begin);
        const bool last_chunk = row_begin + chunk == rows;
        const int pos = start_pos + row_begin;
        const int buffer_row = full_hidden ? row_begin : 0;
        Tensor hidden_chunk = Tensor::view(
            ctx, hidden_rows + static_cast<size_t>(buffer_row) * static_cast<size_t>(H),
            {chunk, static_cast<int64_t>(H)});
        if (!decode) {
            // Sliding layers need a bounded workspace only once the context no
            // longer fits the window; full layers never touch it.
            const int chunk_kv_len = pos + chunk;
            const int kv_slice_len =
                (cfg_.sliding_window > 0 && chunk_kv_len > cfg_.sliding_window)
                ? chunk_kv_len - std::max(0, pos - cfg_.sliding_window + 1)
                : 0;
            ensure_prefill_workspace(ctx, chunk, kv_slice_len);
        }
        if (!input_is_hidden) {
            // Embedding lookup followed by the weightless RMSNorm that becomes
            // the residual stream the first layer reads.
            run_embed_lookup(ctx, token_ids_device + row_begin, chunk, buf_.normed,
                             host_token_ids ? (host_token_ids + row_begin) : nullptr);
            ops::rms_norm_unweighted(ctx, buf_.normed, cfg_.rms_norm_eps, hidden_chunk, chunk, H);
            // Vision overrides from MuseGlimmerVisionEncoder are already rms_norm_unweighted,
            // so copy contiguous runs directly into hidden_chunk (no double normalization).
            if (!session.embeddingOverridePositions_.empty() &&
                session.embeddingOverrideHiddenSize_ == H) {
                const auto& ovPos = session.embeddingOverridePositions_;
                const auto& ovVal = session.embeddingOverrideValues_;
                const int chunk_end = pos + chunk;
                size_t idx = 0;
                while (idx < ovPos.size()) {
                    const int p0 = ovPos[idx];
                    if (p0 < pos || p0 >= chunk_end) {
                        ++idx;
                        continue;
                    }
                    size_t run = 1;
                    while (idx + run < ovPos.size() &&
                           ovPos[idx + run] == p0 + static_cast<int>(run) &&
                           ovPos[idx + run] < chunk_end) {
                        ++run;
                    }
                    bf16* dst = hidden_chunk.data_as<bf16>() +
                                static_cast<size_t>(p0 - pos) * static_cast<size_t>(H);
                    const bf16* src = ovVal.data() + idx * static_cast<size_t>(H);
                    ctx.memcpy_h2d_async(dst, src, run * static_cast<size_t>(H) * sizeof(bf16));
                    idx += run;
                }
            }
        }
        const bf16* chunk_hidden = hidden_chunk.data_as<bf16>();
        const bf16* chunk_last_row =
            chunk_hidden + static_cast<size_t>(chunk - 1) * static_cast<size_t>(H);
        if (g_debug_hidden_callback && !input_is_hidden && last_chunk) {
            capture_debug_hidden(ctx, "embed", -1, chunk_last_row, static_cast<size_t>(H));
        }
        static const bool s_fused_prefill_norm =
            aila::env::read_flag("AILA_MUSE_FUSED_PREFILL_NORM", true);
        const bool can_fused_norm =
            s_fused_prefill_norm && !decode && chunk >= 2 && (H & 7) == 0 &&
            ((reinterpret_cast<std::uintptr_t>(hidden_chunk.data()) |
              reinterpret_cast<std::uintptr_t>(buf_.proj_out.data()) |
              reinterpret_cast<std::uintptr_t>(buf_.normed.data())) & 15u) == 0;
        for (int i = stage_layer_begin(); i < stage_layer_end(); ++i) {
            const bool has_next = (i + 1 < stage_layer_end());
            const Tensor* next_in_ln =
                (can_fused_norm && has_next) ? layers_[static_cast<size_t>(i + 1)].input_ln_weight : nullptr;
            const bool skip_in = can_fused_norm && (i > stage_layer_begin());
            execute_layer(ctx, layers_[static_cast<size_t>(i)], i, session, pos, chunk, decode,
                          hidden_chunk, skip_in, next_in_ln, can_fused_norm);
            if (dflash_capture) {
                // Tap semantics mirror Qwen: capture_layer_indices holds 1-based
                // layer entries, so entry i + 1 is the residual stream at the
                // input of layer i + 1 (after executing layer i).
                const auto& caps = *dflash2_capture_.capture_layer_indices;
                for (int tap = 0; tap < static_cast<int>(caps.size()); ++tap) {
                    if (caps[static_cast<size_t>(tap)] == i + 1) {
                        // The concat buffer is [cap_rows, taps * H]. Negative aux_row_offset
                        // skips leading prompt rows outside the drafter's sliding window.
                        const int global_begin = dflash2_capture_.aux_row_offset + row_begin;
                        const int global_end = global_begin + chunk;
                        if (global_end > 0) {
                            const int skip = global_begin < 0 ? -global_begin : 0;
                            const int dst_row = global_begin < 0 ? 0 : global_begin;
                            const int scatter_rows = chunk - skip;
                            bf16* tap_dst = dflash2_capture_.aux_hidden_concat_dev +
                                static_cast<size_t>(dst_row) *
                                    static_cast<size_t>(caps.size()) *
                                    static_cast<size_t>(H);
                            ops::dflash2_scatter_tap_bf16(
                                ctx,
                                chunk_hidden + static_cast<size_t>(skip) * static_cast<size_t>(H),
                                tap_dst, scatter_rows, H,
                                static_cast<int>(caps.size()), tap);
                        }
                        break;
                    }
                }
            }
            if (g_debug_hidden_callback && last_chunk) {
                capture_debug_hidden(ctx, "layer", static_cast<int>(i), chunk_last_row,
                                     static_cast<size_t>(H));
            }
        }
        if (last_stage_logits && emit_all_rows_logits) {
            // DFlash 2 verify: normalize every row, project all rows through
            // the BF16 lm_head and apply the epilogue to each row.
            ops::rms_norm(ctx, hidden_chunk, *final_norm_weight_, cfg_.rms_norm_eps,
                          buf_.normed, chunk, H);
            const size_t logits_offset =
                static_cast<size_t>(row_begin) * static_cast<size_t>(V);
            Tensor all_logits = Tensor::view(
                ctx, verify_logits_bf16_.data_as<bf16>() + logits_offset,
                {chunk, static_cast<int64_t>(V)});
            run_lm_head(ctx, buf_.normed, all_logits, chunk);
            Tensor epilogue_bf16 = Tensor::view(
                ctx, verify_logits_bf16_.data_as<bf16>() + logits_offset,
                {chunk, static_cast<int64_t>(V)});
            Tensor epilogue_f32 = Tensor::view(
                ctx, verify_logits_f32_.data_as<float>() + logits_offset,
                {chunk, static_cast<int64_t>(V)}, aila::DType::f32);
            apply_logits_epilogue_tensors(ctx, epilogue_bf16, epilogue_f32, chunk);
        }
    }

    if (last_stage_logits && !emit_all_rows_logits) {
        // The LM head only consumes the last row of the last chunk.
        const int last_begin = ((rows - 1) / chunk_cap) * chunk_cap;
        const int last_chunk = rows - last_begin;
        const int buffer_row = full_hidden ? last_begin : 0;
        Tensor last_hidden = Tensor::view(
            ctx,
            hidden_rows + static_cast<size_t>(buffer_row + last_chunk - 1) *
                              static_cast<size_t>(H),
            {1, static_cast<int64_t>(H)});
        Tensor last_normed = Tensor::view(ctx, buf_.normed.data(), {1, static_cast<int64_t>(H)});
        ops::rms_norm(ctx, last_hidden, *final_norm_weight_, cfg_.rms_norm_eps, last_normed, 1, H);
        if (g_debug_hidden_callback) {
            capture_debug_hidden(ctx, "final_norm", -1, last_normed.data(),
                                 static_cast<size_t>(H));
        }

        Tensor logits_row = Tensor::view(ctx, buf_.logits.data(),
                                         {1, static_cast<int64_t>(V)});
        run_lm_head(ctx, last_normed, logits_row, 1);
        apply_logits_epilogue(ctx, 1);
    }

    // Pipeline-parallel callers run several stages and commit the advance
    // themselves once every stage succeeded (see ForwardPipelineHead /
    // ForwardPrefillPipelinedHead), so a follower failure never leaves Stage 0
    // ahead of the rest.
    if (advance_session) {
        session.advance(rows);
    }
}

// Head-stage orchestration: run local layers, relay dense hidden
// [rows, hidden] BF16 across each stage boundary and pull the tail logits back
// to the head context (the shape the engine/session API consumes).
Tensor& MuseGlimmerBnb4Backend::ForwardPipelineHead(Context& ctx, Session& session,
                                                    const int* tokenIdsDevice, int count,
                                                    const int* host_token_ids,
                                                    bool skip_logits_d2d_if_l0_argmax,
                                                    bool keep_logits_on_tail_stage) {
    last_l0_argmax_rows_ = 0;
    ctx.clear_precomputed_argmax();
    if (session.peer_sessions_.size() != pp_peers_.size()) {
        throw std::runtime_error("MuseGlimmer PP: peer session count mismatch");
    }
    int micro_chunk = aila::env::read_int_raw("AILA_PP_PREFILL_MICRO_CHUNK", -1);
    if (micro_chunk < 0) {
        // Auto schedule for fully VRAM-resident stages (same defaults as Qwen4Exp).
        // Prompts below 1024 tokens stay serialized: two chunks would buy at most
        // 1.33x while adding a blocking boundary transfer per chunk. From 1024
        // tokens on, chunk 512 rows (= kMaxPrefillRowsPerChunk, so the layer
        // shapes and scratch rows are unchanged) and overlap stage 0 chunk c+1
        // with stage 1 chunk c.
        // Keep micro_chunk <= count/4 (full PP=2 overlap) and <= 2048 so
        // sliding-window ring layers satisfy window + rows <= ring_rows (4096)
        // and stay on the fast direct-ring XMX prefill attention path.
        if (count < 1024) micro_chunk = 0;
        else if (count <= 3072) micro_chunk = 512;
        else if (count < 6144) micro_chunk = 768;
        else micro_chunk = 1024;
        // Long prompts favour fewer, larger chunks: measured 8042 tokens 3216 t/s
        // at 768 vs 3257 t/s at 1024, and 15922 tokens 2936 vs 3006 t/s. At 4K
        // (4099 tokens) 768/704 stays the optimum.
        // Balanced uniform micro-chunks (xe-serve PR #493): avoid a tiny underfilled tail wave.
        // Balance only when the uniform schedule would leave a tail too small to
        // cover its own fixed per-chunk cost (attention KV read + per-layer
        // launches). A few-hundred-row tail is cheaper than shrinking every chunk:
        // at 4099 tokens 768 (tail 259) measures ~3050 t/s vs ~2960 t/s at 704
        // (tail 579), and at 7K/14K/30K the balance never fired anyway.
        static const bool s_even_chunk = aila::env::read_flag("AILA_MUSE_PP_EVEN_CHUNK", true);
        if (s_even_chunk && micro_chunk > 0 && count > micro_chunk) {
            const int n_chunks = (count + micro_chunk - 1) / micro_chunk;
            const int tail = count - (n_chunks - 1) * micro_chunk;
            if (tail < 128) {
                const int even = (((count + n_chunks - 1) / n_chunks) + 63) & ~63;
                micro_chunk = std::min(micro_chunk, std::max(64, even));
            }
        }
    }
    // Head only: there is no follower to overlap with.
    if (pp_peers_.empty()) micro_chunk = 0;
    // The debug hidden capture uses a process-global callback; keep stages
    // serialized on the caller thread while it is installed.
    if (g_debug_hidden_callback) micro_chunk = 0;
    // A scheduler step no larger than micro_chunk (--prefill-chunk-size 768 with
    // micro_chunk 768) would never enter the pipeline: count > micro_chunk is
    // false and both stages run back to back. Halve the chunk instead so the
    // step still overlaps stage 0 with stage 1.
    if (micro_chunk > 0 && count <= micro_chunk && count >= 512) {
        micro_chunk = ((count + 1) / 2 + 63) & ~63;
        if (micro_chunk < 64 || micro_chunk >= count) micro_chunk = 0;
    }
    if (micro_chunk > 0 && count > micro_chunk) {
        return ForwardPrefillPipelinedHead(ctx, session, tokenIdsDevice, count, micro_chunk, host_token_ids);
    }

    const int head_start = session.CurrentLength();
    // Validate every follower before running any stage, so a KV length mismatch
    // fails without writing a single row on stage 0.
    for (std::size_t p = 0; p < pp_peers_.size(); ++p) {
        const auto& peer_sess = *session.peer_sessions_[p];
        if (peer_sess.CurrentLength() != head_start) {
            throw std::runtime_error(
                "MuseGlimmer PP: follower stage KV length out of sync (stage=" +
                std::to_string(p + 1) + ", expected=" + std::to_string(head_start) +
                ", got=" + std::to_string(peer_sess.CurrentLength()) + ")");
        }
    }
    const int scratch_rows = std::min(count, prefill_row_chunk_cap());
    const std::size_t hidden_bytes = StageHiddenBytes(count);

    // Baked L0 decode relay (2-stage shared-context fast path): eliminates both
    // 13.3 KB blocking SYCL Send/Recv submissions per decode token.
    const bool relay_capable =
        (count == 1) && (pp_peers_.size() == 1) && pp_transport_ &&
        pp_transport_->UsesSharedContext(0) &&
        aila::env::read_flag("AILA_MUSE_PP_L0_RELAY", true) &&
        !g_debug_hidden_callback &&
        CanUseL0DecodeStage(/*input_is_hidden=*/false, /*emit_logits=*/false) &&
        pp_peers_[0].backend->CanUseL0DecodeStage(
            /*input_is_hidden=*/true,
            /*emit_logits=*/pp_peers_[0].backend->pipeline_stage_config().is_last_stage()) &&
        ensure_pp_decode_slots(ctx);

    L0DecodeRelay head_relay{};
    L0DecodeRelay peer_relay{};
    if (relay_capable) {
        auto& peer0 = pp_peers_[0];
        peer0.backend->ensure_runtime_buffers(*peer0.ctx, 1, 1);
        head_relay.slot_host = pp_decode_slots_[0].host;
        head_relay.out_hidden_dev = buf_.hidden.data();
        head_relay.bytes = hidden_bytes;
        peer_relay.slot_host = pp_decode_slots_[0].host;
        peer_relay.in_hidden_dev = peer0.backend->StageHiddenData();
        peer_relay.bytes = hidden_bytes;
    }

    // Every stage runs with advance_session == false: the KV length is
    // committed only after the whole pipeline succeeded, so a follower failure
    // can never leave stage 0 ahead of the other stages.
    bool head_used_l0 = false;
    ForwardStage(ctx, session, tokenIdsDevice, count, /*input_is_hidden=*/false,
                 /*emit_logits=*/false, /*emit_all_rows_logits=*/false,
                 /*advance_session=*/false, /*explicit_start_pos=*/-1,
                 host_token_ids, relay_capable ? &head_relay : nullptr,
                 &head_used_l0);
    const bool use_baked_relay = relay_capable && head_used_l0;
    Context* cur_ctx = &ctx;
    void* cur_hidden = buf_.hidden.data();
    MuseGlimmerBnb4Backend* cur_backend = this;
    try {
        for (std::size_t p = 0; p < pp_peers_.size(); ++p) {
            auto& peer = pp_peers_[p];
            auto& peer_sess = *session.peer_sessions_[p];
            // `count` rows must fit the boundary buffer; the per-row layer
            // scratch stays capped at the internal chunk size.
            peer.backend->ensure_runtime_buffers(*peer.ctx, count, scratch_rows);

            if (use_baked_relay) {
                peer.backend->ForwardStage(*peer.ctx, peer_sess, nullptr, count,
                                           /*input_is_hidden=*/true,
                                           /*emit_logits=*/peer.backend->pipeline_stage_config().is_last_stage(),
                                           /*emit_all_rows_logits=*/false,
                                           /*advance_session=*/false,
                                           /*explicit_start_pos=*/head_start,
                                           nullptr, &peer_relay, nullptr);
            } else {
                aila::multigpu::TransferMeta meta{};
                meta.rows = count;
                meta.start_pos = head_start;
                meta.hidden_bytes = hidden_bytes;
                meta.sequence_id = static_cast<uint64_t>(head_start);
                cur_backend->mark_sycl_dirty();
                pp_transport_->Send(static_cast<int>(p), 0u, *cur_ctx, cur_hidden,
                                    hidden_bytes, nullptr, 0, meta);
                peer.backend->mark_sycl_dirty();
                (void)pp_transport_->Recv(static_cast<int>(p), 0u, *peer.ctx,
                                          peer.backend->StageHiddenData(), hidden_bytes,
                                          nullptr, 0);
                peer.backend->ForwardStage(*peer.ctx, peer_sess, nullptr, count,
                                           /*input_is_hidden=*/true,
                                           /*emit_logits=*/peer.backend->pipeline_stage_config().is_last_stage(),
                                           /*emit_all_rows_logits=*/false,
                                           /*advance_session=*/false,
                                           /*explicit_start_pos=*/head_start);
            }
            cur_ctx = peer.ctx.get();
            cur_hidden = peer.backend->StageHiddenData();
            cur_backend = peer.backend.get();
        }

        auto& tail = pp_peers_.back();
        last_l0_argmax_ = tail.backend->last_l0_argmax_;
        last_l0_argmax_rows_ = tail.backend->last_l0_argmax_rows_;
        const bool skip_d2d =
            skip_logits_d2d_if_l0_argmax && count == 1 &&
            last_l0_argmax_rows_ == 1 && !keep_logits_on_tail_stage;
        std::size_t d2d_bytes = 0;
        if (skip_d2d) {
            ctx.set_precomputed_argmax(buf_.logits.data(), cfg_.vocab_size,
                                       last_l0_argmax_[0].index);
            tail.backend->last_l0_argmax_rows_ = 0;
        } else {
            ctx.clear_precomputed_argmax();
            const std::size_t logit_bytes =
                static_cast<std::size_t>(cfg_.vocab_size) * sizeof(sycl::ext::oneapi::bfloat16);
            d2d_bytes = logit_bytes;
            tail.backend->mark_sycl_dirty();
            mark_sycl_dirty();
            pp_transport_->CopyDeviceToDevice(*tail.ctx, tail.backend->StageLogitsData(),
                                              ctx, buf_.logits.data(), logit_bytes);
        }
        if (count == 1 && aila::env::read_flag("AILA_MUSE_PROFILE_PP_RELAY", false)) {
            const std::size_t send_bytes = use_baked_relay ? 0 : (hidden_bytes * pp_peers_.size());
            const std::size_t recv_bytes = send_bytes;
            AILA_LOG_INFO("[MuseGlimmer PP Relay] head_l0=%d relay_baked=%d send_bytes=%zu "
                          "recv_bytes=%zu d2d_bytes=%zu skip_d2d=%d argmax_rows=%d",
                          head_used_l0 ? 1 : 0, use_baked_relay ? 1 : 0,
                          send_bytes, recv_bytes, d2d_bytes,
                          skip_d2d ? 1 : 0, last_l0_argmax_rows_);
        }
        // Commit point: every stage moves its KV length together.
        session.advance(count);
        for (std::size_t p = 0; p < pp_peers_.size(); ++p) {
            session.peer_sessions_[p]->advance(count);
        }
    } catch (...) {
        pp_transport_->Abort("MuseGlimmer PP forward error");
        pp_transport_->ResetAbort();
        // Stage 0 (and any follower that already ran) wrote KV rows for
        // [head_start, head_start + count) without advancing the length. Rows
        // up to the sliding window cannot have overwritten a live prefix row
        // (the ring holds 2 * window rows); an oversized call can, so it drops
        // every stage's KV with a Reset to stay consistent.
        if (cfg_.sliding_window > 0 && count > cfg_.sliding_window) {
            Reset(session);
        }
        throw;
    }
    logitsView_ = Tensor::view(ctx, buf_.logits.data(),
                               {1, static_cast<int64_t>(cfg_.vocab_size)});
    return logitsView_;
}

static void quant_bf16_to_wire_i8(Context& ctx, const bf16* src, int8_t* dst,
                                  float* scales, int rows, int H) {
    // Domain I streaming kernel: 1 WG (256 threads, SG=16) per row, vec8 loads/stores.
    constexpr int kWg = 256;
    const int h8 = H / 8;
    ctx.queue().submit([&](sycl::handler& cgh) {
        cgh.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(rows) * kWg), sycl::range<1>(kWg)),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                const int r = static_cast<int>(it.get_group(0));
                const int lid = static_cast<int>(it.get_local_id(0));
                const auto* row_in = reinterpret_cast<const sycl::vec<bf16, 8>*>(src + static_cast<size_t>(r) * H);
                auto* row_out = reinterpret_cast<sycl::vec<int8_t, 8>*>(dst + static_cast<size_t>(r) * H);
                float local_max = 0.0f;
                for (int v = lid; v < h8; v += kWg) {
                    const auto x = row_in[v];
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        local_max = sycl::fmax(local_max, sycl::fabs(static_cast<float>(x[k])));
                    }
                }
                const float rmax = sycl::reduce_over_group(it.get_group(), local_max, sycl::maximum<float>());
                const float sc = (rmax > 1e-8f) ? (rmax / 127.0f) : (1.0f / 127.0f);
                const float inv_sc = 1.0f / sc;
                if (lid == 0) scales[r] = sc;
                for (int v = lid; v < h8; v += kWg) {
                    const auto x = row_in[v];
                    sycl::vec<int8_t, 8> q;
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const float f = sycl::fmin(sycl::fmax(static_cast<float>(x[k]) * inv_sc, -127.0f), 127.0f);
                        q[k] = static_cast<int8_t>(sycl::rint(f));
                    }
                    row_out[v] = q;
                }
            });
    });
}

static void dequant_wire_i8_to_bf16(Context& ctx, const int8_t* src, const float* scales,
                                    bf16* dst, int rows, int H) {
    constexpr int kWg = 256;
    const int h8 = H / 8;
    ctx.queue().submit([&](sycl::handler& cgh) {
        cgh.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(rows) * kWg), sycl::range<1>(kWg)),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                const int r = static_cast<int>(it.get_group(0));
                const int lid = static_cast<int>(it.get_local_id(0));
                const float sc = scales[r];
                const auto* row_in = reinterpret_cast<const sycl::vec<int8_t, 8>*>(src + static_cast<size_t>(r) * H);
                auto* row_out = reinterpret_cast<sycl::vec<bf16, 8>*>(dst + static_cast<size_t>(r) * H);
                for (int v = lid; v < h8; v += kWg) {
                    const auto q = row_in[v];
                    sycl::vec<bf16, 8> y;
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        y[k] = static_cast<bf16>(static_cast<float>(q[k]) * sc);
                    }
                    row_out[v] = y;
                }
            });
    });
}

void MuseGlimmerBnb4Backend::ensure_wire_i8_buffers(Context& ctx, int rows) {
    if (rows <= wire_cap_) return;
    ctx.synchronize();
    const int cap = std::max(rows, 512);
    wire_i8_ = Tensor::allocate(ctx, {cap, static_cast<int64_t>(hidden_size_)}, aila::DType::s8);
    wire_scale_ = Tensor::allocate(ctx, {cap}, aila::DType::f32);
    wire_cap_ = cap;
}

// Double-buffered micro-chunk prefill: stage 0 on the caller thread overlaps
// chunk c+1 with follower stages consuming chunk c (two transport slots).
Tensor& MuseGlimmerBnb4Backend::ForwardPrefillPipelinedHead(
    Context& ctx, Session& session, const int* tokenIdsDevice, int count, int micro_chunk,
    const int* host_token_ids) {
    if (session.peer_sessions_.size() != pp_peers_.size()) {
        throw std::runtime_error("MuseGlimmer PP: peer session count mismatch");
    }
    const int num_chunks_uniform = (count + micro_chunk - 1) / micro_chunk;
    // Short tail chunk: the drain phase of the two-stage pipeline costs one
    // follower chunk, so shrinking the last chunk removes ~a chunk of wall time
    // at 4K prompts (where the tail is the largest share of the whole prefill).
    // Tails are only split for prompts with at least two full chunks; smaller
    // prompts keep the historical uniform schedule.
    // Short tail chunk is opt-in (AILA_MUSE_PP_TAIL_CHUNK=0 by default): measured
    // at 4101 tokens it loses 2-4% — the extra chunk's GEMM inefficiency at
    // M=451/128 and its unchanged attention KV reads outweigh the smaller drain.
    int tail_chunk = aila::env::read_int_raw("AILA_MUSE_PP_TAIL_CHUNK", 0);
    if (tail_chunk < 64 || count < 1024) tail_chunk = 0;
    std::vector<int> chunk_lens = build_pp_prefill_chunk_lens(count, micro_chunk, tail_chunk);
    if (!chunk_lens.empty()) {
        int total = 0;
        for (const int len : chunk_lens) {
            if (len <= 0 || len > micro_chunk) {
                throw std::runtime_error("MuseGlimmer PP: invalid chunk length in schedule");
            }
            total += len;
        }
        if (total != count) {
            throw std::runtime_error("MuseGlimmer PP: chunk schedule does not cover the prompt");
        }
    }
    const int num_chunks = chunk_lens.empty() ? num_chunks_uniform
                                              : static_cast<int>(chunk_lens.size());
    static const bool s_wire_i8 = aila::env::read_flag("AILA_MUSE_WIRE_I8", false);
    const bool use_wire_i8 = s_wire_i8 && (hidden_size_ % 8 == 0);
    AILA_LOG_INFO("[MuseGlimmer PP] Prefill pipeline: count=%d micro_chunk=%d chunks=%d tail=%d wire_i8=%d",
                  count, micro_chunk, num_chunks, tail_chunk, use_wire_i8 ? 1 : 0);
    const int base_start = session.CurrentLength();
    const int H = hidden_size_;
    // `micro_chunk` rows must fit the boundary buffers, while the per-row layer
    // scratch stays capped at the internal prefill chunk size.
    const int scratch_rows = std::min(micro_chunk, prefill_row_chunk_cap());
    ensure_runtime_buffers(ctx, micro_chunk, scratch_rows);
    if (use_wire_i8) ensure_wire_i8_buffers(ctx, micro_chunk);
    for (auto& peer : pp_peers_) {
        peer.backend->ensure_runtime_buffers(*peer.ctx, micro_chunk, scratch_rows);
        if (use_wire_i8) peer.backend->ensure_wire_i8_buffers(*peer.ctx, micro_chunk);
    }
    // Validate every follower before any stage writes a row.
    for (std::size_t p = 0; p < pp_peers_.size(); ++p) {
        const auto& peer_sess = *session.peer_sessions_[p];
        if (peer_sess.CurrentLength() != base_start) {
            throw std::runtime_error(
                "MuseGlimmer PP: follower stage KV length out of sync (stage=" +
                std::to_string(p + 1) + ", expected=" + std::to_string(base_start) +
                ", got=" + std::to_string(peer_sess.CurrentLength()) + ")");
        }
    }
    pp_transport_->ResetAbort();
    last_prefill_processed_ = static_cast<size_t>(count);
    static const bool s_intra_yield = aila::env::read_flag("AILA_PREFILL_INTRA_YIELD", true);
    const std::atomic<bool>* yield_flag = s_intra_yield ? prefill_yield_flag_ : nullptr;
    std::atomic<int> stop_at_chunk{-1};

    for (std::size_t p = 0; p < pp_peers_.size(); ++p) {
        auto* peer_sess = session.peer_sessions_[p].get();
        pp_peers_[p].worker->Submit([this, p, peer_sess, num_chunks, count, micro_chunk,
                                     base_start, H, use_wire_i8, chunk_lens, &stop_at_chunk]() {
            auto& st = pp_peers_[p];
            try {
                for (int c = 0; c < num_chunks; ++c) {
                    const int stop_c = stop_at_chunk.load(std::memory_order_acquire);
                    if (stop_c >= 0 && c > stop_c) break;
                    const int offset = pp_prefill_chunk_offset(chunk_lens, micro_chunk, c);
                    const int chunk_len = pp_prefill_chunk_len(chunk_lens, micro_chunk, count, c);
                    const uint32_t slot = static_cast<uint32_t>(c & 1);
                    const std::size_t hidden_bytes =
                        static_cast<std::size_t>(chunk_len) * H * sizeof(bf16);
                    st.backend->mark_sycl_dirty();
                    if (use_wire_i8) {
                        const std::size_t i8_bytes = static_cast<std::size_t>(chunk_len) * H;
                        const std::size_t sc_bytes = static_cast<std::size_t>(chunk_len) * sizeof(float);
                        (void)pp_transport_->Recv(static_cast<int>(p), slot, *st.ctx,
                                                  st.backend->StageWireI8Data(), i8_bytes,
                                                  st.backend->StageWireScaleData(), sc_bytes);
                        dequant_wire_i8_to_bf16(
                            *st.ctx,
                            static_cast<const int8_t*>(st.backend->StageWireI8Data()),
                            static_cast<const float*>(st.backend->StageWireScaleData()),
                            static_cast<bf16*>(st.backend->StageHiddenData()),
                            chunk_len, H);
                    } else {
                        (void)pp_transport_->Recv(static_cast<int>(p), slot, *st.ctx,
                                                  st.backend->StageHiddenData(), hidden_bytes,
                                                  nullptr, 0);
                    }
                    const bool last_chunk = (c == num_chunks - 1);
                    const int saved_aux_off = st.backend->dflash2_capture_.aux_row_offset;
                    st.backend->dflash2_capture_.aux_row_offset = saved_aux_off + offset;
                    try {
                        st.backend->ForwardStage(*st.ctx, *peer_sess, nullptr, chunk_len,
                                                 /*input_is_hidden=*/true,
                                                 /*emit_logits=*/st.backend->pipeline_stage_config().is_last_stage() && last_chunk,
                                                 /*emit_all_rows_logits=*/false,
                                                 /*advance_session=*/false,
                                                 /*explicit_start_pos=*/base_start + offset);
                    } catch (...) {
                        st.backend->dflash2_capture_.aux_row_offset = saved_aux_off;
                        throw;
                    }
                    st.backend->dflash2_capture_.aux_row_offset = saved_aux_off;
                    if (aila::env::read_int_raw("AILA_PP_TEST_FAIL_CHUNK", -1) == c) {
                        throw std::runtime_error("MuseGlimmer PP: injected chunk failure");
                    }
                    if (p + 1 < pp_peers_.size()) {
                        aila::multigpu::TransferMeta meta{};
                        meta.rows = chunk_len;
                        meta.start_pos = base_start + offset;
                        meta.sequence_id = static_cast<uint64_t>(base_start + offset);
                        st.backend->mark_sycl_dirty();
                        if (use_wire_i8) {
                            const std::size_t i8_bytes = static_cast<std::size_t>(chunk_len) * H;
                            const std::size_t sc_bytes = static_cast<std::size_t>(chunk_len) * sizeof(float);
                            meta.hidden_bytes = i8_bytes;
                            meta.aux_bytes = sc_bytes;
                            quant_bf16_to_wire_i8(
                                *st.ctx,
                                static_cast<const bf16*>(st.backend->StageHiddenData()),
                                static_cast<int8_t*>(st.backend->StageWireI8Data()),
                                static_cast<float*>(st.backend->StageWireScaleData()),
                                chunk_len, H);
                            pp_transport_->Send(static_cast<int>(p + 1), slot, *st.ctx,
                                                st.backend->StageWireI8Data(), i8_bytes,
                                                st.backend->StageWireScaleData(), sc_bytes, meta);
                        } else {
                            meta.hidden_bytes = hidden_bytes;
                            pp_transport_->Send(static_cast<int>(p + 1), slot, *st.ctx,
                                                st.backend->StageHiddenData(), hidden_bytes,
                                                nullptr, 0, meta);
                        }
                    }
                }
            } catch (...) {
                pp_transport_->Abort("MuseGlimmer PP prefill error");
                throw;
            }
        });
    }

    std::exception_ptr first_error;
    try {
        for (int c = 0; c < num_chunks; ++c) {
            const int offset = pp_prefill_chunk_offset(chunk_lens, micro_chunk, c);
            const int chunk_len = pp_prefill_chunk_len(chunk_lens, micro_chunk, count, c);
            const uint32_t slot = static_cast<uint32_t>(c & 1);
            const std::size_t hidden_bytes =
                static_cast<std::size_t>(chunk_len) * H * sizeof(bf16);
            const int* chunk_ids = tokenIdsDevice ? (tokenIdsDevice + offset) : nullptr;
            const int saved_head_aux_off = dflash2_capture_.aux_row_offset;
            dflash2_capture_.aux_row_offset = saved_head_aux_off + offset;
            try {
                ForwardStage(ctx, session, chunk_ids, chunk_len, /*input_is_hidden=*/false,
                             /*emit_logits=*/false, /*emit_all_rows_logits=*/false,
                             /*advance_session=*/false,
                             /*explicit_start_pos=*/base_start + offset,
                             host_token_ids ? (host_token_ids + offset) : nullptr);
            } catch (...) {
                dflash2_capture_.aux_row_offset = saved_head_aux_off;
                throw;
            }
            dflash2_capture_.aux_row_offset = saved_head_aux_off;
            const bool yield_now = yield_flag && (c + 1 < num_chunks) &&
                                   yield_flag->load(std::memory_order_acquire);
            if (yield_now) {
                stop_at_chunk.store(c, std::memory_order_release);
            }
            aila::multigpu::TransferMeta meta{};
            meta.rows = chunk_len;
            meta.start_pos = base_start + offset;
            meta.sequence_id = static_cast<uint64_t>(base_start + offset);
            mark_sycl_dirty();
            if (use_wire_i8) {
                const std::size_t i8_bytes = static_cast<std::size_t>(chunk_len) * H;
                const std::size_t sc_bytes = static_cast<std::size_t>(chunk_len) * sizeof(float);
                meta.hidden_bytes = i8_bytes;
                meta.aux_bytes = sc_bytes;
                quant_bf16_to_wire_i8(
                    ctx, buf_.hidden.data_as<bf16>(),
                    static_cast<int8_t*>(wire_i8_.data()),
                    static_cast<float*>(wire_scale_.data()),
                    chunk_len, H);
                pp_transport_->Send(0, slot, ctx, wire_i8_.data(), i8_bytes,
                                    wire_scale_.data(), sc_bytes, meta);
            } else {
                meta.hidden_bytes = hidden_bytes;
                pp_transport_->Send(0, slot, ctx, buf_.hidden.data(), hidden_bytes,
                                    nullptr, 0, meta);
            }
            if (yield_now) break;
        }
    } catch (...) {
        first_error = std::current_exception();
        pp_transport_->Abort("MuseGlimmer PP prefill error");
    }
    for (auto& peer : pp_peers_) {
        std::exception_ptr perr = peer.worker->Wait();
        if (!first_error && perr) first_error = perr;
    }
    if (first_error) {
        pp_transport_->ResetAbort();
        // Same recovery rule as the serialized head path: no stage advanced its
        // length, and only a call larger than the sliding window can have
        // overwritten a live ring row, so that case drops every stage's KV.
        // This must test the call's total `count`, never the failing chunk's
        // length: the pipeline writes the same [base_start, base_start+count)
        // span as the serialized path.
        if (cfg_.sliding_window > 0 && count > cfg_.sliding_window) {
            Reset(session);
        }
        std::rethrow_exception(first_error);
    }

    const int stop_c = stop_at_chunk.load(std::memory_order_acquire);
    int processed = count;
    if (stop_c >= 0 && stop_c < num_chunks) {
        processed = pp_prefill_chunk_offset(chunk_lens, micro_chunk, stop_c) +
                    pp_prefill_chunk_len(chunk_lens, micro_chunk, count, stop_c);
    }
    last_prefill_processed_ = static_cast<size_t>(processed);
    auto& tail = pp_peers_.back();
    if (processed == count) {
        const std::size_t logit_bytes =
            static_cast<std::size_t>(cfg_.vocab_size) * sizeof(bf16);
        ctx.clear_precomputed_argmax();
        tail.backend->mark_sycl_dirty();
        mark_sycl_dirty();
        pp_transport_->CopyDeviceToDevice(*tail.ctx, tail.backend->StageLogitsData(),
                                          ctx, buf_.logits.data(), logit_bytes);
    }
    // Commit point: every stage moves its KV length together.
    session.advance(processed);
    for (std::size_t p = 0; p < pp_peers_.size(); ++p) {
        session.peer_sessions_[p]->advance(processed);
    }
    if (processed < count) {
        AILA_LOG_INFO("[MuseGlimmer PP] Intra-prefill yield at %d/%d tokens (chunk %d/%d)",
                      processed, count, stop_c + 1, num_chunks);
    }
    logitsView_ = Tensor::view(ctx, buf_.logits.data(),
                               {1, static_cast<int64_t>(cfg_.vocab_size)});
    return logitsView_;
}

// Multi-row DFlash 2 verify across PP stages: relays [count, H] hidden across
// each boundary, lets every stage capture its owned taps via dflash2_capture_,
// and emits all-row logits directly on the tail GPU (zero 6.5 MB PCIe copy back).
Tensor& MuseGlimmerBnb4Backend::ForwardVerifyPipelined(
    Context& ctx, Session& session, const int* tokenIdsDevice, int count,
    const int* hostTokenIds) {
    if (session.peer_sessions_.size() != pp_peers_.size()) {
        throw std::runtime_error("MuseGlimmer PP verify: peer session count mismatch");
    }
    const int head_start = session.CurrentLength();
    for (std::size_t p = 0; p < pp_peers_.size(); ++p) {
        const auto& peer_sess = *session.peer_sessions_[p];
        if (peer_sess.CurrentLength() != head_start) {
            throw std::runtime_error(
                "MuseGlimmer PP verify: follower stage KV length out of sync (stage=" +
                std::to_string(p + 1) + ", expected=" + std::to_string(head_start) +
                ", got=" + std::to_string(peer_sess.CurrentLength()) + ")");
        }
    }
    const int scratch_rows = std::min(count, prefill_row_chunk_cap());
    const std::size_t hidden_bytes = StageHiddenBytes(count);
    auto& tail = pp_peers_.back();
    tail.backend->ensure_verify_logits(*tail.ctx, count);

    ForwardStage(ctx, session, tokenIdsDevice, count, /*input_is_hidden=*/false,
                 /*emit_logits=*/false, /*emit_all_rows_logits=*/false,
                 /*advance_session=*/false, /*explicit_start_pos=*/-1, hostTokenIds);

    Context* cur_ctx = &ctx;
    void* cur_hidden = buf_.hidden.data();
    MuseGlimmerBnb4Backend* cur_backend = this;
    try {
        for (std::size_t p = 0; p < pp_peers_.size(); ++p) {
            auto& peer = pp_peers_[p];
            auto& peer_sess = *session.peer_sessions_[p];
            peer.backend->ensure_runtime_buffers(*peer.ctx, count, scratch_rows);

            aila::multigpu::TransferMeta meta{};
            meta.rows = count;
            meta.start_pos = head_start;
            meta.hidden_bytes = hidden_bytes;
            meta.sequence_id = static_cast<uint64_t>(head_start);
            cur_backend->mark_sycl_dirty();
            pp_transport_->Send(static_cast<int>(p), 0u, *cur_ctx, cur_hidden,
                                hidden_bytes, nullptr, 0, meta);
            peer.backend->mark_sycl_dirty();
            (void)pp_transport_->Recv(static_cast<int>(p), 0u, *peer.ctx,
                                      peer.backend->StageHiddenData(), hidden_bytes,
                                      nullptr, 0);
            const bool is_last = peer.backend->pipeline_stage_config().is_last_stage();
            peer.backend->ForwardStage(*peer.ctx, peer_sess, nullptr, count,
                                       /*input_is_hidden=*/true,
                                       /*emit_logits=*/is_last,
                                       /*emit_all_rows_logits=*/is_last,
                                       /*advance_session=*/false,
                                       /*explicit_start_pos=*/head_start);
            cur_ctx = peer.ctx.get();
            cur_hidden = peer.backend->StageHiddenData();
            cur_backend = peer.backend.get();
        }
        session.advance(count);
        for (std::size_t p = 0; p < pp_peers_.size(); ++p) {
            session.peer_sessions_[p]->advance(count);
        }
    } catch (...) {
        pp_transport_->Abort("MuseGlimmer PP verify error");
        pp_transport_->ResetAbort();
        if (cfg_.sliding_window > 0 && count > cfg_.sliding_window) {
            Reset(session);
        }
        throw;
    }
    tail.backend->verifyLogitsView_ = Tensor::view(
        *tail.ctx, tail.backend->verify_logits_bf16_.data_as<bf16>(),
        {count, static_cast<int64_t>(cfg_.vocab_size)});
    return tail.backend->verifyLogitsView_;
}

Tensor& MuseGlimmerBnb4Backend::forward(Context& ctx, const int* token_ids_device,
                                        int seq_len) {
    if (seq_len <= 0 || !token_ids_device) {
        throw std::invalid_argument(
            "MuseGlimmerBnb4Backend::forward: token IDs must be non-null and seq_len positive");
    }
    auto& sess = DefaultSession(ctx);
    return Forward(ctx, sess, token_ids_device, seq_len);
}

Tensor& MuseGlimmerBnb4Backend::forward(Context& ctx, const int* token_ids_device,
                                        int seq_len, const ForwardOptions& options) {
    if (seq_len <= 0 || !token_ids_device) {
        throw std::invalid_argument(
            "MuseGlimmerBnb4Backend::forward: token IDs must be non-null and seq_len positive");
    }
    auto& sess = DefaultSession(ctx);
    return Forward(ctx, sess, token_ids_device, seq_len,
                   options.host_token_ids,
                   options.skip_logits_d2d_if_l0_argmax,
                   options.keep_logits_on_tail_stage);
}

bool MuseGlimmerBnb4Backend::SupportsDecodeBatch() const noexcept {
    // C2: Support B=1..4 decode batching on both single-GPU and PP=2+ head stage
    // (for both NF4 and INT4Sym). Followers decode only via the head's relay.
    if (!sessionOwner_) return false;
    if (is_pipeline_stage()) {
        return !pp_peers_.empty() && pp_transport_ != nullptr;
    }
    return true;
}

void MuseGlimmerBnb4Backend::run_decode_batch_stage(
    Context& ctx, const std::vector<Session*>& sessions, const int* deviceTokenIds,
    bool inputIsHidden, bool emitLogits, const int* hostTokenIds) {
    if (TryForwardL0BatchStage(ctx, sessions, deviceTokenIds, inputIsHidden, emitLogits, hostTokenIds)) {
        return;
    }
    const int batchSize = static_cast<int>(sessions.size());
    const int H = hidden_size_;
    const int headDim = cfg_.head_dim;
    const int nHeads = cfg_.num_attention_heads;
    const int nKv = cfg_.num_key_value_heads;
    const int FF = ff_dim_;

    std::array<int, 16> positions{};
    for (int row = 0; row < batchSize; ++row) {
        positions[static_cast<size_t>(row)] = sessions[static_cast<size_t>(row)]->CurrentLength();
    }

    ensure_runtime_buffers(ctx, batchSize);
    mark_sycl_dirty();

    auto row_view = [&](Tensor& tensor, int row, int width) {
        auto* pointer = tensor.data_as<bf16>() + static_cast<size_t>(row) * width;
        return Tensor::view(ctx, pointer, {1, static_cast<int64_t>(width)});
    };
    auto forward_proj_batch = [&](Projection& nf4_proj, MuseGlimmerLayer::Int4SymProj& i4_proj,
                                  Tensor& in, Tensor& out) {
        if (i4_proj.valid()) {
            const auto w_v = aurex::TensorView::make_2d(
                i4_proj.packed.data(), i4_proj.out_features, i4_proj.in_features / 2, aurex::DType::U8);
            const auto s_v = aurex::TensorView::make_2d(
                i4_proj.scales.data(), i4_proj.out_features, i4_proj.in_features / i4_proj.group_size,
                i4_proj.scales.dtype() == aila::DType::bf16 ? aurex::DType::BF16 : aurex::DType::F32);
            const auto x_v = aurex::TensorView::make_2d(in.data(), batchSize, i4_proj.in_features, aurex::DType::BF16);
            const auto y_v = aurex::TensorView::make_2d(out.data(), batchSize, i4_proj.out_features, aurex::DType::BF16);
            // C1m-2: EsimdInt4SymGemm16x256Kernel handles M=2..16 in ~52 ms across 52L!
            aurex::gemm_int4_bf16(ctx.aurex(), x_v, w_v, s_v, y_v, i4_proj.group_size, i4_proj.s4_ba);
            return;
        }
        nf4_proj.ForwardDecodeRows(ctx, linear_scratch_, in, out, batchSize);
    };

    if (!inputIsHidden) {
        run_embed_lookup(ctx, deviceTokenIds, batchSize, buf_.normed);
        ops::rms_norm_unweighted(ctx, buf_.normed, cfg_.rms_norm_eps, buf_.hidden, batchSize, H);
    }

    for (int layerIndex = stage_layer_begin(); layerIndex < stage_layer_end(); ++layerIndex) {
        auto& layer = layers_[static_cast<std::size_t>(layerIndex)];
        ops::rms_norm(ctx, buf_.hidden, *layer.input_ln_weight, cfg_.rms_norm_eps,
                      buf_.normed, batchSize, H);
        forward_proj_batch(layer.qkv_proj, layer.int4_qkv_proj, buf_.normed, buf_.qkv);
        forward_proj_batch(layer.attn_gate_proj, layer.int4_attn_gate_proj, buf_.normed, buf_.attn_gate);

        const ops::DecodeAttnWindow window{layer.sliding ? cfg_.sliding_window : 0, 0, -1};
        const int cacheIndex = layerIndex - stage_layer_begin();
        for (int row = 0; row < batchSize; ++row) {
            auto& session = *sessions[static_cast<size_t>(row)];
            Session::KvLayer& kvLayer = session.kv(static_cast<std::size_t>(cacheIndex));
            Tensor& kCache = kvLayer.k;
            Tensor& vCache = kvLayer.v;
            bf16* qkv_row = buf_.qkv.data_as<bf16>() + static_cast<size_t>(row) * fused_qkv_dim_;
            Tensor q_view = Tensor::view(ctx, qkv_row, {1, static_cast<int64_t>(q_dim_)});
            Tensor k_view = Tensor::view(ctx, qkv_row + q_dim_, {1, static_cast<int64_t>(kv_dim_)});
            Tensor v_view = Tensor::view(ctx, qkv_row + q_dim_ + kv_dim_, {1, static_cast<int64_t>(kv_dim_)});
            const int startPos = positions[static_cast<size_t>(row)];
            Tensor gate_view = row_view(buf_.attn_gate, row, q_dim_);
            Tensor out_view = row_view(buf_.attn_out, row, q_dim_);
            if (kvLayer.ring) {
                const int ringRows = kvLayer.rows;
                const int slot = startPos % ringRows;
                ops::decode_prepare_qkv_partial_ring(
                    ctx, q_view, k_view, v_view, *layer.q_norm_weight,
                    *layer.k_norm_weight, kCache, vCache, startPos, slot,
                    nHeads, nKv, headDim, cfg_.rms_norm_eps, headDim,
                    layer.ropeTheta);
                const int vis = std::min(startPos + 1, kvLayer.window);
                const int firstPos = startPos + 1 - vis;
                static const bool s_direct_ring =
                    aila::env::read_flag("AILA_MUSE_DIRECT_RING_SDPA", true);
                if (s_direct_ring &&
                    (headDim == 32 || headDim == 64 || headDim == 128 || headDim == 256)) {
                    ops::attention_decode_ring_bf16(
                        ctx, q_view, kCache, vCache, out_view, &gate_view,
                        nHeads, nKv, headDim, firstPos, vis, ringRows);
                } else {
                    ensure_ring_scratch(ctx, 2 * kvLayer.window);
                    ring_gather_decode(ctx, buf_.k_ring, kCache, firstPos, vis,
                                       2 * kvLayer.window, kvLayer.window, nKv,
                                       headDim, ringRows);
                    ring_gather_decode(ctx, buf_.v_ring, vCache, firstPos, vis,
                                       2 * kvLayer.window, kvLayer.window, nKv,
                                       headDim, ringRows);
                    const ops::DecodeAttnWindow ringWindow{vis, 0, -1};
                    ops::attention_decode(ctx, q_view, buf_.k_ring, buf_.v_ring,
                                          out_view, buf_.scores_placeholder, nHeads,
                                          nKv, headDim, kvLayer.window + vis,
                                          /*exact_partials_buf=*/nullptr,
                                          /*gate_buf=*/&gate_view, nullptr, 0, nullptr,
                                          0, nullptr, nullptr, &ringWindow);
                }
            } else if (kvLayer.int8_kv) {
                ops::head_rms_norm(ctx, q_view, *layer.q_norm_weight, cfg_.rms_norm_eps,
                                   1, nHeads, headDim);
                ops::head_rms_norm(ctx, k_view, *layer.k_norm_weight, cfg_.rms_norm_eps,
                                   1, nKv, headDim);
                ops::store_global_kv_int8_d128(
                    ctx.queue(),
                    k_view.data_as<bf16>(), v_view.data_as<bf16>(),
                    kCache.data_as<int8_t>(), vCache.data_as<int8_t>(),
                    kvLayer.k_scale.data_as<float>(), kvLayer.v_scale.data_as<float>(),
                    1, startPos, nKv, kvLayer.rows);
                if (verify_attn_partials_rows_ < 1) {
                    const size_t bytes = ops::muse_attn_verify_partials_bytes(16, nHeads, headDim);
                    verify_attn_partials_ = Tensor::allocate(
                        ctx, {static_cast<int64_t>(bytes / sizeof(float))}, aila::DType::f32);
                    verify_attn_partials_rows_ = 16;
                }
                if (!ops::attention_decode_global_int8_d128(
                        ctx.queue(),
                        q_view.data_as<bf16>(),
                        kCache.data_as<int8_t>(), vCache.data_as<int8_t>(),
                        kvLayer.k_scale.data_as<float>(), kvLayer.v_scale.data_as<float>(),
                        gate_view.data_as<bf16>(), out_view.data_as<bf16>(),
                        verify_attn_partials_.data_as<float>(),
                        startPos, nHeads, nKv, kvLayer.rows)) {
                    throw std::runtime_error("attention_decode_global_int8_d128 (batch) failed");
                }
            } else {
                ops::decode_prepare_qkv_partial(ctx, q_view, k_view, v_view,
                                                *layer.q_norm_weight,
                                                *layer.k_norm_weight, kCache, vCache,
                                                startPos, nHeads, nKv, headDim,
                                                cfg_.rms_norm_eps, headDim,
                                                layer.ropeTheta, /*interleaved=*/false);
                ops::attention_decode(ctx, q_view, kCache, vCache, out_view,
                                      buf_.scores_placeholder, nHeads, nKv, headDim,
                                      startPos + 1, /*exact_partials_buf=*/nullptr,
                                      /*gate_buf=*/&gate_view, nullptr, 0, nullptr, 0,
                                      nullptr, nullptr, &window);
            }
        }

        forward_proj_batch(layer.o_proj, layer.int4_o_proj, buf_.attn_out, buf_.proj_out);
        ops::post_norm_residual(ctx, buf_.hidden, buf_.proj_out, *layer.post_attn_ln_weight,
                                cfg_.post_norm_eps, buf_.norm_scratch, batchSize, H);
        ops::rms_norm(ctx, buf_.hidden, *layer.pre_ff_ln_weight, cfg_.rms_norm_eps,
                      buf_.normed, batchSize, H);
        if (layer.int4_gate_up_proj.valid()) {
            // Unfused C1m b256 gate_up (340 GB/s) + split/swiglu beats fused BK=128!
            forward_proj_batch(layer.gate_up_proj, layer.int4_gate_up_proj, buf_.normed, buf_.gate_up);
            ops::split_gate_up(ctx, buf_.gate_up, buf_.gate, buf_.up, batchSize, FF);
            ops::swiglu(ctx, buf_.gate, buf_.up, buf_.gate, batchSize * FF);
        } else if (!layer.gate_up_proj.TryForwardSwiGLU(ctx, buf_.normed, buf_.gate, FF, batchSize)) {
            for (int row = 0; row < batchSize; ++row) {
                auto normalized = row_view(buf_.normed, row, H);
                auto gate = row_view(buf_.gate, row, FF);
                auto gateUp = row_view(buf_.gate_up, row, 2 * FF);
                layer.gate_up_proj.Forward(ctx, linear_scratch_, normalized, gateUp, 1);
                ops::fused_gate_up_swiglu(ctx, gateUp, gate, FF);
            }
        }
        forward_proj_batch(layer.down_proj, layer.int4_down_proj, buf_.gate, buf_.proj_out);
        ops::post_norm_residual(ctx, buf_.hidden, buf_.proj_out, *layer.post_ff_ln_weight,
                                cfg_.post_norm_eps, buf_.norm_scratch, batchSize, H);
    }

    if (emitLogits) {
        ops::rms_norm(ctx, buf_.hidden, *final_norm_weight_, cfg_.rms_norm_eps,
                      buf_.normed, batchSize, H);
        Tensor logits_rows = Tensor::view(
            ctx, buf_.logits.data(),
            {batchSize, static_cast<int64_t>(cfg_.vocab_size)}, aila::DType::bf16);
        run_lm_head(ctx, buf_.normed, logits_rows, batchSize);
        apply_logits_epilogue(ctx, batchSize);
    }
}

Tensor& MuseGlimmerBnb4Backend::ForwardDecodeBatch(
    Context& ctx, const std::vector<Session*>& sessions, const int* deviceTokenIds) {
    if (sessions.empty() || sessions.size() > 16) {
        throw std::invalid_argument(
            "MuseGlimmerBnb4Backend::ForwardDecodeBatch: batch size must be 1..16");
    }
    if (!deviceTokenIds) {
        throw std::invalid_argument(
            "MuseGlimmerBnb4Backend::ForwardDecodeBatch: token IDs must be non-null");
    }
    if (&ctx != context_) {
        throw std::invalid_argument(
            "MuseGlimmerBnb4Backend::ForwardDecodeBatch: context does not match the loaded model");
    }
    if (is_pipeline_stage() && (pp_peers_.empty() || !pp_transport_)) {
        throw std::invalid_argument(
            "MuseGlimmerBnb4Backend::ForwardDecodeBatch: must be called on head stage");
    }

    const int batchSize = static_cast<int>(sessions.size());
    for (int row = 0; row < batchSize; ++row) {
        if (!sessions[static_cast<size_t>(row)]) {
            throw std::invalid_argument(
                "MuseGlimmerBnb4Backend::ForwardDecodeBatch: Session must be non-null");
        }
        ValidateSession(*sessions[static_cast<size_t>(row)]);
        for (int earlier = 0; earlier < row; ++earlier) {
            if (sessions[static_cast<size_t>(earlier)] == sessions[static_cast<size_t>(row)]) {
                throw std::invalid_argument(
                    "MuseGlimmerBnb4Backend::ForwardDecodeBatch: duplicate Session");
            }
        }
        const int pos = sessions[static_cast<size_t>(row)]->CurrentLength();
        if (pos >= sessions[static_cast<size_t>(row)]->Capacity()) {
            throw std::invalid_argument(
                "MuseGlimmerBnb4Backend::ForwardDecodeBatch: context window exceeded");
        }
        for (std::size_t p = 0; p < pp_peers_.size(); ++p) {
            if (p >= sessions[static_cast<size_t>(row)]->peer_sessions_.size() ||
                !sessions[static_cast<size_t>(row)]->peer_sessions_[p]) {
                throw std::invalid_argument(
                    "MuseGlimmerBnb4Backend::ForwardDecodeBatch: missing PP peer session");
            }
            if (sessions[static_cast<size_t>(row)]->peer_sessions_[p]->CurrentLength() != pos) {
                throw std::invalid_argument(
                    "MuseGlimmerBnb4Backend::ForwardDecodeBatch: PP peer session length mismatch");
            }
        }
    }
    if (batchSize == 1) {
        return Forward(ctx, *sessions.front(), deviceTokenIds, 1);
    }

    if (pp_peers_.empty()) {
        run_decode_batch_stage(ctx, sessions, deviceTokenIds, /*inputIsHidden=*/false, /*emitLogits=*/true);
        for (auto* session : sessions) session->advance(1);
    } else {
        const std::size_t hidden_bytes = StageHiddenBytes(batchSize);
        run_decode_batch_stage(ctx, sessions, deviceTokenIds, /*inputIsHidden=*/false, /*emitLogits=*/false);
        Context* cur_ctx = &ctx;
        const void* cur_hidden = StageHiddenData();
        MuseGlimmerBnb4Backend* cur_backend = this;
        std::vector<Session*> peer_sessions(static_cast<std::size_t>(batchSize));
        for (std::size_t p = 0; p < pp_peers_.size(); ++p) {
            auto& peer = pp_peers_[p];
            for (int row = 0; row < batchSize; ++row) {
                peer_sessions[static_cast<std::size_t>(row)] =
                    sessions[static_cast<size_t>(row)]->peer_sessions_[p].get();
            }
            peer.backend->ensure_runtime_buffers(*peer.ctx, batchSize);
            cur_backend->mark_sycl_dirty();
            peer.backend->mark_sycl_dirty();
            pp_transport_->CopyDeviceToDevice(
                *cur_ctx, cur_hidden, *peer.ctx, peer.backend->StageHiddenData(), hidden_bytes);
            const bool is_last = (p + 1 == pp_peers_.size());
            peer.backend->run_decode_batch_stage(
                *peer.ctx, peer_sessions, nullptr, /*inputIsHidden=*/true, /*emitLogits=*/is_last);
            cur_ctx = peer.ctx.get();
            cur_hidden = peer.backend->StageHiddenData();
            cur_backend = peer.backend.get();
        }
        auto& tail = pp_peers_.back();
        const std::size_t logit_bytes =
            static_cast<std::size_t>(batchSize) * static_cast<std::size_t>(cfg_.vocab_size) * sizeof(bf16);
        tail.backend->mark_sycl_dirty();
        mark_sycl_dirty();
        pp_transport_->CopyDeviceToDevice(
            *tail.ctx, tail.backend->StageLogitsData(), ctx, buf_.logits.data(), logit_bytes);
        for (auto* session : sessions) {
            session->advance(1);
            for (std::size_t p = 0; p < pp_peers_.size(); ++p) {
                session->peer_sessions_[p]->advance(1);
            }
        }
    }

    logitsView_ = Tensor::view(
        ctx, buf_.logits.data(),
        {batchSize, static_cast<int64_t>(cfg_.vocab_size)}, aila::DType::bf16);
    return logitsView_;
}

void MuseGlimmerBnb4Backend::ForwardDecodeStage0(
    Context& ctx, const std::vector<Session*>& sessions,
    const int* tokenIdsDevice, const int* hostTokenIds, uint32_t slot) {
    if (!SupportsPipelinePingPong()) {
        throw std::runtime_error("MuseGlimmer PP Ping-Pong requires 2-stage pipeline head");
    }
    const int count = static_cast<int>(sessions.size());
    if (count < 1 || count > 16) {
        throw std::invalid_argument("MuseGlimmer ForwardDecodeStage0: count must be in 1..16");
    }
    for (auto* s : sessions) {
        if (!s || s->peer_sessions_.size() != pp_peers_.size()) {
            throw std::runtime_error("MuseGlimmer ForwardDecodeStage0: peer session mismatch");
        }
        if (s->CurrentLength() >= s->Capacity()) {
            throw std::invalid_argument("MuseGlimmer ForwardDecodeStage0: context window exceeded");
        }
    }
    if (count == 1) {
        ForwardStage(ctx, *sessions[0], tokenIdsDevice, 1,
                     /*input_is_hidden=*/false, /*emit_logits=*/false,
                     /*emit_all_rows_logits=*/false, /*advance_session=*/false,
                     /*explicit_start_pos=*/-1, hostTokenIds);
    } else {
        if (!TryForwardL0BatchStage(ctx, sessions, tokenIdsDevice,
                                    /*inputIsHidden=*/false, /*emitLogits=*/false,
                                    hostTokenIds)) {
            if (hostTokenIds && tokenIdsDevice) {
                ctx.memcpy_h2d(const_cast<int*>(tokenIdsDevice), hostTokenIds,
                               static_cast<size_t>(count) * sizeof(int));
            }
            run_decode_batch_stage(ctx, sessions, tokenIdsDevice,
                                   /*inputIsHidden=*/false, /*emitLogits=*/false,
                                   hostTokenIds);
        }
    }
    const std::size_t hidden_bytes = StageHiddenBytes(count);
    aila::multigpu::TransferMeta meta{};
    meta.rows = count;
    meta.hidden_bytes = hidden_bytes;
    pp_transport_->Send(0, slot, ctx, buf_.hidden.data(), hidden_bytes, nullptr, 0, meta);
    for (auto* s : sessions) s->advance(1);
}

Tensor& MuseGlimmerBnb4Backend::ForwardDecodeStageTail(
    const std::vector<Session*>& sessions, uint32_t slot,
    int* outL0ArgmaxRows, std::array<aurex::ArgmaxMarginResult, 4>* outL0Argmax) {
    (void)outL0Argmax;
    if (!SupportsPipelinePingPong()) {
        throw std::runtime_error("MuseGlimmer PP Ping-Pong requires 2-stage pipeline head");
    }
    const int count = static_cast<int>(sessions.size());
    if (count < 1 || count > 16) {
        throw std::invalid_argument("MuseGlimmer ForwardDecodeStageTail: count must be in 1..16");
    }
    auto& tail = pp_peers_.back();
    std::vector<Session*> peer_sessions;
    peer_sessions.reserve(sessions.size());
    for (auto* s : sessions) {
        if (!s || s->peer_sessions_.empty() || !s->peer_sessions_.back()) {
            throw std::runtime_error("MuseGlimmer ForwardDecodeStageTail: missing peer session");
        }
        peer_sessions.push_back(s->peer_sessions_.back().get());
    }
    const std::size_t hidden_bytes = StageHiddenBytes(count);
    tail.backend->ensure_runtime_buffers(*tail.ctx, count);
    (void)pp_transport_->Recv(0, slot, *tail.ctx, tail.backend->StageHiddenData(),
                              hidden_bytes, nullptr, 0);

    if (count == 1) {
        tail.backend->ForwardStage(*tail.ctx, *peer_sessions[0], nullptr, 1,
                                   /*input_is_hidden=*/true, /*emit_logits=*/true,
                                   /*emit_all_rows_logits=*/false, /*advance_session=*/false,
                                   /*explicit_start_pos=*/-1);
    } else {
        tail.backend->run_decode_batch_stage(*tail.ctx, peer_sessions, nullptr,
                                             /*inputIsHidden=*/true, /*emitLogits=*/true);
    }
    for (auto* ps : peer_sessions) ps->advance(1);
    if (outL0ArgmaxRows) *outL0ArgmaxRows = 0;
    tail.backend->logitsView_ = Tensor::view(
        *tail.ctx, tail.backend->buf_.logits.data(),
        {count, static_cast<int64_t>(cfg_.vocab_size)}, aila::DType::bf16);
    return tail.backend->logitsView_;
}

void MuseGlimmerBnb4Backend::ForwardVerifyStage0(
    Context& ctx, Session& session,
    const int* tokenIdsDevice, const int* hostTokenIds,
    int count, uint32_t slot,
    const void* auxSrcDev, size_t auxBytes,
    const ops::MuseTreeVerifyCtrl* treeCtrl) {
    if (!SupportsPipelinePingPong()) {
        throw std::runtime_error("MuseGlimmer PP Spec Ping-Pong requires 2-stage pipeline head");
    }
    if (count < 2 || count > 16) {
        throw std::invalid_argument("MuseGlimmer ForwardVerifyStage0: count must be in 2..16");
    }
    if (session.peer_sessions_.size() != pp_peers_.size()) {
        throw std::runtime_error("MuseGlimmer ForwardVerifyStage0: peer session mismatch");
    }
    if (session.CurrentLength() + count > session.Capacity()) {
        throw std::invalid_argument("MuseGlimmer ForwardVerifyStage0: context window exceeded");
    }
    const int head_start = session.CurrentLength();
    struct TreeGuard { const ops::MuseTreeVerifyCtrl** p; ~TreeGuard() { *p = nullptr; } } tg{&pending_tree_ctrl_};
    pending_tree_ctrl_ = (treeCtrl && treeCtrl->active) ? treeCtrl : nullptr;
    ForwardStage(ctx, session, tokenIdsDevice, count,
                 /*input_is_hidden=*/false,
                 /*emit_logits=*/false,
                 /*emit_all_rows_logits=*/false,
                 /*advance_session=*/false,
                 /*explicit_start_pos=*/head_start,
                 hostTokenIds);
    const std::size_t hidden_bytes = StageHiddenBytes(count);
    aila::multigpu::TransferMeta meta{};
    meta.rows = count;
    meta.start_pos = head_start;
    meta.hidden_bytes = hidden_bytes;
    meta.aux_bytes = auxBytes;
    meta.sequence_id = static_cast<uint64_t>(head_start);
    // Send uses ctx.queue().memcpy; mark_sycl_dirty ensures next L0 replay drains ctx.queue().
    mark_sycl_dirty();
    pp_transport_->Send(0, slot, ctx, buf_.hidden.data(), hidden_bytes,
                        auxSrcDev, auxBytes, meta);
    session.advance(count);
}

Tensor& MuseGlimmerBnb4Backend::ForwardVerifyStageTail(
    Session& session, int count, uint32_t slot,
    void* auxDstDev, size_t auxDstCap,
    const ops::MuseTreeVerifyCtrl* treeCtrl) {
    if (!SupportsPipelinePingPong()) {
        throw std::runtime_error("MuseGlimmer PP Spec Ping-Pong requires 2-stage pipeline head");
    }
    if (count < 2 || count > 16) {
        throw std::invalid_argument("MuseGlimmer ForwardVerifyStageTail: count must be in 2..16");
    }
    if (session.peer_sessions_.empty() || !session.peer_sessions_.back()) {
        throw std::runtime_error("MuseGlimmer ForwardVerifyStageTail: missing peer session");
    }
    auto& tail = pp_peers_.back();
    Session& peer_sess = *session.peer_sessions_.back();
    if (peer_sess.CurrentLength() + count > peer_sess.Capacity()) {
        throw std::invalid_argument("MuseGlimmer ForwardVerifyStageTail: context window exceeded");
    }
    const int scratch_rows = std::min(count, prefill_row_chunk_cap());
    const std::size_t hidden_bytes = StageHiddenBytes(count);
    tail.backend->ensure_runtime_buffers(*tail.ctx, count, scratch_rows);
    tail.backend->ensure_verify_logits(*tail.ctx, count);
    (void)pp_transport_->Recv(0, slot, *tail.ctx, tail.backend->StageHiddenData(),
                              hidden_bytes, auxDstDev, auxDstCap);
    // Recv wrote via tail.ctx->queue().memcpy; L0 verify must drain it before reading hidden.
    tail.backend->mark_sycl_dirty();
    const int tail_start = peer_sess.CurrentLength();
    struct TreeGuard { const ops::MuseTreeVerifyCtrl** p; ~TreeGuard() { *p = nullptr; } } tg{&tail.backend->pending_tree_ctrl_};
    tail.backend->pending_tree_ctrl_ = (treeCtrl && treeCtrl->active) ? treeCtrl : nullptr;
    tail.backend->ForwardStage(*tail.ctx, peer_sess, nullptr, count,
                               /*input_is_hidden=*/true,
                               /*emit_logits=*/true,
                               /*emit_all_rows_logits=*/true,
                               /*advance_session=*/false,
                               /*explicit_start_pos=*/tail_start);
    peer_sess.advance(count);
    tail.backend->verifyLogitsView_ = Tensor::view(
        *tail.ctx, tail.backend->verify_logits_bf16_.data_as<bf16>(),
        {count, static_cast<int64_t>(cfg_.vocab_size)});
    return tail.backend->verifyLogitsView_;
}

bool MuseGlimmerBnb4Backend::SupportsVerifyBatch() const noexcept {
    static const bool s_vb_en = aila::env::read_flag("AILA_MUSE_VERIFY_BATCH", true);
    return s_vb_en && SupportsPipelinePingPong() && is_int4sym_ && embed_host_.valid() &&
           cfg_.head_dim == 128 && cfg_.num_attention_heads == 16 * cfg_.num_key_value_heads;
}

void MuseGlimmerBnb4Backend::run_verify_batch_stage(
    Context& ctx, const std::vector<Session*>& sessions, const std::vector<int>& counts,
    const int* host_token_ids, bool input_is_hidden, bool emit_logits,
    const MuseVerifyTreeMeta* tree_meta) {
    const int c = static_cast<int>(sessions.size());
    if (c < 2 || c > 4 || static_cast<int>(counts.size()) != c) {
        throw std::invalid_argument("MuseGlimmer verify batch: sessions/counts size must be in 2..4");
    }
    int total_rows = 0;
    std::array<int, 4> positions{};
    for (int s = 0; s < c; ++s) {
        ValidateSession(*sessions[static_cast<size_t>(s)]);
        const int cnt = counts[static_cast<size_t>(s)];
        if (cnt < 2 || cnt > 16) {
            throw std::invalid_argument("MuseGlimmer verify batch: each count must be in 2..16");
        }
        const int start_pos = sessions[static_cast<size_t>(s)]->CurrentLength();
        if (cnt > sessions[static_cast<size_t>(s)]->Capacity() - start_pos) {
            throw std::invalid_argument("MuseGlimmer verify batch: context window exceeded");
        }
        positions[static_cast<size_t>(s)] = start_pos;
        total_rows += cnt;
    }
    if (total_rows > 64) {
        throw std::invalid_argument("MuseGlimmer verify batch: total rows exceeds 64");
    }
    const bool dflash_capture = dflash2_capture_.aux_hidden_concat_dev &&
                                dflash2_capture_.capture_layer_indices;
    if (dflash_capture && dflash2_capture_.aux_row_offset + total_rows > dflash2_capture_.aux_max_rows) {
        throw std::invalid_argument("MuseGlimmer verify batch: DFlash2 aux buffer too small");
    }
    if (emit_logits && !final_norm_weight_) {
        throw std::logic_error("MuseGlimmer verify batch: missing final norm");
    }

    ensure_runtime_buffers(ctx, total_rows, total_rows);
    mark_sycl_dirty();

    const int H = hidden_size_;
    const int V = cfg_.vocab_size;
    const int FF = ff_dim_;
    const int headDim = cfg_.head_dim;
    const int nHeads = cfg_.num_attention_heads;
    const int nKv = cfg_.num_key_value_heads;

    if (!input_is_hidden) {
        if (!host_token_ids || !embed_host_.valid()) {
            throw std::invalid_argument("MuseGlimmer verify batch: host_token_ids and host embed required");
        }
        const size_t row_bytes = static_cast<size_t>(H) * sizeof(bf16);
        const int64_t vocab_rows = embed_host_.shape[0];
        bf16* dst_base = buf_.normed.data_as<bf16>();
        for (int off = 0; off < total_rows; off += embed_host_cap_) {
            if (embed_h2d_event_ != sycl::event{}) embed_h2d_event_.wait();
            const int chunk = std::min(embed_host_cap_, total_rows - off);
            for (int t = 0; t < chunk; ++t) {
                const int id = host_token_ids[off + t];
                if (id < 0 || id >= vocab_rows) {
                    throw std::runtime_error("MuseGlimmer verify batch: token id outside vocab");
                }
                std::memcpy(embed_host_rows_ + static_cast<size_t>(t) * row_bytes,
                            embed_host_.ptr + static_cast<size_t>(id) * row_bytes,
                            row_bytes);
            }
            embed_h2d_event_ = ctx.memcpy_h2d_async(
                dst_base + static_cast<size_t>(off) * static_cast<size_t>(H),
                embed_host_rows_, static_cast<size_t>(chunk) * row_bytes);
        }
        ops::rms_norm_unweighted(ctx, buf_.normed, cfg_.rms_norm_eps, buf_.hidden, total_rows, H);
    }

    if (!w4a8_scratch_) w4a8_scratch_ = std::make_unique<aila::muse::W4A8Scratch>();
    auto forward_proj_vb = [&](MuseGlimmerLayer::Int4SymProj& p,
                               Tensor& in, Tensor& out,
                               bool reuse_q_src = false) {
        if (!aila::muse::try_w4a8_int4sym_gemm(
                ctx, *w4a8_scratch_, in, p.packed, p.scales, out,
                total_rows, p.out_features, p.in_features, p.group_size,
                reuse_q_src, /*min_rows=*/16)) {
            const auto w_v = aurex::TensorView::make_2d(
                p.packed.data(), p.out_features, p.in_features / 2, aurex::DType::U8);
            const auto s_v = aurex::TensorView::make_2d(
                p.scales.data(), p.out_features, p.in_features / p.group_size,
                p.scales.dtype() == aila::DType::bf16 ? aurex::DType::BF16 : aurex::DType::F32);
            const auto x_v = aurex::TensorView::make_2d(in.data(), total_rows, p.in_features, aurex::DType::BF16);
            const auto y_v = aurex::TensorView::make_2d(out.data(), total_rows, p.out_features, aurex::DType::BF16);
            aurex::gemm_int4_bf16(ctx.aurex(), x_v, w_v, s_v, y_v, p.group_size, p.s4_ba);
        }
    };

    static const bool s_fused_norm = aila::env::read_flag("AILA_MUSE_FUSED_NORM", true);
    static const bool s_vb_fused_swiglu = aila::env::read_flag("AILA_MUSE_VB_FUSED_SWIGLU", true);
    static const bool s_fused_prep = aila::env::read_flag("AILA_MUSE_FUSED_PREFILL_PREP", true);
    static const bool s_vb_batch_attn = aila::env::read_flag("AILA_MUSE_VB_BATCH_ATTN", true);
    static const bool s_vb_lprof = aila::env::read_flag("AILA_MUSE_VB_LAYER_PROF", false);
    using VbClk = std::chrono::steady_clock;
    auto vb_ms = [](VbClk::time_point a, VbClk::time_point b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };
    double lp[9]{}; // 0:norm 1:qkv 2:gate 3:attn 4:o_proj 5:mlp_gu 6:mlp_down 7:tap 8:lm_head
    VbClk::time_point lt0{}, lt1{};
    auto lp_mark = [&](int slot_idx) {
        if (!s_vb_lprof) return;
        ctx.synchronize();
        lt1 = VbClk::now();
        if (slot_idx >= 0) lp[slot_idx] += vb_ms(lt0, lt1);
        lt0 = lt1;
    };

    const int want_part_rows = std::max(16, total_rows);
    if (verify_attn_partials_rows_ < want_part_rows) {
        const size_t bytes = ops::muse_attn_verify_partials_bytes(want_part_rows, nHeads, headDim);
        verify_attn_partials_ = Tensor::allocate(
            ctx, {static_cast<int64_t>(bytes / sizeof(float))}, aila::DType::f32);
        verify_attn_partials_rows_ = want_part_rows;
    }

    const int l_begin = stage_layer_begin();
    const int l_end = stage_layer_end();
    bool prev_qkv_q_ready = false;
    if (s_vb_lprof) { ctx.synchronize(); lt0 = VbClk::now(); }
    for (int layerIndex = l_begin; layerIndex < l_end; ++layerIndex) {
        auto& layer = layers_[static_cast<std::size_t>(layerIndex)];
        const bool can_fused_norm = s_fused_norm &&
                                    layer.post_attn_ln_weight && layer.pre_ff_ln_weight &&
                                    layer.post_ff_ln_weight;
        const bool skip_in = can_fused_norm && (layerIndex > l_begin);
        if (!skip_in) {
            ops::rms_norm(ctx, buf_.hidden, *layer.input_ln_weight, cfg_.rms_norm_eps,
                          buf_.normed, total_rows, H);
            prev_qkv_q_ready = false;
        }
        lp_mark(0);

        // 1. QKV + attn_gate (Aurex native W4A8, sharing single BF16->S8 quantization across both).
        forward_proj_vb(layer.int4_qkv_proj, buf_.normed, buf_.qkv, /*reuse=*/prev_qkv_q_ready);
        lp_mark(1);
        forward_proj_vb(layer.int4_attn_gate_proj, buf_.normed, buf_.attn_gate, /*reuse=*/true);
        lp_mark(2);

        // 2. Batched QK-norm + RoPE + KV write + verify GQA-16 attention (Stage 2G: 3 launches/layer!).
        const int cacheIndex = layerIndex - l_begin;
        bool batch_attn_done = false;
        if (s_vb_batch_attn && s_fused_prep && c >= 2 && c <= 4 && headDim == 128 && nHeads == nKv * 16) {
            bool all_ring = true, all_int8 = true, all_lin_bf16 = true;
            int max_rows = 0, common_window = -1, row_off_b = 0;
            ops::MuseVerifyBatchBf16Slots bf16_slots{};
            ops::MuseVerifyBatchInt8Slots i8_slots{};
            if (tree_meta && tree_meta->active) {
                bf16_slots.use_tree = true;
                i8_slots.use_tree = true;
                for (int s = 0; s < c; ++s) {
                    const int cnt = counts[static_cast<size_t>(s)];
                    for (int r = 0; r < cnt; ++r) {
                        bf16_slots.tree_depth[s][r] = tree_meta->depth[s][r];
                        bf16_slots.tree_anc_mask[s][r] = tree_meta->anc_mask[s][r];
                        i8_slots.tree_anc_mask[s][r] = tree_meta->anc_mask[s][r];
                    }
                }
            }
            for (int s = 0; s < c; ++s) {
                const int cnt = counts[static_cast<size_t>(s)];
                const int sp = positions[static_cast<size_t>(s)];
                auto& kvL = sessions[static_cast<size_t>(s)]->kv(static_cast<std::size_t>(cacheIndex));
                max_rows = std::max(max_rows, cnt);
                if (s == 0) common_window = kvL.window;
                else if (kvL.window != common_window) { all_ring = false; }
                if (!kvL.ring || kvL.int8_kv || cnt > kvL.rows || (kvL.window > 0 && cnt > kvL.window)) {
                    all_ring = false;
                }
                if (kvL.ring || !kvL.int8_kv || layer.ropeTheta > 0.0f || sp + cnt > kvL.rows) {
                    all_int8 = false;
                }
                if (kvL.ring || kvL.int8_kv || sp + cnt > kvL.rows) {
                    all_lin_bf16 = false;
                }
                bf16_slots.k_cache[s] = kvL.k.data_as<bf16>();
                bf16_slots.v_cache[s] = kvL.v.data_as<bf16>();
                bf16_slots.start_pos[s] = sp;
                bf16_slots.rows[s] = cnt;
                bf16_slots.cache_rows[s] = kvL.rows;
                bf16_slots.q_row_off[s] = row_off_b;

                i8_slots.k_i8[s] = kvL.k.data_as<int8_t>();
                i8_slots.v_i8[s] = kvL.v.data_as<int8_t>();
                i8_slots.k_scale[s] = kvL.k_scale.data_as<float>();
                i8_slots.v_scale[s] = kvL.v_scale.data_as<float>();
                i8_slots.start_pos[s] = sp;
                i8_slots.rows[s] = cnt;
                i8_slots.cache_rows[s] = kvL.rows;
                i8_slots.q_row_off[s] = row_off_b;
                row_off_b += cnt;
            }
            if (max_rows >= 2 && max_rows <= 16) {
                if (all_ring || all_lin_bf16) {
                    const bool is_ring = all_ring;
                    const int eff_win = is_ring ? common_window : (layer.sliding ? cfg_.sliding_window : 0);
                    if (ops::prepare_qkv_batch_d128_bf16(
                            ctx.queue(), buf_.qkv.data_as<bf16>(), buf_.q.data_as<bf16>(),
                            layer.q_norm_weight->data_as<bf16>(), layer.k_norm_weight->data_as<bf16>(),
                            bf16_slots, c, max_rows, nHeads, nKv, is_ring, cfg_.rms_norm_eps, layer.ropeTheta) &&
                        ops::attention_verify_gqa16_batch_bf16(
                            ctx.queue(), buf_.q.data_as<bf16>(), buf_.attn_gate.data_as<bf16>(),
                            buf_.attn_out.data_as<bf16>(), verify_attn_partials_.data_as<float>(),
                            total_rows, max_rows, bf16_slots, c, nHeads, nKv, headDim, eff_win, is_ring)) {
                        batch_attn_done = true;
                    }
                } else if (all_int8) {
                    if (ops::prepare_qkv_batch_global_int8_d128(
                            ctx.queue(), buf_.qkv.data_as<bf16>(), buf_.q.data_as<bf16>(),
                            layer.q_norm_weight->data_as<bf16>(), layer.k_norm_weight->data_as<bf16>(),
                            i8_slots, c, max_rows, nHeads, nKv, cfg_.rms_norm_eps) &&
                        ops::attention_verify_global_int8_batch_d128(
                            ctx.queue(), buf_.q.data_as<bf16>(), buf_.attn_gate.data_as<bf16>(),
                            buf_.attn_out.data_as<bf16>(), verify_attn_partials_.data_as<float>(),
                            total_rows, max_rows, i8_slots, c, nHeads, nKv)) {
                        batch_attn_done = true;
                    }
                }
            }
        }
        if (!batch_attn_done && tree_meta && tree_meta->active) {
            throw std::runtime_error(
                "MuseGlimmer verify batch: tree attention requires batched attention kernel path");
        }
        int row_off = 0;
        for (int s = 0; !batch_attn_done && s < c; ++s) {
            const int cnt = counts[static_cast<size_t>(s)];
            const int start_pos = positions[static_cast<size_t>(s)];
            auto& sess = *sessions[static_cast<size_t>(s)];
            Session::KvLayer& kvLayer = sess.kv(static_cast<std::size_t>(cacheIndex));
            Tensor& k_cache = kvLayer.k;
            Tensor& v_cache = kvLayer.v;
            const int cacheCapacity = kvLayer.rows;
            const bool ringLayer = kvLayer.ring;
            const int window = kvLayer.window;

            bf16* qkv_p = buf_.qkv.data_as<bf16>() + static_cast<size_t>(row_off) * fused_qkv_dim_;
            bf16* q_p = buf_.q.data_as<bf16>() + static_cast<size_t>(row_off) * q_dim_;
            bf16* k_p = buf_.k.data_as<bf16>() + static_cast<size_t>(row_off) * kv_dim_;
            bf16* v_p = buf_.v.data_as<bf16>() + static_cast<size_t>(row_off) * kv_dim_;
            bf16* gate_p = buf_.attn_gate.data_as<bf16>() + static_cast<size_t>(row_off) * q_dim_;
            bf16* out_p = buf_.attn_out.data_as<bf16>() + static_cast<size_t>(row_off) * q_dim_;

            Tensor qkv_s = Tensor::view(ctx, qkv_p, {cnt, static_cast<int64_t>(fused_qkv_dim_)});
            Tensor q_s = Tensor::view(ctx, q_p, {cnt, static_cast<int64_t>(q_dim_)});
            Tensor k_s = Tensor::view(ctx, k_p, {cnt, static_cast<int64_t>(kv_dim_)});
            Tensor v_s = Tensor::view(ctx, v_p, {cnt, static_cast<int64_t>(kv_dim_)});

            const bool can_direct_kv = s_fused_prep && !kvLayer.int8_kv &&
                ((!ringLayer && start_pos + cnt <= cacheCapacity) ||
                 (ringLayer && cnt <= cacheCapacity && (window <= 0 || cnt <= window)));
            bool kv_stored = false;
            if (can_direct_kv) {
                kv_stored = ops::prepare_qkv_d128_bf16(
                    ctx.queue(), qkv_p, q_p,
                    layer.q_norm_weight->data_as<bf16>(), layer.k_norm_weight->data_as<bf16>(),
                    k_cache.data_as<bf16>(), v_cache.data_as<bf16>(),
                    cnt, start_pos, nHeads, nKv, cacheCapacity, ringLayer,
                    cfg_.rms_norm_eps, layer.ropeTheta);
            }
            if (!kv_stored) {
                ops::split_qkv(ctx, qkv_s, q_s, k_s, v_s, cnt, q_dim_, kv_dim_);
                ops::head_rms_norm(ctx, q_s, *layer.q_norm_weight, cfg_.rms_norm_eps, cnt, nHeads, headDim);
                ops::head_rms_norm(ctx, k_s, *layer.k_norm_weight, cfg_.rms_norm_eps, cnt, nKv, headDim);
                ops::apply_rope_partial(ctx, q_s, k_s, cnt, start_pos, nHeads, nKv,
                                        headDim, headDim, layer.ropeTheta, /*interleaved=*/false);
            }

            if (ringLayer) {
                if (!kv_stored) {
                    ring_store_rows(ctx, k_s, k_cache, cnt, start_pos, nKv, headDim, cacheCapacity);
                    ring_store_rows(ctx, v_s, v_cache, cnt, start_pos, nKv, headDim, cacheCapacity);
                }
                ops::attention_verify_gqa16_bf16(
                    ctx.queue(), q_p, k_cache.data_as<bf16>(), v_cache.data_as<bf16>(),
                    gate_p, out_p, verify_attn_partials_.data_as<float>(),
                    cnt, start_pos, nHeads, nKv, headDim, cacheCapacity, window, /*is_ring=*/true);
            } else if (kvLayer.int8_kv) {
                ops::store_global_kv_int8_d128(
                    ctx.queue(), k_p, v_p,
                    k_cache.data_as<int8_t>(), v_cache.data_as<int8_t>(),
                    kvLayer.k_scale.data_as<float>(), kvLayer.v_scale.data_as<float>(),
                    cnt, start_pos, nKv, cacheCapacity);
                if (!ops::attention_verify_global_int8_d128(
                        ctx.queue(), q_p,
                        k_cache.data_as<int8_t>(), v_cache.data_as<int8_t>(),
                        kvLayer.k_scale.data_as<float>(), kvLayer.v_scale.data_as<float>(),
                        gate_p, out_p, verify_attn_partials_.data_as<float>(),
                        cnt, start_pos, nHeads, nKv, cacheCapacity)) {
                    throw std::runtime_error("MuseGlimmer verify batch: attention_verify_global_int8_d128 failed");
                }
            } else {
                if (!kv_stored) {
                    ops::copy_to_cache(ctx, k_s, k_cache, cnt, start_pos, nKv, headDim, cacheCapacity);
                    ops::copy_to_cache(ctx, v_s, v_cache, cnt, start_pos, nKv, headDim, cacheCapacity);
                }
                ops::attention_verify_gqa16_bf16(
                    ctx.queue(), q_p, k_cache.data_as<bf16>(), v_cache.data_as<bf16>(),
                    gate_p, out_p, verify_attn_partials_.data_as<float>(),
                    cnt, start_pos, nHeads, nKv, headDim, cacheCapacity,
                    layer.sliding ? cfg_.sliding_window : 0, /*is_ring=*/false);
            }
            row_off += cnt;
        }
        lp_mark(3);

        // 3. o_proj + fused post_attn_norm / pre_ff_norm.
        forward_proj_vb(layer.int4_o_proj, buf_.attn_out, buf_.proj_out, /*reuse=*/false);
        lp_mark(4);
        bool vb_gu_q_ready = false;
        if (can_fused_norm && s_vb_fused_swiglu) {
            const auto& gu = layer.int4_gate_up_proj;
            const int sw_min = aila::muse::w4a8_int4sym_swiglu_min_rows(81);
            const bool gu_w4a8_ok =
                gu.valid() && total_rows >= sw_min && gu.group_size == 64 &&
                gu.in_features == H && (H % 64) == 0 &&
                (gu.scales.dtype() == aila::DType::bf16 || gu.scales.dtype() == aila::DType::f32);
            if (gu_w4a8_ok) {
                int8_t* s8_ptr = nullptr;
                float* sc_ptr = nullptr;
                if (aila::muse::prepare_w4a8_quant_buffers(ctx, *w4a8_scratch_, total_rows, H, s8_ptr, sc_ptr) &&
                    ops::post_norm_residual_and_rmsnorm_quant_s8_rows_bf16(
                        ctx.queue(),
                        buf_.hidden.data_as<bf16>(), buf_.proj_out.data_as<bf16>(),
                        layer.post_attn_ln_weight->data_as<bf16>(),
                        layer.pre_ff_ln_weight->data_as<bf16>(),
                        /*norm_out=*/nullptr, s8_ptr, sc_ptr,
                        total_rows, H, cfg_.post_norm_eps, cfg_.rms_norm_eps)) {
                    aila::muse::mark_w4a8_quantized(*w4a8_scratch_, buf_.normed.data(), total_rows, H);
                    vb_gu_q_ready = true;
                }
            }
        }
        if (!vb_gu_q_ready &&
            (!can_fused_norm ||
             !ops::post_norm_residual_and_rmsnorm_rows_bf16(
                 ctx.queue(),
                 buf_.hidden.data_as<bf16>(), buf_.proj_out.data_as<bf16>(),
                 layer.post_attn_ln_weight->data_as<bf16>(),
                 layer.pre_ff_ln_weight->data_as<bf16>(),
                 buf_.normed.data_as<bf16>(),
                 total_rows, H, cfg_.post_norm_eps, cfg_.rms_norm_eps))) {
            ops::post_norm_residual(ctx, buf_.hidden, buf_.proj_out, *layer.post_attn_ln_weight,
                                    cfg_.post_norm_eps, buf_.norm_scratch, total_rows, H);
            ops::rms_norm(ctx, buf_.hidden, *layer.pre_ff_ln_weight, cfg_.rms_norm_eps,
                          buf_.normed, total_rows, H);
        }
        lp_mark(0);

        // 4-5. Fused Gate+Up+SwiGLU (W4A8 at M>=sw_min, Aurex fused W4A16 otherwise) -> mlp_down.
        bool swiglu_done = false;
        if (s_vb_fused_swiglu) {
            const auto& gu = layer.int4_gate_up_proj;
            swiglu_done = aila::muse::try_w4a8_int4sym_gate_up_swiglu(
                ctx, *w4a8_scratch_, buf_.normed, gu.packed, gu.scales,
                buf_.gate, total_rows, FF, H, gu.group_size,
                /*reuse_quantized_src=*/vb_gu_q_ready, /*min_rows=*/81);
            if (!swiglu_done && gu.group_size == 64 &&
                (gu.out_features % 256) == 0 && (gu.in_features % 64) == 0 &&
                (reinterpret_cast<std::uintptr_t>(buf_.normed.data()) & 63u) == 0 &&
                (reinterpret_cast<std::uintptr_t>(gu.packed.data()) & 31u) == 0 &&
                (reinterpret_cast<std::uintptr_t>(buf_.gate.data()) & 31u) == 0) {
                const auto w_v = aurex::TensorView::make_2d(
                    const_cast<void*>(gu.packed.data()), gu.out_features, gu.in_features / 2, aurex::DType::U8);
                const auto s_v = aurex::TensorView::make_2d(
                    const_cast<void*>(gu.scales.data()), gu.out_features, gu.in_features / gu.group_size,
                    gu.scales.dtype() == aila::DType::bf16 ? aurex::DType::BF16 : aurex::DType::F32);
                const auto x_v = aurex::TensorView::make_2d(buf_.normed.data(), total_rows, H, aurex::DType::BF16);
                const auto y_v = aurex::TensorView::make_2d(buf_.gate.data(), total_rows, FF, aurex::DType::BF16);
                aurex::gemm_int4_gate_up_swiglu_bf16(ctx.aurex(), x_v, w_v, s_v, y_v, gu.group_size, gu.s4_ba);
                swiglu_done = true;
            }
        }
        if (!swiglu_done) {
            forward_proj_vb(layer.int4_gate_up_proj, buf_.normed, buf_.gate_up, /*reuse=*/false);
            ops::split_gate_up(ctx, buf_.gate_up, buf_.gate, buf_.up, total_rows, FF);
            ops::swiglu(ctx, buf_.gate, buf_.up, buf_.gate, total_rows * FF);
        }
        lp_mark(5);
        // W4A8 64x128 Split-K=4 beats W4A16 by >2x on FF=19968 for M>=17 (keep W4A16 for M<=16).
        static const int s_w4a8_down_min_m = std::max(
            1, aila::env::read_int_raw("AILA_MUSE_W4A8_DOWN_MIN_M", 17));
        if (total_rows < s_w4a8_down_min_m && layer.int4_down_proj.in_features >= 16384) {
            auto& dn = layer.int4_down_proj;
            const auto w_v = aurex::TensorView::make_2d(
                dn.packed.data(), dn.out_features, dn.in_features / 2, aurex::DType::U8);
            const auto s_v = aurex::TensorView::make_2d(
                dn.scales.data(), dn.out_features, dn.in_features / dn.group_size,
                dn.scales.dtype() == aila::DType::bf16 ? aurex::DType::BF16 : aurex::DType::F32);
            const auto x_v = aurex::TensorView::make_2d(buf_.gate.data(), total_rows, dn.in_features, aurex::DType::BF16);
            const auto y_v = aurex::TensorView::make_2d(buf_.proj_out.data(), total_rows, dn.out_features, aurex::DType::BF16);
            aurex::gemm_int4_bf16(ctx.aurex(), x_v, w_v, s_v, y_v, dn.group_size, dn.s4_ba);
        } else {
            forward_proj_vb(layer.int4_down_proj, buf_.gate, buf_.proj_out, /*reuse=*/false);
        }
        lp_mark(6);

        // 6. post_ff_norm + residual (+ fused next input_ln_weight [+ INT8 quant for next QKV/gate]).
        const bool has_next = (layerIndex + 1 < l_end);
        const Tensor* next_in_ln =
            (can_fused_norm && has_next) ? layers_[static_cast<size_t>(layerIndex + 1)].input_ln_weight : nullptr;
        prev_qkv_q_ready = false;
        if (can_fused_norm && next_in_ln) {
            const auto& nqkv = layers_[static_cast<std::size_t>(layerIndex + 1)].int4_qkv_proj;
            const bool nqkv_w4a8_ok =
                nqkv.valid() && total_rows >= 16 && nqkv.group_size == 64 &&
                nqkv.in_features == H && (H % 64) == 0 &&
                (nqkv.scales.dtype() == aila::DType::bf16 || nqkv.scales.dtype() == aila::DType::f32);
            if (nqkv_w4a8_ok) {
                int8_t* s8_ptr = nullptr;
                float* sc_ptr = nullptr;
                if (aila::muse::prepare_w4a8_quant_buffers(ctx, *w4a8_scratch_, total_rows, H, s8_ptr, sc_ptr) &&
                    ops::post_norm_residual_and_rmsnorm_quant_s8_rows_bf16(
                        ctx.queue(),
                        buf_.hidden.data_as<bf16>(), buf_.proj_out.data_as<bf16>(),
                        layer.post_ff_ln_weight->data_as<bf16>(),
                        next_in_ln->data_as<bf16>(),
                        /*norm_out=*/nullptr, s8_ptr, sc_ptr,
                        total_rows, H, cfg_.post_norm_eps, cfg_.rms_norm_eps)) {
                    aila::muse::mark_w4a8_quantized(*w4a8_scratch_, buf_.normed.data(), total_rows, H);
                    prev_qkv_q_ready = true;
                }
            }
        }
        const bool fused_post_ff =
            prev_qkv_q_ready ||
            (can_fused_norm &&
             (next_in_ln
                  ? ops::post_norm_residual_and_rmsnorm_rows_bf16(
                        ctx.queue(),
                        buf_.hidden.data_as<bf16>(), buf_.proj_out.data_as<bf16>(),
                        layer.post_ff_ln_weight->data_as<bf16>(),
                        next_in_ln->data_as<bf16>(),
                        buf_.normed.data_as<bf16>(),
                        total_rows, H, cfg_.post_norm_eps, cfg_.rms_norm_eps)
                  : ops::post_norm_residual_rows_bf16(
                        ctx.queue(),
                        buf_.hidden.data_as<bf16>(), buf_.proj_out.data_as<bf16>(),
                        layer.post_ff_ln_weight->data_as<bf16>(),
                        total_rows, H, cfg_.post_norm_eps)));
        if (!fused_post_ff) {
            ops::post_norm_residual(ctx, buf_.hidden, buf_.proj_out, *layer.post_ff_ln_weight,
                                    cfg_.post_norm_eps, buf_.norm_scratch, total_rows, H);
        }
        lp_mark(0);

        // 7. DFlash-2 aux tap capture over all total_rows.
        if (dflash_capture) {
            const auto& caps = *dflash2_capture_.capture_layer_indices;
            for (int tap = 0; tap < static_cast<int>(caps.size()); ++tap) {
                if (caps[static_cast<size_t>(tap)] == layerIndex + 1) {
                    bf16* tap_dst = dflash2_capture_.aux_hidden_concat_dev +
                        static_cast<size_t>(dflash2_capture_.aux_row_offset) *
                            static_cast<size_t>(caps.size()) * static_cast<size_t>(H);
                    ops::dflash2_scatter_tap_bf16(
                        ctx, buf_.hidden.data_as<bf16>(), tap_dst,
                        total_rows, H, static_cast<int>(caps.size()), tap);
                    break;
                }
            }
        }
        lp_mark(7);
    }

    if (emit_logits) {
        ops::rms_norm(ctx, buf_.hidden, *final_norm_weight_, cfg_.rms_norm_eps,
                      buf_.normed, total_rows, H);
        lp_mark(0);
        ensure_verify_logits(ctx, total_rows);
        Tensor all_logits = Tensor::view(
            ctx, verify_logits_bf16_.data_as<bf16>(),
            {total_rows, static_cast<int64_t>(V)});
        run_lm_head(ctx, buf_.normed, all_logits, total_rows);
        apply_logits_epilogue_tensors(ctx, verify_logits_bf16_, verify_logits_f32_, total_rows);
        lp_mark(8);
    }
    if (s_vb_lprof) {
        static int s_lpn = 0;
        ++s_lpn;
        if (s_lpn == 4 || s_lpn % 20 == 0) {
            const double tot = lp[0]+lp[1]+lp[2]+lp[3]+lp[4]+lp[5]+lp[6]+lp[7]+lp[8];
            AILA_LOG_INFO("[VB LayerProf] stage=[%d,%d) c=%d M=%d norm=%.2f qkv=%.2f gate=%.2f attn=%.2f o=%.2f gu=%.2f dn=%.2f tap=%.2f head=%.2f sum=%.2f ms",
                          l_begin, l_end, c, total_rows,
                          lp[0], lp[1], lp[2], lp[3], lp[4], lp[5], lp[6], lp[7], lp[8], tot);
        }
    }
}

void MuseGlimmerBnb4Backend::ForwardVerifyBatchStage0(
    Context& ctx, const std::vector<Session*>& sessions, const std::vector<int>& counts,
    const int* hostTokenIds, uint32_t slot,
    const void* auxSrcDev, size_t auxBytes,
    const MuseVerifyTreeMeta* treeMeta) {
    if (!SupportsVerifyBatch()) {
        throw std::runtime_error("MuseGlimmer ForwardVerifyBatchStage0: verify batch not enabled");
    }
    int total_rows = 0;
    for (int cnt : counts) total_rows += cnt;
    for (auto* sess : sessions) {
        if (sess->peer_sessions_.size() != pp_peers_.size()) {
            throw std::runtime_error("MuseGlimmer ForwardVerifyBatchStage0: peer session mismatch");
        }
    }
    run_verify_batch_stage(ctx, sessions, counts, hostTokenIds,
                           /*input_is_hidden=*/false, /*emit_logits=*/false, treeMeta);
    const std::size_t hidden_bytes = StageHiddenBytes(total_rows);
    aila::multigpu::TransferMeta meta{};
    meta.rows = total_rows;
    meta.start_pos = 0;
    meta.hidden_bytes = hidden_bytes;
    meta.aux_bytes = auxBytes;
    meta.sequence_id = 0;
    mark_sycl_dirty();
    pp_transport_->Send(0, slot, ctx, buf_.hidden.data(), hidden_bytes,
                        auxSrcDev, auxBytes, meta);
    for (size_t s = 0; s < sessions.size(); ++s) {
        sessions[s]->advance(counts[s]);
    }
}

Tensor& MuseGlimmerBnb4Backend::ForwardVerifyBatchStageTail(
    const std::vector<Session*>& sessions, const std::vector<int>& counts,
    uint32_t slot, void* auxDstDev, size_t auxDstCap,
    const MuseVerifyTreeMeta* treeMeta) {
    if (!SupportsVerifyBatch()) {
        throw std::runtime_error("MuseGlimmer ForwardVerifyBatchStageTail: verify batch not enabled");
    }
    auto& tail = pp_peers_.back();
    std::vector<Session*> peer_sessions;
    peer_sessions.reserve(sessions.size());
    int total_rows = 0;
    for (size_t s = 0; s < sessions.size(); ++s) {
        if (sessions[s]->peer_sessions_.empty() || !sessions[s]->peer_sessions_.back()) {
            throw std::runtime_error("MuseGlimmer ForwardVerifyBatchStageTail: missing peer session");
        }
        peer_sessions.push_back(sessions[s]->peer_sessions_.back().get());
        total_rows += counts[s];
    }
    const std::size_t hidden_bytes = StageHiddenBytes(total_rows);
    tail.backend->ensure_runtime_buffers(*tail.ctx, total_rows, total_rows);
    tail.backend->ensure_verify_logits(*tail.ctx, total_rows);
    (void)pp_transport_->Recv(0, slot, *tail.ctx, tail.backend->StageHiddenData(),
                              hidden_bytes, auxDstDev, auxDstCap);
    tail.backend->mark_sycl_dirty();
    tail.backend->run_verify_batch_stage(*tail.ctx, peer_sessions, counts, nullptr,
                                         /*input_is_hidden=*/true, /*emit_logits=*/true, treeMeta);
    for (size_t s = 0; s < peer_sessions.size(); ++s) {
        peer_sessions[s]->advance(counts[s]);
    }
    tail.backend->verifyLogitsView_ = Tensor::view(
        *tail.ctx, tail.backend->verify_logits_bf16_.data_as<bf16>(),
        {total_rows, static_cast<int64_t>(cfg_.vocab_size)});
    return tail.backend->verifyLogitsView_;
}

void MuseGlimmerBnb4Backend::CompactTreeKvLocalStage(
    Session& session, int startPos, int commitLen, const int8_t* path) {
    if (!path || commitLen <= 1 || !session.context_) return;
    bool need_any = false;
    for (int d = 1; d < commitLen; ++d) {
        if (path[d] != d) { need_any = true; break; }
    }
    if (!need_any) return;

    ops::MuseTreeCompactBf16Desc bf16_desc{};
    ops::MuseTreeCompactInt8Desc i8_desc{};
    bf16_desc.num_kv_heads = cfg_.num_key_value_heads;
    bf16_desc.head_dim = cfg_.head_dim;
    bf16_desc.start_pos = startPos;
    bf16_desc.commit_len = commitLen;
    i8_desc.num_kv_heads = cfg_.num_key_value_heads;
    i8_desc.head_dim = cfg_.head_dim;
    i8_desc.start_pos = startPos;
    i8_desc.commit_len = commitLen;
    for (int d = 0; d < commitLen; ++d) {
        bf16_desc.path[d] = path[d];
        i8_desc.path[d] = path[d];
    }

    for (std::size_t li = 0; li < session.kvLayers_.size(); ++li) {
        auto& kvL = session.kvLayers_[li];
        if (kvL.int8_kv) {
            if (i8_desc.num_layers >= ops::MuseTreeCompactInt8Desc::kMaxLayers) {
                throw std::runtime_error("CompactTreeKvLocalStage: exceeded max INT8 layers");
            }
            const int k = i8_desc.num_layers++;
            i8_desc.k_i8[k] = kvL.k.data_as<int8_t>();
            i8_desc.v_i8[k] = kvL.v.data_as<int8_t>();
            i8_desc.k_scale[k] = kvL.k_scale.data_as<float>();
            i8_desc.v_scale[k] = kvL.v_scale.data_as<float>();
            i8_desc.cache_rows[k] = kvL.rows;
        } else {
            if (bf16_desc.num_layers >= ops::MuseTreeCompactBf16Desc::kMaxLayers) {
                throw std::runtime_error("CompactTreeKvLocalStage: exceeded max BF16 layers");
            }
            const int k = bf16_desc.num_layers++;
            bf16_desc.k_cache[k] = kvL.k.data_as<bf16>();
            bf16_desc.v_cache[k] = kvL.v.data_as<bf16>();
            bf16_desc.cache_rows[k] = kvL.rows;
            bf16_desc.is_ring[k] = kvL.ring ? 1u : 0u;
        }
    }
    if (bf16_desc.num_layers > 0 && !ops::compact_kv_tree_bf16(session.context_->queue(), bf16_desc)) {
        throw std::runtime_error("CompactTreeKvLocalStage: BF16 compaction failed");
    }
    if (i8_desc.num_layers > 0 && !ops::compact_kv_tree_int8(session.context_->queue(), i8_desc)) {
        throw std::runtime_error("CompactTreeKvLocalStage: INT8 compaction failed");
    }
    mark_sycl_dirty();
}

void MuseGlimmerBnb4Backend::SetTreeVerifyCtrlAllStages(const ops::MuseTreeVerifyCtrl* ctrl) noexcept {
    pending_tree_ctrl_ = (ctrl && ctrl->active) ? ctrl : nullptr;
    for (auto& p : pp_peers_) {
        if (p.backend) p.backend->pending_tree_ctrl_ = pending_tree_ctrl_;
    }
}

namespace {
ops::MuseTreeVerifyCtrl to_l0_tree_ctrl(const MuseGlimmerBnb4Backend::TreeVerifySpec& spec) noexcept {
    ops::MuseTreeVerifyCtrl c{};
    c.active = spec.active;
    std::memcpy(c.depth, spec.depth, sizeof(c.depth));
    std::memcpy(c.anc_mask, spec.anc_mask, sizeof(c.anc_mask));
    return c;
}
} // namespace

void MuseGlimmerBnb4Backend::ForwardVerifyStage0(
    Context& ctx, Session& session,
    const int* tokenIdsDevice, const int* hostTokenIds,
    int count, uint32_t slot,
    const void* auxSrcDev, size_t auxBytes,
    const TreeVerifySpec* treeSpec) {
    if (treeSpec && treeSpec->active) {
        const auto ctrl = to_l0_tree_ctrl(*treeSpec);
        ForwardVerifyStage0(ctx, session, tokenIdsDevice, hostTokenIds, count, slot,
                            auxSrcDev, auxBytes, &ctrl);
    } else {
        ForwardVerifyStage0(ctx, session, tokenIdsDevice, hostTokenIds, count, slot,
                            auxSrcDev, auxBytes, static_cast<const ops::MuseTreeVerifyCtrl*>(nullptr));
    }
}

Tensor& MuseGlimmerBnb4Backend::ForwardVerifyStageTail(
    Session& session, int count, uint32_t slot,
    void* auxDstDev, size_t auxDstCap,
    const TreeVerifySpec* treeSpec) {
    if (treeSpec && treeSpec->active) {
        const auto ctrl = to_l0_tree_ctrl(*treeSpec);
        return ForwardVerifyStageTail(session, count, slot, auxDstDev, auxDstCap, &ctrl);
    }
    return ForwardVerifyStageTail(session, count, slot, auxDstDev, auxDstCap,
                                  static_cast<const ops::MuseTreeVerifyCtrl*>(nullptr));
}

void MuseGlimmerBnb4Backend::SetTreeVerifyCtrlAllStages(const TreeVerifySpec* spec) noexcept {
    if (spec && spec->active) {
        static thread_local ops::MuseTreeVerifyCtrl s_ctrl{};
        s_ctrl = to_l0_tree_ctrl(*spec);
        SetTreeVerifyCtrlAllStages(&s_ctrl);
    } else {
        SetTreeVerifyCtrlAllStages(static_cast<const ops::MuseTreeVerifyCtrl*>(nullptr));
    }
}

int MuseGlimmerBnb4Backend::TruncateLocalStage(Session& session, int newLength) {
    validate_truncate(session, newLength);
    truncate_local(session, newLength);
    return session.CurrentLength();
}

std::vector<std::pair<int, int>> MuseGlimmerBnb4Backend::pipeline_stage_layer_ranges() const {
    std::vector<std::pair<int, int>> ranges;
    ranges.emplace_back(stage_layer_begin(), stage_layer_end());
    for (const auto& peer : pp_peers_) {
        ranges.emplace_back(peer.backend->stage_layer_begin(), peer.backend->stage_layer_end());
    }
    return ranges;
}

void MuseGlimmerBnb4Backend::reset() {
    if (defaultSession_) Reset(*defaultSession_);
}

bool MuseGlimmerBnb4Backend::truncate_kv_cache(int new_len) {
    if (new_len < 0) return false;
    if (!defaultSession_) return false;
    // Keep the legacy no-op behavior when asked to truncate beyond the end.
    if (new_len >= defaultSession_->CurrentLength()) return true;
    // The legacy engine contract (EngineGeneration.cpp) treats a false return
    // as "cannot reuse this prefix" and falls back to Reset + full prefill. A
    // rewind deeper than the retained sliding ring is exactly that case, so
    // report it as a refusal instead of throwing out of the request path.
    // Truncate validates before mutating anything, so the session stays
    // bit-identical when this returns false.
    try {
        Truncate(*defaultSession_, new_len);
    } catch (const std::invalid_argument&) {
        return false;
    }
    return true;
}

void MuseGlimmerBnb4Backend::Reset(Session& session) {
    ValidateSession(session);
    // Drain this stage's queue before rewinding the logical length: an
    // in-flight kernel from the abandoned sequence must not still be touching
    // the KV rows the next prefill is about to overwrite. Followers drain
    // through their own recursive Reset below.
    if (context_) context_->synchronize();
    session.reset();
    session.token_history_.clear();
    // Keep every follower stage's KV cache length in lockstep with the head.
    for (std::size_t p = 0; p < pp_peers_.size() && p < session.peer_sessions_.size(); ++p) {
        if (session.peer_sessions_[p]) {
            pp_peers_[p].backend->Reset(*session.peer_sessions_[p]);
        }
    }
}

void MuseGlimmerBnb4Backend::validate_truncate(const Session& session, int newLength) const {
    ValidateSession(session);
    if (newLength < 0 || newLength > session.CurrentLength()) {
        throw std::invalid_argument(
            "MuseGlimmerBnb4Backend::Truncate: length must be between zero and the current length");
    }
    // A sliding ring holds 2 * window rows: the live window plus one rewind
    // window. Truncate(0) is always exact (the ring is refilled from 0);
    // truncation to a non-zero length can only replay rows still present in
    // the ring, i.e. a rewind of at most one window. Refuse anything deeper
    // instead of silently attending to evicted slots.
    const int rewind = session.CurrentLength() - newLength;
    if (newLength > 0 && rewind > 0) {
        for (const auto& kvLayer : session.kvLayers_) {
            const int max_rewind = std::max(0, kvLayer.rows - kvLayer.window);
            if (kvLayer.ring && rewind > max_rewind) {
                throw std::invalid_argument(
                    "MuseGlimmerBnb4Backend::Truncate: rewind of " +
                    std::to_string(rewind) + " tokens exceeds the retained sliding "
                    "ring rewind of " + std::to_string(max_rewind) +
                    " tokens; call Reset() to re-prefill instead");
            }
        }
    }
}

void MuseGlimmerBnb4Backend::truncate_local(Session& session, int newLength) {
    session.truncate(newLength);
    if (newLength < static_cast<int>(session.token_history_.size())) {
        session.token_history_.resize(static_cast<size_t>(std::max(0, newLength)));
    }
    if (newLength == 0) {
        session.embeddingOverridePositions_.clear();
        session.embeddingOverrideValues_.clear();
        session.embeddingOverrideHiddenSize_ = 0;
        session.has_vision_ = false;
    } else if (!session.embeddingOverridePositions_.empty()) {
        const int H = session.embeddingOverrideHiddenSize_;
        size_t keep = 0;
        for (size_t i = 0; i < session.embeddingOverridePositions_.size(); ++i) {
            if (session.embeddingOverridePositions_[i] < newLength) {
                if (keep != i) {
                    session.embeddingOverridePositions_[keep] = session.embeddingOverridePositions_[i];
                    if (H > 0) {
                        std::copy_n(session.embeddingOverrideValues_.data() + i * static_cast<size_t>(H),
                                    static_cast<size_t>(H),
                                    session.embeddingOverrideValues_.data() + keep * static_cast<size_t>(H));
                    }
                }
                ++keep;
            }
        }
        session.embeddingOverridePositions_.resize(keep);
        if (H > 0) {
            session.embeddingOverrideValues_.resize(keep * static_cast<size_t>(H));
        }
        if (keep == 0) {
            session.embeddingOverrideHiddenSize_ = 0;
            session.has_vision_ = false;
        }
    }
}

void MuseGlimmerBnb4Backend::SetEmbeddingOverrides(
    Session& session,
    const std::vector<int>& positions,
    const std::vector<bf16>& embeddings,
    int hiddenSize) {
    ValidateSession(session);
    if (positions.empty()) {
        ClearEmbeddingOverrides(session);
        return;
    }
    if (hiddenSize != cfg_.hidden_size ||
        embeddings.size() != positions.size() * static_cast<size_t>(hiddenSize)) {
        throw std::invalid_argument("MuseGlimmerBnb4Backend::SetEmbeddingOverrides: dimension mismatch");
    }
    session.embeddingOverridePositions_ = positions;
    session.embeddingOverrideValues_ = embeddings;
    session.embeddingOverrideHiddenSize_ = hiddenSize;
    session.has_vision_ = true;
}

void MuseGlimmerBnb4Backend::ClearEmbeddingOverrides(Session& session) noexcept {
    session.embeddingOverridePositions_.clear();
    session.embeddingOverrideValues_.clear();
    session.embeddingOverrideHiddenSize_ = 0;
    session.has_vision_ = false;
}

void MuseGlimmerBnb4Backend::set_embedding_overrides(
    const std::vector<int>& positions,
    const std::vector<bf16>& embeddings,
    int hidden_size) {
    if (defaultSession_) {
        pending_default_override_positions_.clear();
        pending_default_override_values_.clear();
        pending_default_override_hidden_size_ = 0;
        SetEmbeddingOverrides(*defaultSession_, positions, embeddings, hidden_size);
        return;
    }
    if (positions.empty()) {
        clear_embedding_overrides();
        return;
    }
    if (hidden_size != cfg_.hidden_size ||
        embeddings.size() != positions.size() * static_cast<size_t>(hidden_size)) {
        throw std::invalid_argument("MuseGlimmerBnb4Backend::set_embedding_overrides: dimension mismatch");
    }
    pending_default_override_positions_ = positions;
    pending_default_override_values_ = embeddings;
    pending_default_override_hidden_size_ = hidden_size;
}

void MuseGlimmerBnb4Backend::clear_embedding_overrides() {
    pending_default_override_positions_.clear();
    pending_default_override_values_.clear();
    pending_default_override_hidden_size_ = 0;
    if (defaultSession_) {
        ClearEmbeddingOverrides(*defaultSession_);
    }
}

std::vector<aila::muse::MusePrefixCache::StageKvView>
MuseGlimmerBnb4Backend::BuildPrefixCacheViews(Session& session) const {
    std::vector<aila::muse::MusePrefixCache::StageKvView> views;
    auto push_stage = [&](const MuseGlimmerBnb4Backend* b, Session& s) {
        aila::muse::MusePrefixCache::StageKvView sv;
        sv.ctx = s.context_;
        if (b->kvqsa_ && !s.kvqsa_state_ && s.context_) {
            s.kvqsa_state_ = b->kvqsa_->CreateSessionState(s.context_->queue(), s.capacity_);
        }
        sv.layers.reserve(s.kvLayers_.size());
        for (auto& kv : s.kvLayers_) {
            aila::muse::MusePrefixCache::KvSlice sl;
            sl.k = kv.k.data();
            sl.v = kv.v.data();
            sl.k_scale = kv.int8_kv ? kv.k_scale.data_as<float>() : nullptr;
            sl.v_scale = kv.int8_kv ? kv.v_scale.data_as<float>() : nullptr;
            sl.kv_heads = b->cfg_.num_key_value_heads;
            sl.rows = kv.rows;
            sl.head_dim = b->cfg_.head_dim;
            sl.window = kv.window;
            sl.ring = kv.ring;
            sl.int8_kv = kv.int8_kv;
            sl.on_host = kv.on_host;
            sv.layers.push_back(sl);
        }
        views.push_back(std::move(sv));
    };
    push_stage(this, session);
    for (std::size_t p = 0; p < pp_peers_.size() && p < session.peer_sessions_.size(); ++p) {
        if (session.peer_sessions_[p]) {
            push_stage(pp_peers_[p].backend.get(), *session.peer_sessions_[p]);
        }
    }
    return views;
}

bool MuseGlimmerBnb4Backend::HasPrefixCacheCheckpoint(const Session& session) const {
    if (!prefix_cache_ || !prefix_cache_->Enabled()) return false;
    const int len = session.CurrentLength();
    if (static_cast<int>(session.token_history_.size()) != len) return false;
    return prefix_cache_->HasCheckpoint(session.token_history_, len);
}

void MuseGlimmerBnb4Backend::SavePrefixCacheCheckpoint(
    Session& session, aila::muse::MusePrefixCache::DraftKvBlob df2_kv) {
    if (!prefix_cache_ || !prefix_cache_->Enabled()) return;
    ValidateSession(session);
    if (session.has_vision_) return;
    const int len = session.CurrentLength();
    if (len < aila::muse::MusePrefixCache::kMinSaveTokens ||
        static_cast<int>(session.token_history_.size()) != len) {
        return;
    }
    const auto views = BuildPrefixCacheViews(session);
    prefix_cache_->SaveCheckpoint(session.token_history_, len, views, std::move(df2_kv));
}

int MuseGlimmerBnb4Backend::TryRestorePrefixCache(
    Context& ctx, Session& session, const int* incoming_tokens, int max_skip,
    const aila::muse::MusePrefixCache::DraftKvRestoreFn& restore_df2,
    bool* out_df2_restored) {
    if (out_df2_restored) *out_df2_restored = false;
    if (!prefix_cache_ || !prefix_cache_->Enabled() || !incoming_tokens || max_skip < 64) return 0;
    ValidateSession(session);
    const int start_pos = session.CurrentLength();
    if (static_cast<int>(session.token_history_.size()) != start_pos) return 0;
    const auto views = BuildPrefixCacheViews(session);
    bool df2_ok = false;
    const int skipped = prefix_cache_->TryRestore(
        session.token_history_, start_pos, incoming_tokens, max_skip, views, restore_df2, &df2_ok);
    if (skipped <= 0) return 0;
    session.advance(skipped);
    session.token_history_.insert(session.token_history_.end(), incoming_tokens, incoming_tokens + skipped);
    for (std::size_t p = 0; p < pp_peers_.size() && p < session.peer_sessions_.size(); ++p) {
        if (session.peer_sessions_[p]) {
            session.peer_sessions_[p]->advance(skipped);
        }
    }
    if (out_df2_restored) *out_df2_restored = df2_ok;
    const auto st = prefix_cache_->GetStats();
    AILA_LOG_INFO("[MuseGlimmer PrefixCache] HIT start=%d skipped=%d -> pos=%d df2=%d (hits=%llu/%llu used=%.1f MiB nodes=%zu)",
                  start_pos, skipped, session.CurrentLength(), df2_ok ? 1 : 0,
                  static_cast<unsigned long long>(st.hits),
                  static_cast<unsigned long long>(st.lookups),
                  static_cast<double>(st.total_bytes) / (1024.0 * 1024.0),
                  st.node_count);
    (void)ctx;
    return skipped;
}

int MuseGlimmerBnb4Backend::Truncate(Session& session, int newLength) {
    ValidateSession(session);
    // Validate the head and every follower session first: the mutation below
    // cannot fail, so a refused rewind never leaves the stages at different
    // lengths.
    validate_truncate(session, newLength);
    for (std::size_t p = 0; p < pp_peers_.size() && p < session.peer_sessions_.size(); ++p) {
        if (session.peer_sessions_[p]) {
            pp_peers_[p].backend->validate_truncate(*session.peer_sessions_[p], newLength);
        }
    }
    truncate_local(session, newLength);
    // Mirror the truncation on each follower stage so the next relay starts at
    // the same position on every device.
    for (std::size_t p = 0; p < pp_peers_.size() && p < session.peer_sessions_.size(); ++p) {
        if (session.peer_sessions_[p]) {
            pp_peers_[p].backend->truncate_local(*session.peer_sessions_[p], newLength);
        }
    }
    return session.CurrentLength();
}

bool MuseGlimmerBnb4Backend::ValidateAndEstimateSessionMemory(
    const ModelSpec& spec, int& maxSeqLen, size_t maxRecurrentSnapshots,
    bool useInt8Kv, int& outVocabSize,
    aila::memory::SessionMemoryReservation& outReservation,
    std::string* errorMessage) const {
    (void)maxRecurrentSnapshots;
    const auto& config = spec.muse_glimmer;
    if (config.vocab_size <= 0 || config.max_position_embeddings <= 0 || config.num_hidden_layers <= 0) {
        if (errorMessage) *errorMessage = "Invalid MuseGlimmer model dimensions";
        return false;
    }
    if (useInt8Kv) {
        if (errorMessage) *errorMessage = "MuseGlimmer shared sessions require BF16 KV";
        return false;
    }
    if (maxSeqLen > kMaxContextTokens) {
        if (errorMessage) {
            *errorMessage = "MuseGlimmer context limit " + std::to_string(maxSeqLen) +
                            " exceeds supported ceiling " + std::to_string(kMaxContextTokens);
        }
        return false;
    }
    maxSeqLen = std::min(maxSeqLen, config.max_position_embeddings);
    const size_t kvHeads = aila::memory::positive_memory_dimension(config.num_key_value_heads);
    const size_t headDim = aila::memory::positive_memory_dimension(config.head_dim);
    const bool enable_global_i8 =
        ops::muse_global_kv_int8_enabled() &&
        config.head_dim == 128 &&
        config.num_key_value_heads > 0 &&
        config.num_attention_heads == 16 * config.num_key_value_heads;
    const bool host_global_kv =
        enable_global_i8 && aila::env::read_flag("AILA_MUSE_GLOBAL_KV_HOST", false);
    size_t total = 0;
    for (int l = 0; l < config.num_hidden_layers; ++l) {
        const bool sliding =
            config.sliding_window > 0 && config.is_sliding_layer(l);
        const bool int8_kv = !sliding && enable_global_i8;
        if (int8_kv && host_global_kv) continue;
        const size_t rows = static_cast<size_t>(
            aila::memory::muse_glimmer_layer_kv_rows(config, maxSeqLen, l));
        const size_t row_bytes = int8_kv
            ? aila::memory::checked_memory_sum(
                  aila::memory::checked_memory_product(size_t{2} * sizeof(int8_t),
                                                       aila::memory::checked_memory_product(kvHeads, headDim)),
                  aila::memory::checked_memory_product(size_t{2} * sizeof(float), kvHeads))
            : aila::memory::checked_memory_product(size_t{2} * sizeof(uint16_t),
                                                   aila::memory::checked_memory_product(kvHeads, headDim));
        const size_t layer_bytes = aila::memory::checked_memory_product(row_bytes, rows);
        total = aila::memory::checked_memory_sum(total, layer_bytes);
    }
    outReservation = {total, 0};
    outVocabSize = config.vocab_size;
    return true;
}

void MuseGlimmerBnb4Backend::UpdatePostLoadSessionMemory(
    const ModelSpec& spec, int maxSeqLen, size_t maxRecurrentSnapshots,
    bool useInt8Kv,
    aila::memory::SessionMemoryReservation& ioReservation) const {
    (void)maxRecurrentSnapshots;
    (void)useInt8Kv;
    const auto& config = spec.muse_glimmer;
    const auto ranges = pipeline_stage_layer_ranges();
    if (ranges.empty()) return;
    const size_t kvHeads = aila::memory::positive_memory_dimension(config.num_key_value_heads);
    const size_t headDim = aila::memory::positive_memory_dimension(config.head_dim);
    const bool enable_global_i8 =
        ops::muse_global_kv_int8_enabled() &&
        config.head_dim == 128 &&
        config.num_key_value_heads > 0 &&
        config.num_attention_heads == 16 * config.num_key_value_heads;
    const bool host_global_kv =
        enable_global_i8 && aila::env::read_flag("AILA_MUSE_GLOBAL_KV_HOST", false);
    size_t total = 0;
    for (const auto& [begin, end] : ranges) {
        for (int l = begin; l < end; ++l) {
            const bool sliding =
                config.sliding_window > 0 && config.is_sliding_layer(l);
            const bool int8_kv = !sliding && enable_global_i8;
            if (int8_kv && host_global_kv) continue;
            const size_t rows = static_cast<size_t>(
                aila::memory::muse_glimmer_layer_kv_rows(config, maxSeqLen, l));
            const size_t row_bytes = int8_kv
                ? aila::memory::checked_memory_sum(
                      aila::memory::checked_memory_product(size_t{2} * sizeof(int8_t),
                                                           aila::memory::checked_memory_product(kvHeads, headDim)),
                      aila::memory::checked_memory_product(size_t{2} * sizeof(float), kvHeads))
                : aila::memory::checked_memory_product(size_t{2} * sizeof(uint16_t),
                                                       aila::memory::checked_memory_product(kvHeads, headDim));
            const size_t layer_bytes = aila::memory::checked_memory_product(row_bytes, rows);
            total = aila::memory::checked_memory_sum(total, layer_bytes);
        }
    }
    ioReservation.deviceBytes = total;
}

Tensor& MuseGlimmerBnb4Backend::ForwardDecodeBatchSessions(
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

void MuseGlimmerBnb4Backend::ExecutePipelinePingPongStep(
    Context& headCtx,
    const std::vector<SpecDecodeRowInput>& stage0Rows, uint32_t stage0Slot,
    const std::vector<SpecDecodeRowInput>& tailRows, uint32_t tailSlot,
    int vocabSize, int* headTokenIdsDevice,
    std::vector<SpecDecodeRowOutput>& tailResults) {
    constexpr size_t kMaxBatch = 4;
    tailResults.clear();
    if (stage0Rows.empty() && tailRows.empty()) return;
    if (!SupportsPipelinePingPong()) {
        throw std::runtime_error("MuseGlimmer PP ping-pong is not enabled");
    }
    std::vector<Session*> stage0Caches, tailCaches;
    std::vector<int> stage0Tokens;
    stage0Caches.reserve(stage0Rows.size());
    stage0Tokens.reserve(stage0Rows.size());
    for (const auto& row : stage0Rows) {
        stage0Caches.push_back(static_cast<Session*>(row.session));
        stage0Tokens.push_back(row.tokenId);
    }
    tailCaches.reserve(tailRows.size());
    for (const auto& row : tailRows) {
        tailCaches.push_back(static_cast<Session*>(row.session));
    }

    auto& tailCtx = PipelineTailContext();
    tailResults.resize(tailRows.size());
    const bool runTail = !tailRows.empty();
    const bool runStage0 = !stage0Rows.empty();

    auto run_tail_fn = [&]() {
        int tailArgmaxRows = 0;
        std::array<aurex::ArgmaxMarginResult, 4> tailArgmax{};
        Tensor& tailLogits = ForwardDecodeStageTail(
            tailCaches, tailSlot, &tailArgmaxRows, &tailArgmax);
        const size_t batchCount = tailRows.size();
        bool allGreedyNoCapture = true;
        for (size_t i = 0; i < batchCount; ++i) {
            const auto* s = tailRows[i].sampling;
            const bool hasBanned = s && s->bannedTokenIds && !s->bannedTokenIds->empty();
            if (!s || s->config.do_sample || hasBanned || tailRows[i].captureLogits) {
                allGreedyNoCapture = false;
                break;
            }
        }
        if (allGreedyNoCapture && tailArgmaxRows == static_cast<int>(batchCount)) {
            for (size_t i = 0; i < batchCount; ++i) {
                if (tailArgmax[i].nonfinite || tailArgmax[i].index < 0 ||
                    tailArgmax[i].index >= vocabSize) {
                    throw std::runtime_error("MuseGlimmer PP ping-pong tail L0 argmax nonfinite/invalid");
                }
                tailResults[i].tokenId = tailArgmax[i].index;
            }
            return;
        }
        Tensor sampledId = Tensor::allocate(tailCtx, {static_cast<int64_t>(kMaxBatch)}, aila::DType::s32);
        std::array<bool, kMaxBatch> deviceSampled{};
        bool anyDeviceSampled = false;
        for (size_t i = 0; i < batchCount; ++i) {
            const auto* sampling = tailRows[i].sampling;
            if (!sampling) continue;
            if (!sampling->config.do_sample ||
                (!sampling->forceHost && ops::can_use_device_sampling(vocabSize, sampling->config))) {
                Tensor rowLogits = Tensor::view(
                    tailCtx,
                    tailLogits.data_as<bf16>() + i * static_cast<size_t>(vocabSize),
                    {1, static_cast<int64_t>(vocabSize)}, tailLogits.dtype());
                if (sampling->bannedTokenIds && !sampling->bannedTokenIds->empty()) {
                    ops::mask_banned_logits_bf16(tailCtx, rowLogits, 1, vocabSize, *sampling->bannedTokenIds);
                }
                if (!sampling->config.do_sample) {
                    ops::argmax(tailCtx, rowLogits, vocabSize, sampledId.data_as<int>() + i);
                } else {
                    std::uniform_real_distribution<float> uniform(0.0f, 1.0f);
                    ops::sample_with_config_device(
                        tailCtx, rowLogits, vocabSize, sampling->config,
                        uniform(sampling->rng), sampledId.data_as<int>() + i);
                }
                deviceSampled[i] = true;
                anyDeviceSampled = true;
            }
        }
        bool queueDrained = false;
        if (anyDeviceSampled) {
            std::array<int, kMaxBatch> sampledIds{};
            tailCtx.memcpy_d2h(sampledIds.data(), sampledId.data(), batchCount * sizeof(int));
            queueDrained = true;
            for (size_t i = 0; i < batchCount; ++i) {
                if (deviceSampled[i]) {
                    if (sampledIds[i] < 0 || sampledIds[i] >= vocabSize) {
                        throw std::runtime_error("MuseGlimmer PP ping-pong tail device sample produced invalid token");
                    }
                    tailResults[i].tokenId = sampledIds[i];
                }
            }
        }
        for (size_t i = 0; i < batchCount; ++i) {
            const bool needHostSample = tailRows[i].sampling && !deviceSampled[i];
            if (!needHostSample && !tailRows[i].captureLogits) continue;
            Tensor rowLogits = Tensor::view(
                tailCtx,
                tailLogits.data_as<bf16>() + i * static_cast<size_t>(vocabSize),
                {1, static_cast<int64_t>(vocabSize)}, tailLogits.dtype());
            if (needHostSample) {
                tailResults[i].tokenId = tailRows[i].sampling->tokenFrequencies
                    ? ops::sample_with_config(
                        tailCtx, rowLogits, vocabSize,
                        tailRows[i].sampling->config, *tailRows[i].sampling->tokenFrequencies,
                        tailRows[i].sampling->rng, tailRows[i].sampling->bannedTokenIds)
                    : ops::sample_with_config(
                        tailCtx, rowLogits, vocabSize,
                        tailRows[i].sampling->config, tailRows[i].sampling->generatedIds,
                        tailRows[i].sampling->rng, tailRows[i].sampling->bannedTokenIds);
                if (tailResults[i].tokenId < 0 || tailResults[i].tokenId >= vocabSize) {
                    throw std::runtime_error("MuseGlimmer PP ping-pong tail host sample produced invalid token");
                }
                queueDrained = true;
            }
            if (tailRows[i].captureLogits) {
                std::vector<bf16> hostLogits(static_cast<size_t>(vocabSize));
                tailCtx.memcpy_d2h(hostLogits.data(), rowLogits.data(), hostLogits.size() * sizeof(bf16));
                tailResults[i].logits.resize(hostLogits.size());
                std::transform(hostLogits.begin(), hostLogits.end(), tailResults[i].logits.begin(),
                               [](bf16 v) { return static_cast<float>(v); });
                queueDrained = true;
            }
        }
        if (!queueDrained) {
            tailCtx.synchronize();
        }
    };

    if (runStage0 && runTail) {
        SubmitPipelineTailTask(run_tail_fn);
        std::exception_ptr s0Err;
        try {
            ForwardDecodeStage0(headCtx, stage0Caches, headTokenIdsDevice,
                                stage0Tokens.data(), stage0Slot);
        } catch (...) {
            s0Err = std::current_exception();
        }
        std::exception_ptr tailErr = WaitPipelineTailTask();
        if (s0Err) std::rethrow_exception(s0Err);
        if (tailErr) std::rethrow_exception(tailErr);
    } else if (runStage0) {
        ForwardDecodeStage0(headCtx, stage0Caches, headTokenIdsDevice,
                            stage0Tokens.data(), stage0Slot);
    } else if (runTail) {
        run_tail_fn();
    }
}

bool MuseGlimmerBnb4Backend::LoadVisionEncoder(
    Context& ctx, ModelWeights& weights, const ModelSpec& spec,
    const std::string& modelDir, const char* logPrefix,
    bool requireImageTokenId) {
    ReleaseVisionEncoder();
    const bool enableVision = spec.vision.enabled &&
        aila::env::read_flag("AILA_MUSE_VISION", false);
    if (!enableVision) {
        weights.erase_with_prefix("model.vision_tower.");
        weights.erase_with_prefix("model.vision_adapter.");
        weights.erase_with_prefix("model.vision_projection.");
        return false;
    }
    const char* prefix = (logPrefix && logPrefix[0] != '\0') ? logPrefix : "[MuseGlimmer]";
    auto encoder = std::make_unique<aila::vision::MuseGlimmerVisionEncoder>();
    std::string visionErr;
    try {
        if (encoder->load(ctx, weights, spec, modelDir, &visionErr) &&
            encoder->ready() &&
            (!requireImageTokenId || spec.vision.image_token_id >= 0)) {
            vision_encoder_ = std::move(encoder);
            vision_enabled_ = true;
            vision_image_token_id_ = spec.vision.image_token_id;
            AILA_LOG_INFO("%s Muse Glimmer vision encoder ready (out_hidden=%d image_token_id=%d)",
                          prefix, vision_encoder_->out_hidden_size(), vision_image_token_id_);
            return true;
        }
        AILA_LOG_WARN("%s Muse Glimmer vision encoder unavailable: %s (continuing text-only)",
                      prefix, visionErr.c_str());
    } catch (const std::exception& e) {
        AILA_LOG_WARN("%s Muse Glimmer vision encoder threw: %s (continuing text-only)",
                      prefix, e.what());
    }
    weights.erase_with_prefix("model.vision_tower.");
    weights.erase_with_prefix("model.vision_adapter.");
    weights.erase_with_prefix("model.vision_projection.");
    return false;
}

// ---------------------------------------------------------------------------
// IStateSnapshotCapability (Muse-Glimmer: Ring+Global KV, Single-GPU & Multi-GPU PP)
// ---------------------------------------------------------------------------

namespace {

constexpr uint32_t kMuseSnapMagic = 0x4D555345u; // "MUSE"
constexpr uint32_t kMuseSnapCodecVersion = 1u;

struct MuseSnapMainHeader {
    uint32_t magic = kMuseSnapMagic;
    uint32_t version = kMuseSnapCodecVersion;
    uint32_t currentLength = 0;
    uint32_t numStages = 0;
    uint32_t totalLayers = 0;
    uint32_t kvHeads = 0;
    uint32_t headDim = 0;
    uint32_t tokenHistoryCount = 0;
};

struct MuseSnapLayerHeader {
    uint32_t stageIndex = 0;
    uint32_t localLayerIndex = 0;
    uint32_t liveRows = 0;
    uint32_t flags = 0; // bit0=ring, bit1=int8_kv, bit2=has_scales
    uint64_t kBytes = 0;
    uint64_t vBytes = 0;
    uint64_t scaleBytes = 0; // each of k_scale and v_scale
};

} // namespace

StateSnapshotDescriptor MuseGlimmerBnb4Backend::DescribeStateSnapshot(
    const IBackendSession& baseSession) const {
    const auto& session = dynamic_cast<const Session&>(baseSession);
    auto& mutableSession = const_cast<Session&>(session);
    const auto views = BuildPrefixCacheViews(mutableSession);

    const int len = std::max(0, session.currentLen_);
    bool hasRing = false;
    int minRingWindow = std::numeric_limits<int>::max();
    bool anyInt8 = false;
    uint32_t totalLayers = 0;
    size_t est = sizeof(MuseSnapMainHeader) + session.token_history_.size() * sizeof(int);

    for (const auto& sv : views) {
        for (const auto& kv : sv.layers) {
            ++totalLayers;
            if (kv.int8_kv) anyInt8 = true;
            const size_t elemSz = kv.int8_kv ? sizeof(int8_t) : sizeof(uint16_t);
            const size_t rowBytes = static_cast<size_t>(std::max(0, kv.head_dim)) * elemSz;
            int liveRows = len;
            if (kv.ring) {
                hasRing = true;
                const int w = kv.window > 0 ? kv.window : kv.rows;
                minRingWindow = std::min(minRingWindow, w);
                // Preserve full ring buffer (live + rewind window) so Truncate() after restore
                // never exposes stale or uninitialized KV rows.
                liveRows = std::min(len, kv.rows);
            }
            const size_t kvBytes = static_cast<size_t>(std::max(0, kv.kv_heads)) *
                                   static_cast<size_t>(std::max(0, liveRows)) * rowBytes;
            const size_t scBytes = (kv.int8_kv && kv.k_scale && kv.v_scale)
                ? static_cast<size_t>(std::max(0, kv.kv_heads)) *
                  static_cast<size_t>(std::max(0, liveRows)) * sizeof(float)
                : 0u;
            est = aila::state::CheckedAddSize(est, sizeof(MuseSnapLayerHeader));
            est = aila::state::CheckedAddSize(est, kvBytes * 2u + scBytes * 2u);
        }
    }

    const bool hasVision = session.has_vision_ || !session.embeddingOverridePositions_.empty();
    StateSnapshotDescriptor desc;
    desc.supported = (sessionOwner_ != nullptr) && !hasVision;
    desc.supportsPipelineParallel = (views.size() > 1);
    desc.modelFamilyId = static_cast<uint32_t>(ModelFamily::MuseGlimmer);
    desc.familyCodecVersion = kMuseSnapCodecVersion;
    desc.numLayers = totalLayers;
    desc.kvDtype = anyInt8 ? aila::state::StateKvDtype::Int8Sym : aila::state::StateKvDtype::Bf16;
    desc.truncationMode = (!hasRing || len <= minRingWindow)
        ? aila::state::StateTruncationMode::Arbitrary
        : aila::state::StateTruncationMode::ExactOnly;
    desc.estimatedPayloadBytes = est;
    return desc;
}

void MuseGlimmerBnb4Backend::ExportModelSections(Context& ctx,
                                                 IBackendSession& baseSession,
                                                 aila::state::StateEnvelopeBuilder& builder) {
    auto& session = dynamic_cast<Session&>(baseSession);
    ValidateSession(session);
    if (session.has_vision_ || !session.embeddingOverridePositions_.empty()) {
        throw std::invalid_argument("MuseGlimmerBnb4Backend::ExportModelSections: vision sessions are not supported");
    }
    const auto views = BuildPrefixCacheViews(session);
    for (const auto& sv : views) {
        if (sv.ctx) sv.ctx->synchronize();
    }

    const int len = std::max(0, session.currentLen_);
    uint32_t totalLayers = 0;
    for (const auto& sv : views) totalLayers += static_cast<uint32_t>(sv.layers.size());

    MuseSnapMainHeader hdr;
    hdr.currentLength = static_cast<uint32_t>(len);
    hdr.numStages = static_cast<uint32_t>(views.size());
    hdr.totalLayers = totalLayers;
    hdr.kvHeads = static_cast<uint32_t>(cfg_.num_key_value_heads);
    hdr.headDim = static_cast<uint32_t>(cfg_.head_dim);
    hdr.tokenHistoryCount = static_cast<uint32_t>(session.token_history_.size());

    builder.BeginSection(aila::state::StateSectionKind::MainLayerState, 0);
    builder.WriteSectionBytes(&hdr, sizeof(hdr));
    if (!session.token_history_.empty()) {
        builder.WriteSectionBytes(session.token_history_.data(),
                                  session.token_history_.size() * sizeof(int));
    }

    std::vector<uint8_t> staging;
    for (size_t si = 0; si < views.size(); ++si) {
        const auto& sv = views[si];
        if (!sv.ctx) continue;
        for (size_t li = 0; li < sv.layers.size(); ++li) {
            const auto& kv = sv.layers[li];
            const size_t elemSz = kv.int8_kv ? sizeof(int8_t) : sizeof(uint16_t);
            const size_t rowBytes = static_cast<size_t>(kv.head_dim) * elemSz;
            const int live = kv.ring ? std::min(len, kv.rows) : len;
            const size_t headBytes = static_cast<size_t>(live) * rowBytes;
            const bool hasScales = kv.int8_kv && kv.k_scale && kv.v_scale;
            const size_t headScaleBytes = hasScales ? static_cast<size_t>(live) * sizeof(float) : 0u;

            MuseSnapLayerHeader lh;
            lh.stageIndex = static_cast<uint32_t>(si);
            lh.localLayerIndex = static_cast<uint32_t>(li);
            lh.liveRows = static_cast<uint32_t>(live);
            lh.flags = (kv.ring ? 1u : 0u) | (kv.int8_kv ? 2u : 0u) | (hasScales ? 4u : 0u);
            lh.kBytes = static_cast<uint64_t>(kv.kv_heads) * headBytes;
            lh.vBytes = static_cast<uint64_t>(kv.kv_heads) * headBytes;
            lh.scaleBytes = static_cast<uint64_t>(kv.kv_heads) * headScaleBytes;
            builder.WriteSectionBytes(&lh, sizeof(lh));

            if (live <= 0) continue;

            const size_t need = std::max(headBytes, headScaleBytes);
            if (staging.size() < need) staging.resize(need);

            auto writeTensorHeads = [&](const uint8_t* basePtr, size_t strideRowBytes, size_t elemRowBytes, bool onHost) {
                if (!kv.ring) {
                    for (int h = 0; h < kv.kv_heads; ++h) {
                        const uint8_t* src = basePtr + static_cast<size_t>(h) * static_cast<size_t>(kv.rows) * strideRowBytes;
                        const size_t bytes = static_cast<size_t>(live) * elemRowBytes;
                        if (onHost) {
                            builder.WriteSectionBytes(src, bytes);
                        } else {
                            sv.ctx->queue().memcpy(staging.data(), src, bytes).wait();
                            builder.WriteSectionBytes(staging.data(), bytes);
                        }
                    }
                } else {
                    const int startTok = len - live;
                    const int s0 = startTok % kv.rows;
                    const int firstPart = std::min(live, kv.rows - s0);
                    const int secondPart = live - firstPart;
                    for (int h = 0; h < kv.kv_heads; ++h) {
                        const size_t headBaseRow = static_cast<size_t>(h) * static_cast<size_t>(kv.rows);
                        const size_t bytes1 = static_cast<size_t>(firstPart) * elemRowBytes;
                        const size_t bytes2 = static_cast<size_t>(secondPart) * elemRowBytes;
                        if (onHost) {
                            builder.WriteSectionBytes(basePtr + (headBaseRow + s0) * strideRowBytes, bytes1);
                            if (bytes2 > 0) builder.WriteSectionBytes(basePtr + headBaseRow * strideRowBytes, bytes2);
                        } else {
                            sv.ctx->queue().memcpy(staging.data(), basePtr + (headBaseRow + s0) * strideRowBytes, bytes1).wait();
                            if (bytes2 > 0) {
                                sv.ctx->queue().memcpy(staging.data() + bytes1, basePtr + headBaseRow * strideRowBytes, bytes2).wait();
                            }
                            builder.WriteSectionBytes(staging.data(), bytes1 + bytes2);
                        }
                    }
                }
            };

            writeTensorHeads(static_cast<const uint8_t*>(kv.k), rowBytes, rowBytes, kv.on_host);
            writeTensorHeads(static_cast<const uint8_t*>(kv.v), rowBytes, rowBytes, kv.on_host);
            if (hasScales) {
                writeTensorHeads(reinterpret_cast<const uint8_t*>(kv.k_scale), sizeof(float), sizeof(float), kv.on_host);
                writeTensorHeads(reinterpret_cast<const uint8_t*>(kv.v_scale), sizeof(float), sizeof(float), kv.on_host);
            }
        }
    }
    builder.EndSection();
    (void)ctx;
}

int MuseGlimmerBnb4Backend::ImportModelSections(Context& ctx,
                                                IBackendSession& baseSession,
                                                const aila::state::StateEnvelopeReader& reader) {
    auto& session = dynamic_cast<Session&>(baseSession);
    ValidateSession(session);
    const auto* mainSec = reader.FindSection(aila::state::StateSectionKind::MainLayerState, 0);
    if (!mainSec) {
        throw std::invalid_argument("MuseGlimmerBnb4Backend::ImportModelSections: missing MainLayerState section");
    }
    const auto views = BuildPrefixCacheViews(session);
    uint32_t expectedTotalLayers = 0;
    for (const auto& sv : views) expectedTotalLayers += static_cast<uint32_t>(sv.layers.size());

    struct SliceStream {
        const aila::state::StateEnvelopeReader& r;
        const aila::state::StateSectionDesc& sec;
        size_t pos = 0;
        void ReadExact(void* dst, size_t n) {
            if (n == 0) return;
            r.ReadSectionSlice(sec, pos, dst, n);
            pos += n;
        }
    };
    SliceStream stream{reader, *mainSec, 0};
    MuseSnapMainHeader hdr{};
    stream.ReadExact(&hdr, sizeof(hdr));
    if (hdr.magic != kMuseSnapMagic || hdr.version != kMuseSnapCodecVersion) {
        throw std::invalid_argument("MuseGlimmerBnb4Backend::ImportStateSections: invalid header magic/version");
    }
    if (hdr.numStages != static_cast<uint32_t>(views.size()) ||
        hdr.totalLayers != expectedTotalLayers ||
        hdr.kvHeads != static_cast<uint32_t>(cfg_.num_key_value_heads) ||
        hdr.headDim != static_cast<uint32_t>(cfg_.head_dim)) {
        throw std::invalid_argument("MuseGlimmerBnb4Backend::ImportStateSections: model geometry/PP topology mismatch");
    }
    if (session.capacity_ < 0 ||
        hdr.currentLength > static_cast<uint32_t>(session.capacity_) ||
        hdr.tokenHistoryCount > hdr.currentLength ||
        hdr.tokenHistoryCount > static_cast<uint32_t>(session.capacity_)) {
        throw std::invalid_argument("MuseGlimmerBnb4Backend::ImportStateSections: snapshot exceeds session capacity");
    }

    Reset(session);
    session.has_vision_ = false;
    session.embeddingOverridePositions_.clear();
    session.embeddingOverrideValues_.clear();
    session.embeddingOverrideHiddenSize_ = 0;
    for (const auto& sv : views) {
        if (sv.ctx) sv.ctx->synchronize();
    }

    std::vector<int> restoredHistory(hdr.tokenHistoryCount);
    if (hdr.tokenHistoryCount > 0) {
        stream.ReadExact(restoredHistory.data(), restoredHistory.size() * sizeof(int));
    }

    const int len = static_cast<int>(hdr.currentLength);
    std::vector<uint8_t> staging;
    for (size_t si = 0; si < views.size(); ++si) {
        const auto& sv = views[si];
        if (!sv.ctx) continue;
        for (size_t li = 0; li < sv.layers.size(); ++li) {
            const auto& kv = sv.layers[li];
            MuseSnapLayerHeader lh{};
            stream.ReadExact(&lh, sizeof(lh));
            const size_t elemSz = kv.int8_kv ? sizeof(int8_t) : sizeof(uint16_t);
            const size_t rowBytes = static_cast<size_t>(kv.head_dim) * elemSz;
            const int expectedLive = kv.ring ? std::min(len, kv.rows) : len;
            const bool hasScales = kv.int8_kv && kv.k_scale && kv.v_scale;
            const uint32_t expectedFlags = (kv.ring ? 1u : 0u) | (kv.int8_kv ? 2u : 0u) | (hasScales ? 4u : 0u);
            const size_t headBytes = static_cast<size_t>(expectedLive) * rowBytes;
            const size_t headScaleBytes = hasScales ? static_cast<size_t>(expectedLive) * sizeof(float) : 0u;
            if (lh.stageIndex != si || lh.localLayerIndex != li ||
                lh.liveRows != static_cast<uint32_t>(expectedLive) ||
                lh.flags != expectedFlags ||
                lh.kBytes != static_cast<uint64_t>(kv.kv_heads) * headBytes ||
                lh.vBytes != static_cast<uint64_t>(kv.kv_heads) * headBytes ||
                lh.scaleBytes != static_cast<uint64_t>(kv.kv_heads) * headScaleBytes) {
                throw std::invalid_argument("MuseGlimmerBnb4Backend::ImportStateSections: layer layout/dtype mismatch");
            }
            if (expectedLive <= 0) continue;

            const size_t need = std::max(headBytes, headScaleBytes);
            if (staging.size() < need) staging.resize(need);

            auto readTensorHeads = [&](uint8_t* basePtr, size_t strideRowBytes, size_t elemRowBytes, bool onHost) {
                if (!kv.ring) {
                    for (int h = 0; h < kv.kv_heads; ++h) {
                        uint8_t* dst = basePtr + static_cast<size_t>(h) * static_cast<size_t>(kv.rows) * strideRowBytes;
                        const size_t bytes = static_cast<size_t>(expectedLive) * elemRowBytes;
                        if (onHost) {
                            stream.ReadExact(dst, bytes);
                        } else {
                            stream.ReadExact(staging.data(), bytes);
                            sv.ctx->queue().memcpy(dst, staging.data(), bytes).wait();
                        }
                    }
                } else {
                    const int startTok = len - expectedLive;
                    const int s0 = startTok % kv.rows;
                    const int firstPart = std::min(expectedLive, kv.rows - s0);
                    const int secondPart = expectedLive - firstPart;
                    for (int h = 0; h < kv.kv_heads; ++h) {
                        const size_t headBaseRow = static_cast<size_t>(h) * static_cast<size_t>(kv.rows);
                        const size_t bytes1 = static_cast<size_t>(firstPart) * elemRowBytes;
                        const size_t bytes2 = static_cast<size_t>(secondPart) * elemRowBytes;
                        if (onHost) {
                            stream.ReadExact(basePtr + (headBaseRow + s0) * strideRowBytes, bytes1);
                            if (bytes2 > 0) stream.ReadExact(basePtr + headBaseRow * strideRowBytes, bytes2);
                        } else {
                            stream.ReadExact(staging.data(), bytes1 + bytes2);
                            sv.ctx->queue().memcpy(basePtr + (headBaseRow + s0) * strideRowBytes, staging.data(), bytes1).wait();
                            if (bytes2 > 0) {
                                sv.ctx->queue().memcpy(basePtr + headBaseRow * strideRowBytes, staging.data() + bytes1, bytes2).wait();
                            }
                        }
                    }
                }
            };

            readTensorHeads(static_cast<uint8_t*>(kv.k), rowBytes, rowBytes, kv.on_host);
            readTensorHeads(static_cast<uint8_t*>(kv.v), rowBytes, rowBytes, kv.on_host);
            if (hasScales) {
                readTensorHeads(reinterpret_cast<uint8_t*>(kv.k_scale), sizeof(float), sizeof(float), kv.on_host);
                readTensorHeads(reinterpret_cast<uint8_t*>(kv.v_scale), sizeof(float), sizeof(float), kv.on_host);
            }
        }
        sv.ctx->synchronize();
    }

    session.currentLen_ = len;
    session.token_history_ = std::move(restoredHistory);
    session.DestroyL0Plan();
    session.kvqsa_state_.reset();
    for (std::size_t p = 0; p < pp_peers_.size() && p < session.peer_sessions_.size(); ++p) {
        if (session.peer_sessions_[p]) {
            session.peer_sessions_[p]->currentLen_ = len;
            session.peer_sessions_[p]->DestroyL0Plan();
            session.peer_sessions_[p]->kvqsa_state_.reset();
        }
    }
    (void)ctx;
    return len;
}
