#pragma once

#include "types/Types.hpp"
#include "base/EnvUtils.hpp"

#include <cstddef>
#include <limits>
#include <stdexcept>

namespace aila::memory {

// Payload reservations, independent of SYCL allocation and allocator metadata.
// Hybrid host bytes include a mirror and the maximum retained checkpoints.
struct SessionMemoryReservation {
    size_t deviceBytes = 0;
    size_t hostBytes = 0;
};

inline size_t checked_memory_product(size_t a, size_t b) {
    if (b != 0 && a > std::numeric_limits<size_t>::max() / b) {
        throw std::invalid_argument("Session memory reservation overflows size_t");
    }
    return a * b;
}

inline size_t checked_memory_sum(size_t a, size_t b) {
    if (a > std::numeric_limits<size_t>::max() - b) {
        throw std::invalid_argument("Session memory reservation overflows size_t");
    }
    return a + b;
}

inline size_t positive_memory_dimension(int dimension) {
    if (dimension <= 0) throw std::invalid_argument("Session cache dimensions must be positive");
    return static_cast<size_t>(dimension);
}

inline SessionMemoryReservation qwen3_session_memory(const Qwen3Config& config, int capacity) {
    size_t bytes = 4; // K and V, each BF16.
    for (int dimension : {config.num_hidden_layers, config.num_key_value_heads,
                          config.head_dim, capacity}) {
        bytes = checked_memory_product(bytes, positive_memory_dimension(dimension));
    }
    return {bytes, 0};
}

inline SessionMemoryReservation qwen35_session_memory(
    const Qwen35TextConfig& config, int capacity, size_t maxSnapshots, bool kvOffloadEnabled = false) {
    const size_t layers = positive_memory_dimension(config.num_hidden_layers);
    positive_memory_dimension(capacity);
    if (config.layer_types.size() > layers) {
        throw std::invalid_argument("Qwen3.5 has more layer types than decoder layers");
    }
    size_t fullLayers = 0;
    size_t linearLayers = 0;
    for (const auto& type : config.layer_types) {
        if (type == "linear_attention") ++linearLayers;
        else if (type == "full_attention") ++fullLayers;
        else throw std::invalid_argument("Unknown Qwen3.5 attention layer type");
    }
    const size_t fallbackFull = layers / 4 - config.layer_types.size() / 4;
    fullLayers += fallbackFull;
    linearLayers += layers - config.layer_types.size() - fallbackFull;

    size_t fullBytes = 4; // BF16 Full Attention K and V.
    for (int dimension : {capacity, config.num_key_value_heads, config.head_dim}) {
        fullBytes = checked_memory_product(fullBytes, positive_memory_dimension(dimension));
    }
    fullBytes = checked_memory_product(fullBytes, fullLayers);

    const auto keyHeads = positive_memory_dimension(config.linear_num_key_heads);
    const auto valueHeads = positive_memory_dimension(config.linear_num_value_heads);
    const auto keyDim = positive_memory_dimension(config.linear_key_head_dim);
    const auto valueDim = positive_memory_dimension(config.linear_value_head_dim);
    const auto convRows = positive_memory_dimension(config.linear_conv_kernel_dim) - 1;
    const auto stateElements = checked_memory_product(checked_memory_product(valueHeads, keyDim), valueDim);
    const auto convChannels = checked_memory_sum(
        checked_memory_product(2, checked_memory_product(keyHeads, keyDim)),
        checked_memory_product(valueHeads, valueDim));
    const auto recurrentElements = checked_memory_sum(stateElements, checked_memory_product(convRows, convChannels));
    const auto recurrentBytes = checked_memory_product(
        checked_memory_product(recurrentElements, sizeof(float)), linearLayers);
    const size_t recurrentHostBytes =
        checked_memory_product(recurrentBytes, checked_memory_sum(1, maxSnapshots));
    if (kvOffloadEnabled) {
        return {recurrentBytes, checked_memory_sum(fullBytes, recurrentHostBytes)};
    }
    return {checked_memory_sum(fullBytes, recurrentBytes),
            recurrentHostBytes};
}

// Qwen4Exp (Qwen3.8-Flash-Next) is a fixed 48-layer architecture with a
// 12 Full / 36 Linear Attention split. The shared Session allocates its
// exclusive caches from hardcoded tile shapes (Qwen4ExpBnb4Backend::Session),
// so an unsupported geometry is rejected before any device reservation rather
// than reserving a cache the kernels could not index consistently.
//
// Device payload mirrors the per-session tensors: Full K/V plus QSA indexer
// and 4:1 compressed indexer keys (BF16), the DeltaNet recurrent matrix and
// Qwen4Exp always alternates three linear layers then one full-attention layer;
// the session builder hardcodes that interval.
inline constexpr size_t kQwen4ExpFullAttentionInterval = 4;

// Device bytes of the full-attention KV caches for one session. Single source
// for the session reservation and the backend expert-cache admission: the int8
// layout halves K/V and adds one F32 per-token scale for K and for V.
struct Qwen4ExpKvBytes {
    size_t kv = 0;
    size_t scales = 0;
    size_t total() const { return checked_memory_sum(kv, scales); }
};

struct Qwen4ExpKvStreamPlan {
    bool enabled = false;
    int residentTokens = 0; // multiple of 4
    int slotCount = 0;      // residentTokens / 4
    int blockCount = 0;     // (capacity + 3) / 4
};

inline Qwen4ExpKvStreamPlan qwen4exp_kv_stream_plan(
    int capacity, int residentTokensOverride = 0, size_t kvElementBytes = 2) {
    Qwen4ExpKvStreamPlan plan;
    if (capacity <= 0) return plan;
    plan.blockCount = (capacity + 3) / 4;
    bool stream_enabled = false;
    if (!aila::env::read_flag_if_present("AILA_Q4E_KV_STREAM", &stream_enabled)) {
        stream_enabled = (kvElementBytes == 1 && capacity >= 131072) ||
                         (kvElementBytes == 2 && capacity >= 65536);
    }
    if (!stream_enabled) {
        return plan;
    }
    const int raw_resident = residentTokensOverride > 0
        ? residentTokensOverride
        : aila::env::read_int("AILA_Q4E_KV_RESIDENT_TOKENS", 16384);
    // Minimum 8208 tokens (2052 slots): holds up to 4 * (512 + 1) distinct blocks
    // for a width-4 MTP verify window without CLOCK overflow.
    const int clamped = raw_resident < 8208 ? 8208 : raw_resident;
    const int aligned_tokens = ((clamped + 3) / 4) * 4;
    const int slots = aligned_tokens / 4;
    if (slots < plan.blockCount) {
        plan.enabled = true;
        plan.residentTokens = aligned_tokens;
        plan.slotCount = slots;
    }
    return plan;
}

inline size_t qwen4exp_kv_stream_map_bytes_per_layer(int blockCount, int slotCount) {
    if (blockCount <= 0 || slotCount <= 0) return 0;
    constexpr size_t kCtlInts = 16;
    size_t bytes = checked_memory_product(static_cast<size_t>(blockCount), sizeof(int32_t));
    bytes = checked_memory_sum(
        bytes, checked_memory_product(static_cast<size_t>(5) * static_cast<size_t>(slotCount), sizeof(int32_t)));
    bytes = checked_memory_sum(bytes, kCtlInts * sizeof(int32_t));
    return bytes;
}

inline Qwen4ExpKvBytes qwen4exp_kv_bytes(
    const Qwen4ExpTextConfig& config, size_t capacity, size_t kvElementBytes) {
    if (kvElementBytes != 1 && kvElementBytes != 2)
        throw std::invalid_argument("Qwen4Exp KV element width must be 1 or 2 bytes");
    const size_t layers = positive_memory_dimension(config.num_hidden_layers);
    const size_t fullLayers = layers / kQwen4ExpFullAttentionInterval;
    const auto kvHeads = positive_memory_dimension(config.num_key_value_heads);
    const auto headDim = positive_memory_dimension(config.head_dim);
    positive_memory_dimension(capacity);
    Qwen4ExpKvBytes bytes;
    bytes.kv = checked_memory_product(
        checked_memory_product(size_t{2} * kvElementBytes,
                               checked_memory_product(kvHeads, headDim)),
        checked_memory_product(capacity, fullLayers));
    if (kvElementBytes == 1) {
        bytes.scales = checked_memory_product(
            checked_memory_product(size_t{2} * sizeof(float), kvHeads),
            checked_memory_product(capacity, fullLayers));
    }
    return bytes;
}

inline bool qwen4exp_tail_only_indexer_k(int capacity, bool kvStreamEnabled) {
    return aila::env::read_flag("AILA_QSA_COMPRESSED_K", true) &&
           (kvStreamEnabled || capacity >= 32768);
}

inline int qwen4exp_kv_stream_select_auto_resident_tokens(
    const Qwen4ExpTextConfig& config, int capacity, size_t availableBytesForKv, size_t kvElementBytes,
    size_t stageFullLayers = 0) {
    const int blockCount = (capacity + 3) / 4;
    const size_t allFullLayers = positive_memory_dimension(config.num_hidden_layers) / kQwen4ExpFullAttentionInterval;
    const size_t effFullLayers = (stageFullLayers > 0 && stageFullLayers <= allFullLayers)
        ? stageFullLayers : allFullLayers;
    auto stage_kv_bytes = [&](size_t tokens) -> size_t {
        const size_t allBytes = qwen4exp_kv_bytes(config, tokens, kvElementBytes).total();
        return (allBytes / allFullLayers) * effFullLayers;
    };
    // If the entire context KV fits in this stage's VRAM (and user did not force streaming),
    // return `capacity` so qwen4exp_kv_stream_plan disables KV streaming completely (zero PCIe staging!).
    bool forcedStream = false;
    const bool hasStreamEnv = aila::env::read_flag_if_present("AILA_Q4E_KV_STREAM", &forcedStream);
    if (!(hasStreamEnv && forcedStream)) {
        const size_t fullKvBytes = stage_kv_bytes(static_cast<size_t>(capacity));
        if (fullKvBytes <= availableBytesForKv) {
            return capacity;
        }
    }
    constexpr int kTiers[] = {262144, 131072, 65536, 32768, 16384, 8208};
    for (int tier : kTiers) {
        const int slots = tier / 4;
        if (slots >= blockCount) continue;
        const size_t kvTotal = stage_kv_bytes(static_cast<size_t>(tier));
        const size_t mapTotal = checked_memory_product(
            qwen4exp_kv_stream_map_bytes_per_layer(blockCount, slots), effFullLayers);
        if (checked_memory_sum(kvTotal, mapTotal) <= availableBytesForKv) {
            return tier;
        }
    }
    return 8208;
}

// convolution history (F32), and the PLE convolution state (F32). The host
// payload is the persistent DeltaNet mirror plus retained snapshots; the PLE
// convolution state is device-only but every snapshot keeps a float copy.
inline SessionMemoryReservation qwen4exp_session_memory(
    const Qwen4ExpTextConfig& config, int capacity, size_t maxSnapshots,
    size_t kvElementBytes = 2, int kvStreamResidentTokens = 0) {
    if (!is_exact_qwen4exp_text_spec(config)) {
        throw std::invalid_argument("Unsupported Qwen4Exp text dimensions");
    }
    const size_t layers = positive_memory_dimension(config.num_hidden_layers);
    positive_memory_dimension(capacity);

    // The Session builder hardcodes these tile shapes instead of reading them
    // from config; a differing config would allocate a mismatched cache.
    constexpr int kIndexerHeadDim = 128;
    constexpr int kIndexerCompressRatio = 4;
    constexpr int kPleConvStateLen = 9;     // (kernel 4 - 1) * dilation 3
    const int kPleConvChannels = config.hc_count * config.hidden_size;
    if (config.full_attention_interval != 4 ||
        config.indexer_kv_heads != 1 ||
        config.indexer_head_dim != kIndexerHeadDim ||
        config.indexer_compress_ratio != kIndexerCompressRatio ||
        config.linear_num_key_heads != 16 ||
        (config.linear_num_value_heads != 48 && config.linear_num_value_heads != 32) ||
        config.linear_key_head_dim != 128 ||
        config.linear_value_head_dim != 128 ||
        config.linear_conv_kernel_dim != 4) {
        throw std::invalid_argument("Unsupported Qwen4Exp attention geometry");
    }
    if (!config.layer_types.empty()) {
        if (config.layer_types.size() > layers) {
            throw std::invalid_argument("Qwen4Exp has more layer types than decoder layers");
        }
        for (size_t i = 0; i < config.layer_types.size(); ++i) {
            const char* expected = ((i + 1) % 4 == 0) ? "full_attention" : "linear_attention";
            if (config.layer_types[i] != expected) {
                throw std::invalid_argument("Qwen4Exp layer types must match the fixed 4-layer interval");
            }
        }
    }
    const size_t fullLayers = layers / kQwen4ExpFullAttentionInterval;
    const size_t linearLayers = layers - fullLayers;

    const auto kvHeads = positive_memory_dimension(config.num_key_value_heads);
    const auto headDim = positive_memory_dimension(config.head_dim);
    const auto cached = positive_memory_dimension(capacity);

    // K and V, each `kvElementBytes` wide. The int8 layout also allocates a
    // per-token F32 scale for K and for V ({kvHeads, capacity} each).
    // When QSA KV streaming is active (capacity > residentTokens), VRAM holds
    // only the resident slot pool, residency maps, and compressed indexer keys,
    // while authoritative full-context KV and raw indexer_k live in pinned host USM.
    const auto streamPlan = qwen4exp_kv_stream_plan(capacity, kvStreamResidentTokens, kvElementBytes);
    const size_t fullHostBytes = qwen4exp_kv_bytes(config, cached, kvElementBytes).total();
    size_t fullBytes = fullHostBytes;
    if (streamPlan.enabled) {
        const size_t residentKvBytes = qwen4exp_kv_bytes(
            config, static_cast<size_t>(streamPlan.residentTokens), kvElementBytes).total();
        const size_t mapBytes = checked_memory_product(
            qwen4exp_kv_stream_map_bytes_per_layer(streamPlan.blockCount, streamPlan.slotCount),
            fullLayers);
        fullBytes = checked_memory_sum(residentKvBytes, mapBytes);
    }

    const bool tailOnlyIndexer = qwen4exp_tail_only_indexer_k(capacity, streamPlan.enabled);
    const size_t compressed = cached / kIndexerCompressRatio > 0 ? cached / kIndexerCompressRatio : 1;
    const size_t indexerRawBytes = checked_memory_product(
        checked_memory_product(tailOnlyIndexer ? size_t{8} : cached, static_cast<size_t>(kIndexerHeadDim)),
        checked_memory_product(size_t{2}, fullLayers));
    const size_t indexerCompressedBytes = checked_memory_product(
        checked_memory_product(compressed, static_cast<size_t>(kIndexerHeadDim)),
        checked_memory_product(size_t{2}, fullLayers));
    const size_t indexerBytes = streamPlan.enabled
        ? (tailOnlyIndexer ? checked_memory_sum(indexerRawBytes, indexerCompressedBytes) : indexerCompressedBytes)
        : checked_memory_sum(indexerRawBytes, indexerCompressedBytes);

    const auto keyHeads = positive_memory_dimension(config.linear_num_key_heads);
    const auto valueHeads = positive_memory_dimension(config.linear_num_value_heads);
    const auto keyDim = positive_memory_dimension(config.linear_key_head_dim);
    const auto valueDim = positive_memory_dimension(config.linear_value_head_dim);
    const auto convRows = positive_memory_dimension(config.linear_conv_kernel_dim) - 1;
    const auto stateElements = checked_memory_product(checked_memory_product(valueHeads, keyDim), valueDim);
    const auto convChannels = checked_memory_sum(
        checked_memory_product(2, checked_memory_product(keyHeads, keyDim)),
        checked_memory_product(valueHeads, valueDim));
    const auto recurrentElements = checked_memory_sum(stateElements, checked_memory_product(convRows, convChannels));
    const auto recurrentBytes = checked_memory_product(
        checked_memory_product(recurrentElements, sizeof(float)), linearLayers);

    const auto pleBytes = checked_memory_product(
        checked_memory_product(static_cast<size_t>(kPleConvStateLen),
                               static_cast<size_t>(kPleConvChannels)), sizeof(float));

    size_t deviceBytes = checked_memory_sum(
        checked_memory_sum(fullBytes, indexerBytes),
        checked_memory_sum(recurrentBytes, pleBytes));
    size_t hostBytes = checked_memory_sum(
        checked_memory_product(recurrentBytes, checked_memory_sum(1, maxSnapshots)),
        checked_memory_product(pleBytes, maxSnapshots));
    if (streamPlan.enabled) {
        hostBytes = checked_memory_sum(hostBytes, fullHostBytes);
        if (!tailOnlyIndexer) {
            hostBytes = checked_memory_sum(hostBytes, indexerRawBytes);
        }
    }
    if (aila::env::read_flag("AILA_Q4E_GRAPH_GDN_STATE", false)) {
        const size_t headBytes = checked_memory_product(
            checked_memory_product(layers, size_t{3}), sizeof(int));
        deviceBytes = checked_memory_sum(deviceBytes, headBytes);
        hostBytes = checked_memory_sum(hostBytes, headBytes);
    }
    return {deviceBytes, hostBytes};
}

struct Qwen4ExpSessionResidencyPlan {
    size_t requestedSessions = 1;
    size_t admittedSessions = 1;
    size_t reservedSessionBytes = 0;
    size_t expertCacheBytes = 0;
    bool capped = false;
};

inline size_t qwen4exp_default_requested_resident_sessions(
    size_t maxSessions, bool twoChatCache, int envOverride = 0) noexcept {
    if (envOverride > 0) return static_cast<size_t>(envOverride);
    if (twoChatCache && maxSessions <= 2) return 1;
    return maxSessions > 1 ? maxSessions : 1;
}

inline Qwen4ExpSessionResidencyPlan qwen4exp_plan_session_residency(
    size_t requestedSessions,
    size_t vramCeiling,
    size_t staticAllocatedBytes,
    size_t fixedReserveBytes,
    size_t perSessionBytes,
    size_t minExpertCacheBytes) noexcept {
    constexpr size_t kMaxSize = (std::numeric_limits<size_t>::max)();
    const size_t req = requestedSessions > 1 ? requestedSessions : 1;
    const size_t baseFixed = staticAllocatedBytes <= kMaxSize - fixedReserveBytes
        ? (staticAllocatedBytes + fixedReserveBytes)
        : kMaxSize;
    const size_t headroom = vramCeiling > baseFixed ? (vramCeiling - baseFixed) : 0;

    size_t admitted = 1;
    if (req > 1) {
        if (perSessionBytes == 0) {
            admitted = req;
        } else if (headroom > minExpertCacheBytes) {
            const size_t maxFit = (headroom - minExpertCacheBytes) / perSessionBytes;
            admitted = maxFit >= req ? req : (maxFit > 1 ? maxFit : 1);
        }
    }

    const size_t reservedSessionBytes =
        (perSessionBytes > 0 && admitted > kMaxSize / perSessionBytes)
            ? kMaxSize
            : (admitted * perSessionBytes);
    const size_t totalReserve = fixedReserveBytes <= kMaxSize - reservedSessionBytes
        ? (fixedReserveBytes + reservedSessionBytes)
        : kMaxSize;
    const size_t used = staticAllocatedBytes <= kMaxSize - totalReserve
        ? (staticAllocatedBytes + totalReserve)
        : kMaxSize;
    const size_t expertCacheBytes =
        (vramCeiling > used && (vramCeiling - used) > minExpertCacheBytes)
            ? (vramCeiling - used)
            : minExpertCacheBytes;

    return {req, admitted, reservedSessionBytes, expertCacheBytes, admitted < req};
}


inline int muse_glimmer_layer_kv_rows(
    const MuseGlimmerTextConfig& config, int capacity, int layer_idx) {
    if (capacity <= 0) return 0;
    if (config.sliding_window > 0 && config.is_sliding_layer(layer_idx)) {
        // Default ring multiplier is 2 (live window + one rewind window for Truncate replay).
        int mult = 2;
        if (const char* raw = std::getenv("AILA_MUSE_RING_MULT")) {
            const int parsed = std::atoi(raw);
            if (parsed >= 2 && parsed <= 16) mult = parsed;
        }
        const int64_t ring_rows = static_cast<int64_t>(config.sliding_window) * mult;
        return static_cast<int>(std::min<int64_t>(capacity, ring_rows));
    }
    return capacity;
}

inline SessionMemoryReservation muse_glimmer_session_memory(
    const MuseGlimmerTextConfig& config, int capacity) {
    const size_t layers = positive_memory_dimension(config.num_hidden_layers);
    const size_t kvHeads = positive_memory_dimension(config.num_key_value_heads);
    const size_t headDim = positive_memory_dimension(config.head_dim);
    const size_t cap = positive_memory_dimension(capacity);
    size_t total = 0;
    for (size_t l = 0; l < layers; ++l) {
        size_t kv_cap = cap;
        if (config.is_sliding_layer(static_cast<int>(l)) && config.sliding_window > 0) {
            kv_cap = std::min<size_t>(cap, static_cast<size_t>(config.sliding_window + 32));
        }
        const size_t layer_bytes = checked_memory_product(
            checked_memory_product(size_t{2} * sizeof(uint16_t),
                                   checked_memory_product(kvHeads, headDim)),
            kv_cap);
        total = checked_memory_sum(total, layer_bytes);
    }
    return {total, 0};
}

inline SessionMemoryReservation mistral_large5_session_memory(
    const MistralLarge5TextConfig& config, int capacity) {
    const size_t layers = config.blocks.empty()
        ? positive_memory_dimension(config.num_hidden_layers)
        : positive_memory_dimension(config.blocks.size());
    const size_t cap = positive_memory_dimension(capacity);
    const size_t H = positive_memory_dimension(config.linear_num_key_heads);
    const size_t nh = positive_memory_dimension(config.linear_num_householder);
    const size_t kd = positive_memory_dimension(config.linear_key_head_dim);
    const size_t vd = positive_memory_dimension(config.linear_value_head_dim);
    const size_t K = positive_memory_dimension(config.linear_conv_kernel_dim);
    const size_t conv_rows = (K > 1) ? (K - 1) : 0;
    size_t total = 0;
    for (size_t l = 0; l < layers; ++l) {
        const bool is_linear = (l < config.blocks.size())
            ? (config.blocks[l].mixer_type == "linear_attention")
            : (l < config.hybrid_layer_pattern.size() ? (config.hybrid_layer_pattern[l] == 'L') : ((l % 4) != 3));
        if (is_linear) {
            const size_t q_dim = checked_memory_product(H, kd);
            const size_t k_dim = checked_memory_product(checked_memory_product(H, nh), kd);
            const size_t v_dim = checked_memory_product(checked_memory_product(H, nh), vd);
            const size_t conv_cols = checked_memory_sum(checked_memory_sum(q_dim, k_dim), v_dim);
            const size_t conv_bytes = checked_memory_product(
                checked_memory_product(conv_rows, conv_cols), sizeof(uint16_t));
            const size_t ssm_bytes = checked_memory_product(
                checked_memory_product(H, checked_memory_product(vd, kd)), sizeof(float));
            total = checked_memory_sum(total, checked_memory_sum(conv_bytes, ssm_bytes));
        } else {
            const size_t kvHeads = positive_memory_dimension(config.num_key_value_heads);
            const size_t headDim = positive_memory_dimension(config.head_dim);
            const size_t kv_bytes = checked_memory_product(
                checked_memory_product(size_t{2} * sizeof(uint16_t),
                                       checked_memory_product(kvHeads, headDim)),
                cap);
            size_t idx_bytes = 0;
            if (config.index_head_dim > 0) {
                idx_bytes = checked_memory_product(
                    checked_memory_product(static_cast<size_t>(config.index_head_dim), sizeof(uint16_t)),
                    cap);
            }
            total = checked_memory_sum(total, checked_memory_sum(kv_bytes, idx_bytes));
        }
    }
    return {total, 0};
}

inline SessionMemoryReservation dory2_session_memory(
    const Dory2TextConfig& config, int capacity, size_t maxSnapshots = 0) {
    const size_t cap = positive_memory_dimension(capacity);
    const size_t loops = positive_memory_dimension(config.n_recurrent_loops);
    const size_t n_in = positive_memory_dimension(config.n_input_layers);
    const size_t n_rec = positive_memory_dimension(config.n_recurrent_layers);
    const size_t n_out = positive_memory_dimension(config.n_output_layers);
    const size_t pattern_len = config.layer_pattern.size();

    const size_t hv = positive_memory_dimension(config.linear_num_value_heads);
    const size_t hk = positive_memory_dimension(config.linear_num_key_heads);
    const size_t dk = positive_memory_dimension(config.linear_key_head_dim);
    const size_t dv = positive_memory_dimension(config.linear_value_head_dim);
    const size_t m = positive_memory_dimension(config.linear_num_householder);
    const size_t K = positive_memory_dimension(config.linear_conv_kernel_dim);
    const size_t conv_rows = (K > 1) ? (K - 1) : 0;
    const size_t conv_dim = checked_memory_sum(
        checked_memory_product(checked_memory_product(m, hv), dv),
        checked_memory_product(checked_memory_sum(m, 1),
                               checked_memory_product(hk, dk)));
    const size_t gdp_bytes = checked_memory_sum(
        checked_memory_product(checked_memory_product(conv_rows, conv_dim), sizeof(uint16_t)),
        checked_memory_product(checked_memory_product(hv, checked_memory_product(dk, dv)),
                               sizeof(float)));
    const size_t kv_bytes = checked_memory_product(
        checked_memory_product(size_t{2} * sizeof(uint16_t),
                               checked_memory_product(
                                   positive_memory_dimension(config.num_key_value_heads),
                                   positive_memory_dimension(config.head_dim))),
        cap);
    const bool last_loop = (config.recurrent_kv_cache_mode == "last_loop");

    size_t total = 0;
    size_t gdp_total = 0;
    const size_t virtual_layers = n_in + checked_memory_product(n_rec, loops) + n_out;
    for (size_t il = 0; il < virtual_layers; ++il) {
        size_t p = 0;
        if (il < n_in) p = il;
        else if (il < n_in + checked_memory_product(n_rec, loops)) p = n_in + (il - n_in) % n_rec;
        else p = n_in + n_rec + (il - n_in - checked_memory_product(n_rec, loops));
        const char kind = (p < pattern_len) ? config.layer_pattern[p] : '-';
        if (kind == 'M') {
            total = checked_memory_sum(total, gdp_bytes);
            gdp_total = checked_memory_sum(gdp_total, gdp_bytes);
        } else if (kind == '*') {
            const bool recurrent_attn = (p >= n_in && p < n_in + n_rec);
            if (recurrent_attn && last_loop) {
                // Shared KV cache across loops: the first loop owns the bytes.
                const bool first_loop = (il < n_in + n_rec);
                if (first_loop) total = checked_memory_sum(total, kv_bytes);
            } else {
                total = checked_memory_sum(total, kv_bytes);
            }
        }
    }
    return {total, checked_memory_product(gdp_total, maxSnapshots)};
}

} // namespace aila::memory
