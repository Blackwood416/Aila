#pragma once

#include "core/Context.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace aila::muse {

// Host-RAM chained 64-token-block Radix Prefix Cache for Muse Glimmer 1.5.
// Zero extra VRAM. Stores delta global KV per chained node [start_pos, end_pos)
// and sliding-window ring tail (live = min(end_pos, window)) on checkpoint
// nodes (end_pos % 64 == 0). Thread-safe via internal mutex.
class MusePrefixCache {
public:
    static constexpr int kBlockTokens = 64;
    static constexpr int kMinSaveTokens = 512;

    struct KvSlice {
        void* k = nullptr;
        void* v = nullptr;
        float* k_scale = nullptr;
        float* v_scale = nullptr;
        int kv_heads = 0;
        int rows = 0;
        int head_dim = 0;
        int window = 0;
        bool ring = false;
        bool int8_kv = false;
        bool on_host = false;
    };

    struct StageKvView {
        Context* ctx = nullptr;
        std::vector<KvSlice> layers;
    };

    struct DraftKvBlob {
        int start_pos = 0;
        int count = 0;
        std::vector<uint8_t> bytes;
        bool valid() const noexcept { return count > 0 && !bytes.empty(); }
    };

    using DraftKvRestoreFn = std::function<bool(int restored_end_pos, int start_pos, int count,
                                                const void* bytes, size_t size)>;

    struct Stats {
        uint64_t lookups = 0;
        uint64_t hits = 0;
        uint64_t saved_nodes = 0;
        uint64_t evicted_nodes = 0;
        uint64_t skipped_tokens = 0;
        uint64_t df2_restores = 0;
        size_t total_bytes = 0;
        size_t node_count = 0;
    };

    explicit MusePrefixCache(size_t budget_bytes);
    ~MusePrefixCache() = default;

    MusePrefixCache(const MusePrefixCache&) = delete;
    MusePrefixCache& operator=(const MusePrefixCache&) = delete;

    bool Enabled() const noexcept { return budget_bytes_ > 0; }

    // Returns true if the 64-token-aligned checkpoint at (end_pos & ~63) is already stored.
    bool HasCheckpoint(const std::vector<int>& full_tokens, int end_pos) const;

    // Saves a checkpoint at save_end = (end_pos & ~63), chaining from the deepest
    // existing matching 64-token ancestor (or 0 if none). Optionally attaches DFlash-2 KV tail.
    void SaveCheckpoint(const std::vector<int>& full_tokens,
                        int end_pos,
                        const std::vector<StageKvView>& stages,
                        DraftKvBlob df2_kv);

    // Finds the deepest cached checkpoint matching history[0..start_pos) +
    // incoming[0..max_skip), restores missing global KV deltas + sliding ring
    // across all stages, and optionally restores attached DFlash-2 KV tail
    // via `restore_df2` while holding the cache mutex (zero extra host copy).
    int TryRestore(const std::vector<int>& history,
                   int start_pos,
                   const int* incoming_tokens,
                   int max_skip,
                   const std::vector<StageKvView>& stages,
                   const DraftKvRestoreFn& restore_df2 = {},
                   bool* out_df2_restored = nullptr);

    void Clear();
    Stats GetStats() const;

private:
    struct LayerGlobalDelta {
        std::vector<uint8_t> k;
        std::vector<uint8_t> v;
        std::vector<float> ks;
        std::vector<float> vs;
    };

    struct LayerRingTail {
        int live_rows = 0;
        std::vector<uint8_t> k;
        std::vector<uint8_t> v;
    };

    struct StageSnapshot {
        std::vector<LayerGlobalDelta> globals;
        std::vector<LayerRingTail> rings;
    };

    struct Node {
        uint64_t hash = 0;
        uint64_t parent_hash = 0;
        int start_pos = 0; // global KV delta start (multiple of 64)
        int end_pos = 0;   // checkpoint length (multiple of 64)
        std::vector<int> tokens_delta; // [start_pos, end_pos)
        std::vector<StageSnapshot> stages;
        DraftKvBlob df2_kv;
        size_t bytes = 0;
        mutable uint64_t last_used = 0;
        int child_count = 0;
    };

    static uint64_t HashBlock(uint64_t seed, const int* toks, int count) noexcept;
    void EvictIfNeeded(size_t extra_bytes, uint64_t protect_hash);
    bool VerifyChain(const Node* leaf,
                     const std::vector<int>& history,
                     int start_pos,
                     const int* incoming_tokens,
                     int max_skip) const noexcept;

    mutable std::mutex mu_;
    size_t budget_bytes_ = 0;
    size_t total_bytes_ = 0;
    uint64_t clock_ = 0;
    Stats stats_{};
    std::unordered_map<uint64_t, std::unique_ptr<Node>> nodes_;
};

} // namespace aila::muse
