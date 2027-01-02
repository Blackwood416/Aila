// src/models/speculative/SuffixDrafter.hpp
//
// Zero-VRAM host-side suffix-lookup drafter adapted from jesdga95/basalt
// (MIT License, Copyright (c) 2026 Jesús Gulfo).
//
// Features over a fixed-window backward scan:
//  - Dual open-addressed hash tables (3-gram + 8-gram) with WAYS=8 recent end
//    positions per key, covering up to capacity_tokens (default 512K tokens).
//  - O(used) dirty-slot reset and amortized O(1) incremental appends.
//  - Source cursor lock-on: follows one source position across hundreds of
//    tokens without bouncing to unrelated occurrences of the same suffix.
//  - Prompt rename learning (learn_rename): after a 3-token resync between
//    prompt source and reply, records up to 8 short symbol renames (<=8 tokens
//    per side) so subsequent occurrences are proposed already renamed.
//
// Strictly lossless when used as a speculative drafter verified by the target
// model on greedy decode.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace aila::spec {

class SuffixDrafter {
public:
    static constexpr int kWays = 8;
    static constexpr int kLongOrder = 8;
    static constexpr int kRenames = 8;
    static constexpr int kRenameLen = 8;

    explicit SuffixDrafter(int min_match = 3,
                           int max_match = 32,
                           size_t capacity_tokens = (size_t{1} << 19)) noexcept;

    void reset() noexcept;

    /// Synchronize history to tokens[0..n): extends incrementally if current
    /// history is a prefix of tokens, otherwise rebuilds.
    void sync(const int32_t* tokens, size_t n);

    /// Append tokens to the history (prompt or accepted decode tokens).
    void append(const int32_t* tokens, size_t n);
    void append(int32_t token) { append(&token, 1); }

    /// Set the prompt boundary (indices < prompt_len are eligible for rename
    /// learning). Call right after indexing the initial prompt.
    void mark_prompt_end(size_t prompt_len) noexcept {
        renames_.prompt = std::min(prompt_len, hist_.size());
    }

    /// Record accepted tokens starting at start_pos (mirroring
    /// DFlash2DraftModel::State::RecordTokens). If start_pos == 0, rebuilds
    /// and marks the prompt boundary.
    void record(int start_pos, const int32_t* toks, int count, bool is_prompt = false);

    /// Truncate history to new_len (rebuilds index only if shrinking).
    void truncate(int new_len);

    /// Propose assuming `extra[0..extra_n)` were appended without mutating the
    /// suffix index. Note: when `extra_n == 1` and a match locks onto the base
    /// history, updates the mutable cursor/rename tracking state (not thread-safe
    /// on a shared instance).
    ///
    /// Returns number of proposed next tokens written to `out` (0..max_k).
    /// Optional outputs:
    ///   match_out: matched suffix length (capped at max_match).
    ///   match_end_out: end index in base history (or -1 if cursor/rename or
    ///                  end falls outside base history).
    ///   used_rename_out: true if any proposal token or active cursor traversed
    ///                    a learned rename.
    int propose_after(const int32_t* extra,
                      size_t extra_n,
                      int max_k,
                      int32_t* out,
                      int* match_out = nullptr,
                      int* match_end_out = nullptr,
                      bool* used_rename_out = nullptr) const;

    size_t size() const noexcept { return hist_.size(); }
    int min_match() const noexcept { return min_match_; }

    /// Returns true if the active cursor is locked onto a prompt/history source.
    bool has_cursor() const noexcept { return cursor_.next != 0; }

private:
    struct Slot {
        uint64_t key = 0;    // hash | 1 (0 = empty)
        uint32_t latest = 0; // most recent end position
        uint32_t older = 0;  // 1-based index into older_ (0 = seen once)
    };

    struct Older {
        uint32_t pos[kWays - 1] = {};
    };

    struct Cursor {
        size_t next = 0; // 0 = inactive (safe: search locks only match >= min_match >= 3)
        int match = 0;
        int rename = -1;
        int written = 0;
    };

    struct Rename {
        int32_t from[kRenameLen] = {};
        int32_t to[kRenameLen] = {};
        int n_from = 0;
        int n_to = 0;
    };

    struct Renames {
        Rename kept[kRenames]{};
        int evict = 0;
        size_t prompt = 0;
        size_t source = 0;
        size_t reply = 0;
    };

    static constexpr uint32_t kLongBit = uint32_t{1} << 31;
    static constexpr size_t kFirstCap = size_t{1} << 13;

    static uint64_t mix64(uint64_t x) noexcept;
    static uint64_t tri_hash(int32_t a, int32_t b, int32_t c) noexcept;

    Slot* find_slot(std::vector<Slot>& table, uint64_t key, bool insert);
    const Slot* find_slot_ro(const std::vector<Slot>& table, uint64_t key) const noexcept;
    void push(Slot* s, size_t end);
    uint64_t key_at(size_t end) const noexcept;
    uint64_t long_key_at(size_t end) const noexcept;
    void grow();
    void clear_tables() noexcept;
    void rebuild_index_from_hist();

    template <class At>
    static int32_t expect(Cursor& c, const Renames& r, const At& at, size_t end, bool* hit_rename = nullptr);

    template <class At>
    static bool follow(Cursor& c, const Renames& r, int32_t token, const At& at, size_t end, bool* hit_rename = nullptr);

    template <class At>
    static int read(Cursor c, const Renames& r, const At& at, size_t end, int max_k, int32_t* out, bool* hit_rename = nullptr);

    template <class At>
    static void learn_rename(Cursor& c, Renames& r, const At& at, size_t end);

    template <class At>
    static void advance(Cursor& c, Renames& r, const At& at, size_t end);

    int min_match_;
    int max_match_;
    std::vector<int32_t> hist_;
    std::vector<Slot> table_;
    std::vector<Slot> long_;
    std::vector<Older> older_;
    std::vector<uint32_t> dirty_;
    size_t mask_ = 0;
    size_t max_cap_ = 1;
    size_t used_[2] = {0, 0};
    mutable Cursor cursor_{};
    mutable Renames renames_{};
};

} // namespace aila::spec
