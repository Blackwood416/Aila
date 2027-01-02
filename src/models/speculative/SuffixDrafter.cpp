// src/models/speculative/SuffixDrafter.cpp
//
// Zero-VRAM host-side suffix-lookup drafter adapted from jesdga95/basalt
// (MIT License, Copyright (c) 2026 Jesús Gulfo).
#include "models/speculative/SuffixDrafter.hpp"

#include <cstring>

namespace aila::spec {

uint64_t SuffixDrafter::mix64(uint64_t x) noexcept {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdull;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ull;
    return x ^ (x >> 33);
}

uint64_t SuffixDrafter::tri_hash(int32_t a, int32_t b, int32_t c) noexcept {
    const uint64_t ua = static_cast<uint32_t>(a);
    const uint64_t ub = static_cast<uint32_t>(b);
    const uint64_t uc = static_cast<uint32_t>(c);
    return mix64(ua * 0x9E3779B97F4A7C15ull ^ mix64(ub + 0x632BE59BD9B4E019ull) ^ (uc << 1)) | 1ull;
}

SuffixDrafter::SuffixDrafter(int min_match, int max_match, size_t capacity_tokens) noexcept
    : min_match_(std::max(3, min_match)),
      max_match_(std::max(min_match_, max_match)) {
    const size_t min_cap = std::max<size_t>(kFirstCap, capacity_tokens * 2);
    while (max_cap_ < min_cap) max_cap_ <<= 1;
    const size_t cap = std::min(max_cap_, kFirstCap);
    table_.assign(cap, Slot{});
    long_.assign(cap, Slot{});
    mask_ = cap - 1;
}

void SuffixDrafter::clear_tables() noexcept {
    older_.clear();
    for (const uint32_t d : dirty_) {
        (d & kLongBit ? long_ : table_)[d & ~kLongBit] = Slot{};
    }
    dirty_.clear();
    used_[0] = used_[1] = 0;
}

void SuffixDrafter::reset() noexcept {
    hist_.clear();
    clear_tables();
    cursor_ = {};
    renames_ = {};
}

void SuffixDrafter::grow() {
    const size_t cap = std::min(max_cap_, (mask_ + 1) * 2);
    if (cap == mask_ + 1) return;
    std::vector<Slot> old[2] = {std::move(table_), std::move(long_)};
    table_.assign(cap, Slot{});
    long_.assign(cap, Slot{});
    mask_ = cap - 1;
    std::vector<uint32_t> was = std::move(dirty_);
    dirty_.clear();
    used_[0] = used_[1] = 0;
    for (const uint32_t d : was) {
        const bool is_long = (d & kLongBit) != 0;
        const Slot& s = old[is_long ? 1 : 0][d & ~kLongBit];
        Slot* dst = find_slot(is_long ? long_ : table_, s.key, true);
        if (dst) *dst = s;
    }
}

uint64_t SuffixDrafter::key_at(size_t end) const noexcept {
    return tri_hash(hist_[end - 2], hist_[end - 1], hist_[end]);
}

uint64_t SuffixDrafter::long_key_at(size_t end) const noexcept {
    uint64_t h = 0x9E3779B97F4A7C15ull;
    for (int i = 0; i < kLongOrder; ++i) {
        h = mix64(h ^ static_cast<uint32_t>(hist_[end - static_cast<size_t>(i)])) +
            static_cast<uint64_t>(i);
    }
    return h | 1ull;
}

SuffixDrafter::Slot* SuffixDrafter::find_slot(std::vector<Slot>& table, uint64_t key, bool insert) {
    const bool is_long = (&table == &long_);
    for (size_t i = key & mask_, probes = 0; probes <= mask_; i = (i + 1) & mask_, ++probes) {
        Slot& s = table[i];
        if (s.key == key) return &s;
        if (s.key == 0) {
            if (!insert) return nullptr;
            s.key = key;
            dirty_.push_back(static_cast<uint32_t>(i) | (is_long ? kLongBit : 0u));
            ++used_[is_long ? 1 : 0];
            return &s;
        }
    }
    return nullptr;
}

const SuffixDrafter::Slot* SuffixDrafter::find_slot_ro(const std::vector<Slot>& table, uint64_t key) const noexcept {
    for (size_t i = key & mask_, probes = 0; probes <= mask_; i = (i + 1) & mask_, ++probes) {
        const Slot& s = table[i];
        if (s.key == key) return &s;
        if (s.key == 0) return nullptr;
    }
    return nullptr;
}

void SuffixDrafter::push(Slot* s, size_t end) {
    if (!s) return;
    if (s->latest) {
        if (!s->older) {
            older_.emplace_back();
            s->older = static_cast<uint32_t>(older_.size());
        }
        auto& prev = older_[s->older - 1].pos;
        for (int w = kWays - 2; w > 0; --w) {
            prev[w] = prev[w - 1];
        }
        prev[0] = s->latest;
    }
    s->latest = static_cast<uint32_t>(end);
}

template <class At>
int32_t SuffixDrafter::expect(Cursor& c, const Renames& r, const At& at, size_t end, bool* hit_rename) {
    const size_t stop = std::min(end, r.prompt);
    const bool enter = (c.rename < 0 && c.next < stop);
    for (int i = 0, longest = 0; enter && i < kRenames; ++i) {
        const Rename& x = r.kept[i];
        if (x.n_from <= longest) continue;
        int k = 0;
        while (k < x.n_from && c.next + static_cast<size_t>(k) < stop &&
               at(c.next + static_cast<size_t>(k)) == x.from[k]) {
            ++k;
        }
        if (k == x.n_from) {
            c.rename = i;
            longest = k;
        }
    }
    if (c.rename < 0) return at(c.next);
    if (hit_rename) *hit_rename = true;
    return r.kept[c.rename].to[c.written];
}

template <class At>
bool SuffixDrafter::follow(Cursor& c, const Renames& r, int32_t token, const At& at, size_t end, bool* hit_rename) {
    if (c.next >= end || expect(c, r, at, end, hit_rename) != token) return false;
    ++c.match;
    if (c.rename < 0) {
        ++c.next;
    } else {
        const Rename& x = r.kept[c.rename];
        if (++c.written == x.n_to) {
            c.next += static_cast<size_t>(x.n_from);
            c.rename = -1;
            c.written = 0;
        }
    }
    return true;
}

template <class At>
int SuffixDrafter::read(Cursor c, const Renames& r, const At& at, size_t end, int max_k, int32_t* out, bool* hit_rename) {
    int k = 0;
    while (k < max_k && c.next < end) {
        out[k] = expect(c, r, at, end, hit_rename);
        follow(c, r, out[k++], at, end, hit_rename);
    }
    return k;
}

template <class At>
void SuffixDrafter::learn_rename(Cursor& c, Renames& r, const At& at, size_t end) {
    constexpr int kResync = 3;
    const int n_to = static_cast<int>(end - r.reply) - kResync;
    if (n_to < 0) return;
    const int max_from = static_cast<int>(std::min<int64_t>(
        kRenameLen, static_cast<int64_t>(r.prompt - r.source) - kResync));
    auto resyncs = [&](int n_from) {
        int k = 0;
        while (k < kResync &&
               at(r.reply + static_cast<size_t>(n_to + k)) ==
                   at(r.source + static_cast<size_t>(n_from + k))) {
            ++k;
        }
        return k == kResync;
    };
    int n_from = 0;
    while (n_from <= max_from && !resyncs(n_from)) ++n_from;
    if (n_from > max_from && n_to < kRenameLen) return;
    const size_t source = r.source;
    r.source = 0;
    if (n_from == 0 || n_from > max_from || n_to == 0) return;
    Rename found;
    for (; found.n_from < n_from; ++found.n_from) {
        found.from[found.n_from] = at(source + static_cast<size_t>(found.n_from));
    }
    for (; found.n_to < n_to; ++found.n_to) {
        found.to[found.n_to] = at(r.reply + static_cast<size_t>(found.n_to));
    }
    Rename* slot = std::find_if(r.kept, r.kept + kRenames, [&](const Rename& x) {
        return x.n_from == 0 ||
               (x.n_from == n_from && std::equal(x.from, x.from + n_from, found.from));
    });
    if (slot == r.kept + kRenames) {
        slot = &r.kept[r.evict];
        r.evict = (r.evict + 1) % kRenames;
    }
    if (c.rename == static_cast<int>(slot - r.kept)) c = {};
    *slot = found;
}

template <class At>
void SuffixDrafter::advance(Cursor& c, Renames& r, const At& at, size_t end) {
    while (c.next != 0 && !follow(c, r, at(end), at, end)) {
        if (c.rename >= 0) {
            r.kept[c.rename].n_from = 0;
            c.rename = -1;
            if (c.written == 0) continue;
        }
        r.source = (c.next < r.prompt) ? c.next : 0;
        r.reply = end - static_cast<size_t>(c.written);
        c = {};
    }
    if (r.source != 0) learn_rename(c, r, at, end + 1);
}

void SuffixDrafter::rebuild_index_from_hist() {
    clear_tables();
    for (size_t end = 2; end < hist_.size(); ++end) {
        if (std::max(used_[0], used_[1]) * 2 >= mask_ + 1) grow();
        push(find_slot(table_, key_at(end), true), end);
        if (end >= static_cast<size_t>(kLongOrder - 1)) {
            push(find_slot(long_, long_key_at(end), true), end);
        }
    }
}

void SuffixDrafter::append(const int32_t* tokens, size_t n) {
    if (!tokens || n == 0) return;
    auto at = [this](size_t q) { return hist_[q]; };
    hist_.reserve(hist_.size() + n);
    for (size_t i = 0; i < n; ++i) {
        hist_.push_back(tokens[i]);
        const size_t end = hist_.size() - 1;
        advance(cursor_, renames_, at, end);
        if (end < 2) continue;
        if (std::max(used_[0], used_[1]) * 2 >= mask_ + 1) grow();
        push(find_slot(table_, key_at(end), true), end);
        if (end >= static_cast<size_t>(kLongOrder - 1)) {
            push(find_slot(long_, long_key_at(end), true), end);
        }
    }
}

void SuffixDrafter::sync(const int32_t* tokens, size_t n) {
    if (!tokens && n > 0) return;
    const size_t h = hist_.size();
    const bool extend = (h <= n) && (h == 0 || std::memcmp(hist_.data(), tokens, h * sizeof(int32_t)) == 0);
    if (!extend) reset();
    cursor_ = {};
    renames_ = {};
    renames_.prompt = n;
    if (n > hist_.size()) {
        append(tokens + hist_.size(), n - hist_.size());
    }
}

void SuffixDrafter::record(int start_pos, const int32_t* toks, int count, bool is_prompt) {
    if (!toks || count <= 0 || start_pos < 0) return;
    const size_t sp = static_cast<size_t>(start_pos);
    const size_t cnt = static_cast<size_t>(count);
    if (sp == 0) {
        // Avoid redundant rebuild when identical prompt prefix is re-recorded.
        if (hist_.size() >= cnt && std::memcmp(hist_.data(), toks, cnt * sizeof(int32_t)) == 0) {
            if (hist_.size() != cnt) {
                hist_.resize(cnt);
                rebuild_index_from_hist();
                cursor_ = {};
                renames_ = {};
            }
            if (is_prompt) renames_.prompt = cnt;
            return;
        }
        reset();
        append(toks, cnt);
        if (is_prompt) renames_.prompt = cnt;
        return;
    }
    if (sp > hist_.size()) return;
    if (sp < hist_.size()) {
        // Overwriting earlier positions invalidates suffix table slots past sp.
        hist_.resize(sp);
        rebuild_index_from_hist();
        cursor_ = {};
        if (renames_.prompt > sp) renames_.prompt = sp;
        renames_.source = 0;
    }
    append(toks, cnt);
    if (is_prompt) renames_.prompt = hist_.size();
}

void SuffixDrafter::truncate(int new_len) {
    if (new_len < 0) new_len = 0;
    const size_t nl = static_cast<size_t>(new_len);
    if (nl < hist_.size()) {
        hist_.resize(nl);
        rebuild_index_from_hist();
        cursor_ = {};
        if (renames_.prompt > nl) renames_.prompt = nl;
        renames_.source = 0;
    }
}

int SuffixDrafter::propose_after(const int32_t* extra,
                                 size_t extra_n,
                                 int max_k,
                                 int32_t* out,
                                 int* match_out,
                                 int* match_end_out,
                                 bool* used_rename_out) const {
    if (match_out) *match_out = 0;
    if (match_end_out) *match_end_out = -1;
    if (used_rename_out) *used_rename_out = false;
    const size_t base_n = hist_.size();
    const size_t tot = base_n + extra_n;
    if (tot < 4 || max_k <= 0 || !out) return 0;
    const size_t cur = tot - 1;
    auto at = [&](size_t idx) -> int32_t {
        return idx < base_n ? hist_[idx] : extra[idx - base_n];
    };

    // Check active cursor first (advancing a local copy through extra[]).
    Cursor look = cursor_;
    Renames local_renames = renames_;
    for (size_t i = 0; i < extra_n; ++i) {
        advance(look, local_renames, at, base_n + i);
    }
    if (look.next != 0 && look.next <= cur) {
        if (match_out) *match_out = std::min(look.match, max_match_);
        bool hit_rename = (look.rename >= 0);
        const size_t src_end = look.next - 1;
        const int n = read(look, local_renames, at, tot, max_k, out, &hit_rename);
        if (used_rename_out) *used_rename_out = hit_rename;
        if (match_end_out && !hit_rename && src_end < base_n) {
            *match_end_out = static_cast<int>(src_end);
        }
        return n;
    }

    // No live cursor: query 8-gram table first, then 3-gram table.
    const uint64_t tkey = tri_hash(at(cur - 2), at(cur - 1), at(cur));
    uint64_t lkey = 0;
    if (tot >= static_cast<size_t>(kLongOrder)) {
        uint64_t h = 0x9E3779B97F4A7C15ull;
        for (int i = 0; i < kLongOrder; ++i) {
            h = mix64(h ^ static_cast<uint32_t>(at(cur - static_cast<size_t>(i)))) +
                static_cast<uint64_t>(i);
        }
        lkey = h | 1ull;
    }
    const Slot* slots[2] = {
        tot >= static_cast<size_t>(kLongOrder) ? find_slot_ro(long_, lkey) : nullptr,
        find_slot_ro(table_, tkey)
    };
    size_t best_end = 0;
    int best_len = 0;
    // Check inside extra[] tail first (recent repeat not yet indexed).
    if (cur > base_n) {
        for (size_t p = cur - 1; p >= base_n && p < cur; --p) {
            int len = 0;
            while (len < max_match_ && len <= static_cast<int>(p) &&
                   at(p - static_cast<size_t>(len)) == at(cur - static_cast<size_t>(len))) {
                ++len;
            }
            if (len > best_len) {
                best_len = len;
                best_end = p;
            }
            if (p == 0) break;
        }
    }
    for (const Slot* s : slots) {
        if (!s) continue;
        const uint32_t* prev = s->older ? older_[s->older - 1].pos : nullptr;
        const int ways = prev ? kWays : 1;
        for (int w = 0; w < ways; ++w) {
            const size_t p = w ? static_cast<size_t>(prev[w - 1]) : static_cast<size_t>(s->latest);
            if (!p) break;
            if (p >= cur) continue;
            int len = 0;
            while (len < max_match_ && len <= static_cast<int>(p) &&
                   at(p - static_cast<size_t>(len)) == at(cur - static_cast<size_t>(len))) {
                ++len;
            }
            if (len > best_len) {
                best_len = len;
                best_end = p;
            }
        }
    }
    if (best_len < min_match_) return 0;

    // Lock cursor onto the winning source so subsequent rounds stay aligned
    // (only when extra_n <= 1, i.e., standard anchor query; read() uses the
    // local copy cleanly).
    if (extra_n == 1 && best_end + 1 <= cur) {
        // extra[0] (anchor) is not yet appended to hist_; lock cursor onto best_end
        // so the subsequent record(anchor) advances it cleanly to best_end + 1.
        cursor_ = {};
        cursor_.next = best_end;
        cursor_.match = best_len - 1;
        renames_.prompt = local_renames.prompt;
    }
    if (match_out) *match_out = best_len;
    bool hit_rename = false;
    Cursor read_cur{};
    read_cur.next = best_end + 1;
    read_cur.match = best_len;
    const int n = read(read_cur, local_renames, at, tot, max_k, out, &hit_rename);
    if (used_rename_out) *used_rename_out = hit_rename;
    if (match_end_out && !hit_rename && best_end < base_n) {
        *match_end_out = static_cast<int>(best_end);
    }
    return n;
}

} // namespace aila::spec
