#include "MusePrefixCache.hpp"
#include "base/Profiling.hpp"

#include <algorithm>
#include <cstring>
#include <limits>

namespace aila::muse {

namespace {

constexpr uint64_t kFnvOffset = 14695981039346656037ULL;
constexpr uint64_t kFnvPrime = 1099511628211ULL;

void copy_bytes_to_host(Context& ctx, void* dst, const void* src, size_t bytes, bool src_on_host) {
    if (bytes == 0) return;
    if (src_on_host) {
        std::memcpy(dst, src, bytes);
    } else {
        ctx.queue().memcpy(dst, src, bytes);
    }
}

void copy_bytes_from_host(Context& ctx, void* dst, const void* src, size_t bytes, bool dst_on_host) {
    if (bytes == 0) return;
    if (dst_on_host) {
        std::memcpy(dst, src, bytes);
    } else {
        ctx.queue().memcpy(dst, src, bytes);
    }
}

} // namespace

MusePrefixCache::MusePrefixCache(size_t budget_bytes)
    : budget_bytes_(budget_bytes) {}

uint64_t MusePrefixCache::HashBlock(uint64_t seed, const int* toks, int count) noexcept {
    uint64_t h = (seed == 0) ? kFnvOffset : seed;
    const uint8_t* p = reinterpret_cast<const uint8_t*>(toks);
    const size_t n = static_cast<size_t>(count) * sizeof(int);
    for (size_t i = 0; i < n; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= kFnvPrime;
    }
    return (h == 0) ? 1ULL : h;
}

void MusePrefixCache::Clear() {
    std::lock_guard<std::mutex> lk(mu_);
    nodes_.clear();
    total_bytes_ = 0;
    stats_.total_bytes = 0;
    stats_.node_count = 0;
}

MusePrefixCache::Stats MusePrefixCache::GetStats() const {
    std::lock_guard<std::mutex> lk(mu_);
    Stats s = stats_;
    s.total_bytes = total_bytes_;
    s.node_count = nodes_.size();
    return s;
}

bool MusePrefixCache::VerifyChain(const Node* leaf,
                                  const std::vector<int>& history,
                                  int start_pos,
                                  const int* incoming_tokens,
                                  int max_skip) const noexcept {
    const Node* cur = leaf;
    while (cur) {
        if (cur->end_pos > start_pos + max_skip) return false;
        const int len = cur->end_pos - cur->start_pos;
        if (static_cast<int>(cur->tokens_delta.size()) != len) return false;
        for (int i = 0; i < len; ++i) {
            const int pos = cur->start_pos + i;
            const int expect = (pos < start_pos)
                ? history[static_cast<size_t>(pos)]
                : incoming_tokens[pos - start_pos];
            if (cur->tokens_delta[static_cast<size_t>(i)] != expect) return false;
        }
        if (cur->parent_hash == 0) break;
        auto it = nodes_.find(cur->parent_hash);
        if (it == nodes_.end()) return false;
        cur = it->second.get();
    }
    return true;
}

void MusePrefixCache::EvictIfNeeded(size_t extra_bytes, uint64_t protect_hash) {
    while (total_bytes_ + extra_bytes > budget_bytes_ && !nodes_.empty()) {
        uint64_t victim = 0;
        uint64_t best_lru = std::numeric_limits<uint64_t>::max();
        for (const auto& [h, np] : nodes_) {
            if (h == protect_hash || np->child_count > 0) continue;
            if (np->last_used < best_lru) {
                best_lru = np->last_used;
                victim = h;
            }
        }
        if (victim == 0) break;
        auto it = nodes_.find(victim);
        if (it == nodes_.end()) break;
        const uint64_t parent = it->second->parent_hash;
        const size_t freed = it->second->bytes;
        nodes_.erase(it);
        total_bytes_ = (total_bytes_ > freed) ? (total_bytes_ - freed) : 0;
        ++stats_.evicted_nodes;
        if (parent != 0) {
            auto pit = nodes_.find(parent);
            if (pit != nodes_.end() && pit->second->child_count > 0) {
                --pit->second->child_count;
            }
        }
    }
}

bool MusePrefixCache::HasCheckpoint(const std::vector<int>& full_tokens, int end_pos) const {
    if (budget_bytes_ == 0 || end_pos < kMinSaveTokens) return false;
    const int save_end = (end_pos / kBlockTokens) * kBlockTokens;
    if (save_end < kMinSaveTokens || static_cast<int>(full_tokens.size()) < save_end) return false;
    uint64_t h = 0;
    for (int b0 = 0; b0 < save_end; b0 += kBlockTokens) {
        h = HashBlock(h, full_tokens.data() + b0, kBlockTokens);
    }
    std::lock_guard<std::mutex> lk(mu_);
    auto it = nodes_.find(h);
    return it != nodes_.end() && it->second->end_pos == save_end;
}

void MusePrefixCache::SaveCheckpoint(const std::vector<int>& full_tokens,
                                     int end_pos,
                                     const std::vector<StageKvView>& stages,
                                     DraftKvBlob df2_kv) {
    if (budget_bytes_ == 0 || end_pos < kMinSaveTokens) return;
    const int save_end = (end_pos / kBlockTokens) * kBlockTokens;
    if (save_end < kMinSaveTokens || static_cast<int>(full_tokens.size()) < save_end) return;

    // Locate deepest existing checkpoint ancestor on 64-token boundaries.
    uint64_t cur_h = 0;
    uint64_t parent_h = 0;
    int parent_end = 0;
    {
        std::lock_guard<std::mutex> lk(mu_);
        for (int b0 = 0; b0 < save_end; b0 += kBlockTokens) {
            cur_h = HashBlock(cur_h, full_tokens.data() + b0, kBlockTokens);
            auto it = nodes_.find(cur_h);
            if (it != nodes_.end() && it->second->end_pos == b0 + kBlockTokens) {
                parent_h = cur_h;
                parent_end = b0 + kBlockTokens;
            }
        }
        if (parent_end == save_end) {
            nodes_[parent_h]->last_used = ++clock_;
            return; // already cached
        }
    }

    const int delta_rows = save_end - parent_end;
    if (delta_rows <= 0) return;

    auto node = std::make_unique<Node>();
    node->hash = cur_h;
    node->parent_hash = parent_h;
    node->start_pos = parent_end;
    node->end_pos = save_end;
    node->tokens_delta.assign(full_tokens.begin() + parent_end, full_tokens.begin() + save_end);
    node->stages.resize(stages.size());
    size_t node_bytes = node->tokens_delta.size() * sizeof(int);

    bool need_sync_any = false;
    for (size_t si = 0; si < stages.size(); ++si) {
        const auto& sv = stages[si];
        if (!sv.ctx) return;
        auto& snap = node->stages[si];
        snap.globals.resize(sv.layers.size());
        snap.rings.resize(sv.layers.size());
        bool stage_used_queue = false;

        for (size_t li = 0; li < sv.layers.size(); ++li) {
            const auto& kv = sv.layers[li];
            if (!kv.k || !kv.v || kv.head_dim <= 0 || kv.kv_heads <= 0) continue;
            const size_t elem_sz = kv.int8_kv ? sizeof(int8_t) : sizeof(uint16_t);
            const size_t row_bytes = static_cast<size_t>(kv.head_dim) * elem_sz;

            if (!kv.ring) {
                auto& gd = snap.globals[li];
                const size_t head_delta_bytes = static_cast<size_t>(delta_rows) * row_bytes;
                gd.k.resize(static_cast<size_t>(kv.kv_heads) * head_delta_bytes);
                gd.v.resize(static_cast<size_t>(kv.kv_heads) * head_delta_bytes);
                if (kv.int8_kv && kv.k_scale && kv.v_scale) {
                    gd.ks.resize(static_cast<size_t>(kv.kv_heads) * static_cast<size_t>(delta_rows));
                    gd.vs.resize(static_cast<size_t>(kv.kv_heads) * static_cast<size_t>(delta_rows));
                }
                for (int h = 0; h < kv.kv_heads; ++h) {
                    const size_t src_row = static_cast<size_t>(h) * static_cast<size_t>(kv.rows) + parent_end;
                    const size_t dst_off = static_cast<size_t>(h) * head_delta_bytes;
                    copy_bytes_to_host(*sv.ctx, gd.k.data() + dst_off,
                                       static_cast<const uint8_t*>(kv.k) + src_row * row_bytes,
                                       head_delta_bytes, kv.on_host);
                    copy_bytes_to_host(*sv.ctx, gd.v.data() + dst_off,
                                       static_cast<const uint8_t*>(kv.v) + src_row * row_bytes,
                                       head_delta_bytes, kv.on_host);
                    if (kv.int8_kv && kv.k_scale && kv.v_scale) {
                        const size_t s_dst = static_cast<size_t>(h) * static_cast<size_t>(delta_rows);
                        copy_bytes_to_host(*sv.ctx, gd.ks.data() + s_dst,
                                           kv.k_scale + src_row,
                                           static_cast<size_t>(delta_rows) * sizeof(float), kv.on_host);
                        copy_bytes_to_host(*sv.ctx, gd.vs.data() + s_dst,
                                           kv.v_scale + src_row,
                                           static_cast<size_t>(delta_rows) * sizeof(float), kv.on_host);
                    }
                }
                if (!kv.on_host) stage_used_queue = true;
                node_bytes += gd.k.size() + gd.v.size() + (gd.ks.size() + gd.vs.size()) * sizeof(float);
            } else {
                const int live = std::min(save_end, kv.window > 0 ? kv.window : kv.rows);
                const int start_tok = save_end - live;
                auto& rt = snap.rings[li];
                rt.live_rows = live;
                const size_t head_bytes = static_cast<size_t>(live) * row_bytes;
                rt.k.resize(static_cast<size_t>(kv.kv_heads) * head_bytes);
                rt.v.resize(static_cast<size_t>(kv.kv_heads) * head_bytes);
                const int s0 = start_tok % kv.rows;
                const int first_part = std::min(live, kv.rows - s0);
                const int second_part = live - first_part;
                for (int h = 0; h < kv.kv_heads; ++h) {
                    const size_t src_base = static_cast<size_t>(h) * static_cast<size_t>(kv.rows);
                    const size_t dst_base = static_cast<size_t>(h) * head_bytes;
                    copy_bytes_to_host(*sv.ctx, rt.k.data() + dst_base,
                                       static_cast<const uint8_t*>(kv.k) + (src_base + s0) * row_bytes,
                                       static_cast<size_t>(first_part) * row_bytes, false);
                    copy_bytes_to_host(*sv.ctx, rt.v.data() + dst_base,
                                       static_cast<const uint8_t*>(kv.v) + (src_base + s0) * row_bytes,
                                       static_cast<size_t>(first_part) * row_bytes, false);
                    if (second_part > 0) {
                        const size_t off1 = static_cast<size_t>(first_part) * row_bytes;
                        copy_bytes_to_host(*sv.ctx, rt.k.data() + dst_base + off1,
                                           static_cast<const uint8_t*>(kv.k) + src_base * row_bytes,
                                           static_cast<size_t>(second_part) * row_bytes, false);
                        copy_bytes_to_host(*sv.ctx, rt.v.data() + dst_base + off1,
                                           static_cast<const uint8_t*>(kv.v) + src_base * row_bytes,
                                           static_cast<size_t>(second_part) * row_bytes, false);
                    }
                }
                stage_used_queue = true;
                node_bytes += rt.k.size() + rt.v.size();
            }
        }

        if (stage_used_queue) {
            sv.ctx->queue().wait();
            need_sync_any = true;
        }
    }
    (void)need_sync_any;

    if (df2_kv.valid() && df2_kv.start_pos + df2_kv.count == save_end) {
        node_bytes += df2_kv.bytes.size();
        node->df2_kv = std::move(df2_kv);
    }
    if (node_bytes > budget_bytes_) return;
    node->bytes = node_bytes;

    std::lock_guard<std::mutex> lk(mu_);
    if (nodes_.count(cur_h)) return;
    EvictIfNeeded(node_bytes, parent_h);
    if (total_bytes_ + node_bytes > budget_bytes_) return;
    if (parent_h != 0) {
        auto pit = nodes_.find(parent_h);
        if (pit == nodes_.end()) return; // parent evicted unexpectedly
        ++pit->second->child_count;
    }
    node->last_used = ++clock_;
    total_bytes_ += node_bytes;
    nodes_.emplace(cur_h, std::move(node));
    ++stats_.saved_nodes;
}

int MusePrefixCache::TryRestore(const std::vector<int>& history,
                                int start_pos,
                                const int* incoming_tokens,
                                int max_skip,
                                const std::vector<StageKvView>& stages,
                                const DraftKvRestoreFn& restore_df2,
                                bool* out_df2_restored) {
    if (out_df2_restored) *out_df2_restored = false;
    if (budget_bytes_ == 0 || max_skip < kBlockTokens) return 0;
    const int total_avail = start_pos + max_skip;
    const int aligned_end = (total_avail / kBlockTokens) * kBlockTokens;
    if (aligned_end <= start_pos || aligned_end < kMinSaveTokens) return 0;

    std::lock_guard<std::mutex> lk(mu_);
    std::vector<const Node*> chain;
    const Node* best = nullptr;
    {
        ++stats_.lookups;
        if (nodes_.empty()) return 0;

        uint64_t h = 0;
        for (int b0 = 0; b0 < aligned_end; b0 += kBlockTokens) {
            int tmp[kBlockTokens];
            const int* blk_ptr = nullptr;
            if (b0 + kBlockTokens <= start_pos) {
                blk_ptr = history.data() + b0;
            } else if (b0 >= start_pos) {
                blk_ptr = incoming_tokens + (b0 - start_pos);
            } else {
                for (int i = 0; i < kBlockTokens; ++i) {
                    const int p = b0 + i;
                    tmp[i] = (p < start_pos) ? history[static_cast<size_t>(p)] : incoming_tokens[p - start_pos];
                }
                blk_ptr = tmp;
            }
            h = HashBlock(h, blk_ptr, kBlockTokens);
            auto it = nodes_.find(h);
            if (it != nodes_.end() && it->second->end_pos == b0 + kBlockTokens &&
                it->second->end_pos > start_pos && it->second->stages.size() == stages.size()) {
                best = it->second.get();
            }
        }
        if (!best || !VerifyChain(best, history, start_pos, incoming_tokens, max_skip)) {
            return 0;
        }
        // Collect ancestor chain needed to cover [start_pos, best->end_pos).
        const Node* cur = best;
        while (cur && cur->end_pos > start_pos) {
            chain.push_back(cur);
            cur->last_used = ++clock_;
            if (cur->parent_hash == 0) break;
            auto pit = nodes_.find(cur->parent_hash);
            if (pit == nodes_.end()) return 0;
            cur = pit->second.get();
        }
        best->last_used = ++clock_;
        ++stats_.hits;
        stats_.skipped_tokens += static_cast<uint64_t>(best->end_pos - start_pos);
    }

    // Restore from oldest missing ancestor up to `best`.
    std::reverse(chain.begin(), chain.end());
    for (size_t si = 0; si < stages.size(); ++si) {
        const auto& sv = stages[si];
        if (!sv.ctx) return 0;
        bool stage_used_queue = false;

        // 1. Global KV deltas
        for (const Node* nd : chain) {
            const auto& snap = nd->stages[si];
            const int d_rows = nd->end_pos - nd->start_pos;
            for (size_t li = 0; li < sv.layers.size(); ++li) {
                const auto& kv = sv.layers[li];
                if (kv.ring || !kv.k || !kv.v) continue;
                const auto& gd = snap.globals[li];
                const size_t elem_sz = kv.int8_kv ? sizeof(int8_t) : sizeof(uint16_t);
                const size_t row_bytes = static_cast<size_t>(kv.head_dim) * elem_sz;
                const size_t head_delta_bytes = static_cast<size_t>(d_rows) * row_bytes;
                for (int h = 0; h < kv.kv_heads; ++h) {
                    const size_t dst_row = static_cast<size_t>(h) * static_cast<size_t>(kv.rows) + nd->start_pos;
                    const size_t src_off = static_cast<size_t>(h) * head_delta_bytes;
                    copy_bytes_from_host(*sv.ctx,
                                         static_cast<uint8_t*>(kv.k) + dst_row * row_bytes,
                                         gd.k.data() + src_off, head_delta_bytes, kv.on_host);
                    copy_bytes_from_host(*sv.ctx,
                                         static_cast<uint8_t*>(kv.v) + dst_row * row_bytes,
                                         gd.v.data() + src_off, head_delta_bytes, kv.on_host);
                    if (kv.int8_kv && kv.k_scale && kv.v_scale) {
                        const size_t s_src = static_cast<size_t>(h) * static_cast<size_t>(d_rows);
                        copy_bytes_from_host(*sv.ctx, kv.k_scale + dst_row,
                                             gd.ks.data() + s_src,
                                             static_cast<size_t>(d_rows) * sizeof(float), kv.on_host);
                        copy_bytes_from_host(*sv.ctx, kv.v_scale + dst_row,
                                             gd.vs.data() + s_src,
                                             static_cast<size_t>(d_rows) * sizeof(float), kv.on_host);
                    }
                }
                if (!kv.on_host) stage_used_queue = true;
            }
        }

        // 2. Sliding ring tail from `best` node.
        const auto& end_snap = best->stages[si];
        for (size_t li = 0; li < sv.layers.size(); ++li) {
            const auto& kv = sv.layers[li];
            if (!kv.ring || !kv.k || !kv.v) continue;
            const auto& rt = end_snap.rings[li];
            const int live = rt.live_rows;
            if (live <= 0) continue;
            const size_t row_bytes = static_cast<size_t>(kv.head_dim) * sizeof(uint16_t);
            const size_t head_bytes = static_cast<size_t>(live) * row_bytes;
            const int start_tok = best->end_pos - live;
            const int s0 = start_tok % kv.rows;
            const int first_part = std::min(live, kv.rows - s0);
            const int second_part = live - first_part;
            for (int h = 0; h < kv.kv_heads; ++h) {
                const size_t dst_base = static_cast<size_t>(h) * static_cast<size_t>(kv.rows);
                const size_t src_base = static_cast<size_t>(h) * head_bytes;
                copy_bytes_from_host(*sv.ctx,
                                     static_cast<uint8_t*>(kv.k) + (dst_base + s0) * row_bytes,
                                     rt.k.data() + src_base,
                                     static_cast<size_t>(first_part) * row_bytes, false);
                copy_bytes_from_host(*sv.ctx,
                                     static_cast<uint8_t*>(kv.v) + (dst_base + s0) * row_bytes,
                                     rt.v.data() + src_base,
                                     static_cast<size_t>(first_part) * row_bytes, false);
                if (second_part > 0) {
                    const size_t off1 = static_cast<size_t>(first_part) * row_bytes;
                    copy_bytes_from_host(*sv.ctx,
                                         static_cast<uint8_t*>(kv.k) + dst_base * row_bytes,
                                         rt.k.data() + src_base + off1,
                                         static_cast<size_t>(second_part) * row_bytes, false);
                    copy_bytes_from_host(*sv.ctx,
                                         static_cast<uint8_t*>(kv.v) + dst_base * row_bytes,
                                         rt.v.data() + src_base + off1,
                                         static_cast<size_t>(second_part) * row_bytes, false);
                }
            }
            stage_used_queue = true;
        }
        if (stage_used_queue) {
            sv.ctx->queue().wait();
        }
    }

    if (restore_df2 && best->df2_kv.valid() &&
        best->df2_kv.start_pos + best->df2_kv.count == best->end_pos) {
        const bool ok = restore_df2(best->end_pos, best->df2_kv.start_pos, best->df2_kv.count,
                                    best->df2_kv.bytes.data(), best->df2_kv.bytes.size());
        if (ok) {
            ++stats_.df2_restores;
            if (out_df2_restored) *out_df2_restored = true;
        }
    }

    return best->end_pos - start_pos;
}

} // namespace aila::muse
