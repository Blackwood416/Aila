#pragma once

#include "memory/KvSlotTable.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace aila::memory {

// ABA-safe logical slot handle embedded in each backend's Session object.
struct BatchSlotHandle {
    uint32_t slot_id = kInvalidBatchSlot; // [0, max_slots)
    uint64_t session_id = 0;              // Monotonically unique across manager lifetime
    uint64_t owner_token = 0;             // Identifies owning BatchSlotManager instance

    bool Valid() const noexcept { return slot_id != kInvalidBatchSlot && session_id != 0 && owner_token != 0; }
};

enum class SlotLifecycleState : uint8_t {
    Free = 0,
    Active = 1,
    Suspended = 2,
};

struct BatchSlotState {
    BatchSlotHandle handle{};
    SlotLifecycleState state = SlotLifecycleState::Free;
    int capacity = 0;
    int position = 0;
    int conv_head = 0;
    uint64_t state_gen = 1;
    uint64_t buffer_gen = 1;
    KvSlotBinding binding{};
};

// Composite key uniquely identifying a batch graph / L0 plan combination.
struct BatchIdentityKey {
    int rows = 0;
    uint32_t sparse_mask = 0;
    uint64_t backend_extra = 0;
    std::array<uint32_t, kMaxBatchDecodeRows> slot_ids{};
    std::array<uint64_t, kMaxBatchDecodeRows> session_ids{};
    std::array<uint64_t, kMaxBatchDecodeRows> buffer_gens{};
    std::array<KvSlotBinding, kMaxBatchDecodeRows> bindings{};

    bool operator==(const BatchIdentityKey& o) const noexcept {
        if (rows != o.rows || sparse_mask != o.sparse_mask || backend_extra != o.backend_extra) {
            return false;
        }
        for (int r = 0; r < rows && r < static_cast<int>(kMaxBatchDecodeRows); ++r) {
            const size_t i = static_cast<size_t>(r);
            if (slot_ids[i] != o.slot_ids[i] ||
                session_ids[i] != o.session_ids[i] ||
                buffer_gens[i] != o.buffer_gens[i] ||
                bindings[i] != o.bindings[i]) {
                return false;
            }
        }
        return true;
    }

    bool ContainsSession(uint64_t session_id) const noexcept {
        if (session_id == 0) return false;
        for (int r = 0; r < rows && r < static_cast<int>(kMaxBatchDecodeRows); ++r) {
            if (session_ids[static_cast<size_t>(r)] == session_id) return true;
        }
        return false;
    }

    bool ContainsSlot(uint32_t slot_id) const noexcept {
        if (slot_id == kInvalidBatchSlot) return false;
        for (int r = 0; r < rows && r < static_cast<int>(kMaxBatchDecodeRows); ++r) {
            if (slot_ids[static_cast<size_t>(r)] == slot_id) return true;
        }
        return false;
    }
};

struct PackedDecodeRow {
    int row_index = 0;
    uint32_t slot_id = kInvalidBatchSlot;
    uint64_t session_id = 0;
    uint64_t buffer_gen = 0;
    int position = 0;
    int next_position = 0;
    int capacity = 0;
    int conv_head = 0;
    bool sparse_active = false;
    KvSlotBinding binding{};
};

struct PreparedBatch {
    int batch_size = 0;
    int max_attention_len = 0;
    uint32_t sparse_mask = 0;
    bool is_single_row = false;
    BatchIdentityKey identity_key{};
    std::array<PackedDecodeRow, kMaxBatchDecodeRows> rows{};
    uint64_t prepare_epoch = 0;
};

struct BatchArgmaxEntry {
    int32_t token_id = -1;
    bool nonfinite = false;
};

// Unified consume-once batch argmax buffer across backends (Qwen3.5, Qwen4Exp, etc.).
class BatchArgmaxBuffer {
public:
    void Clear() noexcept {
        rows_ = 0;
        tokens_.fill(-1);
    }

    bool Publish(int rows, const BatchArgmaxEntry* entries, int vocab_size) noexcept {
        Clear();
        if (!entries || rows <= 0 || rows > static_cast<int>(kMaxBatchDecodeRows) || vocab_size <= 0) {
            return false;
        }
        for (int r = 0; r < rows; ++r) {
            if (entries[r].nonfinite || entries[r].token_id < 0 || entries[r].token_id >= vocab_size) {
                Clear();
                return false;
            }
            tokens_[static_cast<size_t>(r)] = entries[r].token_id;
        }
        rows_ = rows;
        return true;
    }

    bool Consume(int expected_rows, int32_t* out_tokens) noexcept {
        const int avail = rows_;
        rows_ = 0;
        if (avail <= 0 || avail != expected_rows || !out_tokens) {
            return false;
        }
        for (int r = 0; r < avail; ++r) {
            out_tokens[r] = tokens_[static_cast<size_t>(r)];
        }
        return true;
    }

    int AvailableRows() const noexcept { return rows_; }

private:
    std::array<int32_t, kMaxBatchDecodeRows> tokens_{};
    int rows_ = 0;
};

// Fixed-capacity LRU cache of compiled batch graphs / L0 command-list plans.
// Returns evicted / invalidated unique_ptr<PlanT> to caller so backends can
// synchronize GPU queues before destroying native L0 handles.
template <typename PlanT, size_t kCapacity>
class BatchPlanCache {
public:
    struct LookupResult {
        PlanT* hit = nullptr;
        size_t target_slot = 0;
        std::unique_ptr<PlanT> evicted;
    };

    LookupResult LookupOrPrepareInstall(const BatchIdentityKey& key) {
        LookupResult res{};
        size_t victim = 0;
        uint64_t oldest_tick = (std::numeric_limits<uint64_t>::max)();
        bool found_empty = false;

        for (size_t i = 0; i < kCapacity; ++i) {
            auto& entry = slots_[i];
            if (entry.plan && entry.key == key) {
                entry.lru_tick = ++tick_;
                res.hit = entry.plan.get();
                res.target_slot = i;
                return res;
            }
            if (!entry.plan && !found_empty) {
                victim = i;
                found_empty = true;
            } else if (!found_empty && entry.lru_tick < oldest_tick) {
                oldest_tick = entry.lru_tick;
                victim = i;
            }
        }

        res.target_slot = victim;
        if (slots_[victim].plan) {
            res.evicted = std::move(slots_[victim].plan);
            slots_[victim].key = BatchIdentityKey{};
            slots_[victim].lru_tick = 0;
        }
        return res;
    }

    void Install(size_t slot, const BatchIdentityKey& key, std::unique_ptr<PlanT> plan) {
        if (slot >= kCapacity) {
            throw std::out_of_range("BatchPlanCache::Install: slot out of range");
        }
        slots_[slot].key = key;
        slots_[slot].lru_tick = plan ? ++tick_ : 0;
        slots_[slot].plan = std::move(plan);
    }

    std::vector<std::unique_ptr<PlanT>> InvalidateSession(uint64_t session_id) {
        std::vector<std::unique_ptr<PlanT>> stale;
        if (session_id == 0) return stale;
        for (auto& entry : slots_) {
            if (entry.plan && entry.key.ContainsSession(session_id)) {
                stale.push_back(std::move(entry.plan));
                entry.key = BatchIdentityKey{};
                entry.lru_tick = 0;
            }
        }
        return stale;
    }

    std::vector<std::unique_ptr<PlanT>> InvalidateSlot(uint32_t slot_id) {
        std::vector<std::unique_ptr<PlanT>> stale;
        if (slot_id == kInvalidBatchSlot) return stale;
        for (auto& entry : slots_) {
            if (entry.plan && entry.key.ContainsSlot(slot_id)) {
                stale.push_back(std::move(entry.plan));
                entry.key = BatchIdentityKey{};
                entry.lru_tick = 0;
            }
        }
        return stale;
    }

    std::vector<std::unique_ptr<PlanT>> Clear() {
        std::vector<std::unique_ptr<PlanT>> stale;
        for (auto& entry : slots_) {
            if (entry.plan) {
                stale.push_back(std::move(entry.plan));
            }
            entry.key = BatchIdentityKey{};
            entry.lru_tick = 0;
        }
        return stale;
    }

    size_t Size() const noexcept {
        size_t n = 0;
        for (const auto& entry : slots_) {
            if (entry.plan) ++n;
        }
        return n;
    }

    static constexpr size_t Capacity() noexcept { return kCapacity; }

private:
    struct Entry {
        BatchIdentityKey key{};
        uint64_t lru_tick = 0;
        std::unique_ptr<PlanT> plan;
    };
    std::array<Entry, kCapacity> slots_{};
    uint64_t tick_ = 0;
};

// Deep module owning session slot allocation/reuse (ABA-safe), ownership validation,
// active-row batch packing (PrepareBatch), transactional step commit (CommitBatch),
// and batch argmax consumption. Pure CPU, zero heap allocations on hot paths.
class BatchSlotManager {
public:
    struct Config {
        int max_batch_size = static_cast<int>(kMaxBatchDecodeRows);
        uint32_t max_slots = 64;
        int vocab_size = 0;
        int conv_ring_size = 0;
        int sparse_threshold = 0;
        KvSlotLayout layout{};
    };

    BatchSlotManager() { Reset(Config{}); }
    explicit BatchSlotManager(Config config) { Reset(std::move(config)); }

    void Reset(Config config) {
        config_ = std::move(config);
        config_.max_batch_size = std::clamp(config_.max_batch_size, 1, static_cast<int>(kMaxBatchDecodeRows));
        if (config_.max_slots == 0) config_.max_slots = 1;
        if (config_.conv_ring_size <= 0 && config_.layout.MaxConvRingSize() > 0) {
            config_.conv_ring_size = config_.layout.MaxConvRingSize();
        }
        if (config_.sparse_threshold <= 0 && config_.layout.SparseThreshold() > 0) {
            config_.sparse_threshold = config_.layout.SparseThreshold();
        }
        static std::atomic<uint64_t> s_next_owner{1};
        owner_token_ = s_next_owner.fetch_add(1, std::memory_order_relaxed);
        next_session_id_ = 1;
        mutation_epoch_ = 1;
        active_count_ = 0;
        slots_.assign(config_.max_slots, BatchSlotState{});
        free_list_.clear();
        free_list_.reserve(config_.max_slots);
        // Push in descending order so pop_back() yields lowest available slot_id first.
        for (uint32_t i = config_.max_slots; i > 0; --i) {
            free_list_.push_back(i - 1);
        }
        argmax_.Clear();
    }

    std::optional<BatchSlotHandle> TryAcquireSlot(int capacity, const KvSlotBinding& binding = {}) {
        if (capacity < 0) {
            throw std::invalid_argument("BatchSlotManager::AcquireSlot: negative capacity");
        }
        if (free_list_.empty()) {
            return std::nullopt;
        }
        const uint32_t slot_id = free_list_.back();
        free_list_.pop_back();
        const uint64_t sid = next_session_id_++;

        auto& st = slots_[slot_id];
        st = BatchSlotState{};
        st.handle = BatchSlotHandle{slot_id, sid, owner_token_};
        st.state = SlotLifecycleState::Active;
        st.capacity = capacity;
        st.position = 0;
        st.conv_head = 0;
        st.state_gen = 1;
        st.buffer_gen = 1;
        st.binding = binding;

        ++active_count_;
        ++mutation_epoch_;
        return st.handle;
    }

    BatchSlotHandle AcquireSlot(int capacity, const KvSlotBinding& binding = {}) {
        auto h = TryAcquireSlot(capacity, binding);
        if (!h.has_value()) {
            throw std::runtime_error("BatchSlotManager::AcquireSlot: slot pool exhausted");
        }
        return *h;
    }

    uint64_t ReleaseSlot(BatchSlotHandle handle) noexcept {
        if (!IsValid(handle)) return 0;
        auto& st = slots_[handle.slot_id];
        const uint64_t released_sid = st.handle.session_id;
        st = BatchSlotState{};
        free_list_.push_back(handle.slot_id);
        if (active_count_ > 0) --active_count_;
        ++mutation_epoch_;
        return released_sid;
    }

    bool IsValid(BatchSlotHandle handle) const noexcept {
        if (!handle.Valid() || handle.owner_token != owner_token_ || handle.slot_id >= slots_.size()) {
            return false;
        }
        const auto& st = slots_[handle.slot_id];
        return st.state != SlotLifecycleState::Free &&
               st.handle.session_id == handle.session_id &&
               st.handle.owner_token == owner_token_;
    }

    void ValidateHandle(BatchSlotHandle handle, const char* caller_tag = "BatchSlotManager") const {
        if (!IsValid(handle)) {
            throw std::invalid_argument(
                std::string(caller_tag ? caller_tag : "BatchSlotManager") +
                ": session does not belong to this loaded model instance");
        }
    }

    const BatchSlotState& GetSlot(BatchSlotHandle handle) const {
        ValidateHandle(handle);
        return slots_[handle.slot_id];
    }

    uint64_t UpdateBinding(BatchSlotHandle handle, const KvSlotBinding& binding) {
        ValidateHandle(handle);
        auto& st = slots_[handle.slot_id];
        st.binding = binding;
        ++st.buffer_gen;
        ++mutation_epoch_;
        return st.buffer_gen;
    }

    void SetSuspended(BatchSlotHandle handle, bool suspended) {
        ValidateHandle(handle);
        auto& st = slots_[handle.slot_id];
        st.state = suspended ? SlotLifecycleState::Suspended : SlotLifecycleState::Active;
        ++mutation_epoch_;
    }

    void ResetSlot(BatchSlotHandle handle) {
        ValidateHandle(handle);
        auto& st = slots_[handle.slot_id];
        st.position = 0;
        st.conv_head = 0;
        ++st.state_gen;
        ++mutation_epoch_;
    }

    int TruncateSlot(BatchSlotHandle handle, int new_length, int restored_conv_head = 0) {
        ValidateHandle(handle);
        auto& st = slots_[handle.slot_id];
        const int clamped = std::clamp(new_length, 0, st.capacity);
        st.position = clamped;
        if (config_.conv_ring_size > 0) {
            st.conv_head = ((restored_conv_head % config_.conv_ring_size) + config_.conv_ring_size) % config_.conv_ring_size;
        } else {
            st.conv_head = 0;
        }
        ++st.state_gen;
        ++mutation_epoch_;
        return clamped;
    }

    void SyncPosition(BatchSlotHandle handle, int new_position, int new_conv_head = -1) {
        ValidateHandle(handle);
        auto& st = slots_[handle.slot_id];
        if (new_position < 0 || new_position > st.capacity) {
            throw std::out_of_range("BatchSlotManager::SyncPosition: position out of capacity");
        }
        st.position = new_position;
        if (new_conv_head >= 0 && config_.conv_ring_size > 0) {
            st.conv_head = new_conv_head % config_.conv_ring_size;
        }
        ++mutation_epoch_;
    }

    void AdvanceSingle(BatchSlotHandle handle, int delta_tokens) {
        ValidateHandle(handle);
        auto& st = slots_[handle.slot_id];
        if (delta_tokens < 0 || st.position + delta_tokens > st.capacity) {
            throw std::out_of_range("BatchSlotManager::AdvanceSingle: sequence length exceeds capacity");
        }
        st.position += delta_tokens;
        if (config_.conv_ring_size > 0 && delta_tokens > 0) {
            st.conv_head = (st.conv_head + delta_tokens) % config_.conv_ring_size;
        }
        ++mutation_epoch_;
    }

    PreparedBatch PrepareBatch(const BatchSlotHandle* handles, size_t count,
                               uint64_t backend_extra_key = 0) const {
        if (!handles || count == 0 || count > static_cast<size_t>(config_.max_batch_size)) {
            throw std::invalid_argument("BatchSlotManager::PrepareBatch: batch size must be in [1, max_batch_size]");
        }
        PreparedBatch prep{};
        prep.batch_size = static_cast<int>(count);
        prep.is_single_row = (count == 1);
        prep.prepare_epoch = mutation_epoch_;
        prep.identity_key.rows = static_cast<int>(count);
        prep.identity_key.backend_extra = backend_extra_key;

        for (size_t r = 0; r < count; ++r) {
            const BatchSlotHandle h = handles[r];
            ValidateHandle(h, "BatchSlotManager::PrepareBatch");
            for (size_t prev = 0; prev < r; ++prev) {
                if (handles[prev].slot_id == h.slot_id) {
                    throw std::invalid_argument("BatchSlotManager::PrepareBatch: duplicate session slot in batch");
                }
            }
            const auto& st = slots_[h.slot_id];
            if (st.state != SlotLifecycleState::Active) {
                throw std::invalid_argument("BatchSlotManager::PrepareBatch: cannot decode a suspended session");
            }
            if (st.position >= st.capacity) {
                throw std::invalid_argument("BatchSlotManager::PrepareBatch: sequence length exceeds max_seq_len");
            }

            const bool sparse_active = (config_.sparse_threshold > 0 && st.position >= config_.sparse_threshold);
            if (sparse_active) {
                prep.sparse_mask |= (1u << static_cast<uint32_t>(r));
            }
            const int next_pos = st.position + 1;
            prep.max_attention_len = std::max(prep.max_attention_len, next_pos);

            PackedDecodeRow& row = prep.rows[r];
            row.row_index = static_cast<int>(r);
            row.slot_id = st.handle.slot_id;
            row.session_id = st.handle.session_id;
            row.buffer_gen = st.buffer_gen;
            row.position = st.position;
            row.next_position = next_pos;
            row.capacity = st.capacity;
            row.conv_head = st.conv_head;
            row.sparse_active = sparse_active;
            row.binding = st.binding;

            prep.identity_key.slot_ids[r] = st.handle.slot_id;
            prep.identity_key.session_ids[r] = st.handle.session_id;
            prep.identity_key.buffer_gens[r] = st.buffer_gen;
            prep.identity_key.bindings[r] = st.binding;
        }
        prep.identity_key.sparse_mask = prep.sparse_mask;
        return prep;
    }

    void CommitBatch(const PreparedBatch& batch) {
        if (batch.batch_size <= 0 || batch.batch_size > config_.max_batch_size) {
            throw std::invalid_argument("BatchSlotManager::CommitBatch: invalid batch size");
        }
        if (batch.prepare_epoch != mutation_epoch_) {
            throw std::logic_error("BatchSlotManager::CommitBatch: stale prepared batch (slot state mutated since PrepareBatch)");
        }
        for (int r = 0; r < batch.batch_size; ++r) {
            const auto& row = batch.rows[static_cast<size_t>(r)];
            auto& st = slots_[row.slot_id];
            if (st.state != SlotLifecycleState::Active || st.handle.session_id != row.session_id) {
                throw std::logic_error("BatchSlotManager::CommitBatch: slot ownership changed");
            }
            st.position = row.next_position;
            if (config_.conv_ring_size > 0) {
                st.conv_head = (row.conv_head + 1) % config_.conv_ring_size;
            }
        }
        ++mutation_epoch_;
    }

    BatchArgmaxBuffer& Argmax() noexcept { return argmax_; }
    const BatchArgmaxBuffer& Argmax() const noexcept { return argmax_; }
    const KvSlotLayout& Layout() const noexcept { return config_.layout; }
    int MaxBatchSize() const noexcept { return config_.max_batch_size; }
    int VocabSize() const noexcept { return config_.vocab_size; }
    uint32_t MaxSlots() const noexcept { return config_.max_slots; }
    uint32_t ActiveSlotCount() const noexcept { return active_count_; }
    uint64_t OwnerToken() const noexcept { return owner_token_; }

private:
    Config config_{};
    uint64_t owner_token_ = 0;
    uint64_t next_session_id_ = 1;
    uint64_t mutation_epoch_ = 1;
    uint32_t active_count_ = 0;
    std::vector<BatchSlotState> slots_;
    std::vector<uint32_t> free_list_;
    BatchArgmaxBuffer argmax_;
};

} // namespace aila::memory
