#include "memory/BatchSlotManager.hpp"

#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace aila::memory;

void expect(bool cond, const std::string& msg) {
    if (!cond) throw std::runtime_error("BatchSlotManagerTests FAILED: " + msg);
}

struct FakePlan {
    int id = 0;
    int* destroy_count = nullptr;
    FakePlan(int i, int* c) : id(i), destroy_count(c) {}
    FakePlan(const FakePlan&) = delete;
    FakePlan& operator=(const FakePlan&) = delete;
    ~FakePlan() { if (destroy_count) ++(*destroy_count); }
};

void test_slot_lifecycle_aba_and_cross_owner() {
    BatchSlotManager::Config cfg{};
    cfg.max_batch_size = 4;
    cfg.max_slots = 3;
    cfg.vocab_size = 1000;
    cfg.conv_ring_size = 3;
    cfg.sparse_threshold = 64;
    BatchSlotManager mgr(cfg);
    BatchSlotManager other(cfg);

    auto h0 = mgr.AcquireSlot(128);
    auto h1 = mgr.AcquireSlot(128);
    auto h2 = mgr.AcquireSlot(128);
    expect(h0.slot_id == 0 && h1.slot_id == 1 && h2.slot_id == 2, "Slot IDs must allocate ascending");
    expect(mgr.ActiveSlotCount() == 3, "ActiveSlotCount must be 3");
    expect(!mgr.TryAcquireSlot(128).has_value(), "Exhausted pool must return nullopt");

    // Release slot 1 and re-acquire: same slot_id reused, session_id strictly incremented (ABA safe)
    const uint64_t released_sid = mgr.ReleaseSlot(h1);
    expect(released_sid == h1.session_id, "ReleaseSlot must return released session_id");
    expect(mgr.ReleaseSlot(h1) == 0, "Double release must be idempotent no-op");
    expect(!mgr.IsValid(h1), "Old handle must be invalid after release");

    auto h1_new = mgr.AcquireSlot(128);
    expect(h1_new.slot_id == 1 && h1_new.session_id > h2.session_id, "Reused slot must have strictly larger session_id");
    expect(!mgr.IsValid(h1), "Stale handle must remain rejected after slot reuse (ABA defense)");

    // Cross-owner rejection
    auto other_h0 = other.AcquireSlot(128);
    expect(other_h0.slot_id == h0.slot_id, "Sanity: same slot_id in different managers");
    expect(!mgr.IsValid(other_h0), "Foreign manager handle must be rejected");
    bool threw_foreign = false;
    try {
        mgr.ValidateHandle(other_h0, "test");
    } catch (const std::invalid_argument&) {
        threw_foreign = true;
    }
    expect(threw_foreign, "ValidateHandle must throw on foreign owner");
}

void test_prepare_commit_and_validation_zero_side_effects() {
    BatchSlotManager::Config cfg{};
    cfg.max_batch_size = 4;
    cfg.max_slots = 8;
    cfg.vocab_size = 1000;
    cfg.conv_ring_size = 3;
    cfg.sparse_threshold = 64;
    BatchSlotManager mgr(cfg);

    KvSlotBinding b0{}, b1{};
    b0.device_ptrs[0] = reinterpret_cast<const void*>(0x1000);
    b1.device_ptrs[0] = reinterpret_cast<const void*>(0x2000);
    auto h0 = mgr.AcquireSlot(100, b0);
    auto h1 = mgr.AcquireSlot(100, b1);
    mgr.AdvanceSingle(h0, 10); // pos=10, conv_head=1
    mgr.AdvanceSingle(h1, 70); // pos=70 >= 64 (sparse), conv_head=1

    // Error cases: empty, duplicate, suspended, overflow
    bool threw = false;
    try { (void)mgr.PrepareBatch(nullptr, 0); } catch (const std::invalid_argument&) { threw = true; }
    expect(threw, "count=0 must throw");

    const BatchSlotHandle dup[2] = {h0, h0};
    threw = false;
    try { (void)mgr.PrepareBatch(dup, 2); } catch (const std::invalid_argument&) { threw = true; }
    expect(threw, "Duplicate slot in batch must throw");

    mgr.SetSuspended(h1, true);
    const BatchSlotHandle pair[2] = {h0, h1};
    threw = false;
    try { (void)mgr.PrepareBatch(pair, 2); } catch (const std::invalid_argument&) { threw = true; }
    expect(threw, "Suspended slot must be rejected by PrepareBatch");
    mgr.SetSuspended(h1, false);

    // Valid prepare & commit
    const auto prep = mgr.PrepareBatch(pair, 2, /*backend_extra=*/0xABCD);
    expect(prep.batch_size == 2 && !prep.is_single_row, "Batch size mismatch");
    expect(prep.sparse_mask == 0x2u, "Only row 1 (pos=70 >= 64) should have sparse bit set");
    expect(prep.max_attention_len == 71, "max_attention_len must be max(11, 71)=71");
    expect(prep.rows[0].position == 10 && prep.rows[0].next_position == 11 && prep.rows[0].conv_head == 1,
           "Row 0 packed fields mismatch");
    expect(prep.rows[1].position == 70 && prep.rows[1].next_position == 71 && prep.rows[1].sparse_active,
           "Row 1 packed fields mismatch");

    mgr.CommitBatch(prep);
    expect(mgr.GetSlot(h0).position == 11 && mgr.GetSlot(h0).conv_head == 2, "CommitBatch row 0 advance mismatch");
    expect(mgr.GetSlot(h1).position == 71 && mgr.GetSlot(h1).conv_head == 2, "CommitBatch row 1 advance mismatch");

    // Stale commit detection when slot mutates between Prepare and Commit
    const auto prep2 = mgr.PrepareBatch(pair, 2);
    mgr.TruncateSlot(h0, 5, 2);
    bool threw_stale = false;
    try { mgr.CommitBatch(prep2); } catch (const std::logic_error&) { threw_stale = true; }
    expect(threw_stale, "Stale PrepareBatch must be rejected by CommitBatch");
    expect(mgr.GetSlot(h0).position == 5 && mgr.GetSlot(h1).position == 71,
           "Rejected CommitBatch must leave zero partial side effects");

    // Capacity overflow check
    auto h_full = mgr.AcquireSlot(4);
    mgr.AdvanceSingle(h_full, 4);
    bool threw_cap = false;
    try { (void)mgr.PrepareBatch(&h_full, 1); } catch (const std::invalid_argument&) { threw_cap = true; }
    expect(threw_cap, "Full capacity slot must throw out_of_range");
}

void test_kv_slot_layout_geometry() {
    KvSlotLayout layout({
        KvLayerSpec{KvLayerKind::FullAttention, 4096, 0, 0},
        KvLayerSpec{KvLayerKind::SlidingWindow, 2080, 2048, 0},
        KvLayerSpec{KvLayerKind::RecurrentLinear, 0, 0, 3},
        KvLayerSpec{KvLayerKind::SparseFull, 4096, 0, 0},
    }, /*sparse_threshold=*/256);

    expect(layout.NumLayers() == 4 && layout.MaxConvRingSize() == 3, "Layout summary mismatch");

    // Sliding window wrap-around at pos=2100 (kv_cap=2080, W=2048)
    const auto sw = layout.ComputeAccess(1, 2100);
    expect(sw.physical_write_pos == 20 && sw.attend_begin == 53 && sw.attend_len == 2048,
           "Sliding window wrap geometry mismatch");
    expect(layout.CanKeepSlidingWindowOnTruncate(1, 2100, 2090), "Recent truncate should keep sliding window");
    expect(!layout.CanKeepSlidingWindowOnTruncate(1, 2100, 10), "Overwritten prefix truncate must return false");

    // SparseFull threshold check
    expect(!layout.ComputeAccess(3, 255).use_sparse && layout.ComputeAccess(3, 256).use_sparse,
           "SparseFull threshold boundary mismatch");

    // CheckedSlotOffsetBytes overflow defense
    expect(KvSlotLayout::CheckedSlotOffsetBytes(3, 1024) == 3072, "CheckedSlotOffsetBytes basic mismatch");
    bool threw_ovf = false;
    try {
        (void)KvSlotLayout::CheckedSlotOffsetBytes(10, (std::numeric_limits<size_t>::max)() / 4);
    } catch (const std::overflow_error&) {
        threw_ovf = true;
    }
    expect(threw_ovf, "CheckedSlotOffsetBytes must detect multiplication overflow");
}

void test_batch_plan_cache_lru_and_invalidation() {
    BatchPlanCache<FakePlan, 4> cache;
    int destroyed = 0;

    auto make_key = [](uint64_t s0, uint64_t s1) {
        BatchIdentityKey k{};
        k.rows = (s1 != 0) ? 2 : 1;
        k.session_ids[0] = s0;
        k.session_ids[1] = s1;
        k.slot_ids[0] = static_cast<uint32_t>(s0);
        k.slot_ids[1] = static_cast<uint32_t>(s1);
        return k;
    };

    // Fill all 4 slots (empty-slot first)
    for (int i = 1; i <= 4; ++i) {
        auto k = make_key(static_cast<uint64_t>(i), static_cast<uint64_t>(i + 10));
        auto lk = cache.LookupOrPrepareInstall(k);
        expect(lk.hit == nullptr && lk.evicted == nullptr && lk.target_slot == static_cast<size_t>(i - 1),
               "Empty slot preference mismatch");
        cache.Install(lk.target_slot, k, std::make_unique<FakePlan>(i, &destroyed));
    }
    expect(cache.Size() == 4, "Cache size must be 4");

    // Touch slot 0 so slot 1 becomes oldest LRU
    auto hit0 = cache.LookupOrPrepareInstall(make_key(1, 11));
    expect(hit0.hit != nullptr && hit0.hit->id == 1, "LRU hit mismatch");

    // Insert 5th key -> must evict slot 1 (id=2) and return unique_ptr to caller
    auto k5 = make_key(5, 11);
    auto lk5 = cache.LookupOrPrepareInstall(k5);
    expect(lk5.hit == nullptr && lk5.target_slot == 1 && lk5.evicted != nullptr && lk5.evicted->id == 2,
           "LRU eviction must pick oldest entry (id=2)");
    lk5.evicted.reset();
    expect(destroyed == 1, "Caller-controlled destruction count mismatch");
    cache.Install(lk5.target_slot, k5, std::make_unique<FakePlan>(5, &destroyed));

    // Invalidate session 11 -> removes keys (1,11) and (5,11)
    auto stale = cache.InvalidateSession(11);
    expect(stale.size() == 2 && cache.Size() == 2, "InvalidateSession must remove all combinations containing sid=11");
    stale.clear();
    expect(destroyed == 3, "Destroyed count after InvalidateSession mismatch");

    auto rem = cache.Clear();
    expect(rem.size() == 2 && cache.Size() == 0, "Clear must empty cache");
}

void test_batch_argmax_buffer() {
    BatchArgmaxBuffer buf;
    const BatchArgmaxEntry ok_entries[2] = {{42, false}, {99, false}};
    expect(buf.Publish(2, ok_entries, 1000) && buf.AvailableRows() == 2, "Publish valid argmax failed");

    int32_t out[2] = {-1, -1};
    expect(!buf.Consume(3, out) && buf.AvailableRows() == 0, "Mismatched expected_rows must reject and clear");

    expect(buf.Publish(2, ok_entries, 1000), "Republish failed");
    expect(buf.Consume(2, out) && out[0] == 42 && out[1] == 99 && buf.AvailableRows() == 0,
           "Consume valid argmax failed");

    const BatchArgmaxEntry bad_nf[2] = {{42, false}, {10, true}};
    expect(!buf.Publish(2, bad_nf, 1000) && buf.AvailableRows() == 0, "Nonfinite entry must reject whole batch");

    const BatchArgmaxEntry bad_oob[2] = {{42, false}, {1000, false}};
    expect(!buf.Publish(2, bad_oob, 1000) && buf.AvailableRows() == 0, "Out-of-vocab entry must reject whole batch");
}

} // namespace

int main() {
    try {
        test_slot_lifecycle_aba_and_cross_owner();
        test_prepare_commit_and_validation_zero_side_effects();
        test_kv_slot_layout_geometry();
        test_batch_plan_cache_lru_and_invalidation();
        test_batch_argmax_buffer();
        std::cout << "AilaBatchSlotManagerTests: passed\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << ex.what() << "\n";
        return 1;
    }
}
