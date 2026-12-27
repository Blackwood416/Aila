#include "ops/Ops.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace {

using bf16 = sycl::ext::oneapi::bfloat16;
static_assert(sizeof(bf16) == sizeof(uint16_t), "bf16 must be 16 bits");

void Expect(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

uint16_t Bf16Bits(bf16 value) {
    uint16_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

std::vector<bf16> MakePatternLogits(int rows, int vocab_size) {
    std::vector<bf16> out(static_cast<size_t>(rows) * static_cast<size_t>(vocab_size));
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < vocab_size; ++c) {
            const float val = static_cast<float>(((r * 31 + c * 7) % 113) - 56) * 0.125f;
            out[static_cast<size_t>(r) * static_cast<size_t>(vocab_size) + static_cast<size_t>(c)] =
                bf16(val);
        }
    }
    return out;
}

void VerifyBitExactMasking(
    Context& ctx,
    int rows,
    int vocab_size,
    const std::vector<int>& banned_ids,
    const std::string& label) {
    const std::vector<bf16> initial = MakePatternLogits(rows, vocab_size);
    Tensor logits = Tensor::allocate(ctx, {rows, vocab_size}, aila::DType::bf16);
    ctx.memcpy_h2d(logits.data(), initial.data(), initial.size() * sizeof(bf16));

    ops::mask_banned_logits_bf16(ctx, logits, rows, vocab_size, banned_ids);
    ctx.synchronize();

    std::vector<bf16> actual(initial.size());
    ctx.memcpy_d2h(actual.data(), logits.data(), actual.size() * sizeof(bf16));

    std::unordered_set<int> expected_banned;
    for (int id : banned_ids) {
        if (id >= 0 && id < vocab_size) {
            expected_banned.insert(id);
        }
    }

    const uint16_t expected_mask_bits = Bf16Bits(bf16(-1.0e30f));
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < vocab_size; ++c) {
            const size_t idx =
                static_cast<size_t>(r) * static_cast<size_t>(vocab_size) + static_cast<size_t>(c);
            const uint16_t got = Bf16Bits(actual[idx]);
            const uint16_t want = expected_banned.count(c) ? expected_mask_bits : Bf16Bits(initial[idx]);
            if (got != want) {
                throw std::runtime_error(
                    label + ": mismatch at row=" + std::to_string(r) +
                    " col=" + std::to_string(c) +
                    " got=0x" + std::to_string(got) +
                    " want=0x" + std::to_string(want));
            }
        }
    }
}

void TestSingleAndMultiRowInline(Context& ctx) {
    VerifyBitExactMasking(ctx, 1, 256, {0, 17, 255}, "single-row-inline");
    VerifyBitExactMasking(ctx, 4, 1024, {1, 42, 511, 1023}, "multi-row-4-inline");
    VerifyBitExactMasking(ctx, 8, 512, {0, 1, 2, 3, 256, 511}, "multi-row-8-inline");
    std::cout << "PASS: single-row and multi-row inline masking\n";
}

void TestEarlyReturnAndCacheClearing(Context& ctx) {
    constexpr int kRows = 2;
    constexpr int kVocab = 128;
    const std::vector<bf16> initial = MakePatternLogits(kRows, kVocab);
    Tensor logits = Tensor::allocate(ctx, {kRows, kVocab}, aila::DType::bf16);
    ctx.memcpy_h2d(logits.data(), initial.data(), initial.size() * sizeof(bf16));

    int dummy_token_slot = 0;
    auto arm_caches = [&]() {
        ctx.set_precomputed_argmax(logits.data(), kVocab, 7);
        ctx.set_cached_device_token(&dummy_token_slot, 7);
    };
    auto expect_caches_present = [&](const std::string& where) {
        int token = -1;
        Expect(ctx.consume_precomputed_argmax(logits.data(), kVocab, &token) && token == 7,
               where + ": expected precomputed argmax to remain valid");
        token = -1;
        Expect(ctx.consume_cached_device_token(&dummy_token_slot, &token) && token == 7,
               where + ": expected cached device token to remain valid");
    };
    auto expect_caches_cleared = [&](const std::string& where) {
        int token = -1;
        Expect(!ctx.consume_precomputed_argmax(logits.data(), kVocab, &token),
               where + ": expected precomputed argmax to be cleared");
        Expect(!ctx.consume_cached_device_token(&dummy_token_slot, &token),
               where + ": expected cached device token to be cleared");
    };

    // Early returns must not clear caches or touch logits.
    arm_caches();
    ops::mask_banned_logits_bf16(ctx, logits, 0, kVocab, {5});
    expect_caches_present("rows<=0");

    arm_caches();
    ops::mask_banned_logits_bf16(ctx, logits, kRows, 0, {5});
    expect_caches_present("vocab<=0");

    arm_caches();
    ops::mask_banned_logits_bf16(ctx, logits, kRows, kVocab, {});
    expect_caches_present("empty-banned");

    Tensor invalid_tensor;
    arm_caches();
    ops::mask_banned_logits_bf16(ctx, invalid_tensor, kRows, kVocab, {5});
    expect_caches_present("invalid-tensor");

    // All-out-of-range banned IDs must clear caches while skipping kernel launch / preserving logits.
    arm_caches();
    ops::mask_banned_logits_bf16(ctx, logits, kRows, kVocab, {-10, -1, kVocab, kVocab + 99});
    expect_caches_cleared("all-out-of-range");
    ctx.synchronize();

    std::vector<bf16> actual(initial.size());
    ctx.memcpy_d2h(actual.data(), logits.data(), actual.size() * sizeof(bf16));
    for (size_t i = 0; i < initial.size(); ++i) {
        Expect(Bf16Bits(actual[i]) == Bf16Bits(initial[i]),
               "all-out-of-range modified logits at index " + std::to_string(i));
    }

    // Valid call must clear caches.
    arm_caches();
    ops::mask_banned_logits_bf16(ctx, logits, kRows, kVocab, {-1, 13, kVocab});
    expect_caches_cleared("mixed-valid-and-oob");
    ctx.synchronize();

    std::cout << "PASS: early-return guards, out-of-range handling, and cache clearing\n";
}

void TestDuplicatesAndInlineBoundaries(Context& ctx) {
    constexpr int kRows = 4;
    constexpr int kVocab = 512;

    // Inline duplicates & mixed out-of-range (>32 raw entries, <=32 unique valid IDs).
    std::vector<int> dup_inline;
    for (int rep = 0; rep < 5; ++rep) {
        for (int id : {-3, 0, 5, 19, 128, 511, 512, 999}) {
            dup_inline.push_back(id);
        }
    }
    VerifyBitExactMasking(ctx, kRows, kVocab, dup_inline, "inline-duplicates-and-oob");

    // Exact inline boundaries: 1, 4, 31, 32 with zero device allocations.
    Tensor logits = Tensor::allocate(ctx, {kRows, kVocab}, aila::DType::bf16);
    const std::vector<bf16> initial = MakePatternLogits(kRows, kVocab);
    for (int count : {1, 4, 31, 32}) {
        std::vector<int> ids;
        ids.reserve(static_cast<size_t>(count));
        for (int i = 0; i < count; ++i) {
            ids.push_back(i * 11 + 3);
        }
        ctx.memcpy_h2d(logits.data(), initial.data(), initial.size() * sizeof(bf16));
        const size_t allocs_before = ctx.device_allocation_count();
        const size_t bytes_before = ctx.current_allocated_bytes();
        ops::mask_banned_logits_bf16(ctx, logits, kRows, kVocab, ids);
        ctx.synchronize();
        Expect(ctx.device_allocation_count() == allocs_before,
               "inline count=" + std::to_string(count) + " unexpectedly allocated device memory");
        Expect(ctx.current_allocated_bytes() == bytes_before,
               "inline count=" + std::to_string(count) + " changed allocated device bytes");

        std::vector<bf16> actual(initial.size());
        ctx.memcpy_d2h(actual.data(), logits.data(), actual.size() * sizeof(bf16));
        std::unordered_set<int> id_set(ids.begin(), ids.end());
        const uint16_t mask_bits = Bf16Bits(bf16(-1.0e30f));
        for (int r = 0; r < kRows; ++r) {
            for (int c = 0; c < kVocab; ++c) {
                const size_t idx =
                    static_cast<size_t>(r) * static_cast<size_t>(kVocab) + static_cast<size_t>(c);
                const uint16_t want = id_set.count(c) ? mask_bits : Bf16Bits(initial[idx]);
                Expect(Bf16Bits(actual[idx]) == want,
                       "inline boundary mismatch for count=" + std::to_string(count));
            }
        }
    }

    std::cout << "PASS: duplicate IDs and inline-path boundaries (<= 32, zero device allocs)\n";
}

void TestOverflowCacheResizeAndRelease(Context& ctx) {
    constexpr int kRows = 4;
    constexpr int kVocab = 2048;

    auto make_ids = [](int count, int stride, int offset) {
        std::vector<int> ids;
        ids.reserve(static_cast<size_t>(count));
        for (int i = 0; i < count; ++i) {
            ids.push_back(offset + i * stride);
        }
        return ids;
    };

    // 33 distinct valid IDs (just over inline capacity).
    const std::vector<int> ids_33 = make_ids(33, 7, 1);
    VerifyBitExactMasking(ctx, kRows, kVocab, ids_33, "overflow-33");

    // 48 distinct valid IDs with duplicates and out-of-range entries.
    std::vector<int> ids_48 = make_ids(48, 13, 2);
    ids_48.push_back(-1);
    ids_48.push_back(kVocab);
    ids_48.push_back(ids_48[0]);
    ids_48.push_back(ids_48[15]);
    VerifyBitExactMasking(ctx, kRows, kVocab, ids_48, "overflow-48-dups-oob");

    // Steady-state cache hit (same IDs and permuted order) must not allocate.
    {
        Tensor logits = Tensor::allocate(ctx, {kRows, kVocab}, aila::DType::bf16);
        const std::vector<bf16> initial = MakePatternLogits(kRows, kVocab);
        ctx.memcpy_h2d(logits.data(), initial.data(), initial.size() * sizeof(bf16));

        const size_t allocs_before = ctx.device_allocation_count();
        const size_t bytes_before = ctx.current_allocated_bytes();

        ops::mask_banned_logits_bf16(ctx, logits, kRows, kVocab, ids_48);
        std::vector<int> ids_48_reversed(ids_48.rbegin(), ids_48.rend());
        ops::mask_banned_logits_bf16(ctx, logits, kRows, kVocab, ids_48_reversed);
        ctx.synchronize();

        Expect(ctx.device_allocation_count() == allocs_before,
               "overflow cache hit unexpectedly allocated device memory");
        Expect(ctx.current_allocated_bytes() == bytes_before,
               "overflow cache hit unexpectedly changed allocated device bytes");
    }

    // Resize up (64) and then reuse smaller list (40 <= 64).
    const std::vector<int> ids_64 = make_ids(64, 17, 5);
    VerifyBitExactMasking(ctx, kRows, kVocab, ids_64, "overflow-resize-64");

    const std::vector<int> ids_40 = make_ids(40, 19, 3);
    VerifyBitExactMasking(ctx, kRows, kVocab, ids_40, "overflow-reuse-40");

    // Context::release_execution_resources must reclaim the workspace device buffer.
    ctx.synchronize();
    Expect(ctx.current_allocated_bytes() >= 64 * sizeof(int),
           "expected overflow workspace device buffer to remain tracked before release");
    ctx.release_execution_resources();
    Expect(ctx.current_allocated_bytes() == 0,
           "expected release_execution_resources to reclaim overflow workspace buffer");

    std::cout << "PASS: overflow path (> 32), caching, resize, and resource release\n";
}

void LegacyFillMaskBaseline(Context& ctx, Tensor& logits, int rows,
                            int vocab_size, const std::vector<int>& banned_ids) {
    if (rows <= 0 || vocab_size <= 0 || banned_ids.empty() || !logits.valid()) {
        return;
    }
    ctx.clear_precomputed_argmax();
    ctx.clear_cached_device_token();
    bf16* base = logits.data_as<bf16>();
    const bf16 mask_val(-1.0e30f);
    for (int r = 0; r < rows; ++r) {
        bf16* row_ptr = base + static_cast<size_t>(r) * static_cast<size_t>(vocab_size);
        for (int id : banned_ids) {
            if (id >= 0 && id < vocab_size) {
                ctx.queue().fill<bf16>(row_ptr + id, mask_val, 1);
            }
        }
    }
}

void RunBenchCase(Context& ctx, int rows, int vocab_size,
                  const std::vector<int>& banned_ids, int iterations) {
    Tensor logits = Tensor::allocate(ctx, {rows, vocab_size}, aila::DType::bf16);
    ctx.queue().memset(logits.data(), 0,
                       static_cast<size_t>(rows) * static_cast<size_t>(vocab_size) * sizeof(bf16));
    ctx.synchronize();

    // Warmup both paths.
    for (int i = 0; i < 20; ++i) {
        LegacyFillMaskBaseline(ctx, logits, rows, vocab_size, banned_ids);
        ops::mask_banned_logits_bf16(ctx, logits, rows, vocab_size, banned_ids);
    }
    ctx.synchronize();

    const auto b0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iterations; ++i) {
        LegacyFillMaskBaseline(ctx, logits, rows, vocab_size, banned_ids);
    }
    const auto b1 = std::chrono::steady_clock::now();
    ctx.synchronize();
    const auto b2 = std::chrono::steady_clock::now();

    const auto k0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iterations; ++i) {
        ops::mask_banned_logits_bf16(ctx, logits, rows, vocab_size, banned_ids);
    }
    const auto k1 = std::chrono::steady_clock::now();
    ctx.synchronize();
    const auto k2 = std::chrono::steady_clock::now();

    const double base_submit_us =
        std::chrono::duration<double, std::micro>(b1 - b0).count() / iterations;
    const double base_total_us =
        std::chrono::duration<double, std::micro>(b2 - b0).count() / iterations;
    const double kern_submit_us =
        std::chrono::duration<double, std::micro>(k1 - k0).count() / iterations;
    const double kern_total_us =
        std::chrono::duration<double, std::micro>(k2 - k0).count() / iterations;

    std::cout << std::fixed << std::setprecision(2)
              << "BENCH rows=" << rows
              << " vocab=" << vocab_size
              << " banned=" << banned_ids.size()
              << " | fill submit=" << base_submit_us << "us total=" << base_total_us << "us"
              << " | kernel submit=" << kern_submit_us << "us total=" << kern_total_us << "us"
              << " | speedup submit=" << (base_submit_us / std::max(kern_submit_us, 1e-6)) << "x"
              << " total=" << (base_total_us / std::max(kern_total_us, 1e-6)) << "x\n";
}

void RunBenchmarks(Context& ctx) {
    constexpr int kVocab = 152064;
    RunBenchCase(ctx, 4, kVocab, {151643, 151644, 151645, 151665}, 500);
    RunBenchCase(ctx, 8, kVocab, {151643, 151644, 151645, 151665, 151666, 151667, 151668, 151669}, 500);
    std::vector<int> overflow_64;
    overflow_64.reserve(64);
    for (int i = 0; i < 64; ++i) {
        overflow_64.push_back(151000 + i * 7);
    }
    RunBenchCase(ctx, 4, kVocab, overflow_64, 200);
}

} // namespace

int main(int argc, char** argv) {
    bool run_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--bench") {
            run_bench = true;
        }
    }

    try {
        Context ctx;
        TestSingleAndMultiRowInline(ctx);
        TestEarlyReturnAndCacheClearing(ctx);
        TestDuplicatesAndInlineBoundaries(ctx);
        TestOverflowCacheResizeAndRelease(ctx);
        if (run_bench) {
            RunBenchmarks(ctx);
        }
        std::cout << "AilaMaskBannedLogitsTests: ALL PASSED\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "FAIL: " << ex.what() << "\n";
        return 1;
    }
}
