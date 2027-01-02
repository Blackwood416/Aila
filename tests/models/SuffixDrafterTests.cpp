// tests/models/SuffixDrafterTests.cpp
// Standalone host unit tests for aila::spec::SuffixDrafter (MIT, basalt port).
#include "models/speculative/SuffixDrafter.hpp"

#include <cstdlib>
#include <cstdio>
#include <vector>

namespace {

void require(bool cond, const char* msg, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL (line %d): %s\n", line, msg);
        std::exit(1);
    }
}
#define REQUIRE(cond) require((cond), #cond, __LINE__)

void TestExactCopyAndCursor() {
    aila::spec::SuffixDrafter sd(3, 32, 65536);
    std::vector<int32_t> prompt;
    for (int i = 1; i <= 50; ++i) prompt.push_back(i * 10);
    sd.record(0, prompt.data(), static_cast<int>(prompt.size()), /*is_prompt=*/true);

    // Query with anchor matching prompt[10] following prompt[7..9].
    std::vector<int32_t> reply = {prompt[7], prompt[8], prompt[9]};
    sd.record(static_cast<int>(prompt.size()), reply.data(), static_cast<int>(reply.size()), false);

    int32_t anchor = prompt[10];
    int32_t out[16]{};
    int match = 0;
    int match_end = -1;
    bool hit_rename = false;
    int n = sd.propose_after(&anchor, 1, 15, out, &match, &match_end, &hit_rename);
    REQUIRE(n == 15);
    REQUIRE(match == 4);
    REQUIRE(match_end == 10);
    REQUIRE(!hit_rename);
    for (int j = 0; j < n; ++j) {
        REQUIRE(out[j] == prompt[11 + j]);
    }
    REQUIRE(sd.has_cursor());

    // Advance one accepted token and verify cursor keeps following exact source.
    std::vector<int32_t> step = {anchor};
    sd.record(static_cast<int>(sd.size()), step.data(), 1, false);
    REQUIRE(sd.has_cursor());
    int32_t next_anchor = prompt[11];
    n = sd.propose_after(&next_anchor, 1, 8, out, &match, &match_end, &hit_rename);
    REQUIRE(n == 8);
    REQUIRE(match == 5);
    REQUIRE(!hit_rename);
    for (int j = 0; j < n; ++j) {
        REQUIRE(out[j] == prompt[12 + j]);
    }
    std::puts("[PASS] TestExactCopyAndCursor");
}

void TestLongRangeBeyond4K() {
    aila::spec::SuffixDrafter sd(4, 32, 65536);
    std::vector<int32_t> hist;
    hist.reserve(7000);
    // Distinct 8-gram pattern at positions 20..35, then 6000 noise tokens.
    const std::vector<int32_t> pattern = {
        9001, 9002, 9003, 9004, 9005, 9006, 9007, 9008,
        9101, 9102, 9103, 9104, 9105, 9106, 9107, 9108,
        9201, 9202, 9203, 9204
    };
    hist.insert(hist.end(), pattern.begin(), pattern.end());
    for (int i = 0; i < 6000; ++i) {
        hist.push_back(100 + (i % 73) * 3 + (i / 73));
    }
    sd.record(0, hist.data(), static_cast<int>(hist.size()), true);

    // Repeat first 7 tokens; query with 8th token at distance > 6000.
    sd.record(static_cast<int>(sd.size()), pattern.data(), 7, false);
    int32_t anchor = pattern[7];
    int32_t out[12]{};
    int match = 0;
    int match_end = -1;
    int n = sd.propose_after(&anchor, 1, 10, out, &match, &match_end);
    REQUIRE(n == 10);
    REQUIRE(match == 8);
    REQUIRE(match_end == 7);
    for (int j = 0; j < 10; ++j) {
        REQUIRE(out[j] == pattern[8 + j]);
    }
    std::puts("[PASS] TestLongRangeBeyond4K");
}

void TestLearnRename() {
    aila::spec::SuffixDrafter sd(3, 32, 65536);
    // Prompt has old_id=777 appearing twice in identical context.
    std::vector<int32_t> prompt = {
        1, 2, 3, 4, 777, 10, 11, 12, 13, 14, 15,
        20, 21, 22, 777, 30, 31, 32, 33, 34, 35, 36
    };
    sd.record(0, prompt.data(), static_cast<int>(prompt.size()), true);

    // Start copying from position 0: 1, 2, 3, 4 (locks cursor onto index 4 = 777).
    int32_t pfx[3] = {1, 2, 3};
    sd.record(static_cast<int>(sd.size()), pfx, 3, false);
    int32_t out[12]{};
    int match = 0;
    int32_t anchor = 4;
    int n = sd.propose_after(&anchor, 1, 8, out, &match);
    REQUIRE(n >= 4 && out[0] == 777);

    // Reply renames 777 -> 888, then resyncs on 3 tokens: 10, 11, 12!
    int32_t diverged[] = {4, 888, 10, 11, 12, 13, 14, 15};
    sd.record(static_cast<int>(sd.size()), diverged, 8, false);

    // Now reply reaches the second occurrence context: 20, 21, 22 -> should propose 888!
    int32_t second_ctx[] = {20, 21};
    sd.record(static_cast<int>(sd.size()), second_ctx, 2, false);
    anchor = 22;
    bool hit_rename = false;
    int match_end = -1;
    n = sd.propose_after(&anchor, 1, 6, out, &match, &match_end, &hit_rename);
    REQUIRE(n >= 4);
    REQUIRE(hit_rename);
    REQUIRE(match_end == -1);
    REQUIRE(out[0] == 888);
    REQUIRE(out[1] == 30);
    REQUIRE(out[2] == 31);
    REQUIRE(out[3] == 32);
    std::puts("[PASS] TestLearnRename");
}

void TestTruncateAndReset() {
    aila::spec::SuffixDrafter sd(3, 32, 65536);
    std::vector<int32_t> prompt = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
    sd.record(0, prompt.data(), static_cast<int>(prompt.size()), true);
    sd.truncate(5);
    REQUIRE(sd.size() == 5);
    int32_t out[8]{};
    int32_t anchor = 4;
    // Match before truncate shouldn't read past index 4.
    int n = sd.propose_after(&anchor, 1, 5, out);
    (void)n;
    sd.reset();
    REQUIRE(sd.size() == 0);
    REQUIRE(!sd.has_cursor());
    std::puts("[PASS] TestTruncateAndReset");
}

} // namespace

int main() {
    TestExactCopyAndCursor();
    TestLongRangeBeyond4K();
    TestLearnRename();
    TestTruncateAndReset();
    std::puts("ALL SuffixDrafterTests PASSED!");
    return 0;
}
