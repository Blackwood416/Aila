#pragma once
#include <algorithm>
#include <cstdint>
#include <vector>

// Model-free drafts: finds the longest earlier occurrence of the current ending in the session's own text and
// proposes what followed it there. Proposals are only guesses; the target model still decides every token.
class Qwen4ExpPromptLookup {
public:
    struct Match {
        int length = 0;   // tokens that agree, counted backwards from the end
        int next = 0;     // position that followed the earlier occurrence
    };

    int Size() const noexcept { return static_cast<int>(tokens_.size()); }
    void Clear() { Truncate(0); }

    void Append(int token) {
        tokens_.push_back(token);
        const int at = Size() - 1;
        if (at + 1 < kGram) { previous_.push_back(-1); return; }
        int& slot = Slot(tokens_[at - 2], tokens_[at - 1], tokens_[at]);
        previous_.push_back(slot);
        slot = at;
    }

    // Undoes Append in reverse order, so the chains are exactly those of the shorter text.
    void Truncate(int length) {
        while (Size() > std::max(0, length)) {
            const int at = Size() - 1;
            if (at + 1 >= kGram) Slot(tokens_[at - 2], tokens_[at - 1], tokens_[at]) = previous_[at];
            tokens_.pop_back();
            previous_.pop_back();
        }
    }

    // The current text is the stored tokens followed by tail[0..count).
    Match Find(const int* tail, int count) const {
        Match best;
        const int total = Size() + count;
        if (total < kGram + 1 || heads_.empty()) return best;
        const auto at = [&](int i) { return i < Size() ? tokens_[i] : tail[i - Size()]; };
        int candidate = heads_[Hash(at(total - 3), at(total - 2), at(total - 1))];
        for (int tries = 0; candidate >= 0 && tries < kTries; ++tries, candidate = previous_[candidate]) {
            int length = 0;
            while (length < kLongest && length <= candidate && tokens_[candidate - length] == at(total - 1 - length)) ++length;
            if (length > best.length) best = Match{length, candidate + 1};
            if (length == kLongest) break;
        }
        return best;
    }

    // Writes up to `room` proposals behind tail[0..count); the copied part may run into the tail itself.
    int Take(const Match& match, int* tail, int count, int room) const {
        int taken = 0;
        for (; taken < room; ++taken) {
            const int from = match.next + taken;
            if (from >= Size() + count + taken) break;
            tail[count + taken] = from < Size() ? tokens_[from] : tail[from - Size()];
        }
        return taken;
    }

private:
    static constexpr int kGram = 3;
    static constexpr int kTries = 32;
    static constexpr int kLongest = 32;
    static constexpr uint32_t kSlots = 1u << 17;

    static uint32_t Hash(int a, int b, int c) noexcept {
        const uint64_t mixed = (static_cast<uint64_t>(static_cast<uint32_t>(a)) * 0x9E3779B97F4A7C15ull) ^
                               (static_cast<uint64_t>(static_cast<uint32_t>(b)) * 0xC2B2AE3D27D4EB4Full) ^
                               (static_cast<uint64_t>(static_cast<uint32_t>(c)) * 0x165667B19E3779F9ull);
        return static_cast<uint32_t>((mixed ^ (mixed >> 29)) >> 7) & (kSlots - 1u);
    }
    int& Slot(int a, int b, int c) {
        if (heads_.empty()) heads_.assign(kSlots, -1);
        return heads_[Hash(a, b, c)];
    }

    std::vector<int> tokens_;
    std::vector<int> previous_;   // earlier position with the same hash
    std::vector<int> heads_;
};
