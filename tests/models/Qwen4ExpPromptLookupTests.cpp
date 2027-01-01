#include "models/qwen4_exp/Qwen4ExpPromptLookup.hpp"

#include <algorithm>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void Expect(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

// Longest earlier occurrence of the ending of `text`, at least three tokens and at most 32.
int LongestEarlierMatch(const std::vector<int>& text, int stored) {
    const int total = static_cast<int>(text.size());
    int best = 0;
    for (int end = std::min(stored, total - 1) - 1; end >= 0; --end) {
        int length = 0;
        while (length < 32 && length <= end && text[end - length] == text[total - 1 - length]) ++length;
        best = std::max(best, length);
    }
    return best >= 3 ? best : 0;
}

void TestCopiesWhatFollowed() {
    Qwen4ExpPromptLookup history;
    for (const int token : {1, 2, 3, 4, 5, 6, 7, 1, 2, 3}) history.Append(token);
    int window[4]{4, 0, 0, 0};
    const auto match = history.Find(window, 1);
    Expect(match.length == 4 && match.next == 4, "must find the earlier 1 2 3 4");
    Expect(history.Take(match, window, 1, 3) == 3, "must fill the window");
    Expect(window[1] == 5 && window[2] == 6 && window[3] == 7, "must copy what followed");
}

void TestCopyRunsIntoItsOwnTail() {
    Qwen4ExpPromptLookup history;
    for (const int token : {9, 8, 8, 8, 8}) history.Append(token);
    int window[4]{8, 0, 0, 0};
    const auto match = history.Find(window, 1);
    Expect(match.length >= 3, "must match a run of equal tokens");
    Expect(history.Take(match, window, 1, 3) == 3, "a run must keep extending itself");
    Expect(window[1] == 8 && window[2] == 8 && window[3] == 8, "a run must continue");
}

void TestShortAndEmpty() {
    Qwen4ExpPromptLookup history;
    int window[4]{1, 0, 0, 0};
    Expect(history.Find(window, 1).length == 0, "empty history has no match");
    history.Append(1);
    history.Append(2);
    Expect(history.Find(window, 1).length == 0, "short history has no match");
    history.Truncate(-1);
    Expect(history.Size() == 0, "a negative length must clear the history");
}

// Random appends and truncations must leave exactly the lookup state of the shorter text.
void TestAgainstFreshHistory() {
    std::mt19937 rng(7);
    std::vector<int> text;
    Qwen4ExpPromptLookup history;
    int found = 0;
    for (int step = 0; step < 4000; ++step) {
        if (!text.empty() && rng() % 10 == 0) {
            text.resize(text.size() - std::min<size_t>(text.size(), rng() % 12));
            history.Truncate(static_cast<int>(text.size()));
        }
        text.push_back(static_cast<int>(rng() % 6));
        history.Append(text.back());
        if (text.size() > 120) {
            text.clear();
            history.Clear();
            continue;
        }
        Expect(history.Size() == static_cast<int>(text.size()), "size must follow the text");

        int window[4]{static_cast<int>(rng() % 6), 0, 0, 0};
        const auto match = history.Find(window, 1);
        std::vector<int> full = text;
        full.push_back(window[0]);

        Qwen4ExpPromptLookup fresh;
        for (const int token : text) fresh.Append(token);
        const auto expected = fresh.Find(window, 1);
        Expect(match.length == expected.length && match.next == expected.next, "truncation must undo appends exactly");

        const int longest = LongestEarlierMatch(full, static_cast<int>(text.size()));
        Expect(match.length <= longest || longest == 0, "a match must not be longer than the real one");
        if (match.length >= 3) {
            ++found;
            for (int i = 0; i < match.length; ++i) {
                Expect(full[match.next - 1 - i] == full[full.size() - 1 - i], "matched tokens must agree");
            }
        }
    }
    Expect(found > 500, "the random text must contain repetitions");
}

} // namespace

int main() {
    try {
        TestCopiesWhatFollowed();
        TestCopyRunsIntoItsOwnTail();
        TestShortAndEmpty();
        TestAgainstFreshHistory();
        std::cout << "Qwen4ExpPromptLookupTests passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Qwen4ExpPromptLookupTests failed: " << error.what() << '\n';
        return 1;
    }
}
