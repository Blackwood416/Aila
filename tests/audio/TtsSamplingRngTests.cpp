#include "utils/TtsSamplingRng.hpp"

#include <cstdint>
#include <iostream>
#include <random>
#include <vector>

namespace {

std::vector<uint32_t> draw(uint64_t seed, size_t count = 32) {
    auto rng = aila::tts::make_sampling_rng(seed);
    std::vector<uint32_t> values;
    values.reserve(count);
    for (size_t i = 0; i < count; ++i) values.push_back(rng());
    return values;
}

int failures = 0;

void expect(bool condition, const char* message) {
    if (!condition) {
        ++failures;
        std::cerr << "FAIL: " << message << '\n';
    }
}

} // namespace

int main() {
    const uint64_t seeds[] = {0, 1, 42, (uint64_t{1} << 32) + 42, UINT64_MAX};
    for (uint64_t seed : seeds) {
        expect(draw(seed) == draw(seed), "same seed must reproduce the same stream");
        auto a = aila::tts::make_sampling_rng(seed);
        auto b = aila::tts::make_sampling_rng(seed);
        for (int i = 0; i < 128; ++i) {
            expect(a() == b(), "two generators with the same seed must stay identical");
        }
    }

    expect(draw(42) != draw((uint64_t{1} << 32) + 42),
           "the upper 32 bits of the public 64-bit seed must affect sampling");
    expect(draw(0) != draw(UINT64_MAX),
           "different 64-bit seeds must not collapse to the same stream");

    auto first = aila::tts::make_sampling_rng(7);
    auto second = aila::tts::make_sampling_rng(7);
    const auto first_value = first();
    (void)second();
    expect(first() == draw(7)[1],
           "an unrelated generator must not advance another request's stream");
    expect(first_value == draw(7)[0], "initial draw must match a fresh generator");

    if (failures != 0) {
        std::cerr << failures << " test(s) failed\n";
        return 1;
    }
    std::cout << "TtsSamplingRngTests: all checks passed\n";
    return 0;
}
