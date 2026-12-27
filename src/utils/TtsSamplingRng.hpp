#pragma once

#include <cstdint>
#include <random>

namespace aila::tts {

// Build a request-owned generator from the full 64-bit seed. std::mt19937's
// single-argument constructor only consumes the low 32 bits, which made the
// upper half of the public uint64_t TTS seed ineffective.
inline std::mt19937 make_sampling_rng(uint64_t seed) {
    std::seed_seq sequence{
        static_cast<uint32_t>(seed),
        static_cast<uint32_t>(seed >> 32)
    };
    return std::mt19937(sequence);
}

} // namespace aila::tts
