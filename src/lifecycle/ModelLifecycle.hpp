#pragma once

#include "lifecycle/KvQuantPolicy.hpp"

#include <vector>

namespace aila::lifecycle {

// Deterministic varied token IDs for warmup passes so gather/routing tables
// are exercised rather than hitting a single constant embedding row.
std::vector<int> BuildVariedWarmupTokenIds(int count, int vocab_size);

}  // namespace aila::lifecycle
