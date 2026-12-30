#include "lifecycle/ModelLifecycle.hpp"

#include <algorithm>

namespace aila::lifecycle {

std::vector<int> BuildVariedWarmupTokenIds(int count, int vocab_size) {
    const int n = std::max(0, count);
    std::vector<int> ids(static_cast<size_t>(n), 0);
    if (vocab_size <= 0) return ids;
    for (int i = 0; i < n; ++i) {
        ids[static_cast<size_t>(i)] = (i * 17 + 1) % vocab_size;
    }
    return ids;
}

}  // namespace aila::lifecycle
