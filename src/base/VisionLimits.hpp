#pragma once

#include <cstdint>

namespace aila::vision {

// Shared upper bound on vision image attachments per encode call, consumed by
// both core inference validation and the host-only IPC wire protocol.
inline constexpr uint32_t kMaxVisionImages = 16;

} // namespace aila::vision
