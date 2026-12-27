#pragma once

#include <string>
#include <string_view>

namespace aila::crypto {

std::string Sha256Hex(std::string_view data);
std::string Sha256File(const std::string& path, bool* ok = nullptr);

} // namespace aila::crypto
