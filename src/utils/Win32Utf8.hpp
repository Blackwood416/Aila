#pragma once

#include <string>
#include <string_view>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <Windows.h>

namespace aila::win32 {

inline std::wstring utf8_to_wide(std::string_view value, bool strict = false) {
    if (value.empty()) return {};
    const DWORD flags = strict ? MB_ERR_INVALID_CHARS : 0;
    const int needed = MultiByteToWideChar(
        CP_UTF8, flags, value.data(), static_cast<int>(value.size()), nullptr, 0);
    if (needed <= 0) return {};
    std::wstring out(static_cast<size_t>(needed), L'\0');
    if (MultiByteToWideChar(
            CP_UTF8, flags, value.data(), static_cast<int>(value.size()), out.data(), needed) <= 0) {
        return {};
    }
    return out;
}

inline std::string wide_to_utf8(std::wstring_view value, bool strict = false) {
    if (value.empty()) return {};
    const DWORD flags = strict ? WC_ERR_INVALID_CHARS : 0;
    const int needed = WideCharToMultiByte(
        CP_UTF8, flags, value.data(), static_cast<int>(value.size()), nullptr, 0, nullptr, nullptr);
    if (needed <= 0) return {};
    std::string out(static_cast<size_t>(needed), '\0');
    if (WideCharToMultiByte(
            CP_UTF8, flags, value.data(), static_cast<int>(value.size()), out.data(), needed,
            nullptr, nullptr) <= 0) {
        return {};
    }
    return out;
}

inline std::string wide_to_utf8(const wchar_t* value, bool strict = false) {
    if (!value || !*value) return {};
    return wide_to_utf8(std::wstring_view(value), strict);
}

} // namespace aila::win32
#endif
