#include "runtime/ChildEnvironment.hpp"

#ifdef _WIN32
#include <windows.h>
#else
#include <cwctype>
extern char** environ;
#endif

#include <algorithm>
#include <climits>
#include <limits>
#include <memory>
#include <set>
#include <stdexcept>
#include <string_view>
#include <system_error>

namespace aila::runtime {
namespace {

namespace fs = std::filesystem;

constexpr size_t kMaximumEnvironmentBlockCharacters = 32767;

constexpr wchar_t kPassthroughVariable[] = L"AILA_WORKER_ENV_PASSTHROUGH";
constexpr std::string_view kPassthroughVariableNarrow = "AILA_WORKER_ENV_PASSTHROUGH";
constexpr std::string_view kDefaultPosixPath = "/usr/local/bin:/usr/bin:/bin";

// GPU hosts (torch.xpu, IPEX, profilers) install these instrumentation and
// loader-override variables for their own runtime. Inherited by the worker,
// they reconfigure the private oneAPI runtime and can load foreign DLLs into
// the isolated process (XPTI_SUBSCRIBERS, UR_ENABLE_LAYERS, OCL_ICD_FILENAMES),
// so the child environment drops them unless explicitly passed through.
constexpr std::wstring_view kScrubbedRuntimePrefixes[] = {
    L"LD_",                    // Linux/ELF dynamic linker overrides (LD_PRELOAD, LD_LIBRARY_PATH, etc.)
    L"DYLD_",                  // macOS dynamic linker overrides (DYLD_INSERT_LIBRARIES, etc.)
    L"XPTI_",                  // XPTI trace framework: dispatcher/subscriber DLL loading
    L"UR_",                    // oneAPI Unified Runtime loader: layers, forced adapters
    L"ZES_",                   // Level Zero sysman instrumentation
    L"ZET_",                   // Level Zero tools/metrics instrumentation
    L"ZE_ENABLE_",             // Level Zero loader layer toggles (tracing/validation/alt drivers)
    L"OCL_ICD_",               // OpenCL ICD loader overrides
    L"SYCL_CACHE_",            // DPC++ persistent/in-memory cache config; SYCL_CACHE_PERSISTENT=1
                               // crashes the bundled runtime (issue #4, sycl9 null deref while
                               // hashing oneDNN interop programs at first JIT build)
    L"__KMP_REGISTERED_LIB_",  // host-process OpenMP registration bookkeeping
};

bool starts_with_case_insensitively(const std::wstring& value, std::wstring_view prefix) {
    if (value.size() < prefix.size() ||
        prefix.size() > static_cast<size_t>(INT_MAX)) {
        return false;
    }
#ifdef _WIN32
    return CompareStringOrdinal(
               value.data(),
               static_cast<int>(prefix.size()),
               prefix.data(),
               static_cast<int>(prefix.size()),
               TRUE) == CSTR_EQUAL;
#else
    for (size_t index = 0; index < prefix.size(); ++index) {
        if (std::towupper(static_cast<wint_t>(value[index])) !=
            std::towupper(static_cast<wint_t>(prefix[index]))) {
            return false;
        }
    }
    return true;
#endif
}

std::wstring utf8_to_wide_env(std::string_view text) {
    if (text.empty()) {
        return {};
    }
    if (text.find('\0') != std::string_view::npos) {
        throw std::runtime_error("child environment delta contains an embedded NUL");
    }
#ifdef _WIN32
    if (text.size() > static_cast<size_t>((std::numeric_limits<int>::max)())) {
        throw std::runtime_error("child environment delta string is too long");
    }
    const int needed = MultiByteToWideChar(
        CP_UTF8, MB_ERR_INVALID_CHARS, text.data(), static_cast<int>(text.size()), nullptr, 0);
    if (needed <= 0) {
        throw std::runtime_error("child environment delta is not valid UTF-8");
    }
    std::wstring result(static_cast<size_t>(needed), L'\0');
    if (MultiByteToWideChar(
            CP_UTF8, MB_ERR_INVALID_CHARS, text.data(), static_cast<int>(text.size()),
            result.data(), needed) != needed) {
        throw std::runtime_error("child environment delta UTF-8 conversion failed");
    }
    return result;
#else
    return fs::u8path(text.begin(), text.end()).wstring();
#endif
}

std::wstring ascii_to_wide(std::string_view text) {
    std::wstring result;
    result.reserve(text.size());
    for (const unsigned char ch : text) {
        result.push_back(static_cast<wchar_t>(ch));
    }
    return result;
}

// Canonical AILA_WORKER_ENV_PASSTHROUGH tokenizer shared by Windows and POSIX:
// splits on both ';' and ':', trims ASCII spaces and tabs, and matches names
// case-insensitively.
std::set<std::wstring, CaseInsensitiveLess> tokenize_passthrough_names(std::wstring_view value) {
    std::set<std::wstring, CaseInsensitiveLess> names;
    size_t offset = 0;
    while (offset <= value.size()) {
        size_t separator = value.find_first_of(L";:", offset);
        if (separator == std::wstring_view::npos) {
            separator = value.size();
        }
        size_t begin = offset;
        size_t end = separator;
        while (begin < end && (value[begin] == L' ' || value[begin] == L'\t')) {
            ++begin;
        }
        while (end > begin && (value[end - 1] == L' ' || value[end - 1] == L'\t')) {
            --end;
        }
        if (end > begin) {
            names.emplace(value.substr(begin, end - begin));
        }
        if (separator == value.size()) {
            break;
        }
        offset = separator + 1;
    }
    return names;
}

std::set<std::wstring, CaseInsensitiveLess> parse_passthrough_names(
    const EnvironmentMap& inherited) {
    const auto configured = inherited.find(kPassthroughVariable);
    if (configured == inherited.end()) {
        return {};
    }
    return tokenize_passthrough_names(configured->second);
}

void validate_narrow_delta_name(std::string_view name) {
    if (name.empty()) {
        throw std::runtime_error("child environment delta contains an empty variable name");
    }
    if (name.find('\0') != std::string_view::npos) {
        throw std::runtime_error("child environment delta name contains an embedded NUL");
    }
    if (name.find('=') != std::string_view::npos) {
        throw std::runtime_error("child environment delta name contains '='");
    }
}

void validate_narrow_delta_value(std::string_view value) {
    if (value.find('\0') != std::string_view::npos) {
        throw std::runtime_error("child environment delta value contains an embedded NUL");
    }
}

#ifdef _WIN32
struct EnvironmentStringsDeleter {
    void operator()(wchar_t* strings) const noexcept {
        if (strings != nullptr) {
            FreeEnvironmentStringsW(strings);
        }
    }
};

using EnvironmentStrings = std::unique_ptr<wchar_t, EnvironmentStringsDeleter>;
#endif

bool is_hidden_drive_name(const std::wstring& name) {
    return name.size() == 3 && name[0] == L'=' &&
        ((name[1] >= L'A' && name[1] <= L'Z') ||
         (name[1] >= L'a' && name[1] <= L'z')) &&
        name[2] == L':';
}

void validate_entry(const std::wstring& name, const std::wstring& value) {
    if (name.empty()) {
        throw std::runtime_error("child environment contains an empty variable name");
    }
    if (name.find(L'\0') != std::wstring::npos) {
        throw std::runtime_error("child environment variable name contains an embedded NUL");
    }
    if (name.front() == L'=') {
        if (!is_hidden_drive_name(name)) {
            throw std::runtime_error(
                "hidden drive environment name must have the form =<ASCII drive letter>:");
        }
    } else if (name.find(L'=') != std::wstring::npos) {
        throw std::runtime_error("child environment variable name contains '='");
    }
    if (value.find(L'\0') != std::wstring::npos) {
        throw std::runtime_error("child environment variable value contains an embedded NUL");
    }
}

fs::path absolute_normalized(const fs::path& path) {
    return fs::absolute(path).lexically_normal();
}

} // namespace

bool CaseInsensitiveLess::operator()(
    const std::wstring& left,
    const std::wstring& right) const noexcept {
#ifndef _WIN32
    const size_t shared = (std::min)(left.size(), right.size());
    for (size_t index = 0; index < shared; ++index) {
        const wint_t a = std::towupper(static_cast<wint_t>(left[index]));
        const wint_t b = std::towupper(static_cast<wint_t>(right[index]));
        if (a != b) return a < b;
    }
    return left.size() < right.size();
#else
    if (left.size() <= static_cast<size_t>(INT_MAX) &&
        right.size() <= static_cast<size_t>(INT_MAX)) {
        const int result = CompareStringOrdinal(
            left.data(),
            static_cast<int>(left.size()),
            right.data(),
            static_cast<int>(right.size()),
            TRUE);
        if (result != 0) {
            return result == CSTR_LESS_THAN;
        }
    }

    const size_t shared_size = (std::min)(left.size(), right.size());
    for (size_t index = 0; index < shared_size; ++index) {
        wchar_t left_character = left[index];
        wchar_t right_character = right[index];
        CharUpperBuffW(&left_character, 1);
        CharUpperBuffW(&right_character, 1);
        if (left_character != right_character) {
            return left_character < right_character;
        }
    }
    return left.size() < right.size();
#endif
}

EnvironmentMap parse_environment_block(const std::vector<wchar_t>& block) {
    if (block.size() < 2 || block[block.size() - 1] != L'\0' ||
        block[block.size() - 2] != L'\0') {
        throw std::runtime_error("environment block is not double-NUL terminated");
    }
    EnvironmentMap result;
    size_t offset = 0;
    while (offset + 1 < block.size() && block[offset] != L'\0') {
        const auto terminator =
            std::find(block.begin() + static_cast<std::ptrdiff_t>(offset), block.end(), L'\0');
        if (terminator == block.end()) {
            throw std::runtime_error("environment block entry is not NUL terminated");
        }
        const std::wstring entry(
            block.begin() + static_cast<std::ptrdiff_t>(offset),
            terminator);
        const size_t separator =
            entry.front() == L'=' ? entry.find(L'=', 1) : entry.find(L'=');
        if (separator == std::wstring::npos) {
            throw std::runtime_error("environment block entry has no value separator");
        }
        const std::wstring name = entry.substr(0, separator);
        const std::wstring value = entry.substr(separator + 1);
        // cmd.exe can add private '='-prefixed entries that are not per-drive
        // current directories; keep omitting those legacy pseudo variables.
        if (name.front() == L'=' && !is_hidden_drive_name(name)) {
            offset += entry.size() + 1;
            continue;
        }
        validate_entry(name, value);
        result.insert_or_assign(name, value);
        offset += entry.size() + 1;
    }
    if ((block.size() != 2 || block.front() != L'\0') &&
        offset != block.size() - 1) {
        throw std::runtime_error("environment block contains an early terminator");
    }
    return result;
}

EnvironmentMap current_environment() {
#ifndef _WIN32
    EnvironmentMap result;
    for (char** entry = environ; entry != nullptr && *entry != nullptr; ++entry) {
        const std::string item(*entry);
        const size_t separator = item.find('=');
        if (separator == std::string::npos || separator == 0) continue;
        const std::string name = item.substr(0, separator);
        const std::string value = item.substr(separator + 1);
        result.insert_or_assign(fs::path(name).wstring(), fs::path(value).wstring());
    }
    return result;
#else
    EnvironmentStrings strings(GetEnvironmentStringsW());
    if (!strings) {
        throw std::system_error(
            static_cast<int>(GetLastError()),
            std::system_category(),
            "GetEnvironmentStringsW failed");
    }

    const wchar_t* begin = strings.get();
    const wchar_t* end = begin;
    while (*end != L'\0') {
        end += std::wstring(end).size() + 1;
    }
    ++end;
    std::vector<wchar_t> block(begin, end);
    if (block.size() == 1) {
        block.push_back(L'\0');
    }
    return parse_environment_block(block);
#endif
}

fs::path system_root_directory() {
#ifndef _WIN32
    return fs::path("/");
#else
    std::vector<wchar_t> buffer(MAX_PATH);
    for (;;) {
        const UINT copied = GetWindowsDirectoryW(buffer.data(), static_cast<UINT>(buffer.size()));
        if (copied == 0) {
            throw std::system_error(
                static_cast<int>(GetLastError()),
                std::system_category(),
                "GetWindowsDirectoryW failed");
        }
        if (copied < buffer.size()) {
            return absolute_normalized(fs::path(std::wstring(buffer.data(), copied)));
        }
        if (copied == (std::numeric_limits<UINT>::max)()) {
            throw std::runtime_error("Windows directory path is too long");
        }
        buffer.resize(static_cast<size_t>(copied) + 1);
    }
#endif
}

bool is_scrubbed_runtime_variable(const std::wstring& name) noexcept {
    for (const std::wstring_view prefix : kScrubbedRuntimePrefixes) {
        if (starts_with_case_insensitively(name, prefix)) {
            return true;
        }
    }
    return false;
}

bool is_scrubbed_runtime_variable(std::string_view name) noexcept {
    const std::wstring wide = ascii_to_wide(name);
    return is_scrubbed_runtime_variable(wide);
}

std::vector<wchar_t> build_isolated_environment(
    const EnvironmentMap& inherited,
    const fs::path& runtime_directory,
    const fs::path& system_root,
    const std::vector<EnvironmentDelta>& deltas) {
    EnvironmentMap isolated = inherited;
    for (const auto& [name, value] : isolated) {
        validate_entry(name, value);
    }

    // Check if an explicit delta overrides AILA_WORKER_ENV_PASSTHROUGH so
    // scrubbing honors the child's effective passthrough policy.
    std::optional<std::wstring> passthrough_override;
    bool passthrough_unset = false;
    for (const auto& delta : deltas) {
        validate_narrow_delta_name(delta.name);
        if (delta.value.has_value()) {
            validate_narrow_delta_value(*delta.value);
        }
        const std::wstring wide_name = utf8_to_wide_env(delta.name);
        if (!CaseInsensitiveLess{}(wide_name, kPassthroughVariable) &&
            !CaseInsensitiveLess{}(kPassthroughVariable, wide_name)) {
            if (delta.value.has_value()) {
                passthrough_override = utf8_to_wide_env(*delta.value);
                passthrough_unset = false;
            } else {
                passthrough_override.reset();
                passthrough_unset = true;
            }
        }
    }

    const std::set<std::wstring, CaseInsensitiveLess> passthrough =
        passthrough_unset
            ? std::set<std::wstring, CaseInsensitiveLess>{}
            : (passthrough_override.has_value()
                   ? tokenize_passthrough_names(*passthrough_override)
                   : parse_passthrough_names(isolated));

    for (auto entry = isolated.begin(); entry != isolated.end();) {
        if (is_scrubbed_runtime_variable(entry->first) &&
            passthrough.find(entry->first) == passthrough.end()) {
            entry = isolated.erase(entry);
        } else {
            ++entry;
        }
    }

    for (const auto& delta : deltas) {
        const std::wstring wide_name = utf8_to_wide_env(delta.name);
        if (delta.value.has_value()) {
            const std::wstring wide_value = utf8_to_wide_env(*delta.value);
            validate_entry(wide_name, wide_value);
            isolated.erase(wide_name);
            isolated.emplace(wide_name, wide_value);
        } else {
            isolated.erase(wide_name);
        }
    }

    const fs::path normalized_runtime = absolute_normalized(runtime_directory);
    const fs::path normalized_system_root = absolute_normalized(system_root);
    const std::wstring path =
        normalized_runtime.wstring() + L";" +
        (normalized_system_root / L"System32").lexically_normal().wstring() + L";" +
        normalized_system_root.wstring();
    validate_entry(L"PATH", path);
    isolated.erase(L"PATH");
    isolated.emplace(L"PATH", path);

    size_t characters = 1;
    for (const auto& [name, value] : isolated) {
        const size_t entry_size = name.size() + 1 + value.size() + 1;
        if (entry_size > kMaximumEnvironmentBlockCharacters - characters) {
            throw std::runtime_error("child environment exceeds the Windows 32767-character limit");
        }
        characters += entry_size;
    }

    std::vector<wchar_t> block;
    block.reserve(characters);
    for (const auto& [name, value] : isolated) {
        block.insert(block.end(), name.begin(), name.end());
        block.push_back(L'=');
        block.insert(block.end(), value.begin(), value.end());
        block.push_back(L'\0');
    }
    block.push_back(L'\0');
    if (block.size() == 1) {
        block.push_back(L'\0');
    }
    return block;
}

PosixIsolatedEnvironment build_isolated_posix_environment(
    const std::vector<std::string>& inherited_entries,
    const std::vector<EnvironmentDelta>& deltas) {
    // Validate all deltas up front and determine effective passthrough policy.
    std::optional<std::string> passthrough_value;
    bool passthrough_unset = false;
    for (const std::string& item : inherited_entries) {
        const size_t sep = item.find('=');
        if (sep == std::string::npos || sep == 0) {
            continue;
        }
        if (std::string_view(item.data(), sep) == kPassthroughVariableNarrow) {
            passthrough_value = item.substr(sep + 1);
        }
    }
    for (const auto& delta : deltas) {
        validate_narrow_delta_name(delta.name);
        if (delta.value.has_value()) {
            validate_narrow_delta_value(*delta.value);
        }
        if (delta.name == kPassthroughVariableNarrow) {
            if (delta.value.has_value()) {
                passthrough_value = *delta.value;
                passthrough_unset = false;
            } else {
                passthrough_value.reset();
                passthrough_unset = true;
            }
        }
    }

    const std::set<std::wstring, CaseInsensitiveLess> passthrough =
        (!passthrough_unset && passthrough_value.has_value())
            ? tokenize_passthrough_names(ascii_to_wide(*passthrough_value))
            : std::set<std::wstring, CaseInsensitiveLess>{};

    PosixIsolatedEnvironment result;
    result.entries.reserve(inherited_entries.size() + deltas.size() + 1);
    for (const std::string& item : inherited_entries) {
        const size_t sep = item.find('=');
        if (sep == std::string::npos || sep == 0) {
            continue;
        }
        const std::string_view name(item.data(), sep);
        const std::wstring wide_name = ascii_to_wide(name);
        if (is_scrubbed_runtime_variable(wide_name) &&
            passthrough.find(wide_name) == passthrough.end()) {
            continue;
        }
        result.entries.push_back(item);
    }

    for (const auto& delta : deltas) {
        const std::string prefix = delta.name + "=";
        result.entries.erase(
            std::remove_if(
                result.entries.begin(),
                result.entries.end(),
                [&](const std::string& entry) {
                    return entry.compare(0, prefix.size(), prefix) == 0;
                }),
            result.entries.end());
        if (delta.value.has_value()) {
            result.entries.push_back(prefix + *delta.value);
        }
    }

    bool has_path = false;
    for (const std::string& entry : result.entries) {
        if (entry.compare(0, 5, "PATH=") == 0) {
            has_path = true;
            result.path = entry.substr(5);
        }
    }
    if (!has_path) {
        result.path = std::string(kDefaultPosixPath);
        result.entries.push_back("PATH=" + result.path);
    }
    return result;
}

PosixIsolatedEnvironment build_isolated_posix_environment(
    const std::vector<EnvironmentDelta>& deltas) {
    std::vector<std::string> inherited;
#ifndef _WIN32
    for (char** entry = environ; entry != nullptr && *entry != nullptr; ++entry) {
        inherited.emplace_back(*entry);
    }
#endif
    return build_isolated_posix_environment(inherited, deltas);
}

} // namespace aila::runtime
