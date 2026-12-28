#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <initializer_list>
#include <optional>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>

#ifdef _WIN32
#include <malloc.h>
#include <process.h>
#else
#include <unistd.h>
#endif

namespace aila::test {

inline constexpr int kSkipReturnCode = 77;

inline void require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

inline std::optional<std::string> get_env(const char* name) {
#ifdef _WIN32
    char* value = nullptr;
    size_t len = 0;
    if (_dupenv_s(&value, &len, name) != 0 || !value) {
        return std::nullopt;
    }
    std::string result(value);
    std::free(value);
    return result;
#else
    const char* value = std::getenv(name);
    if (!value) {
        return std::nullopt;
    }
    return std::string(value);
#endif
}

inline std::string resolve_fixture_path(
    const std::string& cli_override,
    std::initializer_list<const char*> env_vars,
    const std::string& fallback_path = {}) {
    if (!cli_override.empty()) {
        return cli_override;
    }
    for (const char* env_var : env_vars) {
        if (!env_var || env_var[0] == '\0') {
            continue;
        }
        if (auto value = get_env(env_var); value && !value->empty()) {
            return *value;
        }
    }
    return fallback_path;
}

inline std::string resolve_fixture_path(
    const std::string& cli_override,
    const char* env_var,
    const std::string& fallback_path = {}) {
    return resolve_fixture_path(cli_override, {env_var}, fallback_path);
}

class ScopedEnv final {
public:
    ScopedEnv(const char* variable, std::optional<std::string> value)
        : name_(variable), original_(get_env(variable)) {
        require(set(value) == 0, "Could not set fixture environment: " + name_);
    }

    ~ScopedEnv() { (void)set(original_); }

    ScopedEnv(const ScopedEnv&) = delete;
    ScopedEnv& operator=(const ScopedEnv&) = delete;

private:
    int set(const std::optional<std::string>& value) const noexcept {
#ifdef _WIN32
        return _putenv_s(name_.c_str(), value ? value->c_str() : "");
#else
        return value ? setenv(name_.c_str(), value->c_str(), 1) : unsetenv(name_.c_str());
#endif
    }

    std::string name_;
    std::optional<std::string> original_;
};

class ScopedTempDir final {
public:
    explicit ScopedTempDir(std::string prefix = "aila_test") {
        if (prefix.empty()) {
            prefix = "aila_test";
        }
        std::error_code base_ec;
        const std::filesystem::path base = std::filesystem::temp_directory_path(base_ec);
        require(!base_ec, "Could not resolve temporary directory: " + base_ec.message());

#ifdef _WIN32
        const unsigned long pid = static_cast<unsigned long>(_getpid());
#else
        const unsigned long pid = static_cast<unsigned long>(::getpid());
#endif
        static std::atomic<uint64_t> counter{0};
        for (int attempt = 0; attempt < 1024; ++attempt) {
            const uint64_t seq = counter.fetch_add(1, std::memory_order_relaxed);
            const std::filesystem::path candidate =
                base / (prefix + "_" + std::to_string(pid) + "_" + std::to_string(seq));
            std::error_code ec;
            const bool created = std::filesystem::create_directory(candidate, ec);
            if (created && !ec) {
                path_ = candidate;
                return;
            }
            if (ec) {
                throw std::runtime_error(
                    "Could not create temporary directory '" + candidate.string() +
                    "': " + ec.message());
            }
        }
        throw std::runtime_error(
            "Could not create unique temporary directory with prefix '" + prefix + "'");
    }

    ~ScopedTempDir() { cleanup(); }

    ScopedTempDir(const ScopedTempDir&) = delete;
    ScopedTempDir& operator=(const ScopedTempDir&) = delete;

    ScopedTempDir(ScopedTempDir&& other) noexcept : path_(std::move(other.path_)) {
        other.path_.clear();
    }

    ScopedTempDir& operator=(ScopedTempDir&& other) noexcept {
        if (this != &other) {
            cleanup();
            path_ = std::move(other.path_);
            other.path_.clear();
        }
        return *this;
    }

    const std::filesystem::path& path() const noexcept { return path_; }

    std::filesystem::path operator/(const std::filesystem::path& child) const {
        return path_ / child;
    }

private:
    void cleanup() noexcept {
        if (!path_.empty()) {
            std::error_code ec;
            std::filesystem::remove_all(path_, ec);
            path_.clear();
        }
    }

    std::filesystem::path path_;
};

inline void* aligned_alloc_host(size_t size, size_t alignment) noexcept {
    if (alignment == 0 || (alignment & (alignment - 1)) != 0) {
        return nullptr;
    }
    const size_t effective_size = (size == 0) ? alignment : size;
#ifdef _WIN32
    return _aligned_malloc(effective_size, alignment);
#else
    const size_t rem = effective_size % alignment;
    if (rem != 0 && effective_size > static_cast<size_t>(-1) - (alignment - rem)) {
        return nullptr;
    }
    const size_t aligned_size = (rem == 0) ? effective_size : (effective_size + (alignment - rem));
    return std::aligned_alloc(alignment, aligned_size);
#endif
}

inline void aligned_free_host(void* ptr) noexcept {
    if (!ptr) {
        return;
    }
#ifdef _WIN32
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}

class AlignedHostBuffer final {
public:
    AlignedHostBuffer() noexcept = default;

    AlignedHostBuffer(size_t size, size_t alignment) noexcept
        : ptr_(aligned_alloc_host(size, alignment)),
          size_(ptr_ ? size : 0),
          alignment_(ptr_ ? alignment : 0) {}

    ~AlignedHostBuffer() { reset(); }

    AlignedHostBuffer(const AlignedHostBuffer&) = delete;
    AlignedHostBuffer& operator=(const AlignedHostBuffer&) = delete;

    AlignedHostBuffer(AlignedHostBuffer&& other) noexcept
        : ptr_(std::exchange(other.ptr_, nullptr)),
          size_(std::exchange(other.size_, 0)),
          alignment_(std::exchange(other.alignment_, 0)) {}

    AlignedHostBuffer& operator=(AlignedHostBuffer&& other) noexcept {
        if (this != &other) {
            reset();
            ptr_ = std::exchange(other.ptr_, nullptr);
            size_ = std::exchange(other.size_, 0);
            alignment_ = std::exchange(other.alignment_, 0);
        }
        return *this;
    }

    void reset() noexcept {
        if (ptr_) {
            aligned_free_host(ptr_);
            ptr_ = nullptr;
            size_ = 0;
            alignment_ = 0;
        }
    }

    void* data() noexcept { return ptr_; }
    const void* data() const noexcept { return ptr_; }
    size_t size() const noexcept { return size_; }
    size_t alignment() const noexcept { return alignment_; }
    explicit operator bool() const noexcept { return ptr_ != nullptr; }

private:
    void* ptr_ = nullptr;
    size_t size_ = 0;
    size_t alignment_ = 0;
};

} // namespace aila::test
