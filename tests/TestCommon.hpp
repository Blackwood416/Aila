#pragma once

#include <atomic>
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

} // namespace aila::test
