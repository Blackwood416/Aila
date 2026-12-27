#pragma once

#include <cstdlib>
#include <initializer_list>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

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

} // namespace aila::test
