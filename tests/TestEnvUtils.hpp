#pragma once

#include <cstdlib>
#include <string>

namespace aila::test {

inline int set_env(const char* name, const char* value) {
#ifdef _WIN32
    return _putenv_s(name, value ? value : "");
#else
    if (!value || value[0] == '\0') {
        return unsetenv(name);
    }
    return setenv(name, value, 1);
#endif
}

inline int set_env(const char* name, const std::string& value) {
    return set_env(name, value.c_str());
}

inline int unset_env(const char* name) {
    return set_env(name, "");
}

} // namespace aila::test
