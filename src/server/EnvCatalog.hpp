#pragma once

#include "base/ConfigTier.hpp"

#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace Json {
class Value;
}

namespace aila::server {

struct EnvVarSpec {
    std::string_view key;
    std::string_view group;
    std::string_view type; // "bool" | "int" | "float" | "string" | "path"
    std::string_view defaultVal;
    std::string_view description;
    std::string_view safetyNote;
    aila::ConfigTier tier = aila::ConfigTier::Experimental;
    std::string_view canonicalKey = {};
};

const std::vector<EnvVarSpec>& GetEnvCatalog();
Json::Value EnvCatalogToJson();

// Returns human-readable descriptions of active Experimental / Test env overrides
// currently set in the process environment or explicit startup overrides.
std::vector<std::string> CollectNonStandardEnvOverrides(
    const std::map<std::string, std::string>& activeEnv = {});

bool IsScrubbedRuntimeEnvKey(std::string_view key);
bool IsDeniedConfigEnvKey(std::string_view key) noexcept;
bool IsAllowedConfigEnvKey(std::string_view key) noexcept;
std::optional<std::string> ReadProcessEnvUtf8(std::string_view key);
bool SetProcessEnvUtf8(std::string_view key, std::string_view value);
bool UnsetProcessEnvUtf8(std::string_view key);

Json::Value BuildActiveEnvEffectiveJson(const std::map<std::string, std::string>& activeEnv,
                                        const std::map<std::string, std::string>& savedEnv);

// Applies startup env overrides (allowlisted config env + explicit CLI --env).
// Only explicit CLI --env scrubbed runtime keys are appended to AILA_WORKER_ENV_PASSTHROUGH;
// configEnv keys never weaken worker environment scrubbing. Returns count of applied keys.
size_t ApplyStartupEnvOverrides(const std::map<std::string, std::string>& configEnv,
                                const std::map<std::string, std::string>& cliEnv);

} // namespace aila::server
