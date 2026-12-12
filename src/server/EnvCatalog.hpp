#pragma once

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
};

const std::vector<EnvVarSpec>& GetEnvCatalog();
Json::Value EnvCatalogToJson();

bool IsScrubbedRuntimeEnvKey(std::string_view key);
std::optional<std::string> ReadProcessEnvUtf8(std::string_view key);
bool SetProcessEnvUtf8(std::string_view key, std::string_view value);
bool UnsetProcessEnvUtf8(std::string_view key);

Json::Value BuildActiveEnvEffectiveJson(const std::map<std::string, std::string>& activeEnv,
                                        const std::map<std::string, std::string>& savedEnv);

// Applies startup env overrides (config + --env) and appends any configured scrubbed
// runtime variable keys to AILA_WORKER_ENV_PASSTHROUGH. Returns count of applied keys.
size_t ApplyStartupEnvOverrides(const std::map<std::string, std::string>& configEnv,
                                const std::map<std::string, std::string>& cliEnv);

} // namespace aila::server
