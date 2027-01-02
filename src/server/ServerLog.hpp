#pragma once

#include "base/Profiling.hpp"

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace Json {
class Value;
}

namespace aila::server {

struct ServerLogEntry {
    uint64_t seq = 0;
    std::string timestamp;
    std::string level;
    std::string source;
    std::string message;
    int numericLevel = 1;
};

bool IsValidLogLevelName(std::string_view value) noexcept;
std::optional<aila::LogLevel> TryParseLogLevel(std::string_view value) noexcept;
std::string CanonicalLogLevelName(aila::LogLevel level) noexcept;
std::string UpperLogLevelName(aila::LogLevel level) noexcept;
aila::LogLevel ClampWorkerLogLevel(int rawLevel) noexcept;

std::filesystem::path DefaultServerLogDirectory();
bool ResolveAllowedLogFilePath(const std::filesystem::path& rawPath,
                               const std::filesystem::path& allowedLogDir,
                               std::filesystem::path* resolvedOut = nullptr,
                               std::string* errorOut = nullptr);

class ServerLog final {
public:
    static constexpr size_t kDefaultMaxEntries = 500;

    explicit ServerLog(size_t maxEntries = kDefaultMaxEntries, bool stderrEnabled = true);
    ~ServerLog();

    ServerLog(const ServerLog&) = delete;
    ServerLog& operator=(const ServerLog&) = delete;

    void SetLevel(aila::LogLevel level) noexcept;
    aila::LogLevel Level() const noexcept;

    void SetStderrEnabled(bool enabled) noexcept;
    void SetAllowedLogDirectory(std::filesystem::path dir);
    std::filesystem::path AllowedLogDirectory() const;
    bool OpenFile(const std::filesystem::path& path, std::string* errorOut = nullptr);
    void CloseFile() noexcept;
    std::filesystem::path FilePath() const;

    void Log(aila::LogLevel level, std::string_view source, std::string_view message);

    void Verbose(std::string_view source, std::string_view message) { Log(aila::LogLevel::Verbose, source, message); }
    void Debug(std::string_view source, std::string_view message) { Log(aila::LogLevel::Debug, source, message); }
    void Info(std::string_view source, std::string_view message) { Log(aila::LogLevel::Info, source, message); }
    void Warn(std::string_view source, std::string_view message) { Log(aila::LogLevel::Warning, source, message); }
    void Error(std::string_view source, std::string_view message) { Log(aila::LogLevel::Error, source, message); }

    std::vector<ServerLogEntry> Query(uint64_t sinceSeq = 0,
                                      size_t limit = kDefaultMaxEntries,
                                      std::optional<aila::LogLevel> minLevel = std::nullopt,
                                      uint64_t* latestSeqOut = nullptr) const;

    Json::Value QueryJson(uint64_t sinceSeq = 0,
                          size_t limit = kDefaultMaxEntries,
                          std::optional<aila::LogLevel> minLevel = std::nullopt) const;

    void Clear() noexcept;

    using Observer = std::function<void(const ServerLogEntry&)>;
    void SetObserver(Observer observer);
    std::optional<ServerLogEntry> LatestEntry() const;

private:
    static constexpr size_t kFlushByteThreshold = 16 * 1024;
    static constexpr std::chrono::milliseconds kFlushInterval{500};

    const size_t maxEntries_;
    std::atomic<aila::LogLevel> minLevel_{aila::LogLevel::Info};
    mutable std::mutex mutex_;
    std::deque<ServerLogEntry> entries_;
    uint64_t nextSeq_ = 1;
    Observer observer_;

    mutable std::mutex ioMutex_;
    bool stderrEnabled_ = true;
    std::filesystem::path allowedLogDir_;
    std::filesystem::path filePath_;
    std::ofstream file_;
    size_t bufferedBytes_ = 0;
    std::chrono::steady_clock::time_point lastFlushTime_;
};

ServerLog& DefaultServerLog();
void InstallAilaLogBridge();
void InstallTrantorLogBridge();
void SyncLogLevelsToRuntime(aila::LogLevel level);

} // namespace aila::server
