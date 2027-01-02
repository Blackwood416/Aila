#include "server/ServerLog.hpp"

#ifdef _WIN32
#include <Windows.h>
#else
#include <cerrno>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif
#include <json/json.h>
#include <trantor/utils/Logger.h>

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <iostream>
#include <limits>
#include <sstream>

namespace aila::server {
namespace {

std::string LowerAscii(std::string_view value) {
    std::string out;
    out.reserve(value.size());
    for (const unsigned char ch : value) {
        out.push_back(static_cast<char>(std::tolower(ch)));
    }
    return out;
}

std::string FormatLocalTimestamp() {
#ifndef _WIN32
    const auto now = std::chrono::system_clock::now();
    const std::time_t seconds = std::chrono::system_clock::to_time_t(now);
    const auto millis = std::chrono::duration_cast<std::chrono::milliseconds>(
        now.time_since_epoch()).count() % 1000;
    std::tm local{};
    localtime_r(&seconds, &local);
    char buf[48];
    std::snprintf(buf, sizeof(buf), "%04d-%02d-%02d %02d:%02d:%02d.%03d",
                  local.tm_year + 1900, local.tm_mon + 1, local.tm_mday,
                  local.tm_hour, local.tm_min, local.tm_sec, static_cast<int>(millis));
    return std::string(buf);
#else
    SYSTEMTIME st{};
    GetLocalTime(&st);
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%04u-%02u-%02u %02u:%02u:%02u.%03u",
                  static_cast<unsigned>(st.wYear),
                  static_cast<unsigned>(st.wMonth),
                  static_cast<unsigned>(st.wDay),
                  static_cast<unsigned>(st.wHour),
                  static_cast<unsigned>(st.wMinute),
                  static_cast<unsigned>(st.wSecond),
                  static_cast<unsigned>(st.wMilliseconds));
    return std::string(buf);
#endif
}

std::string SanitizeLogText(std::string_view raw) {
    while (!raw.empty() && (raw.back() == '\n' || raw.back() == '\r')) {
        raw.remove_suffix(1);
    }
    std::string out;
    out.reserve(raw.size());
    for (const char ch : raw) {
        if (ch == '\0') {
            continue;
        }
        if (ch == '\r') {
            continue;
        }
        if (ch == '\n') {
            out.append(" | ");
            continue;
        }
        out.push_back(ch);
    }
    return out;
}

void BridgeAilaLogCallback(int level, const char* message, void*) {
    if (!message) return;
    DefaultServerLog().Log(ClampWorkerLogLevel(level), "aila", message);
}

trantor::Logger::LogLevel ToTrantorLevel(aila::LogLevel level) noexcept {
    switch (level) {
        case aila::LogLevel::Verbose: return trantor::Logger::kTrace;
        case aila::LogLevel::Debug:   return trantor::Logger::kDebug;
        case aila::LogLevel::Info:    return trantor::Logger::kInfo;
        case aila::LogLevel::Warning: return trantor::Logger::kWarn;
        case aila::LogLevel::Error:   return trantor::Logger::kError;
    }
    return trantor::Logger::kWarn;
}

aila::LogLevel ParseTrantorLogLevel(std::string_view line) noexcept {
    if (line.find(" FATAL ") != std::string_view::npos || line.find(" ERROR ") != std::string_view::npos) {
        return aila::LogLevel::Error;
    }
    if (line.find(" WARN ") != std::string_view::npos) {
        return aila::LogLevel::Warning;
    }
    if (line.find(" INFO ") != std::string_view::npos) {
        return aila::LogLevel::Info;
    }
    if (line.find(" DEBUG ") != std::string_view::npos) {
        return aila::LogLevel::Debug;
    }
    if (line.find(" TRACE ") != std::string_view::npos) {
        return aila::LogLevel::Verbose;
    }
    return aila::LogLevel::Info;
}

bool IsWindowsReparsePoint(const std::filesystem::path& p) noexcept {
#ifdef _WIN32
    const DWORD attrs = GetFileAttributesW(p.c_str());
    return attrs != INVALID_FILE_ATTRIBUTES && (attrs & FILE_ATTRIBUTE_REPARSE_POINT) != 0;
#else
    (void)p;
    return false;
#endif
}

bool HasInvalidLogFileChars(std::string_view text) noexcept {
    if (text.size() > 4096) return true;
    for (const unsigned char ch : text) {
        if (ch < 0x20 || ch == 0x7f) return true;
    }
    return false;
}

bool IsValidLogFileNameComponent(const std::filesystem::path& name) noexcept {
    if (name.empty()) return false;
    const std::string utf8 = name.u8string();
    if (utf8.empty() || utf8 == "." || utf8 == ".." || utf8.size() > 255) return false;
    if (HasInvalidLogFileChars(utf8)) return false;
    for (const char ch : utf8) {
        if (ch == '/' || ch == '\\' || ch == ':') return false;
    }
    return true;
}

std::filesystem::path CurrentExecutableDirectoryForLogs() {
#ifndef _WIN32
    std::error_code ec;
    const auto exe = std::filesystem::read_symlink("/proc/self/exe", ec);
    if (!ec && !exe.empty()) {
        return exe.parent_path().lexically_normal();
    }
    return std::filesystem::current_path(ec).lexically_normal();
#else
    std::vector<wchar_t> buffer(MAX_PATH);
    for (;;) {
        const DWORD copied = GetModuleFileNameW(nullptr, buffer.data(), static_cast<DWORD>(buffer.size()));
        if (copied == 0) {
            std::error_code ec;
            return std::filesystem::current_path(ec).lexically_normal();
        }
        if (copied < buffer.size()) {
            return std::filesystem::path(std::wstring(buffer.data(), copied)).parent_path().lexically_normal();
        }
        if (buffer.size() > (std::numeric_limits<DWORD>::max)() / 2) {
            std::error_code ec;
            return std::filesystem::current_path(ec).lexically_normal();
        }
        buffer.resize(buffer.size() * 2);
    }
#endif
}

std::filesystem::path NormalizeDirectoryPath(const std::filesystem::path& dir) {
    std::error_code ec;
    const auto absDir = dir.empty() ? std::filesystem::current_path(ec) : std::filesystem::absolute(dir, ec);
    auto normalized = (ec ? dir : absDir).lexically_normal();
    while (!normalized.empty() && normalized.filename().empty() && normalized != normalized.root_path()) {
        normalized = normalized.parent_path();
    }
    return normalized;
}

} // namespace

std::filesystem::path DefaultServerLogDirectory() {
    const auto baseDir = CurrentExecutableDirectoryForLogs();
    if (baseDir.empty()) {
        return NormalizeDirectoryPath(std::filesystem::path("logs"));
    }
    return NormalizeDirectoryPath(baseDir / "logs");
}

bool ResolveAllowedLogFilePath(const std::filesystem::path& rawPath,
                               const std::filesystem::path& allowedLogDir,
                               std::filesystem::path* resolvedOut,
                               std::string* errorOut) {
    auto fail = [&](std::string msg) {
        if (errorOut) *errorOut = std::move(msg);
        return false;
    };

    if (rawPath.empty()) {
        if (resolvedOut) resolvedOut->clear();
        return true;
    }

    const std::string rawUtf8 = rawPath.u8string();
    if (HasInvalidLogFileChars(rawUtf8)) {
        return fail("log_file contains control characters or exceeds maximum length");
    }

    for (const auto& part : rawPath) {
        const std::string partUtf8 = part.u8string();
        if (partUtf8 == ".." || partUtf8 == ".") {
            return fail("log_file must not contain relative traversal components ('.' or '..')");
        }
    }

    const std::filesystem::path normAllowedDir = NormalizeDirectoryPath(
        allowedLogDir.empty() ? DefaultServerLogDirectory() : allowedLogDir);
    if (normAllowedDir.empty()) {
        return fail("Allowed server log directory cannot be resolved");
    }

    std::error_code ec;
    const auto dirStatus = std::filesystem::symlink_status(normAllowedDir, ec);
    if (!ec && dirStatus.type() != std::filesystem::file_type::not_found) {
        if (std::filesystem::is_symlink(dirStatus) || IsWindowsReparsePoint(normAllowedDir)) {
            return fail("Server log directory must not be a symlink");
        }
        if (!std::filesystem::is_directory(dirStatus)) {
            return fail("Server log directory path is not a directory");
        }
    }

    std::filesystem::path fileName;
    if (rawPath.is_absolute()) {
        const auto normRaw = rawPath.lexically_normal();
        fileName = normRaw.filename();
        if (!IsValidLogFileNameComponent(fileName)) {
            return fail("log_file must specify a regular filename inside the server log directory");
        }
        const auto normParent = NormalizeDirectoryPath(normRaw.parent_path());
        if (normParent != normAllowedDir) {
            return fail("log_file must reside directly inside the server log directory: " +
                        normAllowedDir.u8string());
        }
    } else {
        if (rawPath.has_root_name() || rawPath.has_root_directory() || rawPath.has_parent_path()) {
            return fail("log_file must be a regular filename inside the server log directory without subdirectories");
        }
        fileName = rawPath.filename();
        if (!IsValidLogFileNameComponent(fileName)) {
            return fail("log_file must be a valid regular filename");
        }
    }

    const std::filesystem::path candidate = (normAllowedDir / fileName).lexically_normal();
    if (NormalizeDirectoryPath(candidate.parent_path()) != normAllowedDir) {
        return fail("log_file resolved outside the server log directory");
    }

    const auto fileStatus = std::filesystem::symlink_status(candidate, ec);
    if (!ec && fileStatus.type() != std::filesystem::file_type::not_found) {
        if (std::filesystem::is_symlink(fileStatus) || IsWindowsReparsePoint(candidate)) {
            return fail("log_file must not be a symlink");
        }
        if (!std::filesystem::is_regular_file(fileStatus)) {
            return fail("log_file must be a regular file");
        }
    }

    if (resolvedOut) {
        *resolvedOut = candidate;
    }
    return true;
}

bool IsValidLogLevelName(std::string_view value) noexcept {
    return value == "verbose" || value == "debug" || value == "info" ||
           value == "warning" || value == "error";
}

std::optional<aila::LogLevel> TryParseLogLevel(std::string_view value) noexcept {
    const std::string lower = LowerAscii(value);
    if (lower == "verbose" || lower == "trace" || lower == "-1") return aila::LogLevel::Verbose;
    if (lower == "debug" || lower == "0") return aila::LogLevel::Debug;
    if (lower == "info" || lower == "1") return aila::LogLevel::Info;
    if (lower == "warning" || lower == "warn" || lower == "2") return aila::LogLevel::Warning;
    if (lower == "error" || lower == "3") return aila::LogLevel::Error;
    return std::nullopt;
}

std::string CanonicalLogLevelName(aila::LogLevel level) noexcept {
    return aila::log_level_name(level);
}

std::string UpperLogLevelName(aila::LogLevel level) noexcept {
    switch (level) {
        case aila::LogLevel::Verbose: return "VERBOSE";
        case aila::LogLevel::Debug:   return "DEBUG";
        case aila::LogLevel::Info:    return "INFO";
        case aila::LogLevel::Warning: return "WARNING";
        case aila::LogLevel::Error:   return "ERROR";
    }
    return "INFO";
}

aila::LogLevel ClampWorkerLogLevel(int rawLevel) noexcept {
    if (rawLevel <= static_cast<int>(aila::LogLevel::Verbose)) return aila::LogLevel::Verbose;
    if (rawLevel == static_cast<int>(aila::LogLevel::Debug)) return aila::LogLevel::Debug;
    if (rawLevel == static_cast<int>(aila::LogLevel::Info)) return aila::LogLevel::Info;
    if (rawLevel == static_cast<int>(aila::LogLevel::Warning)) return aila::LogLevel::Warning;
    return aila::LogLevel::Error;
}

ServerLog::ServerLog(size_t maxEntries, bool stderrEnabled)
    : maxEntries_(std::max<size_t>(1, maxEntries)),
      stderrEnabled_(stderrEnabled),
      allowedLogDir_(DefaultServerLogDirectory()),
      lastFlushTime_(std::chrono::steady_clock::now()) {}

ServerLog::~ServerLog() {
    CloseFile();
}

void ServerLog::SetLevel(aila::LogLevel level) noexcept {
    minLevel_.store(level, std::memory_order_relaxed);
}

aila::LogLevel ServerLog::Level() const noexcept {
    return minLevel_.load(std::memory_order_relaxed);
}

void ServerLog::SetStderrEnabled(bool enabled) noexcept {
    std::lock_guard<std::mutex> ioLock(ioMutex_);
    if (!enabled && stderrEnabled_ && bufferedBytes_ > 0) {
        std::cerr.flush();
    }
    stderrEnabled_ = enabled;
}

void ServerLog::SetAllowedLogDirectory(std::filesystem::path dir) {
    std::lock_guard<std::mutex> ioLock(ioMutex_);
    allowedLogDir_ = NormalizeDirectoryPath(dir.empty() ? DefaultServerLogDirectory() : dir);
}

std::filesystem::path ServerLog::AllowedLogDirectory() const {
    std::lock_guard<std::mutex> ioLock(ioMutex_);
    return allowedLogDir_;
}

bool ServerLog::OpenFile(const std::filesystem::path& path, std::string* errorOut) {
    std::lock_guard<std::mutex> ioLock(ioMutex_);
    if (file_.is_open()) {
        file_.flush();
        file_.close();
    }
    if (stderrEnabled_ && bufferedBytes_ > 0) {
        std::cerr.flush();
    }
    filePath_.clear();
    bufferedBytes_ = 0;
    lastFlushTime_ = std::chrono::steady_clock::now();
    if (path.empty()) {
        return true;
    }

    std::filesystem::path resolved;
    if (!ResolveAllowedLogFilePath(path, allowedLogDir_, &resolved, errorOut)) {
        return false;
    }

    std::error_code ec;
    const auto parent = resolved.parent_path();
    const auto preDirStatus = std::filesystem::symlink_status(parent, ec);
    if (!ec && preDirStatus.type() != std::filesystem::file_type::not_found) {
        if (std::filesystem::is_symlink(preDirStatus) || IsWindowsReparsePoint(parent)) {
            if (errorOut) *errorOut = "Server log directory must not be a symlink";
            return false;
        }
    }
    std::filesystem::create_directories(parent, ec);
    if (ec) {
        if (errorOut) *errorOut = "Cannot create log directory: " + ec.message();
        return false;
    }

    const auto postDirStatus = std::filesystem::symlink_status(parent, ec);
    if (ec || std::filesystem::is_symlink(postDirStatus) || IsWindowsReparsePoint(parent) ||
        !std::filesystem::is_directory(postDirStatus)) {
        if (errorOut) *errorOut = "Server log directory is invalid or a symlink";
        return false;
    }

    const auto canonicalParent = std::filesystem::canonical(parent, ec);
    if (ec) {
        if (errorOut) *errorOut = "Cannot canonicalize log directory: " + ec.message();
        return false;
    }
    const auto finalPath = canonicalParent / resolved.filename();

    const auto targetStatus = std::filesystem::symlink_status(finalPath, ec);
    if (!ec && targetStatus.type() != std::filesystem::file_type::not_found) {
        if (std::filesystem::is_symlink(targetStatus) || IsWindowsReparsePoint(finalPath)) {
            if (errorOut) *errorOut = "log_file must not be a symlink";
            return false;
        }
        if (!std::filesystem::is_regular_file(targetStatus)) {
            if (errorOut) *errorOut = "log_file must be a regular file";
            return false;
        }
    }

#ifndef _WIN32
    const int fd = ::open(finalPath.c_str(), O_WRONLY | O_CREAT | O_APPEND | O_NOFOLLOW, 0600);
    if (fd < 0) {
        const int errNo = errno;
        if (errorOut) {
            *errorOut = (errNo == ELOOP)
                ? std::string("log_file must not be a symlink")
                : ("Cannot open log file: " + std::string(std::strerror(errNo)));
        }
        return false;
    }
    struct stat st{};
    const bool isReg = (::fstat(fd, &st) == 0) && S_ISREG(st.st_mode);
    ::close(fd);
    if (!isReg) {
        if (errorOut) *errorOut = "log_file must be a regular file";
        return false;
    }
#endif

    file_.open(finalPath, std::ios::binary | std::ios::app);
    if (!file_) {
        if (errorOut) *errorOut = "Cannot open log file: " + finalPath.u8string();
        return false;
    }
    filePath_ = finalPath;
    bufferedBytes_ = 0;
    lastFlushTime_ = std::chrono::steady_clock::now();
    return true;
}

void ServerLog::CloseFile() noexcept {
    std::lock_guard<std::mutex> ioLock(ioMutex_);
    if (file_.is_open()) {
        file_.flush();
        file_.close();
    }
    if (stderrEnabled_ && bufferedBytes_ > 0) {
        std::cerr.flush();
    }
    filePath_.clear();
    bufferedBytes_ = 0;
    lastFlushTime_ = std::chrono::steady_clock::now();
}

std::filesystem::path ServerLog::FilePath() const {
    std::lock_guard<std::mutex> ioLock(ioMutex_);
    return filePath_;
}

void ServerLog::Log(aila::LogLevel level, std::string_view source, std::string_view message) {
    if (static_cast<int>(level) < static_cast<int>(minLevel_.load(std::memory_order_relaxed))) {
        return;
    }

    const std::string cleanMsg = SanitizeLogText(message);
    if (cleanMsg.empty()) {
        return;
    }
    const std::string cleanSrc = source.empty() ? std::string("server") : SanitizeLogText(source);
    const std::string ts = FormatLocalTimestamp();
    const std::string levelLower = CanonicalLogLevelName(level);
    const std::string levelUpper = UpperLogLevelName(level);

    std::string formatted;
    formatted.reserve(ts.size() + levelUpper.size() + cleanSrc.size() + cleanMsg.size() + 12);
    formatted.push_back('[');
    formatted.append(ts);
    formatted.append("] [");
    formatted.append(levelUpper);
    formatted.append("] [");
    formatted.append(cleanSrc);
    formatted.append("] ");
    formatted.append(cleanMsg);
    formatted.push_back('\n');

    ServerLogEntry observedCopy;
    Observer observerCopy;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        ServerLogEntry entry;
        entry.seq = nextSeq_++;
        entry.timestamp = ts;
        entry.level = levelLower;
        entry.source = cleanSrc;
        entry.message = cleanMsg;
        entry.numericLevel = static_cast<int>(level);

        if (observer_) {
            observedCopy = entry;
            observerCopy = observer_;
        }

        if (entries_.size() >= maxEntries_) {
            entries_.pop_front();
        }
        entries_.push_back(std::move(entry));
    }

    {
        std::lock_guard<std::mutex> ioLock(ioMutex_);
        const bool writeStderr = stderrEnabled_;
        const bool writeFile = file_.is_open();
        if (writeStderr || writeFile) {
            if (writeStderr) {
                std::cerr.write(formatted.data(), static_cast<std::streamsize>(formatted.size()));
            }
            if (writeFile) {
                file_.write(formatted.data(), static_cast<std::streamsize>(formatted.size()));
            }
            bufferedBytes_ += formatted.size();
            const auto now = std::chrono::steady_clock::now();
            const bool shouldFlush =
                static_cast<int>(level) >= static_cast<int>(aila::LogLevel::Warning) ||
                bufferedBytes_ >= kFlushByteThreshold ||
                (now - lastFlushTime_) >= kFlushInterval;
            if (shouldFlush) {
                if (writeStderr) {
                    std::cerr.flush();
                }
                if (writeFile) {
                    file_.flush();
                }
                bufferedBytes_ = 0;
                lastFlushTime_ = now;
            }
        }
    }

    if (observerCopy) {
        try {
            observerCopy(observedCopy);
        } catch (...) {}
    }
}

std::vector<ServerLogEntry> ServerLog::Query(uint64_t sinceSeq,
                                             size_t limit,
                                             std::optional<aila::LogLevel> minLevel,
                                             uint64_t* latestSeqOut) const {
    std::lock_guard<std::mutex> lock(mutex_);
    if (latestSeqOut) {
        *latestSeqOut = nextSeq_ > 1 ? nextSeq_ - 1 : 0;
    }
    const size_t boundedLimit = std::min<size_t>(std::max<size_t>(1, limit), maxEntries_);
    std::vector<ServerLogEntry> result;
    result.reserve(std::min(entries_.size(), boundedLimit));
    for (const auto& entry : entries_) {
        if (entry.seq <= sinceSeq) {
            continue;
        }
        if (minLevel && entry.numericLevel < static_cast<int>(*minLevel)) {
            continue;
        }
        result.push_back(entry);
    }
    if (result.size() > boundedLimit) {
        result.erase(result.begin(), result.begin() + static_cast<std::ptrdiff_t>(result.size() - boundedLimit));
    }
    return result;
}

Json::Value ServerLog::QueryJson(uint64_t sinceSeq,
                                 size_t limit,
                                 std::optional<aila::LogLevel> minLevel) const {
    uint64_t latestSeq = 0;
    const auto items = Query(sinceSeq, limit, minLevel, &latestSeq);
    Json::Value root(Json::objectValue);
    root["latest_seq"] = Json::UInt64(latestSeq);
    root["level"] = CanonicalLogLevelName(Level());
    Json::Value arr(Json::arrayValue);
    for (const auto& item : items) {
        Json::Value obj(Json::objectValue);
        obj["seq"] = Json::UInt64(item.seq);
        obj["timestamp"] = item.timestamp;
        obj["level"] = item.level;
        obj["source"] = item.source;
        obj["message"] = item.message;
        arr.append(std::move(obj));
    }
    root["entries"] = std::move(arr);
    return root;
}

void ServerLog::Clear() noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    entries_.clear();
}

void ServerLog::SetObserver(Observer observer) {
    std::lock_guard<std::mutex> lock(mutex_);
    observer_ = std::move(observer);
}

std::optional<ServerLogEntry> ServerLog::LatestEntry() const {
    std::lock_guard<std::mutex> lock(mutex_);
    if (entries_.empty()) return std::nullopt;
    return entries_.back();
}

ServerLog& DefaultServerLog() {
    static ServerLog instance(ServerLog::kDefaultMaxEntries, true);
    return instance;
}

void InstallAilaLogBridge() {
    aila::set_log_callback(&BridgeAilaLogCallback, nullptr);
}

void InstallTrantorLogBridge() {
    trantor::Logger::setOutputFunction(
        [](const char* msg, const uint64_t len) {
            if (!msg || len == 0) return;
            std::string_view sv(msg, static_cast<size_t>(len));
            const auto lv = ParseTrantorLogLevel(sv);
            DefaultServerLog().Log(lv, "http", sv);
        },
        []() {});
}

void SyncLogLevelsToRuntime(aila::LogLevel level) {
    DefaultServerLog().SetLevel(level);
    aila::set_log_level(level);
    // Keep Trantor at Warn unless server is Info/Debug/Verbose, where Info is still noisy?
    // Actually Trantor kInfo logs socket/drogon info; let's map Warning/Error -> kWarn/kError,
    // Info -> kWarn (to avoid noisy Drogon startup/connection spam at Info), Debug -> kDebug, Verbose -> kTrace!
    const trantor::Logger::LogLevel trantorLv =
        (level == aila::LogLevel::Info) ? trantor::Logger::kWarn : ToTrantorLevel(level);
    trantor::Logger::setLogLevel(trantorLv);
}

} // namespace aila::server
