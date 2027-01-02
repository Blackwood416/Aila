#include "runtime/InferenceClient.hpp"

#ifdef _WIN32
#include "ipc/Win32Pipe.hpp"
#include "runtime/ChildEnvironment.hpp"
#include "runtime/RuntimeDirectory.hpp"

#include <Windows.h>
#include <algorithm>
#include <array>
#include <climits>
#include <condition_variable>
#include <limits>
#include <mutex>
#include <string_view>
#include <utility>

namespace aila::runtime {
namespace {
namespace fs = std::filesystem;
using namespace std::chrono_literals;

class Handle {
public:
    Handle() = default;
    explicit Handle(HANDLE value) : value_(value) {}
    ~Handle() { Reset(); }
    Handle(const Handle&) = delete;
    Handle& operator=(const Handle&) = delete;
    Handle(Handle&& other) noexcept : value_(other.Release()) {}
    Handle& operator=(Handle&& other) noexcept {
        if (this != &other) Reset(other.Release());
        return *this;
    }
    HANDLE Get() const noexcept { return value_; }
    explicit operator bool() const noexcept { return value_ && value_ != INVALID_HANDLE_VALUE; }
    HANDLE Release() noexcept { auto result = value_; value_ = nullptr; return result; }
    void Reset(HANDLE value = nullptr) noexcept { if (*this) CloseHandle(value_); value_ = value; }
private:
    HANDLE value_ = nullptr;
};

std::string win_error(const char* operation) {
    return std::string(operation) + " failed with Win32 error " + std::to_string(GetLastError());
}

std::string utf8(const std::wstring& value) {
    if (value.size() > static_cast<size_t>(std::numeric_limits<int>::max())) throw std::runtime_error("Runtime path is too long");
    const int length = static_cast<int>(value.size());
    const int size = WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, value.data(), length, nullptr, 0, nullptr, nullptr);
    if (size <= 0) throw std::runtime_error("Invalid runtime path encoding");
    std::string result(static_cast<size_t>(size), '\0');
    if (WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, value.data(), length, result.data(), size, nullptr, nullptr) != size) {
        throw std::runtime_error("Invalid runtime path encoding");
    }
    return result;
}

bool same_path(const fs::path& a, const fs::path& b) {
    const auto left = a.lexically_normal().wstring();
    const auto right = b.lexically_normal().wstring();
    if (left.size() > INT_MAX || right.size() > INT_MAX) return false;
    return CompareStringOrdinal(left.data(), static_cast<int>(left.size()), right.data(), static_cast<int>(right.size()), TRUE) == CSTR_EQUAL;
}

fs::path strip_extended(std::wstring value) {
    if (value.rfind(L"\\\\?\\UNC\\", 0) == 0) value = L"\\\\" + value.substr(8);
    else if (value.rfind(L"\\\\?\\", 0) == 0) value.erase(0, 4);
    return fs::path(value).lexically_normal();
}

fs::path handle_path(HANDLE handle) {
    std::vector<wchar_t> buffer(MAX_PATH);
    for (;;) {
        const DWORD size = GetFinalPathNameByHandleW(handle, buffer.data(), static_cast<DWORD>(buffer.size()), FILE_NAME_NORMALIZED | VOLUME_NAME_DOS);
        if (!size) throw std::runtime_error(win_error("GetFinalPathNameByHandleW"));
        if (size < buffer.size()) return strip_extended(std::wstring(buffer.data(), size));
        buffer.resize(static_cast<size_t>(size) + 1);
    }
}

bool ordinary_directory(DWORD attributes) {
    return attributes != INVALID_FILE_ATTRIBUTES && (attributes & FILE_ATTRIBUTE_DIRECTORY) &&
        !(attributes & FILE_ATTRIBUTE_REPARSE_POINT);
}

bool ordinary_file(DWORD attributes) {
    return attributes != INVALID_FILE_ATTRIBUTES && !(attributes & (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_REPARSE_POINT));
}

DWORD handle_attributes(HANDLE handle) {
    BY_HANDLE_FILE_INFORMATION info{};
    if (!GetFileInformationByHandle(handle, &info)) throw std::runtime_error(win_error("GetFileInformationByHandle"));
    return info.dwFileAttributes;
}

void verify_components(const fs::path& path) {
    fs::path current = path.root_path();
    if (current.empty() || !ordinary_directory(GetFileAttributesW(current.c_str()))) {
        throw std::runtime_error("Runtime root must be an ordinary absolute directory");
    }
    for (const auto& component : path.relative_path()) {
        current /= component;
        if (!ordinary_directory(GetFileAttributesW(current.c_str()))) {
            throw std::runtime_error("Runtime path contains a missing directory or reparse point");
        }
    }
}

Handle validation_handle(const fs::path& path, DWORD flags) {
    Handle result(CreateFileW(path.c_str(), FILE_READ_ATTRIBUTES, FILE_SHARE_READ, nullptr,
                              OPEN_EXISTING, flags | FILE_FLAG_OPEN_REPARSE_POINT, nullptr));
    if (!result) throw std::runtime_error(win_error("CreateFileW(runtime validation)"));
    return result;
}

struct LaunchPaths {
    fs::path runtime;
    fs::path worker;
    Handle runtimeLock;
    Handle workerLock;
};

// Keep the v1 launch checks intact without changing WorkerProcess's anonymous
// implementation or its ABI: reject reparse components, hold validation
// handles through suspended image verification, and restrict inheritance.
LaunchPaths validate_paths(const fs::path& runtime, const fs::path& executable) {
    LaunchPaths result;
    result.runtime = fs::absolute(runtime).lexically_normal();
    result.worker = fs::absolute(executable).lexically_normal();
    verify_components(result.runtime);
    if (!same_path(result.worker.parent_path(), result.runtime)) {
        throw std::runtime_error("Worker must reside directly in the isolated runtime directory");
    }
    result.runtimeLock = validation_handle(result.runtime, FILE_FLAG_BACKUP_SEMANTICS);
    if (!ordinary_directory(handle_attributes(result.runtimeLock.Get())) ||
        !ordinary_file(GetFileAttributesW(result.worker.c_str()))) {
        throw std::runtime_error("Runtime/Worker must not be a reparse point");
    }
    result.workerLock = validation_handle(result.worker, 0);
    if (!ordinary_file(handle_attributes(result.workerLock.Get()))) throw std::runtime_error("Worker is not an ordinary file");
    result.runtime = handle_path(result.runtimeLock.Get());
    result.worker = handle_path(result.workerLock.Get());
    verify_components(result.runtime);
    if (!same_path(result.worker.parent_path(), result.runtime)) throw std::runtime_error("Resolved Worker escaped its runtime directory");
    return result;
}

std::wstring quote(std::wstring_view text) {
    std::wstring result = L"\"";
    size_t slashes = 0;
    for (wchar_t c : text) {
        if (c == L'\\') { ++slashes; continue; }
        result.append(c == L'"' ? slashes * 2 + 1 : slashes, L'\\');
        result.push_back(c);
        slashes = 0;
    }
    result.append(slashes * 2, L'\\');
    result.push_back(L'"');
    return result;
}

void append(std::wstring& command, std::wstring_view argument) {
    if (!command.empty()) command.push_back(L' ');
    command += quote(argument);
}

void pipe(Handle& read, Handle& write) {
    constexpr DWORD kPipeBufferBytes = 256 * 1024;
    SECURITY_ATTRIBUTES security{sizeof(SECURITY_ATTRIBUTES), nullptr, TRUE};
    HANDLE r = nullptr, w = nullptr;
    if (!CreatePipe(&r, &w, &security, kPipeBufferBytes)) throw std::runtime_error(win_error("CreatePipe"));
    read.Reset(r);
    write.Reset(w);
}

void private_end(HANDLE handle) {
    if (!SetHandleInformation(handle, HANDLE_FLAG_INHERIT, 0)) throw std::runtime_error(win_error("SetHandleInformation"));
}

class Attributes {
public:
    Attributes() {
        SIZE_T size = 0;
        InitializeProcThreadAttributeList(nullptr, 1, 0, &size);
        if (!size) throw std::runtime_error(win_error("InitializeProcThreadAttributeList"));
        storage.resize(size);
        value = reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(storage.data());
        if (!InitializeProcThreadAttributeList(value, 1, 0, &size)) {
            value = nullptr;
            throw std::runtime_error(win_error("InitializeProcThreadAttributeList"));
        }
    }
    ~Attributes() { if (value) DeleteProcThreadAttributeList(value); }
    std::vector<std::byte> storage;
    LPPROC_THREAD_ATTRIBUTE_LIST value = nullptr;
};

fs::path image_path(HANDLE process) {
    std::vector<wchar_t> buffer(MAX_PATH);
    for (;;) {
        DWORD size = static_cast<DWORD>(buffer.size());
        if (QueryFullProcessImageNameW(process, 0, buffer.data(), &size)) return strip_extended(std::wstring(buffer.data(), size));
        if (GetLastError() != ERROR_INSUFFICIENT_BUFFER) throw std::runtime_error(win_error("QueryFullProcessImageNameW"));
        buffer.resize(buffer.size() * 2);
    }
}

class PipeTransport final : public InferenceTransport {
public:
    Handle commandWrite;
    Handle responseRead;
    Handle eventRead;
    Handle process;

    ~PipeTransport() override {
        Stop(true);
        if (process) (void)WaitForSingleObject(process.Get(), 2000);
    }

    bool ReadResponse(ipc::Frame& frame, std::string& error) override {
        const bool first = firstResponse;
        const bool result = Read(responseRead.Get(), wire::Channel::Response, first, frame, error);
        firstResponse = false;
        return result;
    }

    bool ReadEvent(ipc::Frame& frame, std::string& error) override {
        return Read(eventRead.Get(), wire::Channel::Event, false, frame, error);
    }

    bool ReadEventDirect(wire::Event& event, const wire::Limits& /*limits*/, std::string& error) override {
        std::array<std::byte, 8> prefix{};
        if (!ReadAvailable(eventRead.Get(), prefix.data(), prefix.size(), error)) return false;
        wire::Limits activeLimits;
        {
            std::lock_guard<std::mutex> lock(mutex);
            activeLimits = limits_;
        }
        const auto bounds = wire::frame_bounds(wire::Channel::Event, activeLimits);
        wire::FrameSizes sizes;
        wire::ValidationError validation;
        if (!wire::inspect_prefix(prefix.data(), prefix.size(), sizes, validation, bounds)) {
            throw InferenceClientError(ClientErrorCode::ProtocolError, validation.message, validation.code);
        }
        eventReadBuffer_.resize(sizes.totalBytes);
        std::copy(prefix.begin(), prefix.end(), eventReadBuffer_.begin());
        if (!ReadAvailable(eventRead.Get(), eventReadBuffer_.data() + prefix.size(),
                           eventReadBuffer_.size() - prefix.size(), error)) return false;
        if (!wire::decode_event_frame(eventReadBuffer_, event, validation, activeLimits)) {
            throw InferenceClientError(validation.code == wire::ErrorCode::UnsupportedProtocol
                    ? ClientErrorCode::RemoteError : ClientErrorCode::ProtocolError,
                validation.message, validation.code);
        }
        return true;
    }

    bool WriteCommand(const ipc::Frame& frame, std::string& error) override {
        wire::Limits limits;
        {
            std::lock_guard<std::mutex> lock(mutex);
            if (stopped) { error = "Inference pipe is closed"; return false; }
            limits = limits_;
            HANDLE thread = nullptr;
            if (!DuplicateHandle(GetCurrentProcess(), GetCurrentThread(), GetCurrentProcess(), &thread, 0, FALSE, DUPLICATE_SAME_ACCESS)) {
                error = win_error("DuplicateHandle(command writer)");
                return false;
            }
            writerThread.Reset(thread);
        }
        std::vector<std::byte> bytes;
        wire::ValidationError validation;
        bool result = wire::encode_frame(frame, bytes, validation, wire::frame_bounds(wire::Channel::Command, limits));
        if (!result) error = validation.message;
        else result = ipc::write_all(commandWrite.Get(), bytes.data(), bytes.size(), error);
        {
            std::lock_guard<std::mutex> lock(mutex);
            writerThread.Reset();
        }
        return result;
    }

    void SetLimits(const wire::Limits& limits) override {
        std::lock_guard<std::mutex> lock(mutex);
        limits_ = limits;
    }

    void Stop(bool force) noexcept override {
        {
            std::lock_guard<std::mutex> lock(mutex);
            stopped = true;
            if (writerThread) (void)CancelSynchronousIo(writerThread.Get());
        }
        changed.notify_all();
        if (force && process) {
            DWORD code = 0;
            if (GetExitCodeProcess(process.Get(), &code) && code == STILL_ACTIVE) {
                (void)TerminateProcess(process.Get(), ERROR_OPERATION_ABORTED);
            }
        }
    }

    bool WaitForExit(std::chrono::milliseconds timeout, std::string& error) override {
        if (!process) return true;
        const auto bounded = std::max<int64_t>(0, std::min<int64_t>(timeout.count(), INFINITE - 1));
        const DWORD wait = WaitForSingleObject(process.Get(), static_cast<DWORD>(bounded));
        if (wait != WAIT_OBJECT_0) {
            error = wait == WAIT_TIMEOUT ? "Worker process exit timed out" : win_error("WaitForSingleObject");
            return false;
        }
        DWORD code = 0;
        if (!GetExitCodeProcess(process.Get(), &code) || code != 0) {
            error = "Worker exit code " + std::to_string(code);
            return false;
        }
        return true;
    }

private:
    bool ReadAvailable(HANDLE handle, std::byte* destination, size_t count, std::string& error) {
        size_t offset = 0;
        while (offset != count) {
            {
                std::lock_guard<std::mutex> lock(mutex);
                if (stopped) { error = "Inference pipe is closed"; return false; }
            }
            DWORD available = 0;
            if (!PeekNamedPipe(handle, nullptr, 0, nullptr, &available, nullptr)) {
                error = win_error("PeekNamedPipe");
                return false;
            }
            if (!available) {
                std::unique_lock<std::mutex> lock(mutex);
                changed.wait_for(lock, 1ms, [&] { return stopped; });
                continue;
            }
            const size_t amount = std::min(count - offset, static_cast<size_t>(available));
            // There is exactly one reader of this pipe, so this bounded read
            // never waits for bytes that PeekNamedPipe has not observed.
            if (!ipc::read_exact(handle, destination + offset, amount, error)) return false;
            offset += amount;
        }
        return true;
    }

    bool Read(HANDLE handle, wire::Channel channel, bool bootstrap, ipc::Frame& frame, std::string& error) {
        std::array<std::byte, 8> prefix{};
        if (!ReadAvailable(handle, prefix.data(), prefix.size(), error)) return false;
        wire::FrameBounds bounds;
        {
            std::lock_guard<std::mutex> lock(mutex);
            bounds = bootstrap ? wire::bootstrap_bounds() : wire::frame_bounds(channel, limits_);
        }
        wire::FrameSizes sizes;
        wire::ValidationError validation;
        if (!wire::inspect_prefix(prefix.data(), prefix.size(), sizes, validation, bounds)) {
            throw InferenceClientError(ClientErrorCode::ProtocolError, validation.message, validation.code);
        }
        std::vector<std::byte> bytes(sizes.totalBytes);
        std::copy(prefix.begin(), prefix.end(), bytes.begin());
        if (!ReadAvailable(handle, bytes.data() + prefix.size(), bytes.size() - prefix.size(), error)) return false;
        if (!wire::decode_frame(bytes, frame, validation, bounds)) {
            throw InferenceClientError(validation.code == wire::ErrorCode::UnsupportedProtocol
                    ? ClientErrorCode::RemoteError : ClientErrorCode::ProtocolError,
                validation.message, validation.code);
        }
        return true;
    }

    std::mutex mutex;
    std::condition_variable changed;
    wire::Limits limits_;
    std::vector<std::byte> eventReadBuffer_;
    Handle writerThread;
    bool stopped = false;
    bool firstResponse = true;
};
} // namespace

std::shared_ptr<InferenceTransport> StartInferencePipeTransport(
    const fs::path& runtimeDirectory, const fs::path& workerExecutable,
    const std::string& buildId, ExpectedInferenceIdentity& expected,
    const std::vector<EnvironmentDelta>& environmentDeltas,
    const fs::path& stateCacheDir) {
    // RuntimeDirectory supplies the conventional Worker path when requested;
    // validate_paths additionally enforces the v1 handle/path isolation rules.
    const auto selectedWorker = workerExecutable.empty() ? require_worker_executable(runtimeDirectory) : workerExecutable;
    auto validated = validate_paths(runtimeDirectory, selectedWorker);
    const auto systemRoot = system_root_directory();
    auto environment = build_isolated_environment(
        current_environment(), validated.runtime, systemRoot, environmentDeltas);
    auto transport = std::make_shared<PipeTransport>();
    Handle commandRead, responseWrite, eventWrite;
    pipe(commandRead, transport->commandWrite);
    pipe(transport->responseRead, responseWrite);
    pipe(transport->eventRead, eventWrite);
    private_end(transport->commandWrite.Get());
    private_end(transport->responseRead.Get());
    private_end(transport->eventRead.Get());
    std::array<HANDLE, 3> inherited{commandRead.Get(), responseWrite.Get(), eventWrite.Get()};
    Attributes attributes;
    if (!UpdateProcThreadAttribute(attributes.value, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST,
                                   inherited.data(), sizeof(inherited), nullptr, nullptr)) {
        throw std::runtime_error(win_error("UpdateProcThreadAttribute"));
    }
    std::wstring command;
    append(command, validated.worker.wstring());
    append(command, L"--ffi-worker-v2");
    append(command, L"--command-read-handle");
    append(command, std::to_wstring(reinterpret_cast<uintptr_t>(commandRead.Get())));
    append(command, L"--response-write-handle");
    append(command, std::to_wstring(reinterpret_cast<uintptr_t>(responseWrite.Get())));
    append(command, L"--event-write-handle");
    append(command, std::to_wstring(reinterpret_cast<uintptr_t>(eventWrite.Get())));
    if (!stateCacheDir.empty()) {
        append(command, L"--state-cache-dir");
        append(command, stateCacheDir.wstring());
    }
    std::vector<wchar_t> mutableCommand(command.begin(), command.end());
    mutableCommand.push_back(L'\0');
    STARTUPINFOEXW startup{};
    startup.StartupInfo.cb = sizeof(startup);
    startup.lpAttributeList = attributes.value;
    PROCESS_INFORMATION info{};
    const DWORD flags = EXTENDED_STARTUPINFO_PRESENT | CREATE_UNICODE_ENVIRONMENT | CREATE_NO_WINDOW | CREATE_SUSPENDED;
    if (!CreateProcessW(validated.worker.c_str(), mutableCommand.data(), nullptr, nullptr, TRUE,
                        flags, environment.data(), validated.runtime.c_str(), &startup.StartupInfo, &info)) {
        throw std::runtime_error(win_error("CreateProcessW"));
    }
    transport->process.Reset(info.hProcess);
    Handle thread(info.hThread);
    commandRead.Reset();
    responseWrite.Reset();
    eventWrite.Reset();
    if (!same_path(image_path(transport->process.Get()), validated.worker)) {
        throw std::runtime_error("Suspended v2 Worker image does not match the validated executable");
    }
    expected.buildId = buildId;
    expected.executable = utf8(validated.worker.wstring());
    expected.runtimeDirectory = expected.currentDirectory = utf8(validated.runtime.wstring());
    expected.path = utf8(validated.runtime.wstring() + L";" + (systemRoot / L"System32").lexically_normal().wstring() + L";" + systemRoot.wstring());
    propagate_parent_priority(transport->process.Get());
    if (ResumeThread(thread.Get()) == std::numeric_limits<DWORD>::max()) throw std::runtime_error(win_error("ResumeThread"));
    return transport;
}
} // namespace aila::runtime

#else // POSIX

#include "runtime/ChildEnvironment.hpp"
#include "runtime/RuntimeDirectory.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <condition_variable>
#include <csignal>
#include <cstring>
#include <mutex>
#include <string_view>
#include <thread>
#include <utility>

#include <fcntl.h>
#include <poll.h>
#include <spawn.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

namespace aila::runtime {
namespace {
namespace fs = std::filesystem;
using namespace std::chrono_literals;

std::string errno_text(const char* operation, int code) {
    return std::string(operation) + " failed with errno " + std::to_string(code) + ": " + std::strerror(code);
}

class Fd {
public:
    Fd() = default;
    explicit Fd(int value) : value_(value) {}
    ~Fd() { Reset(); }
    Fd(const Fd&) = delete;
    Fd& operator=(const Fd&) = delete;
    Fd(Fd&& other) noexcept : value_(other.Release()) {}
    Fd& operator=(Fd&& other) noexcept { if (this != &other) Reset(other.Release()); return *this; }
    int Get() const noexcept { return value_; }
    explicit operator bool() const noexcept { return value_ >= 0; }
    int Release() noexcept { const int result = value_; value_ = -1; return result; }
    void Reset(int value = -1) noexcept { if (value_ >= 0) ::close(value_); value_ = value; }
private:
    int value_ = -1;
};

void make_pipe(Fd& read, Fd& write) {
    int fds[2] = {-1, -1};
    if (::pipe2(fds, O_CLOEXEC) != 0) throw std::runtime_error(errno_text("pipe2", errno));
    read.Reset(fds[0]);
    write.Reset(fds[1]);
#ifdef F_SETPIPE_SZ
    (void)::fcntl(fds[1], F_SETPIPE_SZ, 256 * 1024);
#endif
}

void set_nonblocking(int fd) {
    const int flags = ::fcntl(fd, F_GETFL);
    if (flags < 0 || ::fcntl(fd, F_SETFL, flags | O_NONBLOCK) != 0)
        throw std::runtime_error(errno_text("fcntl(O_NONBLOCK)", errno));
}

// Move a child-side descriptor above the fixed target range so dup2 to 3..5
// never aliases another descriptor and always clears FD_CLOEXEC.
Fd lift(Fd& fd) {
    const int lifted = ::fcntl(fd.Get(), F_DUPFD_CLOEXEC, 64);
    if (lifted < 0) throw std::runtime_error(errno_text("fcntl(F_DUPFD_CLOEXEC)", errno));
    fd.Reset();
    return Fd(lifted);
}

struct LaunchPaths {
    fs::path runtime;
    fs::path worker;
};

LaunchPaths validate_paths(const fs::path& runtime, const fs::path& executable) {
    std::error_code error;
    LaunchPaths result;
    result.runtime = fs::canonical(fs::absolute(runtime), error);
    if (error || !fs::is_directory(result.runtime))
        throw std::runtime_error("Runtime directory must be an existing directory");
    result.worker = fs::canonical(fs::absolute(executable), error);
    if (error) throw std::runtime_error("Worker executable does not exist: " + executable.string());
    struct stat info {};
    if (::stat(result.worker.c_str(), &info) != 0 || !S_ISREG(info.st_mode))
        throw std::runtime_error("Worker is not an ordinary file");
    if (::access(result.worker.c_str(), X_OK) != 0)
        throw std::runtime_error("Worker is not executable: " + result.worker.string());
    if (result.worker.parent_path() != result.runtime)
        throw std::runtime_error("Worker must reside directly in the isolated runtime directory");
    return result;
}

class PipeTransport final : public InferenceTransport {
public:
    Fd commandWrite;
    Fd responseRead;
    Fd eventRead;
    pid_t pid = -1;

    ~PipeTransport() override {
        Stop(true);
        std::string ignored;
        (void)Reap(2000ms, ignored);
    }

    bool ReadResponse(ipc::Frame& frame, std::string& error) override {
        const bool first = firstResponse;
        const bool result = Read(responseRead.Get(), wire::Channel::Response, first, frame, error);
        firstResponse = false;
        return result;
    }

    bool ReadEvent(ipc::Frame& frame, std::string& error) override {
        return Read(eventRead.Get(), wire::Channel::Event, false, frame, error);
    }

    bool ReadEventDirect(wire::Event& event, const wire::Limits& /*limits*/, std::string& error) override {
        std::array<std::byte, 8> prefix{};
        if (!ReadAvailable(eventRead.Get(), prefix.data(), prefix.size(), error)) return false;
        wire::Limits activeLimits;
        {
            std::lock_guard<std::mutex> lock(mutex);
            activeLimits = limits_;
        }
        const auto bounds = wire::frame_bounds(wire::Channel::Event, activeLimits);
        wire::FrameSizes sizes;
        wire::ValidationError validation;
        if (!wire::inspect_prefix(prefix.data(), prefix.size(), sizes, validation, bounds)) {
            throw InferenceClientError(ClientErrorCode::ProtocolError, validation.message, validation.code);
        }
        eventReadBuffer_.resize(sizes.totalBytes);
        std::copy(prefix.begin(), prefix.end(), eventReadBuffer_.begin());
        if (!ReadAvailable(eventRead.Get(), eventReadBuffer_.data() + prefix.size(),
                           eventReadBuffer_.size() - prefix.size(), error)) return false;
        if (!wire::decode_event_frame(eventReadBuffer_, event, validation, activeLimits)) {
            throw InferenceClientError(validation.code == wire::ErrorCode::UnsupportedProtocol
                    ? ClientErrorCode::RemoteError : ClientErrorCode::ProtocolError,
                validation.message, validation.code);
        }
        return true;
    }

    bool WriteCommand(const ipc::Frame& frame, std::string& error) override {
        wire::Limits limits;
        {
            std::lock_guard<std::mutex> lock(mutex);
            if (stopped) { error = "Inference pipe is closed"; return false; }
            limits = limits_;
        }
        std::vector<std::byte> bytes;
        wire::ValidationError validation;
        if (!wire::encode_frame(frame, bytes, validation, wire::frame_bounds(wire::Channel::Command, limits))) {
            error = validation.message;
            return false;
        }
        std::lock_guard<std::mutex> writer(writeMutex);
        size_t offset = 0;
        while (offset < bytes.size()) {
            if (IsStopped()) { error = "Inference pipe is closed"; return false; }
            const ssize_t written = ::write(commandWrite.Get(), bytes.data() + offset, bytes.size() - offset);
            if (written > 0) { offset += static_cast<size_t>(written); continue; }
            if (written < 0 && errno == EINTR) continue;
            if (written < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
                pollfd descriptor{commandWrite.Get(), POLLOUT, 0};
                (void)::poll(&descriptor, 1, 10);
                continue;
            }
            error = written < 0 ? errno_text("write(command pipe)", errno) : "write(command pipe) wrote nothing";
            return false;
        }
        return true;
    }

    void SetLimits(const wire::Limits& limits) override {
        std::lock_guard<std::mutex> lock(mutex);
        limits_ = limits;
    }

    void Stop(bool force) noexcept override {
        {
            std::lock_guard<std::mutex> lock(mutex);
            stopped = true;
        }
        changed.notify_all();
        if (force) {
            std::lock_guard<std::mutex> lock(processMutex);
            if (pid > 0 && !reaped) {
                (void)::kill(pid, SIGKILL);
                const auto deadline = std::chrono::steady_clock::now() + 250ms;
                for (;;) {
                    const pid_t result = ::waitpid(pid, &status, WNOHANG);
                    if (result == pid || (result < 0 && errno != EINTR)) {
                        reaped = true;
                        break;
                    }
                    if (std::chrono::steady_clock::now() >= deadline) break;
                    std::this_thread::sleep_for(5ms);
                }
            }
        }
    }

    bool WaitForExit(std::chrono::milliseconds timeout, std::string& error) override {
        if (!Reap(timeout, error)) return false;
        std::lock_guard<std::mutex> lock(processMutex);
        if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
            error = WIFSIGNALED(status)
                ? "Worker terminated by signal " + std::to_string(WTERMSIG(status))
                : "Worker exit code " + std::to_string(WIFEXITED(status) ? WEXITSTATUS(status) : -1);
            return false;
        }
        return true;
    }

private:
    bool IsStopped() {
        std::lock_guard<std::mutex> lock(mutex);
        return stopped;
    }

    bool Reap(std::chrono::milliseconds timeout, std::string& error) {
        const auto deadline = std::chrono::steady_clock::now() + std::max(timeout, 0ms);
        for (;;) {
            {
                std::lock_guard<std::mutex> lock(processMutex);
                if (pid <= 0 || reaped) return true;
                const pid_t result = ::waitpid(pid, &status, WNOHANG);
                if (result == pid) { reaped = true; return true; }
                if (result < 0 && errno != EINTR) {
                    error = errno_text("waitpid", errno);
                    reaped = true;
                    return false;
                }
            }
            if (std::chrono::steady_clock::now() >= deadline) {
                error = "Worker process exit timed out";
                return false;
            }
            std::this_thread::sleep_for(5ms);
        }
    }

    bool ReadAvailable(int fd, std::byte* destination, size_t count, std::string& error) {
        size_t offset = 0;
        while (offset != count) {
            if (IsStopped()) { error = "Inference pipe is closed"; return false; }
            const ssize_t received = ::read(fd, destination + offset, count - offset);
            if (received > 0) { offset += static_cast<size_t>(received); continue; }
            if (received == 0) { error = "read failed: unexpected end of pipe"; return false; }
            if (errno == EINTR) continue;
            if (errno == EAGAIN || errno == EWOULDBLOCK) {
                pollfd descriptor{fd, POLLIN, 0};
                (void)::poll(&descriptor, 1, 10);
                continue;
            }
            error = errno_text("read(inference pipe)", errno);
            return false;
        }
        return true;
    }

    bool Read(int fd, wire::Channel channel, bool bootstrap, ipc::Frame& frame, std::string& error) {
        std::array<std::byte, 8> prefix{};
        if (!ReadAvailable(fd, prefix.data(), prefix.size(), error)) return false;
        wire::FrameBounds bounds;
        {
            std::lock_guard<std::mutex> lock(mutex);
            bounds = bootstrap ? wire::bootstrap_bounds() : wire::frame_bounds(channel, limits_);
        }
        wire::FrameSizes sizes;
        wire::ValidationError validation;
        if (!wire::inspect_prefix(prefix.data(), prefix.size(), sizes, validation, bounds)) {
            throw InferenceClientError(ClientErrorCode::ProtocolError, validation.message, validation.code);
        }
        std::vector<std::byte> bytes(sizes.totalBytes);
        std::copy(prefix.begin(), prefix.end(), bytes.begin());
        if (!ReadAvailable(fd, bytes.data() + prefix.size(), bytes.size() - prefix.size(), error)) return false;
        if (!wire::decode_frame(bytes, frame, validation, bounds)) {
            throw InferenceClientError(validation.code == wire::ErrorCode::UnsupportedProtocol
                    ? ClientErrorCode::RemoteError : ClientErrorCode::ProtocolError,
                validation.message, validation.code);
        }
        return true;
    }

    std::mutex mutex;
    std::mutex writeMutex;
    std::mutex processMutex;
    std::condition_variable changed;
    wire::Limits limits_;
    std::vector<std::byte> eventReadBuffer_;
    bool stopped = false;
    bool firstResponse = true;
    bool reaped = false;
    int status = 0;
};

class SpawnActions {
public:
    SpawnActions() {
        if (posix_spawn_file_actions_init(&value) != 0) throw std::runtime_error("posix_spawn_file_actions_init failed");
    }
    ~SpawnActions() { posix_spawn_file_actions_destroy(&value); }
    posix_spawn_file_actions_t value;
};

class SpawnAttributes {
public:
    SpawnAttributes() {
        if (posix_spawnattr_init(&value) != 0) throw std::runtime_error("posix_spawnattr_init failed");
    }
    ~SpawnAttributes() { posix_spawnattr_destroy(&value); }
    posix_spawnattr_t value;
};

} // namespace

std::shared_ptr<InferenceTransport> StartInferencePipeTransport(
    const fs::path& runtimeDirectory, const fs::path& workerExecutable,
    const std::string& buildId, ExpectedInferenceIdentity& expected,
    const std::vector<EnvironmentDelta>& environmentDeltas,
    const fs::path& stateCacheDir) {
    const auto selectedWorker = workerExecutable.empty() ? require_worker_executable(runtimeDirectory) : workerExecutable;
    const auto validated = validate_paths(runtimeDirectory, selectedWorker);
    PosixIsolatedEnvironment isolated = build_isolated_posix_environment(environmentDeltas);
    std::vector<char*> envp;
    envp.reserve(isolated.entries.size() + 1);
    for (const auto& entry : isolated.entries) envp.push_back(const_cast<char*>(entry.c_str()));
    envp.push_back(nullptr);

    auto transport = std::make_shared<PipeTransport>();
    Fd commandRead, responseWrite, eventWrite;
    make_pipe(commandRead, transport->commandWrite);
    make_pipe(transport->responseRead, responseWrite);
    make_pipe(transport->eventRead, eventWrite);
    set_nonblocking(transport->commandWrite.Get());
    set_nonblocking(transport->responseRead.Get());
    set_nonblocking(transport->eventRead.Get());
    commandRead = lift(commandRead);
    responseWrite = lift(responseWrite);
    eventWrite = lift(eventWrite);

    constexpr int kCommandFd = 3, kResponseFd = 4, kEventFd = 5;
    SpawnActions actions;
    if (posix_spawn_file_actions_adddup2(&actions.value, commandRead.Get(), kCommandFd) != 0 ||
        posix_spawn_file_actions_adddup2(&actions.value, responseWrite.Get(), kResponseFd) != 0 ||
        posix_spawn_file_actions_adddup2(&actions.value, eventWrite.Get(), kEventFd) != 0 ||
        posix_spawn_file_actions_addchdir_np(&actions.value, validated.runtime.c_str()) != 0) {
        throw std::runtime_error("posix_spawn file actions failed");
    }
    // Reset signal handling the server installed (SIGPIPE ignore, signal
    // masks) so the Worker starts with a default disposition.
    SpawnAttributes attributes;
    sigset_t defaults, empty;
    sigemptyset(&defaults);
    sigaddset(&defaults, SIGPIPE);
    sigaddset(&defaults, SIGINT);
    sigaddset(&defaults, SIGTERM);
    sigemptyset(&empty);
    posix_spawnattr_setsigdefault(&attributes.value, &defaults);
    posix_spawnattr_setsigmask(&attributes.value, &empty);
    // Own process group: a terminal Ctrl+C reaches the server, which shuts
    // the Worker down through the protocol instead of killing it mid-request.
    posix_spawnattr_setpgroup(&attributes.value, 0);
    posix_spawnattr_setflags(&attributes.value,
        POSIX_SPAWN_SETSIGDEF | POSIX_SPAWN_SETSIGMASK | POSIX_SPAWN_SETPGROUP);

    const std::string worker = validated.worker.string();
    std::vector<std::string> arguments{
        worker, "--ffi-worker-v2",
        "--command-read-handle", std::to_string(kCommandFd),
        "--response-write-handle", std::to_string(kResponseFd),
        "--event-write-handle", std::to_string(kEventFd)};
    if (!stateCacheDir.empty()) {
        arguments.push_back("--state-cache-dir");
        arguments.push_back(stateCacheDir.string());
    }
    std::vector<char*> argv;
    for (auto& argument : arguments) argv.push_back(argument.data());
    argv.push_back(nullptr);

    pid_t pid = -1;
    const int spawned = posix_spawn(&pid, worker.c_str(), &actions.value, &attributes.value, argv.data(), envp.data());
    if (spawned != 0) throw std::runtime_error(errno_text("posix_spawn(AilaWorker)", spawned));
    transport->pid = pid;
    commandRead.Reset();
    responseWrite.Reset();
    eventWrite.Reset();

    expected.buildId = buildId;
    expected.executable = worker;
    expected.runtimeDirectory = expected.currentDirectory = validated.runtime.string();
    expected.path = isolated.path;
    return transport;
}
} // namespace aila::runtime

#endif
