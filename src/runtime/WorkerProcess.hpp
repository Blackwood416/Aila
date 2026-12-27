#pragma once

#include "ipc/IpcProtocol.hpp"
#include "runtime/ChildEnvironment.hpp"

#ifdef _WIN32
#include <windows.h>
#endif

#include <chrono>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace aila::runtime {

#ifdef _WIN32
using WorkerExitCode = DWORD;
#else
using WorkerExitCode = int;
#endif

struct ExpectedHandshake {
    uint32_t protocol = ipc::kProtocolVersion;
    uint32_t abi = ipc::kPublicAbiVersion;
    std::string build_id;
};

#ifdef _WIN32
namespace detail {

bool worker_file_attributes_are_safe(DWORD attributes) noexcept;
bool runtime_component_attributes_are_safe(DWORD attributes) noexcept;

} // namespace detail
#endif

class WorkerProcess {
public:
    enum class StreamEventAction { Continue, Cancel, End };
    using StreamEventCallback = std::function<StreamEventAction(const ipc::Frame&)>;
    using LogHandler = std::function<void(int, std::string_view)>;
    WorkerProcess();
    ~WorkerProcess() noexcept;

    WorkerProcess(const WorkerProcess&) = delete;
    WorkerProcess& operator=(const WorkerProcess&) = delete;
    WorkerProcess(WorkerProcess&&) = delete;
    WorkerProcess& operator=(WorkerProcess&&) = delete;

    // Launches worker_executable with --ffi-worker and decimal handle values for
    // --command-read-handle, --response-write-handle, and --event-write-handle.
    void start(
        const std::filesystem::path& runtime_directory,
        const std::filesystem::path& worker_executable,
        const ExpectedHandshake& expected,
        std::chrono::milliseconds handshake_timeout = std::chrono::seconds(2),
        const std::vector<EnvironmentDelta>& environment_deltas = {});

    ipc::Frame request(
        const ipc::Frame& frame,
        std::chrono::milliseconds timeout = std::chrono::seconds(30));

    ipc::Frame request_stream(
        const ipc::Frame& frame,
        const StreamEventCallback& callback,
        std::chrono::milliseconds timeout = std::chrono::seconds(30),
        std::function<bool()> cancellation_requested = {},
        std::chrono::milliseconds cancellation_grace = std::chrono::seconds(2),
        std::function<void()> request_started = {});

    bool cancel(
        uint64_t request_id,
        std::chrono::milliseconds timeout = std::chrono::seconds(2));

    std::vector<ipc::Frame> take_events();

    // The handler runs on the internal event reader thread and must remain
    // non-blocking. Proxy user callbacks are dispatched separately.
    void set_log_handler(LogHandler handler);

    void shutdown(std::chrono::milliseconds timeout = std::chrono::seconds(2));

    bool healthy() const;
    std::optional<WorkerExitCode> exit_code() const;
    std::string last_error() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace aila::runtime
