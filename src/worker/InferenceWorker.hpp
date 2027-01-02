#pragma once

#include "inference/Session.hpp"
#include "ipc/IpcProtocol.hpp"
#include "ipc/InferenceProtocol.hpp"

#include <chrono>
#include <functional>
#include <memory>
#include <string>
#include <string_view>

namespace aila::worker {

struct InferenceModelOptions {
    int maxSequenceLength = 4096;
    size_t maxSessions = 4;
    size_t maxSessionCacheBytes = 0;
    std::optional<ipc::v2::AllocationLimits> allocationLimits;
    std::string kvType = "bf16";
};

// The protocol/controller is ordinary C++. Only the real factory adapter
// includes Model.hpp and initializes a SYCL device. Tests supply CPU sessions.
class InferenceModel {
public:
    virtual ~InferenceModel() = default;
    virtual std::shared_ptr<inference::SessionState> CreateSession() = 0;
    virtual int VocabSize() const noexcept = 0;
    virtual int MaxSequenceLength() const noexcept = 0;
    virtual size_t SessionReservationBytes() const noexcept = 0;
    virtual bool VisionEnabled() const noexcept { return false; }
    virtual bool SupportsStateTransfer() const noexcept { return false; }
    virtual std::string StateFingerprint() const { return {}; }
    virtual std::optional<aila::state::StateTruncationMode> StateTruncationMode() const noexcept { return std::nullopt; }
    virtual std::optional<ipc::v2::ModelMemoryInfo> MemoryInfo() const { return {}; }
    virtual std::optional<ipc::v2::EngineTelemetryMetadata> TelemetryInfo() const { return {}; }
};

class InferenceModelFactory {
public:
    virtual ~InferenceModelFactory() = default;
    virtual std::shared_ptr<InferenceModel> LoadQwen3(
        const std::string& directory, InferenceModelOptions options) = 0;
    virtual std::shared_ptr<InferenceModel> LoadQwen3Bf16(
        const std::string& directory, InferenceModelOptions options) = 0;
    virtual std::shared_ptr<InferenceModel> LoadQwen35(
        const std::string& directory, InferenceModelOptions options) = 0;
    virtual std::shared_ptr<InferenceModel> LoadQwen35Bf16(
        const std::string& directory, InferenceModelOptions options) = 0;
    // Qwen4Exp NF4 text execution. Pure: the Worker advertises qwen4exp_nf4 in
    // its global capability set, so a factory that omits this would otherwise
    // fail only at load time behind a default throw.
    virtual std::shared_ptr<InferenceModel> LoadQwen4Exp(
        const std::string& directory, InferenceModelOptions options) = 0;
    virtual std::shared_ptr<InferenceModel> LoadMuseGlimmer(
        const std::string& /*directory*/, InferenceModelOptions /*options*/) {
        throw aila::inference::Error(aila::inference::ErrorCode::UnsupportedModel, "MuseGlimmer backend not supported by this factory");
    }
    virtual std::shared_ptr<InferenceModel> LoadMuseGlimmerNf4(
        const std::string& /*directory*/, InferenceModelOptions /*options*/) {
        throw aila::inference::Error(aila::inference::ErrorCode::UnsupportedModel, "MuseGlimmer NF4/INT4Sym backend not supported by this factory");
    }
    virtual std::shared_ptr<InferenceModel> LoadMistralLarge5(
        const std::string& /*directory*/, InferenceModelOptions /*options*/) {
        throw aila::inference::Error(aila::inference::ErrorCode::UnsupportedModel, "MistralLarge5 backend not supported by this factory");
    }
    virtual std::shared_ptr<InferenceModel> LoadDory2Bf16(
        const std::string& /*directory*/, InferenceModelOptions /*options*/) {
        throw aila::inference::Error(aila::inference::ErrorCode::UnsupportedModel, "Dory2 backend not supported by this factory");
    }
    virtual std::shared_ptr<InferenceModel> LoadDory2Mlx(
        const std::string& /*directory*/, InferenceModelOptions /*options*/) {
        throw aila::inference::Error(aila::inference::ErrorCode::UnsupportedModel, "Dory2 backend not supported by this factory");
    }
    // Called on the lifecycle executor after resource destruction. A recorded
    // asynchronous error must propagate even when a destructor could not throw.
    virtual std::string RuntimeFaultMessage() const { return {}; }
    // Runs on the lifecycle executor. Implementations must never initialize a
    // device for observation or wait for a busy execution lock.
    virtual ipc::v2::RuntimeMemoryInfo QueryRuntimeMemory() const { return {}; }
    // Runs on the lifecycle executor when idle to trim transient device scratch.
    virtual ipc::v2::RuntimeMemoryInfo TrimRuntimeMemory() { return QueryRuntimeMemory(); }
};

std::unique_ptr<InferenceModelFactory> MakeSharedInferenceModelFactory();
// Sets process-wide allowed directory prefix for direct file state export/import confinement.
void SetAllowedStateCacheDir(const std::string& dirUtf8);

struct InferenceWorkerOutput {
    ipc::Frame frame;
    // The dedicated writer calls this exactly once after a successful complete
    // frame write. Its own in-flight slot remains reserved until then.
    std::function<void()> written;
};

struct InferenceWorkerEventOutput {
    ipc::v2::Event event;
    // The dedicated writer calls this exactly once after a successful complete
    // frame write. Its own in-flight slot remains reserved until then.
    std::function<void()> written;
};

// One control/bridge thread, one lifecycle executor and one Scheduler. Pipe
// writers/readers live outside this class; no IO or user callback runs on the
// GPU submission thread. Enqueue never waits for a GPU step or an output reader.
class InferenceWorker final {
public:
    InferenceWorker(std::string epoch, std::unique_ptr<InferenceModelFactory> factory);
    ~InferenceWorker();
    InferenceWorker(const InferenceWorker&) = delete;
    InferenceWorker& operator=(const InferenceWorker&) = delete;

    bool Enqueue(ipc::Frame command, std::string& error);
    bool ReadResponse(InferenceWorkerOutput& output, std::chrono::milliseconds timeout);
    bool ReadEvent(InferenceWorkerOutput& output, std::chrono::milliseconds timeout);
    bool ReadEventDirect(InferenceWorkerEventOutput& output, std::chrono::milliseconds timeout);
    void Log(int level, std::string_view message) noexcept;
    void Telemetry(ipc::v2::EngineTelemetryEvent event) noexcept;
    void TransportFailed(std::string_view message) noexcept;
    bool Closed() const noexcept;
    bool Failed() const noexcept;
    std::string FailureMessage() const;
    ipc::v2::Limits Limits() const;
    void Stop() noexcept;

private:
    struct State;
    std::shared_ptr<State> state;
};

} // namespace aila::worker
