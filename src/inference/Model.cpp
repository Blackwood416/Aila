#include "inference/Model.hpp"
#include "inference/RuntimeFault.hpp"
#include "lifecycle/KvQuantPolicy.hpp"
#include "lifecycle/ModelLifecycle.hpp"

#include "base/EnvUtils.hpp"
#include "core/ExecutionPolicy.hpp"
#include "base/Profiling.hpp"
#include "base/SessionStateEnvelope.hpp"
#include <filesystem>
#include <fstream>
#include "core/Context.hpp"
#include "core/Tensor.hpp"
#include "memory/SessionMemory.hpp"
#include "models/BackendCapabilities.hpp"
#include "models/BackendFactory.hpp"
#include "models/IModelBackend.hpp"
#include "ops/GreedyOps.hpp"
#include "ops/Ops.hpp"
#include "utils/ModelSpec.hpp"
#include "utils/SafeTensors.hpp"

#include <aurex/types.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <exception>
#include <limits>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace aila::inference {

using aila::diagnostics::ExecutionFields;
using aila::diagnostics::ExecutionPhase;
using aila::diagnostics::ExecutionScope;
using aila::diagnostics::ExecutionStage;
using aila::diagnostics::ExecutionTrace;

namespace detail {

// Worker-path device queue. Profiling is opt-in and independent of the decode
// stage-event gate: backends can only read command_start/command_end when the
// queue carries sycl::property::queue::enable_profiling, so the enabler lives
// here and the default stays the plain in-order queue.
Context MakeDeviceContext(ExecutionTrace* trace) {
    static const bool s_queue_profiling =
        aila::env::read_flag("AILA_Q4E_DEVICE_QUEUE_PROFILING", false);
    if (!s_queue_profiling) return Context::create_primary_context(trace, false);
    try {
        return Context::create_primary_context(trace, true);
    } catch (const std::exception& error) {
        static bool warned = false;
        if (!warned) {
            warned = true;
            AILA_LOG_WARN("[Q4E QueueProfiling] enable_profiling rejected (%s); "
                          "falling back to the default in-order queue", error.what());
        }
        return Context::create_primary_context(trace, false);
    }
}

struct DeviceState {
    // First member dies last: trace_close follows native queue/stream teardown.
    std::unique_ptr<ExecutionTrace> trace = ExecutionTrace::FromEnvironment();
    // Device spans need the opt-in profiling queue; see MakeDeviceContext.
    Context context{MakeDeviceContext(trace.get())};
    const bool gpu_telemetry_logged = [this]() {
        std::array<uint8_t, 8> cur_luid{};
        if (context.query_device_luid(cur_luid)) {
            AILA_LOG_INFO("[GpuTelemetry] worker_device luid=%s",
                          Context::format_luid_text(cur_luid).c_str());
        }
        const bool scoped =
            !aila::env::read_string("ONEAPI_DEVICE_SELECTOR", "").empty() ||
            !aila::env::read_string("ZE_AFFINITY_MASK", "").empty();
        for (const auto& g : Context::enumerate_gpu_devices(/*discrete_only=*/false)) {
            if (g.has_luid) {
                AILA_LOG_INFO("[GpuTelemetry] l0_device index=%d luid=%s scoped=%d",
                              g.index, Context::format_luid_text(g.luid).c_str(),
                              scoped ? 1 : 0);
            }
        }
        return true;
    }();
    const bool gpu_profile_logged = [this]() {
        const std::string mg_mode = aila::env::read_string("AILA_MULTIGPU_MODE", "");
        if ((mg_mode == "dp" || mg_mode == "pd") &&
            !aila::env::read_flag("AILA_SKIP_PCIE_PROBE", false)) {
            const auto prof = context.device_profile();
            const auto bw = context.measure_host_bandwidth_gbps();
            AILA_LOG_INFO("[GpuTopology] mode=%s GPU[%d] '%s' %s (%s) VRAM=%s H2D=%.2f GB/s D2H=%.2f GB/s",
                          mg_mode.c_str(), prof.l0_index, prof.name.c_str(),
                          aila::multigpu::FormatPciId(prof.vendor_id, prof.device_id).c_str(),
                          aila::multigpu::GpuArchName(prof.arch),
                          aila::multigpu::FormatGiB(prof.vram_bytes).c_str(),
                          bw.first, bw.second);
            aila::multigpu::PcieBandwidthSample s{prof.l0_index, prof.name, bw.first, bw.second};
            for (const auto& w : aila::multigpu::EvaluatePcieAsymmetry({s}, mg_mode)) {
                AILA_LOG_WARN("[GpuTopology] %s", w.c_str());
            }
        }
        return true;
    }();
    mutable std::mutex mutex;
    mutable std::atomic<uint32_t> lifecycleWaiters{0};
    mutable std::mutex lifecycleGateMutex;
    mutable std::condition_variable lifecycleGateCv;
    RuntimeFaultRecord fault;

    // Fair handoff for short session lifecycle operations (CreateSession,
    // Reset, Truncate, Destroy, Vision) against tight Scheduler::Run() decode
    // loops. Without this, Windows SRWLOCK barging lets active decode steps
    // starve arriving sessions for seconds under concurrency.
    struct LifecycleLock {
        const DeviceState& state;
        std::unique_lock<std::mutex> lock;

        explicit LifecycleLock(const DeviceState& s) : state(s) {
            state.lifecycleWaiters.fetch_add(1, std::memory_order_acq_rel);
            lock = std::unique_lock<std::mutex>(state.mutex);
            if (state.lifecycleWaiters.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                std::lock_guard<std::mutex> gate(state.lifecycleGateMutex);
                state.lifecycleGateCv.notify_all();
            }
        }
    };

    struct StepLock {
        std::unique_lock<std::mutex> lock;

        explicit StepLock(const DeviceState& s) {
            if (s.lifecycleWaiters.load(std::memory_order_acquire) != 0) {
                std::unique_lock<std::mutex> gate(s.lifecycleGateMutex);
                s.lifecycleGateCv.wait_for(gate, std::chrono::milliseconds(5), [&] {
                    return s.lifecycleWaiters.load(std::memory_order_acquire) == 0;
                });
            }
            lock = std::unique_lock<std::mutex>(s.mutex);
        }
    };
    size_t loadedModels = 0;

    void CheckUsable() {
        RecordTraceFailureNoThrow();
        fault.CheckUsable();
    }

    void RecordTraceFailureNoThrow() noexcept {
        if (trace && trace->Failed()) fault.Record("Execution trace write/flush failed; device work stopped");
    }

    const char* FaultMessage() const noexcept { return fault.Message(); }

    void RecordFaultNoThrow(const char* message) noexcept {
        const bool first = !fault.Faulted();
        fault.Record(message);
        if (first) {
            try { AILA_LOG_ERROR("[Aila RuntimeFault] %s", fault.Message()); } catch (...) {}
        }
    }

    void DrainNoThrow() noexcept {
        fault.DrainNoThrow([&] { context.synchronize(); });
    }

    ~DeviceState() {
        ExecutionScope stage(trace.get(), ExecutionStage::DeviceShutdown);
        DrainNoThrow();
        stage.Complete();
    }
};

// Shared by all sessions of the model.
struct ExecutionWorkspace {
    Tensor tokenIds;
    Tensor sampledId;
    Tensor greedyPartials;
    Tensor greedyResult;
    size_t tokenCapacity = 0;

    void Ensure(Context& context, size_t count) {
        if (count > tokenCapacity) {
            context.synchronize();
            tokenIds = Tensor::allocate(context, {static_cast<int64_t>(count)},
                                        aila::DType::s32);
            tokenCapacity = count;
        }
        if (!sampledId.valid()) {
            sampledId = Tensor::allocate(context, {static_cast<int64_t>(MaxDecodeBatchSize)},
                                         aila::DType::s32);
        }
    }
};

struct LoadedModelState {
    std::shared_ptr<DeviceState> device;
    ModelOptions options;
    ModelSpec spec;
    int vocabSize = 0;
    size_t sessionReservationBytes = 0;
    size_t sessionHostReservationBytes = 0;
    size_t activeSessions = 0; // Protected by device->mutex.
    bool registeredModel = false;
    bool denseWeights = false;
    uint64_t traceModelId = 0;
    std::unique_ptr<ModelWeights> weights;
    std::unique_ptr<IModelBackend> backend;
    std::unique_ptr<ExecutionWorkspace> workspace;
    std::array<uint8_t, 32> stateFingerprintBytes{};
    std::string stateFingerprintHex;
    std::array<uint8_t, 32> draftFingerprintBytes{};
    bool hasDraftFingerprint = false;

    ~LoadedModelState() {
        if (!device) return;
        std::lock_guard<std::mutex> lock(device->mutex);
        ExecutionScope stage(device->trace.get(), ExecutionStage::ModelDestroy, {traceModelId});
        device->DrainNoThrow();
        workspace.reset();
        if (backend) {
            // Release speculative runtimes (MTP/DFlash2/PP scratch) and vision
            // encoders before backend weights/queues are torn down.
            backend->ReleaseAttachedCapabilities();
        }
        backend.reset();
        weights.reset();
        if (registeredModel) --device->loadedModels;
        if (!device->loadedModels) device->context.release_execution_resources();
        stage.Complete();
        device->RecordTraceFailureNoThrow();
    }
};

// Non-templated polymorphic session coordinator dispatching exclusively through
// segregated capability interfaces on IModelBackend.
class PolymorphicSessionBackend final : public SessionBackend, public IResidencySessionHook {
public:
    explicit PolymorphicSessionBackend(std::shared_ptr<LoadedModelState> loadedModel)
        : model(std::move(loadedModel)),
          traceSessionId(model->device->trace ? model->device->trace->NextObjectId() : 0),
          sessionCap(model->backend ? model->backend->AsSessionCapability() : nullptr),
          batchCap(model->backend ? model->backend->AsBatchDecodeCapability() : nullptr),
          specCap(model->backend ? model->backend->AsSpeculativeCapability() : nullptr),
          residencyCap(model->backend ? model->backend->AsResidencyCapability() : nullptr),
        stateSnapCap(model->backend ? model->backend->AsStateSnapshotCapability() : nullptr),
          visionCap(model->backend ? model->backend->AsVisionCapability() : nullptr),
          ppCap(model->backend ? model->backend->AsPipelineParallelCapability() : nullptr) {}

    ~PolymorphicSessionBackend() override {
        if (!cache) return;
        // Keep the model/runtime alive while every Tensor is freed, including
        // when the caller has already dropped its model and runtime handles.
        DeviceState::LifecycleLock lock(*model->device);
        ExecutionScope stage(model->device->trace.get(), ExecutionStage::SessionDestroy, TraceFields());
        SyncPendingAuxL0NoThrow();
        model->device->DrainNoThrow();
        if (residencyCap) {
            residencyCap->UnregisterSessionHook(this, gpuSuspended);
        }
        const uint64_t sid = cache->SessionInstanceId();
        if (specCap) {
            specCap->OnSessionDestroy(sid, specState.get());
        }
        if (sessionCap) {
            sessionCap->OnSessionDestroy(sid);
        }
        specState.reset();
        cache.reset();
        --model->activeSessions;
        stage.Complete();
        model->device->RecordTraceFailureNoThrow();
    }

    void OnLeaseAcquired() noexcept override {
        leased.store(true, std::memory_order_release);
    }
    void OnLeaseReleased() noexcept override {
        leased.store(false, std::memory_order_release);
    }
    bool IsLeased() const noexcept override {
        return leased.load(std::memory_order_acquire);
    }
    bool IsGpuSuspended() const noexcept override {
        return gpuSuspended;
    }

    void SyncPendingAuxL0() {
        if (specCap) specCap->SyncPendingL0();
    }
    void SyncPendingAuxL0NoThrow() noexcept {
        if (specCap) {
            specCap->SyncPendingL0NoThrow();
            specCap->SyncDraftQueueNoThrow();
        }
    }

    bool SuspendGpuStateLocked() override {
        if (!residencyCap || gpuSuspended || !cache) return false;
        SyncPendingAuxL0();
        if (!residencyCap->SuspendSession(model->device->context, *cache)) {
            return false;
        }
        if (specCap && specState) {
            specCap->SuspendState(model->device->context, *specState);
        }
        gpuSuspended = true;
        return true;
    }

    void EnsureGpuResidentAndEvictIdlePeersLocked() {
        if (!residencyCap || !cache) return;
        residencyCap->EnsureResidentAndEvictIdlePeersLocked(
            model->device->context, this, *cache, gpuSuspended, specCap, specState.get());
    }

    void Initialize() {
        if (!sessionCap) {
            throw Error(ErrorCode::UnsupportedModel, "Loaded backend does not support shared sessions");
        }
        aila::ScopedLogDeferral deferLogs;
        DeviceState::LifecycleLock lock(*model->device);
        model->device->CheckUsable();
        const auto& options = model->options;
        if (model->activeSessions >= options.maxSessions ||
            (options.maxSessionCacheBytes != 0 &&
             model->activeSessions >= options.maxSessionCacheBytes / model->sessionReservationBytes) ||
            (options.maxSessionHostBytes != 0 && model->sessionHostReservationBytes != 0 &&
             model->activeSessions >= options.maxSessionHostBytes / model->sessionHostReservationBytes)) {
            throw Error(ErrorCode::ResourceLimit, "Shared model session memory limit reached");
        }
        std::unique_ptr<IBackendSession> initializedCache;
        ExecutionScope stage(model->device->trace.get(), ExecutionStage::SessionCreate, TraceFields());
        RunDeviceLifecycle<sycl::exception, aurex::AurexException>(model->device->fault, [&] {
            if (residencyCap) {
                residencyCap->SuspendIdlePeersForNewSessionLocked();
            }
            // Check the whole cache before its first allocation, so a rejected
            // session neither partially allocates KV nor raises the peak.
            model->device->context.check_device_allocation(model->sessionReservationBytes);
            initializedCache = sessionCap->CreateBackendSession(
                model->device->context, options.maxRecurrentSnapshots);
            if (specCap) {
                specState = specCap->CreateSessionState(
                    model->device->context, model->options.maxSequenceLength);
            }
        }, [&] { model->device->context.synchronize(); });
        // Count only a fully initialized, drained session.
        cache = std::move(initializedCache);
        ++model->activeSessions;
        if (residencyCap) {
            residencyCap->RegisterSessionHook(this);
        }
        stage.Complete();
        model->device->CheckUsable();
    }

    int ContextLength() const override {
        return cache->CurrentLength();
    }
    int Capacity() const override { return model->options.maxSequenceLength; }
    int VocabSize() const override { return model->vocabSize; }
    size_t CacheBytes() const override {
        return cache->CacheBytes() + (specCap ? specCap->SessionStateBytes(specState.get()) : 0);
    }
    bool SupportsDecodeWindow() const noexcept override {
        return specCap != nullptr && specCap->SupportsDecodeWindow();
    }
    int MaxDecodeWindowWidth() const noexcept override {
        return specCap ? specCap->MaxDecodeWindowWidth() : 1;
    }

    std::optional<DecodeWindowResult> ForwardWindow(int pending, const DecodeWindowSelector& selector,
                                                    int maxWidth = 0,
                                                    const SamplingInput* sampling = nullptr) override {
        if (!specCap || !specCap->SupportsDecodeWindow() || !specState) {
            return std::nullopt;
        }
        auto& device = *model->device;
        DeviceState::StepLock lock(device);
        device.CheckUsable();
        try {
            EnsureGpuResidentAndEvictIdlePeersLocked();
        } catch (const std::exception& error) {
            device.RecordFaultNoThrow(error.what());
            device.DrainNoThrow();
            throw Error(ErrorCode::RuntimeFault, device.FaultMessage());
        } catch (...) {
            device.RecordFaultNoThrow("Unknown session resume failure");
            device.DrainNoThrow();
            throw Error(ErrorCode::RuntimeFault, device.FaultMessage());
        }
        try {
            return specCap->ForwardWindow(
                device.context, *cache, *specState, pending, selector, maxWidth, sampling,
                model->options.maxSequenceLength, !appliedVisionSpans.empty());
        } catch (const Error&) {
            throw;
        } catch (const std::exception& error) {
            device.RecordFaultNoThrow(error.what());
            device.DrainNoThrow();
            throw Error(ErrorCode::RuntimeFault, device.FaultMessage());
        } catch (...) {
            device.RecordFaultNoThrow("Unknown speculative decode execution failure");
            device.DrainNoThrow();
            throw Error(ErrorCode::RuntimeFault, device.FaultMessage());
        }
    }

    const void* DecodeBatchKey() const noexcept override {
        if (!batchCap || !batchCap->SupportsDecodeBatch()) return nullptr;
        if (specCap && specCap->SupportsDecodeWindow()) {
            return SupportsPipelineSpecPingPong() ? model.get() : nullptr;
        }
        return model.get();
    }

    void Reset() override {
        DeviceState::LifecycleLock lock(*model->device);
        model->device->CheckUsable();
        ExecutionScope stage(model->device->trace.get(), ExecutionStage::SessionReset, TraceFields());
        ResetSessionStateUnlocked();
        stage.Complete();
        model->device->CheckUsable();
    }

    bool SupportsStateTransfer() const noexcept override {
        return (stateSnapCap != nullptr && stateSnapCap->SupportsStateSnapshot()) ||
               (residencyCap != nullptr && residencyCap->SupportsStateTransfer());
    }

    StateSnapshotMeta DescribeStateSnapshot() const override {
        StateSnapshotMeta meta;
        meta.stateFingerprint = model->stateFingerprintHex;
        if (stateSnapCap && stateSnapCap->SupportsStateSnapshot()) {
            DeviceState::LifecycleLock lock(*model->device);
            model->device->CheckUsable();
            const auto desc = stateSnapCap->DescribeStateSnapshot(*cache);
            meta.supported = desc.supported;
            meta.supportsVisionMrope = desc.supportsVisionMrope;
            meta.supportsPipelineParallel = desc.supportsPipelineParallel;
            meta.truncationMode = desc.truncationMode;
            meta.checkpointLengths = desc.checkpointLengths;
            size_t est = aila::state::ComputeEnvelopeMetadataBytes(
                8u, static_cast<uint32_t>(desc.checkpointLengths.size()));
            est = aila::memory::checked_memory_sum(est, aila::state::AlignUp64(desc.estimatedPayloadBytes) + 512u);
            if (cache->CurrentLength() > 0 && specCap && specState) {
                const size_t draftEst = specCap->EstimatePdDraftBytes(*cache, *specState);
                if (draftEst > 0) {
                    meta.hasDraftState = true;
                    est = aila::memory::checked_memory_sum(est, aila::state::AlignUp64(draftEst + 64u) + 64u);
                }
            }
            meta.estimatedBytes = est;
            return meta;
        }
        if (residencyCap && residencyCap->SupportsStateTransfer()) {
            DeviceState::LifecycleLock lock(*model->device);
            model->device->CheckUsable();
            meta.supported = true;
            meta.truncationMode = aila::state::StateTruncationMode::Checkpoints;
            size_t total = residencyCap->EstimateStateTransferBytes(*cache);
            if (cache->CurrentLength() > 0 && specCap && specState) {
                const size_t draftEst = specCap->EstimatePdDraftBytes(*cache, *specState);
                meta.hasDraftState = draftEst > 0;
                total = aila::memory::checked_memory_sum(total, draftEst);
            }
            meta.estimatedBytes = total;
        }
        return meta;
    }

    size_t EstimateStateTransferBytes() const override {
        if (!SupportsStateTransfer()) {
            throw Error(ErrorCode::UnsupportedModel, "Model does not support session state transfer");
        }
        return DescribeStateSnapshot().estimatedBytes;
    }

    size_t ExportUnifiedEnvelopeLocked(aila::state::IStateSink& sink, StateSnapshotMeta* outMeta) {
        auto& device = *model->device;
        const auto desc = stateSnapCap->DescribeStateSnapshot(*cache);
        if (!desc.supported) {
            throw Error(ErrorCode::UnsupportedModel, "Session does not support state snapshot export");
        }
        aila::state::StateEnvelopeBuilder::InitParams init;
        init.modelFamilyId = desc.modelFamilyId;
        init.familyCodecVersion = desc.familyCodecVersion;
        init.truncationMode = desc.truncationMode;
        init.kvDtype = desc.kvDtype;
        init.flags = desc.supportsPipelineParallel
            ? aila::state::EnvelopeFlags::kPipelineLogicalLayers
            : aila::state::EnvelopeFlags::kNone;
        init.contextLength = static_cast<uint32_t>(std::max(0, cache->CurrentLength()));
        init.numLayers = desc.numLayers;
        init.reservedSectionSlots = 8;
        init.baseFingerprint = model->stateFingerprintBytes;
        init.checkpointLengths = desc.checkpointLengths;

        aila::state::StateEnvelopeBuilder builder(sink, init);
        stateSnapCap->ExportModelSections(device.context, *cache, builder);

        bool wroteDraft = false;
        const int curLen = cache->CurrentLength();
        if (curLen > 0 && specCap && specState) {
            const size_t draftCap = specCap->EstimatePdDraftBytes(*cache, *specState);
            if (draftCap > 0) {
                std::vector<uint8_t> draftBuf(draftCap);
                uint32_t draftFlag = 0;
                const size_t draftWritten = specCap->ExportPdDraftState(
                    device.context, *cache, *specState, draftBuf.data(), draftBuf.size(), &draftFlag);
                if (draftWritten > 0) {
                    builder.AddFlags(aila::state::EnvelopeFlags::kHasDraft);
                    builder.BeginSection(aila::state::StateSectionKind::SpeculativeDraft,
                                         /*subId=*/draftFlag,
                                         /*flags=*/model->hasDraftFingerprint ? 1u : 0u);
                    builder.WriteSectionBytes(model->draftFingerprintBytes.data(), 32);
                    builder.WriteSectionBytes(draftBuf.data(), draftWritten);
                    builder.EndSection();
                    wroteDraft = true;
                }
            }
        }
        const size_t totalBytes = builder.Finalize();
        if (outMeta) {
            outMeta->supported = true;
            outMeta->supportsVisionMrope = desc.supportsVisionMrope;
            outMeta->supportsPipelineParallel = desc.supportsPipelineParallel;
            outMeta->hasDraftState = wroteDraft;
            outMeta->truncationMode = desc.truncationMode;
            outMeta->estimatedBytes = totalBytes;
            outMeta->stateFingerprint = model->stateFingerprintHex;
            outMeta->checkpointLengths = builder.Checkpoints();
        }
        return totalBytes;
    }

    void ImportUnifiedEnvelopeLocked(const aila::state::IStateSource& source) {
        auto& device = *model->device;
        aila::state::StateEnvelopeReader reader(source, /*verifyPayloadChecksum=*/true);
        const auto& hdr = reader.Header();
        const bool hdrHasFp = std::any_of(std::begin(hdr.baseFingerprint), std::end(hdr.baseFingerprint),
                                          [](uint8_t b) { return b != 0; });
        const bool modelHasFp = !model->stateFingerprintHex.empty();
        if (modelHasFp &&
            (!hdrHasFp || std::memcmp(hdr.baseFingerprint, model->stateFingerprintBytes.data(), 32) != 0)) {
            throw std::invalid_argument("Session state fingerprint mismatch");
        }
        const int importedLen = stateSnapCap->ImportModelSections(device.context, *cache, reader);
        if (specCap && specState) {
            bool draftRestored = false;
            for (const auto& sec : reader.Summary().sections) {
                if (sec.kind == static_cast<uint16_t>(aila::state::StateSectionKind::SpeculativeDraft) &&
                    sec.storedBytes > 32) {
                    auto draftPayload = reader.ReadSectionCopy(sec);
                    const bool fpRequired = (sec.flags & 1u) != 0 && model->hasDraftFingerprint;
                    const bool fpMatches = !fpRequired ||
                        std::memcmp(draftPayload.data(), model->draftFingerprintBytes.data(), 32) == 0;
                    if (fpMatches) {
                        specCap->ImportPdDraftState(
                            device.context, *specState,
                            draftPayload.data() + 32, draftPayload.size() - 32,
                            sec.subId, importedLen);
                        draftRestored = true;
                    }
                    break;
                }
            }
            if (!draftRestored) {
                specCap->ImportPdDraftState(device.context, *specState, nullptr, 0, 0, importedLen);
            }
        }
    }

    size_t ExportState(void* dst, size_t capacity) override {
        return ExportStateWithMeta(dst, capacity, nullptr);
    }

    size_t ExportStateWithMeta(void* dst, size_t capacity, StateSnapshotMeta* outMeta) override {
        if (!SupportsStateTransfer()) {
            throw Error(ErrorCode::UnsupportedModel, "Model does not support session state transfer");
        }
        auto& device = *model->device;
        DeviceState::LifecycleLock lock(device);
        device.CheckUsable();
        SyncPendingAuxL0();
        try {
            EnsureGpuResidentAndEvictIdlePeersLocked();
            size_t written = 0;
            if (stateSnapCap && stateSnapCap->SupportsStateSnapshot()) {
                aila::state::MemoryStateSink sink(dst, capacity);
                written = ExportUnifiedEnvelopeLocked(sink, outMeta);
            } else {
                written = residencyCap->ExportSessionState(device.context, *cache, dst, capacity);
                const int curLen = cache->CurrentLength();
                bool hasDraft = false;
                if (curLen > 0 && dst && written < capacity && specCap && specState) {
                    uint8_t* tailDst = static_cast<uint8_t*>(dst) + written;
                    const size_t tailCap = capacity - written;
                    uint32_t draftFlag = 0;
                    const size_t draftWritten = specCap->ExportPdDraftState(
                        device.context, *cache, *specState, tailDst, tailCap, &draftFlag);
                    if (draftWritten > 0) {
                        written += draftWritten;
                        residencyCap->PatchExportedStateHeader(dst, written, draftFlag, draftWritten);
                        hasDraft = true;
                    }
                }
                if (outMeta) {
                    outMeta->supported = true;
                    outMeta->hasDraftState = hasDraft;
                    outMeta->truncationMode = aila::state::StateTruncationMode::Checkpoints;
                    outMeta->estimatedBytes = written;
                    outMeta->stateFingerprint = model->stateFingerprintHex;
                }
            }
            device.context.synchronize();
            device.CheckUsable();
            return written;
        } catch (const Error&) {
            throw;
        } catch (const std::invalid_argument& e) {
            throw Error(ErrorCode::InvalidArgument, e.what());
        } catch (const std::exception& e) {
            device.RecordFaultNoThrow(e.what());
            device.DrainNoThrow();
            throw Error(ErrorCode::RuntimeFault, device.FaultMessage());
        } catch (...) {
            device.RecordFaultNoThrow("Unknown session state export failure");
            device.DrainNoThrow();
            throw Error(ErrorCode::RuntimeFault, device.FaultMessage());
        }
    }

    size_t ExportStateToFile(const std::string& filePath, StateSnapshotMeta* outMeta = nullptr) override {
        if (!SupportsStateTransfer()) {
            throw Error(ErrorCode::UnsupportedModel, "Model does not support session state transfer");
        }
        auto& device = *model->device;
        DeviceState::LifecycleLock lock(device);
        device.CheckUsable();
        SyncPendingAuxL0();
        try {
            EnsureGpuResidentAndEvictIdlePeersLocked();
            const auto path = std::filesystem::u8path(filePath);
            size_t written = 0;
            if (stateSnapCap && stateSnapCap->SupportsStateSnapshot()) {
                aila::state::FileStateSink sink(path);
                written = ExportUnifiedEnvelopeLocked(sink, outMeta);
            } else {
                const size_t est = residencyCap->EstimateStateTransferBytes(*cache) +
                    ((cache->CurrentLength() > 0 && specCap && specState)
                        ? specCap->EstimatePdDraftBytes(*cache, *specState) : 0);
                std::vector<uint8_t> tmp(est);
                written = residencyCap->ExportSessionState(device.context, *cache, tmp.data(), tmp.size());
                if (cache->CurrentLength() > 0 && written < tmp.size() && specCap && specState) {
                    uint32_t draftFlag = 0;
                    const size_t draftWritten = specCap->ExportPdDraftState(
                        device.context, *cache, *specState, tmp.data() + written, tmp.size() - written, &draftFlag);
                    if (draftWritten > 0) {
                        written += draftWritten;
                        residencyCap->PatchExportedStateHeader(tmp.data(), written, draftFlag, draftWritten);
                    }
                }
                aila::state::FileStateSink sink(path);
                sink.Write(tmp.data(), written);
                sink.Flush();
                if (outMeta) {
                    outMeta->supported = true;
                    outMeta->truncationMode = aila::state::StateTruncationMode::Checkpoints;
                    outMeta->estimatedBytes = written;
                    outMeta->stateFingerprint = model->stateFingerprintHex;
                }
            }
            device.context.synchronize();
            device.CheckUsable();
            return written;
        } catch (const Error&) {
            throw;
        } catch (const std::invalid_argument& e) {
            throw Error(ErrorCode::InvalidArgument, e.what());
        } catch (const std::exception& e) {
            device.RecordFaultNoThrow(e.what());
            device.DrainNoThrow();
            throw Error(ErrorCode::RuntimeFault, device.FaultMessage());
        } catch (...) {
            device.RecordFaultNoThrow("Unknown session file state export failure");
            device.DrainNoThrow();
            throw Error(ErrorCode::RuntimeFault, device.FaultMessage());
        }
    }

    void ImportState(const void* src, size_t size) override {
        if (!SupportsStateTransfer()) {
            throw Error(ErrorCode::UnsupportedModel, "Model does not support session state transfer");
        }
        auto& device = *model->device;
        DeviceState::LifecycleLock lock(device);
        device.CheckUsable();
        ClearPendingVision();
        appliedVisionSpans.clear();
        SyncPendingAuxL0();
        try {
            EnsureGpuResidentAndEvictIdlePeersLocked();
            if (stateSnapCap && stateSnapCap->SupportsStateSnapshot() &&
                aila::state::StateEnvelopeReader::IsEnvelopeBuffer(src, size)) {
                aila::state::MemoryStateSource source(src, size);
                ImportUnifiedEnvelopeLocked(source);
            } else if (residencyCap && residencyCap->SupportsStateTransfer()) {
                size_t baseConsumed = 0;
                uint32_t hdrFlags = 0;
                uint64_t hdrDraftBytes = 0;
                residencyCap->ImportSessionState(
                    device.context, *cache, src, size, &baseConsumed, &hdrFlags, &hdrDraftBytes);
                const int importedLen = cache->CurrentLength();
                const uint8_t* tailSrc = (src && baseConsumed < size)
                    ? (static_cast<const uint8_t*>(src) + baseConsumed)
                    : nullptr;
                size_t tailAvail = (baseConsumed < size) ? (size - baseConsumed) : 0;
                if (hdrDraftBytes > 0 && hdrDraftBytes <= tailAvail) {
                    tailAvail = static_cast<size_t>(hdrDraftBytes);
                }
                if (specCap && specState) {
                    specCap->ImportPdDraftState(
                        device.context, *specState, tailSrc, tailAvail, hdrFlags, importedLen);
                }
            } else {
                throw std::invalid_argument("Unsupported session state payload format");
            }
            device.context.synchronize();
            device.CheckUsable();
        } catch (const Error&) {
            throw;
        } catch (const std::invalid_argument& e) {
            throw Error(ErrorCode::InvalidArgument, e.what());
        } catch (const std::exception& e) {
            device.RecordFaultNoThrow(e.what());
            device.DrainNoThrow();
            throw Error(ErrorCode::RuntimeFault, device.FaultMessage());
        } catch (...) {
            device.RecordFaultNoThrow("Unknown session state import failure");
            device.DrainNoThrow();
            throw Error(ErrorCode::RuntimeFault, device.FaultMessage());
        }
    }

    void ImportStateFromFile(const std::string& filePath) override {
        if (!SupportsStateTransfer()) {
            throw Error(ErrorCode::UnsupportedModel, "Model does not support session state transfer");
        }
        auto& device = *model->device;
        DeviceState::LifecycleLock lock(device);
        device.CheckUsable();
        ClearPendingVision();
        appliedVisionSpans.clear();
        SyncPendingAuxL0();
        try {
            EnsureGpuResidentAndEvictIdlePeersLocked();
            const auto path = std::filesystem::u8path(filePath);
            if (stateSnapCap && stateSnapCap->SupportsStateSnapshot()) {
                aila::state::FileStateSource source(path);
                ImportUnifiedEnvelopeLocked(source);
            } else if (residencyCap && residencyCap->SupportsStateTransfer()) {
                aila::state::FileStateSource source(path);
                std::vector<uint8_t> buf(source.Size());
                if (!buf.empty()) source.ReadAt(0, buf.data(), buf.size());
                size_t baseConsumed = 0;
                uint32_t hdrFlags = 0;
                uint64_t hdrDraftBytes = 0;
                residencyCap->ImportSessionState(
                    device.context, *cache, buf.data(), buf.size(), &baseConsumed, &hdrFlags, &hdrDraftBytes);
                const int importedLen = cache->CurrentLength();
                const uint8_t* tailSrc = baseConsumed < buf.size() ? (buf.data() + baseConsumed) : nullptr;
                size_t tailAvail = baseConsumed < buf.size() ? (buf.size() - baseConsumed) : 0;
                if (hdrDraftBytes > 0 && hdrDraftBytes <= tailAvail) tailAvail = static_cast<size_t>(hdrDraftBytes);
                if (specCap && specState) {
                    specCap->ImportPdDraftState(
                        device.context, *specState, tailSrc, tailAvail, hdrFlags, importedLen);
                }
            } else {
                throw std::invalid_argument("Unsupported session file import backend");
            }
            device.context.synchronize();
            device.CheckUsable();
        } catch (const Error&) {
            throw;
        } catch (const std::invalid_argument& e) {
            throw Error(ErrorCode::InvalidArgument, e.what());
        } catch (const std::exception& e) {
            device.RecordFaultNoThrow(e.what());
            device.DrainNoThrow();
            throw Error(ErrorCode::RuntimeFault, device.FaultMessage());
        } catch (...) {
            device.RecordFaultNoThrow("Unknown session file state import failure");
            device.DrainNoThrow();
            throw Error(ErrorCode::RuntimeFault, device.FaultMessage());
        }
    }

    template <typename EncodeOneFn>
    VisionEncodeResult EncodeVisionImpl(size_t imageCount, EncodeOneFn&& encodeOne) {
        if (!visionCap) {
            throw Error(ErrorCode::UnsupportedModel, "Model does not support vision inputs");
        }
        auto& device = *model->device;
        DeviceState::LifecycleLock lock(device);
        device.CheckUsable();
        auto* encoder = visionCap->VisionEncoder();
        const int imageTokenId = visionCap->VisionImageTokenId();
        if (!visionCap->VisionEnabled() || !encoder || !encoder->ready() || imageTokenId < 0) {
            throw Error(ErrorCode::UnsupportedModel, "Loaded model does not have an active vision encoder");
        }
        const int hiddenSize = encoder->out_hidden_size();
        if (hiddenSize <= 0) {
            throw Error(ErrorCode::RuntimeFault, "Vision encoder reported invalid output hidden size");
        }
        std::vector<VisionSegmentMeta> segments;
        segments.reserve(imageCount);
        std::vector<sycl::ext::oneapi::bfloat16> flatEmbeddings;
        try {
            for (size_t i = 0; i < imageCount; ++i) {
                aila::vision::VisionEncodeResult encoded;
                std::string err;
                if (!encodeOne(encoder, i, encoded, &err)) {
                    throw Error(ErrorCode::InvalidArgument,
                                err.empty() ? "Failed to encode vision image" : err);
                }
                if (encoded.token_count <= 0 ||
                    encoded.embeddings.size() !=
                        static_cast<size_t>(encoded.token_count) * static_cast<size_t>(hiddenSize)) {
                    throw Error(ErrorCode::RuntimeFault,
                                "Vision encoder returned mismatched token/embedding dimensions");
                }
                segments.push_back({
                    encoded.token_count,
                    std::max(1, encoded.llm_grid_t),
                    std::max(1, encoded.llm_grid_h),
                    std::max(1, encoded.llm_grid_w),
                });
                flatEmbeddings.insert(flatEmbeddings.end(),
                                      encoded.embeddings.begin(),
                                      encoded.embeddings.end());
            }
            device.context.synchronize();
        } catch (const Error&) {
            throw;
        } catch (const aila::memory::AllocationLimitExceeded& error) {
            device.DrainNoThrow();
            device.CheckUsable();
            throw Error(ErrorCode::ResourceLimit, error.what());
        } catch (const sycl::exception& error) {
            device.RecordFaultNoThrow(error.what());
            device.DrainNoThrow();
            throw Error(ErrorCode::RuntimeFault, device.FaultMessage());
        } catch (const aurex::AurexException& error) {
            device.RecordFaultNoThrow(error.what());
            device.DrainNoThrow();
            throw Error(ErrorCode::RuntimeFault, device.FaultMessage());
        } catch (const std::exception& error) {
            throw Error(ErrorCode::InvalidArgument, error.what());
        }
        pendingVisionSegments = segments;
        pendingVisionEmbeddings = std::move(flatEmbeddings);
        pendingVisionHiddenSize = hiddenSize;
        device.CheckUsable();
        return {imageTokenId, std::move(segments)};
    }

    VisionEncodeResult EncodeVisionImages(const std::vector<std::string>& imagePaths) override {
        return EncodeVisionImpl(imagePaths.size(),
            [&](aila::vision::IVisionEncoder* encoder, size_t idx,
                aila::vision::VisionEncodeResult& encoded, std::string* err) {
                return encoder->encode_image(imagePaths[idx], encoded, err);
            });
    }

    VisionEncodeResult EncodeVisionImageBytes(const std::vector<std::vector<uint8_t>>& imageBytes) override {
        return EncodeVisionImpl(imageBytes.size(),
            [&](aila::vision::IVisionEncoder* encoder, size_t idx,
                aila::vision::VisionEncodeResult& encoded, std::string* err) {
                ContentPart part;
                part.type = ContentType::Image;
                part.binary_data = imageBytes[idx];
                return encoder->encode_image(part, encoded, err);
            });
    }

    void ApplyVisionPrompt(const std::vector<int>& promptIds) override {
        if (!visionCap) {
            throw Error(ErrorCode::UnsupportedModel, "Model does not support vision inputs");
        }
        auto& device = *model->device;
        DeviceState::LifecycleLock lock(device);
        device.CheckUsable();
        const int imagePadId = visionCap->VisionImageTokenId();
        if (!visionCap->VisionEnabled() || imagePadId < 0) {
            throw Error(ErrorCode::UnsupportedModel, "Loaded model does not have an active vision encoder");
        }
        const int curLen = cache->CurrentLength();
        if (curLen < 0 || static_cast<size_t>(curLen) > promptIds.size()) {
            throw Error(ErrorCode::InvalidArgument,
                        "Cached session length exceeds multimodal prompt length");
        }
        if (pendingVisionSegments.empty() || pendingVisionEmbeddings.empty() || pendingVisionHiddenSize <= 0) {
            throw Error(ErrorCode::InvalidArgument, "No encoded vision images pending for this session");
        }
        size_t totalVisionTokens = 0;
        for (const auto& seg : pendingVisionSegments) {
            totalVisionTokens += static_cast<size_t>(seg.tokenCount);
        }
        std::vector<int> imagePositions;
        imagePositions.reserve(totalVisionTokens);
        for (size_t i = 0; i < promptIds.size(); ++i) {
            if (promptIds[i] == imagePadId) {
                imagePositions.push_back(static_cast<int>(i));
            }
        }
        if (imagePositions.size() != totalVisionTokens) {
            throw Error(ErrorCode::InvalidArgument,
                        "Mismatch between rendered image tokens and encoded vision tokens");
        }

        std::vector<int> posT(promptIds.size(), 0);
        std::vector<int> posH(promptIds.size(), 0);
        std::vector<int> posW(promptIds.size(), 0);
        std::vector<AppliedVisionSpan> newSpans;
        newSpans.reserve(pendingVisionSegments.size());
        size_t nextSegment = 0;
        int currentPos = 0;
        for (size_t i = 0; i < promptIds.size();) {
            if (promptIds[i] != imagePadId) {
                size_t j = i + 1;
                while (j < promptIds.size() && promptIds[j] != imagePadId) ++j;
                for (size_t k = i; k < j; ++k) {
                    const int textPos = currentPos + static_cast<int>(k - i);
                    posT[k] = textPos;
                    posH[k] = textPos;
                    posW[k] = textPos;
                }
                currentPos += static_cast<int>(j - i);
                i = j;
                continue;
            }
            size_t j = i + 1;
            while (j < promptIds.size() && promptIds[j] == imagePadId) ++j;
            if (nextSegment >= pendingVisionSegments.size()) {
                throw Error(ErrorCode::InvalidArgument,
                            "Missing multimodal segment metadata for image tokens");
            }
            const auto& seg = pendingVisionSegments[nextSegment++];
            const int seqLen = static_cast<int>(j - i);
            const int gridT = std::max(1, seg.gridT);
            const int gridH = std::max(1, seg.gridH);
            const int gridW = std::max(1, seg.gridW);
            if (seqLen != seg.tokenCount || gridT * gridH * gridW != seqLen) {
                throw Error(ErrorCode::InvalidArgument,
                            "Vision grid metadata does not match rendered image token count");
            }
            newSpans.push_back(AppliedVisionSpan{
                static_cast<int>(i), seqLen, gridT, gridH, gridW
            });
            size_t outIdx = i;
            for (int t = 0; t < gridT; ++t) {
                for (int h = 0; h < gridH; ++h) {
                    for (int w = 0; w < gridW; ++w) {
                        posT[outIdx] = currentPos + t;
                        posH[outIdx] = currentPos + h;
                        posW[outIdx] = currentPos + w;
                        ++outIdx;
                    }
                }
            }
            currentPos += std::max({gridT, gridH, gridW});
            i = j;
        }
        if (nextSegment != pendingVisionSegments.size()) {
            throw Error(ErrorCode::InvalidArgument,
                        "Not all encoded vision segments were placed in the prompt");
        }
        if (curLen > 0) {
            std::vector<AppliedVisionSpan> prefixSpans;
            for (const auto& span : newSpans) {
                if (span.startPos < curLen) {
                    if (span.startPos + span.tokenCount > curLen) {
                        throw Error(ErrorCode::InvalidArgument,
                                    "Cached session boundary falls inside a vision image span");
                    }
                    prefixSpans.push_back(span);
                }
            }
            bool matches = (prefixSpans.size() == appliedVisionSpans.size());
            for (size_t s = 0; matches && s < prefixSpans.size(); ++s) {
                const auto& a = prefixSpans[s];
                const auto& b = appliedVisionSpans[s];
                matches = (a.startPos == b.startPos && a.tokenCount == b.tokenCount &&
                           a.gridT == b.gridT && a.gridH == b.gridH && a.gridW == b.gridW);
            }
            if (!matches) {
                throw Error(ErrorCode::InvalidArgument,
                            "Cached session prefix does not match vision prompt layout");
            }
        }
        int maxPos = 0;
        for (size_t i = 0; i < promptIds.size(); ++i) {
            maxPos = std::max(maxPos, std::max({posT[i], posH[i], posW[i]}));
        }
        const int textPosDelta = maxPos + 1 - static_cast<int>(promptIds.size());
        try {
            EnsureGpuResidentAndEvictIdlePeersLocked();
            visionCap->SetSessionEmbeddingOverrides(
                *cache, imagePositions, pendingVisionEmbeddings, pendingVisionHiddenSize);
            visionCap->SetSessionMropePositions(
                device.context, *cache, posT, posH, posW, textPosDelta);
            appliedVisionSpans = std::move(newSpans);
            if (specCap && specState) {
                // Muse Glimmer uses 1D sequential positions (no MRoPE) and DFlash-2
                // captures the post-override target hidden states during vision prefill.
                const bool isMuse1D = (model->spec.family == ModelFamily::MuseGlimmer);
                if (!isMuse1D || curLen == 0) {
                    specCap->OnVisionApplied(*cache, *specState, curLen);
                }
            }
        } catch (const aila::memory::AllocationLimitExceeded& error) {
            RecoverVisionAllocationLimit(
                error,
                curLen > 0 && !appliedVisionSpans.empty(),
                [&]() noexcept { device.DrainNoThrow(); },
                [&] { device.CheckUsable(); },
                [&] {
                    ExecutionScope reset(device.trace.get(), ExecutionStage::SessionReset, TraceFields());
                    ResetSessionStateUnlocked();
                    reset.Complete();
                },
                [&] {
                    ClearPendingVision();
                    appliedVisionSpans.clear();
                    MutateCache([&] {
                        visionCap->ClearSessionEmbeddingOverrides(*cache);
                        visionCap->ClearSessionMropePositions(*cache);
                    });
                });
        } catch (const std::exception& error) {
            device.RecordFaultNoThrow(error.what());
            device.DrainNoThrow();
            throw Error(ErrorCode::RuntimeFault, device.FaultMessage());
        } catch (...) {
            device.RecordFaultNoThrow("Unknown vision prompt application failure");
            device.DrainNoThrow();
            throw Error(ErrorCode::RuntimeFault, device.FaultMessage());
        }
        ClearPendingVision();
        device.CheckUsable();
    }

    int Truncate(int length) override {
        DeviceState::LifecycleLock lock(*model->device);
        model->device->CheckUsable();
        auto fields = TraceFields();
        fields.targetPosition = length;
        ExecutionScope stage(model->device->trace.get(), ExecutionStage::SessionTruncate, fields);
        int restored = 0;
        SyncPendingAuxL0();
        MutateCache([&] {
            if (length > 0) EnsureGpuResidentAndEvictIdlePeersLocked();
            restored = sessionCap->TruncateSession(*cache, length);
            if (visionCap) {
                // Never leave a restored checkpoint stranded in the middle of an image span.
                while (restored > 0) {
                    bool adjusted = false;
                    for (const auto& span : appliedVisionSpans) {
                        if (restored > span.startPos && restored < span.startPos + span.tokenCount) {
                            const int nextRestored = sessionCap->TruncateSession(*cache, span.startPos);
                            if (nextRestored >= restored) {
                                restored = sessionCap->TruncateSession(*cache, 0);
                            } else {
                                restored = nextRestored;
                            }
                            adjusted = true;
                            break;
                        }
                    }
                    if (!adjusted) break;
                }
                const size_t beforeCount = appliedVisionSpans.size();
                appliedVisionSpans.erase(
                    std::remove_if(appliedVisionSpans.begin(), appliedVisionSpans.end(),
                                   [restored](const AppliedVisionSpan& span) {
                                       return span.startPos >= restored;
                                   }),
                    appliedVisionSpans.end());
                const bool removedAny = (appliedVisionSpans.size() != beforeCount);
                if (restored == 0 || appliedVisionSpans.empty()) {
                    if (removedAny || restored == 0) {
                        visionCap->ClearSessionEmbeddingOverrides(*cache);
                        visionCap->ClearSessionMropePositions(*cache);
                    }
                } else if (removedAny) {
                    int newDelta = 0;
                    for (const auto& span : appliedVisionSpans) {
                        newDelta += std::max({span.gridT, span.gridH, span.gridW}) - span.tokenCount;
                    }
                    visionCap->TrimSessionVisionStateToLength(*cache, restored, newDelta);
                }
            }
        });
        if (specCap && specState) {
            specCap->OnSessionTruncate(model->device->context, *specState, restored);
        }
        stage.Complete();
        model->device->CheckUsable();
        return restored;
    }

    ExecutionResult Forward(const std::vector<int>& tokenIds,
                            const SamplingInput* sampling,
                            bool captureLogits) override {
        return ForwardImpl(tokenIds, sampling, captureLogits, -1);
    }

    ExecutionResult ForwardPrefill(const std::vector<int>& tokenIds,
                                   const SamplingInput* sampling,
                                   bool captureLogits,
                                   int prefillRemaining,
                                   const int* nextTokens, int nextCount) override {
        // Capture a snapshot at (promptEnd - 1) on the final prefill slice so
        // repeating the exact same prompt hits the cached prefix instead of
        // resetting to 0 or an earlier step.
        if (sessionCap->SupportsRecurrentPrefillSplit() &&
            prefillRemaining == 0 && tokenIds.size() >= 2 &&
            model->options.maxRecurrentSnapshots != 0 &&
            !(sampling && sampling->legacyPrefillLogits)) {
            const std::vector<int> prefix(tokenIds.begin(), tokenIds.end() - 1);
            const int lastToken = tokenIds.back();
            (void)ForwardImpl(prefix, nullptr, false, 1, &lastToken, 1,
                              /*allowSnapshot=*/true, /*forceSnapshot=*/true);
            const bool allowFinalSnapshot = cache->MaxSnapshots() >= 2;
            return ForwardImpl(std::vector<int>{lastToken}, sampling, captureLogits,
                               0, nullptr, 0, allowFinalSnapshot, /*forceSnapshot=*/false);
        }
        return ForwardImpl(tokenIds, sampling, captureLogits, prefillRemaining, nextTokens, nextCount,
                           /*allowSnapshot=*/true, /*forceSnapshot=*/false);
    }

    bool SupportsPipelinePingPong() const noexcept override {
        static const bool s_pingpong = aila::env::read_flag("AILA_PP_PINGPONG", true);
        if (!s_pingpong) return false;
        if (ppCap != nullptr && ppCap->SupportsPipelinePingPong()) return true;
        return specCap != nullptr && specCap->SupportsPipelinePingPong();
    }

    bool SupportsPipelineSpecPingPong() const noexcept override {
        static const bool s_spec_pp = aila::env::read_flag("AILA_PP_SPEC_PINGPONG", true);
        return s_spec_pp && specCap != nullptr && specCap->SupportsPipelineSpecPingPong();
    }

    bool SupportsPipelineSpecBatchVerify() const noexcept override {
        static const bool s_vb = aila::env::read_flag("AILA_MUSE_VERIFY_BATCH", false);
        return s_vb && specCap != nullptr && specCap->SupportsPipelineSpecBatchVerify();
    }

    bool IsSpecWindowValid() const noexcept override {
        return specCap != nullptr &&
               specCap->IsSpecWindowValid(*cache, specState.get(), model->options.maxSequenceLength);
    }

    std::shared_ptr<void> BeginPipelineSpecPingPong(
        const std::vector<SessionBackend*>& members) override {
        if (!specCap || !specCap->SupportsPipelineSpecPingPong()) {
            throw Error(ErrorCode::UnsupportedModel, "Model does not support PP spec ping-pong");
        }
        auto& device = *model->device;
        DeviceState::StepLock lock(device);
        device.CheckUsable();
        try {
            SyncPendingAuxL0();
            std::vector<IBackendSession*> sessions;
            sessions.reserve(members.size());
            for (auto* b : members) {
                auto* member = static_cast<PolymorphicSessionBackend*>(b);
                if (!member || member->model.get() != model.get()) {
                    throw Error(ErrorCode::InvalidArgument, "PP spec ping-pong member belongs to another model");
                }
                member->EnsureGpuResidentAndEvictIdlePeersLocked();
                sessions.push_back(member->cache.get());
            }
            return specCap->BeginPipelineSpecPingPong(sessions);
        } catch (const Error&) {
            throw;
        } catch (const std::exception& error) {
            device.RecordFaultNoThrow(error.what());
            device.DrainNoThrow();
            throw Error(ErrorCode::RuntimeFault, device.FaultMessage());
        } catch (...) {
            device.RecordFaultNoThrow("Unknown PP spec ping-pong init failure");
            device.DrainNoThrow();
            throw Error(ErrorCode::RuntimeFault, device.FaultMessage());
        }
    }

    std::optional<DecodeWindowResult> ExecutePipelineSpecPingPongBeat(
        void* poolHandle,
        const BackendSpecPingPongInput* stage0In, uint32_t stage0Slot,
        const BackendSpecPingPongInput* tailIn, uint32_t tailSlot,
        const std::vector<BackendSpecPingPongInput>& preludeDrafts) override {
        if (!specCap || !specCap->SupportsPipelineSpecPingPong()) {
            throw Error(ErrorCode::UnsupportedModel, "Model does not support PP spec ping-pong");
        }
        auto convertInput = [&](const BackendSpecPingPongInput* in,
                                SpecPingPongRowInput& out) -> const SpecPingPongRowInput* {
            if (!in || !in->backend) return nullptr;
            auto* m = static_cast<PolymorphicSessionBackend*>(in->backend);
            if (!m || m->model.get() != model.get()) {
                throw Error(ErrorCode::InvalidArgument, "PP spec ping-pong session belongs to another model");
            }
            out.session = m->cache.get();
            out.specState = m->specState.get();
            out.pendingToken = in->pendingToken;
            out.maxEmitTokens = in->maxEmitTokens;
            out.acceptToken = in->acceptToken;
            out.sampling = in->sampling;
            out.draftNextIfContinuing = in->draftNextIfContinuing;
            out.nextMaxEmitTokens = in->nextMaxEmitTokens;
            out.nextSampling = in->nextSampling;
            return &out;
        };

        SpecPingPongRowInput s0Row{}, tailRow{};
        const SpecPingPongRowInput* s0Ptr = convertInput(stage0In, s0Row);
        const SpecPingPongRowInput* tailPtr = convertInput(tailIn, tailRow);
        std::vector<SpecPingPongRowInput> preludeRows;
        preludeRows.reserve(preludeDrafts.size());
        for (const auto& pd : preludeDrafts) {
            SpecPingPongRowInput row{};
            if (convertInput(&pd, row) != nullptr) {
                preludeRows.push_back(std::move(row));
            }
        }

        aila::ScopedLogDeferral deferLogs;
        auto& device = *model->device;
        DeviceState::StepLock lock(device);
        device.CheckUsable();
        try {
            return specCap->ExecutePipelineSpecPingPongBeat(
                device.context, poolHandle, s0Ptr, stage0Slot, tailPtr, tailSlot,
                preludeRows, model->options.maxSequenceLength, VocabSize());
        } catch (const Error&) {
            throw;
        } catch (const std::invalid_argument& error) {
            throw Error(ErrorCode::InvalidArgument, error.what());
        } catch (const std::exception& error) {
            device.RecordFaultNoThrow(error.what());
            device.DrainNoThrow();
            throw Error(ErrorCode::RuntimeFault, device.FaultMessage());
        } catch (...) {
            device.RecordFaultNoThrow("Unknown PP spec ping-pong execution failure");
            device.DrainNoThrow();
            throw Error(ErrorCode::RuntimeFault, device.FaultMessage());
        }
    }

    std::vector<std::optional<DecodeWindowResult>> ExecutePipelineSpecBatchPairBeat(
        void* poolHandle,
        const std::vector<BackendSpecPingPongInput>& stage0Inputs, uint32_t stage0Slot,
        const std::vector<BackendSpecPingPongInput>& tailInputs, uint32_t tailSlot,
        const std::vector<BackendSpecPingPongInput>& preludeDrafts) override {
        if (!specCap || !specCap->SupportsPipelineSpecBatchVerify()) {
            throw Error(ErrorCode::UnsupportedModel, "Model does not support PP spec batch pair ping-pong");
        }
        auto convertVec = [&](const std::vector<BackendSpecPingPongInput>& src) {
            std::vector<SpecPingPongRowInput> dst;
            dst.reserve(src.size());
            for (const auto& in : src) {
                auto* m = static_cast<PolymorphicSessionBackend*>(in.backend);
                if (!m || m->model.get() != model.get()) {
                    throw Error(ErrorCode::InvalidArgument, "PP spec batch pair session belongs to another model");
                }
                SpecPingPongRowInput out{};
                out.session = m->cache.get();
                out.specState = m->specState.get();
                out.pendingToken = in.pendingToken;
                out.maxEmitTokens = in.maxEmitTokens;
                out.acceptToken = in.acceptToken;
                out.sampling = in.sampling;
                out.draftNextIfContinuing = in.draftNextIfContinuing;
                out.nextMaxEmitTokens = in.nextMaxEmitTokens;
                out.nextSampling = in.nextSampling;
                dst.push_back(std::move(out));
            }
            return dst;
        };
        auto s0Rows = convertVec(stage0Inputs);
        auto tailRows = convertVec(tailInputs);
        auto preludeRows = convertVec(preludeDrafts);

        aila::ScopedLogDeferral deferLogs;
        auto& device = *model->device;
        DeviceState::StepLock lock(device);
        device.CheckUsable();
        try {
            return specCap->ExecutePipelineSpecBatchPairBeat(
                device.context, poolHandle,
                s0Rows, stage0Slot, tailRows, tailSlot, preludeRows,
                model->options.maxSequenceLength, VocabSize());
        } catch (const Error&) {
            throw;
        } catch (const std::invalid_argument& error) {
            throw Error(ErrorCode::InvalidArgument, error.what());
        } catch (const std::exception& error) {
            device.RecordFaultNoThrow(error.what());
            device.DrainNoThrow();
            throw Error(ErrorCode::RuntimeFault, device.FaultMessage());
        } catch (...) {
            device.RecordFaultNoThrow("Unknown PP spec batch pair ping-pong failure");
            device.DrainNoThrow();
            throw Error(ErrorCode::RuntimeFault, device.FaultMessage());
        }
    }

    std::vector<std::optional<DecodeWindowResult>> ExecutePipelineSpecBatchVerify(
        void* poolHandle,
        const std::vector<BackendSpecPingPongInput>& rows,
        uint32_t slot) override {
        if (!specCap || !specCap->SupportsPipelineSpecBatchVerify()) {
            throw Error(ErrorCode::UnsupportedModel, "Model does not support PP spec batch verify");
        }
        std::vector<SpecPingPongRowInput> converted;
        converted.reserve(rows.size());
        for (const auto& in : rows) {
            auto* m = static_cast<PolymorphicSessionBackend*>(in.backend);
            if (!m || m->model.get() != model.get()) {
                throw Error(ErrorCode::InvalidArgument, "PP spec batch verify session belongs to another model");
            }
            SpecPingPongRowInput out{};
            out.session = m->cache.get();
            out.specState = m->specState.get();
            out.pendingToken = in.pendingToken;
            out.maxEmitTokens = in.maxEmitTokens;
            out.acceptToken = in.acceptToken;
            out.sampling = in.sampling;
            out.draftNextIfContinuing = in.draftNextIfContinuing;
            out.nextMaxEmitTokens = in.nextMaxEmitTokens;
            out.nextSampling = in.nextSampling;
            converted.push_back(std::move(out));
        }

        aila::ScopedLogDeferral deferLogs;
        auto& device = *model->device;
        DeviceState::StepLock lock(device);
        device.CheckUsable();
        try {
            return specCap->ExecutePipelineSpecBatchVerify(
                device.context, poolHandle, converted, slot,
                model->options.maxSequenceLength, VocabSize());
        } catch (const Error&) {
            throw;
        } catch (const std::invalid_argument& error) {
            throw Error(ErrorCode::InvalidArgument, error.what());
        } catch (const std::exception& error) {
            device.RecordFaultNoThrow(error.what());
            device.DrainNoThrow();
            throw Error(ErrorCode::RuntimeFault, device.FaultMessage());
        } catch (...) {
            device.RecordFaultNoThrow("Unknown PP spec batch verify execution failure");
            device.DrainNoThrow();
            throw Error(ErrorCode::RuntimeFault, device.FaultMessage());
        }
    }

    void ExecutePipelinePingPongStep(
        const std::vector<BackendDecodeInput>& stage0Rows, uint32_t stage0Slot,
        const std::vector<BackendDecodeInput>& tailRows, uint32_t tailSlot,
        std::vector<ExecutionResult>& tailResults) override {
        const bool usePpCap = (ppCap != nullptr && ppCap->SupportsPipelinePingPong());
        const bool useSpecCap = (!usePpCap && specCap != nullptr && specCap->SupportsPipelinePingPong());
        if (!usePpCap && !useSpecCap) {
            throw Error(ErrorCode::UnsupportedModel, "Model does not support PP ping-pong");
        }
        tailResults.clear();
        if (stage0Rows.empty() && tailRows.empty()) return;

        std::vector<PolymorphicSessionBackend*> stage0Members, tailMembers;
        std::vector<SpecDecodeRowInput> s0Inputs, tailInputs;
        stage0Members.reserve(stage0Rows.size());
        s0Inputs.reserve(stage0Rows.size());
        for (const auto& row : stage0Rows) {
            auto* member = static_cast<PolymorphicSessionBackend*>(row.backend);
            if (!member || member->model.get() != model.get()) {
                throw Error(ErrorCode::InvalidArgument, "PP ping-pong stage0 session belongs to another model");
            }
            stage0Members.push_back(member);
            s0Inputs.push_back({member->cache.get(), row.tokenId, row.sampling, row.captureLogits});
        }
        tailMembers.reserve(tailRows.size());
        tailInputs.reserve(tailRows.size());
        for (const auto& row : tailRows) {
            auto* member = static_cast<PolymorphicSessionBackend*>(row.backend);
            if (!member || member->model.get() != model.get()) {
                throw Error(ErrorCode::InvalidArgument, "PP ping-pong tail session belongs to another model");
            }
            tailMembers.push_back(member);
            tailInputs.push_back({member->cache.get(), row.tokenId, row.sampling, row.captureLogits});
        }

        aila::ScopedLogDeferral deferLogs;
        auto& device = *model->device;
        DeviceState::StepLock lock(device);
        device.CheckUsable();
        auto& context = device.context;
        auto& slot = *model->workspace;
        try {
            SyncPendingAuxL0();
            for (auto* member : stage0Members) member->EnsureGpuResidentAndEvictIdlePeersLocked();
            for (auto* member : tailMembers) member->EnsureGpuResidentAndEvictIdlePeersLocked();
            if (!stage0Rows.empty()) {
                slot.Ensure(context, stage0Rows.size());
            }
            std::vector<SpecDecodeRowOutput> specOutputs;
            if (usePpCap) {
                ppCap->ExecutePipelinePingPongStep(
                    context, s0Inputs, stage0Slot, tailInputs, tailSlot,
                    VocabSize(),
                    stage0Rows.empty() ? nullptr : slot.tokenIds.data_as<int>(),
                    specOutputs);
            } else {
                specCap->ExecutePipelinePingPongStep(
                    context, s0Inputs, stage0Slot, tailInputs, tailSlot,
                    VocabSize(),
                    stage0Rows.empty() ? nullptr : slot.tokenIds.data_as<int>(),
                    specOutputs);
            }
            tailResults.resize(specOutputs.size());
            for (size_t i = 0; i < specOutputs.size(); ++i) {
                tailResults[i].tokenId = specOutputs[i].tokenId;
                tailResults[i].logits = std::move(specOutputs[i].logits);
            }
            for (auto* member : stage0Members) {
                if (member->specState) member->specState->Invalidate();
            }
            device.CheckUsable();
        } catch (const Error&) {
            throw;
        } catch (const std::exception& e) {
            device.RecordFaultNoThrow(e.what());
            device.DrainNoThrow();
            throw Error(ErrorCode::RuntimeFault, device.FaultMessage());
        } catch (...) {
            device.RecordFaultNoThrow("Unknown PP ping-pong execution failure");
            device.DrainNoThrow();
            throw Error(ErrorCode::RuntimeFault, device.FaultMessage());
        }
    }

    std::vector<ExecutionResult> ForwardDecodeBatch(
        const std::vector<BackendDecodeInput>& rows) override {
        if (rows.empty() || rows.size() > MaxDecodeBatchSize) {
            throw Error(ErrorCode::InvalidArgument, "Decode batch must contain between one and four rows");
        }
        if (rows.size() == 1 && rows[0].backend == this) {
            return {Forward({rows[0].tokenId}, rows[0].sampling, rows[0].captureLogits)};
        }
        if (!batchCap || !DecodeBatchKey()) {
            throw Error(ErrorCode::UnsupportedModel, "Loaded model configuration does not support decode batching");
        }

        const size_t rowCount = rows.size();
        std::array<PolymorphicSessionBackend*, MaxDecodeBatchSize> members{};
        std::array<int, MaxDecodeBatchSize> tokens{};
        thread_local std::vector<IBackendSession*> caches;
        caches.clear();
        struct CachesClearGuard {
            std::vector<IBackendSession*>& v;
            ~CachesClearGuard() { v.clear(); }
        } cachesClearGuard{caches};
        for (size_t i = 0; i < rowCount; ++i) {
            const auto& row = rows[i];
            auto* member = static_cast<PolymorphicSessionBackend*>(row.backend);
            bool duplicate = false;
            for (size_t j = 0; j < i; ++j) {
                if (members[j] == member) { duplicate = true; break; }
            }
            if (!member || member->model.get() != model.get() || duplicate) {
                throw Error(ErrorCode::InvalidArgument, "Decode batch requires distinct sessions of the same loaded model");
            }
            if (row.tokenId < 0 || row.tokenId >= VocabSize() ||
                member->cache->CurrentLength() >= member->Capacity()) {
                throw Error(ErrorCode::InvalidArgument, "Invalid decode batch token or session capacity");
            }
            members[i] = member;
            caches.push_back(member->cache.get());
            tokens[i] = row.tokenId;
        }

        std::vector<ExecutionResult> results(rowCount);
        aila::ScopedLogDeferral deferLogs;
        auto& device = *model->device;
        DeviceState::StepLock lock(device);
        device.CheckUsable();
        auto& context = device.context;
        auto& slot = *model->workspace;
        ExecutionFields fields{model->traceModelId};
        fields.phase = ExecutionPhase::Decode;
        fields.tokenCount = static_cast<int64_t>(rowCount);
        ExecutionScope stage(device.trace.get(), ExecutionStage::DecodeBatch, fields);
        try {
            SyncPendingAuxL0();
            for (size_t i = 0; i < rowCount; ++i) {
                members[i]->EnsureGpuResidentAndEvictIdlePeersLocked();
            }
            slot.Ensure(context, rowCount);
            if (batchCap->NeedsDeviceTokenIdsH2D()) {
                context.memcpy_h2d_async(slot.tokenIds.data(), tokens.data(), rowCount * sizeof(int));
            }
            bool allGreedyNoCapture = rows.size() > 1;
            for (size_t i = 0; i < rows.size(); ++i) {
                if (!rows[i].sampling || rows[i].sampling->config.do_sample || rows[i].captureLogits) {
                    allGreedyNoCapture = false;
                    break;
                }
            }
            Tensor* logits = nullptr;
            {
                ExecutionScope submitted(device.trace.get(), ExecutionStage::BackendForward);
                logits = &batchCap->ForwardDecodeBatchSessions(
                    context, caches, slot.tokenIds.data_as<int>(), tokens.data(), allGreedyNoCapture);
                submitted.Complete();
            }
            for (size_t i = 0; i < rowCount; ++i) {
                if (members[i]->specState) members[i]->specState->Invalidate();
            }
            if (!logits->valid() || logits->dtype() != aila::DType::bf16 ||
                logits->ndim() != 2 || logits->shape(0) != static_cast<int64_t>(rows.size()) ||
                logits->shape(1) != VocabSize()) {
                throw std::runtime_error("Backend returned an invalid dense decode batch logits layout");
            }
            using bf16 = sycl::ext::oneapi::bfloat16;
            const size_t batchCount = rows.size();
            if (allGreedyNoCapture) {
                auto batchSampleFields = fields;
                ExecutionScope sampled(device.trace.get(), ExecutionStage::Sampling, batchSampleFields);
                std::array<int32_t, MaxDecodeBatchSize> l0Ids{};
                if (batchCap->ConsumeLastBatchArgmax(static_cast<int>(batchCount), l0Ids.data())) {
                    for (size_t i = 0; i < batchCount; ++i) results[i].tokenId = l0Ids[i];
                } else {
                    ops::argmax_rows(context, *logits, VocabSize(),
                                     static_cast<int>(batchCount), slot.sampledId.data_as<int>());
                    std::array<int, MaxDecodeBatchSize> sampledIds{};
                    context.memcpy_d2h(sampledIds.data(), slot.sampledId.data(), batchCount * sizeof(int));
                    for (size_t i = 0; i < batchCount; ++i) {
                        results[i].tokenId = sampledIds[i];
                    }
                }
                sampled.Complete();
            } else {
                std::array<bool, MaxDecodeBatchSize> deviceSampled{};
                bool anyDeviceSampled = false;
                for (size_t i = 0; i < batchCount; ++i) {
                    const auto* sampling = rows[i].sampling;
                    if (!sampling) continue;
                    if (!sampling->config.do_sample ||
                        (!sampling->forceHost && ops::can_use_device_sampling(VocabSize(), sampling->config))) {
                        Tensor rowLogits = Tensor::view(context,
                            logits->data_as<bf16>() + i * static_cast<size_t>(VocabSize()),
                            {1, static_cast<int64_t>(VocabSize())}, logits->dtype());
                        auto rowFields = members[i]->TraceFields();
                        rowFields.phase = ExecutionPhase::Decode;
                        rowFields.position = members[i]->cache->CurrentLength() - 1;
                        rowFields.tokenCount = 1;
                        ExecutionScope sampled(device.trace.get(), ExecutionStage::Sampling, rowFields);
                        if (sampling->bannedTokenIds && !sampling->bannedTokenIds->empty()) {
                            ops::mask_banned_logits_bf16(context, rowLogits, 1, VocabSize(), *sampling->bannedTokenIds);
                        }
                        if (!sampling->config.do_sample) {
                            ops::argmax(context, rowLogits, VocabSize(), slot.sampledId.data_as<int>() + i);
                        } else {
                            std::uniform_real_distribution<float> uniform(0.0f, 1.0f);
                            ops::sample_with_config_device(context, rowLogits, VocabSize(), sampling->config,
                                                           uniform(sampling->rng), slot.sampledId.data_as<int>() + i);
                        }
                        deviceSampled[i] = true;
                        anyDeviceSampled = true;
                        sampled.Complete();
                    }
                }
                bool queueDrained = false;
                if (anyDeviceSampled) {
                    std::array<int, MaxDecodeBatchSize> sampledIds{};
                    context.memcpy_d2h(sampledIds.data(), slot.sampledId.data(), batchCount * sizeof(int));
                    queueDrained = true;
                    for (size_t i = 0; i < batchCount; ++i) {
                        if (deviceSampled[i]) {
                            if (sampledIds[i] < 0 || sampledIds[i] >= VocabSize()) {
                                Tensor rowLogits = Tensor::view(context,
                                    logits->data_as<bf16>() + i * static_cast<size_t>(VocabSize()),
                                    {1, static_cast<int64_t>(VocabSize())}, logits->dtype());
                                ThrowNonfiniteSampledLogits(context, rowLogits, VocabSize(),
                                    members[i]->cache ? members[i]->cache->CurrentLength() : -1,
                                    "batched_device_sample", sampledIds[i]);
                            }
                            results[i].tokenId = sampledIds[i];
                        }
                    }
                }
                for (size_t i = 0; i < batchCount; ++i) {
                    const bool needHostSample = rows[i].sampling && !deviceSampled[i];
                    if (!needHostSample && !rows[i].captureLogits) continue;
                    Tensor rowLogits = Tensor::view(context,
                        logits->data_as<bf16>() + i * static_cast<size_t>(VocabSize()),
                        {1, static_cast<int64_t>(VocabSize())}, logits->dtype());
                    auto rowFields = members[i]->TraceFields();
                    rowFields.phase = ExecutionPhase::Decode;
                    rowFields.position = members[i]->cache->CurrentLength() - 1;
                    rowFields.tokenCount = 1;
                    auto rowOut = ReadOutput(rowLogits, needHostSample ? rows[i].sampling : nullptr,
                                             rows[i].captureLogits, rowFields);
                    if (needHostSample) results[i].tokenId = rowOut.tokenId;
                    if (rows[i].captureLogits) results[i].logits = std::move(rowOut.logits);
                    queueDrained = true;
                }
                if (!queueDrained) {
                    context.synchronize();
                }
            }
            stage.Complete();
            device.CheckUsable();
            return results;
        } catch (const aila::memory::AllocationLimitExceeded& error) {
            RecoverAllocationLimit(
                error,
                [&]() noexcept { device.DrainNoThrow(); },
                [&] { device.CheckUsable(); },
                [&] {
                    for (size_t i = 0; i < rowCount; ++i) {
                        auto* member = members[i];
                        ExecutionScope reset(device.trace.get(), ExecutionStage::SessionReset, member->TraceFields());
                        member->ResetSessionStateUnlocked();
                        reset.Complete();
                    }
                });
        } catch (const std::exception& error) {
            device.RecordFaultNoThrow(error.what());
            device.DrainNoThrow();
            throw Error(ErrorCode::RuntimeFault, device.FaultMessage());
        } catch (...) {
            device.RecordFaultNoThrow("Unknown batched device execution failure");
            device.DrainNoThrow();
            throw Error(ErrorCode::RuntimeFault, device.FaultMessage());
        }
    }

private:
    ExecutionFields TraceFields() const noexcept { return {model->traceModelId, traceSessionId}; }

    ExecutionResult ForwardImpl(const std::vector<int>& tokenIds,
                                const SamplingInput* sampling,
                                bool captureLogits,
                                int prefillRemaining,
                                const int* nextTokens = nullptr, int nextCount = 0,
                                bool allowSnapshot = true,
                                bool forceSnapshot = false) {
        aila::ScopedLogDeferral deferLogs;
        auto& device = *model->device;
        DeviceState::StepLock lock(device);
        device.CheckUsable();
        auto& context = device.context;
        auto& slot = *model->workspace;
        static const bool workSummaryEnv = aila::env::read_flag("AILA_Q4E_WORK_SUMMARY", false);
        const bool workSummary = workSummaryEnv && sessionCap->SupportsWorkSummary();
        using WorkClock = std::chrono::steady_clock;
        const auto workStart = workSummary ? WorkClock::now() : WorkClock::time_point{};
        auto fields = TraceFields();
        fields.tokenCount = static_cast<int64_t>(tokenIds.size());
        fields.position = cache->CurrentLength();
        fields.phase = tokenIds.size() == 1 ? ExecutionPhase::Decode : ExecutionPhase::Prefill;
        ExecutionScope stage(device.trace.get(), ExecutionStage::Forward, fields);
        try {
            EnsureGpuResidentAndEvictIdlePeersLocked();
            sessionCap->LogSessionBoundary(
                context, *cache, specState.get(), "pre",
                static_cast<int>(tokenIds.size()), prefillRemaining, -1);
            slot.Ensure(context, tokenIds.size());
            const bool legacyPrefill = sampling && sampling->legacyPrefillLogits;
            bool skippedTokenIdH2D = false;
            if (!legacyPrefill && tokenIds.size() == 1 &&
                sessionCap->PrepareSessionDecodeGraph(context, *cache)) {
                skippedTokenIdH2D = true;
            }
            if (!skippedTokenIdH2D) {
                context.memcpy_h2d_async(slot.tokenIds.data(), tokenIds.data(),
                                         tokenIds.size() * sizeof(int));
            }
            Tensor* forwardedLogits = nullptr;
            const auto backendStart = workSummary ? WorkClock::now() : WorkClock::time_point{};
            const int startPos = cache->CurrentLength();
            bool auxCaptured = false;

            struct SpecForwardGuard {
                ISpeculativeCapability* cap = nullptr;
                ~SpecForwardGuard() {
                    if (cap) cap->EndForwardHook();
                }
            } specGuard{};

            SyncPendingAuxL0();
            if (specCap && specState) {
                // Muse Glimmer uses 1D sequential positions (no MRoPE), so DFlash-2
                // captures target hidden states (with injected ViT embeddings) during
                // vision prefill and continues speculative decode afterwards.
                const bool isMuse1D = (model->spec.family == ModelFamily::MuseGlimmer);
                const bool visionActive = !isMuse1D &&
                    (cache->HasVisionOrMrope() || !appliedVisionSpans.empty());
                auxCaptured = specCap->BeginForwardHook(
                    context, *cache, *specState, tokenIds.data(),
                    static_cast<int>(tokenIds.size()), startPos,
                    visionActive, legacyPrefill, prefillRemaining);
                specGuard.cap = specCap;
            }

            const bool hasActiveSpec = specCap != nullptr && specCap->SupportsDecodeWindow();
            {
                ExecutionScope submitted(device.trace.get(), ExecutionStage::BackendForward);
                if (legacyPrefill && sessionCap->SupportsLegacyPrefillLogits()) {
                    forwardedLogits = &sessionCap->ForwardSessionLegacyLogits(
                        context, *cache, slot.tokenIds.data_as<int>(),
                        static_cast<int>(tokenIds.size()));
                }
                if (!forwardedLogits) {
                    ForwardOptions options;
                    if (!allowSnapshot) {
                        options.snapshot_policy = SnapshotPolicy::None;
                    }
                    options.capture_snapshot = forceSnapshot;
                    options.need_logits = (sampling != nullptr || captureLogits);
                    options.prefill_remaining = prefillRemaining;
                    options.defer_decode_trim = (hasActiveSpec && prefillRemaining == 0);
                    options.host_token_ids = tokenIds.data();
                    const bool hasBannedTokens = sampling && sampling->bannedTokenIds && !sampling->bannedTokenIds->empty();
                    options.skip_logits_d2d_if_l0_argmax =
                        (tokenIds.size() == 1 && sampling != nullptr &&
                         !sampling->config.do_sample && !hasBannedTokens && !captureLogits);
                    if (prefillRemaining >= 0) {
                        options.next_prefill_tokens = nextTokens;
                        options.next_prefill_count = nextCount;
                    }
                    const bool allowYield = (model->spec.family == ModelFamily::MuseGlimmer) &&
                                            (prefillRemaining > 2048) &&
                                            !auxCaptured && (tokenIds.size() > 768);
                    struct YieldFlagGuard {
                        ISessionCapability* cap = nullptr;
                        ~YieldFlagGuard() { if (cap) cap->SetPrefillYieldFlag(nullptr); }
                    } yfGuard{allowYield ? sessionCap : nullptr};
                    if (allowYield) {
                        sessionCap->SetPrefillYieldFlag(&GlobalPrefillYieldSignal());
                    }
                    forwardedLogits = &sessionCap->ForwardSession(
                        context, *cache, slot.tokenIds.data_as<int>(),
                        static_cast<int>(tokenIds.size()), options);
                    if (allowYield) {
                        const size_t actualCount = sessionCap->LastPrefillProcessed(tokenIds.size());
                        if (actualCount > 0 && actualCount < tokenIds.size()) {
                            submitted.Complete();
                            if (specGuard.cap) {
                                specGuard.cap->EndForwardHook();
                                specGuard.cap = nullptr;
                            }
                            if (specCap && specState) {
                                specCap->AfterForwardHook(
                                    context, *cache, *specState, tokenIds, startPos, false);
                            }
                            ExecutionResult yr{};
                            yr.processedTokens = actualCount;
                            return yr;
                        }
                    }
                }
                submitted.Complete();
            }
            // End forward hooks before post-forward commit/trim.
            if (specGuard.cap) {
                specGuard.cap->EndForwardHook();
                specGuard.cap = nullptr;
            }

            Tensor& logits = *forwardedLogits;
            const auto backendEnd = workSummary ? WorkClock::now() : WorkClock::time_point{};

            auto result = ReadOutput(logits, sampling, captureLogits);
            const auto sampleEnd = workSummary ? WorkClock::now() : WorkClock::time_point{};

            if (specCap && specState) {
                specCap->AfterForwardHook(
                    context, *cache, *specState, tokenIds, startPos, auxCaptured);
            }
            if (hasActiveSpec && prefillRemaining == 0) {
                sessionCap->TrimDecodeRuntimeBuffers(context);
            }
            if (specCap) {
                specCap->SyncDraftQueue();
            }
            if (hasActiveSpec || (!sampling && !captureLogits)) {
                context.synchronize();
            }
            sessionCap->LogSessionBoundary(
                context, *cache, specState.get(), "post",
                static_cast<int>(tokenIds.size()), prefillRemaining, result.tokenId);
            if (workSummary) {
                const auto end = WorkClock::now();
                const auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
                AILA_LOG_INFO("[Q4E ForwardWall] pos=%d count=%d remaining=%d sample=%d total_ms=%.6f prepare_ms=%.6f backend_ms=%.6f sample_ms=%.6f drain_ms=%.6f",
                    cache->CurrentLength() - int(tokenIds.size()), int(tokenIds.size()), prefillRemaining, int(sampling != nullptr),
                    ms(workStart, end), ms(workStart, backendStart), ms(backendStart, backendEnd), ms(backendEnd, sampleEnd), ms(sampleEnd, end));
            }
            stage.Complete();
            device.CheckUsable();
            return result;
        } catch (const aila::memory::AllocationLimitExceeded& error) {
            RecoverAllocationLimit(
                error,
                [&]() noexcept { device.DrainNoThrow(); },
                [&] { device.CheckUsable(); },
                [&] {
                    ExecutionScope reset(device.trace.get(), ExecutionStage::SessionReset, TraceFields());
                    ResetSessionStateUnlocked();
                    reset.Complete();
                });
        } catch (const std::exception& e) {
            device.RecordFaultNoThrow(e.what());
            device.DrainNoThrow();
            throw Error(ErrorCode::RuntimeFault, device.FaultMessage());
        } catch (...) {
            device.RecordFaultNoThrow("Unknown device execution failure");
            device.DrainNoThrow();
            throw Error(ErrorCode::RuntimeFault, device.FaultMessage());
        }
    }

    static void ThrowNonfiniteSampledLogits(Context& ctx, const Tensor& logits,
                                            int vocabSize, int pos,
                                            const char* mode, int tokenId) {
        std::vector<uint16_t> rawBits(static_cast<size_t>(std::max(0, vocabSize)), 0);
        bool d2hOk = !rawBits.empty() && logits.valid();
        if (d2hOk) {
            try {
                ctx.memcpy_d2h(rawBits.data(), logits.data(), rawBits.size() * sizeof(uint16_t));
            } catch (...) {
                d2hOk = false;
            }
        }
        char diag[512];
        if (!d2hOk) {
            std::snprintf(diag, sizeof(diag),
                "Model returned nonfinite or invalid sampled logits "
                "(mode=%s idx=%d pos=%d vocab=%d d2h_failed=1)",
                mode ? mode : "unknown", tokenId, pos, vocabSize);
        } else {
            size_t nanCount = 0, posInfCount = 0, negInfCount = 0, finiteCount = 0;
            float minFinite = std::numeric_limits<float>::max();
            float maxFinite = std::numeric_limits<float>::lowest();
            std::string firstBad;
            for (size_t i = 0; i < rawBits.size(); ++i) {
                const uint16_t b = rawBits[i];
                if ((b & 0x7f80u) == 0x7f80u) {
                    if ((b & 0x007fu) != 0u) ++nanCount;
                    else if (b & 0x8000u) ++negInfCount;
                    else ++posInfCount;
                    if (nanCount + posInfCount + negInfCount <= 4) {
                        char buf[48];
                        std::snprintf(buf, sizeof(buf), "%s%zu:0x%04x",
                                      firstBad.empty() ? "" : ",", i, static_cast<unsigned>(b));
                        firstBad += buf;
                    }
                } else {
                    ++finiteCount;
                    const uint32_t fbits = static_cast<uint32_t>(b) << 16;
                    float v = 0.0f;
                    std::memcpy(&v, &fbits, sizeof(v));
                    if (v < minFinite) minFinite = v;
                    if (v > maxFinite) maxFinite = v;
                }
            }
            std::snprintf(diag, sizeof(diag),
                "Model returned nonfinite or invalid sampled logits "
                "(mode=%s idx=%d pos=%d vocab=%d nan=%zu +inf=%zu -inf=%zu finite=%zu min=%g max=%g bad=[%s])",
                mode ? mode : "unknown", tokenId, pos, vocabSize,
                nanCount, posInfCount, negInfCount, finiteCount,
                finiteCount ? minFinite : 0.0f, finiteCount ? maxFinite : 0.0f,
                firstBad.c_str());
        }
        AILA_LOG_ERROR("[Q4E NonfiniteLogits] %s", diag);
        throw std::runtime_error(diag);
    }

    ExecutionResult ReadOutput(Tensor& logits, const SamplingInput* sampling,
                               bool captureLogits, ExecutionFields fields = {}) {
        auto& device = *model->device;
        auto& context = device.context;
        auto& slot = *model->workspace;
        ExecutionResult result;
        if (sampling) {
            ExecutionScope sampled(device.trace.get(), ExecutionStage::Sampling, fields);
            const bool hasBanned = sampling->bannedTokenIds && !sampling->bannedTokenIds->empty();
            if (!sampling->config.do_sample) {
                if (hasBanned) {
                    ops::mask_banned_logits_bf16(context, logits, 1, VocabSize(), *sampling->bannedTokenIds);
                }
                int precomputed = -1;
                if (!hasBanned && sessionCap->ConsumeLastSingleL0Argmax(&precomputed)) {
                    result.tokenId = precomputed;
                } else if (sessionCap->UsesStrictGreedyCheck()) {
                    ops::greedy_bf16(context, logits.data_as<sycl::ext::oneapi::bfloat16>(),
                        VocabSize(), slot.greedyPartials.data_as<ops::GreedyResult>(),
                        slot.greedyResult.data_as<ops::GreedyResult>());
                    ops::GreedyResult selected{};
                    context.memcpy_d2h(&selected, slot.greedyResult.data(), sizeof(selected));
                    if (selected.nonfinite || selected.index < 0 || selected.index >= VocabSize()) {
                        ThrowNonfiniteSampledLogits(context, logits, VocabSize(),
                                                    cache ? cache->CurrentLength() : -1,
                                                    "strict_greedy", selected.index);
                    }
                    result.tokenId = selected.index;
                } else if (context.consume_precomputed_argmax(logits.data(), VocabSize(), &precomputed)) {
                    result.tokenId = precomputed;
                } else {
                    ops::argmax(context, logits, VocabSize(), slot.sampledId.data_as<int>());
                    context.memcpy_d2h(&result.tokenId, slot.sampledId.data(), sizeof(int));
                }
            } else if (!sampling->forceHost && ops::can_use_device_sampling(VocabSize(), sampling->config)) {
                if (hasBanned) {
                    ops::mask_banned_logits_bf16(context, logits, 1, VocabSize(), *sampling->bannedTokenIds);
                }
                std::uniform_real_distribution<float> uniform(0.0f, 1.0f);
                ops::sample_with_config_device(context, logits, VocabSize(), sampling->config,
                                               uniform(sampling->rng), slot.sampledId.data_as<int>());
                context.memcpy_d2h(&result.tokenId, slot.sampledId.data(), sizeof(int));
                if (result.tokenId < 0 || result.tokenId >= VocabSize()) {
                    ThrowNonfiniteSampledLogits(context, logits, VocabSize(),
                                                cache ? cache->CurrentLength() : -1,
                                                "device_sample", result.tokenId);
                }
            } else {
                result.tokenId = sampling->tokenFrequencies
                    ? ops::sample_with_config(context, logits, VocabSize(),
                        sampling->config, *sampling->tokenFrequencies, sampling->rng,
                        sampling->bannedTokenIds)
                    : ops::sample_with_config(context, logits, VocabSize(),
                        sampling->config, sampling->generatedIds, sampling->rng,
                        sampling->bannedTokenIds);
                if (result.tokenId < 0 || result.tokenId >= VocabSize()) {
                    ThrowNonfiniteSampledLogits(context, logits, VocabSize(),
                                                cache ? cache->CurrentLength() : -1,
                                                "host_sample", result.tokenId);
                }
            }
            sampled.Complete();
        }
        if (captureLogits) {
            ExecutionScope captured(device.trace.get(), ExecutionStage::LogitsRead, fields);
            using bf16 = sycl::ext::oneapi::bfloat16;
            std::vector<bf16> hostLogits(static_cast<size_t>(VocabSize()));
            context.memcpy_d2h(hostLogits.data(), logits.data(), hostLogits.size() * sizeof(bf16));
            result.logits.resize(hostLogits.size());
            std::transform(hostLogits.begin(), hostLogits.end(), result.logits.begin(),
                           [](bf16 value) { return static_cast<float>(value); });
            captured.Complete();
        }
        return result;
    }

    template <typename Mutation>
    void MutateCache(Mutation&& mutate) {
        auto& device = *model->device;
        try {
            mutate();
            device.context.synchronize();
        } catch (const std::invalid_argument& error) {
            throw Error(ErrorCode::InvalidArgument, error.what());
        } catch (const std::exception& error) {
            device.RecordFaultNoThrow(error.what());
            device.DrainNoThrow();
            throw Error(ErrorCode::RuntimeFault, device.FaultMessage());
        } catch (...) {
            device.RecordFaultNoThrow("Unknown session state mutation failure");
            device.DrainNoThrow();
            throw Error(ErrorCode::RuntimeFault, device.FaultMessage());
        }
    }

    void ClearPendingVision() noexcept {
        pendingVisionSegments.clear();
        pendingVisionEmbeddings.clear();
        pendingVisionHiddenSize = 0;
    }

    void ResetSessionStateUnlocked() {
        auto& device = *model->device;
        RunSessionResetSequence(
            device.fault,
            [&] { ClearPendingVision(); },
            [&] { appliedVisionSpans.clear(); },
            [&] { SyncPendingAuxL0(); },
            [&] { MutateCache([&] { sessionCap->ResetSession(*cache); }); },
            [&] {
                if (specCap && specState) {
                    specCap->OnSessionReset(device.context, *specState);
                }
            },
            [&](const char* message) noexcept { device.RecordFaultNoThrow(message); },
            [&]() noexcept { device.DrainNoThrow(); });
    }

    std::shared_ptr<LoadedModelState> model;
    uint64_t traceSessionId = 0;
    ISessionCapability* sessionCap = nullptr;
    IBatchDecodeCapability* batchCap = nullptr;
    ISpeculativeCapability* specCap = nullptr;
    IResidencyCapability* residencyCap = nullptr;
    IStateSnapshotCapability* stateSnapCap = nullptr;
    IVisionCapability* visionCap = nullptr;
    IPipelineParallelCapability* ppCap = nullptr;
    std::unique_ptr<IBackendSession> cache;
    std::unique_ptr<ISpeculativeSessionState> specState;
    std::atomic<bool> leased{false};
    bool gpuSuspended = false;
    struct AppliedVisionSpan {
        int startPos = 0;
        int tokenCount = 0;
        int gridT = 1;
        int gridH = 1;
        int gridW = 1;
    };
    std::vector<AppliedVisionSpan> appliedVisionSpans;
    std::vector<VisionSegmentMeta> pendingVisionSegments;
    std::vector<sycl::ext::oneapi::bfloat16> pendingVisionEmbeddings;
    int pendingVisionHiddenSize = 0;
};

} // namespace detail

DeviceRuntime::DeviceRuntime(std::shared_ptr<detail::DeviceState> value)
    : state(std::move(value)) {}

std::shared_ptr<DeviceRuntime> DeviceRuntime::Create() {
    static std::mutex creationMutex;
    static std::weak_ptr<detail::DeviceState> activeDevice;
    std::lock_guard<std::mutex> lock(creationMutex);
    auto device = activeDevice.lock();
    if (!device) {
        detail::RuntimeFaultRecord creationFault;
        detail::RunDeviceLifecycle<sycl::exception, aurex::AurexException>(creationFault, [&] {
            device = std::make_shared<detail::DeviceState>();
        }, [] {});
        activeDevice = device;
    }
    return std::shared_ptr<DeviceRuntime>(new DeviceRuntime(std::move(device)));
}

std::string DeviceRuntime::DeviceName() const {
    std::lock_guard<std::mutex> lock(state->mutex);
    return state->context.queue().get_device().get_info<sycl::info::device::name>();
}

MemorySnapshot DeviceRuntime::Memory() const {
    std::lock_guard<std::mutex> lock(state->mutex);
    return MemoryLocked();
}

std::optional<MemorySnapshot> DeviceRuntime::TryMemory() const {
    std::unique_lock<std::mutex> lock(state->mutex, std::try_to_lock);
    if (!lock.owns_lock()) return std::nullopt;
    return MemoryLocked();
}

MemorySnapshot DeviceRuntime::MemoryLocked() const {
    return {state->context.current_allocated_bytes(), state->context.peak_allocated_bytes(),
            state->context.current_pinned_host_bytes(), state->context.peak_pinned_host_bytes(),
            state->context.device_allocation_count(), state->context.pinned_host_allocation_count(),
            state->context.device_allocation_limit(), state->context.pinned_host_allocation_limit()};
}

void DeviceRuntime::SetAllocationLimits(size_t deviceBytes, size_t pinnedHostBytes) {
    std::lock_guard<std::mutex> lock(state->mutex);
    state->CheckUsable();
    if (state->loadedModels) throw Error(ErrorCode::Busy, "Allocation limits cannot change with live models");
    try { state->context.set_allocation_limits(deviceBytes, pinnedHostBytes); }
    catch (const aila::memory::AllocationLimitExceeded& error) {
        throw Error(ErrorCode::ResourceLimit, error.what());
    }
}

void DeviceRuntime::TrimExecutionResources() {
    detail::DeviceState::LifecycleLock lock(*state);
    state->CheckUsable();
    state->context.synchronize();
    state->context.trim_execution_resources();
    state->CheckUsable();
}

std::optional<std::string> DeviceRuntime::FaultMessage() const {
    std::lock_guard<std::mutex> lock(state->mutex);
    state->RecordTraceFailureNoThrow();
    if (!state->fault.Faulted()) return std::nullopt;
    return std::string(state->FaultMessage());
}

LoadedModel::LoadedModel(std::shared_ptr<detail::LoadedModelState> value)
    : state(std::move(value)) {}

std::shared_ptr<LoadedModel> LoadedModel::LoadQwen3Nf4(
    std::shared_ptr<DeviceRuntime> runtime,
    const std::string& modelDirectory,
    ModelOptions options) {
    return Load(std::move(runtime), modelDirectory, options, ModelFamily::Qwen3Dense);
}

std::shared_ptr<LoadedModel> LoadedModel::LoadQwen3Bf16(
    std::shared_ptr<DeviceRuntime> runtime,
    const std::string& modelDirectory,
    ModelOptions options) {
    return Load(std::move(runtime), modelDirectory, options, ModelFamily::Qwen3Dense, true);
}

std::shared_ptr<LoadedModel> LoadedModel::LoadQwen35Nf4(
    std::shared_ptr<DeviceRuntime> runtime,
    const std::string& modelDirectory,
    ModelOptions options) {
    return Load(std::move(runtime), modelDirectory, options, ModelFamily::Qwen35Hybrid);
}

std::shared_ptr<LoadedModel> LoadedModel::LoadQwen35Bf16(
    std::shared_ptr<DeviceRuntime> runtime, const std::string& modelDirectory, ModelOptions options) {
    return Load(std::move(runtime), modelDirectory, options, ModelFamily::Qwen35Hybrid, true);
}

std::shared_ptr<LoadedModel> LoadedModel::LoadQwen4ExpNf4(
    std::shared_ptr<DeviceRuntime> runtime, const std::string& modelDirectory, ModelOptions options) {
    return Load(std::move(runtime), modelDirectory, options, ModelFamily::Qwen4Exp);
}

std::shared_ptr<LoadedModel> LoadedModel::LoadMuseGlimmerMlx4(
    std::shared_ptr<DeviceRuntime> runtime, const std::string& modelDirectory, ModelOptions options) {
    return Load(std::move(runtime), modelDirectory, options, ModelFamily::MuseGlimmer);
}

std::shared_ptr<LoadedModel> LoadedModel::LoadMuseGlimmerNf4(
    std::shared_ptr<DeviceRuntime> runtime, const std::string& modelDirectory, ModelOptions options) {
    return Load(std::move(runtime), modelDirectory, options, ModelFamily::MuseGlimmer);
}

std::shared_ptr<LoadedModel> LoadedModel::LoadMistralLarge5Mxfp4(
    std::shared_ptr<DeviceRuntime> runtime, const std::string& modelDirectory, ModelOptions options) {
    return Load(std::move(runtime), modelDirectory, options, ModelFamily::MistralLarge5);
}

std::shared_ptr<LoadedModel> LoadedModel::LoadDory2Bf16(
    std::shared_ptr<DeviceRuntime> runtime, const std::string& modelDirectory, ModelOptions options) {
    return Load(std::move(runtime), modelDirectory, options, ModelFamily::Dory2, true);
}

std::shared_ptr<LoadedModel> LoadedModel::LoadDory2Mlx(
    std::shared_ptr<DeviceRuntime> runtime, const std::string& modelDirectory, ModelOptions options) {
    return Load(std::move(runtime), modelDirectory, options, ModelFamily::Dory2);
}

std::shared_ptr<LoadedModel> LoadedModel::Load(
    std::shared_ptr<DeviceRuntime> runtime,
    const std::string& modelDirectory,
    ModelOptions options, ModelFamily family, bool denseWeights) {
    aila::ScopedLogDeferral deferLogs;
    if (!runtime || modelDirectory.empty() || options.maxSequenceLength <= 0 || options.maxSessions == 0) {
        throw Error(ErrorCode::InvalidArgument, "Runtime, model directory and positive model limits are required");
    }

    aila::lifecycle::KvQuantPolicyConfig kvPolicyCfg;
    kvPolicyCfg.family = family;
    kvPolicyCfg.max_sequence_length = options.maxSequenceLength;
    kvPolicyCfg.shared_session_mode = true;
    kvPolicyCfg.allow_quantized_kv = options.allowQuantizedKv;
    const auto kvPolicy = aila::lifecycle::ResolveKvQuantPolicy(
        kvPolicyCfg, aila::lifecycle::KvQuantEnvSnapshot::ReadFromEnv());
    if (!kvPolicy.ok) {
        throw Error(ErrorCode::InvalidArgument, kvPolicy.error_message);
    }

    // Build explicit ExecutionPolicy from CLI/server flags + environment variables
    // (Env > Flag > Default) without mutating process environment.
    const auto execOverrides = aila::lifecycle::BuildExecutionPolicyOverrides(kvPolicyCfg);
    const auto execPolicy = aila::ExecutionPolicy::Resolve(
        execOverrides, aila::lifecycle::KvQuantScopeEnvForFamily(kvPolicyCfg.family));

    auto loaded = std::make_shared<detail::LoadedModelState>();
    loaded->device = runtime->state;
    loaded->traceModelId = loaded->device->trace ? loaded->device->trace->NextObjectId() : 0;
    loaded->denseWeights = denseWeights;
    std::string error;
    if (!aila::modelspec::load_from_dir(modelDirectory, loaded->spec, &error)) {
        throw Error(ErrorCode::InvalidArgument, error);
    }
    const auto& spec = loaded->spec;
    if (!aila::models::ValidateSharedModelSpec(spec, family, denseWeights, &error)) {
        throw Error(ErrorCode::UnsupportedModel, error);
    }

    loaded->backend = aila::models::CreateModelBackendForSpec(spec);
    auto* sessionCap = loaded->backend ? loaded->backend->AsSessionCapability() : nullptr;
    if (!loaded->backend || !sessionCap) {
        throw Error(ErrorCode::UnsupportedModel, "Unsupported shared-model backend family");
    }
    auto* residencyCap = loaded->backend->AsResidencyCapability();
    auto* visionCap = loaded->backend->AsVisionCapability();
    auto* auxCap = loaded->backend->AsAuxiliaryModelCapability();

    aila::memory::SessionMemoryReservation reservation;
    try {
        if (!sessionCap->ValidateAndEstimateSessionMemory(
                spec, options.maxSequenceLength, options.maxRecurrentSnapshots,
                kvPolicy.use_int8_kv, loaded->vocabSize, reservation, &error)) {
            const bool isUnsupported = error.rfind("Unsupported", 0) == 0;
            throw Error(isUnsupported ? ErrorCode::UnsupportedModel : ErrorCode::InvalidArgument, error);
        }
    } catch (const Error&) {
        throw;
    } catch (const std::invalid_argument& err) {
        throw Error(ErrorCode::InvalidArgument, err.what());
    }
    loaded->options = options;

    aila::models::SpeculativeSetupOptions specOpts;
    specOpts.dflash2Dir = aila::env::read_string("AILA_DFLASH2_MODEL", "");
    specOpts.enableMtp = aila::env::read_flag("AILA_Q4E_SERVER_MTP", false) ||
                         aila::env::read_flag("AILA_Q4E_MTP_DRAFT", false);
    specOpts.requireMtpWeightsCheck = false;
    specOpts.roleLabel = "Server";

    const auto preLoadSpec = aila::models::EstimatePreLoadSpeculativeMemory(
        family, options.maxSequenceLength, kvPolicy.use_int8_kv, specOpts);
    if (preLoadSpec.enabled && preLoadSpec.sessionDeviceBytes > 0) {
        reservation.deviceBytes = aila::memory::checked_memory_sum(
            reservation.deviceBytes, preLoadSpec.sessionDeviceBytes);
    }
    loaded->sessionReservationBytes = reservation.deviceBytes;
    loaded->sessionHostReservationBytes = reservation.hostBytes;

    // Declare the lock after loaded: a failed load frees resources only after
    // releasing this lock (LoadedModelState's destructor acquires it again).
    std::unique_lock<std::mutex> lock(loaded->device->mutex);
    loaded->device->CheckUsable();
    auto& context = loaded->device->context;
    ExecutionScope stage(loaded->device->trace.get(), ExecutionStage::ModelLoad, {loaded->traceModelId});
    detail::RunDeviceLifecycle<sycl::exception, aurex::AurexException>(loaded->device->fault, [&] {
        const bool useLazy = auxCap && auxCap->PrefersLazyWeights(spec, /*hasLora=*/false);
        const bool includeVisual = auxCap && auxCap->IncludeVisualInLazyWeights(spec);
        loaded->weights = std::make_unique<ModelWeights>(useLazy
            ? LoadModelWeightsLazy(modelDirectory, context, includeVisual)
            : LoadModelWeightsFromDir(modelDirectory, context));

        if (visionCap && visionCap->LoadVisionBeforeBackendWeights() && spec.vision.enabled) {
            (void)visionCap->LoadVisionEncoder(
                context, *loaded->weights, spec, modelDirectory, "[LoadedModel]",
                /*requireImageTokenId=*/true);
        }

        if (denseWeights) {
            auto isTextWeight = [](const std::string& name) {
                return name.rfind("model.language_model.", 0) == 0 ||
                       name.rfind("model.layers.", 0) == 0 ||
                       name == "model.embed_tokens.weight" ||
                       name == "lm_head.weight";
            };
            for (const auto& name : loaded->weights->names()) {
                const auto& tensor = loaded->weights->get(name);
                if (isTextWeight(name) && tensor.ndim() >= 2 && tensor.dtype() != aila::DType::bf16) {
                    throw Error(ErrorCode::UnsupportedModel, "Shared dense text projections require BF16 weights: " + name);
                }
            }
            for (const auto& [name, entry] : loaded->weights->host_index()) {
                if (isTextWeight(name) && entry.meta.shape.ndims >= 2 && entry.meta.dtype != DT_BF16) {
                    throw Error(ErrorCode::UnsupportedModel, "Shared dense text projections require BF16 weights: " + name);
                }
            }
        }

        // Propagate explicit ExecutionPolicy and pre-load residency config before load().
        loaded->backend->SetExecutionPolicy(execPolicy);
        if (residencyCap) {
            residencyCap->ConfigurePreLoadResidency(options.maxSessions);
        }

        if (!loaded->backend->load(context, *loaded->weights, spec, options.maxSequenceLength, &error)) {
            throw Error(ErrorCode::UnsupportedModel, error);
        }

        // Recompute session memory reservation using post-load backend state (e.g. KV offload / resident tokens).
        aila::memory::SessionMemoryReservation updatedRes = reservation;
        if (preLoadSpec.enabled && preLoadSpec.sessionDeviceBytes > 0 &&
            updatedRes.deviceBytes >= preLoadSpec.sessionDeviceBytes) {
            updatedRes.deviceBytes -= preLoadSpec.sessionDeviceBytes;
        }
        sessionCap->UpdatePostLoadSessionMemory(
            spec, options.maxSequenceLength, options.maxRecurrentSnapshots,
            kvPolicy.use_int8_kv, updatedRes);
        if (residencyCap) {
            residencyCap->ConfigurePostLoadResidency(options.maxSequenceLength);
        }

        if (visionCap && !visionCap->LoadVisionBeforeBackendWeights() && spec.vision.enabled) {
            (void)visionCap->LoadVisionEncoder(
                context, *loaded->weights, spec, modelDirectory, "[LoadedModel]",
                /*requireImageTokenId=*/true);
        }

        const auto specRes = aila::models::AttachSpeculativeRuntime(
            context, *loaded->backend, *loaded->weights, options.maxSequenceLength, specOpts);

        if (specRes.hasMtp && preLoadSpec.sessionDeviceBytes > 0) {
            updatedRes.deviceBytes = aila::memory::checked_memory_sum(
                updatedRes.deviceBytes, preLoadSpec.sessionDeviceBytes);
        }
        if (specRes.hasDFlash2 && specRes.sessionDeviceBytes > 0) {
            updatedRes.deviceBytes = aila::memory::checked_memory_sum(
                updatedRes.deviceBytes, specRes.sessionDeviceBytes);
        }
        loaded->sessionReservationBytes = updatedRes.deviceBytes;
        loaded->sessionHostReservationBytes = updatedRes.hostBytes;

        // Compute deterministic cryptographic state fingerprint (SHA-256) covering
        // model identity, quantization tier, config, full tokenizer files, full safetensors
        // JSON headers, KV quantization policies, and actual LoRA adapter contents.
        {
            aila::state::Sha256 fp;
            fp.Update("aila-state-fp-v2\n");
            fp.UpdateU64(static_cast<uint64_t>(family));
            fp.UpdateU64(denseWeights ? 1u : 0u);
            fp.UpdateU64(static_cast<uint64_t>(loaded->vocabSize));
            fp.UpdateU64(static_cast<uint64_t>(options.maxSequenceLength));
            fp.UpdateU64(kvPolicy.use_int8_kv ? 1u : 0u);
            aila::modelspec::QuantizationTier qtier = aila::modelspec::QuantizationTier::None;
            std::string qdetail;
            (void)aila::modelspec::ClassifyValidatedModelSpec(spec, {}, &qtier, &qdetail);
            fp.UpdateU64(static_cast<uint64_t>(qtier));
            fp.Update(qdetail);
            fp.Update("|");
            fp.Update(aila::env::read_string("AILA_KV_QUANT_FORMAT", ""));
            fp.Update("|");
            fp.Update(aila::env::read_string("AILA_MUSE_GLOBAL_KV_INT8", ""));
            fp.Update("|");
            fp.Update(aila::env::read_string("AILA_QSA_COMPRESSED_K", ""));
            fp.Update("|");
            const std::string loraDirStr = aila::env::read_string("AILA_LORA_DIR", "");
            fp.Update(loraDirStr);
            fp.Update("\n");

            const auto hashFileSmall = [&](const std::filesystem::path& filePath, size_t maxBytes) {
                std::error_code ec;
                if (!std::filesystem::is_regular_file(filePath, ec)) return;
                const auto fsz = std::filesystem::file_size(filePath, ec);
                if (ec) return;
                fp.Update(filePath.filename().u8string());
                fp.Update("|");
                fp.UpdateU64(static_cast<uint64_t>(fsz));
                std::ifstream in(filePath, std::ios::binary);
                if (!in.is_open()) return;
                std::array<char, 8192> buf{};
                size_t rem = maxBytes == 0 ? static_cast<size_t>(fsz) : (std::min<size_t>)(static_cast<size_t>(fsz), maxBytes);
                while (rem > 0) {
                    const size_t n = (std::min)(rem, buf.size());
                    in.read(buf.data(), static_cast<std::streamsize>(n));
                    const auto got = static_cast<size_t>(in.gcount());
                    if (got == 0) break;
                    fp.Update(buf.data(), got);
                    rem -= got;
                }
            };
            const auto hashSafetensorsHeader = [&](const std::filesystem::path& filePath) {
                std::error_code ec;
                if (!std::filesystem::is_regular_file(filePath, ec)) return;
                const auto fsz = std::filesystem::file_size(filePath, ec);
                if (ec || fsz < 8) return;
                std::ifstream in(filePath, std::ios::binary);
                if (!in.is_open()) return;
                uint64_t hdrLen = 0;
                in.read(reinterpret_cast<char*>(&hdrLen), sizeof(hdrLen));
                if (in.gcount() != sizeof(hdrLen)) return;
                constexpr uint64_t kMaxSafetensorsHeaderHash = 4ull << 20;
                const size_t toRead = static_cast<size_t>((std::min<uint64_t>)(
                    fsz, 8ull + (std::min<uint64_t>)(hdrLen, kMaxSafetensorsHeaderHash)));
                hashFileSmall(filePath, toRead);
            };
            const auto dirPath = std::filesystem::u8path(modelDirectory);
            hashFileSmall(dirPath / "config.json", 0);
            hashFileSmall(dirPath / "tokenizer.json", 32u << 20);
            hashFileSmall(dirPath / "tokenizer_config.json", 0);
            hashFileSmall(dirPath / "vocab.json", 16u << 20);
            hashFileSmall(dirPath / "merges.txt", 16u << 20);
            hashFileSmall(dirPath / "tokenizer.model", 16u << 20);
            hashFileSmall(dirPath / "special_tokens_map.json", 0);
            hashFileSmall(dirPath / "chat_template.jinja", 0);
            std::vector<std::filesystem::path> shards;
            std::error_code dirEc;
            for (const auto& entry : std::filesystem::directory_iterator(dirPath, dirEc)) {
                if (dirEc) break;
                if (!entry.is_regular_file(dirEc)) continue;
                const auto ext = entry.path().extension().u8string();
                if (ext == ".safetensors") {
                    shards.push_back(entry.path());
                }
            }
            std::sort(shards.begin(), shards.end());
            for (const auto& shard : shards) {
                hashSafetensorsHeader(shard);
            }
            if (!loraDirStr.empty()) {
                const auto loraPath = std::filesystem::u8path(loraDirStr);
                hashFileSmall(loraPath / "adapter_config.json", 0);
                std::vector<std::filesystem::path> loraShards;
                std::error_code loraEc;
                for (const auto& entry : std::filesystem::directory_iterator(loraPath, loraEc)) {
                    if (loraEc) break;
                    if (!entry.is_regular_file(loraEc)) continue;
                    if (entry.path().extension().u8string() == ".safetensors") {
                        loraShards.push_back(entry.path());
                    }
                }
                std::sort(loraShards.begin(), loraShards.end());
                for (const auto& shard : loraShards) {
                    // Hash actual LoRA weight payload (not just JSON header) so same-rank adapters never collide.
                    hashFileSmall(shard, 64u << 20);
                }
            }
            loaded->stateFingerprintBytes = fp.FinalBytes();
            loaded->stateFingerprintHex = aila::state::Sha256::ToHex(loaded->stateFingerprintBytes);

            if (specRes.hasMtp || specRes.hasDFlash2) {
                aila::state::Sha256 dfp;
                dfp.Update("aila-draft-fp-v2\n");
                dfp.UpdateU64(specRes.hasMtp ? 1u : 0u);
                dfp.UpdateU64(specRes.hasDFlash2 ? 1u : 0u);
                if (specRes.hasMtp) {
                    const auto* sc = loaded->backend->AsSpeculativeCapability();
                    dfp.UpdateU64(static_cast<uint64_t>(sc ? sc->MaxMtpWidth() : 0));
                    dfp.UpdateU64(kvPolicy.use_int8_kv ? 1u : 0u);
                }
                dfp.Update(specOpts.dflash2Dir);
                dfp.Update("|");
                dfp.Update(aila::env::read_string("AILA_DFLASH2_QUANT", ""));
                if (specRes.hasDFlash2 && !specOpts.dflash2Dir.empty()) {
                    const auto dDir = std::filesystem::u8path(specOpts.dflash2Dir);
                    const auto dCfg = dDir / "config.json";
                    std::error_code dec;
                    if (std::filesystem::is_regular_file(dCfg, dec)) {
                        std::ifstream din(dCfg, std::ios::binary);
                        std::string cfg((std::istreambuf_iterator<char>(din)), std::istreambuf_iterator<char>());
                        dfp.Update(cfg);
                    }
                    std::vector<std::filesystem::path> dShards;
                    for (const auto& entry : std::filesystem::directory_iterator(dDir, dec)) {
                        if (dec) break;
                        if (!entry.is_regular_file(dec)) continue;
                        if (entry.path().extension().u8string() == ".safetensors") {
                            dShards.push_back(entry.path());
                        }
                    }
                    std::sort(dShards.begin(), dShards.end());
                    for (const auto& shard : dShards) {
                        std::error_code sec;
                        const auto fsz = std::filesystem::file_size(shard, sec);
                        if (sec) continue;
                        dfp.Update(shard.filename().u8string());
                        dfp.Update("|");
                        dfp.UpdateU64(static_cast<uint64_t>(fsz));
                        std::ifstream sin(shard, std::ios::binary);
                        uint64_t hdrLen = 0;
                        if (sin.is_open() && sin.read(reinterpret_cast<char*>(&hdrLen), 8)) {
                            dfp.UpdateU64(hdrLen);
                            const size_t cap = static_cast<size_t>((std::min<uint64_t>)(hdrLen, 4u << 20));
                            std::string hdrBuf(cap, '\0');
                            if (cap > 0 && sin.read(hdrBuf.data(), static_cast<std::streamsize>(cap))) {
                                dfp.Update(hdrBuf);
                            }
                        }
                    }
                }
                loaded->draftFingerprintBytes = dfp.FinalBytes();
                loaded->hasDraftFingerprint = true;
            }
        }

        if (auxCap && loaded->weights) {
            (void)auxCap->ReleaseUnusedWeightShards(*loaded->weights, specRes.hasMtp);
        }

        loaded->workspace = std::make_unique<detail::ExecutionWorkspace>();
        if (sessionCap->NeedsPreallocatedWorkspace()) {
            loaded->workspace->Ensure(context, options.maxSequenceLength);
            loaded->workspace->greedyPartials = Tensor::allocate(context,
                {ops::GreedyGroups * static_cast<int64_t>(sizeof(ops::GreedyResult))},
                aila::DType::u8);
            loaded->workspace->greedyResult = Tensor::allocate(context,
                {static_cast<int64_t>(sizeof(ops::GreedyResult))}, aila::DType::u8);
        }
    }, [&] { context.synchronize(); });

    ++loaded->device->loadedModels;
    loaded->registeredModel = true;
    stage.Complete();
    loaded->device->CheckUsable();
    lock.unlock();

    auto* warmupState = loaded.get();
    auto model = std::shared_ptr<LoadedModel>(new LoadedModel(std::move(loaded)));

    const int warmupMode = aila::env::read_int_raw("AILA_INIT_WARMUP", -1);
    const bool skipWarmup = auxCap && auxCap->ShouldSkipSharedWarmup();
    if (warmupMode == 1 && !skipWarmup) {
        auto* specCap = warmupState->backend->AsSpeculativeCapability();
        if (auxCap && auxCap->UsesExtendedSharedWarmup()) {
            int warmupRows = aila::env::read_int_raw("AILA_INIT_WARMUP_ROWS", auxCap->DefaultWarmupPrefillRows());
            warmupRows = std::clamp(warmupRows, 1, warmupState->options.maxSequenceLength);
            const auto warmupStart = std::chrono::steady_clock::now();
            auxCap->SetWarmupMode(true);
            double prefillMs = 0.0;
            double decodeMs = 0.0;
            std::string failure;
            try {
                auto session = model->CreateSession();
                std::vector<int> warmupIds = aila::lifecycle::BuildVariedWarmupTokenIds(
                    warmupRows, warmupState->vocabSize);
                (void)session->ForwardLogits(warmupIds);
                auxCap->WarmupPrefillKernels(warmupState->device->context);
                const auto prefillEnd = std::chrono::steady_clock::now();
                std::vector<int> decodeIds{warmupIds.back()};
                (void)session->ForwardLogits(decodeIds);
                if (specCap && specCap->HasMtp()) {
                    session->Reset();
                    std::vector<int> mtpSeed{warmupIds[0], warmupIds[1 % warmupIds.size()]};
                    (void)session->ForwardLogits(mtpSeed);
                    (void)session->ExecuteWindow(warmupIds[2 % warmupIds.size()],
                                                 [](int) { return false; }, 2);
                    for (int w = 2; w <= specCap->MaxMtpWidth(); ++w) {
                        specCap->ForceMtpWidth(w);
                        (void)session->ExecuteWindow(warmupIds[(1 + w) % warmupIds.size()],
                                                     [](int) { return true; }, w);
                    }
                    specCap->ForceMtpWidth(0);
                    specCap->ResetStats();
                }
                if (specCap && specCap->HasDFlash2() && warmupState->options.maxSequenceLength >= 16) {
                    session->Reset();
                    std::vector<int> dfSeed{warmupIds[0], warmupIds[1 % warmupIds.size()]};
                    (void)session->ForwardLogits(dfSeed);
                    (void)session->ExecuteWindow(warmupIds[2 % warmupIds.size()],
                                                 [](int) { return false; }, 2);
                    for (int w = 2; w <= 4; ++w) {
                        (void)session->ExecuteWindow(warmupIds[(1 + w) % warmupIds.size()],
                                                     [](int) { return true; }, w);
                    }
                    specCap->ResetStats();
                }
                const auto decodeEnd = std::chrono::steady_clock::now();
                prefillMs = std::chrono::duration<double, std::milli>(
                    prefillEnd - warmupStart).count();
                decodeMs = std::chrono::duration<double, std::milli>(
                    decodeEnd - prefillEnd).count();
                session->Reset();
            } catch (const std::exception& err) {
                failure = err.what();
            } catch (...) {
                failure = "unknown error";
            }
            auxCap->SetWarmupMode(false);
            const double totalMs = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - warmupStart).count();
            if (failure.empty()) {
                AILA_LOG_INFO("[Q4E Warmup] rows=%d prefill_ms=%.1f decode_ms=%.1f total_ms=%.1f",
                              warmupRows, prefillMs, decodeMs, totalMs);
            } else {
                AILA_LOG_WARN("[Q4E Warmup] failed after %.1f ms: %s", totalMs, failure.c_str());
            }
            warmupState->device->CheckUsable();
        } else {
            const auto warmupStart = std::chrono::steady_clock::now();
            double prefillMs = 0.0;
            double decodeMs = 0.0;
            std::string failure;
            try {
                const int defaultRows = auxCap ? auxCap->DefaultWarmupPrefillRows() : 2;
                const int warmupRows = std::min(defaultRows, warmupState->options.maxSequenceLength);
                std::vector<int> warmupIds = aila::lifecycle::BuildVariedWarmupTokenIds(
                    warmupRows, warmupState->vocabSize);
                if (auxCap) auxCap->SetWarmupMode(true);
                auto session = model->CreateSession();
                (void)session->ForwardLogits(warmupIds);
                const auto prefillEnd = std::chrono::steady_clock::now();
                if (warmupState->options.maxSequenceLength > warmupRows) {
                    (void)session->ForwardLogits({warmupIds.back()});
                }
                const int batchRows = std::clamp(
                    aila::env::read_int_raw("AILA_INIT_WARMUP_BATCH", 1),
                    1, static_cast<int>(MaxDecodeBatchSize));
                if (batchRows > 1 &&
                    warmupState->options.maxSessions >= static_cast<size_t>(batchRows) &&
                    session->DecodeBatchKey() != nullptr &&
                    warmupState->options.maxSequenceLength >= warmupRows + 1) {
                    try {
                        std::vector<std::shared_ptr<SessionState>> batchSessions;
                        batchSessions.reserve(static_cast<size_t>(batchRows));
                        batchSessions.push_back(session);
                        for (int r = 1; r < batchRows; ++r) {
                            auto peer = model->CreateSession();
                            (void)peer->ForwardLogits(warmupIds);
                            batchSessions.push_back(std::move(peer));
                        }
                        if (batchRows > 2) {
                            (void)SessionState::ForwardDecodeBatchLogits(
                                {batchSessions[0], batchSessions[1]},
                                {warmupIds.back(), warmupIds.back()});
                        }
                        std::vector<int> batchTokens(static_cast<size_t>(batchRows), warmupIds.back());
                        (void)SessionState::ForwardDecodeBatchLogits(batchSessions, batchTokens);
                        for (auto& s : batchSessions) {
                            s->Reset();
                        }
                    } catch (const std::exception& batchErr) {
                        AILA_LOG_WARN("[Model Warmup] batch=%d warmup skipped: %s",
                                      batchRows, batchErr.what());
                        session->Reset();
                    }
                } else {
                    session->Reset();
                }
                const auto decodeEnd = std::chrono::steady_clock::now();
                prefillMs = std::chrono::duration<double, std::milli>(
                    prefillEnd - warmupStart).count();
                decodeMs = std::chrono::duration<double, std::milli>(
                    decodeEnd - prefillEnd).count();
            } catch (const std::exception& err) {
                failure = err.what();
            } catch (...) {
                failure = "unknown error";
            }
            if (auxCap) auxCap->SetWarmupMode(false);
            const double totalMs = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - warmupStart).count();
            if (failure.empty()) {
                AILA_LOG_INFO("[Model Warmup] family=%s prefill_ms=%.1f decode_ms=%.1f total_ms=%.1f",
                              auxCap ? auxCap->FamilyLogTag(denseWeights) : "unknown",
                              prefillMs, decodeMs, totalMs);
            } else {
                AILA_LOG_WARN("[Model Warmup] failed after %.1f ms: %s", totalMs, failure.c_str());
            }
            warmupState->device->CheckUsable();
        }
    }
    return model;
}

std::shared_ptr<SessionState> LoadedModel::CreateSession() {
    aila::ScopedLogDeferral deferLogs;
    auto backend = std::make_unique<detail::PolymorphicSessionBackend>(state);
    backend->Initialize();
    return std::make_shared<SessionState>(std::move(backend));
}

int LoadedModel::VocabSize() const noexcept { return state->vocabSize; }
int LoadedModel::MaxSequenceLength() const noexcept { return state->options.maxSequenceLength; }
bool LoadedModel::SupportsStateTransfer() const noexcept {
    if (!state || !state->backend) return false;
    if (auto* snapCap = state->backend->AsStateSnapshotCapability();
        snapCap && snapCap->SupportsStateSnapshot()) {
        return true;
    }
    auto* residencyCap = state->backend->AsResidencyCapability();
    return residencyCap != nullptr && residencyCap->SupportsStateTransfer();
}

const std::string& LoadedModel::StateFingerprint() const noexcept {
    static const std::string kEmpty;
    return state ? state->stateFingerprintHex : kEmpty;
}

aila::state::StateTruncationMode LoadedModel::StateTruncationMode() const noexcept {
    if (!state || !state->backend) return aila::state::StateTruncationMode::ExactOnly;
    if (auto* snapCap = state->backend->AsStateSnapshotCapability();
        snapCap && snapCap->SupportsStateSnapshot()) {
        return snapCap->StateSnapshotTruncationMode();
    }
    if (auto* residencyCap = state->backend->AsResidencyCapability();
        residencyCap && residencyCap->SupportsStateTransfer()) {
        return aila::state::StateTruncationMode::Checkpoints;
    }
    return aila::state::StateTruncationMode::ExactOnly;
}

bool LoadedModel::VisionEnabled() const noexcept {
    const auto* vis = state->backend ? state->backend->AsVisionCapability() : nullptr;
    return vis != nullptr && vis->VisionEnabled();
}
int LoadedModel::VisionImageTokenId() const noexcept {
    const auto* vis = state->backend ? state->backend->AsVisionCapability() : nullptr;
    return vis ? vis->VisionImageTokenId() : -1;
}
size_t LoadedModel::SessionReservationBytes() const noexcept { return state->sessionReservationBytes; }
size_t LoadedModel::SessionHostReservationBytes() const noexcept { return state->sessionHostReservationBytes; }

size_t LoadedModel::ActiveSessions() const {
    std::lock_guard<std::mutex> lock(state->device->mutex);
    return state->activeSessions;
}

} // namespace aila::inference
