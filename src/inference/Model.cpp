#include "inference/Model.hpp"
#include "inference/RuntimeFault.hpp"

#include "core/Context.hpp"
#include "core/Tensor.hpp"
#include <aurex/types.hpp>
#include "memory/SessionMemory.hpp"
#include "models/Qwen3Backend.hpp"
#include "models/Qwen35HybridBackend.hpp"
#include "models/Qwen4ExpBnb4Backend.hpp"
#include "models/MuseGlimmerBackend.hpp"
#include "models/MistralLarge5Backend.hpp"
#include "models/DFlash2Runtime.hpp"
#include "models/Qwen4ExpMtpRuntime.hpp"
#include "models/Qwen4ExpStateDigest.hpp"
#include "ops/GreedyOps.hpp"
#include "ops/Ops.hpp"
#include "profile/Profiling.hpp"
#include "utils/EnvUtils.hpp"
#include "utils/ModelSpec.hpp"
#include "utils/SafeTensors.hpp"
#include "vision/Qwen35VisionEncoder.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <exception>
#include <string>
#include <type_traits>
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
// stage-event gate: Qwen4ExpBnb4Backend can only read command_start/command_end
// when the queue carries sycl::property::queue::enable_profiling, so the
// enabler lives here and the default stays the plain in-order queue.
Context MakeDeviceContext(ExecutionTrace* trace) {
    static const bool s_queue_profiling =
        aila::env::read_flag("AILA_Q4E_DEVICE_QUEUE_PROFILING", false);
    if (!s_queue_profiling) return Context::create_primary_context(trace, false);
    try {
        return Context::create_primary_context(trace, true);
    } catch (const std::exception& error) {
        // Some backends reject the property at queue creation; keep the plain
        // in-order queue instead of failing the model load (warn once).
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

// Shared by all sessions of the model. During migration the backend also
// retains its activations and mutable oneDNN bindings in this execution slot.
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
    std::unique_ptr<aila::vision::Qwen35VisionEncoder> visionEncoder;
    bool visionEnabled = false;
    int visionImageTokenId = -1;
    std::unique_ptr<ExecutionWorkspace> workspace;
    Tensor tailSampledId; // Allocated on PP tail Context (freed before backend)
    std::unique_ptr<Qwen4ExpMtpRuntime> mtp;
    std::unique_ptr<aila::DFlash2Runtime> dflash2;
    // Protected by device->mutex. Caps GPU-resident Qwen4Exp sessions to
    // q4eMaxResidentSessions so concurrent sessions fit admitted VRAM without
    // thrashing offload while overflow prefix caches suspend to host RAM.
    std::vector<SessionBackend*> q4eSessions;
    size_t q4eResidentCount = 0;
    size_t q4eMaxResidentSessions = 1;
    bool q4eIdleOffloadEnabled = false;

    ~LoadedModelState() {
        if (!device) return;
        std::lock_guard<std::mutex> lock(device->mutex);
        ExecutionScope stage(device->trace.get(), ExecutionStage::ModelDestroy, {traceModelId});
        device->DrainNoThrow();
        tailSampledId = Tensor{};
        workspace.reset();
        dflash2.reset();
        mtp.reset();
        visionEncoder.reset();
        backend.reset();
        weights.reset();
        if (registeredModel) --device->loadedModels;
        if (!device->loadedModels) device->context.release_execution_resources();
        stage.Complete();
        device->RecordTraceFailureNoThrow();
    }
};

// Select the model implementation once when creating the session. Sampling,
// execution locking and lifetime rules are shared by both text backends.
template <typename Backend>
class ModelSessionBackend final : public SessionBackend {
public:
    explicit ModelSessionBackend(std::shared_ptr<LoadedModelState> loadedModel)
        : model(std::move(loadedModel)),
          traceSessionId(model->device->trace ? model->device->trace->NextObjectId() : 0) {}

    ~ModelSessionBackend() override {
        if (!cache) return;
        // Keep the model/runtime alive while every Tensor is freed, including
        // when the caller has already dropped its model and runtime handles.
        DeviceState::LifecycleLock lock(*model->device);
        ExecutionScope stage(model->device->trace.get(), ExecutionStage::SessionDestroy, TraceFields());
        SyncPendingAuxL0NoThrow();
        model->device->DrainNoThrow();
        if constexpr (std::is_same_v<Backend, Qwen4ExpBnb4Backend>) {
            auto& list = model->q4eSessions;
            list.erase(std::remove(list.begin(), list.end(), static_cast<SessionBackend*>(this)), list.end());
            if (!gpuSuspended && model->q4eResidentCount > 0) {
                --model->q4eResidentCount;
            }
        }
        if constexpr (std::is_same_v<Backend, Qwen4ExpBnb4Backend>) {
            const uint64_t sid = cache->session_instance_id();
            if (model->mtp) {
                model->mtp->InvalidateSession(sid, mtpState.get());
            }
            ModelBackend().InvalidateBatchL0PlansForSession(sid);
        }
        dflash2State.reset();
        mtpState.reset();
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
        if (model->mtp) model->mtp->SyncPendingL0();
        if (model->dflash2) model->dflash2->SyncPendingL0();
    }
    void SyncPendingAuxL0NoThrow() noexcept {
        try {
            if (model->mtp) {
                model->mtp->SyncPendingL0();
                model->mtp->SyncDraftQueue();
            }
        } catch (...) {}
        try {
            if (model->dflash2) {
                model->dflash2->SyncPendingL0();
                model->dflash2->SyncDraftQueue();
            }
        } catch (...) {}
    }
    bool SuspendGpuStateLocked() override {
        if constexpr (!std::is_same_v<Backend, Qwen4ExpBnb4Backend>) {
            return false;
        } else {
            if (gpuSuspended || !cache) return false;
            SyncPendingAuxL0();
            if (!ModelBackend().SuspendSession(model->device->context, *cache)) {
                return false;
            }
            if (model->mtp && mtpState) {
                model->mtp->SuspendState(*mtpState);
            }
            if (model->dflash2 && dflash2State) {
                model->dflash2->SuspendState(model->device->context, *dflash2State);
            }
            gpuSuspended = true;
            return true;
        }
    }

    static void SuspendIdleQ4ePeersLocked(LoadedModelState& m, const SessionBackend* exclude,
                                          size_t maxResidentAfter) {
        if (!m.q4eIdleOffloadEnabled) return;
        if (m.q4eResidentCount <= maxResidentAfter) return;
        for (SessionBackend* peer : m.q4eSessions) {
            if (m.q4eResidentCount <= maxResidentAfter) break;
            if (!peer || peer == exclude) continue;
            if (!peer->IsLeased() && !peer->IsGpuSuspended() && peer->ContextLength() > 0) {
                if (peer->SuspendGpuStateLocked() && m.q4eResidentCount > 0) {
                    --m.q4eResidentCount;
                }
            }
        }
    }

    void EnsureGpuResidentAndEvictIdlePeersLocked() {
        if constexpr (std::is_same_v<Backend, Qwen4ExpBnb4Backend>) {
            if (!model->q4eIdleOffloadEnabled) return;
            const size_t maxResident = std::max<size_t>(1, model->q4eMaxResidentSessions);
            if (gpuSuspended) {
                SuspendIdleQ4ePeersLocked(*model, this, maxResident - 1);
                ModelBackend().ResumeSession(model->device->context, *cache);
                if (model->mtp && mtpState) {
                    model->mtp->ResumeState(*mtpState);
                }
                if (model->dflash2 && dflash2State) {
                    model->dflash2->ResumeState(model->device->context, *dflash2State);
                }
                gpuSuspended = false;
                ++model->q4eResidentCount;
            } else if (model->q4eResidentCount > maxResident) {
                SuspendIdleQ4ePeersLocked(*model, this, maxResident);
            }
        }
    }

    void Initialize() {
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
        std::unique_ptr<typename Backend::Session> initializedCache;
        ExecutionScope stage(model->device->trace.get(), ExecutionStage::SessionCreate, TraceFields());
        RunDeviceLifecycle<sycl::exception, aurex::AurexException>(model->device->fault, [&] {
            if constexpr (std::is_same_v<Backend, Qwen4ExpBnb4Backend>) {
                const size_t maxResident = std::max<size_t>(1, model->q4eMaxResidentSessions);
                SuspendIdleQ4ePeersLocked(*model, nullptr, maxResident - 1);
            }
            // Check the whole cache before its first allocation, so a rejected
            // session neither partially allocates KV nor raises the peak.
            model->device->context.check_device_allocation(model->sessionReservationBytes);
            if constexpr (std::is_same_v<Backend, Qwen35HybridBackend> ||
                          std::is_same_v<Backend, Qwen4ExpBnb4Backend>) {
                initializedCache = ModelBackend().CreateSession(
                    model->device->context, options.maxRecurrentSnapshots);
            } else {
                initializedCache = ModelBackend().CreateSession(model->device->context);
            }
            if (model->mtp) mtpState = model->mtp->CreateState();
            if (model->dflash2) dflash2State = model->dflash2->CreateState(model->device->context, model->options.maxSequenceLength);
        }, [&] { model->device->context.synchronize(); });
        // Count only a fully initialized, drained session. A failed final drain
        // must not leave a cache whose destructor decrements an unheld credit.
        cache = std::move(initializedCache);
        ++model->activeSessions;
        if constexpr (std::is_same_v<Backend, Qwen4ExpBnb4Backend>) {
            model->q4eSessions.push_back(this);
            ++model->q4eResidentCount;
        }
        stage.Complete();
        model->device->CheckUsable();
    }

    int ContextLength() const override {
        // SessionState serializes reads and writes with operationMutex (or
        // this backend is still unpublished during construction). This is
        // private host metadata: querying an idle session must not wait on a
        // different session's GPU step while Scheduler::Submit admits it.
        return cache->CurrentLength();
    }
    int Capacity() const override { return model->options.maxSequenceLength; }
    int VocabSize() const override { return model->vocabSize; }
    size_t CacheBytes() const override {
        return cache->CacheBytes() + (model->mtp ? Qwen4ExpMtpRuntime::SessionBytes(model->mtp->Capacity()) : 0) + (dflash2State ? dflash2State->device_bytes : 0);
    }
    bool SupportsDecodeWindow() const noexcept override { return (model->dflash2 != nullptr) || (model->mtp != nullptr); }
    int MaxDecodeWindowWidth() const noexcept override {
        if (model->dflash2) return model->dflash2->Config().block_size;
        if (model->mtp) return 4;
        return 1;
    }
    std::optional<DecodeWindowResult> ForwardWindow(int pending, const DecodeWindowSelector& selector,
                                                    int maxWidth = 0,
                                                    const SamplingInput* sampling = nullptr) override {
        if (model->dflash2) {
            if constexpr (!std::is_same_v<Backend, Qwen4ExpBnb4Backend> &&
                          !std::is_same_v<Backend, Qwen35HybridBackend> &&
                          !std::is_same_v<Backend, MuseGlimmerBackend>) {
                (void)pending; (void)selector; (void)maxWidth; (void)sampling;
                return std::nullopt;
            } else {
                const bool hasSample = (sampling != nullptr && sampling->config.do_sample);
                const bool canSample = hasSample &&
                    !sampling->config.has_penalties() &&
                    !sampling->forceHost &&
                    ops::can_use_device_sampling(VocabSize(), sampling->config);
                if (hasSample && !canSample) return std::nullopt;
                aila::DFlash2DraftSamplingParams dfSample{};
                const aila::DFlash2DraftSamplingParams* dfSamplePtr = nullptr;
                if (sampling != nullptr) {
                    dfSample.do_sample = canSample;
                    dfSample.inv_temperature = canSample ? (1.0f / std::max(sampling->config.temperature, 1e-6f)) : 1.0f;
                    dfSample.top_k = canSample ? sampling->config.top_k : 0;
                    dfSample.top_p = canSample ? std::clamp(sampling->config.top_p, 1e-6f, 1.0f) : 1.0f;
                    dfSample.banned_tokens = (sampling->bannedTokenIds && !sampling->bannedTokenIds->empty())
                        ? sampling->bannedTokenIds : nullptr;
                    dfSample.rng = canSample ? &sampling->rng : nullptr;
                    if (dfSample.do_sample || dfSample.banned_tokens) {
                        dfSamplePtr = &dfSample;
                    }
                }
                auto& device = *model->device;
                DeviceState::StepLock lock(device);
                device.CheckUsable();
                if constexpr (std::is_same_v<Backend, Qwen4ExpBnb4Backend>) {
                    try {
                        EnsureGpuResidentAndEvictIdlePeersLocked();
                    } catch (const std::exception& error) {
                        device.RecordFaultNoThrow(error.what()); device.DrainNoThrow();
                        throw Error(ErrorCode::RuntimeFault, device.FaultMessage());
                    } catch (...) {
                        device.RecordFaultNoThrow("Unknown Qwen4Exp session resume failure"); device.DrainNoThrow();
                        throw Error(ErrorCode::RuntimeFault, device.FaultMessage());
                    }
                }
                const int curLen = cache->CurrentLength();
                const int cap = model->options.maxSequenceLength;
                const int blockSize = model->dflash2->Config().block_size;
                if (!dflash2State || !dflash2Valid || dflash2State->prefix_len != curLen ||
                    curLen < 1 || curLen + 2 > cap) {
                    return std::nullopt;
                }
                if constexpr (std::is_same_v<Backend, Qwen4ExpBnb4Backend>) {
                    if (cache->HasVisionOrMrope()) return std::nullopt;
                } else if constexpr (std::is_same_v<Backend, Qwen35HybridBackend>) {
                    if (!appliedVisionSpans.empty()) return std::nullopt;
                }
                const int effWidth = std::min(maxWidth > 0 ? maxWidth : blockSize,
                                              std::min(blockSize, cap - curLen));
                if (effWidth < 2) return std::nullopt;
                try {
                    const auto isStop = [&](int32_t tok) {
                        return selector ? !selector(static_cast<int>(tok)) : false;
                    };
                    aila::DFlash2StepResult step;
                    if constexpr (std::is_same_v<Backend, Qwen4ExpBnb4Backend>) {
                        step = model->dflash2->StepQwen4Exp(
                            device.context, ModelBackend(), *cache, *dflash2State,
                            pending, effWidth, isStop, dfSamplePtr);
                    } else if constexpr (std::is_same_v<Backend, Qwen35HybridBackend>) {
                        step = model->dflash2->StepQwen35(
                            device.context, ModelBackend(), *cache, *dflash2State,
                            pending, effWidth, isStop, dfSamplePtr);
                    } else {
                        step = model->dflash2->StepMuseGlimmer(
                            device.context, ModelBackend(), *cache, *dflash2State,
                            pending, effWidth, isStop, dfSamplePtr);
                    }
                    if (step.emitted_tokens.empty()) return std::nullopt;
                    const int m = static_cast<int>(step.emitted_tokens.size());
                    DecodeWindowResult r{};
                    r.tokenId = step.emitted_tokens[0];
                    if (m >= 2) {
                        r.bonusTokenId = step.emitted_tokens[1];
                        r.firstTokenCached = true;
                        r.extraBonusCount = m - 2;
                        for (int i = 0; i < r.extraBonusCount; ++i) {
                            r.extraBonusTokenIds[static_cast<size_t>(i)] = step.emitted_tokens[static_cast<size_t>(2 + i)];
                        }
                    } else {
                        r.firstTokenCached = false;
                        r.extraBonusCount = 0;
                    }
                    r.consumedInputs = m;
                    r.cacheLength = cache->CurrentLength();
                    return r;
                } catch (const std::exception& error) {
                    device.RecordFaultNoThrow(error.what()); device.DrainNoThrow();
                    throw Error(ErrorCode::RuntimeFault, device.FaultMessage());
                } catch (...) {
                    device.RecordFaultNoThrow("Unknown DFlash2 execution failure"); device.DrainNoThrow();
                    throw Error(ErrorCode::RuntimeFault, device.FaultMessage());
                }
            }
        }
        if constexpr (!std::is_same_v<Backend, Qwen4ExpBnb4Backend>) {
            (void)pending; (void)selector; (void)maxWidth; (void)sampling;
            return std::nullopt;
        } else {
            auto& device = *model->device;
            DeviceState::StepLock lock(device);
            device.CheckUsable();
            try {
                EnsureGpuResidentAndEvictIdlePeersLocked();
            } catch (const std::exception& error) {
                device.RecordFaultNoThrow(error.what()); device.DrainNoThrow();
                throw Error(ErrorCode::RuntimeFault, device.FaultMessage());
            } catch (...) {
                device.RecordFaultNoThrow("Unknown Qwen4Exp session resume failure"); device.DrainNoThrow();
                throw Error(ErrorCode::RuntimeFault, device.FaultMessage());
            }
            if (!model->mtp || !mtpState->valid || mtpState->length != cache->CurrentLength() ||
                !cache->CanReplayTextSuffix() ||
                cache->CurrentLength() < 1 || cache->CurrentLength() + 2 > model->mtp->Capacity()) return std::nullopt;
            try {
                const int effWidth = maxWidth > 0
                    ? std::min(maxWidth, model->mtp->ConfiguredWidth())
                    : model->mtp->ConfiguredWidth();
                LogSessionBoundary(device.context, "win-pre", effWidth, -1, pending);
                auto window = model->mtp->ForwardWindow(*cache, *mtpState, pending, selector, effWidth, sampling);
                LogSessionBoundary(device.context, "win-post", effWidth, -1, window.tokenId);
                return window;
            } catch (const std::exception& error) {
                device.RecordFaultNoThrow(error.what()); device.DrainNoThrow();
                throw Error(ErrorCode::RuntimeFault, device.FaultMessage());
            } catch (...) {
                device.RecordFaultNoThrow("Unknown MTP execution failure"); device.DrainNoThrow();
                throw Error(ErrorCode::RuntimeFault, device.FaultMessage());
            }
        }
    }
    const void* DecodeBatchKey() const noexcept override {
        if constexpr (std::is_same_v<Backend, MuseGlimmerBackend> ||
                      std::is_same_v<Backend, MistralLarge5Backend>) {
            return nullptr;
        } else {
        if (!ModelBackend().SupportsDecodeBatch()) return nullptr;
        if (model->dflash2 || model->mtp) {
            return SupportsPipelineSpecPingPong() ? model.get() : nullptr;
        }
        return model.get();
        }
    }

    void Reset() override {
        DeviceState::LifecycleLock lock(*model->device);
        model->device->CheckUsable();
        ExecutionScope stage(model->device->trace.get(), ExecutionStage::SessionReset, TraceFields());
        ClearPendingVision();
        appliedVisionSpans.clear();
        SyncPendingAuxL0();
        MutateCache([&] { ModelBackend().Reset(*cache); });
        if (model->mtp && mtpState) {
            model->mtp->RestoreSnapshot(*mtpState, 0);
            model->mtp->SyncDraftQueue();
        }
        if (model->dflash2 && dflash2State) {
            model->dflash2->RestoreSnapshot(model->device->context, *dflash2State, 0, false);
            model->dflash2->SyncDraftQueue();
            dflash2Valid = false;
        } else if (dflash2State) {
            dflash2State->Reset();
            dflash2Valid = false;
        }
        stage.Complete();
        model->device->CheckUsable();
    }

    bool SupportsStateTransfer() const noexcept override {
        if constexpr (std::is_same_v<Backend, Qwen4ExpBnb4Backend>) {
            return !ModelBackend().is_pipeline_stage();
        } else {
            return false;
        }
    }

    size_t EstimateStateTransferBytes() const override {
        if constexpr (!std::is_same_v<Backend, Qwen4ExpBnb4Backend>) {
            throw Error(ErrorCode::UnsupportedModel, "Model does not support PD state transfer");
        } else {
            DeviceState::LifecycleLock lock(*model->device);
            model->device->CheckUsable();
            size_t total = ModelBackend().EstimateStateTransferBytes(*cache);
            const int curLen = cache->CurrentLength();
            if (curLen > 0) {
                if (model->dflash2 && dflash2State && dflash2Valid && dflash2State->prefix_len == curLen) {
                    total = aila::memory::checked_memory_sum(
                        total, model->dflash2->EstimatePdDraftBytes(*dflash2State));
                } else if (model->mtp && mtpState && mtpState->valid && mtpState->length == curLen) {
                    total = aila::memory::checked_memory_sum(
                        total, model->mtp->EstimatePdDraftBytes(*mtpState));
                }
            }
            return total;
        }
    }

    size_t ExportState(void* dst, size_t capacity) override {
        if constexpr (!std::is_same_v<Backend, Qwen4ExpBnb4Backend>) {
            (void)dst; (void)capacity;
            throw Error(ErrorCode::UnsupportedModel, "Model does not support PD state transfer");
        } else {
            auto& device = *model->device;
            DeviceState::LifecycleLock lock(device);
            device.CheckUsable();
            SyncPendingAuxL0();
            try {
                EnsureGpuResidentAndEvictIdlePeersLocked();
                size_t written = ModelBackend().ExportSessionState(device.context, *cache, dst, capacity);
                const int curLen = cache->CurrentLength();
                if (curLen > 0 && dst && written < capacity) {
                    uint8_t* tailDst = static_cast<uint8_t*>(dst) + written;
                    const size_t tailCap = capacity - written;
                    if (model->dflash2 && dflash2State && dflash2Valid && dflash2State->prefix_len == curLen) {
                        const size_t draftWritten = model->dflash2->ExportPdDraftState(
                            device.context, *dflash2State, tailDst, tailCap);
                        if (draftWritten > 0) {
                            written += draftWritten;
                            Qwen4ExpBnb4Backend::PatchExportedStateHeader(
                                dst, written, Qwen4ExpBnb4Backend::kPdFlagHasDFlash2Draft, draftWritten);
                        }
                    } else if (model->mtp && mtpState && mtpState->valid && mtpState->length == curLen) {
                        const size_t draftWritten = model->mtp->ExportPdDraftState(
                            *mtpState, tailDst, tailCap);
                        if (draftWritten > 0) {
                            written += draftWritten;
                            Qwen4ExpBnb4Backend::PatchExportedStateHeader(
                                dst, written, Qwen4ExpBnb4Backend::kPdFlagHasMtpDraft, draftWritten);
                        }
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
                device.RecordFaultNoThrow("Unknown Qwen4Exp state export failure");
                device.DrainNoThrow();
                throw Error(ErrorCode::RuntimeFault, device.FaultMessage());
            }
        }
    }

    void ImportState(const void* src, size_t size) override {
        if constexpr (!std::is_same_v<Backend, Qwen4ExpBnb4Backend>) {
            (void)src; (void)size;
            throw Error(ErrorCode::UnsupportedModel, "Model does not support PD state transfer");
        } else {
            auto& device = *model->device;
            DeviceState::LifecycleLock lock(device);
            device.CheckUsable();
            ClearPendingVision();
            appliedVisionSpans.clear();
            SyncPendingAuxL0();
            try {
                EnsureGpuResidentAndEvictIdlePeersLocked();
                size_t baseConsumed = 0;
                uint32_t hdrFlags = 0;
                uint64_t hdrDraftBytes = 0;
                ModelBackend().ImportSessionState(
                    device.context, *cache, src, size, &baseConsumed, &hdrFlags, &hdrDraftBytes);
                const int importedLen = cache->CurrentLength();
                const uint8_t* tailSrc = (src && baseConsumed < size)
                    ? (static_cast<const uint8_t*>(src) + baseConsumed)
                    : nullptr;
                size_t tailAvail = (baseConsumed < size) ? (size - baseConsumed) : 0;
                if (hdrDraftBytes > 0 && hdrDraftBytes <= tailAvail) {
                    tailAvail = static_cast<size_t>(hdrDraftBytes);
                }

                if (model->mtp && mtpState) {
                    bool ok = false;
                    if (importedLen > 0 && tailSrc && tailAvail > 0 &&
                        (hdrFlags & Qwen4ExpBnb4Backend::kPdFlagHasMtpDraft) != 0) {
                        ok = model->mtp->ImportPdDraftState(*mtpState, tailSrc, tailAvail, importedLen);
                    }
                    if (!ok) {
                        model->mtp->RestoreSnapshot(*mtpState, 0);
                        model->mtp->SyncDraftQueue();
                        if (importedLen > 0) {
                            mtpState->length = importedLen;
                            mtpState->valid = false;
                        }
                    }
                }
                if (model->dflash2 && dflash2State) {
                    bool ok = false;
                    if (importedLen > 0 && tailSrc && tailAvail > 0 &&
                        (hdrFlags & Qwen4ExpBnb4Backend::kPdFlagHasDFlash2Draft) != 0) {
                        ok = model->dflash2->ImportPdDraftState(
                            device.context, *dflash2State, tailSrc, tailAvail, importedLen);
                    }
                    if (ok) {
                        dflash2Valid = true;
                    } else {
                        model->dflash2->RestoreSnapshot(device.context, *dflash2State, 0, false);
                        model->dflash2->SyncDraftQueue();
                        dflash2Valid = false;
                    }
                } else if (dflash2State) {
                    dflash2State->Reset();
                    dflash2Valid = false;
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
                device.RecordFaultNoThrow("Unknown Qwen4Exp state import failure");
                device.DrainNoThrow();
                throw Error(ErrorCode::RuntimeFault, device.FaultMessage());
            }
        }
    }

    VisionEncodeResult EncodeVisionImages(const std::vector<std::string>& imagePaths) override {
        if constexpr (!std::is_same_v<Backend, Qwen35HybridBackend> &&
                      !std::is_same_v<Backend, Qwen4ExpBnb4Backend>) {
            (void)imagePaths;
            throw Error(ErrorCode::UnsupportedModel, "Model does not support vision inputs");
        } else {
            auto& device = *model->device;
            DeviceState::LifecycleLock lock(device);
            device.CheckUsable();
            if (!model->visionEnabled || !model->visionEncoder || !model->visionEncoder->ready() ||
                model->visionImageTokenId < 0) {
                throw Error(ErrorCode::UnsupportedModel, "Loaded model does not have an active vision encoder");
            }
            const int hiddenSize = model->visionEncoder->out_hidden_size();
            if (hiddenSize <= 0) {
                throw Error(ErrorCode::RuntimeFault, "Vision encoder reported invalid output hidden size");
            }
            std::vector<VisionSegmentMeta> segments;
            segments.reserve(imagePaths.size());
            std::vector<sycl::ext::oneapi::bfloat16> flatEmbeddings;
            try {
                for (const auto& path : imagePaths) {
                    aila::vision::VisionEncodeResult encoded;
                    std::string err;
                    if (!model->visionEncoder->encode_image(path, encoded, &err)) {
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
            return {model->visionImageTokenId, std::move(segments)};
        }
    }

    void ApplyVisionPrompt(const std::vector<int>& promptIds) override {
        if constexpr (!std::is_same_v<Backend, Qwen35HybridBackend> &&
                      !std::is_same_v<Backend, Qwen4ExpBnb4Backend>) {
            (void)promptIds;
            throw Error(ErrorCode::UnsupportedModel, "Model does not support vision inputs");
        } else {
            auto& device = *model->device;
            DeviceState::LifecycleLock lock(device);
            device.CheckUsable();
            if (!model->visionEnabled || model->visionImageTokenId < 0) {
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
            const int imagePadId = model->visionImageTokenId;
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
                ModelBackend().SetEmbeddingOverrides(*cache, imagePositions,
                                                     pendingVisionEmbeddings, pendingVisionHiddenSize);
                ModelBackend().SetMropePositions(device.context, *cache, posT, posH, posW, textPosDelta);
                appliedVisionSpans = std::move(newSpans);
                // Keep the draft synchronized with the actual target hidden rows.
                // Its proposals use a separate text-only cache. Only the target
                // sees vision overrides and verifies proposals with shifted RoPE.
                // A failed snapshot restore remains invalid (single-row L0).
                if constexpr (std::is_same_v<Backend, Qwen4ExpBnb4Backend>) {
                    if (mtpState && (!cache->VisionTextReplayEnabled() || mtpState->length != curLen)) {
                        mtpState->valid = false;
                    }
                }
            } catch (const aila::memory::AllocationLimitExceeded& error) {
                if (curLen > 0 && !appliedVisionSpans.empty()) {
                    ModelBackend().Reset(*cache);
                    appliedVisionSpans.clear();
                } else {
                    ModelBackend().ClearEmbeddingOverrides(*cache);
                    ModelBackend().ClearMropePositions(*cache);
                }
                device.DrainNoThrow();
                device.CheckUsable();
                throw Error(ErrorCode::ResourceLimit, error.what());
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
            restored = ModelBackend().Truncate(*cache, length);
            if constexpr (std::is_same_v<Backend, Qwen35HybridBackend> ||
                          std::is_same_v<Backend, Qwen4ExpBnb4Backend>) {
                // Never leave a restored checkpoint stranded in the middle of an image span.
                while (restored > 0) {
                    bool adjusted = false;
                    for (const auto& span : appliedVisionSpans) {
                        if (restored > span.startPos && restored < span.startPos + span.tokenCount) {
                            const int nextRestored = ModelBackend().Truncate(*cache, span.startPos);
                            if (nextRestored >= restored) {
                                restored = ModelBackend().Truncate(*cache, 0);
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
                        ModelBackend().ClearEmbeddingOverrides(*cache);
                        ModelBackend().ClearMropePositions(*cache);
                    }
                } else if (removedAny) {
                    int newDelta = 0;
                    for (const auto& span : appliedVisionSpans) {
                        newDelta += std::max({span.gridT, span.gridH, span.gridW}) - span.tokenCount;
                    }
                    ModelBackend().TrimVisionStateToLength(*cache, restored, newDelta);
                }
            }
        });
        if (model->mtp && mtpState) {
            model->mtp->RestoreSnapshot(*mtpState, restored);
        }
        if (model->dflash2 && dflash2State) {
            const bool restoredOk = model->dflash2->RestoreSnapshot(
                model->device->context, *dflash2State, restored, dflash2Valid);
            dflash2Valid = (restored > 0) && restoredOk;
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

    // Prompt-phase entry point. ForwardImpl defers TrimDecodeRuntimeBuffers
    // until after MTP AfterForward reads target.buf_.hidden4.
    ExecutionResult ForwardPrefill(const std::vector<int>& tokenIds,
                                   const SamplingInput* sampling,
                                   bool captureLogits,
                                   int prefillRemaining,
                                   const int* nextTokens, int nextCount) override {
        // Capture a snapshot at (promptEnd - 1) on the final prefill slice so
        // repeating the exact same prompt (HttpServer caps LCP at prompt.size() - 1)
        // hits the cached prefix instead of resetting to 0 or an earlier step.
        if constexpr (std::is_same_v<Backend, Qwen4ExpBnb4Backend> ||
                      std::is_same_v<Backend, Qwen35HybridBackend>) {
            if (prefillRemaining == 0 && tokenIds.size() >= 2 &&
                model->options.maxRecurrentSnapshots != 0 &&
                !(sampling && sampling->legacyPrefillLogits)) {
                const std::vector<int> prefix(tokenIds.begin(), tokenIds.end() - 1);
                const int lastToken = tokenIds.back();
                (void)ForwardImpl(prefix, nullptr, false, 1, &lastToken, 1,
                                  /*allowSnapshot=*/true, /*forceSnapshot=*/true);
                bool allowFinalSnapshot = true;
                if constexpr (std::is_same_v<Backend, Qwen4ExpBnb4Backend>) {
                    allowFinalSnapshot = cache->snapshot_slots_for_testing().size() >= 2;
                } else {
                    allowFinalSnapshot = cache->MaxSnapshots() >= 2;
                }
                return ForwardImpl(std::vector<int>{lastToken}, sampling, captureLogits,
                                   0, nullptr, 0, allowFinalSnapshot, /*forceSnapshot=*/false);
            }
        }
        return ForwardImpl(tokenIds, sampling, captureLogits, prefillRemaining, nextTokens, nextCount,
                           /*allowSnapshot=*/true, /*forceSnapshot=*/false);
    }

private:
    // B4-6 opt-in boundary dump: fingerprints the live session state (and the
    // MTP draft when one is loaded) so a T1 run and an MTP run can be compared
    // through the worker log. Purely diagnostic: inert unless
    // AILA_Q4E_MTP_BOUNDARY_DUMP is set, and it never touches device state.
    void LogSessionBoundary(Context& context, const char* phase, int count,
                            int prefillRemaining, int sampledToken) {
        static const bool enabled = aila::env::read_flag("AILA_Q4E_MTP_BOUNDARY_DUMP", false);
        if (!enabled) return;
        if constexpr (!std::is_same_v<Backend, Qwen4ExpBnb4Backend>) return;
        else {
            const int position = cache->CurrentLength();
            const auto digest = aila::q4ediag::DigestSession(context, *cache);
            std::string draft = "none";
            if (model->mtp && mtpState)
                draft = aila::q4ediag::DescribeMtpState(context, *mtpState, position);
            uint64_t slots = 0, routeQueries = 0, hits = 0, misses = 0;
            const auto& adaptive = ModelBackend().adaptive_cache();
            if (adaptive.IsAllocated()) {
                slots = aila::q4ediag::DigestBytes(1469598103934665603ull, adaptive.HostSlotTable(),
                    size_t(adaptive.NumLayers()) * size_t(adaptive.NumExpertsPerLayer()) * sizeof(int32_t));
                const auto& stats = adaptive.Stats();
                routeQueries = stats.route_queries;
                hits = stats.cache_hits;
                misses = stats.cache_misses;
            }
            const std::string sessionText = aila::q4ediag::DescribeSession(digest);
            AILA_LOG_INFO("[Q4E BND] phase=%s pos=%d n=%d rem=%d mtp=%d mtpLen=%d mtpValid=%d next=%d "
                          "slots=%s rq=%llu hits=%llu miss=%llu draft=%s %s",
                phase, position, count, prefillRemaining, model->mtp ? 1 : 0,
                mtpState ? mtpState->length : -1, (mtpState && mtpState->valid) ? 1 : 0, sampledToken,
                aila::q4ediag::Hex(slots).c_str(),
                static_cast<unsigned long long>(routeQueries),
                static_cast<unsigned long long>(hits),
                static_cast<unsigned long long>(misses),
                draft.c_str(), sessionText.c_str());
            // Per-layer hashes need their own lines: a single AILA_LOG_INFO
            // message is truncated near 1 KiB.
            AILA_LOG_INFO("[Q4E BNDL] phase=%s pos=%d layer=kv %s", phase, position,
                          aila::q4ediag::DescribeLayerList(digest.kvLayers).c_str());
            AILA_LOG_INFO("[Q4E BNDL] phase=%s pos=%d layer=gdn %s", phase, position,
                          aila::q4ediag::DescribeLayerList(digest.gdnLayers).c_str());
        }
    }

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
        static const bool workSummary = std::is_same_v<Backend, Qwen4ExpBnb4Backend> &&
            aila::env::read_flag("AILA_Q4E_WORK_SUMMARY", false);
        using WorkClock = std::chrono::steady_clock;
        const auto workStart = workSummary ? WorkClock::now() : WorkClock::time_point{};
        auto fields = TraceFields();
        fields.tokenCount = static_cast<int64_t>(tokenIds.size());
        fields.position = cache->CurrentLength();
        // This labels the backend kernel path; a one-token prompt also uses decode.
        fields.phase = tokenIds.size() == 1 ? ExecutionPhase::Decode : ExecutionPhase::Prefill;
        ExecutionScope stage(device.trace.get(), ExecutionStage::Forward, fields);
        try {
            EnsureGpuResidentAndEvictIdlePeersLocked();
            LogSessionBoundary(context, "pre", static_cast<int>(tokenIds.size()), prefillRemaining, -1);
            slot.Ensure(context, tokenIds.size());
            bool skippedTokenIdH2D = false;
            if constexpr (std::is_same_v<Backend, Qwen35HybridBackend>) {
                const bool legacyPrefill = sampling && sampling->legacyPrefillLogits;
                if (!legacyPrefill && tokenIds.size() == 1 &&
                    ModelBackend().PrepareDecodeGraph(context, *cache)) {
                    skippedTokenIdH2D = true;
                }
            }
            if (!skippedTokenIdH2D) {
                context.memcpy_h2d_async(slot.tokenIds.data(), tokenIds.data(),
                                         tokenIds.size() * sizeof(int));
            }
            Tensor* forwardedLogits = nullptr;
            const auto backendStart = workSummary ? WorkClock::now() : WorkClock::time_point{};
            const int dflash2StartPos = cache->CurrentLength();
            bool dflash2Captured = false;
            struct DFlash2CaptureGuard {
                aila::DFlash2Runtime* rt = nullptr;
                Backend* b = nullptr;
                ~DFlash2CaptureGuard() {
                    if (rt && b) {
                        if constexpr (std::is_same_v<Backend, Qwen4ExpBnb4Backend> ||
                                      std::is_same_v<Backend, Qwen35HybridBackend> ||
                                      std::is_same_v<Backend, MuseGlimmerBackend>) {
                            rt->EndAuxCapture(*b);
                        }
                    }
                }
            } dflash2Guard{};
            if constexpr (std::is_same_v<Backend, Qwen4ExpBnb4Backend> ||
                          std::is_same_v<Backend, Qwen35HybridBackend> ||
                          std::is_same_v<Backend, MuseGlimmerBackend>) {
                SyncPendingAuxL0();
                if (model->dflash2 && dflash2State) {
                    bool visionActive = false;
                    if constexpr (std::is_same_v<Backend, Qwen4ExpBnb4Backend>) {
                        visionActive = cache->HasVisionOrMrope();
                    } else if constexpr (std::is_same_v<Backend, Qwen35HybridBackend>) {
                        visionActive = !appliedVisionSpans.empty();
                    }
                    const bool contiguous = (dflash2StartPos == 0) ||
                        (dflash2Valid && dflash2State->prefix_len == dflash2StartPos);
                    if (!visionActive && contiguous && !(sampling && sampling->legacyPrefillLogits)) {
                        model->dflash2->BeginAuxCapture(context, ModelBackend(), static_cast<int>(tokenIds.size()));
                        dflash2Guard.rt = model->dflash2.get();
                        dflash2Guard.b = &ModelBackend();
                        dflash2Captured = true;
                    }
                }
            }
            {
                ExecutionScope submitted(device.trace.get(), ExecutionStage::BackendForward);
                if constexpr (std::is_same_v<Backend, Qwen35HybridBackend> ||
                              std::is_same_v<Backend, Qwen4ExpBnb4Backend>) {
                    if (sampling && sampling->legacyPrefillLogits) {
                        // The old Hybrid ABI samples row zero from its multi-row
                        // continuation output. Keep that compatibility choice
                        // local to the request; explicit ForwardLogits and new
                        // API defaults continue to return the last valid row.
                        forwardedLogits = &ModelBackend().ForwardLegacyLogits(
                            context, *cache, slot.tokenIds.data_as<int>(),
                            static_cast<int>(tokenIds.size()));
                    }
                }
                if (!forwardedLogits) {
                    if constexpr (std::is_same_v<Backend, Qwen4ExpBnb4Backend>) {
                        ForwardOptions options;
                        if (!allowSnapshot) {
                            options.snapshot_policy = SnapshotPolicy::None;
                        }
                        options.capture_snapshot = forceSnapshot;
                        // Intermediate prompt chunks and the final pending
                        // token only update state; their LM head is never read.
                        options.need_logits = sampling != nullptr || captureLogits;
                        options.prefill_remaining = prefillRemaining;
                        options.defer_decode_trim = ((model->mtp != nullptr || model->dflash2 != nullptr) && prefillRemaining == 0);
                        // The ids are still in this std::vector, so the host
                        // embedding gather needs no device readback.
                        options.host_token_ids = tokenIds.data();
                        const bool hasBannedTokens = sampling && sampling->bannedTokenIds && !sampling->bannedTokenIds->empty();
                        options.skip_logits_d2d_if_l0_argmax =
                            (tokenIds.size() == 1 && sampling != nullptr &&
                             !sampling->config.do_sample && !hasBannedTokens && !captureLogits);
                        if (prefillRemaining >= 0) {
                            options.next_prefill_tokens = nextTokens;
                            options.next_prefill_count = nextCount;
                        }
                        struct PpMtpHookGuard {
                            Qwen4ExpBnb4Backend* b = nullptr;
                            ~PpMtpHookGuard() { if (b) b->SetPpTailHidden4Hook({}); }
                        } ppMtpGuard{};
                        if (model->mtp && mtpState && ModelBackend().is_pipeline_head() &&
                            mtpState->valid && mtpState->length == cache->CurrentLength() &&
                            cache->CurrentLength() + static_cast<int>(tokenIds.size()) <= model->mtp->Capacity() &&
                            tokenIds.size() > 1) {
                            const int mtpBaseStart = cache->CurrentLength();
                            const int* mtpToks = tokenIds.data();
                            const int mtpTotal = static_cast<int>(tokenIds.size());
                            ModelBackend().SetPpTailHidden4Hook(
                                [this, mtpBaseStart, mtpToks, mtpTotal](int chunkOff, int chunkLen, bool isLast) {
                                    model->mtp->ConsumePipelinedPrefillChunk(
                                        *mtpState, mtpBaseStart, mtpToks, mtpTotal, chunkOff, chunkLen, isLast);
                                });
                            ppMtpGuard.b = &ModelBackend();
                        }
                        forwardedLogits = &ModelBackend().Forward(context, *cache,
                            slot.tokenIds.data_as<int>(), static_cast<int>(tokenIds.size()), options);
                    } else if constexpr (std::is_same_v<Backend, Qwen35HybridBackend>) {
                        ForwardOptions options;
                        if (!allowSnapshot) {
                            options.snapshot_policy = SnapshotPolicy::None;
                        }
                        options.capture_snapshot = forceSnapshot;
                        options.host_token_ids = tokenIds.data();
                        forwardedLogits = &ModelBackend().Forward(
                            context, *cache, slot.tokenIds.data_as<int>(),
                            static_cast<int>(tokenIds.size()), options);
                    } else if constexpr (std::is_same_v<Backend, Qwen3Backend>) {
                        ForwardOptions options;
                        options.host_token_ids = tokenIds.data();
                        forwardedLogits = &ModelBackend().Forward(
                            context, *cache, slot.tokenIds.data_as<int>(),
                            static_cast<int>(tokenIds.size()), options);
                    } else if constexpr (std::is_same_v<Backend, MuseGlimmerBackend> ||
                                         std::is_same_v<Backend, MistralLarge5Backend>) {
                        ForwardOptions options;
                        options.need_logits = (sampling != nullptr || captureLogits);
                        options.host_token_ids = tokenIds.data();
                        forwardedLogits = &ModelBackend().Forward(
                            context, *cache, slot.tokenIds.data_as<int>(),
                            static_cast<int>(tokenIds.size()), options);
                    } else {
                        forwardedLogits = &ModelBackend().Forward(
                            context, *cache, slot.tokenIds.data_as<int>(),
                            static_cast<int>(tokenIds.size()));
                    }
                }
                submitted.Complete(); // Host return, not proof that the GPU finished.
            }
            Tensor& logits = *forwardedLogits;
            const auto backendEnd = workSummary ? WorkClock::now() : WorkClock::time_point{};

            auto result = ReadOutput(logits, sampling, captureLogits);
            const auto sampleEnd = workSummary ? WorkClock::now() : WorkClock::time_point{};
            if (model->dflash2 && dflash2State) {
                if (dflash2Captured) {
                    if (dflash2StartPos == 0) dflash2State->Reset();
                    model->dflash2->CommitAuxCapture(context, *dflash2State, dflash2StartPos,
                                                     static_cast<int>(tokenIds.size()));
                    dflash2Valid = true;
                    if constexpr (std::is_same_v<Backend, Qwen4ExpBnb4Backend>) {
                        if (cache->HasSnapshotAt(dflash2State->prefix_len)) {
                            model->dflash2->SaveSnapshot(context, *dflash2State);
                        }
                    }
                } else {
                    dflash2Valid = false;
                }
            }
            if (model->mtp) {
                model->mtp->AfterForward(*mtpState,
                    cache->CurrentLength() - static_cast<int>(tokenIds.size()), tokenIds);
                if constexpr (std::is_same_v<Backend, Qwen4ExpBnb4Backend>) {
                    if (mtpState->valid && cache->HasSnapshotAt(mtpState->length)) {
                        model->mtp->SaveSnapshot(*mtpState);
                    }
                }
            }
            if constexpr (std::is_same_v<Backend, Qwen4ExpBnb4Backend>) {
                if ((model->mtp || model->dflash2) && prefillRemaining == 0) {
                    ModelBackend().TrimDecodeRuntimeBuffers(context);
                }
            }
            // No device work may still refer to borrowed input or mutable
            // bindings when the caller destroys/switches the session.
            // ReadOutput already drained the in-order queue via synchronous
            // memcpy_d2h whenever sampling or logits capture was requested.
            if (model->mtp) {
                model->mtp->SyncDraftQueue();
            }
            if (model->dflash2) {
                model->dflash2->SyncDraftQueue();
            }
            if (model->mtp || model->dflash2 || (!sampling && !captureLogits)) {
                context.synchronize();
            }
            LogSessionBoundary(context, "post", static_cast<int>(tokenIds.size()), prefillRemaining,
                               result.tokenId);
            if (workSummary) {
                const auto end = WorkClock::now();
                const auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b-a).count(); };
                AILA_LOG_INFO("[Q4E ForwardWall] pos=%d count=%d remaining=%d sample=%d total_ms=%.6f prepare_ms=%.6f backend_ms=%.6f sample_ms=%.6f drain_ms=%.6f",
                    cache->CurrentLength()-int(tokenIds.size()), int(tokenIds.size()), prefillRemaining, int(sampling!=nullptr),
                    ms(workStart,end), ms(workStart,backendStart), ms(backendStart,backendEnd), ms(backendEnd,sampleEnd), ms(sampleEnd,end));
            }
            stage.Complete();
            device.CheckUsable();
            return result;
        } catch (const aila::memory::AllocationLimitExceeded& error) {
            // A policy rejection is local. Earlier layers may already have
            // updated this session, so drain and reset it before publishing the
            // error; another session's state and the device domain stay usable.
            device.DrainNoThrow();
            device.CheckUsable();
            {
                ExecutionScope reset(device.trace.get(), ExecutionStage::SessionReset, TraceFields());
                appliedVisionSpans.clear();
                MutateCache([&] { ModelBackend().Reset(*cache); });
                reset.Complete();
            }
            throw Error(ErrorCode::ResourceLimit, error.what());
        } catch (const std::exception& e) {
            // The record has fixed storage: preserve the first failure before
            // draining borrowed host input and allocating an Error message.
            device.RecordFaultNoThrow(e.what());
            device.DrainNoThrow();
            throw Error(ErrorCode::RuntimeFault, device.FaultMessage());
        } catch (...) {
            device.RecordFaultNoThrow("Unknown device execution failure");
            device.DrainNoThrow();
            throw Error(ErrorCode::RuntimeFault, device.FaultMessage());
        }
    }

public:

    bool SupportsPipelinePingPong() const noexcept override {
        if constexpr (std::is_same_v<Backend, Qwen4ExpBnb4Backend>) {
            static const bool s_pingpong = aila::env::read_flag("AILA_PP_PINGPONG", true);
            return s_pingpong && ModelBackend().SupportsPipelinePingPong();
        } else {
            return false;
        }
    }

    bool SupportsPipelineSpecPingPong() const noexcept override {
        if constexpr (std::is_same_v<Backend, Qwen4ExpBnb4Backend>) {
            static const bool s_spec_pp = aila::env::read_flag("AILA_PP_SPEC_PINGPONG", true);
            return s_spec_pp && ModelBackend().SupportsPipelinePingPong() &&
                   (model->dflash2 != nullptr || model->mtp != nullptr);
        } else {
            return false;
        }
    }

    bool IsSpecWindowValid() const noexcept override {
        if constexpr (!std::is_same_v<Backend, Qwen4ExpBnb4Backend>) {
            return false;
        } else {
            const int curLen = cache->PipelineTailLength();
            if (model->dflash2) {
                const int cap = model->options.maxSequenceLength;
                return dflash2State && dflash2Valid && dflash2State->prefix_len == curLen &&
                       curLen >= 1 && curLen + 2 <= cap && !cache->HasVisionOrMrope();
            }
            if (model->mtp) {
                return mtpState && mtpState->valid && mtpState->length == curLen &&
                       cache->CanReplayTextSuffix() &&
                       curLen >= 1 && curLen + 2 <= model->mtp->Capacity();
            }
            return false;
        }
    }

    struct SpecPingPongPool {
        std::shared_ptr<LoadedModelState> model;
        bool isDFlash2 = false;
        std::unordered_map<ModelSessionBackend*, aila::DFlash2SpecSessionCtx> dfCtxs;
        std::unordered_map<ModelSessionBackend*, Qwen4ExpMtpRuntime::SpecSessionCtx> mtpCtxs;
        std::array<aila::DFlash2PendingStage0Rollback, 2> pendingDfRb{};
        std::array<Qwen4ExpMtpRuntime::PendingStage0Rollback, 2> pendingMtpRb{};
        std::array<int, 2> inflightChunk{0, 0};

        void FlushAllStage0Rollbacks() noexcept {
            if constexpr (std::is_same_v<Backend, Qwen4ExpBnb4Backend>) {
                if (isDFlash2 && model && model->dflash2) {
                    for (uint32_t s = 0; s < 2; ++s) {
                        if (pendingDfRb[s].valid) {
                            try { model->dflash2->FlushQwen4ExpSpecStage0Rollback(s, pendingDfRb[s]); } catch (...) {}
                            pendingDfRb[s].valid = false;
                        }
                    }
                } else if (!isDFlash2 && model && model->mtp) {
                    for (uint32_t s = 0; s < 2; ++s) {
                        if (pendingMtpRb[s].valid) {
                            try { model->mtp->FlushSpecStage0Rollback(s, pendingMtpRb[s]); } catch (...) {}
                            pendingMtpRb[s].valid = false;
                        }
                    }
                }
            }
        }

        ~SpecPingPongPool() {
            FlushAllStage0Rollbacks();
        }
    };

    std::shared_ptr<void> BeginPipelineSpecPingPong(
        const std::vector<SessionBackend*>& members) override {
        if constexpr (!std::is_same_v<Backend, Qwen4ExpBnb4Backend>) {
            (void)members;
            throw Error(ErrorCode::UnsupportedModel, "Model does not support PP spec ping-pong");
        } else {
            if (!SupportsPipelineSpecPingPong()) {
                throw Error(ErrorCode::UnsupportedModel, "Qwen4Exp PP spec ping-pong is not enabled");
            }
            auto& device = *model->device;
            DeviceState::StepLock lock(device);
            device.CheckUsable();
            auto pool = std::make_shared<SpecPingPongPool>();
            pool->model = model;
            pool->isDFlash2 = (model->dflash2 != nullptr);
            try {
                SyncPendingAuxL0();
                for (auto* b : members) {
                    auto* member = dynamic_cast<ModelSessionBackend*>(b);
                    if (!member || member->model.get() != model.get()) {
                        throw Error(ErrorCode::InvalidArgument, "PP spec ping-pong member belongs to another model");
                    }
                    member->EnsureGpuResidentAndEvictIdlePeersLocked();
                    if (pool->isDFlash2) {
                        pool->dfCtxs[member] = aila::DFlash2SpecSessionCtx{};
                    } else {
                        pool->mtpCtxs[member] = Qwen4ExpMtpRuntime::SpecSessionCtx{};
                    }
                }
            } catch (const Error&) {
                throw;
            } catch (const std::exception& error) {
                device.RecordFaultNoThrow(error.what()); device.DrainNoThrow();
                throw Error(ErrorCode::RuntimeFault, device.FaultMessage());
            } catch (...) {
                device.RecordFaultNoThrow("Unknown PP spec ping-pong init failure"); device.DrainNoThrow();
                throw Error(ErrorCode::RuntimeFault, device.FaultMessage());
            }
            return pool;
        }
    }

    std::optional<DecodeWindowResult> ExecutePipelineSpecPingPongBeat(
        void* poolHandle,
        const BackendSpecPingPongInput* stage0In, uint32_t stage0Slot,
        const BackendSpecPingPongInput* tailIn, uint32_t tailSlot,
        const std::vector<BackendSpecPingPongInput>& preludeDrafts) override {
        if constexpr (!std::is_same_v<Backend, Qwen4ExpBnb4Backend>) {
            (void)poolHandle; (void)stage0In; (void)stage0Slot; (void)tailIn; (void)tailSlot; (void)preludeDrafts;
            throw Error(ErrorCode::UnsupportedModel, "Model does not support PP spec ping-pong");
        } else {
            auto* pool = static_cast<SpecPingPongPool*>(poolHandle);
            if (!pool || pool->model.get() != model.get()) {
                throw Error(ErrorCode::InvalidArgument, "Invalid PP spec ping-pong pool handle");
            }
            auto toMember = [&](const BackendSpecPingPongInput* in) -> ModelSessionBackend* {
                if (!in || !in->backend) return nullptr;
                auto* m = dynamic_cast<ModelSessionBackend*>(in->backend);
                if (!m || m->model.get() != model.get()) {
                    throw Error(ErrorCode::InvalidArgument, "PP spec ping-pong session belongs to another model");
                }
                return m;
            };
            ModelSessionBackend* s0Member = toMember(stage0In);
            ModelSessionBackend* tailMember = toMember(tailIn);
            std::vector<std::pair<ModelSessionBackend*, const BackendSpecPingPongInput*>> pdMembers;
            pdMembers.reserve(preludeDrafts.size());
            for (const auto& pd : preludeDrafts) {
                if (auto* m = toMember(&pd)) pdMembers.emplace_back(m, &pd);
            }

            aila::ScopedLogDeferral deferLogs;
            auto& device = *model->device;
            DeviceState::StepLock lock(device);
            device.CheckUsable();

            auto buildDfSample = [&](const SamplingInput* sampling, aila::DFlash2DraftSamplingParams& out) -> const aila::DFlash2DraftSamplingParams* {
                if (!sampling) return nullptr;
                const bool hasSample = sampling->config.do_sample;
                const bool canSample = hasSample &&
                    !sampling->config.has_penalties() &&
                    !sampling->forceHost &&
                    ops::can_use_device_sampling(VocabSize(), sampling->config);
                out = aila::DFlash2DraftSamplingParams{};
                out.do_sample = canSample;
                out.inv_temperature = canSample ? (1.0f / std::max(sampling->config.temperature, 1e-6f)) : 1.0f;
                out.top_k = canSample ? sampling->config.top_k : 0;
                out.top_p = canSample ? std::clamp(sampling->config.top_p, 1e-6f, 1.0f) : 1.0f;
                out.banned_tokens = (sampling->bannedTokenIds && !sampling->bannedTokenIds->empty())
                    ? sampling->bannedTokenIds : nullptr;
                out.rng = canSample ? &sampling->rng : nullptr;
                return (out.do_sample || out.banned_tokens) ? &out : nullptr;
            };

            try {
                // Case D: Flush-only cleanup
                if (!s0Member && !tailMember) {
                    pool->FlushAllStage0Rollbacks();
                    return std::nullopt;
                }

                if (pool->isDFlash2) {
                    auto& df = *model->dflash2;
                    const int cap = model->options.maxSequenceLength;
                    const int B = df.Config().block_size;

                    // Ensure s0Member has a draft before starting Stage 0
                    int s0Chunk = 0;
                    if (s0Member) {
                        auto& s0Ctx = pool->dfCtxs[s0Member];
                        if (!s0Ctx.has_draft) {
                            aila::DFlash2DraftSamplingParams dfSamp{};
                            const auto* dfSampPtr = buildDfSample(stage0In->sampling, dfSamp);
                            df.DraftQwen4ExpSpecPingPong(
                                ModelBackend(), *s0Member->cache, *s0Member->dflash2State,
                                stage0In->pendingToken, dfSampPtr, s0Ctx);
                        }
                        const bool s0Sample = stage0In->sampling && stage0In->sampling->config.do_sample;
                        const int curLen = s0Member->cache->PipelineTailLength();
                        const int maxEmit = std::min(stage0In->maxEmitTokens, std::max(0, cap - curLen));
                        s0Chunk = df.ChooseQwen4ExpVerifyChunk(s0Ctx, maxEmit, s0Sample);
                        if (s0Chunk < 2) s0Chunk = 2;
                        pool->inflightChunk[stage0Slot] = s0Chunk;
                    }

                    std::optional<DecodeWindowResult> tailResult;
                    auto runTailFn = [&]() {
                        if (tailMember) {
                            auto& tailCtx = pool->dfCtxs[tailMember];
                            const int tailChunk = pool->inflightChunk[tailSlot];
                            aila::DFlash2DraftSamplingParams dfSamp{}, nextDfSamp{};
                            const auto* dfSampPtr = buildDfSample(tailIn->sampling, dfSamp);
                            const auto* nextDfSampPtr = buildDfSample(tailIn->nextSampling, nextDfSamp);
                            const int curLen = tailMember->cache->PipelineTailLength();
                            const int effMaxEmit = std::min(tailIn->maxEmitTokens, std::min(B, std::max(0, cap - curLen)));
                            const auto isStop = [&](int32_t tok) {
                                return tailIn->acceptToken ? !tailIn->acceptToken(static_cast<int>(tok)) : false;
                            };
                            aila::DFlash2PendingStage0Rollback outRb{};
                            const auto step = df.RunQwen4ExpSpecStageTailAndDraft(
                                ModelBackend(), tailCtx, tailChunk, tailSlot, effMaxEmit, isStop, dfSampPtr,
                                outRb, tailIn->draftNextIfContinuing, nextDfSampPtr);
                            pool->pendingDfRb[tailSlot] = outRb;
                            if (!step.emitted_tokens.empty()) {
                                const int m = static_cast<int>(step.emitted_tokens.size());
                                DecodeWindowResult r{};
                                r.tokenId = step.emitted_tokens[0];
                                if (m >= 2) {
                                    r.bonusTokenId = step.emitted_tokens[1];
                                    r.firstTokenCached = true;
                                    r.extraBonusCount = m - 2;
                                    for (int i = 0; i < r.extraBonusCount; ++i) {
                                        r.extraBonusTokenIds[static_cast<size_t>(i)] =
                                            step.emitted_tokens[static_cast<size_t>(2 + i)];
                                    }
                                }
                                r.consumedInputs = m;
                                r.cacheLength = tailMember->cache->PipelineTailLength();
                                tailResult = r;
                            }
                        } else {
                            for (const auto& [m, pd] : pdMembers) {
                                auto& pCtx = pool->dfCtxs[m];
                                if (!pCtx.has_draft) {
                                    aila::DFlash2DraftSamplingParams dfSamp{};
                                    const auto* dfSampPtr = buildDfSample(pd->sampling, dfSamp);
                                    df.DraftQwen4ExpSpecPingPong(
                                        ModelBackend(), *m->cache, *m->dflash2State,
                                        pd->pendingToken, dfSampPtr, pCtx);
                                }
                            }
                        }
                    };

                    const bool runTailWorker = (tailMember != nullptr || !pdMembers.empty());
                    if (runTailWorker && s0Member) {
                        ModelBackend().SubmitPipelineTailTask(runTailFn);
                        std::exception_ptr s0Err;
                        try {
                            auto& s0Ctx = pool->dfCtxs[s0Member];
                            df.RunQwen4ExpSpecStage0(
                                device.context, ModelBackend(), s0Ctx, s0Chunk, stage0Slot,
                                &pool->pendingDfRb[stage0Slot]);
                            pool->pendingDfRb[stage0Slot].valid = false;
                        } catch (...) {
                            s0Err = std::current_exception();
                        }
                        std::exception_ptr tailErr = ModelBackend().WaitPipelineTailTask();
                        if (s0Err) std::rethrow_exception(s0Err);
                        if (tailErr) std::rethrow_exception(tailErr);
                    } else if (s0Member) {
                        auto& s0Ctx = pool->dfCtxs[s0Member];
                        df.RunQwen4ExpSpecStage0(
                            device.context, ModelBackend(), s0Ctx, s0Chunk, stage0Slot,
                            &pool->pendingDfRb[stage0Slot]);
                        pool->pendingDfRb[stage0Slot].valid = false;
                    } else if (tailMember) {
                        // Epilogue drain on Tail GPU, then immediately flush all Stage 0 rollbacks!
                        ModelBackend().SubmitPipelineTailTask(runTailFn);
                        std::exception_ptr tailErr = ModelBackend().WaitPipelineTailTask();
                        pool->FlushAllStage0Rollbacks();
                        if (tailErr) std::rethrow_exception(tailErr);
                    }
                    return tailResult;
                } else {
                    // MTP PP-Spec-PingPong
                    auto& mtp = *model->mtp;
                    if (s0Member) {
                        auto& s0Ctx = pool->mtpCtxs[s0Member];
                        if (!s0Ctx.hasDraft) {
                            const int effW = stage0In->maxEmitTokens > 0
                                ? std::min(stage0In->maxEmitTokens, mtp.ConfiguredWidth())
                                : mtp.ConfiguredWidth();
                            mtp.DraftForSpecPingPong(
                                *s0Member->cache, *s0Member->mtpState,
                                stage0In->pendingToken, effW, stage0In->sampling, s0Ctx);
                        }
                    }

                    std::optional<DecodeWindowResult> tailResult;
                    auto runTailFn = [&]() {
                        if (tailMember) {
                            auto& tailCtx = pool->mtpCtxs[tailMember];
                            Qwen4ExpMtpRuntime::PendingStage0Rollback outRb{};
                            tailResult = mtp.RunSpecStageTailAndDraft(
                                *tailMember->cache, *tailMember->mtpState, tailCtx, tailSlot,
                                tailIn->acceptToken, tailIn->sampling, outRb,
                                tailIn->draftNextIfContinuing, tailIn->nextMaxEmitTokens, tailIn->nextSampling);
                            pool->pendingMtpRb[tailSlot] = outRb;
                        } else {
                            for (const auto& [m, pd] : pdMembers) {
                                auto& pCtx = pool->mtpCtxs[m];
                                if (!pCtx.hasDraft) {
                                    const int effW = pd->maxEmitTokens > 0
                                        ? std::min(pd->maxEmitTokens, mtp.ConfiguredWidth())
                                        : mtp.ConfiguredWidth();
                                    mtp.DraftForSpecPingPong(
                                        *m->cache, *m->mtpState,
                                        pd->pendingToken, effW, pd->sampling, pCtx);
                                }
                            }
                        }
                    };

                    const bool runTailWorker = (tailMember != nullptr || !pdMembers.empty());
                    if (runTailWorker && s0Member) {
                        ModelBackend().SubmitPipelineTailTask(runTailFn);
                        std::exception_ptr s0Err;
                        try {
                            auto& s0Ctx = pool->mtpCtxs[s0Member];
                            mtp.RunSpecStage0(*s0Member->cache, s0Ctx, stage0Slot, &pool->pendingMtpRb[stage0Slot]);
                            pool->pendingMtpRb[stage0Slot].valid = false;
                        } catch (...) {
                            s0Err = std::current_exception();
                        }
                        std::exception_ptr tailErr = ModelBackend().WaitPipelineTailTask();
                        if (s0Err) std::rethrow_exception(s0Err);
                        if (tailErr) std::rethrow_exception(tailErr);
                    } else if (s0Member) {
                        auto& s0Ctx = pool->mtpCtxs[s0Member];
                        mtp.RunSpecStage0(*s0Member->cache, s0Ctx, stage0Slot, &pool->pendingMtpRb[stage0Slot]);
                        pool->pendingMtpRb[stage0Slot].valid = false;
                    } else if (tailMember) {
                        ModelBackend().SubmitPipelineTailTask(runTailFn);
                        std::exception_ptr tailErr = ModelBackend().WaitPipelineTailTask();
                        pool->FlushAllStage0Rollbacks();
                        if (tailErr) std::rethrow_exception(tailErr);
                    }
                    return tailResult;
                }
            } catch (const Error&) {
                pool->FlushAllStage0Rollbacks();
                throw;
            } catch (const std::exception& error) {
                pool->FlushAllStage0Rollbacks();
                device.RecordFaultNoThrow(error.what()); device.DrainNoThrow();
                throw Error(ErrorCode::RuntimeFault, device.FaultMessage());
            } catch (...) {
                pool->FlushAllStage0Rollbacks();
                device.RecordFaultNoThrow("Unknown PP spec ping-pong execution failure"); device.DrainNoThrow();
                throw Error(ErrorCode::RuntimeFault, device.FaultMessage());
            }
        }
    }

    void ExecutePipelinePingPongStep(
        const std::vector<BackendDecodeInput>& stage0Rows, uint32_t stage0Slot,
        const std::vector<BackendDecodeInput>& tailRows, uint32_t tailSlot,
        std::vector<ExecutionResult>& tailResults) override {
        if constexpr (!std::is_same_v<Backend, Qwen4ExpBnb4Backend>) {
            (void)stage0Rows; (void)stage0Slot; (void)tailRows; (void)tailSlot; (void)tailResults;
            throw Error(ErrorCode::UnsupportedModel, "Model does not support PP ping-pong");
        } else {
            tailResults.clear();
            if (stage0Rows.empty() && tailRows.empty()) return;
            if (!ModelBackend().SupportsPipelinePingPong()) {
                throw Error(ErrorCode::UnsupportedModel, "Qwen4Exp PP ping-pong is not enabled");
            }
            std::vector<ModelSessionBackend*> stage0Members, tailMembers;
            std::vector<typename Backend::Session*> stage0Caches, tailCaches;
            std::vector<int> stage0Tokens;
            stage0Members.reserve(stage0Rows.size());
            stage0Caches.reserve(stage0Rows.size());
            stage0Tokens.reserve(stage0Rows.size());
            for (const auto& row : stage0Rows) {
                auto* member = dynamic_cast<ModelSessionBackend*>(row.backend);
                if (!member || member->model.get() != model.get()) {
                    throw Error(ErrorCode::InvalidArgument, "PP ping-pong stage0 session belongs to another model");
                }
                stage0Members.push_back(member);
                stage0Caches.push_back(member->cache.get());
                stage0Tokens.push_back(row.tokenId);
            }
            tailMembers.reserve(tailRows.size());
            tailCaches.reserve(tailRows.size());
            for (const auto& row : tailRows) {
                auto* member = dynamic_cast<ModelSessionBackend*>(row.backend);
                if (!member || member->model.get() != model.get()) {
                    throw Error(ErrorCode::InvalidArgument, "PP ping-pong tail session belongs to another model");
                }
                tailMembers.push_back(member);
                tailCaches.push_back(member->cache.get());
            }

            aila::ScopedLogDeferral deferLogs;
            auto& device = *model->device;
            DeviceState::StepLock lock(device);
            device.CheckUsable();
            auto& context = device.context;
            auto& slot = *model->workspace;
            auto& tailCtx = ModelBackend().PipelineTailContext();
            try {
                SyncPendingAuxL0();
                for (auto* member : stage0Members) member->EnsureGpuResidentAndEvictIdlePeersLocked();
                for (auto* member : tailMembers) member->EnsureGpuResidentAndEvictIdlePeersLocked();
                if (!stage0Rows.empty()) {
                    slot.Ensure(context, stage0Rows.size());
                }
                if (!tailRows.empty() && !model->tailSampledId.valid()) {
                    model->tailSampledId = Tensor::allocate(
                        tailCtx, {static_cast<int64_t>(MaxDecodeBatchSize)}, aila::DType::s32);
                }

                tailResults.resize(tailRows.size());
                const bool runTail = !tailRows.empty();
                const bool runStage0 = !stage0Rows.empty();

                auto run_tail_fn = [&]() {
                    int tailArgmaxRows = 0;
                    std::array<aurex::ArgmaxMarginResult, 4> tailArgmax{};
                    Tensor& tailLogits = ModelBackend().ForwardDecodeStageTail(
                        tailCaches, tailSlot, &tailArgmaxRows, &tailArgmax);
                    const size_t batchCount = tailRows.size();
                    bool allGreedyNoCapture = true;
                    for (size_t i = 0; i < batchCount; ++i) {
                        const auto* s = tailRows[i].sampling;
                        const bool hasBanned = s && s->bannedTokenIds && !s->bannedTokenIds->empty();
                        if (!s || s->config.do_sample || hasBanned || tailRows[i].captureLogits) {
                            allGreedyNoCapture = false;
                            break;
                        }
                    }
                    if (allGreedyNoCapture && tailArgmaxRows == static_cast<int>(batchCount)) {
                        for (size_t i = 0; i < batchCount; ++i) {
                            if (tailArgmax[i].nonfinite || tailArgmax[i].index < 0 ||
                                tailArgmax[i].index >= VocabSize()) {
                                throw std::runtime_error("PP ping-pong tail L0 argmax nonfinite/invalid");
                            }
                            tailResults[i].tokenId = tailArgmax[i].index;
                        }
                        return;
                    }
                    using bf16 = sycl::ext::oneapi::bfloat16;
                    std::array<bool, MaxDecodeBatchSize> deviceSampled{};
                    bool anyDeviceSampled = false;
                    for (size_t i = 0; i < batchCount; ++i) {
                        const auto* sampling = tailRows[i].sampling;
                        if (!sampling) continue;
                        if (!sampling->config.do_sample ||
                            (!sampling->forceHost && ops::can_use_device_sampling(VocabSize(), sampling->config))) {
                            Tensor rowLogits = Tensor::view(tailCtx,
                                tailLogits.data_as<bf16>() + i * static_cast<size_t>(VocabSize()),
                                {1, static_cast<int64_t>(VocabSize())}, tailLogits.dtype());
                            if (sampling->bannedTokenIds && !sampling->bannedTokenIds->empty()) {
                                ops::mask_banned_logits_bf16(tailCtx, rowLogits, 1, VocabSize(), *sampling->bannedTokenIds);
                            }
                            if (!sampling->config.do_sample) {
                                ops::argmax(tailCtx, rowLogits, VocabSize(), model->tailSampledId.data_as<int>() + i);
                            } else {
                                std::uniform_real_distribution<float> uniform(0.0f, 1.0f);
                                ops::sample_with_config_device(tailCtx, rowLogits, VocabSize(), sampling->config,
                                                               uniform(sampling->rng), model->tailSampledId.data_as<int>() + i);
                            }
                            deviceSampled[i] = true;
                            anyDeviceSampled = true;
                        }
                    }
                    bool queueDrained = false;
                    if (anyDeviceSampled) {
                        std::array<int, MaxDecodeBatchSize> sampledIds{};
                        tailCtx.memcpy_d2h(sampledIds.data(), model->tailSampledId.data(), batchCount * sizeof(int));
                        queueDrained = true;
                        for (size_t i = 0; i < batchCount; ++i) {
                            if (deviceSampled[i]) {
                                if (sampledIds[i] < 0 || sampledIds[i] >= VocabSize()) {
                                    Tensor rowLogits = Tensor::view(tailCtx,
                                        tailLogits.data_as<bf16>() + i * static_cast<size_t>(VocabSize()),
                                        {1, static_cast<int64_t>(VocabSize())}, tailLogits.dtype());
                                    ThrowNonfiniteSampledLogits(tailCtx, rowLogits, VocabSize(), -1,
                                                                "pp_tail_device_sample", sampledIds[i]);
                                }
                                tailResults[i].tokenId = sampledIds[i];
                            }
                        }
                    }
                    for (size_t i = 0; i < batchCount; ++i) {
                        const bool needHostSample = tailRows[i].sampling && !deviceSampled[i];
                        if (!needHostSample && !tailRows[i].captureLogits) continue;
                        Tensor rowLogits = Tensor::view(tailCtx,
                            tailLogits.data_as<bf16>() + i * static_cast<size_t>(VocabSize()),
                            {1, static_cast<int64_t>(VocabSize())}, tailLogits.dtype());
                        if (needHostSample) {
                            tailResults[i].tokenId = tailRows[i].sampling->tokenFrequencies
                                ? ops::sample_with_config(
                                    tailCtx, rowLogits, VocabSize(),
                                    tailRows[i].sampling->config, *tailRows[i].sampling->tokenFrequencies,
                                    tailRows[i].sampling->rng, tailRows[i].sampling->bannedTokenIds)
                                : ops::sample_with_config(
                                    tailCtx, rowLogits, VocabSize(),
                                    tailRows[i].sampling->config, tailRows[i].sampling->generatedIds,
                                    tailRows[i].sampling->rng, tailRows[i].sampling->bannedTokenIds);
                            if (tailResults[i].tokenId < 0 || tailResults[i].tokenId >= VocabSize()) {
                                ThrowNonfiniteSampledLogits(tailCtx, rowLogits, VocabSize(), -1,
                                                            "pp_tail_host_sample", tailResults[i].tokenId);
                            }
                            queueDrained = true;
                        }
                        if (tailRows[i].captureLogits) {
                            std::vector<bf16> hostLogits(static_cast<size_t>(VocabSize()));
                            tailCtx.memcpy_d2h(hostLogits.data(), rowLogits.data(), hostLogits.size() * sizeof(bf16));
                            tailResults[i].logits.resize(hostLogits.size());
                            std::transform(hostLogits.begin(), hostLogits.end(), tailResults[i].logits.begin(),
                                           [](bf16 v) { return static_cast<float>(v); });
                            queueDrained = true;
                        }
                    }
                    if (!queueDrained) {
                        tailCtx.synchronize();
                    }
                };

                if (runTail && runStage0) {
                    ModelBackend().SubmitPipelineTailTask(run_tail_fn);
                    std::exception_ptr stage0Err;
                    try {
                        ModelBackend().ForwardDecodeStage0(
                            context, stage0Caches, slot.tokenIds.data_as<int>(), stage0Tokens.data(), stage0Slot);
                    } catch (...) {
                        stage0Err = std::current_exception();
                    }
                    std::exception_ptr tailErr = ModelBackend().WaitPipelineTailTask();
                    if (stage0Err) std::rethrow_exception(stage0Err);
                    if (tailErr) std::rethrow_exception(tailErr);
                } else if (runTail) {
                    run_tail_fn();
                } else if (runStage0) {
                    ModelBackend().ForwardDecodeStage0(
                        context, stage0Caches, slot.tokenIds.data_as<int>(), stage0Tokens.data(), stage0Slot);
                }

                for (auto* member : stage0Members) {
                    if (member->mtpState) member->mtpState->valid = false;
                    member->dflash2Valid = false;
                }
                device.CheckUsable();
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
    }

    std::vector<ExecutionResult> ForwardDecodeBatch(
        const std::vector<BackendDecodeInput>& rows) override {
        if (rows.empty() || rows.size() > MaxDecodeBatchSize) {
            throw Error(ErrorCode::InvalidArgument, "Decode batch must contain between one and four rows");
        }
        if (rows.size() == 1 && rows[0].backend == this) {
            return {Forward({rows[0].tokenId}, rows[0].sampling, rows[0].captureLogits)};
        }
        if constexpr (std::is_same_v<Backend, MuseGlimmerBackend> ||
                      std::is_same_v<Backend, MistralLarge5Backend>) {
            throw Error(ErrorCode::UnsupportedModel, "Loaded model configuration does not support decode batching");
        } else {
        if (!DecodeBatchKey()) {
            throw Error(ErrorCode::UnsupportedModel, "Loaded model configuration does not support decode batching");
        }
        {
            std::vector<ModelSessionBackend*> members;
            std::vector<typename Backend::Session*> caches;
            std::vector<int> tokens;
            members.reserve(rows.size());
            caches.reserve(rows.size());
            tokens.reserve(rows.size());
            for (const auto& row : rows) {
                auto* member = dynamic_cast<ModelSessionBackend*>(row.backend);
                if (!member || member->model.get() != model.get() ||
                    std::find(members.begin(), members.end(), member) != members.end()) {
                    throw Error(ErrorCode::InvalidArgument, "Decode batch requires distinct sessions of the same loaded model");
                }
                if (row.tokenId < 0 || row.tokenId >= VocabSize() ||
                    member->cache->CurrentLength() >= member->Capacity()) {
                    throw Error(ErrorCode::InvalidArgument, "Invalid decode batch token or session capacity");
                }
                members.push_back(member);
                caches.push_back(member->cache.get());
                tokens.push_back(row.tokenId);
            }
            std::vector<ExecutionResult> results(rows.size());
            aila::ScopedLogDeferral deferLogs;
            auto& device = *model->device;
            DeviceState::StepLock lock(device);
            device.CheckUsable();
            auto& context = device.context;
            auto& slot = *model->workspace;
            ExecutionFields fields{model->traceModelId};
            fields.phase = ExecutionPhase::Decode;
            fields.tokenCount = static_cast<int64_t>(rows.size());
            ExecutionScope stage(device.trace.get(), ExecutionStage::DecodeBatch, fields);
            try {
                SyncPendingAuxL0();
                if constexpr (std::is_same_v<Backend, Qwen4ExpBnb4Backend>) {
                    for (auto* member : members) {
                        member->EnsureGpuResidentAndEvictIdlePeersLocked();
                    }
                }
                slot.Ensure(context, rows.size());
                if constexpr (!std::is_same_v<Backend, Qwen4ExpBnb4Backend>) {
                    context.memcpy_h2d_async(slot.tokenIds.data(), tokens.data(), tokens.size() * sizeof(int));
                }
                bool allGreedyNoCapturePre = rows.size() > 1;
                for (size_t i = 0; i < rows.size(); ++i) {
                    if (!rows[i].sampling || rows[i].sampling->config.do_sample || rows[i].captureLogits) {
                        allGreedyNoCapturePre = false;
                        break;
                    }
                }
                Tensor* logits = nullptr;
                {
                    ExecutionScope submitted(device.trace.get(), ExecutionStage::BackendForward);
                    if constexpr (std::is_same_v<Backend, Qwen4ExpBnb4Backend>) {
                        logits = &ModelBackend().ForwardDecodeBatch(
                            context, caches, slot.tokenIds.data_as<int>(), tokens.data(), allGreedyNoCapturePre);
                    } else if constexpr (std::is_same_v<Backend, Qwen35HybridBackend>) {
                        logits = &ModelBackend().ForwardDecodeBatch(context, caches, slot.tokenIds.data_as<int>(), tokens.data());
                    } else {
                        logits = &ModelBackend().ForwardDecodeBatch(context, caches, slot.tokenIds.data_as<int>());
                    }
                    submitted.Complete();
                }
                if constexpr (std::is_same_v<Backend, Qwen4ExpBnb4Backend>) {
                    for (auto* member : members) {
                        if (member->mtpState) member->mtpState->valid = false;
                        member->dflash2Valid = false;
                    }
                }
                if (!logits->valid() || logits->dtype() != aila::DType::bf16 ||
                    logits->ndim() != 2 || logits->shape(0) != static_cast<int64_t>(rows.size()) ||
                    logits->shape(1) != VocabSize()) {
                    throw std::runtime_error("Backend returned an invalid dense decode batch logits layout");
                }
                using bf16 = sycl::ext::oneapi::bfloat16;
                const size_t batchCount = rows.size();
                bool allGreedyNoCapture = batchCount > 1;
                for (size_t i = 0; i < batchCount; ++i) {
                    if (!rows[i].sampling || rows[i].sampling->config.do_sample || rows[i].captureLogits) {
                        allGreedyNoCapture = false;
                        break;
                    }
                }
                if (allGreedyNoCapture) {
                    auto batchSampleFields = fields;
                    ExecutionScope sampled(device.trace.get(), ExecutionStage::Sampling, batchSampleFields);
                    bool usedL0Argmax = false;
                    if constexpr (std::is_same_v<Backend, Qwen4ExpBnb4Backend>) {
                        std::array<int32_t, MaxDecodeBatchSize> l0Ids{};
                        if (ModelBackend().ConsumeLastL0ArgmaxRows(static_cast<int>(batchCount), l0Ids.data())) {
                            for (size_t i = 0; i < batchCount; ++i) results[i].tokenId = l0Ids[i];
                            usedL0Argmax = true;
                        }
                    } else if constexpr (std::is_same_v<Backend, Qwen35HybridBackend>) {
                        std::array<int32_t, MaxDecodeBatchSize> l0Ids{};
                        if (ModelBackend().ConsumeLastBatchGraphArgmax(static_cast<int>(batchCount), l0Ids.data())) {
                            for (size_t i = 0; i < batchCount; ++i) results[i].tokenId = l0Ids[i];
                            usedL0Argmax = true;
                        }
                    }
                    if (!usedL0Argmax) {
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
                    // Queue all device-side sampling rows back-to-back onto the in-order
                    // queue and read back their sampled IDs in a single D2H transfer
                    // instead of stalling the pipeline per row.
                    std::array<bool, MaxDecodeBatchSize> deviceSampled{};
                    bool anyDeviceSampled = false;
                    for (size_t i = 0; i < batchCount; ++i) {
                        const auto* sampling = rows[i].sampling;
                        if (!sampling) continue;
                        if (!sampling->config.do_sample ||
                            (!sampling->forceHost && ops::can_use_device_sampling(VocabSize(), sampling->config))) {
                            Tensor rowLogits = Tensor::view(context,
                                logits->template data_as<bf16>() + i * static_cast<size_t>(VocabSize()),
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
                                        logits->template data_as<bf16>() + i * static_cast<size_t>(VocabSize()),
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
                            logits->template data_as<bf16>() + i * static_cast<size_t>(VocabSize()),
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
                // A projection allocation can fail after some rows/layers updated
                // state. Reset every selected session only after the queue drains.
                // Nonmembers remain usable and keep their KV/recurrent history.
                device.DrainNoThrow();
                device.CheckUsable();
                for (auto* member : members) {
                    ExecutionScope reset(device.trace.get(), ExecutionStage::SessionReset, member->TraceFields());
                    member->MutateCache([&] { member->ModelBackend().Reset(*member->cache); });
                    reset.Complete();
                }
                device.CheckUsable();
                throw Error(ErrorCode::ResourceLimit, error.what());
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
        }
    }

private:
    ExecutionFields TraceFields() const noexcept { return {model->traceModelId, traceSessionId}; }
    Backend& ModelBackend() const { return static_cast<Backend&>(*model->backend); }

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
                if constexpr (std::is_same_v<Backend, MistralLarge5Backend>) {
                    int precomputed = -1;
                    if (!hasBanned &&
                        static_cast<MistralLarge5Backend*>(model->backend.get())->ConsumeLastL0Argmax(&precomputed)) {
                        result.tokenId = precomputed;
                    } else {
                        ops::argmax(context, logits, VocabSize(), slot.sampledId.data_as<int>());
                        context.memcpy_d2h(&result.tokenId, slot.sampledId.data(), sizeof(int));
                    }
                } else if constexpr (std::is_same_v<Backend, Qwen4ExpBnb4Backend>) {
                    int precomputed = -1;
                    if (!hasBanned &&
                        static_cast<Qwen4ExpBnb4Backend*>(model->backend.get())->ConsumeLastL0Argmax(&precomputed)) {
                        result.tokenId = precomputed;
                    } else {
                        ops::greedy_bf16(context, logits.data_as<sycl::ext::oneapi::bfloat16>(),
                            VocabSize(), slot.greedyPartials.data_as<ops::GreedyResult>(),
                            slot.greedyResult.data_as<ops::GreedyResult>());
                        ops::GreedyResult selected{};
                        context.memcpy_d2h(&selected, slot.greedyResult.data(), sizeof(selected));
                        if (selected.nonfinite || selected.index < 0 || selected.index >= VocabSize()) {
                            std::vector<uint16_t> rawBits(static_cast<size_t>(VocabSize()), 0);
                            bool d2hOk = true;
                            try {
                                context.memcpy_d2h(rawBits.data(), logits.data(), rawBits.size() * sizeof(uint16_t));
                            } catch (...) {
                                d2hOk = false;
                            }
                            char diag[512];
                            if (!d2hOk) {
                                std::snprintf(diag, sizeof(diag),
                                    "Qwen4Exp returned nonfinite or invalid greedy logits "
                                    "(nonfinite=%u idx=%d val=%g margin=%g pos=%d vocab=%d d2h_failed=1)",
                                    selected.nonfinite, selected.index, selected.value, ops::greedy_margin(selected),
                                    cache ? cache->CurrentLength() : -1, VocabSize());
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
                                    "Qwen4Exp returned nonfinite or invalid greedy logits "
                                    "(nonfinite=%u idx=%d val=%g margin=%g pos=%d vocab=%d nan=%zu +inf=%zu -inf=%zu finite=%zu min=%g max=%g bad=[%s])",
                                    selected.nonfinite, selected.index, selected.value, ops::greedy_margin(selected),
                                    cache ? cache->CurrentLength() : -1, VocabSize(),
                                    nanCount, posInfCount, negInfCount, finiteCount,
                                    finiteCount ? minFinite : 0.0f, finiteCount ? maxFinite : 0.0f,
                                    firstBad.c_str());
                            }
                            AILA_LOG_ERROR("[Q4E NonfiniteLogits] %s", diag);
                            throw std::runtime_error(diag);
                        }
                        result.tokenId = selected.index;
                    }
                } else {
                    int precomputed = 0;
                    if (context.consume_precomputed_argmax(logits.data(), VocabSize(), &precomputed)) {
                        result.tokenId = precomputed;
                    } else {
                        ops::argmax(context, logits, VocabSize(), slot.sampledId.data_as<int>());
                        context.memcpy_d2h(&result.tokenId, slot.sampledId.data(), sizeof(int));
                    }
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

    // Reset/rollback can submit zeroing and host-to-device state restores.
    // Drain them before returning so borrowed host storage may be reused, and
    // preserve the same execution-domain failure semantics as Forward.
    template <typename Mutation>
    void MutateCache(Mutation&& mutate) {
        auto& device = *model->device;
        try {
            mutate();
            device.context.synchronize();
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

    std::shared_ptr<LoadedModelState> model;
    uint64_t traceSessionId = 0;
    std::unique_ptr<typename Backend::Session> cache;
    std::unique_ptr<Qwen4ExpMtpRuntime::State> mtpState;
    std::unique_ptr<aila::DFlash2DraftModel::State> dflash2State;
    bool dflash2Valid = false;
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
    // The first release has one default-device execution domain. Reusing it
    // also serializes legacy kernel caches that are still process-global.
    static std::mutex creationMutex;
    static std::weak_ptr<detail::DeviceState> activeDevice;
    std::lock_guard<std::mutex> lock(creationMutex);
    auto device = activeDevice.lock();
    if (!device) {
        // There is no published domain to drain when Context construction
        // fails, but its device exception must still reach the Worker typed.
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

std::shared_ptr<LoadedModel> LoadedModel::LoadMistralLarge5Mxfp4(
    std::shared_ptr<DeviceRuntime> runtime, const std::string& modelDirectory, ModelOptions options) {
    return Load(std::move(runtime), modelDirectory, options, ModelFamily::MistralLarge5);
}

std::shared_ptr<LoadedModel> LoadedModel::Load(
    std::shared_ptr<DeviceRuntime> runtime,
    const std::string& modelDirectory,
    ModelOptions options, ModelFamily family, bool denseWeights) {
    aila::ScopedLogDeferral deferLogs;
    if (!runtime || modelDirectory.empty() || options.maxSequenceLength <= 0 || options.maxSessions == 0) {
        throw Error(ErrorCode::InvalidArgument, "Runtime, model directory and positive model limits are required");
    }
    const bool hybrid = family == ModelFamily::Qwen35Hybrid;
    const bool qwen4exp = family == ModelFamily::Qwen4Exp;
    const bool museGlimmer = family == ModelFamily::MuseGlimmer;
    const bool mistralLarge5 = family == ModelFamily::MistralLarge5;
    const std::string dflash2Dir = aila::env::read_string("AILA_DFLASH2_MODEL", "");
    bool enableDFlash2 = !dflash2Dir.empty() && (qwen4exp || hybrid || museGlimmer);
    const bool requestedMtp = aila::env::read_flag("AILA_Q4E_SERVER_MTP", false) ||
                              aila::env::read_flag("AILA_Q4E_MTP_DRAFT", false);
    bool enableMtp = qwen4exp && requestedMtp && !enableDFlash2;
    if (qwen4exp && options.allowQuantizedKv) {
#ifdef _WIN32
        _putenv_s("AILA_KV_QUANT", "1");
        _putenv_s("AILA_KV_QUANT_FORMAT", "int8");
#else
        setenv("AILA_KV_QUANT", "1", 1);
        setenv("AILA_KV_QUANT_FORMAT", "int8", 1);
#endif
    }
    const bool quantizedCache = hybrid
        ? aila::env::read_scoped_kv_quant("AILA_VLM_KV_QUANT")
        : aila::env::read_flag("AILA_KV_QUANT", false);
    if (quantizedCache && !(qwen4exp && options.allowQuantizedKv)) {
        throw Error(ErrorCode::InvalidArgument,
                    hybrid ? "Qwen3.5 shared sessions require BF16 KV; set AILA_VLM_KV_QUANT=0"
                           : qwen4exp ? "Qwen4Exp shared sessions require BF16 KV; set AILA_KV_QUANT=0"
                           : "Qwen3 shared sessions require BF16 KV; set AILA_KV_QUANT=0");
    }
    auto loaded = std::make_shared<detail::LoadedModelState>();
    loaded->device = runtime->state;
    loaded->traceModelId = loaded->device->trace ? loaded->device->trace->NextObjectId() : 0;
    loaded->denseWeights = denseWeights;
    std::string error;
    if (!aila::modelspec::load_from_dir(modelDirectory, loaded->spec, &error)) {
        throw Error(ErrorCode::InvalidArgument, error);
    }
    const auto& spec = loaded->spec;
    const bool supportedQuant =
        (museGlimmer
            ? (spec.is_mlx_affine() && spec.quantization.bits == 4 && spec.quantization.group_size == 64)
            : mistralLarge5
                ? spec.is_mlx_mxfp4()
                : ((spec.is_bitsandbytes_4bit() && spec.quantization.bnb_4bit_quant_type == "nf4") ||
                   ((family == ModelFamily::Qwen3Dense || family == ModelFamily::Qwen35Hybrid ||
                     family == ModelFamily::Qwen4Exp) &&
                    spec.is_mlx_affine())));
    if (spec.family != family || (denseWeights ? spec.is_quantized() : !supportedQuant)) {
        throw Error(ErrorCode::UnsupportedModel,
                    denseWeights ? (hybrid ? "This shared-model loader requires unquantized Qwen3.5 Hybrid BF16"
                                           : "This shared-model loader requires unquantized Qwen3 BF16")
                    : hybrid ? "This shared-model loader requires Qwen3.5 Hybrid NF4 or MLX affine"
                    : qwen4exp ? "This shared-model loader requires Qwen4Exp NF4 or MLX 4-bit"
                    : museGlimmer ? "This shared-model loader requires MuseGlimmer MLX 4-bit (group_size=64)"
                    : mistralLarge5 ? "This shared-model loader requires MistralLarge5 MXFP4"
                           : "This shared-model loader requires Qwen3 NF4 or MLX affine");
    }
    aila::memory::SessionMemoryReservation reservation;
    try {
        if (hybrid) {
            const auto& config = spec.qwen35_text;
            if (!is_supported_qwen35_hybrid_text_spec(config)) {
                throw Error(ErrorCode::UnsupportedModel, "Unsupported Qwen3.5 Hybrid dimensions");
            }
            if (config.vocab_size <= 0 || config.max_position_embeddings <= 0) {
                throw Error(ErrorCode::InvalidArgument, "Invalid Qwen3.5 vocabulary or context capacity");
            }
            options.maxSequenceLength = std::min(options.maxSequenceLength, config.max_position_embeddings);
            reservation = aila::memory::qwen35_session_memory(
                config, options.maxSequenceLength, options.maxRecurrentSnapshots);
            loaded->vocabSize = config.vocab_size;
        } else if (qwen4exp) {
            const auto& config = spec.qwen4exp_text;
            if (!is_exact_qwen4exp_text_spec(config))
                throw Error(ErrorCode::UnsupportedModel, "Unsupported Qwen4Exp dimensions");
            if (config.vocab_size <= 0 || config.max_position_embeddings <= 0)
                throw Error(ErrorCode::InvalidArgument, "Invalid Qwen4Exp vocabulary or context capacity");
            options.maxSequenceLength = std::min(options.maxSequenceLength, config.max_position_embeddings);
            // The session builder allocates 1-byte K/V plus two F32 per-token
            // scales when int8 KV is opted in; the reservation must mirror the
            // same layout or the worker rejects the session at creation.
            const size_t kvElementBytes =
                (quantizedCache && aila::env::kv_quant_format_is_int8()) ? 1 : 2;
            reservation = aila::memory::qwen4exp_session_memory(
                config, options.maxSequenceLength, options.maxRecurrentSnapshots,
                kvElementBytes);
            loaded->vocabSize = config.vocab_size;
        } else if (museGlimmer) {
            const auto& config = spec.muse_glimmer;
            if (config.vocab_size <= 0 || config.max_position_embeddings <= 0 || config.num_hidden_layers <= 0) {
                throw Error(ErrorCode::InvalidArgument, "Invalid MuseGlimmer model dimensions");
            }
            options.maxSequenceLength = std::min(options.maxSequenceLength, config.max_position_embeddings);
            reservation = aila::memory::muse_glimmer_session_memory(config, options.maxSequenceLength);
            loaded->vocabSize = config.vocab_size;
        } else if (mistralLarge5) {
            const auto& config = spec.mistral_large5;
            if (config.vocab_size <= 0 || config.max_position_embeddings <= 0 || config.num_hidden_layers <= 0) {
                throw Error(ErrorCode::InvalidArgument, "Invalid MistralLarge5 model dimensions");
            }
            options.maxSequenceLength = std::min(options.maxSequenceLength, config.max_position_embeddings);
            reservation = aila::memory::mistral_large5_session_memory(config, options.maxSequenceLength);
            loaded->vocabSize = config.vocab_size;
        } else {
            const auto& config = spec.qwen3;
            if (config.vocab_size <= 0 || config.hidden_size <= 0 ||
                config.num_attention_heads <= 0 || config.num_key_value_heads <= 0 ||
                config.num_attention_heads % config.num_key_value_heads != 0 ||
                config.max_position_embeddings <= 0) {
                throw Error(ErrorCode::InvalidArgument, "Invalid Qwen3 model dimensions");
            }
            options.maxSequenceLength = std::min(options.maxSequenceLength, config.max_position_embeddings);
            reservation = aila::memory::qwen3_session_memory(config, options.maxSequenceLength);
            loaded->vocabSize = config.vocab_size;
        }
    } catch (const std::invalid_argument& error) {
        throw Error(ErrorCode::InvalidArgument, error.what());
    }
    loaded->options = options;
    // The draft window is bounded by AILA_Q4E_MTP_MAX_CONTEXT, not by the
    // session budget, so admission and reservation both use the draft capacity.
    const int mtpCapacity = Qwen4ExpMtpRuntime::EffectiveCapacity(options.maxSequenceLength);
    enableMtp = enableMtp && options.maxSequenceLength >= 2 && mtpCapacity >= 2 &&
        mtpCapacity <= options.maxSequenceLength;
    if (enableMtp) {
        reservation.deviceBytes = aila::memory::checked_memory_sum(reservation.deviceBytes,
            Qwen4ExpMtpRuntime::SessionBytes(mtpCapacity));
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
        // Q4E and Qwen3.5 Hybrid load via mmap lazy index so unused tensors
        // (e.g. mtp.*, optional visual.*, or host-resident embed_tokens) never touch VRAM.
        const bool skipQ35Vision = hybrid && aila::env::read_flag("AILA_Q35_SKIP_VISION", false);
        const bool skipQ4eVision = qwen4exp && aila::env::read_flag("AILA_Q4E_SKIP_VISION", false);
        const bool includeVisual =
            (hybrid && spec.vision.enabled && !skipQ35Vision) ||
            (qwen4exp && spec.vision.enabled && !skipQ4eVision);
        loaded->weights = std::make_unique<ModelWeights>((qwen4exp || hybrid || museGlimmer || mistralLarge5)
            ? LoadModelWeightsLazy(modelDirectory, context, includeVisual)
            : LoadModelWeightsFromDir(modelDirectory, context));
        // For Qwen4Exp, load the vision encoder before backend->load() so its
        // static NF4 weights (~230 MB) are included in current_allocated_bytes()
        // when Qwen4ExpLoader computes the expert cache budget.
        if (qwen4exp && spec.vision.enabled && !skipQ4eVision) {
            auto visionEnc = std::make_unique<aila::vision::Qwen35VisionEncoder>();
            std::string visionErr;
            try {
                if (visionEnc->load(context, *loaded->weights, spec, modelDirectory, &visionErr) &&
                    visionEnc->ready() && spec.vision.image_token_id >= 0) {
                    loaded->visionEncoder = std::move(visionEnc);
                    loaded->visionEnabled = true;
                    loaded->visionImageTokenId = spec.vision.image_token_id;
                    AILA_LOG_INFO("[LoadedModel] Qwen4Exp vision encoder ready (out_hidden=%d image_token_id=%d)",
                                  loaded->visionEncoder->out_hidden_size(), loaded->visionImageTokenId);
                } else {
                    AILA_LOG_WARN("[LoadedModel] Qwen4Exp vision encoder unavailable, continuing text-only: %s",
                                  visionErr.empty() ? "invalid vision config" : visionErr.c_str());
                    context.synchronize();
                    loaded->weights->erase_with_prefix("model.visual.");
                    loaded->weights->erase_with_prefix("visual.");
                }
            } catch (const sycl::exception&) {
                throw;
            } catch (const aurex::AurexException&) {
                throw;
            } catch (const std::exception& visionEx) {
                AILA_LOG_WARN("[LoadedModel] Qwen4Exp vision encoder load failed, continuing text-only: %s",
                              visionEx.what());
                context.synchronize();
                loaded->weights->erase_with_prefix("model.visual.");
                loaded->weights->erase_with_prefix("visual.");
            }
        } else if (qwen4exp && skipQ4eVision) {
            AILA_LOG_INFO("[LoadedModel] Qwen4Exp vision encoder skipped via AILA_Q4E_SKIP_VISION=1");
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
                if (isTextWeight(name) && tensor.ndim() >= 2 && tensor.dtype() != aila::DType::bf16)
                    throw Error(ErrorCode::UnsupportedModel, "Shared dense text projections require BF16 weights: " + name);
            }
            for (const auto& [name, entry] : loaded->weights->host_index()) {
                if (isTextWeight(name) && entry.meta.shape.ndims >= 2 && entry.meta.dtype != DT_BF16)
                    throw Error(ErrorCode::UnsupportedModel, "Shared dense text projections require BF16 weights: " + name);
            }
        }
        if (hybrid) loaded->backend = std::make_unique<Qwen35HybridBackend>();
        else if (qwen4exp) {
            auto q4eBackend = std::make_unique<Qwen4ExpBnb4Backend>();
            const bool twoChatCache = aila::env::read_flag("AILA_Q4E_TWO_CHAT_CACHE", false);
            q4eBackend->SetRequestedResidentSessions(
                aila::memory::qwen4exp_default_requested_resident_sessions(
                    options.maxSessions, twoChatCache));
            loaded->backend = std::move(q4eBackend);
        }
        else if (museGlimmer) loaded->backend = std::make_unique<MuseGlimmerBackend>();
        else if (mistralLarge5) loaded->backend = std::make_unique<MistralLarge5Backend>();
        else loaded->backend = std::make_unique<Qwen3Backend>();
        if (!loaded->backend->load(context, *loaded->weights, spec, options.maxSequenceLength, &error)) {
            throw Error(ErrorCode::UnsupportedModel, error);
        }
        if (hybrid) {
            const auto& q35 = static_cast<const Qwen35HybridBackend&>(*loaded->backend);
            auto updatedRes = aila::memory::qwen35_session_memory(
                spec.qwen35_text, options.maxSequenceLength, options.maxRecurrentSnapshots,
                q35.KvOffloadEnabled());
            loaded->sessionReservationBytes = updatedRes.deviceBytes;
            loaded->sessionHostReservationBytes = updatedRes.hostBytes;
            loaded->q4eIdleOffloadEnabled =
                aila::env::read_flag("AILA_Q4E_IDLE_SESSION_OFFLOAD", options.maxSequenceLength >= 4096);
        }
        if (hybrid && spec.vision.enabled && !skipQ35Vision) {
            auto visionEnc = std::make_unique<aila::vision::Qwen35VisionEncoder>();
            std::string visionErr;
            try {
                if (visionEnc->load(context, *loaded->weights, spec, modelDirectory, &visionErr) &&
                    visionEnc->ready() && spec.vision.image_token_id >= 0) {
                    loaded->visionEncoder = std::move(visionEnc);
                    loaded->visionEnabled = true;
                    loaded->visionImageTokenId = spec.vision.image_token_id;
                    AILA_LOG_INFO("[LoadedModel] Qwen3.5 vision encoder ready (out_hidden=%d image_token_id=%d)",
                                  loaded->visionEncoder->out_hidden_size(), loaded->visionImageTokenId);
                } else {
                    AILA_LOG_WARN("[LoadedModel] Qwen3.5 vision encoder unavailable, continuing text-only: %s",
                                  visionErr.empty() ? "invalid vision config" : visionErr.c_str());
                    context.synchronize();
                    loaded->weights->erase_with_prefix("model.visual.");
                    loaded->weights->erase_with_prefix("visual.");
                }
            } catch (const sycl::exception&) {
                throw;
            } catch (const aurex::AurexException&) {
                throw;
            } catch (const std::exception& visionEx) {
                AILA_LOG_WARN("[LoadedModel] Qwen3.5 vision encoder load failed, continuing text-only: %s",
                              visionEx.what());
                context.synchronize();
                loaded->weights->erase_with_prefix("model.visual.");
                loaded->weights->erase_with_prefix("visual.");
            }
        } else if (hybrid && skipQ35Vision) {
            AILA_LOG_INFO("[LoadedModel] Qwen3.5 vision encoder skipped via AILA_Q35_SKIP_VISION=1");
        }
        if (hybrid && loaded->weights) {
            const auto& q35 = static_cast<const Qwen35HybridBackend&>(*loaded->backend);
            std::vector<std::string> keep_prefixes;
            if (q35.HasHostEmbedding()) {
                keep_prefixes.emplace_back("model.language_model.embed_tokens.weight");
            }
            const size_t released_shards = loaded->weights->release_unused_shards(keep_prefixes);
            if (released_shards > 0) {
                AILA_LOG_INFO("[Qwen3.5] Released %zu unused safetensors shard mapping(s)",
                              released_shards);
            }
        }
        if (qwen4exp) {
            const size_t kvElementBytes =
                (quantizedCache && aila::env::kv_quant_format_is_int8()) ? 1 : 2;
            const int resolvedKvResident =
                static_cast<const Qwen4ExpBnb4Backend&>(*loaded->backend).ResolvedKvResidentTokens();
            auto updatedRes = aila::memory::qwen4exp_session_memory(
                spec.qwen4exp_text, options.maxSequenceLength, options.maxRecurrentSnapshots,
                kvElementBytes, resolvedKvResident);
            if (enableMtp) {
                updatedRes.deviceBytes = aila::memory::checked_memory_sum(
                    updatedRes.deviceBytes, Qwen4ExpMtpRuntime::SessionBytes(mtpCapacity));
            }
            loaded->sessionReservationBytes = updatedRes.deviceBytes;
            loaded->sessionHostReservationBytes = updatedRes.hostBytes;
            loaded->q4eMaxResidentSessions = std::max<size_t>(
                1, static_cast<const Qwen4ExpBnb4Backend&>(*loaded->backend).ReservedResidentSessions());
            loaded->q4eIdleOffloadEnabled =
                aila::env::read_flag("AILA_Q4E_IDLE_SESSION_OFFLOAD", options.maxSequenceLength >= 4096);
        }
        if (enableMtp) loaded->mtp = std::make_unique<Qwen4ExpMtpRuntime>(context,
            static_cast<Qwen4ExpBnb4Backend&>(*loaded->backend), *loaded->weights, mtpCapacity);
        if (enableDFlash2) {
            aila::DFlash2LoadOptions dfOpts;
            dfOpts.codebooks_on_host = !aila::env::read_flag("AILA_DFLASH2_GPU_CODEBOOKS", false);
            dfOpts.quant_mode = aila::ParseDFlash2QuantMode(
                aila::env::read_string("AILA_DFLASH2_QUANT", "nf4"));
            dfOpts.nf4_bf16_scales = true;
            std::string dfErr;
            auto dfRt = std::make_unique<aila::DFlash2Runtime>();
            bool dfOk = false;
            if (qwen4exp) {
                dfOk = dfRt->InitQwen4Exp(
                    context, static_cast<Qwen4ExpBnb4Backend&>(*loaded->backend),
                    dflash2Dir, dfOpts, &dfErr);
            } else if (hybrid) {
                dfOk = dfRt->InitQwen35(
                    context, static_cast<Qwen35HybridBackend&>(*loaded->backend),
                    dflash2Dir, dfOpts, &dfErr);
            } else if (museGlimmer) {
                dfOk = dfRt->InitMuseGlimmer(
                    context, static_cast<MuseGlimmerBackend&>(*loaded->backend),
                    dflash2Dir, dfOpts, &dfErr);
            }
            if (!dfOk) {
                throw std::runtime_error("Failed to initialize DFlash 2 drafter: " + dfErr);
            }
            const auto& dfCfg = dfRt->Config();
            const int dfKvCap = (dfCfg.sliding_window > 0)
                ? std::min(std::max(options.maxSequenceLength, dfCfg.block_size),
                           dfCfg.sliding_window + dfCfg.block_size)
                : std::max(options.maxSequenceLength, dfCfg.block_size);
            const size_t dfSessionBytes = static_cast<size_t>(dfCfg.num_hidden_layers) * 2u *
                static_cast<size_t>(dfKvCap) * static_cast<size_t>(dfCfg.num_key_value_heads) *
                static_cast<size_t>(dfCfg.head_dim) * sizeof(sycl::ext::oneapi::bfloat16);
            loaded->sessionReservationBytes = aila::memory::checked_memory_sum(
                loaded->sessionReservationBytes, dfSessionBytes);
            AILA_LOG_INFO("[DFlash2] Server drafter ready from %s (quant=%s, codebooks_on_host=%d, block_size=%d, session_kv=%.1fMB)",
                          dflash2Dir.c_str(), aila::DFlash2QuantModeName(dfOpts.quant_mode),
                          dfOpts.codebooks_on_host ? 1 : 0, dfCfg.block_size,
                          static_cast<double>(dfSessionBytes) / (1024.0 * 1024.0));
            loaded->dflash2 = std::move(dfRt);
        }
        if (qwen4exp && loaded->weights) {
            const auto& q4e = static_cast<const Qwen4ExpBnb4Backend&>(*loaded->backend);
            const std::string& w_prefix = q4e.WeightPrefix();
            std::vector<std::string> keep_prefixes;
            if (!q4e.HasResidentPleShards()) {
                keep_prefixes.emplace_back(
                    w_prefix + "layers.1.ple.ple_embedding.ngram_embedding.");
            }
            if (enableMtp) keep_prefixes.emplace_back("mtp.layers.0.mlp.experts.");
            if (!q4e.HasResidentEmbedding()) {
                keep_prefixes.emplace_back(w_prefix + "embed_tokens.");
            }
            const size_t released_shards = loaded->weights->release_unused_shards(keep_prefixes);
            if (released_shards > 0) {
                AILA_LOG_INFO("[Qwen4Exp] Released %zu unused safetensors shard mapping(s)",
                              released_shards);
            }
        }
        loaded->workspace = std::make_unique<detail::ExecutionWorkspace>();
        if (qwen4exp) {
            // Shared execution scratch is owned and budgeted once, before decode.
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
    auto* warmup_state = loaded.get();
    auto model = std::shared_ptr<LoadedModel>(new LoadedModel(std::move(loaded)));
    // Opt-in first-use warmup for the shared-model worker path. The worker loads
    // through LoadedModel::Load* (this function), so the legacy
    // InferenceEngine::init warmup never runs and the first real request would
    // otherwise pay first-touch SYCL/oneDNN JIT setup. AilaServer enables
    // AILA_INIT_WARMUP=1 by default so the server is hot before reporting ready.
    const int warmup_mode = aila::env::read_int_raw("AILA_INIT_WARMUP", -1);
    if (warmup_mode == 1 &&
        (!qwen4exp || aila::env::read_string("AILA_Q4E_HOTSET_EXPORT", "").empty())) {
        if (qwen4exp) {
            auto* backend = dynamic_cast<Qwen4ExpBnb4Backend*>(warmup_state->backend.get());
            if (!backend) {
                AILA_LOG_WARN("[Q4E Warmup] Qwen4Exp backend unavailable; skipping warmup");
            } else {
                int warmup_rows = aila::env::read_int_raw("AILA_INIT_WARMUP_ROWS", 16);
                warmup_rows = std::clamp(warmup_rows, 1, warmup_state->options.maxSequenceLength);
                const auto warmup_start = std::chrono::steady_clock::now();
                backend->SetColdEpochEnabled(false);
                double prefill_ms = 0.0;
                double decode_ms = 0.0;
                std::string failure;
                try {
                    auto session = model->CreateSession();
                    // Varied ids: a constant dummy id leaves the PLE gather (and
                    // part of routing) for the first real request, which costs
                    // ~20 s on this model.
                    const int warmup_vocab = std::max(1, warmup_state->vocabSize);
                    std::vector<int> warmup_ids(static_cast<size_t>(warmup_rows));
                    for (int row = 0; row < warmup_rows; ++row) {
                        warmup_ids[static_cast<size_t>(row)] = (row * 4099 + 12345) % warmup_vocab;
                    }
                    (void)session->ForwardLogits(warmup_ids);
                    backend->WarmupPrefillKernels(warmup_state->device->context);
                    const auto prefill_end = std::chrono::steady_clock::now();
                    std::vector<int> decode_ids{warmup_ids.back()};
                    (void)session->ForwardLogits(decode_ids);
                    if (warmup_state->mtp) {
                        session->Reset();
                        std::vector<int> mtp_seed{warmup_ids[0], warmup_ids[1 % warmup_ids.size()]};
                        (void)session->ForwardLogits(mtp_seed);
                        (void)session->ExecuteWindow(warmup_ids[2 % warmup_ids.size()],
                                                     [](int) { return false; }, 2);
                        for (int w = 2; w <= warmup_state->mtp->ConfiguredWidth(); ++w) {
                            (void)session->ExecuteWindow(warmup_ids[(1 + w) % warmup_ids.size()],
                                                         [](int) { return true; }, w);
                        }
                        warmup_state->mtp->ResetStats();
                    }
                    if (warmup_state->dflash2 && warmup_state->options.maxSequenceLength >= 16) {
                        session->Reset();
                        std::vector<int> df_seed{warmup_ids[0], warmup_ids[1 % warmup_ids.size()]};
                        (void)session->ForwardLogits(df_seed);
                        (void)session->ExecuteWindow(warmup_ids[2 % warmup_ids.size()],
                                                     [](int) { return false; }, 2);
                        for (int w = 2; w <= 4; ++w) {
                            (void)session->ExecuteWindow(warmup_ids[(1 + w) % warmup_ids.size()],
                                                         [](int) { return true; }, w);
                        }
                        warmup_state->dflash2->ResetStats();
                    }
                    const auto decode_end = std::chrono::steady_clock::now();
                    prefill_ms = std::chrono::duration<double, std::milli>(
                        prefill_end - warmup_start).count();
                    decode_ms = std::chrono::duration<double, std::milli>(
                        decode_end - prefill_end).count();
                    session->Reset();
                } catch (const std::exception& error) {
                    failure = error.what();
                } catch (...) {
                    failure = "unknown error";
                }
                backend->SetColdEpochEnabled(true);
                const double total_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - warmup_start).count();
                if (failure.empty()) {
                    AILA_LOG_INFO("[Q4E Warmup] rows=%d prefill_ms=%.1f decode_ms=%.1f total_ms=%.1f",
                                  warmup_rows, prefill_ms, decode_ms, total_ms);
                } else {
                    AILA_LOG_WARN("[Q4E Warmup] failed after %.1f ms: %s", total_ms, failure.c_str());
                }
                warmup_state->device->CheckUsable();
            }
        } else {
            const auto warmup_start = std::chrono::steady_clock::now();
            double prefill_ms = 0.0;
            double decode_ms = 0.0;
            std::string failure;
            try {
                const int warmup_vocab = std::max(1, warmup_state->vocabSize);
                const int warmup_rows = std::min(2, warmup_state->options.maxSequenceLength);
                std::vector<int> warmup_ids(static_cast<size_t>(warmup_rows));
                for (int row = 0; row < warmup_rows; ++row) {
                    warmup_ids[static_cast<size_t>(row)] = (row * 4099 + 12345) % warmup_vocab;
                }
                if (mistralLarge5) {
                    static_cast<MistralLarge5Backend*>(warmup_state->backend.get())->SetAdaptiveEnabled(false);
                }
                auto session = model->CreateSession();
                (void)session->ForwardLogits(warmup_ids);
                const auto prefill_end = std::chrono::steady_clock::now();
                if (warmup_state->options.maxSequenceLength > warmup_rows) {
                    (void)session->ForwardLogits({warmup_ids.back()});
                }
                const int batch_rows = std::clamp(
                    aila::env::read_int_raw("AILA_INIT_WARMUP_BATCH", 1),
                    1, static_cast<int>(MaxDecodeBatchSize));
                if (batch_rows > 1 &&
                    warmup_state->options.maxSessions >= static_cast<size_t>(batch_rows) &&
                    session->DecodeBatchKey() != nullptr &&
                    warmup_state->options.maxSequenceLength >= warmup_rows + 1) {
                    try {
                        std::vector<std::shared_ptr<SessionState>> batch_sessions;
                        batch_sessions.reserve(static_cast<size_t>(batch_rows));
                        batch_sessions.push_back(session);
                        for (int r = 1; r < batch_rows; ++r) {
                            auto peer = model->CreateSession();
                            (void)peer->ForwardLogits(warmup_ids);
                            batch_sessions.push_back(std::move(peer));
                        }
                        if (batch_rows > 2) {
                            (void)SessionState::ForwardDecodeBatchLogits(
                                {batch_sessions[0], batch_sessions[1]},
                                {warmup_ids.back(), warmup_ids.back()});
                        }
                        std::vector<int> batch_tokens(static_cast<size_t>(batch_rows), warmup_ids.back());
                        (void)SessionState::ForwardDecodeBatchLogits(batch_sessions, batch_tokens);
                        for (auto& s : batch_sessions) {
                            s->Reset();
                        }
                    } catch (const std::exception& batch_err) {
                        AILA_LOG_WARN("[Model Warmup] batch=%d warmup skipped: %s",
                                      batch_rows, batch_err.what());
                        session->Reset();
                    }
                } else {
                    session->Reset();
                }
                const auto decode_end = std::chrono::steady_clock::now();
                prefill_ms = std::chrono::duration<double, std::milli>(
                    prefill_end - warmup_start).count();
                decode_ms = std::chrono::duration<double, std::milli>(
                    decode_end - prefill_end).count();
            } catch (const std::exception& error) {
                failure = error.what();
            } catch (...) {
                failure = "unknown error";
            }
            if (mistralLarge5) {
                static_cast<MistralLarge5Backend*>(warmup_state->backend.get())->SetAdaptiveEnabled(true);
            }
            const double total_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - warmup_start).count();
            if (failure.empty()) {
                AILA_LOG_INFO("[Model Warmup] family=%s prefill_ms=%.1f decode_ms=%.1f total_ms=%.1f",
                              hybrid ? (denseWeights ? "qwen35_bf16" : "qwen35_nf4")
                                     : museGlimmer ? "muse_glimmer_mlx4"
                                     : mistralLarge5 ? "mistral_large5_mxfp4"
                                     : (denseWeights ? "qwen3_bf16" : "qwen3_nf4"),
                              prefill_ms, decode_ms, total_ms);
            } else {
                AILA_LOG_WARN("[Model Warmup] failed after %.1f ms: %s", total_ms, failure.c_str());
            }
            warmup_state->device->CheckUsable();
        }
    }
    return model;
}

std::shared_ptr<SessionState> LoadedModel::CreateSession() {
    aila::ScopedLogDeferral deferLogs;
    if (state->spec.family == ModelFamily::Qwen35Hybrid) {
        auto backend = std::make_unique<detail::ModelSessionBackend<Qwen35HybridBackend>>(state);
        backend->Initialize();
        return std::make_shared<SessionState>(std::move(backend));
    } else if (state->spec.family == ModelFamily::Qwen4Exp) {
        auto backend = std::make_unique<detail::ModelSessionBackend<Qwen4ExpBnb4Backend>>(state);
        backend->Initialize();
        return std::make_shared<SessionState>(std::move(backend));
    } else if (state->spec.family == ModelFamily::MuseGlimmer) {
        auto backend = std::make_unique<detail::ModelSessionBackend<MuseGlimmerBackend>>(state);
        backend->Initialize();
        return std::make_shared<SessionState>(std::move(backend));
    } else if (state->spec.family == ModelFamily::MistralLarge5) {
        auto backend = std::make_unique<detail::ModelSessionBackend<MistralLarge5Backend>>(state);
        backend->Initialize();
        return std::make_shared<SessionState>(std::move(backend));
    } else {
        auto backend = std::make_unique<detail::ModelSessionBackend<Qwen3Backend>>(state);
        backend->Initialize();
        return std::make_shared<SessionState>(std::move(backend));
    }
}

int LoadedModel::VocabSize() const noexcept { return state->vocabSize; }
int LoadedModel::MaxSequenceLength() const noexcept { return state->options.maxSequenceLength; }
bool LoadedModel::VisionEnabled() const noexcept { return state->visionEnabled; }
int LoadedModel::VisionImageTokenId() const noexcept { return state->visionImageTokenId; }
size_t LoadedModel::SessionReservationBytes() const noexcept { return state->sessionReservationBytes; }
size_t LoadedModel::SessionHostReservationBytes() const noexcept { return state->sessionHostReservationBytes; }

size_t LoadedModel::ActiveSessions() const {
    std::lock_guard<std::mutex> lock(state->device->mutex);
    return state->activeSessions;
}

} // namespace aila::inference
