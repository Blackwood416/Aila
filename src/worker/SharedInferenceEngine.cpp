#include "worker/InferenceWorker.hpp"

#include "inference/Model.hpp"
#include "memory/SessionMemory.hpp"
#include "base/EnvUtils.hpp"
#include "utils/ModelSpec.hpp"

#include <algorithm>
#include <utility>

namespace aila::worker {
namespace {

class SharedModel final : public InferenceModel {
public:
    SharedModel(std::shared_ptr<inference::LoadedModel> model,
                std::optional<ipc::v2::ModelMemoryInfo> memory)
        : model(std::move(model)), memory(std::move(memory)) {}
    std::shared_ptr<inference::SessionState> CreateSession() override {
        return model->CreateSession();
    }
    int VocabSize() const noexcept override { return model->VocabSize(); }
    int MaxSequenceLength() const noexcept override { return model->MaxSequenceLength(); }
    size_t SessionReservationBytes() const noexcept override {
        return model->SessionReservationBytes();
    }
    bool VisionEnabled() const noexcept override { return model->VisionEnabled(); }
    bool SupportsStateTransfer() const noexcept override { return model->SupportsStateTransfer(); }
    std::string StateFingerprint() const override { return model->StateFingerprint(); }
    std::optional<aila::state::StateTruncationMode> StateTruncationMode() const noexcept override {
        return model->SupportsStateTransfer()
            ? std::optional<aila::state::StateTruncationMode>(model->StateTruncationMode())
            : std::nullopt;
    }
    std::optional<ipc::v2::ModelMemoryInfo> MemoryInfo() const override { return memory; }

private:
    std::shared_ptr<inference::LoadedModel> model;
    std::optional<ipc::v2::ModelMemoryInfo> memory;
};

class SharedFactory final : public InferenceModelFactory {
public:
    std::shared_ptr<InferenceModel> LoadQwen3(
        const std::string& directory, InferenceModelOptions options) override {
        return Load(directory, options, inference::LoadedModel::LoadQwen3Nf4);
    }
    std::shared_ptr<InferenceModel> LoadQwen3Bf16(
        const std::string& directory, InferenceModelOptions options) override {
        return Load(directory, options, inference::LoadedModel::LoadQwen3Bf16);
    }
    std::shared_ptr<InferenceModel> LoadQwen35(
        const std::string& directory, InferenceModelOptions options) override {
        return Load(directory, options, inference::LoadedModel::LoadQwen35Nf4);
    }
    std::shared_ptr<InferenceModel> LoadQwen35Bf16(
        const std::string& directory, InferenceModelOptions options) override {
        return Load(directory, options, inference::LoadedModel::LoadQwen35Bf16);
    }
    std::shared_ptr<InferenceModel> LoadQwen4Exp(
        const std::string& directory, InferenceModelOptions options) override {
        return Load(directory, options, inference::LoadedModel::LoadQwen4ExpNf4);
    }
    std::shared_ptr<InferenceModel> LoadMuseGlimmer(
        const std::string& directory, InferenceModelOptions options) override {
        return Load(directory, options, inference::LoadedModel::LoadMuseGlimmerMlx4);
    }
    std::shared_ptr<InferenceModel> LoadMuseGlimmerNf4(
        const std::string& directory, InferenceModelOptions options) override {
        return Load(directory, options, inference::LoadedModel::LoadMuseGlimmerNf4);
    }
    std::shared_ptr<InferenceModel> LoadMistralLarge5(
        const std::string& directory, InferenceModelOptions options) override {
        return Load(directory, options, inference::LoadedModel::LoadMistralLarge5Mxfp4);
    }
    std::shared_ptr<InferenceModel> LoadDory2Bf16(
        const std::string& directory, InferenceModelOptions options) override {
        return Load(directory, options, inference::LoadedModel::LoadDory2Bf16);
    }
    std::shared_ptr<InferenceModel> LoadDory2Mlx(
        const std::string& directory, InferenceModelOptions options) override {
        return Load(directory, options, inference::LoadedModel::LoadDory2Mlx);
    }

    std::string RuntimeFaultMessage() const override {
        return runtime ? runtime->FaultMessage().value_or(std::string{}) : std::string{};
    }
    ipc::v2::RuntimeMemoryInfo TrimRuntimeMemory() override {
        if (runtime) {
            runtime->TrimExecutionResources();
        }
        return QueryRuntimeMemory();
    }

    ipc::v2::RuntimeMemoryInfo QueryRuntimeMemory() const override {
        if (!runtime) return {};
        const auto value = runtime->TryMemory();
        if (!value) return {ipc::v2::RuntimeMemoryState::Busy, std::nullopt};
        return {ipc::v2::RuntimeMemoryState::Ready, ipc::v2::RuntimeMemoryUsage{
            value->currentBytes, value->peakBytes, value->pinnedHostBytes, value->peakPinnedHostBytes,
            value->deviceAllocations, value->pinnedHostAllocations, value->deviceLimitBytes,
            value->pinnedHostLimitBytes}};
    }

private:
    using ModelLoader = decltype(&inference::LoadedModel::LoadQwen3Nf4);
    std::shared_ptr<InferenceModel> Load(
        const std::string& directory, InferenceModelOptions options, ModelLoader loader) {
        if (!runtime) runtime = inference::DeviceRuntime::Create();
        const auto limits = options.allocationLimits.value_or(ipc::v2::AllocationLimits{});
        runtime->SetAllocationLimits(static_cast<size_t>(limits.maxDeviceBytes),
                                     static_cast<size_t>(limits.maxPinnedHostBytes));
        inference::ModelOptions modelOptions;
        modelOptions.maxSequenceLength = options.maxSequenceLength;
        modelOptions.maxSessions = options.maxSessions;
        modelOptions.maxSessionCacheBytes = options.maxSessionCacheBytes;
        modelOptions.maxSessionHostBytes = static_cast<size_t>(limits.maxSessionHostBytes);
        modelOptions.allowQuantizedKv = options.kvType == "int8";
        // Enable Hybrid recurrent snapshots (pageable host RAM, 0 GPU VRAM) so
        // SessionTruncate(lcp) can restore checkpoints on multi-turn divergence.
        // Honor explicit AILA_MAX_RECURRENT_SNAPSHOTS if set; otherwise keep the
        // ModelOptions default (4), clamped to fit an explicit tight
        // maxSessionHostBytes budget when allocation_limits_v1 is active.
        const int envSnapshots = aila::env::read_int_raw("AILA_MAX_RECURRENT_SNAPSHOTS", -1);
        if (envSnapshots >= 0) {
            modelOptions.maxRecurrentSnapshots = static_cast<size_t>(std::min(envSnapshots, 32));
        } else if (modelOptions.maxSessionHostBytes > 0) {
            ModelSpec spec;
            if (aila::modelspec::load_from_dir(directory, spec, nullptr)) {
                const size_t sessions = std::max<size_t>(1, modelOptions.maxSessions);
                const size_t perSessionCap = modelOptions.maxSessionHostBytes / sessions;
                size_t best = 0;
                for (size_t k = modelOptions.maxRecurrentSnapshots; k > 0; --k) {
                    try {
                        size_t hostBytes = 0;
                        if (spec.family == ModelFamily::Qwen35Hybrid) {
                            const int cap = std::min(modelOptions.maxSequenceLength,
                                                     spec.qwen35_text.max_position_embeddings);
                            hostBytes = aila::memory::qwen35_session_memory(
                                spec.qwen35_text, cap, k).hostBytes;
                        } else if (spec.family == ModelFamily::Qwen4Exp) {
                            const int cap = std::min(modelOptions.maxSequenceLength,
                                                     spec.qwen4exp_text.max_position_embeddings);
                            const size_t kvBytes = modelOptions.allowQuantizedKv ? 1 : 2;
                            hostBytes = aila::memory::qwen4exp_session_memory(
                                spec.qwen4exp_text, cap, k, kvBytes).hostBytes;
                        } else if (spec.family == ModelFamily::Dory2) {
                            const int cap = spec.dory2.max_position_embeddings > 0
                                ? std::min(modelOptions.maxSequenceLength,
                                           spec.dory2.max_position_embeddings)
                                : modelOptions.maxSequenceLength;
                            Dory2TextConfig eff = spec.dory2;
                            const int envLoops = aila::env::read_int("AILA_DORY2_LOOPS", 0);
                            if (envLoops > 0) eff.n_recurrent_loops = envLoops;
                            eff.n_recurrent_loops = std::clamp(
                                eff.n_recurrent_loops, 1,
                                std::max(1, eff.loop_conditioning_max_loops));
                            hostBytes = aila::memory::dory2_session_memory(
                                eff, cap, k).hostBytes;
                        } else {
                            best = k;
                            break;
                        }
                        if (hostBytes <= perSessionCap) {
                            best = k;
                            break;
                        }
                    } catch (...) {
                        break;
                    }
                }
                modelOptions.maxRecurrentSnapshots = best;
            }
        }
        auto loaded = loader(runtime, directory, modelOptions);
        std::optional<ipc::v2::ModelMemoryInfo> memory;
        if (options.allocationLimits) {
            memory = ipc::v2::ModelMemoryInfo{limits, runtime->Memory().currentBytes,
                                             loaded->SessionHostReservationBytes()};
        }
        return std::make_shared<SharedModel>(std::move(loaded), std::move(memory));
    }

    std::shared_ptr<inference::DeviceRuntime> runtime;
};

} // namespace

std::unique_ptr<InferenceModelFactory> MakeSharedInferenceModelFactory() {
    return std::make_unique<SharedFactory>();
}

} // namespace aila::worker
