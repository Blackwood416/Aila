#include "models/IModelBackend.hpp"

#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void expect(bool cond, const char* msg) {
    if (!cond) {
        throw std::runtime_error(std::string("BackendCapabilityTests FAILED: ") + msg);
    }
}

class MinimalMockBackend final : public IModelBackend {
public:
    bool load(Context&, ModelWeights&, const ModelSpec&, int, std::string*) override {
        return true;
    }
    Tensor& forward(Context&, const int*, int) override {
        throw std::runtime_error("not implemented");
    }
    void reset() override {}
    bool truncate_kv_cache(int) override { return true; }
    int max_seq_len() const override { return 4096; }
    int vocab_size() const override { return 32000; }
    ModelFamily family() const override { return ModelFamily::Qwen3Dense; }
};

class RecordingSpeculativeCapability final : public ISpeculativeCapability {
public:
    RecordingSpeculativeCapability(std::vector<std::string>* log, std::string tag, int maxWidth)
        : log_(log), tag_(std::move(tag)), maxWidth_(maxWidth) {}

    ~RecordingSpeculativeCapability() override {
        if (log_) {
            log_->push_back("destroy:" + tag_);
        }
    }

    void Shutdown() noexcept override {
        if (log_) {
            log_->push_back("shutdown:" + tag_);
        }
    }

    bool SupportsDecodeWindow() const noexcept override { return maxWidth_ > 1; }
    int MaxDecodeWindowWidth() const noexcept override { return maxWidth_; }

    std::unique_ptr<ISpeculativeSessionState> CreateSessionState(Context&, int) override {
        return nullptr;
    }
    size_t SessionStateBytes(const ISpeculativeSessionState*) const noexcept override {
        return 0;
    }
    void OnSessionReset(Context&, ISpeculativeSessionState&) override {}
    void OnSessionTruncate(Context&, ISpeculativeSessionState&, int) override {}
    void OnSessionDestroy(uint64_t, ISpeculativeSessionState*) noexcept override {}
    bool BeginForwardHook(Context&, IBackendSession&, ISpeculativeSessionState&,
                          const int*, int, int, bool, bool) override {
        return false;
    }
    void EndForwardHook() noexcept override {}
    void AfterForwardHook(Context&, IBackendSession&, ISpeculativeSessionState&,
                          const std::vector<int>&, int, bool) override {}
    std::optional<aila::inference::DecodeWindowResult> ForwardWindow(
        Context&, IBackendSession&, ISpeculativeSessionState&,
        int, const aila::inference::DecodeWindowSelector&, int,
        const aila::inference::SamplingInput*, int, bool) override {
        return std::nullopt;
    }

private:
    std::vector<std::string>* log_ = nullptr;
    std::string tag_;
    int maxWidth_ = 1;
};

class CapabilityAwareMockBackend final : public IModelBackend, public IVisionCapability {
public:
    explicit CapabilityAwareMockBackend(std::vector<std::string>* log) : log_(log) {}

    void SetExecutionPolicy(const aila::ExecutionPolicy& policy) override {
        policy_ = policy;
        policy_set_ = true;
    }

    IVisionCapability* AsVisionCapability() noexcept override { return this; }
    const IVisionCapability* AsVisionCapability() const noexcept override { return this; }

    bool LoadVisionEncoder(Context&, ModelWeights&, const ModelSpec&,
                           const std::string&, const char*, bool) override {
        vision_loaded_ = true;
        vision_image_token_id_ = 151655;
        return true;
    }
    void ReleaseVisionEncoder() noexcept override {
        vision_loaded_ = false;
        vision_image_token_id_ = -1;
        if (log_) {
            log_->push_back("release:vision");
        }
    }
    bool VisionEnabled() const noexcept override { return vision_loaded_; }
    int VisionImageTokenId() const noexcept override { return vision_image_token_id_; }
    aila::vision::IVisionEncoder* VisionEncoder() noexcept override { return nullptr; }
    const aila::vision::IVisionEncoder* VisionEncoder() const noexcept override { return nullptr; }

    bool load(Context&, ModelWeights&, const ModelSpec&, int, std::string*) override {
        return true;
    }
    Tensor& forward(Context&, const int*, int) override {
        throw std::runtime_error("not implemented");
    }
    void reset() override {}
    bool truncate_kv_cache(int) override { return true; }
    int max_seq_len() const override { return 4096; }
    int vocab_size() const override { return 32000; }
    ModelFamily family() const override { return ModelFamily::Qwen4Exp; }

    const aila::ExecutionPolicy& policy() const noexcept { return policy_; }
    bool policy_set() const noexcept { return policy_set_; }

private:
    std::vector<std::string>* log_ = nullptr;
    bool vision_loaded_ = true;
    int vision_image_token_id_ = 151655;
    bool policy_set_ = false;
    aila::ExecutionPolicy policy_{};
};

void test_default_capability_accessors_return_null() {
    MinimalMockBackend backend;
    const IModelBackend& cbackend = backend;

    expect(backend.AsSessionCapability() == nullptr, "default AsSessionCapability must be null");
    expect(cbackend.AsSessionCapability() == nullptr, "const default AsSessionCapability must be null");
    expect(backend.AsBatchDecodeCapability() == nullptr, "default AsBatchDecodeCapability must be null");
    expect(cbackend.AsBatchDecodeCapability() == nullptr, "const default AsBatchDecodeCapability must be null");
    expect(backend.AsSpeculativeCapability() == nullptr, "default AsSpeculativeCapability must be null");
    expect(cbackend.AsSpeculativeCapability() == nullptr, "const default AsSpeculativeCapability must be null");
    expect(backend.AsResidencyCapability() == nullptr, "default AsResidencyCapability must be null");
    expect(cbackend.AsResidencyCapability() == nullptr, "const default AsResidencyCapability must be null");
    expect(backend.AsVisionCapability() == nullptr, "default AsVisionCapability must be null");
    expect(cbackend.AsVisionCapability() == nullptr, "const default AsVisionCapability must be null");
    expect(backend.AsAuxiliaryModelCapability() == nullptr, "default AsAuxiliaryModelCapability must be null");
    expect(cbackend.AsAuxiliaryModelCapability() == nullptr, "const default AsAuxiliaryModelCapability must be null");
    expect(backend.AsDiffusionCapability() == nullptr, "default AsDiffusionCapability must be null");
    expect(cbackend.AsDiffusionCapability() == nullptr, "const default AsDiffusionCapability must be null");
    expect(backend.AsPipelineParallelCapability() == nullptr, "default AsPipelineParallelCapability must be null");
    expect(cbackend.AsPipelineParallelCapability() == nullptr, "const default AsPipelineParallelCapability must be null");
}

class DiffusionMockBackend final : public IModelBackend, public IDiffusionCapability {
public:
    IDiffusionCapability* AsDiffusionCapability() noexcept override { return this; }
    const IDiffusionCapability* AsDiffusionCapability() const noexcept override { return this; }

    bool load(Context&, ModelWeights&, const ModelSpec&, int, std::string*) override { return true; }
    Tensor& forward(Context&, const int*, int) override { throw std::runtime_error("ar unused"); }
    void reset() override {}
    bool truncate_kv_cache(int) override { return false; }
    int max_seq_len() const override { return 4096; }
    int vocab_size() const override { return 32000; }
    ModelFamily family() const override { return ModelFamily::DiffusionGemma; }

    bool DiffusionEncode(Context&, const int*, int seqLen, std::string*) override {
        encoded_tokens_ += seqLen;
        return true;
    }
    Tensor& DiffusionDecodeCanvas(
        Context&, const int*, const sycl::ext::oneapi::bfloat16*, int, float) override {
        throw std::runtime_error("unused");
    }
    Tensor& DiffusionComputeSoftEmbeds(Context&, Tensor&, int) override {
        throw std::runtime_error("unused");
    }
    int DiffusionHiddenSize() const noexcept override { return 2048; }
    void DiffusionLastSoftEmbedTiming(double& softmaxSubmitMs, double& gemmSubmitMs) const noexcept override {
        softmaxSubmitMs = 1.25;
        gemmSubmitMs = 2.5;
    }
    void RunBlockDiffusionWarmup(Context&, const ModelSpec&) override {}

    int encoded_tokens() const noexcept { return encoded_tokens_; }

private:
    int encoded_tokens_ = 0;
};

void test_diffusion_capability_opt_in() {
    DiffusionMockBackend backend;
    const IModelBackend& cbackend = backend;
    expect(backend.AsDiffusionCapability() == &backend, "AsDiffusionCapability must return backend");
    expect(cbackend.AsDiffusionCapability() == &backend, "const AsDiffusionCapability must return backend");
    expect(backend.AsDiffusionCapability()->DiffusionHiddenSize() == 2048, "DiffusionHiddenSize mismatch");
    expect(backend.AsDiffusionCapability()->DiffusionArgmaxDevice() == nullptr, "default argmax device must be null");
    expect(backend.AsDiffusionCapability()->DiffusionEntropyDevice() == nullptr, "default entropy device must be null");
    double softmax_ms = 0.0;
    double gemm_ms = 0.0;
    cbackend.AsDiffusionCapability()->DiffusionLastSoftEmbedTiming(softmax_ms, gemm_ms);
    expect(softmax_ms == 1.25 && gemm_ms == 2.5, "DiffusionLastSoftEmbedTiming mismatch");
}

void test_policy_and_reverse_teardown_order() {
    std::vector<std::string> log;
    CapabilityAwareMockBackend backend(&log);

    aila::ExecutionPolicy policy{};
    policy.kv_quant = true;
    policy.kv_quant_int8 = true;
    backend.SetExecutionPolicy(policy);
    expect(backend.policy_set(), "SetExecutionPolicy should record policy");
    expect(backend.policy().kv_quant && backend.policy().kv_quant_int8,
           "SetExecutionPolicy should propagate kv_quant fields");
    expect(backend.AsVisionCapability() == &backend, "AsVisionCapability must return backend");
    expect(backend.VisionEnabled(), "vision must start enabled");
    expect(backend.VisionImageTokenId() == 151655, "vision image token id mismatch");
    expect(!backend.AlwaysTryLoadVision(), "default AlwaysTryLoadVision must be false");

    // Attach first speculative capability, then replace it and verify old one shuts down cleanly.
    backend.AttachSpeculativeCapability(
        std::make_unique<RecordingSpeculativeCapability>(&log, "spec1", 2));
    expect(backend.AsSpeculativeCapability() != nullptr, "spec1 must be attached");
    expect(backend.AsSpeculativeCapability()->SupportsDecodeWindow(), "spec1 must support decode window");
    expect(backend.AsSpeculativeCapability()->MaxDecodeWindowWidth() == 2, "spec1 width mismatch");

    backend.AttachSpeculativeCapability(
        std::make_unique<RecordingSpeculativeCapability>(&log, "spec2", 4));
    expect(backend.AsSpeculativeCapability() != nullptr, "spec2 must be attached");
    expect(backend.AsSpeculativeCapability()->MaxDecodeWindowWidth() == 4, "spec2 width mismatch");

    // ReleaseAttachedCapabilities must shut down & destroy speculative before releasing vision.
    backend.ReleaseAttachedCapabilities();
    expect(backend.AsSpeculativeCapability() == nullptr, "speculative must be cleared after release");
    expect(!backend.VisionEnabled(), "vision must be released after ReleaseAttachedCapabilities");
    expect(backend.VisionImageTokenId() == -1, "vision image token id must be reset after release");

    expect(log.size() == 5, "expected 5 lifecycle events");
    expect(log[0] == "shutdown:spec1", "event 0 must shutdown spec1");
    expect(log[1] == "destroy:spec1", "event 1 must destroy spec1");
    expect(log[2] == "shutdown:spec2", "event 2 must shutdown spec2");
    expect(log[3] == "destroy:spec2", "event 3 must destroy spec2");
    expect(log[4] == "release:vision", "event 4 must release vision after speculative teardown");
}

class PipelineMockBackend final : public IModelBackend, public IPipelineParallelCapability {
public:
    PipelineMockBackend() {
        plan_ = aila::pipeline::PipelinePlan::SingleStage(40, 0);
        spec_ = plan_.Head();
    }
    IPipelineParallelCapability* AsPipelineParallelCapability() noexcept override { return this; }
    const IPipelineParallelCapability* AsPipelineParallelCapability() const noexcept override { return this; }

    bool load(Context&, ModelWeights&, const ModelSpec&, int, std::string*) override { return true; }
    Tensor& forward(Context&, const int*, int) override { throw std::runtime_error("unused"); }
    void reset() override {}
    bool truncate_kv_cache(int) override { return true; }
    int max_seq_len() const override { return 4096; }
    int vocab_size() const override { return 32000; }
    ModelFamily family() const override { return ModelFamily::Qwen4Exp; }

    void ConfigurePipeline(const aila::pipeline::PipelineConfig& config) override {
        configured_ = config;
    }
    int PreferredLayerAlignment() const noexcept override { return 4; }
    bool IsPipelineEnabled() const noexcept override { return plan_.Enabled(); }
    const aila::pipeline::PipelineStageSpec& StageSpec() const noexcept override { return spec_; }
    const aila::pipeline::PipelinePlan* ActivePipelinePlan() const noexcept override { return &plan_; }
    bool SupportsPipelinePingPong() const noexcept override { return true; }

    const aila::pipeline::PipelineConfig& configured() const noexcept { return configured_; }

private:
    aila::pipeline::PipelineConfig configured_{};
    aila::pipeline::PipelinePlan plan_{};
    aila::pipeline::PipelineStageSpec spec_{};
};

void test_pipeline_parallel_capability_opt_in() {
    PipelineMockBackend backend;
    const IModelBackend& cbackend = backend;
    expect(backend.AsPipelineParallelCapability() == &backend, "AsPipelineParallelCapability must return backend");
    expect(cbackend.AsPipelineParallelCapability() == &backend, "const AsPipelineParallelCapability must return backend");
    expect(backend.PreferredLayerAlignment() == 4, "PreferredLayerAlignment mismatch");
    expect(backend.SupportsPipelinePingPong(), "SupportsPipelinePingPong mismatch");
    expect(backend.ActivePipelinePlan() != nullptr && backend.ActivePipelinePlan()->total_layers == 40,
           "ActivePipelinePlan mismatch");
    aila::pipeline::PipelineConfig cfg{};
    cfg.device_indices = {0, 1};
    backend.AsPipelineParallelCapability()->ConfigurePipeline(cfg);
    expect(backend.configured().device_indices == std::vector<int>({0, 1}), "ConfigurePipeline mismatch");
}

}  // namespace

int main() {
    try {
        test_default_capability_accessors_return_null();
        test_diffusion_capability_opt_in();
        test_pipeline_parallel_capability_opt_in();
        test_policy_and_reverse_teardown_order();
        std::cout << "AilaBackendCapabilityTests: passed\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << ex.what() << "\n";
        return 1;
    }
}
