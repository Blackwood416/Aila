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
    RecordingSpeculativeCapability(std::vector<std::string>* log, std::string tag)
        : log_(log), tag_(std::move(tag)) {}

    ~RecordingSpeculativeCapability() override {
        if (log_) {
            log_->push_back("destroy:" + tag_);
        }
    }

    std::string ModeName() const override { return tag_; }
    bool IsActive() const noexcept override { return active_; }
    void SetEnabled(bool enabled) override { active_ = enabled; }
    bool SupportsSessionMode() const noexcept override { return false; }
    void Reset() override {
        if (log_) {
            log_->push_back("reset:" + tag_);
        }
    }
    void Shutdown() noexcept override {
        active_ = false;
        if (log_) {
            log_->push_back("shutdown:" + tag_);
        }
    }

private:
    std::vector<std::string>* log_ = nullptr;
    std::string tag_;
    bool active_ = true;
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

    bool HasVisionEncoder() const noexcept override { return vision_loaded_; }
    bool LoadVisionEncoder(Context&, ModelWeights&, const ModelSpec&, std::string*) override {
        vision_loaded_ = true;
        return true;
    }
    void ReleaseVisionEncoder() noexcept override {
        vision_loaded_ = false;
        if (log_) {
            log_->push_back("release:vision");
        }
    }
    IVisionEncoder* GetVisionEncoder() noexcept override { return nullptr; }
    const IVisionEncoder* GetVisionEncoder() const noexcept override { return nullptr; }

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

    // Attach first speculative capability, then replace it and verify old one shuts down cleanly.
    backend.AttachSpeculativeCapability(
        std::make_unique<RecordingSpeculativeCapability>(&log, "spec1"));
    expect(backend.AsSpeculativeCapability() != nullptr, "spec1 must be attached");
    expect(backend.AsSpeculativeCapability()->ModeName() == "spec1", "spec1 ModeName mismatch");

    backend.AttachSpeculativeCapability(
        std::make_unique<RecordingSpeculativeCapability>(&log, "spec2"));
    expect(backend.AsSpeculativeCapability() != nullptr, "spec2 must be attached");
    expect(backend.AsSpeculativeCapability()->ModeName() == "spec2", "spec2 ModeName mismatch");

    // ReleaseAttachedCapabilities must shut down & destroy speculative before releasing vision.
    backend.ReleaseAttachedCapabilities();
    expect(backend.AsSpeculativeCapability() == nullptr, "speculative must be cleared after release");
    expect(!backend.HasVisionEncoder(), "vision must be released after ReleaseAttachedCapabilities");

    expect(log.size() == 5, "expected 5 lifecycle events");
    expect(log[0] == "shutdown:spec1", "event 0 must shutdown spec1");
    expect(log[1] == "destroy:spec1", "event 1 must destroy spec1");
    expect(log[2] == "shutdown:spec2", "event 2 must shutdown spec2");
    expect(log[3] == "destroy:spec2", "event 3 must destroy spec2");
    expect(log[4] == "release:vision", "event 4 must release vision after speculative teardown");
}

}  // namespace

int main() {
    try {
        test_default_capability_accessors_return_null();
        test_policy_and_reverse_teardown_order();
        std::cout << "AilaBackendCapabilityTests: passed\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << ex.what() << "\n";
        return 1;
    }
}
