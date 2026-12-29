#pragma once

#include "LoraLoader.hpp"
#include "ops/LoraRuntime.hpp"
#include "ops/Projection.hpp"

#include <initializer_list>
#include <optional>
#include <string>
#include <unordered_map>
#include <variant>
#include <vector>

namespace aila::lora {

struct ParsedLoraWeightKey {
    bool valid = false;
    std::optional<int> layer_index; // std::nullopt for global targets (e.g., lm_head)
    std::string module_suffix;      // e.g., "self_attn.q_proj", "mlp.gate_proj", "lm_head"
};

ParsedLoraWeightKey ParseWeightKey(const std::string& weight_name);

class LoraBindable {
public:
    LoraBindable() = default;
    LoraBindable(Projection* p) noexcept : ptr_(p) {}
    LoraBindable(Linear* l) noexcept : ptr_(l) {}
    LoraBindable(Bnb4BitLinear* b) noexcept : ptr_(b) {}
    LoraBindable(MlxAffineLinear* m) noexcept : ptr_(m) {}

    bool Valid() const noexcept;
    int InFeatures() const noexcept;
    int OutFeatures() const noexcept;
    void SetLora(std::vector<LoraAttachment>&& attachments) const;
    void ClearLora() const noexcept;
    const void* Identity() const noexcept;

private:
    std::variant<std::monostate, Projection*, Linear*, Bnb4BitLinear*, MlxAffineLinear*> ptr_;
};

struct FusedLoraSlice {
    std::string suffix;
    int rows = 0;
};

struct LoraApplyOptions {
    bool require_at_least_one = true;
    const char* log_tag = "LoRA";
};

struct LoraApplyResult {
    int applied_pairs = 0;
    int skipped_pairs = 0;
    int touched_targets = 0;
};

struct PlannedLoraAttachment {
    const LoraPair* pair = nullptr;
    size_t target_index = 0;
    int output_offset = 0;
    int output_rows = 0;
};

struct LoraApplyPlan {
    std::vector<PlannedLoraAttachment> attachments;
    int skipped_pairs = 0;
    int touched_targets = 0;
};

class LoraTargetRegistry {
public:
    struct RegisteredTarget {
        LoraBindable target;
        int in_features = 0;
        int out_features = 0;
    };

    struct SliceBinding {
        size_t target_index = 0;
        int output_offset = 0;
        int output_rows = 0;
    };

    void AddSingle(int layer, const std::string& suffix, LoraBindable target);
    void AddGlobal(const std::string& suffix, LoraBindable target);
    void AddFused(int layer, LoraBindable target,
                  std::initializer_list<FusedLoraSlice> slices);
    void RejectSlice(int layer, const std::string& suffix, std::string reason);

    void AddMockSingle(int layer, const std::string& suffix, int in_features, int out_features);
    void AddMockFused(int layer, int in_features, int out_features,
                      std::initializer_list<FusedLoraSlice> slices);

    const std::vector<RegisteredTarget>& Targets() const noexcept { return targets_; }
    const std::unordered_map<std::string, SliceBinding>& Bindings() const noexcept { return bindings_; }
    const std::unordered_map<std::string, std::string>& Rejected() const noexcept { return rejected_; }

    static std::string MakeKey(std::optional<int> layer, const std::string& suffix);

private:
    size_t RegisterTarget(LoraBindable target, int in_features, int out_features);

    std::vector<RegisteredTarget> targets_;
    std::unordered_map<const void*, size_t> ptr_to_index_;
    std::unordered_map<std::string, SliceBinding> bindings_;
    std::unordered_map<std::string, std::string> rejected_;
};

class LoraApplier {
public:
    static bool PlanApply(const LoraAdapter& adapter,
                          const LoraTargetRegistry& registry,
                          const LoraApplyOptions& options,
                          LoraApplyPlan& out_plan,
                          std::string* error_message = nullptr);

    static bool Apply(Context& ctx,
                      const LoraAdapter& adapter,
                      const LoraTargetRegistry& registry,
                      const LoraApplyOptions& options = {},
                      LoraApplyResult* out_result = nullptr,
                      std::string* error_message = nullptr);
};

} // namespace aila::lora
