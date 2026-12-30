#pragma once

#include "core/GpuTopologyGuard.hpp"
#include "core/pipeline/PipelineConfig.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace aila::pipeline {

// Immutable per-stage slice produced by BuildPipelinePlan (model-agnostic).
struct PipelineStageSpec {
    int stage_id = 0;
    int stage_count = 1;
    int device_index = 0;
    int layer_begin = 0;
    int layer_end = -1; // -1 => full model (total_layers)
    int total_stages_on_device = 1;
    // Remaining stages sharing `device_index` from `stage_id..stage_count-1`.
    // Sequential stage loading uses this as the VRAM divisor because earlier stages
    // on the same card have already deducted their footprint from DXGI available VRAM.
    int vram_share_divisor = 1;

    bool is_first_stage() const noexcept { return stage_id == 0; }
    bool is_last_stage() const noexcept { return stage_id + 1 >= stage_count; }
    bool is_pipeline() const noexcept { return stage_count > 1; }

    int eff_layer_begin(int total_layers) const noexcept {
        return std::clamp(layer_begin, 0, std::max(0, total_layers));
    }
    int eff_layer_end(int total_layers) const noexcept {
        const int b = eff_layer_begin(total_layers);
        if (layer_end < 0) return std::max(0, total_layers);
        return std::clamp(layer_end, b, std::max(0, total_layers));
    }
    int layer_count(int total_layers) const noexcept {
        return eff_layer_end(total_layers) - eff_layer_begin(total_layers);
    }
    bool owns_layer(int layer_idx, int total_layers) const noexcept {
        return layer_idx >= eff_layer_begin(total_layers) && layer_idx < eff_layer_end(total_layers);
    }
    int local_layer_index(int layer_idx, int total_layers) const noexcept {
        if (!owns_layer(layer_idx, total_layers)) return -1;
        return layer_idx - eff_layer_begin(total_layers);
    }
};

struct PipelinePlan {
    PipelineConfig config{};
    int total_layers = 0;
    int layer_alignment = 1;
    bool auto_split_used = false;
    bool distinct_devices = true;
    std::vector<PipelineStageSpec> stages;
    std::vector<std::string> warnings;

    bool Enabled() const noexcept { return stages.size() >= 2; }
    int StageCount() const noexcept { return static_cast<int>(stages.size()); }
    const PipelineStageSpec& Head() const { return stages.front(); }
    const PipelineStageSpec& Tail() const { return stages.back(); }

    std::string FormatSplit() const {
        std::string out;
        for (size_t i = 0; i < stages.size(); ++i) {
            if (i > 0) out += ", ";
            out += std::to_string(stages[i].layer_count(total_layers));
        }
        return out;
    }

    static PipelinePlan SingleStage(int total_layers, int device_index = 0) {
        PipelinePlan plan{};
        plan.total_layers = total_layers;
        plan.layer_alignment = 1;
        plan.distinct_devices = true;
        PipelineStageSpec s{};
        s.stage_id = 0;
        s.stage_count = 1;
        s.device_index = device_index;
        s.layer_begin = 0;
        s.layer_end = total_layers;
        s.total_stages_on_device = 1;
        s.vram_share_divisor = 1;
        plan.stages.push_back(s);
        return plan;
    }
};

struct PipelinePlanResult {
    bool ok = false;
    PipelinePlan plan{};
    std::string error;
};

// Pure-CPU planner validating topology, resolving auto/explicit layer splits with
// configurable alignment, and computing per-stage VRAM share divisors.
inline PipelinePlanResult BuildPipelinePlan(
    const PipelineConfig& config,
    int total_layers,
    int layer_alignment,
    bool has_speculative_tail,
    const std::vector<aila::multigpu::GpuDeviceProfile>& gpu_profiles) {
    PipelinePlanResult res{};
    if (total_layers <= 0) {
        res.error = "PipelinePlan requires positive total_layers";
        return res;
    }
    if (config.device_indices.size() < 2) {
        const int single_dev = config.device_indices.empty() ? 0 : config.device_indices[0];
        if (single_dev < 0) {
            res.error = "AILA_PP_DEVICES contains negative device index (" + std::to_string(single_dev) + ")";
            return res;
        }
        if (!config.layer_splits.empty()) {
            if (config.layer_splits.size() != 1) {
                res.error = "AILA_PP_SPLIT entry count (" + std::to_string(config.layer_splits.size()) +
                            ") does not match stage count (1)";
                return res;
            }
            if (config.layer_splits[0] <= 0) {
                res.error = "AILA_PP_SPLIT entries must be positive";
                return res;
            }
            if (config.layer_splits[0] != total_layers) {
                res.error = "AILA_PP_SPLIT sum (" + std::to_string(config.layer_splits[0]) +
                            ") does not match num_hidden_layers (" + std::to_string(total_layers) + ")";
                return res;
            }
        }
        res.ok = true;
        res.plan = PipelinePlan::SingleStage(total_layers, single_dev);
        res.plan.config = config;
        res.plan.layer_alignment = std::max(1, layer_alignment);
        return res;
    }

    const auto topo = aila::multigpu::ValidatePpTopology(
        config.device_indices,
        gpu_profiles,
        config.allow_unsupported_gpu,
        config.allow_igpu,
        config.allow_virtual_pp);
    if (!topo.ok) {
        res.error = topo.error;
        return res;
    }

    const int stages = static_cast<int>(config.device_indices.size());
    std::vector<int> splits = config.layer_splits;
    bool auto_split = false;

    if (!splits.empty() && static_cast<int>(splits.size()) != stages) {
        res.error = "AILA_PP_SPLIT entry count (" + std::to_string(splits.size()) +
                    ") does not match stage count (" + std::to_string(stages) + ")";
        return res;
    }

    if (splits.empty()) {
        auto_split = true;
        std::vector<uint64_t> stage_vram(static_cast<size_t>(stages), 0);
        for (int s = 0; s < stages; ++s) {
            const int d = config.device_indices[static_cast<size_t>(s)];
            const auto it = std::find_if(
                gpu_profiles.begin(), gpu_profiles.end(),
                [d](const aila::multigpu::GpuDeviceProfile& g) { return g.l0_index == d; });
            if (it != gpu_profiles.end()) {
                stage_vram[static_cast<size_t>(s)] = it->vram_bytes;
            } else if (d >= 0 && static_cast<size_t>(d) < gpu_profiles.size() &&
                       gpu_profiles[static_cast<size_t>(d)].l0_index < 0) {
                stage_vram[static_cast<size_t>(s)] = gpu_profiles[static_cast<size_t>(d)].vram_bytes;
            }
        }
        splits = aila::multigpu::ComputeVramWeightedPpSplit(
            total_layers, stage_vram, has_speculative_tail, std::max(1, layer_alignment));
    }

    int sum_layers = 0;
    for (int n : splits) {
        if (n <= 0) {
            res.error = "AILA_PP_SPLIT entries must be positive";
            return res;
        }
        sum_layers += n;
    }
    if (sum_layers != total_layers) {
        res.error = "AILA_PP_SPLIT sum (" + std::to_string(sum_layers) +
                    ") does not match num_hidden_layers (" + std::to_string(total_layers) + ")";
        return res;
    }

    PipelinePlan plan{};
    plan.config = config;
    plan.total_layers = total_layers;
    plan.layer_alignment = std::max(1, layer_alignment);
    plan.auto_split_used = auto_split;
    plan.warnings = topo.warnings;
    plan.distinct_devices = true;
    for (int i = 0; i < stages; ++i) {
        for (int j = i + 1; j < stages; ++j) {
            if (config.device_indices[static_cast<size_t>(i)] ==
                config.device_indices[static_cast<size_t>(j)]) {
                plan.distinct_devices = false;
            }
        }
    }

    plan.stages.reserve(static_cast<size_t>(stages));
    int cursor = 0;
    for (int s = 0; s < stages; ++s) {
        const int dev = config.device_indices[static_cast<size_t>(s)];
        int total_on_dev = 0;
        int remaining_on_dev = 0;
        for (int k = 0; k < stages; ++k) {
            if (config.device_indices[static_cast<size_t>(k)] == dev) {
                ++total_on_dev;
                if (k >= s) ++remaining_on_dev;
            }
        }
        PipelineStageSpec spec{};
        spec.stage_id = s;
        spec.stage_count = stages;
        spec.device_index = dev;
        spec.layer_begin = cursor;
        spec.layer_end = cursor + splits[static_cast<size_t>(s)];
        spec.total_stages_on_device = std::max(1, total_on_dev);
        spec.vram_share_divisor = std::max(1, remaining_on_dev);
        cursor += splits[static_cast<size_t>(s)];
        plan.stages.push_back(spec);
    }

    res.ok = true;
    res.plan = std::move(plan);
    return res;
}

} // namespace aila::pipeline
