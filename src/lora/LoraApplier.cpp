#include "LoraApplier.hpp"
#include "base/Profiling.hpp"

#include <sycl/sycl.hpp>
#include <limits>
#include <stdexcept>
#include <unordered_set>

using bf16 = sycl::ext::oneapi::bfloat16;

namespace aila::lora {

namespace {

bool ParseNonNegativeInt(std::string_view sv, int& out) {
    if (sv.empty()) return false;
    int64_t val = 0;
    for (char ch : sv) {
        if (ch < '0' || ch > '9') return false;
        val = val * 10 + (ch - '0');
        if (val > std::numeric_limits<int>::max()) return false;
    }
    out = static_cast<int>(val);
    return true;
}

} // namespace

ParsedLoraWeightKey ParseWeightKey(const std::string& weight_name) {
    ParsedLoraWeightKey res{};
    if (weight_name.empty()) return res;

    std::string_view s(weight_name);

    constexpr std::string_view kWeightSuffix = ".weight";
    if (s.size() > kWeightSuffix.size() &&
        s.substr(s.size() - kWeightSuffix.size()) == kWeightSuffix) {
        s.remove_suffix(kWeightSuffix.size());
    }

    constexpr std::string_view kPeftWrapper = "base_model.model.";
    if (s.size() > kPeftWrapper.size() && s.substr(0, kPeftWrapper.size()) == kPeftWrapper) {
        s.remove_prefix(kPeftWrapper.size());
    }

    constexpr std::string_view kLayerPrefixes[] = {
        "model.encoder.language_model.layers.",
        "model.language_model.layers.",
        "language_model.model.layers.",
        "thinker.model.layers.",
        "model.layers.",
        "layers.",
    };

    for (std::string_view prefix : kLayerPrefixes) {
        if (s.size() > prefix.size() && s.substr(0, prefix.size()) == prefix) {
            std::string_view rest = s.substr(prefix.size());
            const size_t dot = rest.find('.');
            if (dot == std::string_view::npos || dot == 0 || dot + 1 >= rest.size()) {
                return res;
            }
            int layer_idx = -1;
            if (!ParseNonNegativeInt(rest.substr(0, dot), layer_idx)) {
                return res;
            }
            res.valid = true;
            res.layer_index = layer_idx;
            res.module_suffix = std::string(rest.substr(dot + 1));
            return res;
        }
    }

    constexpr std::string_view kGlobalPrefixes[] = {
        "model.encoder.language_model.",
        "model.language_model.",
        "language_model.model.",
        "thinker.model.",
        "model.",
    };
    for (std::string_view prefix : kGlobalPrefixes) {
        if (s.size() > prefix.size() && s.substr(0, prefix.size()) == prefix) {
            s.remove_prefix(prefix.size());
            break;
        }
    }

    if (s.empty()) return res;
    res.valid = true;
    res.layer_index = std::nullopt;
    res.module_suffix = std::string(s);
    return res;
}

bool LoraBindable::Valid() const noexcept {
    return std::visit([](auto&& p) -> bool {
        using T = std::decay_t<decltype(p)>;
        if constexpr (std::is_same_v<T, std::monostate>) {
            return false;
        } else if constexpr (std::is_same_v<T, Projection*>) {
            return p != nullptr && p->Valid();
        } else if constexpr (std::is_same_v<T, Linear*>) {
            return p != nullptr && p->weight() != nullptr && p->in_features() > 0 && p->out_features() > 0;
        } else if constexpr (std::is_same_v<T, Bnb4BitLinear*>) {
            return p != nullptr && p->in_features() > 0 && p->out_features() > 0;
        } else {
            return p != nullptr && p->valid();
        }
    }, ptr_);
}

int LoraBindable::InFeatures() const noexcept {
    return std::visit([](auto&& p) -> int {
        using T = std::decay_t<decltype(p)>;
        if constexpr (std::is_same_v<T, std::monostate>) {
            return 0;
        } else if constexpr (std::is_same_v<T, Projection*>) {
            return p ? p->InFeatures() : 0;
        } else {
            return p ? p->in_features() : 0;
        }
    }, ptr_);
}

int LoraBindable::OutFeatures() const noexcept {
    return std::visit([](auto&& p) -> int {
        using T = std::decay_t<decltype(p)>;
        if constexpr (std::is_same_v<T, std::monostate>) {
            return 0;
        } else if constexpr (std::is_same_v<T, Projection*>) {
            return p ? p->OutFeatures() : 0;
        } else {
            return p ? p->out_features() : 0;
        }
    }, ptr_);
}

void LoraBindable::SetLora(std::vector<LoraAttachment>&& attachments) const {
    std::visit([&](auto&& p) {
        using T = std::decay_t<decltype(p)>;
        if constexpr (std::is_same_v<T, std::monostate>) {
            return;
        } else if constexpr (std::is_same_v<T, Projection*>) {
            if (p) p->SetLora(std::move(attachments));
        } else {
            if (p) p->set_lora(std::move(attachments));
        }
    }, ptr_);
}

void LoraBindable::ClearLora() const noexcept {
    std::visit([](auto&& p) {
        using T = std::decay_t<decltype(p)>;
        if constexpr (std::is_same_v<T, std::monostate>) {
            return;
        } else if constexpr (std::is_same_v<T, Projection*>) {
            if (p) p->ClearLora();
        } else {
            if (p) p->clear_lora();
        }
    }, ptr_);
}

const void* LoraBindable::Identity() const noexcept {
    return std::visit([](auto&& p) -> const void* {
        using T = std::decay_t<decltype(p)>;
        if constexpr (std::is_same_v<T, std::monostate>) {
            return nullptr;
        } else {
            return static_cast<const void*>(p);
        }
    }, ptr_);
}

std::string LoraTargetRegistry::MakeKey(std::optional<int> layer, const std::string& suffix) {
    if (layer.has_value()) {
        return "L" + std::to_string(*layer) + ":" + suffix;
    }
    return "G:" + suffix;
}

size_t LoraTargetRegistry::RegisterTarget(LoraBindable target, int in_features, int out_features) {
    const void* id = target.Identity();
    if (id != nullptr) {
        auto it = ptr_to_index_.find(id);
        if (it != ptr_to_index_.end()) {
            return it->second;
        }
    }
    const size_t idx = targets_.size();
    targets_.push_back(RegisteredTarget{target, in_features, out_features});
    if (id != nullptr) {
        ptr_to_index_[id] = idx;
    }
    return idx;
}

void LoraTargetRegistry::AddSingle(int layer, const std::string& suffix, LoraBindable target) {
    if (!target.Valid()) return;
    const int in_f = target.InFeatures();
    const int out_f = target.OutFeatures();
    const size_t idx = RegisterTarget(target, in_f, out_f);
    bindings_[MakeKey(layer, suffix)] = SliceBinding{idx, 0, out_f};
}

void LoraTargetRegistry::AddGlobal(const std::string& suffix, LoraBindable target) {
    if (!target.Valid()) return;
    const int in_f = target.InFeatures();
    const int out_f = target.OutFeatures();
    const size_t idx = RegisterTarget(target, in_f, out_f);
    bindings_[MakeKey(std::nullopt, suffix)] = SliceBinding{idx, 0, out_f};
}

void LoraTargetRegistry::AddFused(int layer, LoraBindable target,
                                  std::initializer_list<FusedLoraSlice> slices) {
    if (!target.Valid()) return;
    const int in_f = target.InFeatures();
    const int out_f = target.OutFeatures();
    int total_rows = 0;
    for (const auto& s : slices) {
        if (s.rows <= 0) {
            throw std::invalid_argument("LoraTargetRegistry::AddFused: slice '" + s.suffix + "' has non-positive rows");
        }
        total_rows += s.rows;
    }
    if (total_rows != out_f) {
        throw std::invalid_argument(
            "LoraTargetRegistry::AddFused: slice row sum (" + std::to_string(total_rows) +
            ") != target out_features (" + std::to_string(out_f) + ") at layer " + std::to_string(layer));
    }
    const size_t idx = RegisterTarget(target, in_f, out_f);
    int offset = 0;
    for (const auto& s : slices) {
        bindings_[MakeKey(layer, s.suffix)] = SliceBinding{idx, offset, s.rows};
        offset += s.rows;
    }
}

void LoraTargetRegistry::RejectSlice(int layer, const std::string& suffix, std::string reason) {
    rejected_[MakeKey(layer, suffix)] = std::move(reason);
}

void LoraTargetRegistry::AddMockSingle(int layer, const std::string& suffix,
                                       int in_features, int out_features) {
    const size_t idx = RegisterTarget(LoraBindable{}, in_features, out_features);
    bindings_[MakeKey(layer, suffix)] = SliceBinding{idx, 0, out_features};
}

void LoraTargetRegistry::AddMockFused(int layer, int in_features, int out_features,
                                      std::initializer_list<FusedLoraSlice> slices) {
    int total_rows = 0;
    for (const auto& s : slices) {
        if (s.rows <= 0) {
            throw std::invalid_argument("LoraTargetRegistry::AddMockFused: slice has non-positive rows");
        }
        total_rows += s.rows;
    }
    if (total_rows != out_features) {
        throw std::invalid_argument("LoraTargetRegistry::AddMockFused: slice row sum != out_features");
    }
    const size_t idx = RegisterTarget(LoraBindable{}, in_features, out_features);
    int offset = 0;
    for (const auto& s : slices) {
        bindings_[MakeKey(layer, s.suffix)] = SliceBinding{idx, offset, s.rows};
        offset += s.rows;
    }
}

bool LoraApplier::PlanApply(const LoraAdapter& adapter,
                            const LoraTargetRegistry& registry,
                            const LoraApplyOptions& options,
                            LoraApplyPlan& out_plan,
                            std::string* error_message) {
    out_plan = LoraApplyPlan{};
    const char* tag = options.log_tag ? options.log_tag : "LoRA";

    if (adapter.pairs.empty()) {
        if (options.require_at_least_one) {
            if (error_message) {
                *error_message = std::string(tag) + ": LoRA adapter contains no weight pairs";
            }
            return false;
        }
        return true;
    }

    std::unordered_set<size_t> touched;
    for (const auto& pair : adapter.pairs) {
        const ParsedLoraWeightKey parsed = ParseWeightKey(pair.weight_name);
        if (!parsed.valid) {
            ++out_plan.skipped_pairs;
            continue;
        }
        const std::string key = LoraTargetRegistry::MakeKey(parsed.layer_index, parsed.module_suffix);

        if (auto rej_it = registry.Rejected().find(key); rej_it != registry.Rejected().end()) {
            if (error_message) {
                *error_message = std::string(tag) + ": unsupported LoRA target '" +
                                 pair.weight_name + "': " + rej_it->second;
            }
            return false;
        }

        auto bind_it = registry.Bindings().find(key);
        if (bind_it == registry.Bindings().end()) {
            ++out_plan.skipped_pairs;
            continue;
        }

        const auto& binding = bind_it->second;
        const auto& target = registry.Targets()[binding.target_index];

        if (pair.r <= 0 || pair.in_features <= 0 || pair.out_features <= 0) {
            if (error_message) {
                *error_message = std::string(tag) + ": invalid LoRA shape for '" + pair.weight_name + "'";
            }
            return false;
        }
        if (pair.in_features != target.in_features || pair.out_features != binding.output_rows) {
            if (error_message) {
                *error_message = std::string(tag) + ": LoRA shape mismatch for '" + pair.weight_name +
                                 "' (expected [" + std::to_string(binding.output_rows) + ", " +
                                 std::to_string(target.in_features) + "], got [" +
                                 std::to_string(pair.out_features) + ", " +
                                 std::to_string(pair.in_features) + "])";
            }
            return false;
        }
        const size_t need_a = static_cast<size_t>(pair.r) * static_cast<size_t>(pair.in_features);
        const size_t need_b = static_cast<size_t>(pair.out_features) * static_cast<size_t>(pair.r);
        if (pair.lora_a.size() < need_a || pair.lora_b.size() < need_b) {
            if (error_message) {
                *error_message = std::string(tag) + ": truncated LoRA data buffer for '" + pair.weight_name + "'";
            }
            return false;
        }

        out_plan.attachments.push_back(PlannedLoraAttachment{
            &pair,
            binding.target_index,
            binding.output_offset,
            binding.output_rows,
        });
        touched.insert(binding.target_index);
    }

    out_plan.touched_targets = static_cast<int>(touched.size());
    if (options.require_at_least_one && out_plan.attachments.empty()) {
        if (error_message) {
            *error_message = std::string(tag) + ": no LoRA adapter weights matched any supported projection";
        }
        return false;
    }
    return true;
}

bool LoraApplier::Apply(Context& ctx,
                        const LoraAdapter& adapter,
                        const LoraTargetRegistry& registry,
                        const LoraApplyOptions& options,
                        LoraApplyResult* out_result,
                        std::string* error_message) {
    LoraApplyPlan plan;
    if (!PlanApply(adapter, registry, options, plan, error_message)) {
        return false;
    }

    const float scaling = adapter.config.scaling;
    auto upload_f32_to_bf16 = [&](const std::vector<float>& f32_data,
                                  int rows, int cols) -> Tensor {
        const size_t n = static_cast<size_t>(rows) * static_cast<size_t>(cols);
        std::vector<bf16> bf16_data(n);
        for (size_t i = 0; i < n; ++i) {
            bf16_data[i] = bf16(f32_data[i]);
        }
        Tensor t = Tensor::allocate(ctx, {static_cast<int64_t>(rows), static_cast<int64_t>(cols)},
                                    aila::DType::bf16);
        ctx.memcpy_h2d(t.data(), bf16_data.data(), n * sizeof(bf16));
        return t;
    };

    std::vector<std::vector<LoraAttachment>> staged(registry.Targets().size());
    for (const auto& item : plan.attachments) {
        const LoraPair& pair = *item.pair;
        LoraAttachment att;
        att.lora_a = upload_f32_to_bf16(pair.lora_a, pair.r, pair.in_features);
        att.lora_b = upload_f32_to_bf16(pair.lora_b, pair.out_features, pair.r);
        att.scaling = scaling;
        att.output_offset = item.output_offset;
        att.output_rows = item.output_rows;
        staged[item.target_index].push_back(std::move(att));
    }
    ctx.synchronize();

    for (size_t i = 0; i < registry.Targets().size(); ++i) {
        const auto& target = registry.Targets()[i].target;
        if (!target.Valid()) continue;
        if (staged[i].empty()) {
            target.ClearLora();
        } else {
            target.SetLora(std::move(staged[i]));
        }
    }

    if (out_result) {
        out_result->applied_pairs = static_cast<int>(plan.attachments.size());
        out_result->skipped_pairs = plan.skipped_pairs;
        out_result->touched_targets = plan.touched_targets;
    }

    const char* tag = options.log_tag ? options.log_tag : "LoRA";
    AILA_LOG_INFO("[%s] Runtime LoRA applied: pairs=%zu targets=%d skipped=%d (r=%d scaling=%.2f)",
                  tag, plan.attachments.size(), plan.touched_targets, plan.skipped_pairs,
                  adapter.config.r, adapter.config.scaling);
    return true;
}

} // namespace aila::lora
