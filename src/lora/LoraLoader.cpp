#include "LoraLoader.hpp"
#include "LoraConfig.hpp"
#include "base/Profiling.hpp"
#include "utils/MemoryMappedFile.hpp"
#include "simdjson.h"
#include <aurex/aurex.hpp>
#include <string>
#include <vector>
#include <unordered_map>
#include <cstring>
#include <cstdint>
#include <memory>

using bf16 = sycl::ext::oneapi::bfloat16;

namespace aila {
namespace lora {

// ============================================================
// PEFT key → Aila base weight name
// "base_model.model.model.layers.N.self_attn.q_proj.lora_A.weight"
//   → "model.layers.N.self_attn.q_proj.weight"
// ============================================================

std::string LoraLoader::peft_key_to_base_name(const std::string& lora_key) {
    const std::string lora_a_suffix = ".lora_A.weight";
    const std::string lora_b_suffix = ".lora_B.weight";

    std::string result;
    const std::vector<std::string> prefixes = {
        "base_model.model.model.encoder.language_model.",
        "base_model.model.model.language_model.",
        "base_model.model.model.",
        "base_model.model.",
    };
    for (const std::string& prefix : prefixes) {
        if (lora_key.size() > prefix.size() &&
            lora_key.compare(0, prefix.size(), prefix) == 0) {
            result = lora_key.substr(prefix.size());
            break;
        }
    }
    if (result.empty()) return "";
    if (result.rfind("layers.", 0) == 0) {
        result = "model." + result;
    }

    if (result.size() > lora_a_suffix.size() &&
        result.compare(result.size() - lora_a_suffix.size(),
                       lora_a_suffix.size(), lora_a_suffix) == 0) {
        result = result.substr(0, result.size() - lora_a_suffix.size()) + ".weight";
    } else if (result.size() > lora_b_suffix.size() &&
               result.compare(result.size() - lora_b_suffix.size(),
                              lora_b_suffix.size(), lora_b_suffix) == 0) {
        result = result.substr(0, result.size() - lora_b_suffix.size()) + ".weight";
    } else {
        return "";
    }
    return result;
}

// ============================================================
// Load LoRA adapter from safetensors directory
// ============================================================

bool LoraLoader::load(const std::string& lora_dir, LoraAdapter& adapter,
                      std::string* error_message) {
    // 1. Parse adapter_config.json
    adapter.config = LoraConfig::from_json_file(lora_dir, error_message);
    if (adapter.config.r <= 0) {
        if (error_message) *error_message = "Invalid LoRA rank from adapter_config.json";
        return false;
    }

    AILA_LOG_INFO("[LoRA] adapter_config: r=%d alpha=%d scaling=%.1f target_modules=%zu",
                  adapter.config.r, adapter.config.lora_alpha,
                  adapter.config.scaling, adapter.config.target_modules.size());

    // 2. Memory-map adapter_model.safetensors
    std::string safetensors_path = lora_dir;
    if (safetensors_path.back() != '/' && safetensors_path.back() != '\\') {
        safetensors_path += "/";
    }
    safetensors_path += "adapter_model.safetensors";

    std::unique_ptr<MemoryMappedFile> mmap_file;
    try {
        mmap_file = std::make_unique<MemoryMappedFile>(safetensors_path);
    } catch (const std::exception& e) {
        if (error_message) *error_message = std::string("Cannot mmap adapter_model.safetensors: ") + e.what();
        return false;
    }

    const uint8_t* raw_ptr = mmap_file->data();
    const size_t file_size = mmap_file->size();
    if (!raw_ptr || file_size < sizeof(uint64_t)) {
        if (error_message) *error_message = "adapter_model.safetensors is truncated or empty";
        return false;
    }

    // 3. Parse safetensors JSON header with strict file bounds checks
    uint64_t header_size = 0;
    std::memcpy(&header_size, raw_ptr, sizeof(uint64_t));
    constexpr uint64_t kMaxLoraHeaderBytes = 64ull * 1024ull * 1024ull;
    if (header_size == 0 || header_size > file_size - sizeof(uint64_t) ||
        header_size > kMaxLoraHeaderBytes) {
        if (error_message) {
            *error_message = "Invalid safetensors header length in adapter_model.safetensors";
        }
        return false;
    }
    const size_t header_bytes = static_cast<size_t>(header_size);
    std::string json_str(reinterpret_cast<const char*>(raw_ptr + sizeof(uint64_t)), header_bytes);
    const uint8_t* data_start = raw_ptr + sizeof(uint64_t) + header_bytes;

    // Parse header JSON via simdjson
    struct TensorEntry {
        std::string name;
        std::string dtype;
        std::vector<int64_t> shape;
        size_t offset_start = 0;
        size_t offset_end = 0;
    };
    std::vector<TensorEntry> entries;
    const size_t data_bytes = file_size - sizeof(uint64_t) - header_bytes;

    try {
        simdjson::padded_string padded_json(json_str);
        simdjson::ondemand::parser parser;
        simdjson::ondemand::document doc = parser.iterate(padded_json);

        for (auto field : doc.get_object()) {
            std::string_view key = field.unescaped_key();
            if (key == "__metadata__") continue;

            simdjson::ondemand::object info = field.value().get_object();

            TensorEntry entry;
            entry.name = std::string(key);
            bool has_offsets = false;
            for (auto prop : info) {
                std::string_view pkey = prop.unescaped_key();
                if (pkey == "dtype") {
                    std::string_view dt = prop.value().get_string();
                    entry.dtype = std::string(dt);
                } else if (pkey == "shape") {
                    for (int64_t dim : prop.value().get_array()) {
                        if (dim <= 0) {
                            if (error_message) {
                                *error_message = "Invalid non-positive shape dimension for " + entry.name;
                            }
                            return false;
                        }
                        entry.shape.push_back(dim);
                    }
                } else if (pkey == "data_offsets") {
                    auto offsets = prop.value().get_array();
                    std::vector<int64_t> parsed;
                    for (int64_t v : offsets) {
                        parsed.push_back(v);
                        if (parsed.size() > 2) break;
                    }
                    if (parsed.size() != 2 || parsed[0] < 0 || parsed[1] < parsed[0]) {
                        if (error_message) {
                            *error_message = "Invalid safetensors data_offsets for " + entry.name;
                        }
                        return false;
                    }
                    entry.offset_start = static_cast<size_t>(parsed[0]);
                    entry.offset_end = static_cast<size_t>(parsed[1]);
                    has_offsets = true;
                }
            }
            if (!has_offsets) {
                if (error_message) {
                    *error_message = "Missing safetensors data_offsets for " + entry.name;
                }
                return false;
            }
            if (entry.dtype.empty()) {
                entry.dtype = "F32";
            }

            entries.push_back(std::move(entry));
        }
    } catch (const std::exception& e) {
        if (error_message)
            *error_message = std::string("Safetensors header parse failed: ") + e.what();
        return false;
    }

    auto fp16_to_f32 = [](uint16_t h) -> float {
        const uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
        uint32_t exp = (h >> 10) & 0x1Fu;
        uint32_t mant = h & 0x03FFu;
        uint32_t bits = 0;
        if (exp == 0) {
            if (mant == 0) {
                bits = sign;
            } else {
                exp = 127 - 14;
                while ((mant & 0x0400u) == 0) {
                    mant <<= 1;
                    --exp;
                }
                mant &= 0x03FFu;
                bits = sign | (exp << 23) | (mant << 13);
            }
        } else if (exp == 31) {
            bits = sign | 0x7F800000u | (mant << 13);
        } else {
            bits = sign | ((exp + 112u) << 23) | (mant << 13);
        }
        float out = 0.0f;
        std::memcpy(&out, &bits, sizeof(float));
        return out;
    };

    auto decode_tensor_f32 = [&](const TensorEntry& entry, size_t expected_numel,
                                 std::vector<float>& dst, std::string* err) -> bool {
        if (entry.offset_end < entry.offset_start || entry.offset_end > data_bytes) {
            if (err) *err = "LoRA tensor data_offsets out of bounds for " + entry.name;
            return false;
        }
        const size_t nbytes = entry.offset_end - entry.offset_start;
        const uint8_t* src = data_start + entry.offset_start;
        if (entry.dtype == "F32") {
            if (nbytes != expected_numel * sizeof(float)) {
                if (err) *err = "LoRA F32 byte size mismatch for " + entry.name;
                return false;
            }
            dst.resize(expected_numel);
            std::memcpy(dst.data(), src, nbytes);
            return true;
        }
        if (entry.dtype == "BF16") {
            if (nbytes != expected_numel * sizeof(uint16_t)) {
                if (err) *err = "LoRA BF16 byte size mismatch for " + entry.name;
                return false;
            }
            dst.resize(expected_numel);
            for (size_t i = 0; i < expected_numel; ++i) {
                uint16_t raw16 = 0;
                std::memcpy(&raw16, src + i * sizeof(uint16_t), sizeof(uint16_t));
                uint32_t bits = static_cast<uint32_t>(raw16) << 16;
                float val = 0.0f;
                std::memcpy(&val, &bits, sizeof(float));
                dst[i] = val;
            }
            return true;
        }
        if (entry.dtype == "F16") {
            if (nbytes != expected_numel * sizeof(uint16_t)) {
                if (err) *err = "LoRA F16 byte size mismatch for " + entry.name;
                return false;
            }
            dst.resize(expected_numel);
            for (size_t i = 0; i < expected_numel; ++i) {
                uint16_t raw16 = 0;
                std::memcpy(&raw16, src + i * sizeof(uint16_t), sizeof(uint16_t));
                dst[i] = fp16_to_f32(raw16);
            }
            return true;
        }
        if (err) {
            *err = "Unsupported LoRA tensor dtype '" + entry.dtype + "' for " + entry.name +
                   " (supported: F32, BF16, F16)";
        }
        return false;
    };

    AILA_LOG_INFO("[LoRA] adapter_model.safetensors: %zu tensors", entries.size());

    // 4. Group lora_A and lora_B tensors by base weight name
    std::unordered_map<std::string, const TensorEntry*> a_entries; // base_name → entry
    std::unordered_map<std::string, const TensorEntry*> b_entries;

    for (const auto& entry : entries) {
        if (entry.name.find(".lora_A.weight") != std::string::npos) {
            std::string base = peft_key_to_base_name(entry.name);
            if (!base.empty()) a_entries[base] = &entry;
        } else if (entry.name.find(".lora_B.weight") != std::string::npos) {
            std::string base = peft_key_to_base_name(entry.name);
            if (!base.empty()) b_entries[base] = &entry;
        }
    }

    // 5. Build LoraPair for each matched A/B pair
    int skipped = 0;
    for (const auto& [base_name, a_entry] : a_entries) {
        auto b_it = b_entries.find(base_name);
        if (b_it == b_entries.end()) {
            skipped++;
            continue;
        }
        const TensorEntry* b_entry = b_it->second;

        // Validate shapes: lora_A = [r, in_features], lora_B = [out_features, r]
        if (a_entry->shape.size() != 2 || b_entry->shape.size() != 2) {
            skipped++;
            continue;
        }

        LoraPair pair;
        pair.weight_name = base_name;
        pair.r = static_cast<int>(a_entry->shape[0]);
        pair.in_features = static_cast<int>(a_entry->shape[1]);
        pair.out_features = static_cast<int>(b_entry->shape[0]);

        if (static_cast<int>(b_entry->shape[1]) != pair.r) {
            AILA_LOG_WARN("[LoRA] Rank mismatch for %s: A rank=%d, B rank=%lld — skipping",
                          base_name.c_str(), pair.r,
                          (long long)b_entry->shape[1]);
            skipped++;
            continue;
        }

        const size_t expected_a = static_cast<size_t>(pair.r) * static_cast<size_t>(pair.in_features);
        const size_t expected_b = static_cast<size_t>(pair.out_features) * static_cast<size_t>(pair.r);
        if (!decode_tensor_f32(*a_entry, expected_a, pair.lora_a, error_message) ||
            !decode_tensor_f32(*b_entry, expected_b, pair.lora_b, error_message)) {
            return false;
        }

        adapter.pairs.push_back(std::move(pair));
    }

    AILA_LOG_INFO("[LoRA] Parsed %zu LoRA pairs%s",
                  adapter.pairs.size(),
                  (skipped > 0 ? (" (" + std::to_string(skipped) + " skipped)").c_str() : ""));
    return true;
}

// ============================================================
// Merge LoRA deltas into ModelWeights (dense bf16 models only)
// ============================================================

int LoraLoader::merge_into_weights(Context& ctx, const LoraAdapter& adapter,
                                   ModelWeights& weights, std::string* error_message) {
    int merged = 0;

    auto resolve_weight_key = [&](const std::string& canonical) -> std::string {
        if (weights.has(canonical)) return canonical;
        constexpr const char* kModelLayers = "model.layers.";
        constexpr size_t kModelLayersLen = 13;
        if (canonical.compare(0, kModelLayersLen, kModelLayers) == 0) {
            const std::string tail = canonical.substr(kModelLayersLen);
            const std::string cands[] = {
                "model.language_model.layers." + tail,
                "language_model.model.layers." + tail,
                "model.encoder.language_model.layers." + tail,
                "thinker.model.layers." + tail,
                "layers." + tail,
            };
            for (const auto& c : cands) {
                if (weights.has(c)) return c;
            }
        }
        return "";
    };

    for (const auto& pair : adapter.pairs) {
        const std::string resolved_key = resolve_weight_key(pair.weight_name);
        if (resolved_key.empty()) {
            AILA_LOG_WARN("[LoRA] Weight '%s' not found in model — skipping",
                          pair.weight_name.c_str());
            continue;
        }

        Tensor& weight = weights.get(resolved_key);

        // Validate shape: weight should be [out_features, in_features] in bf16
        if (weight.ndim() != 2) {
            AILA_LOG_WARN("[LoRA] Weight '%s' is not 2D — skipping",
                          pair.weight_name.c_str());
            continue;
        }
        int64_t w_out = weight.shape(0);
        int64_t w_in = weight.shape(1);

        if (w_out != pair.out_features || w_in != pair.in_features) {
            AILA_LOG_WARN("[LoRA] Shape mismatch for '%s': weight=[%lld,%lld] lora=[%d,%d] — skipping",
                          pair.weight_name.c_str(),
                          (long long)w_out, (long long)w_in,
                          pair.out_features, pair.in_features);
            continue;
        }

        // Compute delta = lora_B @ lora_A * scaling on CPU (F32).
        int r = pair.r;
        int out_f = pair.out_features;
        int in_f = pair.in_features;
        std::vector<float> delta_f32(static_cast<size_t>(out_f) * in_f);

        for (int i = 0; i < out_f; ++i) {
            for (int j = 0; j < in_f; ++j) {
                float sum = 0.0f;
                for (int k = 0; k < r; ++k) {
                    sum += pair.lora_b[static_cast<size_t>(i) * r + k] *
                           pair.lora_a[static_cast<size_t>(k) * in_f + j];
                }
                delta_f32[static_cast<size_t>(i) * in_f + j] = sum * adapter.config.scaling;
            }
        }

        // Convert to bf16 on CPU
        size_t numel = static_cast<size_t>(out_f) * in_f;
        std::vector<bf16> delta_bf16(numel);
        for (size_t i = 0; i < numel; ++i) {
            delta_bf16[i] = bf16(delta_f32[i]);
        }

        // Upload delta to GPU temporary tensor
        std::vector<int64_t> delta_shape = {static_cast<int64_t>(out_f), static_cast<int64_t>(in_f)};
        Tensor delta_tensor = Tensor::allocate(ctx, delta_shape, weight.dtype());
        ctx.memcpy_h2d(delta_tensor.data(), delta_bf16.data(), numel * sizeof(bf16));

        // GPU elementwise addition: weight += delta (delegated to Aurex)
        if (numel > 0) {
            const auto w_v = aurex::TensorView::make_1d(
                weight.data(), static_cast<int64_t>(numel), aurex::DType::BF16);
            const auto d_v = aurex::TensorView::make_1d(
                delta_tensor.data(), static_cast<int64_t>(numel), aurex::DType::BF16);
            aurex::residual_add_bf16(ctx.aurex(), w_v, d_v, w_v);
        }
        merged++;
    }

    ctx.synchronize();
    AILA_LOG_INFO("[LoRA] Merged %d weight matrices", merged);
    return merged;
}

} // namespace lora
} // namespace aila
