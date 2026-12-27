#pragma once

#include "lifecycle/KvQuantPolicy.hpp"

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

class Context;
class IModelBackend;
class ModelWeights;
class Qwen35HybridBackend;
class Qwen4ExpBnb4Backend;
class Qwen4ExpMtpRuntime;
struct ModelSpec;

namespace aila {
class DFlash2Runtime;
namespace vision {
class Qwen35VisionEncoder;
}  // namespace vision
}  // namespace aila

namespace aila::lifecycle {

struct Qwen35VisionLoadResult {
    std::unique_ptr<aila::vision::Qwen35VisionEncoder> encoder;
    bool enabled = false;
    int image_token_id = -1;
};

// Loads Qwen35VisionEncoder with non-fatal text-only fallback and visual weight
// cleanup. Rethrows sycl::exception and aurex::AurexException so device faults
// propagate immediately.
// Callers preserve architecture-specific load ordering:
// - Qwen4Exp: call BEFORE backend->load() so VRAM footprint is accounted for
//   when Qwen4ExpLoader sizes the expert cache.
// - Qwen35Hybrid: call AFTER backend->load().
Qwen35VisionLoadResult LoadQwen35VisionEncoderWithFallback(
    Context& ctx,
    ModelWeights& weights,
    const ModelSpec& spec,
    const std::string& model_dir,
    const char* log_prefix,
    const char* family_label,
    bool require_image_token_id);

// Releases unused mmap safetensors shards for Qwen3.5 Hybrid while keeping
// host-resident embedding tensors if required by the backend.
size_t ReleaseUnusedQwen35Shards(
    ModelWeights& weights,
    const Qwen35HybridBackend& backend);

// Releases unused mmap safetensors shards for Qwen4Exp while keeping PLE,
// MTP experts (when enabled), and non-resident embedding shards.
size_t ReleaseUnusedQwen4ExpShards(
    ModelWeights& weights,
    const Qwen4ExpBnb4Backend& backend,
    bool mtp_enabled);

struct MtpSetupResult {
    std::unique_ptr<Qwen4ExpMtpRuntime> runtime;
    int capacity = 0;
    bool enabled = false;
};

// Evaluates MTP flags/conflict with DFlash 2, optionally verifies mtp.* weights,
// and initializes Qwen4ExpMtpRuntime when enabled.
MtpSetupResult SetupQwen4ExpMtpRuntime(
    Context& ctx,
    Qwen4ExpBnb4Backend& backend,
    ModelWeights& weights,
    int max_seq_len,
    bool dflash2_requested,
    bool require_mtp_weights_check);

struct DFlash2SetupResult {
    std::unique_ptr<aila::DFlash2Runtime> runtime;
    size_t session_kv_bytes = 0;
};

// Initializes an opt-in DFlash 2 speculative drafter for Qwen4Exp,
// Qwen35Hybrid, or MuseGlimmer and computes its per-session KV byte budget.
DFlash2SetupResult SetupDFlash2Runtime(
    Context& ctx,
    IModelBackend& backend,
    const std::string& dflash2_dir,
    int max_seq_len,
    const char* role_label);

// Deterministic varied token IDs for warmup passes so gather/routing tables
// are exercised rather than hitting a single constant embedding row.
std::vector<int> BuildVariedWarmupTokenIds(int count, int vocab_size);

}  // namespace aila::lifecycle
