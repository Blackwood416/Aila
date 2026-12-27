#pragma once

#include "IModelBackend.hpp"
#include "types/Types.hpp"

#include <cstddef>
#include <memory>
#include <string>

class Context;
class ModelWeights;

namespace aila::models {

struct SpeculativeSetupOptions {
    std::string dflash2Dir;
    bool enableMtp = false;
    bool requireMtpWeightsCheck = false;
    const char* roleLabel = "Server";
};

struct SpeculativeSetupResult {
    bool enabled = false;
    bool hasMtp = false;
    bool hasDFlash2 = false;
    size_t sessionDeviceBytes = 0;
    int capacity = 0;
};

// Instantiates the concrete IModelBackend for the given ModelFamily.
// Returns nullptr for non-IModelBackend families (e.g. Yolo26, VoxCPM2, Unknown).
std::unique_ptr<IModelBackend> CreateModelBackend(ModelFamily family);

// Validates family and quantization compatibility for LoadedModel::Load.
bool ValidateSharedModelSpec(const ModelSpec& spec,
                             ModelFamily expectedFamily,
                             bool denseWeights,
                             std::string* errorMessage);

// Estimates pre-load speculative device memory reservation (e.g. MTP session bytes).
SpeculativeSetupResult EstimatePreLoadSpeculativeMemory(
    ModelFamily family,
    int maxSeqLen,
    bool useInt8Kv,
    const SpeculativeSetupOptions& options);

// Initializes and attaches any speculative runtime (DFlash2, MTP, and/or Qwen4Exp
// pipeline ping-pong adapter) directly onto the backend via AttachSpeculativeCapability().
SpeculativeSetupResult AttachSpeculativeRuntime(
    Context& ctx,
    IModelBackend& backend,
    ModelWeights& weights,
    int maxSeqLen,
    const SpeculativeSetupOptions& options);

}  // namespace aila::models
