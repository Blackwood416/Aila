#pragma once

#include "types/Types.hpp"
#include <string>

namespace aila {
namespace modelspec {

// Parse model config.json into a unified ModelSpec.
// Returns true on success, false on parse/IO failure.
bool load_from_dir(const std::string& model_dir,
                   ModelSpec& spec,
                   std::string* error_message = nullptr);

struct ModelQuantValidationOptions {
    bool allowQwen35LinearDelta = true;
};

enum class QuantizationTier {
    None,
    Unquantized,
    BnbNf4,
    MlxAffine,
    MlxMxfp4,
    AilaInt4Sym,
};

// Validate model family, quantization metadata/bounds, and exact hybrid specs
// for engine load and server auto-detection.
bool ValidateModelSpecForLoad(const ModelSpec& spec,
                              const ModelQuantValidationOptions& options,
                              std::string* error = nullptr);

// Validate family, dense/quantized weight mode, and full quantization policy
// for shared-model loaders.
bool ValidateSharedModelSpec(const ModelSpec& spec,
                             ModelFamily expectedFamily,
                             bool denseWeights,
                             const ModelQuantValidationOptions& options,
                             std::string* error = nullptr);

// Validate a parsed ModelSpec and classify its concrete quantization tier plus
// an optional diagnostic detail string for server backend selection.
bool ClassifyValidatedModelSpec(const ModelSpec& spec,
                                const ModelQuantValidationOptions& options,
                                QuantizationTier* tier,
                                std::string* detail = nullptr);

} // namespace modelspec
} // namespace aila

