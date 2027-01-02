#pragma once

#include "types/Types.hpp"

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace aila::runtime {

enum class BackendModality {
    Llm,
    Asr,
    Align,
    Tts,
    Vision,
};

struct BackendDescriptor {
    std::string_view id;
    std::string_view label;
    BackendModality modality;
    std::string_view modalityName;
    ModelFamily family;
    std::string_view fallbackModelId;
    uint32_t defaultPrefillChunkSize;
    std::string_view prefillChunkEnvVar;
    double defaultTemperature;
    bool supportsInt8Kv;
    bool supportsTwoChatCache;
    bool isMoe;
    bool supportsContinuousBatching;
    bool supportsDp;
    bool supportsPd;
    bool usesWorkerV2Load;
};

inline constexpr std::string_view kBackendQwen3Nf4 = "qwen3_nf4";
inline constexpr std::string_view kBackendQwen3Bf16 = "qwen3_bf16";
inline constexpr std::string_view kBackendQwen35Nf4 = "qwen35_nf4";
inline constexpr std::string_view kBackendQwen35Bf16 = "qwen35_bf16";
inline constexpr std::string_view kBackendQwen4ExpNf4 = "qwen4exp_nf4";
inline constexpr std::string_view kBackendMuseGlimmerMlx4 = "muse_glimmer_mlx4";
inline constexpr std::string_view kBackendMuseGlimmerNf4 = "muse_glimmer_nf4";
inline constexpr std::string_view kBackendMistralLarge5Mxfp4 = "mistral_large5_mxfp4";
inline constexpr std::string_view kBackendDory2Bf16 = "dory2_bf16";
inline constexpr std::string_view kBackendDory2Mlx = "dory2_mlx";
inline constexpr std::string_view kBackendDiffusionGemmaNf4 = "diffusion_gemma_nf4";
inline constexpr std::string_view kBackendQwen3Asr = "qwen3_asr";
inline constexpr std::string_view kBackendQwen3ForcedAligner = "qwen3_forced_aligner";
inline constexpr std::string_view kBackendQwen3Tts = "qwen3_tts";
inline constexpr std::string_view kBackendVoxCpm2 = "voxcpm2";
inline constexpr std::string_view kBackendYolo26 = "yolo26";

const std::vector<BackendDescriptor>& GetBackendCatalog();
const BackendDescriptor* FindBackend(std::string_view id) noexcept;
bool IsConcreteBackendId(std::string_view id) noexcept;
std::string FormatBackendIdList(bool includeAuto = true, bool useOrBeforeLast = false);

} // namespace aila::runtime
