#include "runtime/BackendCatalog.hpp"

namespace aila::runtime {

const std::vector<BackendDescriptor>& GetBackendCatalog() {
    static const std::vector<BackendDescriptor> kCatalog = {
        {
            kBackendQwen3Nf4,
            "Qwen3 (NF4)",
            BackendModality::Llm,
            "llm",
            ModelFamily::Qwen3Dense,
            "qwen3",
            512,
            "AILA_Q35_PREFILL_CHUNK",
            0.6,
            /*supportsInt8Kv=*/false,
            /*supportsTwoChatCache=*/false,
            /*isMoe=*/false,
            /*supportsContinuousBatching=*/true,
            /*supportsDp=*/true,
            /*supportsPd=*/true,
            /*usesWorkerV2Load=*/true,
        },
        {
            kBackendQwen3Bf16,
            "Qwen3 (BF16)",
            BackendModality::Llm,
            "llm",
            ModelFamily::Qwen3Dense,
            "qwen3",
            512,
            "AILA_Q35_PREFILL_CHUNK",
            0.6,
            /*supportsInt8Kv=*/false,
            /*supportsTwoChatCache=*/false,
            /*isMoe=*/false,
            /*supportsContinuousBatching=*/true,
            /*supportsDp=*/true,
            /*supportsPd=*/true,
            /*usesWorkerV2Load=*/true,
        },
        {
            kBackendQwen35Nf4,
            "Qwen3.5 Hybrid (NF4)",
            BackendModality::Llm,
            "llm",
            ModelFamily::Qwen35Hybrid,
            "qwen3.5",
            512,
            "AILA_Q35_PREFILL_CHUNK",
            1.0,
            /*supportsInt8Kv=*/false,
            /*supportsTwoChatCache=*/false,
            /*isMoe=*/false,
            /*supportsContinuousBatching=*/true,
            /*supportsDp=*/true,
            /*supportsPd=*/true,
            /*usesWorkerV2Load=*/true,
        },
        {
            kBackendQwen35Bf16,
            "Qwen3.5 Hybrid (BF16)",
            BackendModality::Llm,
            "llm",
            ModelFamily::Qwen35Hybrid,
            "qwen3.5",
            512,
            "AILA_Q35_PREFILL_CHUNK",
            1.0,
            /*supportsInt8Kv=*/false,
            /*supportsTwoChatCache=*/false,
            /*isMoe=*/false,
            /*supportsContinuousBatching=*/true,
            /*supportsDp=*/true,
            /*supportsPd=*/true,
            /*usesWorkerV2Load=*/true,
        },
        {
            kBackendQwen4ExpNf4,
            "Qwen4Exp MoE (NF4)",
            BackendModality::Llm,
            "llm",
            ModelFamily::Qwen4Exp,
            "qwen4exp",
            8192,
            "AILA_Q35_PREFILL_CHUNK",
            1.0,
            /*supportsInt8Kv=*/true,
            /*supportsTwoChatCache=*/true,
            /*isMoe=*/true,
            /*supportsContinuousBatching=*/true,
            /*supportsDp=*/true,
            /*supportsPd=*/true,
            /*usesWorkerV2Load=*/true,
        },
        {
            kBackendMuseGlimmerMlx4,
            "MuseGlimmer (MLX4)",
            BackendModality::Llm,
            "llm",
            ModelFamily::MuseGlimmer,
            "muse-glimmer",
            512,
            "AILA_MG_PREFILL_CHUNK",
            0.6,
            /*supportsInt8Kv=*/false,
            /*supportsTwoChatCache=*/false,
            /*isMoe=*/false,
            /*supportsContinuousBatching=*/true,
            /*supportsDp=*/true,
            /*supportsPd=*/false,
            /*usesWorkerV2Load=*/true,
        },
        {
            kBackendMistralLarge5Mxfp4,
            "MistralLarge5 MoE (MXFP4)",
            BackendModality::Llm,
            "llm",
            ModelFamily::MistralLarge5,
            "mistral-large5",
            512,
            "AILA_ML5_PREFILL_CHUNK",
            0.6,
            /*supportsInt8Kv=*/false,
            /*supportsTwoChatCache=*/false,
            /*isMoe=*/true,
            /*supportsContinuousBatching=*/false,
            /*supportsDp=*/true,
            /*supportsPd=*/false,
            /*usesWorkerV2Load=*/true,
        },
        {
            kBackendDory2Bf16,
            "Dory2 4B (BF16)",
            BackendModality::Llm,
            "llm",
            ModelFamily::Dory2,
            "dory2",
            128,
            "AILA_DORY2_PREFILL_CHUNK",
            0.6,
            /*supportsInt8Kv=*/false,
            /*supportsTwoChatCache=*/false,
            /*isMoe=*/false,
            /*supportsContinuousBatching=*/false,
            /*supportsDp=*/false,
            /*supportsPd=*/false,
            /*usesWorkerV2Load=*/true,
        },
        {
            kBackendDory2Mlx,
            "Dory2 4B (MLX affine)",
            BackendModality::Llm,
            "llm",
            ModelFamily::Dory2,
            "dory2",
            128,
            "AILA_DORY2_PREFILL_CHUNK",
            0.6,
            /*supportsInt8Kv=*/false,
            /*supportsTwoChatCache=*/false,
            /*isMoe=*/false,
            /*supportsContinuousBatching=*/false,
            /*supportsDp=*/false,
            /*supportsPd=*/false,
            /*usesWorkerV2Load=*/true,
        },
        {
            kBackendDiffusionGemmaNf4,
            "DiffusionGemma MoE (NF4)",
            BackendModality::Llm,
            "llm",
            ModelFamily::DiffusionGemma,
            "diffusion-gemma",
            512,
            "AILA_Q35_PREFILL_CHUNK",
            0.6,
            /*supportsInt8Kv=*/false,
            /*supportsTwoChatCache=*/false,
            /*isMoe=*/true,
            /*supportsContinuousBatching=*/false,
            /*supportsDp=*/false,
            /*supportsPd=*/false,
            /*usesWorkerV2Load=*/false,
        },
        {
            kBackendQwen3Asr,
            "Qwen3-ASR",
            BackendModality::Asr,
            "asr",
            ModelFamily::Qwen3ASR,
            "qwen3-asr",
            512,
            "",
            0.6,
            /*supportsInt8Kv=*/false,
            /*supportsTwoChatCache=*/false,
            /*isMoe=*/false,
            /*supportsContinuousBatching=*/false,
            /*supportsDp=*/false,
            /*supportsPd=*/false,
            /*usesWorkerV2Load=*/false,
        },
        {
            kBackendQwen3ForcedAligner,
            "Qwen3-ForcedAligner",
            BackendModality::Align,
            "align",
            ModelFamily::Qwen3ForceAligner,
            "qwen3-forced-aligner",
            512,
            "",
            0.6,
            /*supportsInt8Kv=*/false,
            /*supportsTwoChatCache=*/false,
            /*isMoe=*/false,
            /*supportsContinuousBatching=*/false,
            /*supportsDp=*/false,
            /*supportsPd=*/false,
            /*usesWorkerV2Load=*/false,
        },
        {
            kBackendQwen3Tts,
            "Qwen3-TTS",
            BackendModality::Tts,
            "tts",
            ModelFamily::Qwen3TTS,
            "qwen3-tts",
            512,
            "",
            0.6,
            /*supportsInt8Kv=*/false,
            /*supportsTwoChatCache=*/false,
            /*isMoe=*/false,
            /*supportsContinuousBatching=*/false,
            /*supportsDp=*/false,
            /*supportsPd=*/false,
            /*usesWorkerV2Load=*/false,
        },
        {
            kBackendVoxCpm2,
            "VoxCPM2",
            BackendModality::Tts,
            "tts",
            ModelFamily::VoxCPM2,
            "voxcpm2",
            512,
            "",
            0.6,
            /*supportsInt8Kv=*/false,
            /*supportsTwoChatCache=*/false,
            /*isMoe=*/false,
            /*supportsContinuousBatching=*/false,
            /*supportsDp=*/false,
            /*supportsPd=*/false,
            /*usesWorkerV2Load=*/false,
        },
        {
            kBackendYolo26,
            "YOLO26",
            BackendModality::Vision,
            "vision",
            ModelFamily::Yolo26,
            "yolo26",
            512,
            "",
            0.6,
            /*supportsInt8Kv=*/false,
            /*supportsTwoChatCache=*/false,
            /*isMoe=*/false,
            /*supportsContinuousBatching=*/false,
            /*supportsDp=*/false,
            /*supportsPd=*/false,
            /*usesWorkerV2Load=*/false,
        },
    };
    return kCatalog;
}

const BackendDescriptor* FindBackend(std::string_view id) noexcept {
    for (const auto& entry : GetBackendCatalog()) {
        if (entry.id == id) {
            return &entry;
        }
    }
    return nullptr;
}

bool IsConcreteBackendId(std::string_view id) noexcept {
    return FindBackend(id) != nullptr;
}

std::string FormatBackendIdList(bool includeAuto, bool useOrBeforeLast) {
    std::vector<std::string_view> names;
    const auto& catalog = GetBackendCatalog();
    names.reserve(catalog.size() + (includeAuto ? 1u : 0u));
    if (includeAuto) {
        names.push_back("auto");
    }
    for (const auto& entry : catalog) {
        names.push_back(entry.id);
    }
    std::string out;
    for (size_t i = 0; i < names.size(); ++i) {
        if (i > 0) {
            if (useOrBeforeLast && i + 1 == names.size()) {
                out += " or ";
            } else {
                out += ", ";
            }
        }
        out.append(names[i].data(), names[i].size());
    }
    return out;
}

} // namespace aila::runtime
