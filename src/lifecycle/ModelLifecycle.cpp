#include "lifecycle/ModelLifecycle.hpp"

#include "base/EnvUtils.hpp"
#include "base/Profiling.hpp"
#include "core/Context.hpp"
#include "models/speculative/DFlash2Runtime.hpp"
#include "models/IModelBackend.hpp"
#include "models/muse_glimmer/MuseGlimmerBackend.hpp"
#include "models/qwen35/Qwen35HybridBackend.hpp"
#include "models/qwen4_exp/Qwen4ExpBnb4Backend.hpp"
#include "models/qwen4_exp/Qwen4ExpMtpRuntime.hpp"
#include "utils/SafeTensors.hpp"
#include "vision/Qwen35VisionEncoder.hpp"

#include <aurex/types.hpp>
#include <sycl/sycl.hpp>

#include <algorithm>
#include <exception>
#include <stdexcept>
#include <utility>

namespace aila::lifecycle {

namespace {

void CleanupVisualWeights(Context& ctx, ModelWeights& weights) {
    ctx.synchronize();
    weights.erase_with_prefix("model.visual.");
    weights.erase_with_prefix("visual.");
}

}  // namespace

Qwen35VisionLoadResult LoadQwen35VisionEncoderWithFallback(
    Context& ctx,
    ModelWeights& weights,
    const ModelSpec& spec,
    const std::string& model_dir,
    const char* log_prefix,
    const char* family_label,
    bool require_image_token_id) {
    Qwen35VisionLoadResult result;
    const char* prefix = (log_prefix && log_prefix[0] != '\0') ? log_prefix : "[Vision]";
    const char* family = (family_label && family_label[0] != '\0') ? family_label : "Qwen3.5";

    auto encoder = std::make_unique<aila::vision::Qwen35VisionEncoder>();
    std::string vision_error;
    try {
        const bool loaded = encoder->load(ctx, weights, spec, model_dir, &vision_error);
        const bool ready = loaded &&
            (!require_image_token_id || (encoder->ready() && spec.vision.image_token_id >= 0));
        if (ready) {
            result.encoder = std::move(encoder);
            result.enabled = true;
            result.image_token_id = spec.vision.image_token_id;
            if (require_image_token_id) {
                AILA_LOG_INFO("%s %s vision encoder ready (out_hidden=%d image_token_id=%d)",
                              prefix, family, result.encoder->out_hidden_size(), result.image_token_id);
            } else {
                AILA_LOG_INFO("%s %s vision encoder loaded (out_hidden=%d)",
                              prefix, family, result.encoder->out_hidden_size());
            }
            return result;
        }

        AILA_LOG_WARN("%s %s vision encoder unavailable, falling back to text-only: %s",
                      prefix, family,
                      vision_error.empty() ? "invalid vision config" : vision_error.c_str());
        encoder.reset();
        CleanupVisualWeights(ctx, weights);
    } catch (const sycl::exception&) {
        throw;
    } catch (const aurex::AurexException&) {
        throw;
    } catch (const std::exception& ex) {
        AILA_LOG_WARN("%s %s vision encoder load failed, falling back to text-only: %s",
                      prefix, family, ex.what());
        encoder.reset();
        CleanupVisualWeights(ctx, weights);
    }
    return result;
}

size_t ReleaseUnusedQwen35Shards(
    ModelWeights& weights,
    const Qwen35HybridBackend& backend) {
    std::vector<std::string> keep_prefixes;
    if (backend.HasHostEmbedding()) {
        keep_prefixes.emplace_back("model.language_model.embed_tokens.weight");
    }
    const size_t released_shards = weights.release_unused_shards(keep_prefixes);
    if (released_shards > 0) {
        AILA_LOG_INFO("[Qwen3.5] Released %zu unused safetensors shard mapping(s)",
                      released_shards);
    }
    return released_shards;
}

size_t ReleaseUnusedQwen4ExpShards(
    ModelWeights& weights,
    const Qwen4ExpBnb4Backend& backend,
    bool mtp_enabled) {
    std::vector<std::string> keep_prefixes;
    const std::string& w_prefix = backend.WeightPrefix();
    if (!backend.HasResidentPleShards()) {
        keep_prefixes.emplace_back(
            w_prefix + "layers.1.ple.ple_embedding.ngram_embedding.");
    }
    if (mtp_enabled) {
        keep_prefixes.emplace_back("mtp.layers.0.mlp.experts.");
    }
    if (!backend.HasResidentEmbedding()) {
        keep_prefixes.emplace_back(w_prefix + "embed_tokens.");
    }
    const size_t released_shards = weights.release_unused_shards(keep_prefixes);
    if (released_shards > 0) {
        AILA_LOG_INFO("[Qwen4Exp] Released %zu unused safetensors shard mapping(s)",
                      released_shards);
    }
    return released_shards;
}

MtpSetupResult SetupQwen4ExpMtpRuntime(
    Context& ctx,
    Qwen4ExpBnb4Backend& backend,
    ModelWeights& weights,
    int max_seq_len,
    bool dflash2_requested,
    bool require_mtp_weights_check) {
    MtpSetupResult result;
    const bool requested_mtp =
        aila::env::read_flag("AILA_Q4E_MTP_DRAFT", false) ||
        aila::env::read_flag("AILA_Q4E_SERVER_MTP", false);
    if (!requested_mtp) {
        return result;
    }
    if (dflash2_requested) {
        AILA_LOG_WARN("[DFlash2] Both --dflash2-model and --mtp were requested; "
                      "prioritizing DFlash 2 and disabling built-in MTP");
        return result;
    }
    if (require_mtp_weights_check) {
        const bool has_mtp_weights =
            weights.has_host("mtp.fc_embedding.weight") ||
            weights.has_host("mtp.layers.0.self_attn.q_proj.weight");
        if (!has_mtp_weights) {
            AILA_LOG_WARN("[MTP] Checkpoint does not contain mtp.* weights; disabling built-in MTP");
            return result;
        }
    }
    const int mtp_cap = Qwen4ExpMtpRuntime::EffectiveCapacity(max_seq_len);
    if (mtp_cap < 2 || mtp_cap > max_seq_len) {
        return result;
    }
    result.runtime = std::make_unique<Qwen4ExpMtpRuntime>(ctx, backend, weights, mtp_cap);
    result.capacity = mtp_cap;
    result.enabled = true;
    return result;
}

DFlash2SetupResult SetupDFlash2Runtime(
    Context& ctx,
    IModelBackend& backend,
    const std::string& dflash2_dir,
    int max_seq_len,
    const char* role_label) {
    DFlash2SetupResult result;
    if (dflash2_dir.empty()) {
        return result;
    }

    aila::DFlash2LoadOptions df_opts;
    df_opts.codebooks_on_host = !aila::env::read_flag("AILA_DFLASH2_GPU_CODEBOOKS", false);
    df_opts.quant_mode = aila::ParseDFlash2QuantMode(
        aila::env::read_string("AILA_DFLASH2_QUANT", "nf4"));
    df_opts.nf4_bf16_scales = true;

    std::string df_err;
    auto df_rt = std::make_unique<aila::DFlash2Runtime>();
    bool df_ok = false;
    if (auto* q4e_b = dynamic_cast<Qwen4ExpBnb4Backend*>(&backend)) {
        df_ok = df_rt->InitQwen4Exp(ctx, *q4e_b, dflash2_dir, df_opts, &df_err);
    } else if (auto* q35_b = dynamic_cast<Qwen35HybridBackend*>(&backend)) {
        df_ok = df_rt->InitQwen35(ctx, *q35_b, dflash2_dir, df_opts, &df_err);
    } else if (auto* mg_b = dynamic_cast<MuseGlimmerBackend*>(&backend)) {
        df_ok = df_rt->InitMuseGlimmer(ctx, *mg_b, dflash2_dir, df_opts, &df_err);
    } else {
        df_err = "DFlash 2 is only supported for Qwen4Exp, Qwen35Hybrid, and MuseGlimmer target models";
    }
    if (!df_ok) {
        throw std::runtime_error("Failed to initialize DFlash 2 drafter: " + df_err);
    }

    const auto& df_cfg = df_rt->Config();
    const int df_kv_cap = (df_cfg.sliding_window > 0)
        ? std::min(std::max(max_seq_len, df_cfg.block_size),
                   df_cfg.sliding_window + df_cfg.block_size)
        : std::max(max_seq_len, df_cfg.block_size);
    result.session_kv_bytes =
        static_cast<size_t>(df_cfg.num_hidden_layers) * 2u *
        static_cast<size_t>(df_kv_cap) *
        static_cast<size_t>(df_cfg.num_key_value_heads) *
        static_cast<size_t>(df_cfg.head_dim) *
        sizeof(sycl::ext::oneapi::bfloat16);

    const char* label = (role_label && role_label[0] != '\0') ? role_label : "Opt-in";
    AILA_LOG_INFO("[DFlash2] %s drafter ready from %s (quant=%s, codebooks_on_host=%d, block_size=%d, session_kv=%.1fMB)",
                  label,
                  dflash2_dir.c_str(),
                  aila::DFlash2QuantModeName(df_rt->Draft().QuantMode()),
                  df_opts.codebooks_on_host ? 1 : 0,
                  df_cfg.block_size,
                  static_cast<double>(result.session_kv_bytes) / (1024.0 * 1024.0));

    result.runtime = std::move(df_rt);
    return result;
}

std::vector<int> BuildVariedWarmupTokenIds(int count, int vocab_size) {
    if (count <= 0) {
        return {};
    }
    const int safe_vocab = std::max(1, vocab_size);
    std::vector<int> ids(static_cast<size_t>(count));
    for (int row = 0; row < count; ++row) {
        ids[static_cast<size_t>(row)] = (row * 4099 + 12345) % safe_vocab;
    }
    return ids;
}

}  // namespace aila::lifecycle
