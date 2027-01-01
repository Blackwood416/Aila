#include "engine/EngineImpl.hpp"
#include "lifecycle/KvQuantPolicy.hpp"
#include "ops/Ops.hpp"

bool InferenceEngine::init(const std::string& model_dir, int max_seq_len,
              const std::string& lora_dir) {
        clear_error();
        if (impl_->backend_) {
            impl_->backend_->ReleaseAttachedCapabilities();
            impl_->backend_.reset();
        }
        impl_->dflash2_fallback_logged_ = false;
        impl_->model_dir_ = model_dir;
        impl_->lora_dir_ = lora_dir;

        AILA_LOG_INFO("========================================");
        AILA_LOG_INFO("  Aila Inference Engine");
        AILA_LOG_INFO("========================================");

        // 1. Create context
        AILA_LOG_INFO("[1/3] Initializing GPU context...");
        impl_->ctx_ = Context::make_primary_context(
            nullptr, aila::env::read_flag("AILA_PROFILE_Q4E_COLD_DEVICE", false));

        // Detection models are self-contained and intentionally do not initialize
        // tokenizer, generation backend, KV cache, or token warmup state.
        {
            ModelSpec detected_spec;
            std::string detected_error;
            const bool detected = aila::modelspec::load_from_dir(
                model_dir, detected_spec, &detected_error);
            if (!detected && detected_spec.model_type == "yolo26") {
                set_error(EngineErrorCode::InvalidArgument, detected_error);
                AILA_LOG_ERROR("[YOLO26] Invalid model package: %s", detected_error.c_str());
                return false;
            }
            if (detected && detected_spec.family == ModelFamily::Yolo26) {
                if (!lora_dir.empty()) {
                    set_error(EngineErrorCode::ModelCapability,
                              "YOLO26 detection models do not support LoRA adapters");
                    return false;
                }
                impl_->model_spec_ = std::move(detected_spec);
                try {
                    AILA_LOG_INFO("[2/3] Loading YOLO26 %s FP16 weights...",
                                  impl_->model_spec_.yolo26.scale.c_str());
                    impl_->weights_ = std::make_unique<ModelWeights>(
                        LoadModelWeightsFromDir(model_dir, *impl_->ctx_));
                    impl_->detector_ = std::make_unique<aila::vision::Yolo26Detector>();
                    std::string detector_error;
                    if (!impl_->detector_->init(*impl_->ctx_, *impl_->weights_, impl_->model_spec_.yolo26, &detector_error)) {
                        set_error(EngineErrorCode::RuntimeError, detector_error);
                        AILA_LOG_ERROR("[YOLO26] Detector initialization failed: %s", detector_error.c_str());
                        impl_->detector_.reset();
                        return false;
                    }
                } catch (const std::exception& error) {
                    set_error(EngineErrorCode::RuntimeError, error.what());
                    AILA_LOG_ERROR("[YOLO26] Detector initialization failed: %s", error.what());
                    impl_->detector_.reset();
                    return false;
                }
                AILA_LOG_INFO("[3/3] YOLO26 detector ready (input=%dx%d classes=%d)",
                              impl_->model_spec_.yolo26.input_width,
                              impl_->model_spec_.yolo26.input_height,
                              impl_->model_spec_.yolo26.num_classes);
                return true;
            }
            if (detected && detected_spec.family == ModelFamily::VoxCPM2) {
                if (!lora_dir.empty()) {
                    set_error(EngineErrorCode::ModelCapability,
                              "VoxCPM2 does not support LoRA adapters in this engine");
                    return false;
                }
                impl_->model_spec_ = std::move(detected_spec);
                try {
                    impl_->voxcpm2_engine_ = std::make_unique<voxcpm2::Engine>();
                    std::string vox_error;
                    if (!impl_->voxcpm2_engine_->load(*impl_->ctx_, model_dir, &vox_error)) {
                        impl_->voxcpm2_engine_.reset();
                        set_error(EngineErrorCode::RuntimeError, vox_error);
                        AILA_LOG_ERROR("[VoxCPM2] load failed: %s", vox_error.c_str());
                        return false;
                    }
                } catch (const std::exception& error) {
                    impl_->voxcpm2_engine_.reset();
                    set_error(EngineErrorCode::RuntimeError, error.what());
                    AILA_LOG_ERROR("[VoxCPM2] load failed: %s", error.what());
                    return false;
                }
                AILA_LOG_INFO("[VoxCPM2] native TTS engine ready: model_dir=%s", model_dir.c_str());
                return true;
            }
        }

        // 2. Load tokenizer
        AILA_LOG_INFO("[2/4] Loading tokenizer...");
        if (!impl_->tokenizer_.load(model_dir)) {
            AILA_LOG_ERROR("Failed to load tokenizer");
            return false;
        }

        auto validate_quantization = [&](const ModelSpec& spec, std::string* error_message) -> bool {
            if (!spec.is_quantized()) {
                return true;
            }
            const auto& quant = spec.quantization;
            if (spec.is_mlx_affine()) {
                if (quant.bits != 2 && quant.bits != 3 && quant.bits != 4 &&
                    quant.bits != 5 && quant.bits != 6 && quant.bits != 8) {
                    if (error_message) {
                        *error_message = "MLX affine quantization supports only 2/3/4/5/6/8-bit weights";
                    }
                    return false;
                }
                if (quant.group_size != 32 && quant.group_size != 64 && quant.group_size != 128) {
                    if (error_message) {
                        *error_message = "MLX affine quantization supports only group_size 32, 64, or 128";
                    }
                    return false;
                }
                if (spec.family == ModelFamily::Qwen3Dense) {
                    return true;
                }
                if (spec.family == ModelFamily::Qwen35Hybrid) {
                    if (!is_supported_qwen35_hybrid_text_spec(spec.qwen35_text)) {
                        if (error_message) {
                            *error_message = "Qwen3.5 MLX affine currently supports only the exact supported hybrid specs";
                        }
                        return false;
                    }
                    if (!aila::env::read_flag("AILA_Q35_LINEAR_DELTA", true)) {
                        if (error_message) {
                            *error_message = "Qwen3.5 MLX affine requires AILA_Q35_LINEAR_DELTA=1";
                        }
                        return false;
                    }
                    return true;
                }
                if (spec.family == ModelFamily::Qwen4Exp) {
                    if (quant.bits != 4 || quant.group_size != 64) {
                        if (error_message) {
                            *error_message = "Qwen4Exp MLX affine currently supports only 4-bit group_size=64 weights";
                        }
                        return false;
                    }
                    if (!is_exact_qwen4exp_text_spec(spec.qwen4exp_text)) {
                        if (error_message) {
                            *error_message = "Qwen4Exp MLX affine currently supports only the exact supported hybrid specs";
                        }
                        return false;
                    }
                    return true;
                }
                if (spec.family == ModelFamily::MuseGlimmer) {
                    if (quant.bits != 4 || quant.group_size != 64) {
                        if (error_message) {
                            *error_message = "MuseGlimmer MLX affine currently supports only 4-bit group_size=64 weights";
                        }
                        return false;
                    }
                    return true;
                }
                if (spec.family == ModelFamily::Dory2) {
                    if (quant.group_size != 64) {
                        if (error_message) {
                            *error_message = "Dory2 MLX affine currently supports only group_size=64 weights";
                        }
                        return false;
                    }
                    return true;
                }
                if (error_message) {
                    *error_message = "MLX affine quantization is currently supported only for Qwen3 dense, Qwen3.5 hybrid, Qwen4Exp, and MuseGlimmer models";
                }
                return false;
            }
            if (spec.is_mlx_mxfp4()) {
                if (spec.family == ModelFamily::MistralLarge5) {
                    return true;
                }
                if (error_message) {
                    *error_message = "MLX MXFP4 quantization is currently supported only for MistralLarge5 models";
                }
                return false;
            }
            if (spec.family == ModelFamily::MuseGlimmer &&
                quant.quant_method == "aila_int4sym") {
                return true;
            }
            if (!spec.is_bitsandbytes_4bit()) {
                if (error_message) {
                    *error_message = "Only bitsandbytes 4-bit and MLX affine 2/3/4/5/6/8-bit checkpoints are supported in the quantized path";
                }
                return false;
            }
            if (quant.bnb_4bit_quant_type != "nf4") {
                if (error_message) {
                    *error_message = "Only bitsandbytes NF4 checkpoints are supported";
                }
                return false;
            }
            if (!quant.bnb_4bit_quant_storage.empty() &&
                quant.bnb_4bit_quant_storage != "uint8") {
                if (error_message) {
                    *error_message = "Only bitsandbytes uint8 packed storage is supported";
                }
                return false;
            }
            const bool allow_bf16_compute =
                (spec.family == ModelFamily::DiffusionGemma || spec.family == ModelFamily::Qwen4Exp ||
                 spec.family == ModelFamily::Qwen35Hybrid || spec.family == ModelFamily::MuseGlimmer) &&
                quant.bnb_4bit_compute_dtype == "bfloat16";
            if (quant.bnb_4bit_compute_dtype != "float16" &&
                !allow_bf16_compute) {
                if (error_message) {
                    *error_message = "On XPU, quantized bitsandbytes checkpoints must use bnb_4bit_compute_dtype=float16";
                }
                return false;
            }
            if (spec.family == ModelFamily::Qwen3Dense || spec.family == ModelFamily::Qwen3ASR ||
                spec.family == ModelFamily::Qwen3ForceAligner) {
                return true;
            }
            if (spec.family == ModelFamily::Qwen35Hybrid) {
                if (!is_supported_qwen35_hybrid_text_spec(spec.qwen35_text)) {
                    if (error_message) {
                        *error_message = "Qwen3.5 bitsandbytes v1 currently supports only the exact supported hybrid specs";
                    }
                    return false;
                }
                if (!aila::env::read_flag("AILA_Q35_LINEAR_DELTA", true)) {
                    if (error_message) {
                        *error_message = "Qwen3.5 bitsandbytes v1 requires AILA_Q35_LINEAR_DELTA=1";
                    }
                    return false;
                }
                return true;
            }
            if (spec.family == ModelFamily::Qwen4Exp) {
                if (!is_exact_qwen4exp_text_spec(spec.qwen4exp_text)) {
                    if (error_message) {
                        *error_message = "Qwen4Exp bitsandbytes v1 currently supports only the exact supported hybrid specs";
                    }
                    return false;
                }
                return true;
            }
            if (spec.family == ModelFamily::DiffusionGemma ||
                spec.family == ModelFamily::MuseGlimmer) {
                return true;
            }
            if (error_message) {
                *error_message = "bitsandbytes quantized inference is currently supported only for Qwen3 dense and Qwen3.5 hybrid text models";
            }
            return false;
        };

        // 3. Load unified model spec
        AILA_LOG_INFO("[3/4] Loading model metadata...");
        {
            std::string spec_error;
            if (!aila::modelspec::load_from_dir(model_dir, impl_->model_spec_, &spec_error)) {
                AILA_LOG_WARN("[ModelSpec] %s (fallback to legacy qwen3 defaults)", spec_error.c_str());
                impl_->model_spec_.family = ModelFamily::Qwen3Dense;
                impl_->model_spec_.qwen3 = impl_->config_;
            }

            if (impl_->model_spec_.family == ModelFamily::Qwen35Hybrid) {
                AILA_LOG_INFO("[ModelSpec] model_type=%s family=qwen3_5_hybrid text_hidden=%d layers=%d vocab=%d",
                              impl_->model_spec_.model_type.c_str(),
                              impl_->model_spec_.qwen35_text.hidden_size,
                              impl_->model_spec_.qwen35_text.num_hidden_layers,
                              impl_->model_spec_.qwen35_text.vocab_size);
                impl_->config_.hidden_size = impl_->model_spec_.qwen35_text.hidden_size;
                impl_->config_.num_hidden_layers = impl_->model_spec_.qwen35_text.num_hidden_layers;
                impl_->config_.num_attention_heads = impl_->model_spec_.qwen35_text.num_attention_heads;
                impl_->config_.num_key_value_heads = impl_->model_spec_.qwen35_text.num_key_value_heads;
                impl_->config_.head_dim = impl_->model_spec_.qwen35_text.head_dim;
                impl_->config_.intermediate_size = impl_->model_spec_.qwen35_text.intermediate_size;
                impl_->config_.vocab_size = impl_->model_spec_.qwen35_text.vocab_size;
                impl_->config_.max_position_embeddings = impl_->model_spec_.qwen35_text.max_position_embeddings;
                impl_->config_.rope_theta = impl_->model_spec_.qwen35_text.rope.rope_theta;
                impl_->config_.rms_norm_eps = impl_->model_spec_.qwen35_text.rms_norm_eps;
                impl_->config_.tie_word_embeddings = impl_->model_spec_.qwen35_text.tie_word_embeddings;
                impl_->config_.eos_token_id = impl_->model_spec_.qwen35_text.eos_token_id;
                if (impl_->model_spec_.vision.enabled) {
                    AILA_LOG_INFO("[ModelSpec] vision encoder found");
                }

                if (!impl_->model_spec_.vision.enabled && impl_->system_prompt_ == "You are a helpful assistant.") {
                    impl_->system_prompt_ =
                        "You are a helpful text assistant. "
                        "Reply in the user's language when possible. "
                        "Do not assume images or videos unless explicitly provided.";
                    AILA_LOG_INFO("[Config] Applied Qwen3.5 text-only default system prompt");
                }
            } else if (impl_->model_spec_.family == ModelFamily::Qwen3ASR) {
                impl_->config_ = impl_->model_spec_.qwen3;
                AILA_LOG_INFO("[ModelSpec] model_type=qwen3_asr text_hidden=%d layers=%d vocab=%d audio_enc_layers=%d audio_d_model=%d",
                              impl_->config_.hidden_size, impl_->config_.num_hidden_layers, impl_->config_.vocab_size,
                              impl_->model_spec_.audio.encoder_layers, impl_->model_spec_.audio.d_model);
            } else if (impl_->model_spec_.family == ModelFamily::Qwen3ForceAligner) {
                impl_->config_ = impl_->model_spec_.qwen3;
                AILA_LOG_INFO("[ModelSpec] model_type=qwen3_asr subtype=forced_aligner classify_num=%d "
                              "text_hidden=%d layers=%d audio_enc_layers=%d audio_d_model=%d",
                              impl_->model_spec_.classify_num,
                              impl_->config_.hidden_size, impl_->config_.num_hidden_layers,
                              impl_->model_spec_.audio.encoder_layers, impl_->model_spec_.audio.d_model);
            } else if (impl_->model_spec_.family == ModelFamily::Qwen4Exp) {
                const auto& q4e_cfg = impl_->model_spec_.qwen4exp_text;
                AILA_LOG_INFO("[ModelSpec] model_type=%s family=qwen4_exp text_hidden=%d layers=%d vocab=%d",
                              impl_->model_spec_.model_type.c_str(),
                              q4e_cfg.hidden_size,
                              q4e_cfg.num_hidden_layers,
                              q4e_cfg.vocab_size);
                impl_->config_.hidden_size = q4e_cfg.hidden_size;
                impl_->config_.num_hidden_layers = q4e_cfg.num_hidden_layers;
                impl_->config_.num_attention_heads = q4e_cfg.num_attention_heads;
                impl_->config_.num_key_value_heads = q4e_cfg.num_key_value_heads;
                impl_->config_.head_dim = q4e_cfg.head_dim;
                impl_->config_.intermediate_size = q4e_cfg.moe_intermediate_size;
                impl_->config_.vocab_size = q4e_cfg.vocab_size;
                impl_->config_.max_position_embeddings = q4e_cfg.max_position_embeddings;
                impl_->config_.rope_theta = q4e_cfg.rope.rope_theta;
                impl_->config_.rms_norm_eps = q4e_cfg.rms_norm_eps;
                impl_->config_.tie_word_embeddings = q4e_cfg.tie_word_embeddings;
                impl_->config_.eos_token_id = q4e_cfg.eos_token_id;
                impl_->config_.bos_token_id = q4e_cfg.bos_token_id;
            } else if (impl_->model_spec_.family == ModelFamily::DiffusionGemma) {
                const auto& dg_cfg = impl_->model_spec_.diffusion_gemma.text;
                impl_->config_.hidden_size = dg_cfg.hidden_size;
                impl_->config_.num_hidden_layers = dg_cfg.num_hidden_layers;
                impl_->config_.num_attention_heads = dg_cfg.num_attention_heads;
                impl_->config_.num_key_value_heads = dg_cfg.num_key_value_heads;
                impl_->config_.head_dim = dg_cfg.head_dim;
                impl_->config_.intermediate_size = dg_cfg.intermediate_size;
                impl_->config_.vocab_size = dg_cfg.vocab_size;
                impl_->config_.max_position_embeddings = dg_cfg.max_position_embeddings;
                impl_->config_.rms_norm_eps = dg_cfg.rms_norm_eps;
                impl_->config_.tie_word_embeddings = dg_cfg.tie_word_embeddings;
                impl_->config_.bos_token_id = dg_cfg.bos_token_id;
                impl_->config_.eos_token_id = dg_cfg.eos_token_id;

                if (impl_->model_spec_.diffusion_gemma.boi_token_id > 0) {
                    impl_->tokenizer_.register_special_token("<|image>", static_cast<int>(impl_->model_spec_.diffusion_gemma.boi_token_id));
                }
                if (impl_->model_spec_.diffusion_gemma.image_token_id > 0) {
                    impl_->tokenizer_.register_special_token("<|image|>", static_cast<int>(impl_->model_spec_.diffusion_gemma.image_token_id));
                }
                if (impl_->model_spec_.diffusion_gemma.eoi_token_id > 0) {
                    impl_->tokenizer_.register_special_token("<image|>", static_cast<int>(impl_->model_spec_.diffusion_gemma.eoi_token_id));
                }

                AILA_LOG_INFO("[ModelSpec] model_type=%s family=diffusion_gemma text_hidden=%d layers=%d vocab=%d canvas=%d",
                              impl_->model_spec_.model_type.c_str(),
                              impl_->config_.hidden_size, impl_->config_.num_hidden_layers,
                              impl_->config_.vocab_size,
                              impl_->model_spec_.diffusion_gemma.canvas_length);
            } else if (impl_->model_spec_.family == ModelFamily::MuseGlimmer) {
                const auto& mg_cfg = impl_->model_spec_.muse_glimmer;
                impl_->config_.hidden_size = mg_cfg.hidden_size;
                impl_->config_.num_hidden_layers = mg_cfg.num_hidden_layers;
                impl_->config_.num_attention_heads = mg_cfg.num_attention_heads;
                impl_->config_.num_key_value_heads = mg_cfg.num_key_value_heads;
                impl_->config_.head_dim = mg_cfg.head_dim;
                impl_->config_.intermediate_size = mg_cfg.intermediate_size;
                impl_->config_.vocab_size = mg_cfg.vocab_size;
                impl_->config_.max_position_embeddings = mg_cfg.max_position_embeddings;
                impl_->config_.rope_theta = mg_cfg.rope_theta;
                impl_->config_.rms_norm_eps = mg_cfg.rms_norm_eps;
                impl_->config_.tie_word_embeddings = mg_cfg.tie_word_embeddings;
                impl_->config_.bos_token_id = mg_cfg.bos_token_id;
                if (!mg_cfg.eos_token_ids.empty()) {
                    impl_->config_.eos_token_id = mg_cfg.eos_token_ids[0];
                    for (int eos_id : mg_cfg.eos_token_ids) {
                        impl_->tokenizer_.register_eos_token(eos_id);
                    }
                }
                AILA_LOG_INFO("[ModelSpec] model_type=%s family=muse_glimmer text_hidden=%d layers=%d vocab=%d sw=%d qk_scale=%.4f mult=%.6f cap=%.1f eos_count=%zu",
                              impl_->model_spec_.model_type.c_str(),
                              impl_->config_.hidden_size, impl_->config_.num_hidden_layers,
                              impl_->config_.vocab_size, mg_cfg.sliding_window,
                              mg_cfg.qk_scale_factor, mg_cfg.output_multiplier,
                              mg_cfg.final_logit_softcapping, mg_cfg.eos_token_ids.size());
            } else if (impl_->model_spec_.family == ModelFamily::MistralLarge5) {
                const auto& ml5_cfg = impl_->model_spec_.mistral_large5;
                impl_->config_.hidden_size = ml5_cfg.hidden_size;
                impl_->config_.num_hidden_layers = ml5_cfg.num_hidden_layers;
                impl_->config_.num_attention_heads = ml5_cfg.num_attention_heads;
                impl_->config_.num_key_value_heads = ml5_cfg.num_key_value_heads;
                impl_->config_.head_dim = ml5_cfg.head_dim;
                impl_->config_.intermediate_size = ml5_cfg.intermediate_size;
                impl_->config_.vocab_size = ml5_cfg.vocab_size;
                impl_->config_.max_position_embeddings = ml5_cfg.max_position_embeddings;
                impl_->config_.rms_norm_eps = ml5_cfg.rms_norm_eps;
                impl_->config_.tie_word_embeddings = ml5_cfg.tie_word_embeddings;
                impl_->config_.bos_token_id = ml5_cfg.bos_token_id;
                impl_->config_.eos_token_id = ml5_cfg.eos_token_id;
                impl_->tokenizer_.register_eos_token(ml5_cfg.eos_token_id);
                AILA_LOG_INFO("[ModelSpec] model_type=%s family=mistral_large5 text_hidden=%d layers=%d vocab=%d experts=%d topk=%d latent=%d bias_space=%s",
                              impl_->model_spec_.model_type.c_str(),
                              impl_->config_.hidden_size, impl_->config_.num_hidden_layers,
                              impl_->config_.vocab_size, ml5_cfg.n_routed_experts,
                              ml5_cfg.num_experts_per_tok, ml5_cfg.moe_latent_size,
                              ml5_cfg.router_bias_space.c_str());
            } else if (impl_->model_spec_.family == ModelFamily::Dory2) {
                const auto& d2 = impl_->model_spec_.dory2;
                impl_->config_.hidden_size = d2.hidden_size;
                impl_->config_.num_hidden_layers = static_cast<int>(d2.layer_pattern.size());
                impl_->config_.num_attention_heads = d2.num_attention_heads;
                impl_->config_.num_key_value_heads = d2.num_key_value_heads;
                impl_->config_.head_dim = d2.head_dim;
                impl_->config_.intermediate_size = d2.intermediate_size;
                impl_->config_.vocab_size = d2.vocab_size;
                impl_->config_.max_position_embeddings = d2.max_position_embeddings;
                impl_->config_.rms_norm_eps = d2.rms_norm_eps;
                impl_->config_.tie_word_embeddings = d2.tie_word_embeddings;
                impl_->config_.bos_token_id = d2.bos_token_id;
                impl_->config_.eos_token_id = d2.eos_token_id;
                impl_->tokenizer_.register_eos_token(d2.eos_token_id);
                AILA_LOG_INFO("[ModelSpec] model_type=%s family=dory2 text_hidden=%d layers=%d vocab=%d loops=%d n_input=%d n_recurrent=%d n_output=%d",
                              impl_->model_spec_.model_type.c_str(),
                              impl_->config_.hidden_size, impl_->config_.num_hidden_layers,
                              impl_->config_.vocab_size, d2.n_recurrent_loops,
                              d2.n_input_layers, d2.n_recurrent_layers, d2.n_output_layers);
            } else {
                impl_->config_ = impl_->model_spec_.qwen3;
                AILA_LOG_INFO("[ModelSpec] model_type=%s family=qwen3_dense hidden=%d layers=%d vocab=%d",
                              impl_->model_spec_.model_type.empty() ? "qwen3" : impl_->model_spec_.model_type.c_str(),
                              impl_->config_.hidden_size, impl_->config_.num_hidden_layers, impl_->config_.vocab_size);
            }

            if (impl_->model_spec_.is_quantized()) {
                if (impl_->model_spec_.is_mlx_affine()) {
                    AILA_LOG_INFO("[ModelSpec] quantization method=mlx_affine bits=%d group_size=%d mode=%s",
                                  impl_->model_spec_.quantization.bits,
                                  impl_->model_spec_.quantization.group_size,
                                  impl_->model_spec_.quantization.mode.c_str());
                } else {
                    AILA_LOG_INFO("[ModelSpec] quantization method=%s 4bit=%s type=%s compute_dtype=%s storage=%s double_quant=%s",
                                  impl_->model_spec_.quantization.quant_method.c_str(),
                                  impl_->model_spec_.quantization.load_in_4bit ? "true" : "false",
                                  impl_->model_spec_.quantization.bnb_4bit_quant_type.c_str(),
                                  impl_->model_spec_.quantization.bnb_4bit_compute_dtype.c_str(),
                                  impl_->model_spec_.quantization.bnb_4bit_quant_storage.c_str(),
                                  impl_->model_spec_.quantization.bnb_4bit_use_double_quant ? "true" : "false");
                }
                std::string quant_error;
                if (!validate_quantization(impl_->model_spec_, &quant_error)) {
                    AILA_LOG_ERROR("[ModelSpec] %s", quant_error.c_str());
                    return false;
                }
            }
        }

        if (max_seq_len > impl_->config_.max_position_embeddings) {
            AILA_LOG_WARN("[Config] max_seq_len=%d exceeds model max_position_embeddings=%d, clamping",
                          max_seq_len, impl_->config_.max_position_embeddings);
            max_seq_len = impl_->config_.max_position_embeddings;
        }

        // 4. Create backend & load model weights
        AILA_LOG_INFO("[4/4] Loading model weights...");
        impl_->backend_ = aila::models::CreateModelBackendForSpec(impl_->model_spec_);
        if (!impl_->backend_) {
            AILA_LOG_ERROR("Unsupported model family for InferenceEngine");
            return false;
        }
        auto* aux_cap = impl_->backend_->AsAuxiliaryModelCapability();
        auto* vis_cap = impl_->backend_->AsVisionCapability();

        const bool use_lazy = aux_cap && aux_cap->PrefersLazyWeights(impl_->model_spec_, !impl_->lora_dir_.empty());
        const bool include_visual = aux_cap && aux_cap->IncludeVisualInLazyWeights(impl_->model_spec_);
        impl_->weights_ = std::make_unique<ModelWeights>(use_lazy
            ? LoadModelWeightsLazy(model_dir, *impl_->ctx_, include_visual)
            : LoadModelWeightsFromDir(model_dir, *impl_->ctx_));

        if (aux_cap) {
            aux_cap->PrepareWeightsBeforeLoad(*impl_->weights_, impl_->model_spec_);
        }

        // 4.5. Load LoRA adapter (if provided)
        aila::lora::LoraAdapter lora_adapter;
        bool has_runtime_lora = false;
        if (!impl_->lora_dir_.empty()) {
            AILA_LOG_INFO("[LoRA] Loading adapter from: %s", impl_->lora_dir_.c_str());
            std::string lora_error;
            if (!aila::lora::LoraLoader::load(impl_->lora_dir_, lora_adapter, &lora_error)) {
                AILA_LOG_ERROR("[LoRA] Failed to load adapter: %s", lora_error.c_str());
                return false;
            }
            AILA_LOG_INFO("[LoRA] Adapter loaded: r=%d alpha=%d scaling=%.2f pairs=%zu",
                          lora_adapter.config.r, lora_adapter.config.lora_alpha,
                          lora_adapter.config.scaling, lora_adapter.pairs.size());

            // Dense models: merge LoRA delta into base weights before backend sees them.
            // Quantized models (NF4 / MLX affine / MLX MXFP4): defer to backend runtime bypass.
            const bool is_quantized_model =
                impl_->model_spec_.is_bitsandbytes_4bit() ||
                impl_->model_spec_.is_mlx_affine() ||
                impl_->model_spec_.is_mlx_mxfp4();
            if (!is_quantized_model) {
                std::string merge_error;
                int merged = aila::lora::LoraLoader::merge_into_weights(*impl_->ctx_, lora_adapter, *impl_->weights_, &merge_error);
                if (merged < 0) {
                    AILA_LOG_ERROR("[LoRA] Merge failed: %s", merge_error.c_str());
                    return false;
                }
                AILA_LOG_INFO("[LoRA] Merged %d weight matrices (dense)", merged);
            } else {
                has_runtime_lora = true;
            }
        }

        // For backends whose vision encoder VRAM must be accounted for before
        // backend_->load() sizes internal caches (e.g. Qwen4Exp), load vision first.
        if (vis_cap && vis_cap->LoadVisionBeforeBackendWeights() && impl_->model_spec_.vision.enabled) {
            (void)vis_cap->LoadVisionEncoder(
                *impl_->ctx_, *impl_->weights_, impl_->model_spec_, impl_->model_dir_,
                "[Vision]", /*requireImageTokenId=*/false);
        }

        // 5. Configure explicit ExecutionPolicy & initialize backend
        aila::lifecycle::KvQuantPolicyConfig kv_policy_cfg;
        kv_policy_cfg.family = impl_->model_spec_.family;
        kv_policy_cfg.max_sequence_length = max_seq_len;
        kv_policy_cfg.shared_session_mode = false;
        const auto kv_policy = aila::lifecycle::ResolveKvQuantPolicy(
            kv_policy_cfg, aila::lifecycle::KvQuantEnvSnapshot::ReadFromEnv());
        if (kv_policy.auto_selected_int8_for_long_context) {
            AILA_LOG_INFO("[Qwen4Exp] Context %d > 65536: auto-selecting INT8 KV cache", max_seq_len);
        }
        const auto exec_overrides = aila::lifecycle::BuildExecutionPolicyOverrides(kv_policy_cfg);
        const auto exec_policy = aila::ExecutionPolicy::Resolve(
            exec_overrides, aila::lifecycle::KvQuantScopeEnvForFamily(kv_policy_cfg.family));
        impl_->backend_->SetExecutionPolicy(exec_policy);

        std::string backend_error;
        if (!impl_->backend_->load(*impl_->ctx_, *impl_->weights_, impl_->model_spec_, max_seq_len, &backend_error)) {
            AILA_LOG_ERROR("Failed to initialize model backend: %s", backend_error.c_str());
            return false;
        }

        if (aux_cap) {
            std::string aux_error;
            if (!aux_cap->LoadAuxiliaryComponents(*impl_->ctx_, impl_->model_dir_, &aux_error)) {
                AILA_LOG_ERROR("Failed to load auxiliary components: %s", aux_error.c_str());
                return false;
            }
            if (aux_cap->RequiresMimiEncoder()) {
                std::string tokenizer_path = impl_->model_dir_ + "/speech_tokenizer/model.safetensors";
                if (std::filesystem::exists(tokenizer_path)) {
                    impl_->mimi_encoder_ = std::make_unique<aila::audio::MimiEncoder>();
                    std::string enc_error;
                    if (impl_->mimi_encoder_->loadWeights(tokenizer_path, &enc_error)) {
                        AILA_LOG_INFO("[TTS] Mimi 12Hz Audio Encoder loaded successfully");
                    } else {
                        AILA_LOG_WARN("[TTS] Failed to load Mimi Audio Encoder: %s", enc_error.c_str());
                        impl_->mimi_encoder_.reset();
                    }
                }
            }
        }

        // Apply runtime LoRA bypass for quantized backends (NF4 / MLX affine / MXFP4).
        if (has_runtime_lora) {
            std::string lora_apply_error;
            if (!impl_->backend_->apply_lora(*impl_->ctx_, lora_adapter, &lora_apply_error)) {
                AILA_LOG_ERROR("[LoRA] Runtime apply_lora failed: %s", lora_apply_error.c_str());
                return false;
            }
            AILA_LOG_INFO("[LoRA] Runtime LoRA applied to backend");
        }

        impl_->audio_encoder_.reset();
        if (aux_cap && aux_cap->RequiresAudioEncoder()) {
            impl_->audio_encoder_ = std::make_unique<aila::audio::Qwen3ASRAudioEncoder>();
            std::string audio_error;
            if (impl_->audio_encoder_->load(*impl_->ctx_, *impl_->weights_, impl_->model_spec_.audio, &audio_error)) {
                AILA_LOG_INFO("[Audio] Qwen3-ASR audio encoder loaded (output_dim=%d)",
                              impl_->audio_encoder_->output_dim());
            } else {
                AILA_LOG_ERROR("[Audio] Audio encoder init failed: %s", audio_error.c_str());
                return false;
            }
        }

        if (vis_cap && !vis_cap->LoadVisionBeforeBackendWeights() &&
            (impl_->model_spec_.vision.enabled || vis_cap->AlwaysTryLoadVision())) {
            (void)vis_cap->LoadVisionEncoder(
                *impl_->ctx_, *impl_->weights_, impl_->model_spec_, impl_->model_dir_,
                "[Vision]", /*requireImageTokenId=*/false);
        }

        auto to_mb = [](size_t bytes) -> double {
            return static_cast<double>(bytes) / (1024.0 * 1024.0);
        };
        AILA_LOG_INFO("[Memory] After model load: current=%.2f MB, peak=%.2f MB",
                      to_mb(impl_->ctx_->current_allocated_bytes()),
                      to_mb(impl_->ctx_->peak_allocated_bytes()));

        // 5. Attach speculative runtimes & run warmup to amortize first-run JIT/primitive costs
        if (aux_cap) aux_cap->SetWarmupMode(true);
        aila::models::SpeculativeSetupOptions spec_opts;
        spec_opts.dflash2Dir = aila::env::read_string("AILA_DFLASH2_MODEL", "");
        spec_opts.enableMtp = aila::env::read_flag("AILA_Q4E_MTP_DRAFT", false) ||
                              aila::env::read_flag("AILA_Q4E_SERVER_MTP", false);
        spec_opts.requireMtpWeightsCheck = true;
        spec_opts.roleLabel = "Opt-in";
        const auto spec_res = aila::models::AttachSpeculativeRuntime(
            *impl_->ctx_, *impl_->backend_, *impl_->weights_, impl_->backend_->max_seq_len(), spec_opts);
        auto* spec_cap = impl_->backend_->AsSpeculativeCapability();

        if (aux_cap && impl_->weights_) {
            (void)aux_cap->ReleaseUnusedWeightShards(*impl_->weights_, spec_res.hasMtp);
        }

        impl_->token_input_staging_ = Tensor::allocate(*impl_->ctx_, {impl_->backend_->max_seq_len()},
                                               aila::DType::s32);
        int init_warmup_mode = aila::env::read_int_raw("AILA_INIT_WARMUP", -1);
        bool run_init_warmup = true;
        if (init_warmup_mode == 0) {
            run_init_warmup = false;
        } else if (init_warmup_mode == 1) {
            run_init_warmup = true;
        } else {
            run_init_warmup = aux_cap ? aux_cap->DefaultInitWarmupEnabled(impl_->model_spec_) : true;
        }

        if (run_init_warmup) {
            auto* diff_cap = impl_->backend_->AsDiffusionCapability();
            if (init_warmup_mode == 1) {
                AILA_LOG_INFO("[Warmup] Running init warmup (forced via AILA_INIT_WARMUP=1)");
            } else if (diff_cap != nullptr) {
                AILA_LOG_INFO("[Warmup] Running DiffusionGemma canvas warmup");
            } else if (impl_->model_spec_.family == ModelFamily::Qwen35Hybrid) {
                AILA_LOG_INFO("[Warmup] Running init warmup for Qwen3.5 hybrid spec (hidden=%d layers=%d)",
                              impl_->model_spec_.qwen35_text.hidden_size,
                              impl_->model_spec_.qwen35_text.num_hidden_layers);
            } else {
                AILA_LOG_INFO("[Warmup] Running init warmup");
            }

            impl_->backend_->reset();

            auto t_warmup_start = std::chrono::high_resolution_clock::now();
            auto t_warmup_end = t_warmup_start;
            if (diff_cap != nullptr) {
                diff_cap->RunBlockDiffusionWarmup(*impl_->ctx_, impl_->model_spec_);
                t_warmup_end = std::chrono::high_resolution_clock::now();
            } else {
                int warmup_token_id = (impl_->config_.bos_token_id >= 0) ? impl_->config_.bos_token_id : 0;
                const int warmup_prefill_len = std::clamp(
                    aux_cap ? aux_cap->DefaultWarmupPrefillRows() : 2, 1, 16);
                int warmup_arr[16] = {};
                for (int i = 0; i < warmup_prefill_len; ++i) warmup_arr[i] = warmup_token_id;
                int* warmup_token_ids = static_cast<int*>(
                    impl_->ctx_->alloc_device(static_cast<size_t>(warmup_prefill_len) * sizeof(int)));
                impl_->ctx_->memcpy_h2d_async(warmup_token_ids, warmup_arr,
                                       static_cast<size_t>(warmup_prefill_len) * sizeof(int));

                int* warmup_argmax = nullptr;
                try {
                    Tensor& warmup_logits =
                        impl_->backend_->forward(*impl_->ctx_, warmup_token_ids, warmup_prefill_len);
                    warmup_argmax = static_cast<int*>(impl_->ctx_->alloc_device(sizeof(int)));
                    ops::argmax(*impl_->ctx_, warmup_logits, impl_->config_.vocab_size, warmup_argmax);
                    impl_->ctx_->synchronize();

                    if (aux_cap) {
                        aux_cap->WarmupPrefillKernels(*impl_->ctx_);
                    }

                    Tensor& warmup_decode_logits = impl_->backend_->forward(*impl_->ctx_, warmup_token_ids, 1);
                    ops::argmax(*impl_->ctx_, warmup_decode_logits, impl_->config_.vocab_size, warmup_argmax);
                    impl_->ctx_->synchronize();

                    if (spec_cap && spec_cap->HasMtp()) {
                        spec_cap->LegacyWarmupMtp(*impl_->ctx_, warmup_token_ids, warmup_arr);
                    }
                    t_warmup_end = std::chrono::high_resolution_clock::now();

                    impl_->ctx_->free_device(warmup_argmax);
                    warmup_argmax = nullptr;
                    impl_->ctx_->free_device(warmup_token_ids);
                    warmup_token_ids = nullptr;
                    impl_->backend_->reset();
                    if (spec_cap) {
                        spec_cap->LegacyResetState();
                    }

                    AILA_LOG_DEBUG("[Warmup Manifest] reached: %d-token prefill (gemm, score buf), prefill kernel warmup, 1-token decode (gemv, decode attn, moe), state reset", warmup_prefill_len);
                } catch (const std::exception& e) {
                    AILA_LOG_ERROR("[Warmup] Lightweight warmup failed: %s", e.what());
                    try { impl_->ctx_->queue().wait_and_throw(); } catch (...) {}
                    if (warmup_argmax) impl_->ctx_->free_device(warmup_argmax);
                    impl_->ctx_->free_device(warmup_token_ids);
                    throw;
                }
            }

            double warmup_ms = std::chrono::duration<double, std::milli>(t_warmup_end - t_warmup_start).count();
            AILA_LOG_INFO("[Warmup] Completed in %.2f ms", warmup_ms);
            AILA_LOG_INFO("[Memory] After warmup: current=%.2f MB, peak=%.2f MB",
                          to_mb(impl_->ctx_->current_allocated_bytes()),
                          to_mb(impl_->ctx_->peak_allocated_bytes()));

            if (vis_cap && vis_cap->VisionEnabled() && vis_cap->VisionEncoder()) {
                auto t_vision_warmup_start = std::chrono::high_resolution_clock::now();
                std::string vision_warmup_error;
                if (vis_cap->VisionEncoder()->warmup(&vision_warmup_error)) {
                    auto t_vision_warmup_end = std::chrono::high_resolution_clock::now();
                    double vision_warmup_ms = std::chrono::duration<double, std::milli>(
                        t_vision_warmup_end - t_vision_warmup_start).count();
                    AILA_LOG_INFO("[Warmup] Vision warmup completed in %.2f ms", vision_warmup_ms);
                } else {
                    AILA_LOG_WARN("[Warmup] Vision warmup failed: %s", vision_warmup_error.c_str());
                }
            }
        } else {
            impl_->backend_->reset();
            if (spec_cap) {
                spec_cap->LegacyResetState();
            }
            if (impl_->model_spec_.family == ModelFamily::Qwen35Hybrid) {
                if (init_warmup_mode == 0) {
                    AILA_LOG_INFO("[Warmup] Skipping init warmup (AILA_INIT_WARMUP=0, hidden=%d layers=%d attn_heads=%d kv_heads=%d)",
                                  impl_->model_spec_.qwen35_text.hidden_size,
                                  impl_->model_spec_.qwen35_text.num_hidden_layers,
                                  impl_->model_spec_.qwen35_text.num_attention_heads,
                                  impl_->model_spec_.qwen35_text.num_key_value_heads);
                } else {
                    AILA_LOG_INFO("[Warmup] Skipping init warmup for unsupported Qwen3.5 hybrid spec (hidden=%d layers=%d attn_heads=%d kv_heads=%d). Set AILA_INIT_WARMUP=1 to force.",
                                  impl_->model_spec_.qwen35_text.hidden_size,
                                  impl_->model_spec_.qwen35_text.num_hidden_layers,
                                  impl_->model_spec_.qwen35_text.num_attention_heads,
                                  impl_->model_spec_.qwen35_text.num_key_value_heads);
                }
            } else if (init_warmup_mode == 0) {
                AILA_LOG_INFO("[Warmup] Skipping init warmup (AILA_INIT_WARMUP=0)");
            } else {
                AILA_LOG_INFO("[Warmup] Skipping init warmup for this model family. Set AILA_INIT_WARMUP=1 to force.");
            }
            AILA_LOG_INFO("[Memory] Warmup skipped: current=%.2f MB, peak=%.2f MB",
                          to_mb(impl_->ctx_->current_allocated_bytes()),
                          to_mb(impl_->ctx_->peak_allocated_bytes()));
        }

        AILA_LOG_INFO("========================================");
        if (aux_cap) aux_cap->SetWarmupMode(false);
        AILA_LOG_INFO("  Engine ready!");
        AILA_LOG_INFO("========================================");

        return true;
    }
