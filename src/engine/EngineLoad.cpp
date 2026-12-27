#include "engine/EngineImpl.hpp"

bool InferenceEngine::init(const std::string& model_dir, int max_seq_len,
              const std::string& lora_dir) {
        clear_error();
        impl_->dflash2_state_.reset();
        impl_->dflash2_.reset();
        impl_->dflash2_fallback_logged_ = false;
        impl_->mtp_state_.reset();
        impl_->mtp_.reset();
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
                 spec.family == ModelFamily::Qwen35Hybrid) &&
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
            if (spec.family == ModelFamily::DiffusionGemma) {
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

        // 4. Load model weights
        AILA_LOG_INFO("[4/4] Loading model weights...");
        const bool skip_q35_vision = aila::env::read_flag("AILA_Q35_SKIP_VISION", false);
        const bool skip_q4e_vision = aila::env::read_flag("AILA_Q4E_SKIP_VISION", false);
        const bool q35_use_lazy =
            impl_->model_spec_.family == ModelFamily::Qwen35Hybrid &&
            (impl_->model_spec_.is_bitsandbytes_4bit() || impl_->model_spec_.is_mlx_affine() || impl_->lora_dir_.empty());
        if (impl_->model_spec_.family == ModelFamily::Qwen4Exp) {
            const bool include_visual = impl_->model_spec_.vision.enabled && !skip_q4e_vision;
            impl_->weights_ = std::make_unique<ModelWeights>(LoadModelWeightsLazy(model_dir, *impl_->ctx_, include_visual));
        } else if (impl_->model_spec_.family == ModelFamily::MuseGlimmer) {
            // Text-only v1: skip ~3.6 GB vision weights completely.
            impl_->weights_ = std::make_unique<ModelWeights>(LoadModelWeightsLazy(model_dir, *impl_->ctx_, /*include_visual=*/false));
        } else if (impl_->model_spec_.family == ModelFamily::MistralLarge5) {
            // Text-only v1: skip ~3.1 GB vision weights completely.
            impl_->weights_ = std::make_unique<ModelWeights>(LoadModelWeightsLazy(model_dir, *impl_->ctx_, /*include_visual=*/false));
        } else if (q35_use_lazy) {
            const bool include_visual = impl_->model_spec_.vision.enabled && !skip_q35_vision;
            impl_->weights_ = std::make_unique<ModelWeights>(LoadModelWeightsLazy(model_dir, *impl_->ctx_, include_visual));
        } else {
            impl_->weights_ = std::make_unique<ModelWeights>(LoadModelWeightsFromDir(model_dir, *impl_->ctx_));
        }

        // Retain DiffusionGemma vision weights unless explicitly released by env
        const bool release_dg_vision = aila::env::read_flag("AILA_DG_RELEASE_VISION", false);
        if (impl_->model_spec_.family == ModelFamily::DiffusionGemma && release_dg_vision) {
            auto vision_stats = impl_->weights_->erase_with_prefix("model.encoder.vision_tower");
            auto embed_stats = impl_->weights_->erase_with_prefix("model.encoder.embed_vision");
            AILA_LOG_INFO("[DiffusionGemma] Released vision weights (%zu tensors, %.1f MB)",
                          vision_stats.count + embed_stats.count,
                          (vision_stats.bytes + embed_stats.bytes) / (1024.0 * 1024.0));
        }

        // 4.5. Load LoRA adapter (if provided)
        aila::lora::LoraAdapter lora_adapter;
        bool has_nf4_lora = false;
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
            // NF4 models: defer to backend (weights are packed uint8, cannot merge in-place).
            if (!impl_->model_spec_.is_bitsandbytes_4bit()) {
                std::string merge_error;
                int merged = aila::lora::LoraLoader::merge_into_weights(*impl_->ctx_, lora_adapter, *impl_->weights_, &merge_error);
                if (merged < 0) {
                    AILA_LOG_ERROR("[LoRA] Merge failed: %s", merge_error.c_str());
                    return false;
                }
                AILA_LOG_INFO("[LoRA] Merged %d weight matrices (dense)", merged);
            } else {
                has_nf4_lora = true;
            }
        }

        // For Qwen4Exp, load the vision encoder BEFORE backend_->load() so its
        // static VRAM footprint (~230 MB NF4) is already counted in
        // ctx_->current_allocated_bytes() when Qwen4ExpLoader sizes the expert cache.
        impl_->vision_backend_enabled_ = false;
        impl_->vision_encoder_.reset();
        if (impl_->model_spec_.family == ModelFamily::Qwen4Exp && impl_->model_spec_.vision.enabled && !skip_q4e_vision) {
            impl_->vision_encoder_ = std::make_unique<aila::vision::Qwen35VisionEncoder>();
            std::string vision_error;
            if (impl_->vision_encoder_->load(*impl_->ctx_, *impl_->weights_, impl_->model_spec_, impl_->model_dir_, &vision_error)) {
                impl_->vision_backend_enabled_ = true;
                AILA_LOG_INFO("[Vision] Qwen4Exp vision encoder loaded (out_hidden=%d)",
                              impl_->vision_encoder_->out_hidden_size());
            } else {
                AILA_LOG_WARN("[Vision] Qwen4Exp vision encoder init failed, falling back to text-only: %s",
                              vision_error.c_str());
                impl_->vision_encoder_.reset();
                impl_->vision_backend_enabled_ = false;
                if (impl_->weights_) {
                    impl_->ctx_->synchronize();
                    impl_->weights_->erase_with_prefix("model.visual.");
                    impl_->weights_->erase_with_prefix("visual.");
                }
            }
        } else if (impl_->model_spec_.family == ModelFamily::Qwen4Exp && skip_q4e_vision) {
            AILA_LOG_INFO("[Vision] Qwen4Exp vision encoder skipped via AILA_Q4E_SKIP_VISION=1");
        }

        // 5. Initialize backend
        if (impl_->model_spec_.family == ModelFamily::Qwen4Exp &&
            max_seq_len > 65536 &&
            !aila::env::g_kv_quant_override &&
            aila::env::read_string("AILA_KV_QUANT", "").empty()) {
#ifdef _WIN32
            _putenv_s("AILA_KV_QUANT", "1");
            if (aila::env::read_string("AILA_KV_QUANT_FORMAT", "").empty()) {
                _putenv_s("AILA_KV_QUANT_FORMAT", "int8");
            }
#else
            setenv("AILA_KV_QUANT", "1", 1);
            if (aila::env::read_string("AILA_KV_QUANT_FORMAT", "").empty()) {
                setenv("AILA_KV_QUANT_FORMAT", "int8", 1);
            }
#endif
            AILA_LOG_INFO("[Qwen4Exp] Context %d > 65536: auto-selecting INT8 KV cache", max_seq_len);
        }
        if (impl_->model_spec_.family == ModelFamily::Qwen3TTS) {
            impl_->backend_ = std::make_unique<Qwen3TTSBackend>();
        } else if (impl_->model_spec_.family == ModelFamily::Qwen3ASR) {
            impl_->backend_ = std::make_unique<Qwen3ASRBackend>();
        } else if (impl_->model_spec_.family == ModelFamily::Qwen3ForceAligner) {
            impl_->backend_ = std::make_unique<Qwen3ForceAlignerBackend>();
        } else if (impl_->model_spec_.family == ModelFamily::Qwen4Exp) {
            impl_->backend_ = std::make_unique<Qwen4ExpBnb4Backend>();
        } else if (impl_->model_spec_.family == ModelFamily::DiffusionGemma) {
            impl_->backend_ = std::make_unique<DiffusionGemmaBnb4Backend>();
        } else if (impl_->model_spec_.family == ModelFamily::MuseGlimmer) {
            impl_->backend_ = std::make_unique<MuseGlimmerBackend>();
        } else if (impl_->model_spec_.family == ModelFamily::MistralLarge5) {
            impl_->backend_ = std::make_unique<MistralLarge5Backend>();
        } else if (impl_->model_spec_.family == ModelFamily::Qwen35Hybrid) {
            impl_->backend_ = std::make_unique<Qwen35HybridBackend>();
        } else {
            impl_->backend_ = std::make_unique<Qwen3Backend>();
        }

        std::string backend_error;
        if (!impl_->backend_->load(*impl_->ctx_, *impl_->weights_, impl_->model_spec_, max_seq_len, &backend_error)) {
            AILA_LOG_ERROR("Failed to initialize model backend: %s", backend_error.c_str());
            return false;
        }

        if (impl_->model_spec_.family == ModelFamily::Qwen3TTS) {
            auto tts_backend = dynamic_cast<Qwen3TTSBackend*>(impl_->backend_.get());
            if (tts_backend) {
                std::string mimi_error;
                if (!tts_backend->load_mimi_vocoder(*impl_->ctx_, impl_->model_dir_, &mimi_error)) {
                    AILA_LOG_ERROR("Failed to load Mimi Vocoder for Qwen3TTS: %s", mimi_error.c_str());
                    return false;
                }
            }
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

        // Apply LoRA to NF4 backend (weights are packed uint8, must be done at runtime)
        if (has_nf4_lora) {
            std::string lora_apply_error;
            if (!impl_->backend_->apply_lora(*impl_->ctx_, lora_adapter, &lora_apply_error)) {
                AILA_LOG_ERROR("[LoRA] NF4 apply_lora failed: %s", lora_apply_error.c_str());
                return false;
            }
            AILA_LOG_INFO("[LoRA] NF4 runtime LoRA applied to backend");
        }

        impl_->audio_encoder_.reset();
        if (impl_->model_spec_.family == ModelFamily::Qwen3ASR ||
            impl_->model_spec_.family == ModelFamily::Qwen3ForceAligner) {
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

        if (impl_->model_spec_.family == ModelFamily::Qwen35Hybrid && impl_->model_spec_.vision.enabled && !skip_q35_vision) {
            impl_->vision_encoder_ = std::make_unique<aila::vision::Qwen35VisionEncoder>();
            std::string vision_error;
            if (impl_->vision_encoder_->load(*impl_->ctx_, *impl_->weights_, impl_->model_spec_, impl_->model_dir_, &vision_error)) {
                impl_->vision_backend_enabled_ = true;
                AILA_LOG_INFO("[Vision] Qwen3.5 vision encoder loaded (out_hidden=%d)",
                              impl_->vision_encoder_->out_hidden_size());
            } else {
                AILA_LOG_WARN("[Vision] Vision encoder init failed, falling back to text-only: %s",
                              vision_error.c_str());
                impl_->vision_encoder_.reset();
                impl_->vision_backend_enabled_ = false;
                if (impl_->weights_) {
                    impl_->ctx_->synchronize();
                    impl_->weights_->erase_with_prefix("model.visual.");
                    impl_->weights_->erase_with_prefix("visual.");
                }
            }
        } else if (impl_->model_spec_.family == ModelFamily::Qwen35Hybrid && skip_q35_vision) {
            AILA_LOG_INFO("[Vision] Qwen3.5 vision encoder skipped via AILA_Q35_SKIP_VISION=1");
        } else if (impl_->model_spec_.family == ModelFamily::DiffusionGemma) {
            impl_->vision_encoder_ = std::make_unique<aila::vision::Gemma4VisionEncoder>();
            std::string vision_error;
            if (impl_->vision_encoder_->load(*impl_->ctx_, *impl_->weights_, impl_->model_spec_, impl_->model_dir_, &vision_error)) {
                impl_->vision_backend_enabled_ = true;
                AILA_LOG_INFO("[Vision] Gemma4/DiffusionGemma vision encoder loaded (out_hidden=%d)",
                              impl_->vision_encoder_->out_hidden_size());
            } else {
                AILA_LOG_WARN("[Vision] Gemma4 vision encoder init failed, falling back to text-only: %s",
                              vision_error.c_str());
                impl_->vision_encoder_.reset();
                impl_->vision_backend_enabled_ = false;
            }
        }

        if (q35_use_lazy && impl_->weights_) {
            auto* q35_backend = dynamic_cast<Qwen35HybridBackend*>(impl_->backend_.get());
            std::vector<std::string> keep_prefixes;
            if (q35_backend && q35_backend->HasHostEmbedding()) {
                keep_prefixes.emplace_back("model.language_model.embed_tokens.weight");
            }
            const size_t released_shards = impl_->weights_->release_unused_shards(keep_prefixes);
            if (released_shards > 0) {
                AILA_LOG_INFO("[Qwen3.5] Released %zu unused safetensors shard mapping(s)",
                              released_shards);
            }
        }

        auto to_mb = [](size_t bytes) -> double {
            return static_cast<double>(bytes) / (1024.0 * 1024.0);
        };
        AILA_LOG_INFO("[Memory] After model load: current=%.2f MB, peak=%.2f MB",
                      to_mb(impl_->ctx_->current_allocated_bytes()),
                      to_mb(impl_->ctx_->peak_allocated_bytes()));

        // 5. Warmup to amortize first-run JIT/primitive costs
        auto* q4e_warmup_backend=dynamic_cast<Qwen4ExpBnb4Backend*>(impl_->backend_.get());
        if(q4e_warmup_backend)q4e_warmup_backend->SetColdEpochEnabled(false);
        auto* ml5_warmup_backend=dynamic_cast<MistralLarge5Backend*>(impl_->backend_.get());
        if(ml5_warmup_backend)ml5_warmup_backend->SetAdaptiveEnabled(false);
        std::string dflash2_dir = aila::env::read_string("AILA_DFLASH2_MODEL", "");
        bool requested_engine_mtp = q4e_warmup_backend != nullptr &&
            (aila::env::read_flag("AILA_Q4E_MTP_DRAFT", false) ||
             aila::env::read_flag("AILA_Q4E_SERVER_MTP", false));
        if (requested_engine_mtp && !dflash2_dir.empty()) {
            AILA_LOG_WARN("[DFlash2] Both --dflash2-model and --mtp were requested; prioritizing DFlash 2 and disabling built-in MTP");
        }
        const bool has_mtp_weights = impl_->weights_ && (impl_->weights_->has_host("mtp.fc_embedding.weight") ||
                                                  impl_->weights_->has_host("mtp.layers.0.self_attn.q_proj.weight"));
        if (requested_engine_mtp && !has_mtp_weights) {
            AILA_LOG_WARN("[MTP] Checkpoint does not contain mtp.* weights; disabling built-in MTP");
        }
        const bool enable_engine_mtp = requested_engine_mtp && has_mtp_weights && dflash2_dir.empty();
        if (enable_engine_mtp) {
            const int mtp_cap = Qwen4ExpMtpRuntime::EffectiveCapacity(impl_->backend_->max_seq_len());
            if (mtp_cap >= 2 && mtp_cap <= impl_->backend_->max_seq_len()) {
                impl_->mtp_ = std::make_unique<Qwen4ExpMtpRuntime>(*impl_->ctx_, *q4e_warmup_backend, *impl_->weights_, mtp_cap);
                impl_->mtp_state_ = impl_->mtp_->CreateState();
            }
        }
        if (!dflash2_dir.empty()) {
            aila::DFlash2LoadOptions df_opts;
            df_opts.codebooks_on_host = !aila::env::read_flag("AILA_DFLASH2_GPU_CODEBOOKS", false);
            df_opts.quant_mode = aila::ParseDFlash2QuantMode(
                aila::env::read_string("AILA_DFLASH2_QUANT", "nf4"));
            df_opts.nf4_bf16_scales = true;
            std::string df_err;
            auto df_rt = std::make_unique<aila::DFlash2Runtime>();
            bool df_ok = false;
            if (q4e_warmup_backend != nullptr) {
                df_ok = df_rt->InitQwen4Exp(*impl_->ctx_, *q4e_warmup_backend, dflash2_dir, df_opts, &df_err);
            } else if (auto* q35_b = dynamic_cast<Qwen35HybridBackend*>(impl_->backend_.get())) {
                df_ok = df_rt->InitQwen35(*impl_->ctx_, *q35_b, dflash2_dir, df_opts, &df_err);
            } else if (auto* mg_b = dynamic_cast<MuseGlimmerBackend*>(impl_->backend_.get())) {
                df_ok = df_rt->InitMuseGlimmer(*impl_->ctx_, *mg_b, dflash2_dir, df_opts, &df_err);
            } else {
                df_err = "DFlash 2 is only supported for Qwen4Exp, Qwen35Hybrid, and MuseGlimmer target models";
            }
            if (!df_ok) {
                throw std::runtime_error("Failed to initialize DFlash 2 drafter: " + df_err);
            }
            impl_->dflash2_state_ = df_rt->CreateState(*impl_->ctx_, impl_->backend_->max_seq_len());
            impl_->dflash2_ = std::move(df_rt);
            AILA_LOG_INFO("[DFlash2] Opt-in drafter ready from %s (quant=%s, codebooks_on_host=%d, block_size=%d)",
                          dflash2_dir.c_str(), aila::DFlash2QuantModeName(impl_->dflash2_->Draft().QuantMode()),
                          df_opts.codebooks_on_host ? 1 : 0,
                          impl_->dflash2_->Draft().Config().block_size);
        }
        if (q4e_warmup_backend && impl_->weights_) {
            std::vector<std::string> keep_prefixes;
            const std::string& w_prefix = q4e_warmup_backend->WeightPrefix();
            if (!q4e_warmup_backend->HasResidentPleShards()) {
                keep_prefixes.emplace_back(
                    w_prefix + "layers.1.ple.ple_embedding.ngram_embedding.");
            }
            if (impl_->mtp_) keep_prefixes.emplace_back("mtp.layers.0.mlp.experts.");
            if (!q4e_warmup_backend->HasResidentEmbedding()) {
                keep_prefixes.emplace_back(w_prefix + "embed_tokens.");
            }
            const size_t released_shards = impl_->weights_->release_unused_shards(keep_prefixes);
            if (released_shards > 0) {
                AILA_LOG_INFO("[Qwen4Exp] Released %zu unused safetensors shard mapping(s)",
                              released_shards);
            }
        }
        bool is_exact_q35_0p8b_spec =
            (impl_->model_spec_.family == ModelFamily::Qwen35Hybrid) &&
            is_exact_qwen35_hybrid_0p8b_spec(impl_->model_spec_.qwen35_text);
        impl_->token_input_staging_ = Tensor::allocate(*impl_->ctx_, {impl_->backend_->max_seq_len()},
                                               aila::DType::s32);
        int init_warmup_mode = aila::env::read_int_raw("AILA_INIT_WARMUP", -1);
        bool run_init_warmup = true;
        if (init_warmup_mode == 0) {
            run_init_warmup = false;
        } else if (init_warmup_mode == 1) {
            run_init_warmup = true;
        } else if (impl_->model_spec_.family == ModelFamily::Qwen35Hybrid && !is_supported_qwen35_hybrid_text_spec(impl_->model_spec_.qwen35_text)) {
            run_init_warmup = false;
        } else if (impl_->model_spec_.family == ModelFamily::Qwen3TTS) {
            run_init_warmup = false;
        } else if (impl_->model_spec_.family == ModelFamily::DiffusionGemma) {
            // vLLM-style warmup: one or more dummy full-canvas decoder passes
            // at init amortize SYCL kernel JIT, oneDNN primitive creation,
            // buffer allocation, and GPU clock ramp before the first real
            // request.  Auto-enable for DiffusionGemma; AILA_INIT_WARMUP=0
            // still disables it for cold-start measurement.
            run_init_warmup = true;
        }

        if (run_init_warmup) {
            if (init_warmup_mode == 1) {
                AILA_LOG_INFO("[Warmup] Running init warmup (forced via AILA_INIT_WARMUP=1)");
            } else if (impl_->model_spec_.family == ModelFamily::DiffusionGemma) {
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
            if (impl_->model_spec_.family == ModelFamily::DiffusionGemma) {
                auto* dg_backend =
                    dynamic_cast<DiffusionGemmaBnb4Backend*>(impl_->backend_.get());
                if (!dg_backend) {
                    AILA_LOG_WARN(
                        "[Warmup] DiffusionGemma backend unavailable; skipping warmup");
                    impl_->backend_->reset();
                } else {
                    const int canvas_len =
                        impl_->model_spec_.diffusion_gemma.canvas_length;
                    const int hidden =
                        impl_->model_spec_.diffusion_gemma.text.hidden_size;
                    const int warmup_passes = aila::env::read_int_raw(
                        "AILA_DG_WARMUP_PASSES", 1);
                    int warmup_canvas = aila::env::read_int_raw(
                        "AILA_DG_WARMUP_CANVAS", 0);
                    if (warmup_canvas <= 0) {
                        warmup_canvas = canvas_len;
                    }
                    warmup_canvas = std::min(warmup_canvas, canvas_len);
                    AILA_LOG_INFO(
                        "[Warmup] DiffusionGemma canvas=%d passes=%d",
                        warmup_canvas, warmup_passes);

                    // Dummy prompt encode warms the encode path (same decoder
                    // layers, small-M GEMM and masked attention).
                    constexpr int kWarmupPromptTokens = 8;
                    std::vector<int> dummy_prompt(kWarmupPromptTokens, 0);
                    int* prompt_dev = static_cast<int*>(
                        impl_->ctx_->alloc_device(kWarmupPromptTokens * sizeof(int)));
                    impl_->ctx_->memcpy_h2d_async(prompt_dev, dummy_prompt.data(),
                                           dummy_prompt.size() * sizeof(int));
                    std::string encode_error;
                    dg_backend->diffusion_encode(*impl_->ctx_, prompt_dev,
                                                 kWarmupPromptTokens,
                                                 &encode_error);
                    impl_->ctx_->synchronize();
                    impl_->ctx_->free_device(prompt_dev);

                    // Dummy full-canvas decoder passes with zero soft
                    // self-conditioning exercise every layer: full/linear
                    // attention, dense MLP, router, MoE, and logits.  The
                    // canvas tokens are discarded after warmup; KV cache
                    // positions written here are fully overwritten by the
                    // real encode + first canvas pass (reset clears
                    // current_len_).
                    std::vector<int> dummy_canvas(
                        static_cast<size_t>(warmup_canvas));
                    for (int i = 0; i < warmup_canvas; ++i) {
                        dummy_canvas[static_cast<size_t>(i)] =
                            i % impl_->model_spec_.diffusion_gemma.text.vocab_size;
                    }
                    int* canvas_dev = static_cast<int*>(
                        impl_->ctx_->alloc_device(
                            static_cast<size_t>(warmup_canvas) * sizeof(int)));
                    impl_->ctx_->memcpy_h2d_async(canvas_dev, dummy_canvas.data(),
                                           dummy_canvas.size() * sizeof(int));
                    auto* sc_dev = static_cast<sycl::ext::oneapi::bfloat16*>(
                        impl_->ctx_->alloc_device(
                            static_cast<size_t>(warmup_canvas) * hidden *
                            sizeof(sycl::ext::oneapi::bfloat16)));
                    impl_->ctx_->queue().memset(sc_dev, 0,
                                         static_cast<size_t>(warmup_canvas) *
                                             hidden *
                                             sizeof(sycl::ext::oneapi::bfloat16));

                    Tensor* warmup_logits = nullptr;
                    try {
                        for (int pass = 0; pass < warmup_passes; ++pass) {
                            warmup_logits = &dg_backend->diffusion_decode_canvas(
                                *impl_->ctx_, canvas_dev, sc_dev, warmup_canvas);
                        }
                        if (warmup_logits != nullptr) {
                            dg_backend->diffusion_compute_soft_embeds(
                                *impl_->ctx_, *warmup_logits, warmup_canvas);
                            const int vocab =
                                impl_->model_spec_.diffusion_gemma.text.vocab_size;
                            int* dummy_argmax_dev = static_cast<int*>(
                                impl_->ctx_->alloc_device(
                                    static_cast<size_t>(warmup_canvas) *
                                    sizeof(int)));
                            float* dummy_entropy_dev = static_cast<float*>(
                                impl_->ctx_->alloc_device(
                                    static_cast<size_t>(warmup_canvas) *
                                    sizeof(float)));
                            ops::diffusion_argmax_device(
                                *impl_->ctx_,
                                static_cast<const float*>(
                                    warmup_logits->data()),
                                dummy_argmax_dev, warmup_canvas, vocab);
                            ops::diffusion_softmax_entropy_device(
                                *impl_->ctx_,
                                static_cast<const float*>(
                                    warmup_logits->data()),
                                dummy_entropy_dev, warmup_canvas, vocab);
                            impl_->ctx_->synchronize();
                            impl_->ctx_->free_device(dummy_argmax_dev);
                            impl_->ctx_->free_device(dummy_entropy_dev);
                        }
                        impl_->ctx_->synchronize();
                    } catch (const std::exception& error) {
                        AILA_LOG_ERROR(
                            "[Warmup] DiffusionGemma warmup failed: %s",
                            error.what());
                        throw;
                    }

                    impl_->ctx_->free_device(canvas_dev);
                    impl_->ctx_->free_device(sc_dev);
                    impl_->backend_->reset();

                    t_warmup_end =
                        std::chrono::high_resolution_clock::now();
                }
            } else {
            // Lightweight warmup: 2-token prefill (like llama.cpp's approach).
            // A pure decode (seq_len=1) would skip prefill-score buffer allocation;
            // the first real prefill would then allocate a large buffer directly
            // and occasionally trigger GPU-level crashes on Arc A770.  Two tokens
            // trigger the prefill path with a 2×2 score buffer (~tens of bytes),
            // exercising the same allocation path as a real prefill at minimal cost.
            int warmup_token_id = (impl_->config_.bos_token_id >= 0) ? impl_->config_.bos_token_id : 0;
            const int warmup_prefill_len = q4e_warmup_backend ? 16 : 2;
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

                if (q4e_warmup_backend) {
                    q4e_warmup_backend->WarmupPrefillKernels(*impl_->ctx_);
                }

                // H0: exercise count=1 decode step while session has cached tokens,
                // compiling decode GEMV, decode attention / JM, decode MoE, and LM head.
                Tensor& warmup_decode_logits = impl_->backend_->forward(*impl_->ctx_, warmup_token_ids, 1);
                ops::argmax(*impl_->ctx_, warmup_decode_logits, impl_->config_.vocab_size, warmup_argmax);
                impl_->ctx_->synchronize();

                if (q4e_warmup_backend && impl_->mtp_ && impl_->mtp_state_) {
                    impl_->backend_->reset();
                    impl_->mtp_state_->length = 0;
                    impl_->mtp_state_->valid = true;
                    ForwardOptions warm_opts;
                    warm_opts.host_token_ids = warmup_arr;
                    (void)impl_->backend_->forward(*impl_->ctx_, warmup_token_ids, 2, warm_opts);
                    std::vector<int> warm_vec(warmup_arr, warmup_arr + 2);
                    impl_->mtp_->AfterForward(*impl_->mtp_state_, 0, warm_vec);
                    auto& warm_sess = q4e_warmup_backend->DefaultSession(*impl_->ctx_);
                    (void)impl_->mtp_->ForwardWindow(warm_sess, *impl_->mtp_state_, warmup_token_id,
                                              [](int) { return false; }, 2);
                    for (int w = 2; w <= impl_->mtp_->ConfiguredWidth(); ++w) {
                        if (warm_sess.CurrentLength() + w <= impl_->mtp_->Capacity()) {
                            (void)impl_->mtp_->ForwardWindow(warm_sess, *impl_->mtp_state_, warmup_token_id,
                                                      [](int) { return true; }, w);
                        }
                    }
                    impl_->mtp_->ResetStats();
                }
                t_warmup_end = std::chrono::high_resolution_clock::now();

                impl_->ctx_->free_device(warmup_argmax);
                warmup_argmax = nullptr;
                impl_->ctx_->free_device(warmup_token_ids);
                warmup_token_ids = nullptr;
                impl_->backend_->reset();
                if (impl_->mtp_state_) {
                    impl_->mtp_state_->length = 0;
                    impl_->mtp_state_->valid = true;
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

            if (impl_->vision_backend_enabled_ && impl_->vision_encoder_) {
                auto t_vision_warmup_start = std::chrono::high_resolution_clock::now();
                std::string vision_warmup_error;
                if (impl_->vision_encoder_->warmup(&vision_warmup_error)) {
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
            if (impl_->mtp_state_) {
                impl_->mtp_state_->length = 0;
                impl_->mtp_state_->valid = true;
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
        if(q4e_warmup_backend)q4e_warmup_backend->SetColdEpochEnabled(true);
        if(ml5_warmup_backend)ml5_warmup_backend->SetAdaptiveEnabled(true);
        AILA_LOG_INFO("  Engine ready!");
        AILA_LOG_INFO("========================================");

        return true;
    }
