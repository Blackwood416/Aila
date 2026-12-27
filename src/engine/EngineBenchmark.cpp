#include "engine/Engine.hpp"

double InferenceEngine::benchmark_prefill(const std::vector<int>& token_ids) {
        if (backend_) backend_->reset();
        cached_ids_.clear();
        benchmark_seed_ready_ = false;
        if (dflash2_ && dflash2_state_) {
            dflash2_->ResetStats();
            dflash2_state_->Reset();
            std::vector<int32_t> ids_i32(token_ids.begin(), token_ids.end());
            auto t0 = std::chrono::high_resolution_clock::now();
            if (auto* q4e_df = dynamic_cast<Qwen4ExpBnb4Backend*>(backend_.get())) {
                benchmark_seed_token_ = dflash2_->PrefillQwen4Exp(
                    *ctx_, *q4e_df, q4e_df->DefaultSession(*ctx_), *dflash2_state_, ids_i32);
            } else if (auto* q35_df = dynamic_cast<Qwen35HybridBackend*>(backend_.get())) {
                benchmark_seed_token_ = dflash2_->PrefillQwen35(
                    *ctx_, *q35_df, q35_df->DefaultSession(*ctx_), *dflash2_state_, ids_i32);
            } else if (auto* mg_df = dynamic_cast<MuseGlimmerBackend*>(backend_.get())) {
                benchmark_seed_token_ = dflash2_->PrefillMuseGlimmer(
                    *ctx_, *mg_df, mg_df->DefaultSession(*ctx_), *dflash2_state_, ids_i32);
            } else {
                throw std::runtime_error("DFlash2 benchmark_prefill: unsupported backend");
            }
            ctx_->synchronize();
            auto t1 = std::chrono::high_resolution_clock::now();
            benchmark_seed_ready_ = true;
            return std::chrono::duration<double, std::milli>(t1 - t0).count();
        }

        int* device_ids = static_cast<int*>(ctx_->alloc_device(token_ids.size() * sizeof(int)));
        ctx_->memcpy_h2d(device_ids, token_ids.data(), token_ids.size() * sizeof(int));

        auto t0 = std::chrono::high_resolution_clock::now();
        Tensor& logits = backend_->forward(*ctx_, device_ids, static_cast<int>(token_ids.size()));
        ctx_->synchronize();
        auto t1 = std::chrono::high_resolution_clock::now();

        // Prepare a valid decode seed token from prefill logits
        int* bench_seed_device = static_cast<int*>(ctx_->alloc_device(sizeof(int)));
        ops::argmax(*ctx_, logits, config_.vocab_size, bench_seed_device);
        ctx_->memcpy_d2h(&benchmark_seed_token_, bench_seed_device, sizeof(int));
        ctx_->free_device(bench_seed_device);
        benchmark_seed_ready_ = true;

        ctx_->free_device(device_ids);
        return std::chrono::duration<double, std::milli>(t1 - t0).count();
    }

double InferenceEngine::benchmark_decode(int num_tokens, const GenerationConfig* decode_config) {
        if (num_tokens <= 0) {
            return 0.0;
        }
        if (!benchmark_seed_ready_) {
            AILA_LOG_WARN("[Bench] benchmark_decode called without a valid prefill seed, using BOS token as fallback");
            benchmark_seed_token_ = config_.bos_token_id;
            if (benchmark_seed_token_ < 0 || benchmark_seed_token_ >= config_.vocab_size) {
                benchmark_seed_token_ = std::max(0, config_.eos_token_id);
            }
        }

        GenerationConfig bench_gen_cfg;
        bench_gen_cfg.do_sample = false;
        if (decode_config) {
            bench_gen_cfg = *decode_config;
        }
        if (bench_gen_cfg.do_sample && bench_gen_cfg.use_fixed_seed) {
            ops::set_sampling_seed(bench_gen_cfg.sampling_seed);
        }

        if (dflash2_ && dflash2_state_ && !bench_gen_cfg.do_sample && !bench_gen_cfg.has_penalties()) {
            dflash2_->ResetStats();
            auto* q4e_df = dynamic_cast<Qwen4ExpBnb4Backend*>(backend_.get());
            auto* q35_df = dynamic_cast<Qwen35HybridBackend*>(backend_.get());
            auto* mg_df = dynamic_cast<MuseGlimmerBackend*>(backend_.get());
            if (!q4e_df && !q35_df && !mg_df) {
                throw std::runtime_error("DFlash2 benchmark_decode: unsupported backend");
            }
            auto never_eos = [](int32_t) { return false; };
            int32_t anchor = benchmark_seed_token_;
            int emitted = 0;
            auto t0 = std::chrono::high_resolution_clock::now();
            while (emitted < num_tokens) {
                const int rem = num_tokens - emitted;
                aila::DFlash2StepResult step = q4e_df
                    ? dflash2_->StepGreedyQwen4Exp(
                          *ctx_, *q4e_df, q4e_df->DefaultSession(*ctx_),
                          *dflash2_state_, anchor, rem, never_eos)
                    : (q35_df
                        ? dflash2_->StepGreedyQwen35(
                              *ctx_, *q35_df, q35_df->DefaultSession(*ctx_),
                              *dflash2_state_, anchor, rem, never_eos)
                        : dflash2_->StepMuseGlimmer(
                              *ctx_, *mg_df, mg_df->DefaultSession(*ctx_),
                              *dflash2_state_, anchor, rem, never_eos));
                emitted += static_cast<int>(step.emitted_tokens.size());
                if (step.emitted_tokens.empty()) break;
                anchor = step.next_anchor;
            }
            ctx_->synchronize();
            auto t1 = std::chrono::high_resolution_clock::now();
            benchmark_seed_token_ = anchor;
            benchmark_seed_ready_ = true;
            AILA_LOG_INFO("[DFlash2 Bench] %s", dflash2_->Stats().FormatSummary().c_str());
            return std::chrono::duration<double, std::milli>(t1 - t0).count();
        }

        auto t0 = std::chrono::high_resolution_clock::now();
        if (auto* q4e_bench = dynamic_cast<Qwen4ExpBnb4Backend*>(backend_.get());
            q4e_bench != nullptr && !bench_gen_cfg.do_sample && !bench_gen_cfg.has_penalties()) {
            int cur_tok = benchmark_seed_token_;
            int* dev_tok = static_cast<int*>(ctx_->alloc_device(sizeof(int)));
            int* dev_out = static_cast<int*>(ctx_->alloc_device(sizeof(int)));
            auto& sess = q4e_bench->DefaultSession(*ctx_);
            for (int i = 0; i < num_tokens; ++i) {
                ForwardOptions opts;
                opts.need_logits = true;
                opts.host_token_ids = &cur_tok;
                opts.skip_logits_d2d_if_l0_argmax = true;
                Tensor& logits = q4e_bench->Forward(*ctx_, sess, dev_tok, 1, opts);
                int next_tok = -1;
                if (!q4e_bench->ConsumeLastL0Argmax(&next_tok)) {
                    ops::argmax(*ctx_, logits, config_.vocab_size, dev_out);
                    ctx_->memcpy_d2h(&next_tok, dev_out, sizeof(int));
                }
                cur_tok = next_tok;
            }
            ctx_->synchronize();
            auto t1 = std::chrono::high_resolution_clock::now();
            benchmark_seed_token_ = cur_tok;
            benchmark_seed_ready_ = true;
            ctx_->free_device(dev_tok);
            ctx_->free_device(dev_out);
            return std::chrono::duration<double, std::milli>(t1 - t0).count();
        }
        if (auto* ml5_bench = dynamic_cast<MistralLarge5Backend*>(backend_.get());
            ml5_bench != nullptr && !bench_gen_cfg.do_sample && !bench_gen_cfg.has_penalties()) {
            int cur_tok = benchmark_seed_token_;
            int* dev_tok = static_cast<int*>(ctx_->alloc_device(sizeof(int)));
            int* dev_out = static_cast<int*>(ctx_->alloc_device(sizeof(int)));
            auto& sess = ml5_bench->DefaultSession(*ctx_);
            for (int i = 0; i < num_tokens; ++i) {
                ForwardOptions opts;
                opts.need_logits = true;
                opts.host_token_ids = &cur_tok;
                opts.skip_logits_d2d_if_l0_argmax = true;
                Tensor& logits = ml5_bench->Forward(*ctx_, sess, dev_tok, 1, opts);
                int next_tok = -1;
                if (!ml5_bench->ConsumeLastL0Argmax(&next_tok)) {
                    ops::argmax(*ctx_, logits, config_.vocab_size, dev_out);
                    ctx_->memcpy_d2h(&next_tok, dev_out, sizeof(int));
                }
                cur_tok = next_tok;
            }
            ctx_->synchronize();
            auto t1 = std::chrono::high_resolution_clock::now();
            benchmark_seed_token_ = cur_tok;
            benchmark_seed_ready_ = true;
            ctx_->free_device(dev_tok);
            ctx_->free_device(dev_out);
            return std::chrono::duration<double, std::milli>(t1 - t0).count();
        }
        bool can_use_device_sample = ops::can_use_device_sampling(config_.vocab_size, bench_gen_cfg);
        bool use_fast_device_chain = (!bench_gen_cfg.has_penalties()) &&
                                     (!bench_gen_cfg.do_sample || can_use_device_sample);
        if (use_fast_device_chain) {
            int* token_chain_device = static_cast<int*>(
                ctx_->alloc_device(static_cast<size_t>(num_tokens + 1) * sizeof(int)));
            ctx_->memcpy_h2d(token_chain_device, &benchmark_seed_token_, sizeof(int));

            for (int i = 0; i < num_tokens; i++) {
                Tensor& logits = backend_->forward(*ctx_, token_chain_device + i, 1);
                if (!bench_gen_cfg.do_sample) {
                    ops::argmax(*ctx_, logits, config_.vocab_size, token_chain_device + i + 1);
                } else {
                    ops::sample_with_config_device(*ctx_, logits, config_.vocab_size,
                                                   bench_gen_cfg, ops::next_sampling_uniform(),
                                                   token_chain_device + i + 1);
                }
            }
            ctx_->synchronize();
            auto t1 = std::chrono::high_resolution_clock::now();

            ctx_->memcpy_d2h(&benchmark_seed_token_, token_chain_device + num_tokens, sizeof(int));
            benchmark_seed_ready_ = true;
            ctx_->free_device(token_chain_device);
            return std::chrono::duration<double, std::milli>(t1 - t0).count();
        }

        int* current_token_device = static_cast<int*>(ctx_->alloc_device(sizeof(int)));
        int* next_token_device = static_cast<int*>(ctx_->alloc_device(sizeof(int)));
        ctx_->memcpy_h2d(current_token_device, &benchmark_seed_token_, sizeof(int));

        std::vector<int> generated_token_ids;
        generated_token_ids.reserve(static_cast<size_t>(num_tokens));
        ops::TokenFrequencyTracker token_frequencies;

        for (int i = 0; i < num_tokens; i++) {
            Tensor& logits = backend_->forward(*ctx_, current_token_device, 1);
            if (!bench_gen_cfg.do_sample) {
                ops::argmax(*ctx_, logits, config_.vocab_size, next_token_device);
            } else {
                int sampled = ops::sample_with_config(*ctx_, logits, config_.vocab_size,
                                                      bench_gen_cfg, token_frequencies);
                generated_token_ids.push_back(sampled);
                token_frequencies.record(sampled);
                ctx_->memcpy_h2d(next_token_device, &sampled, sizeof(int));
            }
            std::swap(current_token_device, next_token_device);
        }
        ctx_->synchronize();
        auto t1 = std::chrono::high_resolution_clock::now();

        // Keep seed token deterministic for any subsequent decode benchmark calls.
        ctx_->memcpy_d2h(&benchmark_seed_token_, current_token_device, sizeof(int));
        benchmark_seed_ready_ = true;

        ctx_->free_device(current_token_device);
        ctx_->free_device(next_token_device);
        return std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
