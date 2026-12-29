#include "../TestCommon.hpp"
#include "core/Context.hpp"
#include "models/speculative/DFlash2Runtime.hpp"
#include "models/qwen35/Qwen35HybridBackend.hpp"
#include "ops/GreedyOps.hpp"
#include "utils/ModelSpec.hpp"
#include "utils/SafeTensors.hpp"
#include "utils/Tokenizer.hpp"
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

namespace {

int32_t greedy_top1_single(Context& ctx, const Tensor& logits, int vocab,
                           Tensor& partials, ops::GreedyResult* host_res) {
    auto ev = ops::greedy_bf16(ctx, logits.data_as<bf16>(), vocab,
                               partials.data_as<ops::GreedyResult>(), host_res, 1);
    ev.wait_and_throw();
    return host_res[0].index;
}

std::vector<int32_t> run_normal_greedy(Context& ctx,
                                       Qwen35HybridBackend& backend,
                                       Qwen35HybridBackend::Session& session,
                                       const Tokenizer& tok,
                                       const std::vector<int32_t>& prompt,
                                       int max_new_tokens,
                                       double& prefill_ms,
                                       double& decode_ms) {
    backend.Reset(session);
    const int vocab = backend.vocab_size();
    Tensor partials = Tensor::allocate(ctx, {4 * ops::GreedyGroups * static_cast<int64_t>(sizeof(ops::GreedyResult))}, aila::DType::u8);
    auto* host_res = static_cast<ops::GreedyResult*>(ctx.alloc_host(4 * sizeof(ops::GreedyResult)));

    Tensor ids_dev = Tensor::allocate(ctx, {static_cast<int64_t>(std::max<size_t>(prompt.size(), 1))}, aila::DType::s32);
    ctx.memcpy_h2d(ids_dev.data(), prompt.data(), prompt.size() * sizeof(int32_t));

    const auto tp0 = Clock::now();
    Tensor& prefill_logits = backend.Forward(ctx, session, ids_dev.data_as<int>(),
                                             static_cast<int>(prompt.size()), prompt.data());
    int32_t cur = greedy_top1_single(ctx, prefill_logits, vocab, partials, host_res);
    const auto tp1 = Clock::now();
    prefill_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();

    std::vector<int32_t> generated;
    generated.reserve(static_cast<size_t>(max_new_tokens));
    generated.push_back(cur);

    const auto td0 = Clock::now();
    while (static_cast<int>(generated.size()) < max_new_tokens && !tok.is_eos(cur)) {
        ctx.memcpy_h2d(ids_dev.data(), &cur, sizeof(int32_t));
        Tensor& logits = backend.Forward(ctx, session, ids_dev.data_as<int>(), 1, &cur);
        cur = greedy_top1_single(ctx, logits, vocab, partials, host_res);
        generated.push_back(cur);
    }
    const auto td1 = Clock::now();
    decode_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();

    ctx.free_host(host_res);
    return generated;
}

std::vector<int32_t> run_dflash2_greedy(Context& ctx,
                                        Qwen35HybridBackend& backend,
                                        Qwen35HybridBackend::Session& session,
                                        aila::DFlash2Runtime& rt,
                                        aila::DFlash2DraftModel::State& state,
                                        const Tokenizer& tok,
                                        const std::vector<int32_t>& prompt,
                                        int max_new_tokens,
                                        double& prefill_ms,
                                        double& decode_ms) {
    backend.Reset(session);
    rt.Stats().Reset(rt.Config().num_proposals());

    const auto tp0 = Clock::now();
    int32_t anchor = rt.PrefillQwen35(ctx, backend, session, state, prompt);
    const auto tp1 = Clock::now();
    prefill_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();

    std::vector<int32_t> generated;
    generated.reserve(static_cast<size_t>(max_new_tokens));
    generated.push_back(anchor);

    const auto td0 = Clock::now();
    auto is_eos_fn = [&](int32_t id) { return tok.is_eos(id); };
    while (static_cast<int>(generated.size()) < max_new_tokens && !tok.is_eos(anchor)) {
        const int rem = max_new_tokens - static_cast<int>(generated.size());
        auto step = rt.StepGreedyQwen35(ctx, backend, session, state, anchor, rem, is_eos_fn);
        for (int32_t t : step.emitted_tokens) {
            generated.push_back(t);
        }
        anchor = step.next_anchor;
        if (step.stopped_eos || step.stopped_budget) break;
    }
    const auto td1 = Clock::now();
    decode_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
    return generated;
}

} // namespace

int main(int argc, char** argv) {
    aila::DFlash2QuantMode quant_mode = aila::DFlash2QuantMode::BF16;
    bool bf16_scales = false;
    bool host_codebooks = false;
    std::string cli_target_dir;
    std::string cli_draft_dir;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--quant" && i + 1 < argc) quant_mode = aila::ParseDFlash2QuantMode(argv[++i]);
        else if (a == "--bf16-scales") bf16_scales = true;
        else if (a == "--host-codebooks") host_codebooks = true;
        else if ((a == "--target-model" || a == "--model") && i + 1 < argc) cli_target_dir = argv[++i];
        else if (a == "--draft-model" && i + 1 < argc) cli_draft_dir = argv[++i];
    }
    const std::string target_dir = aila::test::resolve_fixture_path(
        cli_target_dir, {"AILA_DFLASH2_Q35_TARGET_DIR", "AILA_QWEN35_MODEL_DIR"});
    const std::string draft_dir = aila::test::resolve_fixture_path(
        cli_draft_dir, {"AILA_DFLASH2_Q35_MODEL_DIR", "AILA_DFLASH2_Q35_DRAFT_DIR"});

    if (target_dir.empty() || draft_dir.empty() || !fs::exists(target_dir) || !fs::exists(draft_dir)) {
        std::cout << "[SKIP] Qwen3.5-4B target or DFlash2 draft not found "
                     "(set AILA_QWEN35_MODEL_DIR and AILA_DFLASH2_Q35_MODEL_DIR, "
                     "or pass --target-model <dir> --draft-model <dir>).\n";
        return aila::test::kSkipReturnCode;
    }

    Context ctx;
    ModelSpec spec;
    std::string err;
    if (!aila::modelspec::load_from_dir(target_dir, spec, &err)) {
        std::cerr << "Failed to load ModelSpec: " << err << "\n";
        return 1;
    }
    Tokenizer tok;
    if (!tok.load(target_dir)) {
        std::cerr << "Failed to load Tokenizer\n";
        return 1;
    }

    std::cout << "Loading Qwen3.5-4B NF4 target...\n";
    ModelWeights weights = LoadModelWeightsLazy(target_dir, &ctx, /*include_visual=*/false);
    Qwen35HybridBackend backend;
    if (!backend.load(ctx, weights, spec, /*max_seq_len=*/2048, &err)) {
        std::cerr << "Failed to load Qwen35HybridBackend: " << err << "\n";
        return 1;
    }
    const size_t target_vram = ctx.current_allocated_bytes();
    std::cout << "Target loaded. VRAM=" << std::fixed << std::setprecision(1)
              << (static_cast<double>(target_vram) / (1024.0 * 1024.0)) << " MB\n";

    std::cout << "Loading Qwen3.5-4B-DFlash2 drafter...\n";
    aila::DFlash2Runtime rt;
    aila::DFlash2LoadOptions opts;
    opts.codebooks_on_host = host_codebooks;
    opts.quant_mode = quant_mode;
    opts.nf4_bf16_scales = bf16_scales;
    if (!rt.InitQwen35(ctx, backend, draft_dir, opts, &err)) {
        std::cerr << "Failed to init DFlash2Runtime: " << err << "\n";
        return 1;
    }
    auto session = backend.CreateSession(ctx, 4);
    auto dflash_state = rt.CreateState(ctx, 2048);
    const size_t total_vram = ctx.current_allocated_bytes();
    std::cout << "DFlash2 loaded. Total VRAM=" << (static_cast<double>(total_vram) / (1024.0 * 1024.0))
              << " MB (delta=+" << (static_cast<double>(total_vram - target_vram) / (1024.0 * 1024.0))
              << " MB)\n";

    // Test prompts (chat-formatted for Qwen3.5)
    std::vector<std::pair<std::string, std::string>> prompts = {
        {"Code", "<|im_start|>user\nWrite a concise Python function to compute the nth Fibonacci number using dynamic programming, with docstring and example.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n"},
        {"Math", "<|im_start|>user\nSolve step by step: A train travels at 72 km/h for 2.5 hours, then slows to 54 km/h for 1.5 hours. What is the total distance and average speed?<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n"},
        {"QA",   "<|im_start|>user\nExplain how speculative decoding works in large language models in 4 bullet points.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n"},
    };

    const int max_new_tokens = 128;
    int total_exact_prompts = 0;

    // Warmup 1 short run
    {
        auto warm_ids = tok.encode(prompts[0].second);
        double pm = 0, dm = 0;
        (void)run_normal_greedy(ctx, backend, *session, tok, warm_ids, 16, pm, dm);
        (void)run_dflash2_greedy(ctx, backend, *session, rt, *dflash_state, tok, warm_ids, 16, pm, dm);
    }

    for (const auto& [name, text] : prompts) {
        auto prompt_ids = tok.encode(text);
        std::cout << "\n================ Prompt: " << name << " (len=" << prompt_ids.size() << ") ================\n";

        double norm_pf = 0, norm_dc = 0;
        auto norm_toks = run_normal_greedy(ctx, backend, *session, tok, prompt_ids, max_new_tokens, norm_pf, norm_dc);
        const int norm_dec_n = std::max(1, static_cast<int>(norm_toks.size()) - 1);
        const double norm_tps = 1000.0 * norm_dec_n / std::max(norm_dc, 1e-3);

        double df_pf = 0, df_dc = 0;
        auto df_toks = run_dflash2_greedy(ctx, backend, *session, rt, *dflash_state, tok, prompt_ids, max_new_tokens, df_pf, df_dc);
        const int df_dec_n = std::max(1, static_cast<int>(df_toks.size()) - 1);
        const double df_tps = 1000.0 * df_dec_n / std::max(df_dc, 1e-3);

        int first_diff = -1;
        const size_t min_len = std::min(norm_toks.size(), df_toks.size());
        for (size_t i = 0; i < min_len; ++i) {
            if (norm_toks[i] != df_toks[i]) {
                first_diff = static_cast<int>(i);
                break;
            }
        }
        const bool exact = (norm_toks == df_toks);
        if (exact) ++total_exact_prompts;

        std::cout << "  Normal : tokens=" << norm_toks.size() << " prefill=" << norm_pf << "ms decode=" << norm_dc
                  << "ms (" << norm_tps << " tok/s)\n";
        std::cout << "  DFlash2: tokens=" << df_toks.size() << " prefill=" << df_pf << "ms decode=" << df_dc
                  << "ms (" << df_tps << " tok/s, speedup=" << (df_tps / norm_tps) << "x)\n";
        std::cout << "  " << rt.Stats().FormatSummary() << "\n";
        std::cout << "  Token-for-token exact match: " << (exact ? "YES" : "NO");
        if (!exact) {
            std::cout << " (first_diff=" << first_diff
                      << " norm=" << (first_diff >= 0 ? norm_toks[first_diff] : -1)
                      << " df=" << (first_diff >= 0 ? df_toks[first_diff] : -1) << ")";
        }
        std::cout << "\n";
        std::cout << "  Output preview: " << tok.decode(df_toks).substr(0, 180) << "...\n";
    }

    // Explicit Rollback + Normal Continuation & Budget Truncation checks
    std::cout << "\n=== Edge Case 1: Budget Truncation (max_new_tokens=5 < block_size=16) ===\n";
    {
        auto p_ids = tok.encode(prompts[0].second);
        double pm = 0, dm = 0;
        auto norm5 = run_normal_greedy(ctx, backend, *session, tok, p_ids, 5, pm, dm);
        auto df5 = run_dflash2_greedy(ctx, backend, *session, rt, *dflash_state, tok, p_ids, 5, pm, dm);
        std::cout << "  norm5.size=" << norm5.size() << " df5.size=" << df5.size()
                  << " session_len=" << session->CurrentLength()
                  << " expected_session_len=" << (p_ids.size() + 4) << "\n";
        if (df5.size() != 5 || session->CurrentLength() != static_cast<int>(p_ids.size()) + 4) {
            std::cerr << "[FAIL] Budget truncation mismatch!\n";
            return 1;
        }
        std::cout << "[PASS] Budget truncation exact (5 tokens, session len exact)\n";

        // Now continue 16 normal single-token steps directly from the rolled-back session!
        std::cout << "\n=== Edge Case 2: Rollback + Continuation Equivalence (16 normal B1 steps) ===\n";
        const int vocab = backend.vocab_size();
        Tensor partials = Tensor::allocate(ctx, {4 * ops::GreedyGroups * static_cast<int64_t>(sizeof(ops::GreedyResult))}, aila::DType::u8);
        auto* host_res = static_cast<ops::GreedyResult*>(ctx.alloc_host(4 * sizeof(ops::GreedyResult)));
        Tensor id_dev = Tensor::allocate(ctx, {1}, aila::DType::s32);

        std::vector<int32_t> cont_after_df;
        int32_t cur = df5.back();
        for (int s = 0; s < 16 && !tok.is_eos(cur); ++s) {
            ctx.memcpy_h2d(id_dev.data(), &cur, sizeof(int32_t));
            Tensor& l = backend.Forward(ctx, *session, id_dev.data_as<int>(), 1, &cur);
            cur = greedy_top1_single(ctx, l, vocab, partials, host_res);
            cont_after_df.push_back(cur);
        }

        // Compare against normal decode from scratch on (p_ids + df5[:-1]), then continuing from df5.back()
        std::vector<int32_t> ref_full = run_normal_greedy(ctx, backend, *session, tok, p_ids, 21, pm, dm);
        std::vector<int32_t> ref_tail(ref_full.begin() + 5, ref_full.end());
        int match_tail = 0;
        for (size_t i = 0; i < std::min(cont_after_df.size(), ref_tail.size()); ++i) {
            if (cont_after_df[i] == ref_tail[i]) ++match_tail;
            else break;
        }
        std::cout << "  Continuation matched " << match_tail << "/" << cont_after_df.size() << " tokens\n";
        ctx.free_host(host_res);
        if (match_tail != static_cast<int>(cont_after_df.size())) {
            std::cerr << "[FAIL] Post-rollback continuation diverged!\n";
            return 1;
        }
        std::cout << "[PASS] Post-rollback continuation 100% exact!\n";
    }

    std::cout << "\nSummary: exact prompts = " << total_exact_prompts << "/" << prompts.size() << "\n";
    return 0;
}
