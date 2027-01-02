// End-to-end DFlash 2 speculative decoding on the Muse Glimmer 1.5 dense NF4
// target (single GPU, no pipeline parallelism):
//   1. Direct backend path: DFlash 2 greedy decode (PrefillMuse + StepMuse) is
//      token-for-token identical to a non-speculative greedy reference that
//      uses the same target verify forward shape, and against ordinary
//      single-row greedy decode it matches strictly up to the first within-
//      rounding tie (the tiny random fixture has near-tie margins below the
//      bf16 multi-row vs single-row logit noise; a decisive-margin tie is
//      rejected).
//   2. Acceptance statistics invariants.
//   3. Rollback path: forced rejection of every proposal after verification
//      (KV rewind + draft prefix truncation) leaves tokens, session length and
//      post-rollback single-token continuation identical to the normal run.
//   4. Shared-model / server path (LoadedModel::LoadMuseGlimmerNf4 +
//      AILA_DFLASH2_MODEL + RequestState decode window) matches the direct
//      DFlash 2 decode bit for bit.
//   5. DFlash 2 + Muse pipeline parallelism is explicitly rejected at load.
//
// Fixtures (skip with exit 77 when absent):
//   target: _research/mg15_fixture/bnb_nf4 (8 layers, hidden 128,
//           vocab 256, sliding window 8; env AILA_MUSEGLIMMER_TEST_MODEL)
//   draft:  _research/mg15_dflash/tiny_muse (3 layers, hidden 128,
//           vocab 256, block 8, capture layers [1,2]; env
//           AILA_MUSEGLIMMER_DFLASH2_DRAFT)

#include "core/Context.hpp"
#include "inference/Model.hpp"
#include "inference/Request.hpp"
#include "models/speculative/DFlash2Runtime.hpp"
#include "models/muse_glimmer/MuseGlimmerBnb4Backend.hpp"
#include "utils/ModelSpec.hpp"
#include "utils/SafeTensors.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using bf16 = sycl::ext::oneapi::bfloat16;

namespace {

int g_failures = 0;

void check(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "[FAIL] " << msg << "\n";
        ++g_failures;
    } else {
        std::cout << "[PASS] " << msg << "\n";
    }
}

std::string get_env(const char* name) {
    const char* v = std::getenv(name);
    return v ? std::string(v) : std::string();
}

std::string resolve_fixture_dir(const char* env_name, const char* rel_subpath) {
    const std::string env = get_env(env_name);
    if (!env.empty()) return env;
    std::error_code ec;
    const fs::path cwd = fs::current_path(ec);
    if (ec) return {};
    for (const char* prefix : {"_research", "../_research", "../../_research",
                               "../../../_research", "../../../../_research"}) {
        const fs::path cand = cwd / prefix / rel_subpath;
        if (fs::exists(cand / "config.json", ec) && !ec) {
            return cand.string();
        }
        ec.clear();
    }
    return {};
}

void set_env(const char* name, const std::string& value) {
#ifdef _WIN32
    _putenv_s(name, value.c_str());
#else
    setenv(name, value.c_str(), 1);
#endif
}

std::vector<float> host_logits(Context& ctx, const Tensor& logits, int rows, int vocab) {
    std::vector<bf16> raw(static_cast<size_t>(rows) * static_cast<size_t>(vocab));
    ctx.memcpy_d2h(raw.data(), logits.data(), raw.size() * sizeof(bf16));
    std::vector<float> out(raw.size());
    for (size_t i = 0; i < raw.size(); ++i) out[i] = static_cast<float>(raw[i]);
    return out;
}

// Strict argmax (lowest index on ties), matching ops::greedy_bf16.
int argmax_row(const std::vector<float>& logits, int row, int vocab) {
    const float* p = logits.data() + static_cast<size_t>(row) * static_cast<size_t>(vocab);
    int best = 0;
    for (int i = 1; i < vocab; ++i) {
        if (p[i] > p[best]) best = i;
    }
    return best;
}

float top1_top2_gap(const std::vector<float>& row) {
    float best = -1e30f, second = -1e30f;
    for (float v : row) {
        if (v > best) { second = best; best = v; }
        else if (v > second) { second = v; }
    }
    return best - second;
}

using Tokens = std::vector<int32_t>;

// Ordinary greedy decode via the target backend Forward: prompt prefill, then
// one token per step.
Tokens greedy_baseline(Context& ctx, MuseGlimmerBnb4Backend& backend,
                       MuseGlimmerBnb4Backend::Session& session,
                       const Tokens& prompt, int count, std::vector<float>* out_gaps = nullptr) {
    backend.Reset(session);
    const int V = backend.vocab_size();
    Tensor ids = Tensor::allocate(ctx, {static_cast<int64_t>(std::max<size_t>(prompt.size(), 1))},
                                  aila::DType::s32);
    ctx.memcpy_h2d(ids.data(), prompt.data(), prompt.size() * sizeof(int32_t));
    Tokens out;
    Tensor& logits = backend.Forward(ctx, session, ids.data_as<int>(), static_cast<int>(prompt.size()));
    auto lv = host_logits(ctx, logits, 1, V);
    int32_t cur = argmax_row(lv, 0, V);
    out.push_back(cur);
    if (out_gaps) out_gaps->push_back(top1_top2_gap(lv));
    while (static_cast<int>(out.size()) < count) {
        ctx.memcpy_h2d(ids.data(), &cur, sizeof(int32_t));
        Tensor& step_logits = backend.Forward(ctx, session, ids.data_as<int>(), 1);
        auto sv = host_logits(ctx, step_logits, 1, V);
        cur = argmax_row(sv, 0, V);
        out.push_back(cur);
        if (out_gaps) out_gaps->push_back(top1_top2_gap(sv));
    }
    return out;
}

Tokens greedy_dflash(Context& ctx, MuseGlimmerBnb4Backend& backend,
                     MuseGlimmerBnb4Backend::Session& session,
                     aila::DFlash2Runtime& rt,
                     aila::DFlash2DraftModel::State& state,
                     const Tokens& prompt, int count) {
    backend.Reset(session);
    state.Reset();
    rt.Stats().Reset(rt.Config().num_proposals());
    Tokens out;
    int32_t anchor = rt.PrefillMuse(ctx, backend, session, state, prompt);
    out.push_back(anchor);
    while (static_cast<int>(out.size()) < count) {
        const int rem = count - static_cast<int>(out.size());
        auto step = rt.StepGreedyMuse(ctx, backend, session, state, anchor, rem,
                                      [](int32_t) { return false; });
        for (int32_t t : step.emitted_tokens) out.push_back(t);
        anchor = step.next_anchor;
        if (step.stopped_budget || step.emitted_tokens.empty()) break;
    }
    return out;
}

// Non-speculative greedy reference with the same target forward numerics as
// the DFlash 2 verify step: prefill the prompt in chunks and then, per step,
// run the multi-row `ForwardLegacyLogits` (row 0 is the next target token),
// take row 0's argmax, and rewind the KV back to start_pos + 1.
Tokens greedy_verify_numerics(Context& ctx, MuseGlimmerBnb4Backend& backend,
                              MuseGlimmerBnb4Backend::Session& session,
                              const Tokens& prompt, int count, int chunk, int block) {
    backend.Reset(session);
    const int V = backend.vocab_size();
    Tensor ids = Tensor::allocate(ctx, {static_cast<int64_t>(std::max<size_t>(prompt.size(), block))},
                                  aila::DType::s32);
    ctx.memcpy_h2d(ids.data(), prompt.data(), prompt.size() * sizeof(int32_t));
    Tensor& logits = backend.Forward(ctx, session, ids.data_as<int>(), static_cast<int>(prompt.size()));
    auto lv = host_logits(ctx, logits, 1, V);
    int32_t anchor = argmax_row(lv, 0, V);
    (void)chunk;
    Tokens out;
    out.push_back(anchor);
    Tokens verify_ids(static_cast<size_t>(block), 5);
    while (static_cast<int>(out.size()) < count) {
        const int start_pos = session.CurrentLength();
        verify_ids[0] = anchor;
        ctx.memcpy_h2d(ids.data(), verify_ids.data(),
                       static_cast<size_t>(block) * sizeof(int32_t));
        Tensor& vr = backend.ForwardLegacyLogits(ctx, session, ids.data_as<int>(), block);
        auto vv = host_logits(ctx, vr, block, V);
        const int32_t tok = argmax_row(vv, 0, V);
        out.push_back(tok);
        const int restored = backend.Truncate(session, start_pos + 1);
        if (restored != start_pos + 1) {
            throw std::runtime_error("verify reference truncate failed");
        }
        anchor = tok;
    }
    return out;
}

std::string join(const Tokens& v, size_t limit = 64) {
    std::string s;
    for (size_t i = 0; i < v.size() && i < limit; ++i) {
        if (i) s += " ";
        s += std::to_string(v[i]);
    }
    if (v.size() > limit) s += " ...";
    return s;
}

} // namespace

namespace aila::inference {
namespace {

Tokens run_request_greedy(const std::shared_ptr<SessionState>& session,
                          const std::vector<int32_t>& prompt,
                          int maxNewTokens, int chunkSize) {
    session->Reset();
    RequestOptions options;
    options.prefillChunkSize = chunkSize;
    options.generation.max_new_tokens = maxNewTokens;
    options.generation.do_sample = false;
    options.generation.use_fixed_seed = true;
    options.generation.sampling_seed = 113;
    auto request = RequestState::Create(session, prompt, options);
    std::vector<int32_t> generated;
    for (int i = 0; i < 4096 && !IsTerminal(request->Snapshot().status); ++i) {
        const auto step = request->Step();
        if (step.tokenId) generated.push_back(*step.tokenId);
    }
    const auto snapshot = request->Snapshot();
    if (snapshot.status != RequestStatus::Completed) {
        throw std::runtime_error("Request did not complete: " + snapshot.error);
    }
    if (static_cast<int>(generated.size()) != maxNewTokens) {
        throw std::runtime_error("Request emitted " + std::to_string(generated.size()) +
                                 " tokens, expected " + std::to_string(maxNewTokens));
    }
    return generated;
}

} // namespace
} // namespace aila::inference

int main(int argc, char** argv) {
    (void)argc;
    (void)argv;
    using namespace aila::inference;
    const std::string targetDir = resolve_fixture_dir(
        "AILA_MUSEGLIMMER_TEST_MODEL", "mg15_fixture/bnb_nf4");
    const std::string draftDir = resolve_fixture_dir(
        "AILA_MUSEGLIMMER_DFLASH2_DRAFT", "mg15_dflash/tiny_muse");
    std::error_code ec;
    if (targetDir.empty() || draftDir.empty() ||
        !fs::exists(targetDir, ec) || !fs::exists(draftDir, ec)) {
        std::cout << "[SKIP] Missing Muse target (" << targetDir << ") or tiny draft (" << draftDir << ")\n";
        return 77;
    }
    set_env("AILA_DFLASH2_MODEL", "");
    set_env("AILA_MUSEGLIMMER_DFLASH2_PREFILL_CHUNK", "");
    set_env("AILA_PP_DEVICES", "");

    // Deterministic 20-token prompt (all ids < 256, longer than 2*window=16 so
    // the sliding ring wraps during prefill and verify).
    const Tokens prompt = {1, 7, 13, 21, 34, 55, 89, 144, 233, 5,
                           17, 29, 41, 53, 65, 77, 90, 111, 132, 15};
    constexpr int kGen = 24;
    constexpr int kExtra = 8;
    constexpr double kTieGap = 0.02; // bf16 multi-row vs single-row logit noise floor
    Tokens direct_df8;

    // ---------------------------------------------------------------- part 1-3
    {
        Context ctx;
        ModelSpec spec;
        std::string err;
        if (!aila::modelspec::load_from_dir(targetDir, spec, &err)) {
            std::cerr << "Failed to load ModelSpec: " << err << "\n";
            return 1;
        }
        ModelWeights weights = LoadModelWeightsLazy(targetDir, &ctx, /*include_visual=*/false);
        MuseGlimmerBnb4Backend backend;
        if (!backend.load(ctx, weights, spec, /*max_seq_len=*/256, &err)) {
            std::cerr << "Failed to load MuseGlimmerBnb4Backend: " << err << "\n";
            return 1;
        }
        aila::DFlash2Runtime rt;
        aila::DFlash2LoadOptions opts;
        opts.quant_mode = aila::DFlash2QuantMode::BF16;
        opts.codebooks_on_host = true;
        if (!rt.InitMuse(ctx, backend, draftDir, opts, &err)) {
            std::cerr << "Failed to InitMuse: " << err << "\n";
            return 1;
        }
        const auto& cfg = rt.Config();
        check(cfg.capture_layer_indices.size() == 2 &&
                  cfg.capture_layer_indices[0] == 1 &&
                  cfg.capture_layer_indices[1] == 2,
              "tiny Muse draft capture layers are the 1-based [1,2] tap entries");

        auto baseline_session = backend.CreateSession(ctx);
        std::vector<float> gaps;
        const Tokens baseline = greedy_baseline(ctx, backend, *baseline_session, prompt,
                                                kGen + kExtra, &gaps);
        std::cout << "[INFO] ordinary greedy baseline: " << join(baseline) << "\n";

        // DFlash 2 greedy (single-shot prompt chunk).
        auto df_session = backend.CreateSession(ctx);
        auto df_state = rt.CreateState(ctx, backend.max_seq_len());
        const Tokens df = greedy_dflash(ctx, backend, *df_session, rt, *df_state, prompt, kGen);
        std::cout << "[INFO] dflash greedy:              " << join(df) << "\n";

        // Ordinary greedy parity: exact until the first within-rounding tie.
        size_t firstDiff = 0;
        while (firstDiff < df.size() && df[firstDiff] == baseline[firstDiff]) ++firstDiff;
        const bool tieAtDiff = firstDiff < df.size() && gaps[firstDiff] <= kTieGap;
        std::cout << "[INFO] vs ordinary greedy: matched " << firstDiff << "/" << df.size();
        if (firstDiff < df.size()) {
            std::cout << ", first diff at " << firstDiff << " (base=" << baseline[firstDiff]
                      << " df=" << df[firstDiff] << ", baseline margin=" << gaps[firstDiff] << ")";
        }
        std::cout << "\n";
        check(firstDiff == df.size() || tieAtDiff,
              "DFlash 2 greedy matches ordinary greedy on every decisive-margin token "
              "(divergence only at a within-bf16-noise near tie)");

        // Algorithmic losslessness: same target forward shapes.
        auto ref_session = backend.CreateSession(ctx);
        const Tokens ref = greedy_verify_numerics(ctx, backend, *ref_session, prompt, kGen, 20, 8);
        std::cout << "[INFO] verify-numerics reference:  " << join(ref) << "\n";
        check(df == ref,
              "DFlash 2 greedy is token-for-token identical to the non-speculative verify-forward greedy");

        const auto& st = rt.Stats();
        std::cout << "[INFO] " << st.FormatSummary() << "\n";
        check(st.verify_steps > 0, "DFlash 2 ran at least one verify step");
        check(st.total_emitted + 1 == static_cast<uint64_t>(kGen),
              "emitted tokens plus the prefill anchor equal the generated count");
        check(st.total_accepted_draft + st.verify_steps == st.total_emitted,
              "each verify step accepts exactly commit_len - 1 proposals");
        bool pos_ok = true;
        for (size_t i = 0; i < st.pos_accepts.size(); ++i) {
            if (st.pos_accepts[i] > st.verify_steps) pos_ok = false;
            if (i > 0 && st.pos_accepts[i] > st.pos_accepts[i - 1]) pos_ok = false;
        }
        check(pos_ok, "per-position acceptance counters are nested and bounded");
        check(df_session->CurrentLength() == static_cast<int>(prompt.size()) + kGen - 1,
              "DFlash 2 session context length matches the non-speculative decode");
        std::cout << "[INFO] acceptance: accepted=" << st.total_accepted_draft << "/"
                  << st.total_emitted << " EAL=" << st.Eal() << "\n";

        // Single-token continuation after the speculative run.
        Tensor one = Tensor::allocate(ctx, {1}, aila::DType::s32);
        const int V = backend.vocab_size();
        auto continue_single = [&](MuseGlimmerBnb4Backend::Session& sess, int32_t next,
                                   int steps) -> Tokens {
            Tokens cont;
            for (int s = 0; s < steps; ++s) {
                ctx.memcpy_h2d(one.data(), &next, sizeof(int32_t));
                Tensor& lg = backend.Forward(ctx, sess, one.data_as<int>(), 1);
                auto lv = host_logits(ctx, lg, 1, V);
                next = argmax_row(lv, 0, V);
                cont.push_back(next);
            }
            return cont;
        };
        const Tokens cont_df = continue_single(*df_session, df.back(), kExtra);

        // Rollback: force-reject every proposal after verify.
        auto rb_session = backend.CreateSession(ctx);
        auto rb_state = rt.CreateState(ctx, backend.max_seq_len());
        rt.SetForceRejectAllForTest(true);
        const Tokens rb = greedy_dflash(ctx, backend, *rb_session, rt, *rb_state, prompt, kGen);
        rt.SetForceRejectAllForTest(false);
        std::cout << "[INFO] forced-reject rollback:     " << join(rb) << "\n";
        check(rb == df, "forced-reject rollback run emits the same tokens as the normal run");
        check(rt.Stats().total_accepted_draft == 0 && rt.Stats().verify_steps > 0,
              "forced-reject run recorded zero accepted proposals (rollback exercised every step)");
        check(rb_session->CurrentLength() == static_cast<int>(prompt.size()) + kGen - 1,
              "rollback left the session KV at the committed prefix length");
        const Tokens cont_rb = continue_single(*rb_session, rb.back(), kExtra);
        check(cont_df == cont_rb,
              "post-rollback single-token continuation matches the normal run exactly");

        // Explicit rejection when InitMuse is handed a non-head pipeline stage.
        {
            MuseGlimmerBnb4Backend pp_backend;
            aila::DFlash2Runtime pp_rt;
            std::string pp_err;
            pp_backend.SetPipelineStageSpec(aila::pipeline::PipelineStageSpec{1, 2, 0, 4, 8, 1});
            const bool pp_ok = pp_rt.InitMuse(ctx, pp_backend, draftDir, opts, &pp_err);
            check(!pp_ok && pp_err.find("pipeline head stage") != std::string::npos,
                  "InitMuse rejects a non-head pipeline follower stage: " + pp_err);
        }

        // Reference for the server path: same prefill chunking (8,8,4).
        set_env("AILA_MUSEGLIMMER_DFLASH2_PREFILL_CHUNK", "8");
        auto df8_session = backend.CreateSession(ctx);
        auto df8_state = rt.CreateState(ctx, backend.max_seq_len());
        direct_df8 = greedy_dflash(ctx, backend, *df8_session, rt, *df8_state, prompt, kGen);
        set_env("AILA_MUSEGLIMMER_DFLASH2_PREFILL_CHUNK", "");
        std::cout << "[INFO] direct dflash (chunk 8):    " << join(direct_df8) << "\n";
    }

    // ---------------------------------------------------------------- part 4-5
    {
        auto runtime = DeviceRuntime::Create();
        ModelOptions options;
        options.maxSequenceLength = 1024;
        options.maxSessions = 2;
        set_env("AILA_INIT_WARMUP", "0");

        set_env("AILA_DFLASH2_MODEL", "");
        auto baseModel = LoadedModel::LoadMuseGlimmerNf4(runtime, targetDir, options);
        auto baseSession = baseModel->CreateSession();
        const Tokens baseTokens = run_request_greedy(baseSession, prompt, kGen, /*chunkSize=*/8);
        std::cout << "[INFO] server baseline:            " << join(baseTokens) << "\n";

        set_env("AILA_DFLASH2_MODEL", draftDir);
        set_env("AILA_DFLASH2_QUANT", "bf16");
        set_env("AILA_DFLASH2_GPU_CODEBOOKS", "0");
        auto dfModel = LoadedModel::LoadMuseGlimmerNf4(runtime, targetDir, options);
        auto dfSession = dfModel->CreateSession();
        const Tokens dfTokens = run_request_greedy(dfSession, prompt, kGen, /*chunkSize=*/8);
        std::cout << "[INFO] server dflash2:             " << join(dfTokens) << "\n";
        check(!direct_df8.empty() && dfTokens == direct_df8,
              "server/shared-model decode-window path matches the direct DFlash 2 decode exactly");
        check(dfSession->ContextLength() == static_cast<int>(prompt.size()) + kGen,
              "server DFlash 2 request committed the full prompt+generation context");

        // DFlash 2 + Muse PP=2 (virtual 0,0) loads cleanly and matches single-device DFlash 2.
        set_env("AILA_PP_DEVICES", "0,0");
        set_env("AILA_ALLOW_VIRTUAL_PP", "1");
        set_env("AILA_PP_SPLIT", "4,4");
        auto ppDfModel = LoadedModel::LoadMuseGlimmerNf4(runtime, targetDir, options);
        auto ppDfSession = ppDfModel->CreateSession();
        const Tokens ppDfTokens = run_request_greedy(ppDfSession, prompt, kGen, /*chunkSize=*/8);
        std::cout << "[INFO] server PP=2 dflash2:        " << join(ppDfTokens) << "\n";
        check(!direct_df8.empty() && ppDfTokens == direct_df8,
              "DFlash 2 + Muse PP=2 (virtual 0,0) matches single-device DFlash 2 exactly");
        check(ppDfSession->ContextLength() == static_cast<int>(prompt.size()) + kGen,
              "DFlash 2 + Muse PP=2 committed the full prompt+generation context");
        set_env("AILA_PP_DEVICES", "");
        set_env("AILA_ALLOW_VIRTUAL_PP", "");
        set_env("AILA_PP_SPLIT", "");
        set_env("AILA_DFLASH2_MODEL", "");
    }

    std::cout << (g_failures == 0 ? "[OK] Muse DFlash 2 E2E passed\n"
                                  : "[FAILED] " + std::to_string(g_failures) + " check(s) failed\n");
    return g_failures == 0 ? 0 : 1;
}
