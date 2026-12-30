#include "../TestCommon.hpp"
#include "core/Context.hpp"
#include "models/speculative/DFlash2DraftModel.hpp"
#include "ops/speculative/DFlash2Ops.hpp"
#include "simdjson.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <unordered_map>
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

struct RawTensor {
    std::string dtype;
    std::vector<int64_t> shape;
    std::vector<uint8_t> data;
};

std::unordered_map<std::string, RawTensor> read_safetensors_raw(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) throw std::runtime_error("Cannot open " + path);
    uint64_t header_len = 0;
    ifs.read(reinterpret_cast<char*>(&header_len), sizeof(header_len));
    std::string header(header_len, 0);
    ifs.read(header.data(), static_cast<std::streamsize>(header_len));
    const uint64_t data_base = 8 + header_len;

    simdjson::dom::parser parser;
    simdjson::dom::object root;
    if (parser.parse(header).get_object().get(root) != simdjson::SUCCESS) {
        throw std::runtime_error("Failed to parse safetensors header: " + path);
    }
    std::unordered_map<std::string, RawTensor> out;
    for (auto [k, v] : root) {
        std::string key(k);
        if (key == "__metadata__") continue;
        simdjson::dom::object obj;
        if (v.get_object().get(obj) != simdjson::SUCCESS) continue;
        RawTensor rt;
        std::string_view dt;
        obj.at_key("dtype").get_string().get(dt);
        rt.dtype = std::string(dt);
        simdjson::dom::array shape_arr;
        obj.at_key("shape").get_array().get(shape_arr);
        for (auto el : shape_arr) {
            int64_t d = 0;
            el.get_int64().get(d);
            rt.shape.push_back(d);
        }
        simdjson::dom::array offs;
        obj.at_key("data_offsets").get_array().get(offs);
        int64_t s = 0, e = 0;
        auto it = offs.begin();
        (*it).get_int64().get(s); ++it;
        (*it).get_int64().get(e);
        rt.data.resize(static_cast<size_t>(e - s));
        ifs.seekg(static_cast<std::streamoff>(data_base + static_cast<uint64_t>(s)));
        ifs.read(reinterpret_cast<char*>(rt.data.data()), static_cast<std::streamsize>(e - s));
        out.emplace(std::move(key), std::move(rt));
    }
    return out;
}

Tensor upload_raw(Context& ctx, const RawTensor& rt, aila::DType dtype) {
    Tensor t = Tensor::allocate(ctx, rt.shape, dtype);
    ctx.memcpy_h2d(t.data(), rt.data.data(), rt.data.size());
    return t;
}

void test_row_topk(Context& ctx) {
    std::cout << "\n=== Test 1: dflash2_row_topk_bf16 (vocab=248320, tie-break) ===\n";
    const int rows = 7;
    const int vocab = 248320;
    const int k = 16;
    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 3.0f);
    std::vector<bf16> host_logits(static_cast<size_t>(rows) * vocab);
    for (auto& v : host_logits) v = bf16(dist(rng));
    host_logits[12345] = bf16(25.0f);
    host_logits[500] = bf16(25.0f);
    host_logits[200000] = bf16(25.0f);

    Tensor logits_dev = Tensor::allocate(ctx, {rows, vocab}, aila::DType::bf16);
    ctx.memcpy_h2d(logits_dev.data(), host_logits.data(), host_logits.size() * sizeof(bf16));

    const int chunks = ::ops::dflash2_topk_num_chunks(vocab);
    Tensor sc_vals = Tensor::allocate(ctx, {rows * chunks * k}, aila::DType::f32);
    Tensor sc_ids = Tensor::allocate(ctx, {rows * chunks * k}, aila::DType::s32);
    Tensor out_ids = Tensor::allocate(ctx, {rows, k}, aila::DType::s32);
    Tensor out_vals = Tensor::allocate(ctx, {rows, k}, aila::DType::f32);

    ::ops::dflash2_row_topk_bf16(
        ctx, logits_dev.data_as<bf16>(), rows, vocab, k, 1.0f, 0.0f,
        sc_vals.data_as<float>(), sc_ids.data_as<int32_t>(),
        out_ids.data_as<int32_t>(), out_vals.data_as<float>());

    std::vector<int32_t> gpu_ids(rows * k);
    std::vector<float> gpu_vals(rows * k);
    ctx.memcpy_d2h(gpu_ids.data(), out_ids.data(), gpu_ids.size() * sizeof(int32_t));
    ctx.memcpy_d2h(gpu_vals.data(), out_vals.data(), gpu_vals.size() * sizeof(float));

    bool all_match = true;
    for (int r = 0; r < rows; ++r) {
        std::vector<std::pair<float, int32_t>> ref;
        ref.reserve(vocab);
        for (int c = 0; c < vocab; ++c) {
            ref.emplace_back(static_cast<float>(host_logits[static_cast<size_t>(r) * vocab + c]), c);
        }
        std::partial_sort(ref.begin(), ref.begin() + k, ref.end(),
                          [](const auto& a, const auto& b) {
                              if (a.first != b.first) return a.first > b.first;
                              return a.second < b.second;
                          });
        for (int t = 0; t < k; ++t) {
            if (gpu_ids[r * k + t] != ref[t].second || gpu_vals[r * k + t] != ref[t].first) {
                all_match = false;
                break;
            }
        }
    }
    check(all_match, "dflash2_row_topk_bf16 matches CPU reference across all rows & tie-breaks");
    check(gpu_ids[0] == 500 && gpu_ids[1] == 12345 && gpu_ids[2] == 200000,
          "dflash2_row_topk_bf16 tie-breaks strictly by lowest token id");
}

bool test_golden_alignment(Context& ctx,
                           const std::string& label,
                           const std::string& model_dir,
                           const std::string& golden_file,
                           bool codebooks_on_host) {
    std::cout << "\n=== Golden Alignment: " << label
              << (codebooks_on_host ? " [host codebooks]" : " [gpu codebooks]") << " ===\n";
    if (model_dir.empty() || golden_file.empty() || !fs::exists(model_dir) || !fs::exists(golden_file)) {
        std::cout << "[SKIP] Missing model_dir or golden_file: " << model_dir << " / " << golden_file << "\n";
        return false;
    }

    aila::DFlash2DraftModel draft;
    aila::DFlash2LoadOptions opts;
    opts.codebooks_on_host = codebooks_on_host;
    std::string err;
    const bool ok = draft.Load(ctx, model_dir, opts, &err);
    check(ok, label + " strict Load(): " + (ok ? "OK" : err));
    if (!ok) return true;

    const auto& cfg = draft.Config();
    auto raw = read_safetensors_raw(golden_file);

    Tensor target_hidden_concat = upload_raw(ctx, raw.at("target_hidden_concat"), aila::DType::bf16);
    Tensor block_embeds = upload_raw(ctx, raw.at("block_embeds"), aila::DType::bf16);
    Tensor cand_ids = upload_raw(ctx, raw.at("cand_ids"), aila::DType::s32);
    Tensor unary_vals = upload_raw(ctx, raw.at("unary_vals"), aila::DType::f32);
    Tensor expected_hidden = upload_raw(ctx, raw.at("expected_draft_hidden"), aila::DType::bf16);

    int32_t anchor_id = 0;
    std::memcpy(&anchor_id, raw.at("anchor_token_id").data.data(), sizeof(int32_t));
    std::vector<int32_t> exp_toks(static_cast<size_t>(cfg.block_size - 1));
    std::memcpy(exp_toks.data(), raw.at("expected_selected_tokens").data.data(),
                exp_toks.size() * sizeof(int32_t));

    const int P = static_cast<int>(target_hidden_concat.shape()[0]);
    const int B = cfg.block_size;
    const int H = cfg.hidden_size;

    auto state = draft.CreateState(ctx, 2048);
    draft.AppendTargetContext(ctx, *state, target_hidden_concat.data_as<bf16>(), 0, P);
    check(state->prefix_len == P, label + " AppendTargetContext updated prefix_len");

    Tensor& actual_hidden = draft.ForwardBlock(ctx, *state, block_embeds.data_as<bf16>(), P);

    std::vector<bf16> actual_h(static_cast<size_t>(B) * H);
    std::vector<bf16> expect_h(static_cast<size_t>(B) * H);
    ctx.memcpy_d2h(actual_h.data(), actual_hidden.data(), actual_h.size() * sizeof(bf16));
    std::memcpy(expect_h.data(), raw.at("expected_draft_hidden").data.data(), expect_h.size() * sizeof(bf16));

    double max_abs = 0.0;
    double sum_sq_err = 0.0;
    double dot = 0.0, norm_a = 0.0, norm_b = 0.0;
    for (size_t i = 0; i < actual_h.size(); ++i) {
        const double a = static_cast<double>(static_cast<float>(actual_h[i]));
        const double b = static_cast<double>(static_cast<float>(expect_h[i]));
        const double d = std::abs(a - b);
        if (d > max_abs) max_abs = d;
        sum_sq_err += d * d;
        dot += a * b;
        norm_a += a * a;
        norm_b += b * b;
    }
    const double rmse = std::sqrt(sum_sq_err / static_cast<double>(actual_h.size()));
    const double cos_sim = dot / (std::sqrt(norm_a) * std::sqrt(norm_b) + 1e-12);
    std::cout << "  draft_hidden metrics: max_abs=" << max_abs
              << " rmse=" << rmse << " cos_sim=" << cos_sim << "\n";
    check(cos_sim > 0.9995 && rmse < 0.03,
          label + " draft_hidden closely matches PyTorch/InferRef golden output");

    std::vector<int32_t> sel_from_ref;
    draft.SelectTokensFromTopK(
        ctx,
        expected_hidden.data_as<bf16>() + H,
        cand_ids.data_as<int32_t>(),
        unary_vals.data_as<float>(),
        anchor_id,
        sel_from_ref);

    std::vector<int32_t> sel_e2e;
    draft.SelectTokensFromTopK(
        ctx,
        actual_hidden.data_as<bf16>() + H,
        cand_ids.data_as<int32_t>(),
        unary_vals.data_as<float>(),
        anchor_id,
        sel_e2e);

    std::cout << "  expected tokens: ";
    for (auto t : exp_toks) std::cout << t << " ";
    std::cout << "\n  actual (e2e)   : ";
    for (auto t : sel_e2e) std::cout << t << " ";
    std::cout << "\n";

    check(sel_from_ref == exp_toks, label + " CandidateSelector (from ref hidden) exact token match");
    check(sel_e2e == exp_toks, label + " Full Drafter + CandidateSelector E2E exact token match");
    return true;
}

void test_validation_guards() {
    std::cout << "\n=== Test: Target Compatibility Guards ===\n";
    aila::DFlash2Config cfg{};
    cfg.hidden_size = 2048;
    cfg.vocab_size = 248320;
    cfg.capture_layer_indices = {20, 24, 28, 32, 36};

    std::string err;
    check(aila::ValidateDFlash2AgainstTarget(cfg, 2048, 248320, 40, &err),
          "Valid Qwen4-35B-A3B target geometry passes");
    check(!aila::ValidateDFlash2AgainstTarget(cfg, 2560, 248320, 40, &err),
          "Mismatched hidden_size rejected");
    check(!aila::ValidateDFlash2AgainstTarget(cfg, 2048, 248320, 32, &err),
          "Out-of-range capture layer rejected");
}


bool run_quant_ablation(Context& ctx,
                        const std::string& label,
                        const std::string& model_dir,
                        const std::string& golden_file) {
    std::cout << "\n=== NF4 Drafter Offline Golden Ablation: " << label << " ===\n";
    if (model_dir.empty() || golden_file.empty() || !fs::exists(model_dir) || !fs::exists(golden_file)) {
        std::cout << "[SKIP] Missing model_dir or golden_file\n";
        return false;
    }
    auto raw = read_safetensors_raw(golden_file);
    Tensor target_hidden_concat = upload_raw(ctx, raw.at("target_hidden_concat"), aila::DType::bf16);
    Tensor block_embeds = upload_raw(ctx, raw.at("block_embeds"), aila::DType::bf16);
    Tensor cand_ids = upload_raw(ctx, raw.at("cand_ids"), aila::DType::s32);
    Tensor unary_vals = upload_raw(ctx, raw.at("unary_vals"), aila::DType::f32);
    int32_t anchor_id = 0;
    std::memcpy(&anchor_id, raw.at("anchor_token_id").data.data(), sizeof(int32_t));
    const auto& exp_raw = raw.at("expected_selected_tokens");
    const size_t n_toks = exp_raw.data.size() / sizeof(int32_t);
    std::vector<int32_t> exp_toks(n_toks);
    std::memcpy(exp_toks.data(), exp_raw.data.data(), exp_raw.data.size());
    const auto& exp_h_raw = raw.at("expected_draft_hidden");
    std::vector<bf16> expect_h(exp_h_raw.data.size() / sizeof(bf16));
    std::memcpy(expect_h.data(), exp_h_raw.data.data(), exp_h_raw.data.size());

    struct Case {
        const char* tag;
        aila::DFlash2QuantMode mode;
        bool bf16_scales;
    };
    const std::vector<Case> cases = {
        {"Q0-bf16",      aila::DFlash2QuantMode::BF16,          false},
        {"Q1-nf4-f32s",  aila::DFlash2QuantMode::NF4Backbone,   false},
        {"Q1-nf4-bf16s", aila::DFlash2QuantMode::NF4Backbone,   true},
        {"Q2-nf4-f32s",  aila::DFlash2QuantMode::NF4BackboneFc, false},
        {"Q2-nf4-bf16s", aila::DFlash2QuantMode::NF4BackboneFc, true},
        {"Q3-nf4-f32s",  aila::DFlash2QuantMode::NF4AllLinear,  false},
        {"Q3-nf4-bf16s", aila::DFlash2QuantMode::NF4AllLinear,  true},
    };

    std::cout << std::left << std::setw(14) << "Config"
              << std::right << std::setw(9) << "VRAM(MB)"
              << std::setw(10) << "Load(ms)"
              << std::setw(10) << "Fwd(ms)"
              << std::setw(11) << "cos_sim"
              << std::setw(9) << "rmse"
              << std::setw(10) << "max_abs"
              << std::setw(10) << "TokMatch" << "\n";

    for (const auto& c : cases) {
        aila::DFlash2DraftModel draft;
        aila::DFlash2LoadOptions opts;
        opts.codebooks_on_host = true;
        opts.quant_mode = c.mode;
        opts.nf4_bf16_scales = c.bf16_scales;
        std::string err;
        const auto t0 = std::chrono::steady_clock::now();
        if (!draft.Load(ctx, model_dir, opts, &err)) {
            std::cerr << "[FAIL] " << c.tag << " Load failed: " << err << "\n";
            ++g_failures;
            continue;
        }
        ctx.synchronize();
        const double load_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();

        const auto& cfg = draft.Config();
        const int P = static_cast<int>(target_hidden_concat.shape()[0]);
        const int B = cfg.block_size;
        const int H = cfg.hidden_size;
        auto state = draft.CreateState(ctx, 2048);
        draft.AppendTargetContext(ctx, *state, target_hidden_concat.data_as<bf16>(), 0, P);

        Tensor& actual_hidden = draft.ForwardBlock(ctx, *state, block_embeds.data_as<bf16>(), P);
        std::vector<bf16> actual_h(static_cast<size_t>(B) * H);
        ctx.memcpy_d2h(actual_h.data(), actual_hidden.data(), actual_h.size() * sizeof(bf16));

        double max_abs = 0.0, sum_sq = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
        for (size_t i = 0; i < actual_h.size(); ++i) {
            const double a = static_cast<double>(static_cast<float>(actual_h[i]));
            const double b = static_cast<double>(static_cast<float>(expect_h[i]));
            const double d = std::abs(a - b);
            if (d > max_abs) max_abs = d;
            sum_sq += d * d;
            dot += a * b; na += a * a; nb += b * b;
        }
        const double rmse = std::sqrt(sum_sq / static_cast<double>(actual_h.size()));
        const double cos_sim = dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);

        std::vector<int32_t> sel_e2e;
        draft.SelectTokensFromTopK(
            ctx, actual_hidden.data_as<bf16>() + H,
            cand_ids.data_as<int32_t>(), unary_vals.data_as<float>(),
            anchor_id, sel_e2e);
        int tok_match = 0;
        for (size_t i = 0; i < exp_toks.size() && i < sel_e2e.size(); ++i) {
            if (sel_e2e[i] == exp_toks[i]) ++tok_match;
        }

        // Micro-benchmark ForwardBlock latency (5 warmup + 20 timed)
        for (int w = 0; w < 5; ++w) {
            draft.ForwardBlock(ctx, *state, block_embeds.data_as<bf16>(), P);
        }
        ctx.synchronize();
        const auto f0 = std::chrono::steady_clock::now();
        for (int it = 0; it < 20; ++it) {
            draft.ForwardBlock(ctx, *state, block_embeds.data_as<bf16>(), P);
        }
        ctx.synchronize();
        const double fwd_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - f0).count() / 20.0;

        const double vram_mb = static_cast<double>(draft.WeightDeviceBytes()) / (1024.0 * 1024.0);
        std::cout << std::left << std::setw(14) << c.tag
                  << std::right << std::fixed
                  << std::setw(9) << std::setprecision(1) << vram_mb
                  << std::setw(10) << std::setprecision(0) << load_ms
                  << std::setw(10) << std::setprecision(2) << fwd_ms
                  << std::setw(11) << std::setprecision(6) << cos_sim
                  << std::setw(9) << std::setprecision(4) << rmse
                  << std::setw(10) << std::setprecision(4) << max_abs
                  << std::setw(6) << tok_match << "/" << exp_toks.size() << "\n";
        check(cos_sim > 0.70, std::string(c.tag) + " cos_sim sanity (>0.70)");
    }
    return true;
}


void test_selector_sampling_and_margins() {
    std::cout << "=== Test: dflash2_selector_sample_host & post-selector margins ===\n";
    const int slots = 2;
    const int K = 4;
    const int R = 4;
    const int V = 16;
    const int anchor = 1;

    // Simple deterministic codebooks & proj_h so slot 0 gets pairwise bonus on token 5, slot 1 on token 7.
    std::vector<bf16> proj_h(static_cast<size_t>(slots * R), bf16(1.0f));
    std::vector<bf16> pred_cb(static_cast<size_t>(V * R), bf16(0.0f));
    std::vector<bf16> succ_cb(static_cast<size_t>(V * R), bf16(0.0f));
    for (int r = 0; r < R; ++r) {
        pred_cb[anchor * R + r] = bf16(0.5f);
        succ_cb[5 * R + r] = bf16(1.0f);   // dot = 4 * 0.5 = +2.0 for token 5 after anchor 1
        succ_cb[3 * R + r] = bf16(0.0f);
        pred_cb[5 * R + r] = bf16(0.5f);
        succ_cb[7 * R + r] = bf16(1.5f);   // dot = 4 * 0.75 = +3.0 for token 7 after token 5
    }
    // Slot 0 unary: tok 3 has 1.5, tok 5 has 1.0 -> post-selector: tok 5 = 3.0, tok 3 = 1.5 (margin = 1.5!)
    std::vector<int32_t> cand_ids = {
        3, 5, 6, 8,
        4, 7, 9, 10
    };
    std::vector<float> unary_vals = {
        1.5f, 1.0f, 0.2f, -1.0f,
        1.0f, 0.5f, 0.0f, -2.0f
    };

    // 1. Greedy with post-selector margins + banned token check
    std::vector<int32_t> greedy_toks(slots, -1);
    std::vector<float> margins(slots, 0.0f);
    ops::dflash2_selector_greedy_host(
        proj_h.data(), cand_ids.data(), unary_vals.data(),
        pred_cb.data(), succ_cb.data(),
        slots, K, R, V, anchor, greedy_toks.data(), margins.data(), nullptr);
    check(greedy_toks[0] == 5, "greedy post-selector picks token 5 over unary-higher token 3");
    check(greedy_toks[1] == 7, "greedy slot 1 chains from token 5 to pick token 7");
    check(std::fabs(margins[0] - 1.5f) < 1e-3f, "post-selector margin slot 0 == 1.5");

    std::vector<int> banned = {5};
    std::vector<int32_t> banned_toks(slots, -1);
    ops::dflash2_selector_greedy_host(
        proj_h.data(), cand_ids.data(), unary_vals.data(),
        pred_cb.data(), succ_cb.data(),
        slots, K, R, V, anchor, banned_toks.data(), nullptr, &banned);
    check(banned_toks[0] == 3, "greedy selector respects banned token 5");

    // 2. Sampling distribution sum == 1, top_k/top_p truncation, and lossless rejection sampling parity
    std::mt19937 rng1(12345), rng2(12345);
    std::vector<int32_t> s1(slots), s2(slots);
    std::vector<int32_t> d_ids(static_cast<size_t>(slots * K), -1);
    std::vector<float> d_probs(static_cast<size_t>(slots * K), 0.0f);
    std::vector<int> d_cnt(slots, 0);
    std::vector<float> d_conf(slots, 0.0f);
    ops::dflash2_selector_sample_host(
        proj_h.data(), cand_ids.data(), unary_vals.data(),
        pred_cb.data(), succ_cb.data(),
        slots, K, R, V, anchor, 1.0f, 3, 0.95f, nullptr, rng1,
        s1.data(), d_ids.data(), d_probs.data(), d_cnt.data(), d_conf.data());
    ops::dflash2_selector_sample_host(
        proj_h.data(), cand_ids.data(), unary_vals.data(),
        pred_cb.data(), succ_cb.data(),
        slots, K, R, V, anchor, 1.0f, 3, 0.95f, nullptr, rng2,
        s2.data(), nullptr, nullptr, nullptr, nullptr);
    check(s1 == s2, "dflash2_selector_sample_host deterministic for fixed seed");
    for (int e = 0; e < slots; ++e) {
        check(d_cnt[e] >= 1 && d_cnt[e] <= 3, "sample dist count within [1, eff_top_k]");
        float sum = 0.0f;
        for (int i = 0; i < d_cnt[e]; ++i) sum += d_probs[static_cast<size_t>(e * K + i)];
        check(std::fabs(sum - 1.0f) < 1e-4f, "sample dist probabilities sum to 1.0");
        check(d_conf[e] > 0.0f && d_conf[e] <= 1.0001f, "sample confidence in (0, 1]");
    }

    // 3. Statistical verification of Leviathan rejection sampling with mismatched support (target has extra token 11)
    const int32_t t_ids[5] = {5, 3, 6, 8, 11};
    const float t_probs[5] = {0.42f, 0.25f, 0.13f, 0.05f, 0.15f}; // sums to 1.0; token 11 not in draft top-4!
    std::vector<int> counts(V, 0);
    std::mt19937 rng_stat(424242);
    std::uniform_real_distribution<float> udist(0.0f, 1.0f);
    const int N = 40000;
    for (int it = 0; it < N; ++it) {
        ops::dflash2_selector_sample_host(
            proj_h.data(), cand_ids.data(), unary_vals.data(),
            pred_cb.data(), succ_cb.data(),
            1, K, R, V, anchor, 1.0f, K, 1.0f, nullptr, rng_stat,
            s1.data(), d_ids.data(), d_probs.data(), d_cnt.data(), nullptr);
        const int32_t x = s1[0];
        float p_x = 0.0f;
        for (int i = 0; i < 5; ++i) if (t_ids[i] == x) { p_x = t_probs[i]; break; }
        float q_x = 0.0f;
        for (int i = 0; i < d_cnt[0]; ++i) if (d_ids[i] == x) { q_x = d_probs[i]; break; }
        int32_t out = -1;
        if (udist(rng_stat) <= (q_x > 0.0f ? std::min(1.0f, p_x / q_x) : 0.0f)) {
            out = x;
        } else {
            float res_p[5]{};
            float res_sum = 0.0f;
            for (int i = 0; i < 5; ++i) {
                float qv = 0.0f;
                for (int j = 0; j < d_cnt[0]; ++j) if (d_ids[j] == t_ids[i]) { qv = d_probs[j]; break; }
                res_p[i] = std::max(0.0f, t_probs[i] - qv);
                res_sum += res_p[i];
            }
            const float u = udist(rng_stat) * res_sum;
            float cdf = 0.0f;
            out = t_ids[4];
            for (int i = 0; i < 5; ++i) {
                if (res_p[i] <= 0.0f) continue;
                cdf += res_p[i];
                out = t_ids[i];
                if (u <= cdf) break;
            }
        }
        counts[static_cast<size_t>(out)]++;
    }
    for (int i = 0; i < 5; ++i) {
        const double emp = static_cast<double>(counts[static_cast<size_t>(t_ids[i])]) / static_cast<double>(N);
        const double err = std::fabs(emp - static_cast<double>(t_probs[i]));
        check(err < 0.012, "lossless rejection sampling empirical prob matches target within 1.2%");
    }
}

void test_indexer_tail_compaction_rollback_invariants() {
    std::cout << "\n=== Test: QSA indexer_k tail_only compaction & rollback (rows=2..4) ===\n";
    constexpr int kRatio = 4;
    bool all_exact = true;
    for (int start_pos = 0; start_pos < 16; ++start_pos) {
        const int r0 = start_pos % kRatio;
        for (int chunk = 2; chunk <= 4; ++chunk) {
            for (int commit = 1; commit <= chunk; ++commit) {
                // Model 8-slot indexer_k tail buffer holding token IDs at start_pos - r0 .. start_pos - 1.
                int ring[8] = {-1, -1, -1, -1, -1, -1, -1, -1};
                for (int i = 0; i < r0; ++i) ring[i] = 1000 + (start_pos - r0 + i);
                int ckpt[3] = {ring[0], ring[1], ring[2]};

                // Simulate EsimdQsaPrepareQCompressKKernel writing rows 0..chunk-1 at r0..r0+chunk-1
                for (int r = 0; r < chunk; ++r) ring[r0 + r] = 1000 + (start_pos + r);
                const int end_len = start_pos + chunk;
                const bool compacted = (end_len / kRatio) > (start_pos / kRatio) && ((end_len % kRatio) > 0);
                if (compacted) {
                    const int rem_out = end_len % kRatio;
                    for (int t = 0; t < rem_out; ++t) ring[t] = ring[4 + t];
                }

                // Apply DFlash2Runtime L0 rollback tail restore rule
                if (commit < chunk && r0 > 0 && (r0 + chunk > kRatio) && (r0 + commit < kRatio)) {
                    for (int t = 0; t < r0; ++t) ring[t] = ckpt[t];
                }

                // Verify resulting committed tail slots [0 .. new_rem - 1] match exact committed tokens
                const int new_len = start_pos + commit;
                const int new_rem = new_len % kRatio;
                const int new_base = (new_len / kRatio) * kRatio;
                for (int t = 0; t < new_rem; ++t) {
                    if (ring[t] != 1000 + new_base + t) {
                        all_exact = false;
                    }
                }
            }
        }
    }
    check(all_exact, "indexer_k tail_only rollback matches exact committed tail for all (start_pos, chunk=2..4, commit=1..chunk)");
}

void test_mlx_online_quant_alignment(Context& ctx, const std::string& model_dir) {
    std::cout << "\n=== Test: MLX Affine Online Quantization Alignment (Eager vs L0 & vs BF16) ===\n";
    if (!fs::exists(model_dir)) {
        std::cout << "[SKIP] Missing DFlash2 model_dir: " << model_dir << "\n";
        return;
    }

    aila::DFlash2DraftModel ref_draft;
    aila::DFlash2LoadOptions ref_opts;
    ref_opts.codebooks_on_host = true;
    ref_opts.quant_mode = aila::DFlash2QuantMode::BF16;
    std::string err;
    if (!ref_draft.Load(ctx, model_dir, ref_opts, &err)) {
        check(false, "BF16 baseline load failed: " + err);
        return;
    }
    const auto& cfg = ref_draft.Config();
    const int P = 12;
    const int B = cfg.block_size;
    const int H = cfg.hidden_size;
    const int V = cfg.vocab_size;
    const int fc_in = cfg.num_taps() * H;

    std::mt19937 rng(20261225u);
    std::normal_distribution<float> dist(0.0f, 0.5f);
    std::vector<bf16> ctx_h(static_cast<size_t>(P) * fc_in);
    std::vector<bf16> blk_h(static_cast<size_t>(B) * H);
    for (auto& v : ctx_h) v = bf16(dist(rng));
    for (auto& v : blk_h) v = bf16(dist(rng));

    Tensor ctx_dev = Tensor::allocate(ctx, {P, fc_in}, aila::DType::bf16);
    Tensor blk_dev = Tensor::allocate(ctx, {B, H}, aila::DType::bf16);
    ctx.memcpy_h2d(ctx_dev.data(), ctx_h.data(), ctx_h.size() * sizeof(bf16));
    ctx.memcpy_h2d(blk_dev.data(), blk_h.data(), blk_h.size() * sizeof(bf16));

    // Reference BF16 hidden states
    auto ref_state = ref_draft.CreateState(ctx, 256);
    ref_draft.AppendTargetContext(ctx, *ref_state, ctx_dev.data_as<bf16>(), 0, P);
    Tensor& ref_hidden_t = ref_draft.ForwardBlock(ctx, *ref_state, blk_dev.data_as<bf16>(), P);
    std::vector<bf16> ref_hidden(static_cast<size_t>(B) * H);
    ctx.memcpy_d2h(ref_hidden.data(), ref_hidden_t.data(), ref_hidden.size() * sizeof(bf16));

    // Build a synthetic MLX 4-bit LM head to test TryRunDraftAndSelectL0 Kind::MLX
    const int lm_words = H / 8;
    const int lm_groups = H / 64;
    std::vector<uint32_t> lm_w_h(static_cast<size_t>(V) * lm_words, 0x76543210u);
    std::vector<bf16> lm_s_h(static_cast<size_t>(V) * lm_groups, bf16(0.01f));
    std::vector<bf16> lm_b_h(static_cast<size_t>(V) * lm_groups, bf16(-0.075f));
    // Give distinct weights to a few rows so top-k candidates are non-trivial
    for (int r = 0; r < 64; ++r) {
        lm_s_h[static_cast<size_t>(r * 1000 + 17) * lm_groups] = bf16(0.08f);
        lm_b_h[static_cast<size_t>(r * 1000 + 17) * lm_groups] = bf16(0.02f * (r % 5));
    }
    Tensor lm_w_dev = Tensor::allocate(ctx, {V, lm_words}, aila::DType::u32);
    Tensor lm_s_dev = Tensor::allocate(ctx, {V, lm_groups}, aila::DType::bf16);
    Tensor lm_b_dev = Tensor::allocate(ctx, {V, lm_groups}, aila::DType::bf16);
    Tensor logits_dev = Tensor::allocate(ctx, {B - 1, V}, aila::DType::bf16);
    ctx.memcpy_h2d(lm_w_dev.data(), lm_w_h.data(), lm_w_h.size() * sizeof(uint32_t));
    ctx.memcpy_h2d(lm_s_dev.data(), lm_s_h.data(), lm_s_h.size() * sizeof(bf16));
    ctx.memcpy_h2d(lm_b_dev.data(), lm_b_h.data(), lm_b_h.size() * sizeof(bf16));

    aila::DFlash2LmHeadL0Desc lm_desc{};
    lm_desc.kind = aila::DFlash2LmHeadL0Desc::Kind::MLX;
    lm_desc.weight_ptr = lm_w_dev.data();
    lm_desc.scale_ptr = lm_s_dev.data();
    lm_desc.bias_ptr = lm_b_dev.data();
    lm_desc.scale_is_bf16 = true;
    lm_desc.group_size = 64;
    lm_desc.bits = 4;

    struct ModeCheck {
        const char* name;
        double min_cos_vs_bf16;
    };
    const ModeCheck modes[] = {
        {"mlx8", 0.999},
        {"mlx6", 0.980},
        {"mlx4", 0.750},
        {"mlx3", 0.500},
    };
    double prev_cos = 2.0;
    for (const auto& mc : modes) {
        aila::DFlash2DraftModel draft;
        aila::DFlash2LoadOptions opts;
        opts.codebooks_on_host = true;
        opts.quant_mode = aila::ParseDFlash2QuantMode(mc.name);
        opts.nf4_bf16_scales = true;
        if (!draft.Load(ctx, model_dir, opts, &err)) {
            check(false, std::string(mc.name) + " load failed: " + err);
            continue;
        }
        auto state_eager = draft.CreateState(ctx, 256);
        draft.AppendTargetContext(ctx, *state_eager, ctx_dev.data_as<bf16>(), 0, P);
        Tensor& h_eager_t = draft.ForwardBlock(ctx, *state_eager, blk_dev.data_as<bf16>(), P);
        std::vector<bf16> h_eager(static_cast<size_t>(B) * H);
        ctx.memcpy_d2h(h_eager.data(), h_eager_t.data(), h_eager.size() * sizeof(bf16));

        double dot = 0.0, na = 0.0, nb = 0.0;
        for (size_t i = 0; i < h_eager.size(); ++i) {
            const double a = static_cast<float>(h_eager[i]);
            const double b = static_cast<float>(ref_hidden[i]);
            dot += a * b; na += a * a; nb += b * b;
        }
        const double cos_sim = dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
        std::cout << "  " << mc.name << ": vram=" << std::fixed << std::setprecision(1)
                  << (static_cast<double>(draft.WeightDeviceBytes()) / (1024.0 * 1024.0))
                  << " MB cos_vs_bf16=" << std::setprecision(6) << cos_sim << "\n";
        check(cos_sim >= mc.min_cos_vs_bf16,
              std::string(mc.name) + " draft_hidden cos_vs_bf16 >= " + std::to_string(mc.min_cos_vs_bf16));
        check(cos_sim <= prev_cos + 1e-4,
              std::string(mc.name) + " cos_vs_bf16 monotonic non-increasing across lower bit-widths");
        prev_cos = cos_sim;

        // Verify Context L0 (4-row chunks) + Draft L0 (with Kind::MLX LM Head)
        auto state_l0 = draft.CreateState(ctx, 256);
        bool l0_ctx_ok = true;
        for (int off = 0; off < P; off += 4) {
            if (!draft.TryAppendTargetContextL0(ctx, *state_l0, ctx_dev.data_as<bf16>() + static_cast<size_t>(off) * fc_in, off, 4)) {
                l0_ctx_ok = false;
                break;
            }
        }
        draft.WaitPendingL0ContextSync();
        check(l0_ctx_ok, std::string(mc.name) + " TryAppendTargetContextL0 succeeded");

        std::vector<int32_t> l0_toks;
        const bool l0_ok = draft.TryRunDraftAndSelectL0(
            ctx, *state_l0, nullptr, nullptr, blk_dev.data_as<bf16>(),
            P, 123, lm_desc, logits_dev.data_as<bf16>(), l0_toks);
        check(l0_ok && static_cast<int>(l0_toks.size()) == B - 1,
              std::string(mc.name) + " TryRunDraftAndSelectL0 (MLX4 LM Head) succeeded");
        // Verify eager ForwardBlock matches L0 state_l0 context (run eager ForwardBlock on state_l0)
        Tensor& h_from_l0ctx_t = draft.ForwardBlock(ctx, *state_l0, blk_dev.data_as<bf16>(), P);
        std::vector<bf16> h_from_l0ctx(static_cast<size_t>(B) * H);
        ctx.memcpy_d2h(h_from_l0ctx.data(), h_from_l0ctx_t.data(), h_from_l0ctx.size() * sizeof(bf16));
        double l0_dot = 0.0, l0_na = 0.0, l0_nb = 0.0;
        for (size_t i = 0; i < h_eager.size(); ++i) {
            const double a = static_cast<float>(h_eager[i]);
            const double b = static_cast<float>(h_from_l0ctx[i]);
            l0_dot += a * b; l0_na += a * a; l0_nb += b * b;
        }
        const double l0_cos = l0_dot / (std::sqrt(l0_na) * std::sqrt(l0_nb) + 1e-12);
        std::cout << "    ctx_l0 vs eager cos=" << std::setprecision(6) << l0_cos << "\n";
        check(l0_cos > 0.999, std::string(mc.name) + " Context L0 matches eager AppendTargetContext");
    }
}

void test_fractional_q4_config_and_math(const std::string& int4_dir) {
    std::cout << "\n=== Test: fractional_q4 -> MLX4 F32 exact equivalence ===\n";
    auto fp16_to_f32 = [](uint16_t h) -> float {
        const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
        uint32_t exp = (h >> 10) & 0x1Fu;
        uint32_t mant = h & 0x03FFu;
        uint32_t bits = 0;
        if (exp == 0) {
            if (mant == 0) bits = sign;
            else {
                exp = 1;
                while ((mant & 0x0400u) == 0) { mant <<= 1; --exp; }
                mant &= 0x03FFu;
                bits = sign | ((exp + 112u) << 23) | (mant << 13);
            }
        } else if (exp == 31) {
            bits = sign | 0x7F800000u | (mant << 13);
        } else {
            bits = sign | ((exp + 112u) << 23) | (mant << 13);
        }
        float f;
        std::memcpy(&f, &bits, sizeof(float));
        return f;
    };
    // Test normal, negative, subnormal, zero FP16 patterns
    const uint16_t test_sc_h[4] = {0x2E66u, 0x3800u, 0x0001u, 0x0000u}; // ~0.1, 0.5, smallest subnormal, 0
    const uint16_t test_off_h[4] = {0xC780u, 0xC600u, 0x4000u, 0x0000u}; // -7.5, -6.0, 2.0, 0
    float max_err = 0.0f;
    for (int g = 0; g < 4; ++g) {
        const float s = fp16_to_f32(test_sc_h[g]);
        const float o = fp16_to_f32(test_off_h[g]);
        const float b = o * s;
        for (int q = 0; q < 16; ++q) {
            const float fq = static_cast<float>(q);
            const float ref = (fq + o) * s;
            const float mlx = fq * s + b;
            max_err = std::max(max_err, std::abs(ref - mlx));
        }
    }
    check(max_err <= 1e-6f, "fractional_q4 (q+off)*s matches MLX4 q*s+b in F32 (max_err=" + std::to_string(max_err) + ")");

    if (!int4_dir.empty() && fs::exists(int4_dir)) {
        aila::DFlash2Config cfg{};
        std::string err;
        check(aila::LoadDFlash2Config(int4_dir, cfg, &err), "LoadDFlash2Config parses INT4-assistant: " + err);
        check(cfg.is_fractional_q4 && cfg.quant_bits == 4 && cfg.quant_group_size == 256,
              "INT4-assistant detected as fractional_q4 bits=4 gs=256");
        check(cfg.block_size == 16 && cfg.hidden_size == 6656 && !cfg.is_causal && cfg.sliding_window == 2048,
              "INT4-assistant geometry matches Muse-Glimmer DFlash2 (B=16, H=6656, non-causal SWA=2048)");
    }
}

} // namespace

int main(int argc, char** argv) {
    bool quant_ablation = false;
    bool golden_only = false;
    std::string cli_q4_model;
    std::string cli_q4_golden;
    std::string cli_q35_model;
    std::string cli_q35_golden;
    std::string cli_int4_model;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--quant-ablation") quant_ablation = true;
        else if (arg == "--golden-only") golden_only = true;
        else if (arg == "--q4-model" && i + 1 < argc) cli_q4_model = argv[++i];
        else if (arg == "--q4-golden" && i + 1 < argc) cli_q4_golden = argv[++i];
        else if (arg == "--q35-model" && i + 1 < argc) cli_q35_model = argv[++i];
        else if (arg == "--q35-golden" && i + 1 < argc) cli_q35_golden = argv[++i];
        else if (arg == "--int4-model" && i + 1 < argc) cli_int4_model = argv[++i];
    }

    Context ctx;
    const std::string q4_model =
        aila::test::resolve_fixture_path(cli_q4_model, "AILA_DFLASH2_Q4_MODEL_DIR");
    const std::string q4_golden =
        aila::test::resolve_fixture_path(cli_q4_golden, "AILA_DFLASH2_Q4_GOLDEN");
    const std::string q35_model =
        aila::test::resolve_fixture_path(cli_q35_model, "AILA_DFLASH2_Q35_MODEL_DIR");
    const std::string q35_golden =
        aila::test::resolve_fixture_path(cli_q35_golden, "AILA_DFLASH2_Q35_GOLDEN");
    const std::string int4_model =
        aila::test::resolve_fixture_path(cli_int4_model, "AILA_DFLASH2_INT4_MODEL_DIR");

    int fixture_checks_ran = 0;
    if (quant_ablation) {
        if (run_quant_ablation(ctx, "Qwen4-35B-A3B-Dflash2", q4_model, q4_golden)) ++fixture_checks_ran;
        if (run_quant_ablation(ctx, "Qwen3.5-4B-DFlash2", q35_model, q35_golden)) ++fixture_checks_ran;
    } else if (golden_only) {
        if (test_golden_alignment(ctx, "Qwen4-35B-A3B-Dflash2", q4_model, q4_golden, /*codebooks_on_host=*/false)) ++fixture_checks_ran;
        if (test_golden_alignment(ctx, "Qwen4-35B-A3B-Dflash2", q4_model, q4_golden, /*codebooks_on_host=*/true)) ++fixture_checks_ran;
        if (test_golden_alignment(ctx, "Qwen3.5-4B-DFlash2", q35_model, q35_golden, /*codebooks_on_host=*/false)) ++fixture_checks_ran;
        if (test_golden_alignment(ctx, "Qwen3.5-4B-DFlash2", q35_model, q35_golden, /*codebooks_on_host=*/true)) ++fixture_checks_ran;
    } else {
        test_validation_guards();
        test_fractional_q4_config_and_math(int4_model);
        test_selector_sampling_and_margins();
        test_indexer_tail_compaction_rollback_invariants();
        test_row_topk(ctx);
        if (!q4_model.empty() && fs::exists(q4_model)) {
            test_mlx_online_quant_alignment(ctx, q4_model);
        }
        (void)test_golden_alignment(ctx, "Qwen4-35B-A3B-Dflash2", q4_model, q4_golden, /*codebooks_on_host=*/false);
        (void)test_golden_alignment(ctx, "Qwen4-35B-A3B-Dflash2", q4_model, q4_golden, /*codebooks_on_host=*/true);
        (void)test_golden_alignment(ctx, "Qwen3.5-4B-DFlash2", q35_model, q35_golden, /*codebooks_on_host=*/false);
        (void)test_golden_alignment(ctx, "Qwen3.5-4B-DFlash2", q35_model, q35_golden, /*codebooks_on_host=*/true);
    }

    if (g_failures > 0) {
        std::cerr << "\nDFlash2DraftTests FAILED with " << g_failures << " failure(s).\n";
        return 1;
    }
    if ((quant_ablation || golden_only) && fixture_checks_ran == 0) {
        std::cout << "\n[SKIP] No DFlash2 golden fixtures available for requested fixture-only run.\n";
        return aila::test::kSkipReturnCode;
    }
    std::cout << "\nALL DFlash2DraftTests PASSED!\n";
    return 0;
}
