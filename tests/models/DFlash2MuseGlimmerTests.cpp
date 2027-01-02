// DFlash2 drafter acceptance for Muse Glimmer 1.5 geometry:
//  - tiny Muse-like draft parity against the independent numpy reference golden
//    (non-causal block attention, sliding window ring, grouped convs, selector)
//  - config parsing / validation guards for the Muse sglang draft config
//  - real Muse Glimmer 1.5 draft load (81 BF16 tensors -> NF4) + forward smoke
//
// The tiny fixture + golden are generated deterministically by
//   _research/mg15_dflash/make_fixture.py (via ref_dflash2.py).
// The test skips (exit 77) when the fixture (or the optional real draft) is absent.
//
// CLI modes:
//   AilaDFlash2MuseGlimmerTests [--tiny-dir <dir>] [--muse-dir <dir>] [--skip-real]
//   AilaDFlash2MuseGlimmerTests --golden-check <model_dir> <golden_io.safetensors>
//                               [--quant q0|q1|q2|q3] [--gpu-codebooks] [--no-extra]

#include "core/Context.hpp"
#include "models/speculative/DFlash2Config.hpp"
#include "models/speculative/DFlash2DraftModel.hpp"
#include "simdjson.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace fs = std::filesystem;
using bf16 = sycl::ext::oneapi::bfloat16;

namespace {

int g_failures = 0;
bool g_skipped = false;

std::string g_tiny_dir_arg;
std::string g_muse_dir_arg;

void check(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "[FAIL] " << msg << "\n";
        ++g_failures;
    } else {
        std::cout << "[PASS] " << msg << "\n";
    }
}

// ---------------------------------------------------------------- safetensors IO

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
        (*it).get_int64().get(s);
        ++it;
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

// ---------------------------------------------------------------- metrics

struct DiffMetrics {
    double max_abs = 0.0;
    double rmse = 0.0;
    double cos = 0.0;
};

DiffMetrics compare_bf16(const std::vector<bf16>& actual, const std::vector<bf16>& expect) {
    DiffMetrics m;
    if (actual.size() != expect.size() || actual.empty()) {
        m.cos = 0.0;
        m.rmse = 1e30;
        m.max_abs = 1e30;
        return m;
    }
    double sum_sq = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < actual.size(); ++i) {
        const double a = static_cast<double>(static_cast<float>(actual[i]));
        const double b = static_cast<double>(static_cast<float>(expect[i]));
        const double d = std::abs(a - b);
        if (d > m.max_abs) m.max_abs = d;
        sum_sq += d * d;
        dot += a * b;
        na += a * a;
        nb += b * b;
    }
    m.rmse = std::sqrt(sum_sq / static_cast<double>(actual.size()));
    m.cos = dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
    return m;
}

std::vector<bf16> bytes_to_bf16(const RawTensor& rt) {
    std::vector<bf16> out(rt.data.size() / sizeof(bf16));
    std::memcpy(out.data(), rt.data.data(), out.size() * sizeof(bf16));
    return out;
}

std::vector<int32_t> bytes_to_i32(const RawTensor& rt) {
    std::vector<int32_t> out(rt.data.size() / sizeof(int32_t));
    std::memcpy(out.data(), rt.data.data(), out.size() * sizeof(int32_t));
    return out;
}

std::string join_i32(const std::vector<int32_t>& v) {
    std::string s;
    for (size_t i = 0; i < v.size(); ++i) {
        if (i) s += " ";
        s += std::to_string(v[i]);
    }
    return s;
}

// ---------------------------------------------------------------- golden check

struct GoldenOptions {
    aila::DFlash2QuantMode quant = aila::DFlash2QuantMode::BF16;
    bool codebooks_on_host = true;
    bool bf16_scales = true;
    bool check_extra = true;
    double min_cos = 0.999;
    double max_rmse = 0.02;
};

bool run_golden_check(Context& ctx,
                      const std::string& label,
                      const std::string& model_dir,
                      const std::string& golden_path,
                      const GoldenOptions& opt) {
    std::cout << "\n=== Golden check: " << label << " (quant="
              << aila::DFlash2QuantModeName(opt.quant) << ") ===\n";
    if (!fs::exists(model_dir) || !fs::exists(golden_path)) {
        std::cout << "[SKIP] Missing model_dir or golden: " << model_dir << " / " << golden_path << "\n";
        g_skipped = true;
        return false;
    }
    aila::DFlash2DraftModel draft;
    aila::DFlash2LoadOptions opts;
    opts.quant_mode = opt.quant;
    opts.codebooks_on_host = opt.codebooks_on_host;
    opts.nf4_bf16_scales = opt.bf16_scales;
    std::string err;
    const bool ok = draft.Load(ctx, model_dir, opts, &err);
    check(ok, label + " Load(): " + (ok ? "OK" : err));
    if (!ok) return false;

    const auto& cfg = draft.Config();
    const int B = cfg.block_size;
    const int H = cfg.hidden_size;
    const int proposals = cfg.num_proposals();

    auto raw = read_safetensors_raw(golden_path);
    Tensor thc = upload_raw(ctx, raw.at("target_hidden_concat"), aila::DType::bf16);
    Tensor block_embeds = upload_raw(ctx, raw.at("block_embeds"), aila::DType::bf16);
    Tensor cand_ids = upload_raw(ctx, raw.at("cand_ids"), aila::DType::s32);
    Tensor unary_vals = upload_raw(ctx, raw.at("unary_vals"), aila::DType::f32);
    Tensor lm_logits = raw.count("lm_logits")
        ? upload_raw(ctx, raw.at("lm_logits"), aila::DType::bf16)
        : Tensor{};
    const int P = static_cast<int>(thc.shape()[0]);
    int32_t anchor = 0;
    std::memcpy(&anchor, raw.at("anchor_token_id").data.data(), sizeof(int32_t));
    const auto exp_hidden = bytes_to_bf16(raw.at("expected_draft_hidden"));
    const auto exp_toks = bytes_to_i32(raw.at("expected_selected_tokens"));
    const auto exp_logits_toks = bytes_to_i32(raw.at("expected_logits_tokens"));

    const int expect_cap = (cfg.sliding_window > 0)
        ? std::min(32768, cfg.sliding_window + cfg.block_size) : 32768;
    auto state = draft.CreateState(ctx, 32768);
    check(state->kv_capacity == expect_cap,
          label + " draft KV capacity == " + std::to_string(expect_cap) +
          " (sliding_window=" + std::to_string(cfg.sliding_window) + " + block)");

    draft.AppendTargetContext(ctx, *state, thc.data_as<bf16>(), 0, P);
    check(state->prefix_len == P, label + " AppendTargetContext prefix_len == P");

    // 1. Eager ForwardBlock parity against the numpy reference golden.
    Tensor& hidden = draft.ForwardBlock(ctx, *state, block_embeds.data_as<bf16>(), P);
    std::vector<bf16> actual_h(static_cast<size_t>(B) * H);
    ctx.memcpy_d2h(actual_h.data(), hidden.data(), actual_h.size() * sizeof(bf16));
    const DiffMetrics hm = compare_bf16(actual_h, exp_hidden);
    std::cout << "  hidden: cos=" << std::setprecision(8) << hm.cos
              << " rmse=" << hm.rmse << " max_abs=" << hm.max_abs << "\n";
    check(hm.cos > opt.min_cos && hm.rmse < opt.max_rmse,
          label + " draft hidden matches numpy reference (cos>" + std::to_string(opt.min_cos) +
          ", rmse<" + std::to_string(opt.max_rmse) + ")");

    // 2. CandidateSelector greedy walk (host path, real codebooks).
    std::vector<int32_t> toks;
    std::vector<float> margins;
    draft.SelectTokensFromTopK(
        ctx, hidden.data_as<bf16>() + H, cand_ids.data_as<int32_t>(),
        unary_vals.data_as<float>(), anchor, toks, nullptr, nullptr, &margins);
    std::cout << "  tokens actual : " << join_i32(toks) << "\n";
    std::cout << "  tokens expect : " << join_i32(exp_toks) << "\n";
    check(toks == exp_toks, label + " CandidateSelector greedy tokens exact match");
    if (raw.count("expected_margins") && margins.size() == exp_toks.size()) {
        std::vector<float> exp_m(raw.at("expected_margins").data.size() / sizeof(float));
        std::memcpy(exp_m.data(), raw.at("expected_margins").data.data(),
                    exp_m.size() * sizeof(float));
        double max_md = 0.0;
        for (size_t i = 0; i < exp_m.size() && i < margins.size(); ++i) {
            max_md = std::max(max_md, static_cast<double>(std::abs(margins[i] - exp_m[i])));
        }
        std::cout << "  margins max_abs_diff=" << max_md << "\n";
        check(max_md < 0.08, label + " selector margins match reference");
    }

    // 3. Top-K over BF16 LM logits + selector (SelectTokensFromLogits path).
    if (lm_logits.valid()) {
        std::vector<int32_t> logits_toks;
        draft.SelectTokensFromLogits(
            ctx, hidden.data_as<bf16>() + H, lm_logits.data_as<bf16>(), anchor, logits_toks,
            nullptr, nullptr, nullptr);
        std::cout << "  logits tokens actual: " << join_i32(logits_toks) << "\n";
        std::cout << "  logits tokens expect: " << join_i32(exp_logits_toks) << "\n";
        check(logits_toks == exp_logits_toks,
              label + " SelectTokensFromLogits (row top-k + selector) exact tokens");
    }

    if (!opt.check_extra) return true;

    // 4. Chunked AppendTargetContext (6 + 6) must match the single append.
    if (P > 2 && (P % 2) == 0) {
        auto st2 = draft.CreateState(ctx, 32768);
        draft.AppendTargetContext(ctx, *st2, thc.data_as<bf16>(), 0, P / 2);
        draft.AppendTargetContext(ctx, *st2, thc.data_as<bf16>() + static_cast<size_t>(P / 2) * thc.shape()[1],
                                  P / 2, P - P / 2);
        Tensor& h2 = draft.ForwardBlock(ctx, *st2, block_embeds.data_as<bf16>(), P);
        std::vector<bf16> h2v(actual_h.size());
        ctx.memcpy_d2h(h2v.data(), h2.data(), h2v.size() * sizeof(bf16));
        const DiffMetrics cm = compare_bf16(h2v, actual_h);
        std::cout << "  chunked append vs single: cos=" << cm.cos << " rmse=" << cm.rmse << "\n";
        check(cm.cos > 0.9999 && cm.rmse < 0.01,
              label + " chunked AppendTargetContext matches single append");
    }

    // 5. Short prefix (P=2) case.
    if (raw.count("p2_expected_draft_hidden")) {
        auto st3 = draft.CreateState(ctx, 32768);
        const int P2 = static_cast<int>(raw.at("p2_target_hidden_concat").shape[0]);
        draft.AppendTargetContext(ctx, *st3, thc.data_as<bf16>(), 0, P2);
        Tensor& h3 = draft.ForwardBlock(ctx, *st3, block_embeds.data_as<bf16>(), P2);
        std::vector<bf16> h3v(actual_h.size());
        ctx.memcpy_d2h(h3v.data(), h3.data(), h3v.size() * sizeof(bf16));
        const auto exp2 = bytes_to_bf16(raw.at("p2_expected_draft_hidden"));
        const DiffMetrics m2 = compare_bf16(h3v, exp2);
        std::cout << "  P=2 hidden: cos=" << m2.cos << " rmse=" << m2.rmse << "\n";
        check(m2.cos > opt.min_cos && m2.rmse < opt.max_rmse,
              label + " short-prefix (P=2) draft hidden matches reference");
        std::vector<int32_t> t2;
        draft.SelectTokensFromTopK(
            ctx, h3.data_as<bf16>() + H, cand_ids.data_as<int32_t>(),
            unary_vals.data_as<float>(), anchor, t2, nullptr, nullptr, nullptr);
        const auto exp2_toks = bytes_to_i32(raw.at("p2_expected_selected_tokens"));
        check(t2 == exp2_toks, label + " short-prefix selector tokens exact match");
    }

    // 6. is_causal:false semantics: the same fixture with a causal mask must differ.
    if (raw.count("causal_expected_draft_hidden")) {
        const auto exp_causal = bytes_to_bf16(raw.at("causal_expected_draft_hidden"));
        const DiffMetrics mc = compare_bf16(actual_h, exp_causal);
        std::cout << "  non-causal actual vs causal golden: cos=" << mc.cos
                  << " rmse=" << mc.rmse << "\n";
        check(mc.cos < hm.cos - 0.01 || mc.rmse > hm.rmse * 3.0,
              label + " is_causal:false differs from causal-mask golden (non-causal semantics exercised)");
    }
    return true;
}

// ---------------------------------------------------------------- config tests

std::string read_text(const fs::path& p) {
    std::ifstream ifs(p, std::ios::binary);
    std::stringstream ss;
    ss << ifs.rdbuf();
    std::string text = ss.str();
    // Normalize CRLF so exact JSON fragment mutations work on every host.
    std::string out;
    out.reserve(text.size());
    for (char ch : text) {
        if (ch != '\r') out.push_back(ch);
    }
    return out;
}

bool config_rejected(const std::string& base_text,
                     const std::string& from,
                     const std::string& to,
                     const std::string& label) {
    const fs::path dir = fs::temp_directory_path() / ("aila_dflash2_cfg_" + label);
    std::error_code ec;
    fs::create_directories(dir, ec);
    std::string text = base_text;
    const size_t pos = text.find(from);
    if (pos == std::string::npos) {
        std::cerr << "[FAIL] config mutation source not found: " << from << "\n";
        ++g_failures;
        return false;
    }
    text.replace(pos, from.size(), to);
    {
        std::ofstream ofs(dir / "config.json", std::ios::binary);
        ofs << text;
    }
    aila::DFlash2Config cfg;
    std::string err;
    const bool ok = aila::LoadDFlash2Config(dir.string(), cfg, &err);
    fs::remove_all(dir, ec);
    check(!ok, "config rejected: " + label + (ok ? " (unexpectedly accepted)" : " (" + err + ")"));
    return !ok;
}

void test_config_parse(const std::string& tiny_dir) {
    std::cout << "\n=== Test: DFlash2 config parse (tiny Muse-like) ===\n";
    const fs::path cfg_path = fs::path(tiny_dir) / "config.json";
    std::error_code ec;
    if (!fs::exists(cfg_path, ec)) {
        std::cout << "[SKIP] tiny fixture config missing: " << cfg_path.string() << "\n";
        g_skipped = true;
        return;
    }
    aila::DFlash2Config cfg;
    std::string err;
    const bool ok = aila::LoadDFlash2Config(tiny_dir, cfg, &err);
    check(ok, "LoadDFlash2Config(tiny Muse-like): " + (ok ? "OK" : err));
    if (!ok) return;
    check(cfg.format == aila::DFlash2Format::Sglang, "sglang format detected (dflash_config)");
    check(cfg.hidden_size == 128 && cfg.intermediate_size == 256 && cfg.num_hidden_layers == 3,
          "geometry hidden=128 inter=256 layers=3");
    check(cfg.num_attention_heads == 4 && cfg.num_key_value_heads == 2 && cfg.head_dim == 32,
          "GQA 4Q/2KV head_dim=32");
    check(cfg.vocab_size == 256, "vocab_size fallback to vocab_size=256 (no draft_vocab_size)");
    check(std::fabs(cfg.rms_norm_eps - 1e-5f) < 1e-9f, "rms_norm_eps=1e-5");
    check(std::fabs(cfg.rope_theta - 500000.0f) < 1.0f, "rope_theta=500000 from rope_parameters");
    check(cfg.block_size == 8 && cfg.mask_token_id == 255, "block_size=8 mask_token_id=255");
    check(cfg.conv_kernel_size == 2 && cfg.conv_group_size == 16 && cfg.conv_proj_out_dim() == 32,
          "conv k=2 group=16 -> conv_proj_out_dim=32");
    check(cfg.selector_rank == 16 && cfg.selector_top_k == 4, "selector rank=16 top_k=4");
    check(cfg.capture_layer_indices == std::vector<int>({1, 2}) && cfg.num_taps() == 2,
          "target_layer_ids [0,1] -> capture_layer_indices [1,2]");
    check(!cfg.is_causal, "is_causal:false parsed from root");
    check(cfg.sliding_window == 8, "sliding_window=8 (use_sliding_window=true)");
    check(std::fabs(cfg.output_multiplier - 1.0f) < 1e-6f && cfg.final_logit_softcapping <= 0.0f,
          "absent output_multiplier/final_logit_softcapping default to 1.0 / disabled");

    std::string err2;
    check(aila::ValidateDFlash2AgainstTarget(cfg, 128, 256, 4, &err2),
          "ValidateDFlash2AgainstTarget matches Muse-like target (hidden 128, vocab 256, 4 layers)");
    check(!aila::ValidateDFlash2AgainstTarget(cfg, 256, 256, 4, &err2),
          "ValidateDFlash2AgainstTarget rejects hidden mismatch");
    check(!aila::ValidateDFlash2AgainstTarget(cfg, 128, 512, 4, &err2),
          "ValidateDFlash2AgainstTarget rejects vocab mismatch");
    check(!aila::ValidateDFlash2AgainstTarget(cfg, 128, 256, 2, &err2),
          "ValidateDFlash2AgainstTarget rejects capture layer >= target layers");

    const std::string text = read_text(cfg_path);
    config_rejected(text, "\"block_size\": 8", "\"block_size\": 1", "block_size_1");
    config_rejected(text, "\"selector_top_k\": 4", "\"selector_top_k\": 40", "selector_top_k_40");
    config_rejected(text, "\"selector_rank\": 16", "\"selector_rank\": 600", "selector_rank_600");
    config_rejected(text, "\"conv_group_size\": 16", "\"conv_group_size\": 17", "conv_group_17");
    config_rejected(text, "\"mask_token_id\": 255", "\"mask_token_id\": 500", "mask_token_oob");
    config_rejected(text, "\"target_layer_ids\": [\n      0,\n      1\n    ]",
                    "\"target_layer_ids\": [\n      1,\n      0\n    ]", "target_layers_unsorted");
    config_rejected(text, "\"DFlash2DraftModel\"", "\"OtherModel\"", "bad_architecture");
}

// ---------------------------------------------------------------- real Muse draft

std::string resolve_muse_dir() {
    if (!g_muse_dir_arg.empty()) return g_muse_dir_arg;
    if (const char* env = std::getenv("AILA_MUSE_DFLASH2_MODEL_DIR")) {
        if (*env) return env;
    }
    return {};
}

void test_real_muse_draft(Context& ctx, const std::string& dir) {
    std::cout << "\n=== Test: Real Muse Glimmer 1.5 DFlash2 draft load ===\n";
    if (dir.empty()) {
        std::cout << "[SKIP] Real Muse draft not configured (set AILA_MUSE_DFLASH2_MODEL_DIR or --muse-dir)\n";
        g_skipped = true;
        return;
    }
    std::error_code ec;
    if (!fs::exists(fs::path(dir) / "config.json", ec) ||
        !fs::exists(fs::path(dir) / "model.safetensors", ec)) {
        std::cout << "[SKIP] Real Muse draft not found: " << dir << "\n";
        g_skipped = true;
        return;
    }

    aila::DFlash2Config cfg;
    std::string err;
    const bool cfg_ok = aila::LoadDFlash2Config(dir, cfg, &err);
    check(cfg_ok, "LoadDFlash2Config(real Muse draft): " + (cfg_ok ? "OK" : err));
    if (!cfg_ok) return;
    check(cfg.format == aila::DFlash2Format::Sglang, "real Muse draft parsed as sglang format");
    check(cfg.hidden_size == 6656 && cfg.intermediate_size == 19968 && cfg.num_hidden_layers == 5,
          "real draft geometry hidden=6656 inter=19968 layers=5");
    check(cfg.num_attention_heads == 32 && cfg.num_key_value_heads == 8 && cfg.head_dim == 128,
          "real draft GQA 32Q/8KV head_dim=128");
    check(cfg.vocab_size == 202048, "real draft vocab_size=202048 (no draft_vocab_size -> vocab_size)");
    check(std::fabs(cfg.rms_norm_eps - 1e-5f) < 1e-9f, "real draft rms_norm_eps=1e-5");
    check(std::fabs(cfg.rope_theta - 500000.0f) < 1.0f, "real draft rope_theta=500000");
    check(cfg.block_size == 16 && cfg.mask_token_id == 201818, "real draft block_size=16 mask_token_id=201818");
    check(cfg.conv_kernel_size == 2 && cfg.conv_group_size == 16 && cfg.conv_proj_out_dim() == 1664,
          "real draft conv k=2 group=16 -> conv_proj_out_dim=1664");
    check(cfg.selector_rank == 256 && cfg.selector_top_k == 16, "real draft selector rank=256 top_k=16");
    check(cfg.capture_layer_indices == std::vector<int>({2, 14, 26, 38, 50}) && cfg.num_taps() == 5,
          "real draft target_layer_ids [1,13,25,37,49] -> capture_layer_indices [2,14,26,38,50]");
    check(!cfg.is_causal, "real draft is_causal:false");
    check(cfg.sliding_window == 2048, "real draft sliding_window=2048");
    for (int idx : cfg.capture_layer_indices) {
        // Muse target layers [S,S,S,F] x 13: index % 4 == 3 is full attention.
        check((idx % 4) != 3, "capture idx " + std::to_string(idx) + " lands on a sliding layer input");
    }
    check(std::fabs(cfg.output_multiplier - 1.0f) < 1e-6f && cfg.final_logit_softcapping <= 0.0f,
          "real draft absent output_multiplier/softcap keep 1.0 / disabled");

    std::string verr;
    check(aila::ValidateDFlash2AgainstTarget(cfg, 6656, 202048, 52, &verr),
          "ValidateDFlash2AgainstTarget against Muse 30B target (hidden 6656, vocab 202048, 52 layers)");
    check(!aila::ValidateDFlash2AgainstTarget(cfg, 2048, 202048, 52, &verr),
          "ValidateDFlash2AgainstTarget rejects Qwen hidden mismatch");
    check(!aila::ValidateDFlash2AgainstTarget(cfg, 6656, 202048, 50, &verr),
          "ValidateDFlash2AgainstTarget rejects target with < 51 layers");

    // Real NF4 load (Q2 default: backbone + fc NF4, host codebooks) -- 81 tensors mapped strictly.
    aila::DFlash2DraftModel draft;
    aila::DFlash2LoadOptions opts;
    opts.quant_mode = aila::DFlash2QuantMode::NF4BackboneFc;
    opts.codebooks_on_host = true;
    opts.nf4_bf16_scales = true;
    const auto t0 = std::chrono::steady_clock::now();
    const bool ok = draft.Load(ctx, dir, opts, &err);
    ctx.synchronize();
    const double load_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();
    check(ok, "real Muse draft Load(q2/nf4, 81 tensors strict): " + (ok ? "OK" : err));
    if (!ok) return;
    const size_t vram = draft.WeightDeviceBytes();
    const size_t host = draft.WeightHostBytes();
    std::cout << "  load_ms=" << std::fixed << std::setprecision(1) << load_ms
              << " weight_device=" << (vram / (1024.0 * 1024.0)) << "MB"
              << " host_codebooks=" << (host / (1024.0 * 1024.0)) << "MB\n";
    check(draft.IsLoaded() && draft.CodebooksOnHost(), "draft loaded with host codebooks");
    check(vram > 1000ull * 1024ull * 1024ull && vram < 2200ull * 1024ull * 1024ull,
          "real draft NF4 VRAM in expected range (~1.2-1.6 GB)");
    check(host > 180ull * 1024ull * 1024ull && host < 260ull * 1024ull * 1024ull,
          "real draft host codebooks ~207 MB");

    auto state = draft.CreateState(ctx, 32768);
    const int n_kv_layers = cfg.num_hidden_layers;
    const int expect_ring_cap = (cfg.sliding_window >= 256)
        ? std::max(4096, cfg.sliding_window + cfg.block_size)
        : (cfg.sliding_window + cfg.block_size);
    const size_t exp_kv_bytes = static_cast<size_t>(expect_ring_cap) *
        static_cast<size_t>(n_kv_layers) * 2u /*K,V*/ * 2u /*bf16*/ *
        static_cast<size_t>(cfg.num_key_value_heads) * static_cast<size_t>(cfg.head_dim);
    check(state->kv_capacity == expect_ring_cap,
          "real draft ring KV capacity == " + std::to_string(expect_ring_cap));
    check(state->device_bytes == exp_kv_bytes,
          "real draft KV state bytes == " + std::to_string(exp_kv_bytes));

    // Forward smoke on real weights/geometry (B=16, P=2).
    const int P = 2;
    const int H = cfg.hidden_size;
    const int B = cfg.block_size;
    const int fc_in = cfg.num_taps() * H;
    std::mt19937 rng(20251515);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<bf16> thc_h(static_cast<size_t>(P) * fc_in);
    for (auto& v : thc_h) v = bf16(std::max(-2.0f, std::min(2.0f, nd(rng))));
    std::vector<bf16> be_h(static_cast<size_t>(B) * H);
    for (auto& v : be_h) v = bf16(0.5f * nd(rng));
    Tensor thc_dev = Tensor::allocate(ctx, {P, fc_in}, aila::DType::bf16);
    ctx.memcpy_h2d(thc_dev.data(), thc_h.data(), thc_h.size() * sizeof(bf16));
    Tensor be_dev = Tensor::allocate(ctx, {B, H}, aila::DType::bf16);
    ctx.memcpy_h2d(be_dev.data(), be_h.data(), be_h.size() * sizeof(bf16));

    draft.AppendTargetContext(ctx, *state, thc_dev.data_as<bf16>(), 0, P);
    check(state->prefix_len == P, "real draft AppendTargetContext prefix_len=2");
    const auto f0 = std::chrono::steady_clock::now();
    Tensor& hidden = draft.ForwardBlock(ctx, *state, be_dev.data_as<bf16>(), P);
    std::vector<bf16> out(static_cast<size_t>(B) * H);
    ctx.memcpy_d2h(out.data(), hidden.data(), out.size() * sizeof(bf16));
    const double fwd_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - f0).count();
    bool all_finite = true;
    double sum_abs = 0.0, max_abs = 0.0;
    for (const auto v : out) {
        const float f = static_cast<float>(v);
        if (!std::isfinite(f)) all_finite = false;
        sum_abs += std::fabs(f);
        max_abs = std::max(max_abs, static_cast<double>(std::fabs(f)));
    }
    std::cout << "  forward(B=16,P=2) ms=" << std::setprecision(1) << fwd_ms
              << " mean_abs=" << (sum_abs / static_cast<double>(out.size()))
              << " max_abs=" << max_abs << "\n";
    check(all_finite, "real draft ForwardBlock outputs finite");
    check(sum_abs / static_cast<double>(out.size()) > 1e-6, "real draft ForwardBlock outputs non-trivial");

    // Selector hidden projection + greedy walk on real codebooks (host path, proposals=15).
    const int proposals = cfg.num_proposals();
    const int K = cfg.selector_top_k;
    std::vector<int32_t> cand_ids_h(static_cast<size_t>(proposals) * K);
    std::vector<float> unary_h(static_cast<size_t>(proposals) * K);
    std::uniform_int_distribution<int32_t> vd(0, cfg.vocab_size - 1);
    for (size_t i = 0; i < cand_ids_h.size(); ++i) {
        cand_ids_h[i] = vd(rng);
        unary_h[i] = static_cast<float>(i % 7) * 0.1f;
    }
    Tensor cand_dev = Tensor::allocate(ctx, {proposals, K}, aila::DType::s32);
    ctx.memcpy_h2d(cand_dev.data(), cand_ids_h.data(), cand_ids_h.size() * sizeof(int32_t));
    Tensor unary_dev = Tensor::allocate(ctx, {proposals, K}, aila::DType::f32);
    ctx.memcpy_h2d(unary_dev.data(), unary_h.data(), unary_h.size() * sizeof(float));
    std::vector<int32_t> toks;
    draft.SelectTokensFromTopK(ctx, hidden.data_as<bf16>() + H, cand_dev.data_as<int32_t>(),
                               unary_dev.data_as<float>(), cand_ids_h[0], toks);
    bool toks_ok = (static_cast<int>(toks.size()) == proposals);
    for (int t : toks) toks_ok = toks_ok && t >= 0 && t < cfg.vocab_size;
    check(toks_ok, "real draft CandidateSelector greedy returns 15 in-vocab tokens");
}

std::string resolve_tiny_dir() {
    if (!g_tiny_dir_arg.empty()) return g_tiny_dir_arg;
    if (const char* env = std::getenv("AILA_DFLASH2_TINY_DIR")) {
        if (*env) return env;
    }
    std::vector<fs::path> cands;
    if (const char* env = std::getenv("AILA_DFLASH2_RESEARCH_DIR")) {
        if (*env) cands.emplace_back(fs::path(env) / "tiny_muse");
    }
    cands.emplace_back("../../_research/mg15_dflash/tiny_muse");
    cands.emplace_back("../_research/mg15_dflash/tiny_muse");
    cands.emplace_back("_research/mg15_dflash/tiny_muse");
    std::error_code ec;
    for (const auto& c : cands) {
        if (fs::exists(c / "config.json", ec)) return c.string();
    }
    return cands.back().string();
}

} // namespace

int main(int argc, char** argv) {
    std::string golden_model_dir;
    std::string golden_file;
    bool golden_mode = false;
    bool skip_real = false;
    GoldenOptions gopt;
    gopt.check_extra = true;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--tiny-dir" && i + 1 < argc) {
            g_tiny_dir_arg = argv[++i];
        } else if (a == "--muse-dir" && i + 1 < argc) {
            g_muse_dir_arg = argv[++i];
        } else if (a == "--skip-real") {
            skip_real = true;
        } else if (a == "--golden-check" && i + 2 < argc) {
            golden_mode = true;
            golden_model_dir = argv[++i];
            golden_file = argv[++i];
        } else if (a == "--quant" && i + 1 < argc) {
            gopt.quant = aila::ParseDFlash2QuantMode(argv[++i]);
        } else if (a == "--gpu-codebooks") {
            gopt.codebooks_on_host = false;
        } else if (a == "--f32-scales") {
            gopt.bf16_scales = false;
        } else if (a == "--no-extra") {
            gopt.check_extra = false;
        } else if (a == "--help") {
            std::cout << "AilaDFlash2MuseGlimmerTests [--tiny-dir DIR] [--muse-dir DIR] [--skip-real]\n"
                         "  --golden-check <model_dir> <golden_io.safetensors> [--quant q0|q1|q2|q3]\n"
                         "                  [--gpu-codebooks] [--f32-scales] [--no-extra]\n";
            return 0;
        } else {
            std::cerr << "Unknown argument: " << a << "\n";
            return 2;
        }
    }

    Context ctx;

    try {
    if (golden_mode) {
        run_golden_check(ctx, fs::path(golden_model_dir).filename().string(),
                         golden_model_dir, golden_file, gopt);
        if (g_failures > 0) {
            std::cerr << "\nGolden check FAILED with " << g_failures << " failure(s).\n";
            return 1;
        }
        std::cout << "\nGolden check PASSED.\n";
        return 0;
    }

    const std::string tiny_dir = resolve_tiny_dir();
    test_config_parse(tiny_dir);
    const std::string tiny_golden = (fs::path(tiny_dir) / "golden_io.safetensors").string();
    std::error_code ec;
    if (fs::exists(tiny_golden, ec)) {
        GoldenOptions tiny_opt;
        tiny_opt.quant = aila::DFlash2QuantMode::BF16;
        tiny_opt.codebooks_on_host = true;
        tiny_opt.check_extra = true;
        run_golden_check(ctx, "tiny Muse-like (Q0/BF16)", tiny_dir, tiny_golden, tiny_opt);
    } else {
        std::cout << "[SKIP] Tiny Muse fixture golden missing: " << tiny_golden << "\n";
        g_skipped = true;
    }

    if (!skip_real) {
        test_real_muse_draft(ctx, resolve_muse_dir());
    }

    if (g_failures > 0) {
        std::cerr << "\nDFlash2MuseGlimmerTests FAILED with " << g_failures << " failure(s).\n";
        return 1;
    }
    if (g_skipped) {
        std::cout << "\nDFlash2MuseGlimmerTests: required fixtures/models missing (SKIP 77).\n";
        return 77;
    }
    std::cout << "\nALL DFlash2MuseGlimmerTests PASSED!\n";
    return 0;
    } catch (const std::exception& e) {
        std::cerr << "\nFATAL exception: " << e.what() << "\n";
        return 1;
    } catch (...) {
        std::cerr << "\nFATAL unknown exception\n";
        return 1;
    }
}
