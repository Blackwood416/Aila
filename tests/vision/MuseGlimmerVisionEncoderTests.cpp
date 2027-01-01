// Parity and behaviour tests for aila::vision::MuseGlimmerVisionEncoder.
//
// Fixtures live outside the repository in _research/mg15_vision (built by
// make_fixture.py + vision_ref.py there):
//   tiny/            root config + BF16 vision weights (hidden 64, 4 layers,
//                    [window, window, window, full], patch 4, temporal 2, merge 2,
//                    adapter 256->96->96, projection 96->128)
//   golden_vision.json  input RGB image + fp32 numpy reference captures
//   tiny_windowonly/  all-window variant used for the local-attention isolation check
//   tiny_resize/      window-only variant with processor_config.json max_image_tokens=64;
//                     golden_vision_resize.json holds a 200x120 -> 32x32 letterboxed
//                     (content 32x20 at y offset 4) Lanczos-3 downscale golden
//   Real-model smoke: env AILA_MUSEGLIMMER_VISION_REAL_DIR (default
//   T:\models\meta-models\Muse-Glimmer-1.5-30B-BNB-NF4); skipped when config.json is absent.
//
// The test exits with 77 (ctest SKIP) when the fixture directory or a GPU is absent.
// Env overrides: AILA_MUSEGLIMMER_VISION_MODEL (tiny dir), AILA_MUSEGLIMMER_VISION_GOLDEN,
// AILA_MUSEGLIMMER_VISION_WINDOW_MODEL (tiny_windowonly dir).

#include "vision/MuseGlimmerVisionEncoder.hpp"

#include "core/Context.hpp"
#include "utils/ModelSpec.hpp"
#include "utils/SafeTensors.hpp"

#include "simdjson.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

using aila::vision::MuseGlimmerVisionCapture;
using aila::vision::MuseGlimmerVisionEncoder;
using bf16 = sycl::ext::oneapi::bfloat16;

int g_failures = 0;

void check(bool condition, const std::string& what) {
    if (!condition) {
        ++g_failures;
        std::cerr << "[FAIL] " << what << "\n";
    } else {
        std::cout << "[ ok ] " << what << "\n";
    }
}

std::string read_text(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in.is_open()) return "";
    return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

std::string env_or_empty(const char* name) {
    const char* v = std::getenv(name);
    return v ? std::string(v) : std::string();
}

std::filesystem::path find_fixture_root() {
    const std::string env = env_or_empty("AILA_MUSEGLIMMER_VISION_MODEL");
    if (!env.empty()) {
        std::filesystem::path p(env);
        if (std::filesystem::exists(p / "config.json")) return p.parent_path();
    }
    std::vector<std::filesystem::path> candidates;
    std::error_code ec;
    const auto cwd = std::filesystem::current_path(ec);
    for (const char* rel : {"_research/mg15_vision", "../_research/mg15_vision",
                            "../../_research/mg15_vision", "../../../_research/mg15_vision",
                            "../../../../_research/mg15_vision"}) {
        candidates.push_back(cwd / rel);
    }
    candidates.emplace_back("C:/aila/_research/mg15_vision");
    for (const auto& c : candidates) {
        if (std::filesystem::exists(c / "tiny" / "config.json") &&
            std::filesystem::exists(c / "golden_vision.json")) {
            return c;
        }
    }
    return {};
}

std::vector<uint8_t> base64_decode(const std::string& in) {
    static const int8_t kInvalid = -1;
    int8_t table[256];
    std::fill(std::begin(table), std::end(table), kInvalid);
    const char* alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    for (int i = 0; i < 64; ++i) table[static_cast<uint8_t>(alphabet[i])] = static_cast<int8_t>(i);
    std::vector<uint8_t> out;
    out.reserve(in.size() * 3 / 4);
    int acc = 0;
    int bits = 0;
    for (char ch : in) {
        const int8_t v = table[static_cast<uint8_t>(ch)];
        if (v < 0) continue;
        acc = (acc << 6) | v;
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(static_cast<uint8_t>((acc >> bits) & 0xFF));
        }
    }
    return out;
}

struct Stats {
    double max_abs_diff = 0.0;
    double cosine = 0.0;
    double rel_l2 = 0.0;
    double golden_absmax = 0.0;
};

Stats compare(const float* got, const std::vector<double>& want, int64_t n) {
    Stats s;
    if (n <= 0) return s;
    double dot = 0.0;
    double ng = 0.0;
    double nw = 0.0;
    double diff_sq = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        const double g = got[i];
        const double w = want[static_cast<size_t>(i)];
        const double d = std::fabs(g - w);
        if (d > s.max_abs_diff) s.max_abs_diff = d;
        if (std::fabs(w) > s.golden_absmax) s.golden_absmax = std::fabs(w);
        dot += g * w;
        ng += g * g;
        nw += w * w;
        diff_sq += d * d;
    }
    s.cosine = (ng > 0.0 && nw > 0.0) ? dot / std::sqrt(ng * nw) : 1.0;
    s.rel_l2 = nw > 0.0 ? std::sqrt(diff_sq / nw) : 0.0;
    return s;
}

struct GoldenCapture {
    std::vector<int64_t> shape;
    std::vector<double> data;
};

struct Golden {
    int width = 0;
    int height = 0;
    std::vector<uint8_t> rgb;
    int token_count = 0;
    int output_hidden_size = 0;
    std::vector<std::string> order;
    std::vector<GoldenCapture> captures;
};

bool parse_golden(const std::filesystem::path& path, Golden& out, std::string& err) {
    const std::string text = read_text(path);
    if (text.empty()) {
        err = "golden file is empty: " + path.string();
        return false;
    }
    try {
        simdjson::dom::parser parser;
        simdjson::dom::element root = parser.parse(text);
        simdjson::dom::element img;
        if (root.at_key("image").get(img) != simdjson::SUCCESS) {
            err = "golden: missing image";
            return false;
        }
        int64_t w = 0;
        int64_t h = 0;
        std::string_view b64;
        (void)img.at_key("width").get(w);
        (void)img.at_key("height").get(h);
        if (img.at_key("rgb_base64").get(b64) != simdjson::SUCCESS) {
            err = "golden: missing rgb_base64";
            return false;
        }
        out.width = static_cast<int>(w);
        out.height = static_cast<int>(h);
        out.rgb = base64_decode(std::string(b64));
        int64_t tokens = 0;
        int64_t hidden = 0;
        (void)root.at_key("token_count").get(tokens);
        (void)root.at_key("output_hidden_size").get(hidden);
        out.token_count = static_cast<int>(tokens);
        out.output_hidden_size = static_cast<int>(hidden);
        simdjson::dom::element caps;
        if (root.at_key("captures").get(caps) != simdjson::SUCCESS) {
            err = "golden: missing captures";
            return false;
        }
        for (auto field : caps.get_object()) {
            GoldenCapture cap;
            simdjson::dom::element shape;
            simdjson::dom::element data;
            if (field.value.at_key("shape").get(shape) != simdjson::SUCCESS ||
                field.value.at_key("data").get(data) != simdjson::SUCCESS) {
                err = "golden: bad capture " + std::string(field.key);
                return false;
            }
            for (auto d : shape.get_array()) {
                int64_t dim = 0;
                if (d.get_int64().get(dim) == simdjson::SUCCESS) cap.shape.push_back(dim);
            }
            for (auto v : data.get_array()) {
                double dv = 0.0;
                if (v.get_double().get(dv) == simdjson::SUCCESS) cap.data.push_back(dv);
            }
            out.order.emplace_back(field.key);
            out.captures.push_back(std::move(cap));
        }
    } catch (const std::exception& e) {
        err = std::string("golden parse failed: ") + e.what();
        return false;
    }
    return !out.captures.empty();
}

const GoldenCapture* find_capture(const Golden& g, const std::string& name) {
    for (size_t i = 0; i < g.order.size(); ++i) {
        if (g.order[i] == name) return &g.captures[i];
    }
    return nullptr;
}

void report_capture(const std::string& name, const float* got, const GoldenCapture& want) {
    const int64_t n = static_cast<int64_t>(want.data.size());
    const Stats s = compare(got, want.data, n);
    std::cout << "  " << name << ": max_abs_diff=" << s.max_abs_diff
              << " rel_l2=" << s.rel_l2 << " cosine=" << s.cosine
              << " golden_absmax=" << s.golden_absmax << "\n";
    // Tightened to the observed bf16 noise floor: cosine >= 0.9995 and max_abs diff
    // <= 2% of the golden capture's absmax. Measured worst values (A770, tiny golden):
    //   cos min 0.999959 (projection/final), max_abs max 0.0698 (layer_3 = 0.86% of
    //   absmax); tiny_resize Lanczos-3 golden: cos min 0.999952, max_abs max 0.0598
    //   (final = 1.85% of absmax). Final embedding threshold: cos >= 0.9995 and
    //   max_abs <= 0.08 (measured 0.0302 tiny / 0.0598 resize).
    const double diff_limit = 0.02 * s.golden_absmax;
    const bool ok = s.cosine >= 0.9995 && s.max_abs_diff <= diff_limit;
    check(ok, "capture " + name + " within bf16 tolerance (cos>=0.9995, max_abs<=2% of absmax)");
}

std::vector<uint8_t> make_image(int width, int height, uint32_t seed) {
    std::vector<uint8_t> rgb(static_cast<size_t>(width) * height * 3);
    uint32_t state = seed;
    auto next = [&state]() {
        state = state * 1664525u + 1013904223u;
        return static_cast<float>((state >> 8) & 0xFFFF) / 65535.0f;
    };
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            for (int c = 0; c < 3; ++c) {
                const float base = 127.5f + 80.0f * std::sin(0.4f * x + 0.7f * (c + 1)) *
                                               std::cos(0.3f * y + 0.2f * c);
                const float v = base + 30.0f * next();
                rgb[(static_cast<size_t>(y) * width + x) * 3 + c] =
                    static_cast<uint8_t>(std::min(255.0f, std::max(0.0f, std::round(v))));
            }
        }
    }
    return rgb;
}

void test_tiny_parity(Context& ctx, const std::filesystem::path& root) {
    const std::filesystem::path dir = root / "tiny";
    const std::filesystem::path golden_path = root / "golden_vision.json";
    Golden golden;
    std::string err;
    if (!parse_golden(golden_path, golden, err)) {
        check(false, "parse golden_vision.json: " + err);
        return;
    }

    ModelSpec spec;
    if (!aila::modelspec::load_from_dir(dir.string(), spec, &err)) {
        check(false, "ModelSpec::load_from_dir(tiny): " + err);
        return;
    }
    check(spec.family == ModelFamily::MuseGlimmer, "tiny config parses as ModelFamily::MuseGlimmer");
    check(spec.vision.enabled && spec.vision.depth == 4 && spec.vision.hidden_size == 64 &&
              spec.vision.num_heads == 2 && spec.vision.patch_size == 4 &&
              spec.vision.temporal_patch_size == 2 && spec.vision.spatial_merge_size == 2,
          "vision_config dims parsed from config.json");
    check(spec.vision.is_window_layer(0) && spec.vision.is_window_layer(1) &&
              spec.vision.is_window_layer(2) && !spec.vision.is_window_layer(3),
          "layer_types [window, window, window, full] parsed");

    ModelWeights weights = LoadModelWeightsFromDir(dir.string(), ctx);
    MuseGlimmerVisionEncoder encoder;
    if (!encoder.load(ctx, weights, spec, dir.string(), &err)) {
        check(false, "encoder.load(tiny): " + err);
        return;
    }
    check(encoder.ready(), "encoder ready after load");
    check(encoder.output_hidden_size() == golden.output_hidden_size,
          "output_hidden_size matches text hidden size (" +
              std::to_string(encoder.output_hidden_size()) + ")");
    check(encoder.vision_hidden_size() == 256, "vision hidden size is hidden*merge^2 = 256");
    check(encoder.depth() == 4, "depth == 4");
    check(encoder.is_window_layer(0) && !encoder.is_window_layer(3),
          "encoder mirrors window/full layer pattern");

    // Preprocessing geometry on the tiny config (align = patch*merge = 8).
    check(encoder.num_image_tokens(32, 32) == 16, "num_image_tokens(32x32) == 16 (4x4 merged)");
    check(encoder.num_image_tokens(256, 256) == 1024,
          "num_image_tokens(256x256) == 1024 (32x32 aligned blocks -> 64x64 patches -> 32x32 merged)");
    check(encoder.num_image_tokens(512, 512) == 4096,
          "num_image_tokens(512x512) == 4096 (64x64 aligned blocks hit the 4096 token cap exactly)");

    std::vector<bf16> out;
    int tokens = 0;
    int grid_h = 0;
    int grid_w = 0;
    MuseGlimmerVisionCapture cap;
    cap.enabled = true;
    if (!encoder.forward(golden.rgb.data(), golden.width, golden.height, out, &tokens, &grid_h, &grid_w,
                         &cap, &err)) {
        check(false, "forward(tiny): " + err);
        return;
    }
    check(tokens == golden.token_count && grid_h == 4 && grid_w == 4,
          "forward returned " + std::to_string(tokens) + " tokens on a " + std::to_string(grid_w) + "x" +
              std::to_string(grid_h) + " merged grid");
    check(static_cast<int>(out.size()) == tokens * encoder.output_hidden_size(),
          "embedding buffer is [tokens, output_hidden_size]");

    std::cout << "-- tiny fixture parity --\n";
    auto check_named = [&](const std::string& name, const std::vector<float>& got) {
        const GoldenCapture* want = find_capture(golden, name);
        if (!want) {
            check(false, "golden capture missing: " + name);
            return;
        }
        const int64_t expected = static_cast<int64_t>(got.size());
        if (static_cast<int64_t>(want->data.size()) != expected) {
            check(false, "capture " + name + " size mismatch: got " + std::to_string(expected) +
                             ", golden " + std::to_string(want->data.size()));
            return;
        }
        report_capture(name, got.data(), *want);
    };

    check_named("patch_embed", cap.patch_embed);
    check_named("ln_pre", cap.ln_pre);
    const int per_layer = cap.patch_tokens * 64;
    for (int i = 0; i < encoder.depth(); ++i) {
        std::vector<float> layer(cap.layer_out.begin() + static_cast<size_t>(i) * per_layer,
                                 cap.layer_out.begin() + static_cast<size_t>(i + 1) * per_layer);
        check_named("layer_" + std::to_string(i), layer);
    }
    check_named("ln_post", cap.ln_post);
    check_named("merged", cap.merged);
    check_named("adapter_fc1_gelu", cap.adapter_fc1_gelu);
    check_named("adapter_fc2_gelu", cap.adapter_fc2_gelu);
    check_named("projection", cap.projection);
    check_named("final", cap.final_out);

    // Final bf16 embedding vs the fp32 golden final capture.
    const GoldenCapture* want_final = find_capture(golden, "final");
    check(want_final != nullptr, "golden final capture present");
    if (want_final) {
        std::vector<float> got(out.size());
        for (size_t i = 0; i < out.size(); ++i) got[i] = static_cast<float>(out[i]);
        const Stats s = compare(got.data(), want_final->data, static_cast<int64_t>(got.size()));
        std::cout << "  final(bf16 out): max_abs_diff=" << s.max_abs_diff << " rel_l2=" << s.rel_l2
                  << " cosine=" << s.cosine << "\n";
        check(s.cosine >= 0.9995 && s.max_abs_diff <= 0.08,
              "final bf16 embeddings match golden (cos>=0.9995, max_abs<=0.08)");
    }

    // Timed repeats on the tiny fixture (plan is cached; report ms/forward and ms/layer).
    {
        double total_ms = 0.0;
        const int repeats = 5;
        for (int r = 0; r < repeats; ++r) {
            std::vector<bf16> tmp;
            const auto t0 = std::chrono::steady_clock::now();
            const bool ok = encoder.forward(golden.rgb.data(), golden.width, golden.height, tmp,
                                            &tokens, &grid_h, &grid_w, &err);
            const auto t1 = std::chrono::steady_clock::now();
            if (!ok) {
                check(false, "timed tiny forward failed: " + err);
                total_ms = 0.0;
                break;
            }
            total_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
        }
        if (total_ms > 0.0) {
            std::cout << "[time] tiny 32x32 (16 tokens, 4 layers): " << (total_ms / repeats)
                      << " ms/forward, " << (total_ms / repeats / encoder.depth())
                      << " ms/layer (incl. host preprocessing + weights read)\n";
        }
    }

    // Determinism: a second run must reproduce the same embeddings bitwise.
    std::vector<bf16> out2;
    if (encoder.forward(golden.rgb.data(), golden.width, golden.height, out2, &tokens, &grid_h, &grid_w,
                        &err)) {
        bool same = out2.size() == out.size();
        for (size_t i = 0; same && i < out.size(); ++i) {
            same = static_cast<float>(out2[i]) == static_cast<float>(out[i]);
        }
        check(same, "repeat forward is bitwise deterministic");
    } else {
        check(false, "repeat forward failed: " + err);
    }

    encoder.release();
    check(!encoder.ready(), "release() clears the loaded state");

    // Multi-window smoke: 64x64 -> 16x16 patches -> 8x8 merged tokens, 4x4 patch windows
    // (16 windows), exercising the window segments and the full-attention layer at scale.
    MuseGlimmerVisionEncoder fresh;
    if (!fresh.load(ctx, weights, spec, dir.string(), &err)) {
        check(false, "encoder.load(tiny, second instance): " + err);
        return;
    }
    const std::vector<uint8_t> big = make_image(64, 64, 77u);
    std::vector<bf16> big_out;
    int big_tokens = 0;
    int big_gh = 0;
    int big_gw = 0;
    const bool big_ok = fresh.forward(big.data(), 64, 64, big_out, &big_tokens, &big_gh, &big_gw, &err);
    check(big_ok, "forward(64x64, 16 windows) succeeded" + (big_ok ? std::string() : (": " + err)));
    if (big_ok) {
        check(big_tokens == 64 && big_gh == 8 && big_gw == 8, "64x64 image yields 8x8 merged tokens");
        bool finite = true;
        double max_abs = 0.0;
        for (auto v : big_out) {
            const float f = static_cast<float>(v);
            if (!std::isfinite(f)) finite = false;
            max_abs = std::max(max_abs, static_cast<double>(std::fabs(f)));
        }
        check(finite && max_abs < 20.0, "64x64 embeddings are finite and bounded");
    }
}

// All-window tiny model: perturbing pixels inside one window must leave every other
// window's merged token untouched, which is what window_attention guarantees (a global
// layer would mix the perturbation into every token).
void test_window_isolation(Context& ctx, const std::filesystem::path& root) {
    const std::string env = env_or_empty("AILA_MUSEGLIMMER_VISION_WINDOW_MODEL");
    const std::filesystem::path dir = env.empty() ? (root / "tiny_windowonly") : std::filesystem::path(env);
    if (!std::filesystem::exists(dir / "config.json")) {
        std::cout << "[skip] tiny_windowonly fixture not present\n";
        return;
    }
    std::string err;
    ModelSpec spec;
    if (!aila::modelspec::load_from_dir(dir.string(), spec, &err)) {
        check(false, "ModelSpec::load_from_dir(tiny_windowonly): " + err);
        return;
    }
    check(spec.vision.depth == 2 && spec.vision.is_window_layer(0) && spec.vision.is_window_layer(1),
          "tiny_windowonly has two window_attention layers");
    ModelWeights weights = LoadModelWeightsFromDir(dir.string(), ctx);
    MuseGlimmerVisionEncoder encoder;
    if (!encoder.load(ctx, weights, spec, dir.string(), &err)) {
        check(false, "encoder.load(tiny_windowonly): " + err);
        return;
    }
    // patch 2, merge 2, pos_emb_height 2 patches -> 8x8 image = 4x4 patches = 2x2 windows,
    // 2x2 merged tokens; window (0,0) covers pixels [0,4) x [0,4).
    const int w = 8;
    const int h = 8;
    std::vector<uint8_t> img = make_image(w, h, 1234u);
    std::vector<bf16> base;
    int tokens = 0;
    int gh = 0;
    int gw = 0;
    if (!encoder.forward(img.data(), w, h, base, &tokens, &gh, &gw, &err)) {
        check(false, "forward(tiny_windowonly base): " + err);
        return;
    }
    check(tokens == 4 && gh == 2 && gw == 2, "window fixture produces 2x2 merged tokens");
    std::vector<uint8_t> perturbed = img;
    for (int y = 0; y < 4; ++y) {
        for (int x = 0; x < 4; ++x) {
            for (int c = 0; c < 3; ++c) {
                perturbed[(static_cast<size_t>(y) * w + x) * 3 + c] = static_cast<uint8_t>(255 - img[(static_cast<size_t>(y) * w + x) * 3 + c]);
            }
        }
    }
    std::vector<bf16> moved;
    if (!encoder.forward(perturbed.data(), w, h, moved, &tokens, &gh, &gw, &err)) {
        check(false, "forward(tiny_windowonly perturbed): " + err);
        return;
    }
    const int hidden = encoder.output_hidden_size();
    auto token_differs = [&](int token) {
        for (int d = 0; d < hidden; ++d) {
            const size_t idx = static_cast<size_t>(token) * hidden + d;
            if (static_cast<float>(moved[idx]) != static_cast<float>(base[idx])) return true;
        }
        return false;
    };
    check(token_differs(0), "window (0,0) token changes when pixels inside that window change");
    check(!token_differs(1) && !token_differs(2) && !token_differs(3),
          "tokens of the other three windows are unchanged (window attention is local)");
}

// Direct unit checks of the public Lanczos-3 resampler.
void test_lanczos3_resampler() {
    using aila::vision::resize_rgb_lanczos3;
    // Same dimensions are a pass-through.
    std::vector<uint8_t> same_src(10 * 7 * 3);
    for (size_t i = 0; i < same_src.size(); ++i) same_src[i] = static_cast<uint8_t>((i * 37) % 256);
    std::vector<uint8_t> dst;
    resize_rgb_lanczos3(same_src.data(), 10, 7, 10, 7, dst);
    check(dst == same_src, "Lanczos-3: same-size resize is an exact copy");

    // Constant image stays constant under heavy downscale (weights normalized).
    std::vector<uint8_t> flat(200 * 120 * 3, 137);
    resize_rgb_lanczos3(flat.data(), 200, 120, 32, 20, dst);
    int max_dev = 0;
    bool const_ok = dst.size() == static_cast<size_t>(32) * 20 * 3;
    for (uint8_t v : dst) max_dev = std::max(max_dev, std::abs(static_cast<int>(v) - 137));
    check(const_ok && max_dev == 0,
          "Lanczos-3: constant 137 downscaled 200x120 -> 32x20 stays 137 (max deviation " +
              std::to_string(max_dev) + ")");

    // Upscale keeps a constant image constant too.
    std::vector<uint8_t> small_flat(5 * 4 * 3, 42);
    resize_rgb_lanczos3(small_flat.data(), 5, 4, 20, 16, dst);
    int max_dev_up = 0;
    for (uint8_t v : dst) max_dev_up = std::max(max_dev_up, std::abs(static_cast<int>(v) - 42));
    check(dst.size() == static_cast<size_t>(20) * 16 * 3 && max_dev_up == 0,
          "Lanczos-3: constant 42 upscaled 5x4 -> 20x16 stays 42 (max deviation " +
              std::to_string(max_dev_up) + ")");

    // Antialias check: 1-pixel 0/255 vertical stripes downscaled 200 -> 32 (6.25x) must
    // average out to ~127.5; a non-antialiased filter would alias to near 0/255.
    std::vector<uint8_t> stripes(200 * 120 * 3);
    for (int y = 0; y < 120; ++y) {
        for (int x = 0; x < 200; ++x) {
            const uint8_t v = (x % 2 == 0) ? 0 : 255;
            for (int c = 0; c < 3; ++c) stripes[(static_cast<size_t>(y) * 200 + x) * 3 + c] = v;
        }
    }
    resize_rgb_lanczos3(stripes.data(), 200, 120, 32, 20, dst);
    int mn = 255, mx = 0;
    for (uint8_t v : dst) {
        mn = std::min(mn, static_cast<int>(v));
        mx = std::max(mx, static_cast<int>(v));
    }
    std::cout << "  Lanczos-3 stripes 200->32 range: [" << mn << ", " << mx << "]\n";
    check(mn >= 96 && mx <= 159,
          "Lanczos-3: antialias averages 1px 0/255 stripes to ~127.5 (range [" +
              std::to_string(mn) + ", " + std::to_string(mx) + "])");

    // Smooth horizontal gradient downscaled stays monotonic and keeps the endpoints.
    std::vector<uint8_t> grad(200 * 4 * 3);
    for (int y = 0; y < 4; ++y) {
        for (int x = 0; x < 200; ++x) {
            const uint8_t v = static_cast<uint8_t>(std::lround(x * 255.0 / 199.0));
            for (int c = 0; c < 3; ++c) grad[(static_cast<size_t>(y) * 200 + x) * 3 + c] = v;
        }
    }
    resize_rgb_lanczos3(grad.data(), 200, 4, 40, 4, dst);
    bool mono = true;
    for (int y = 0; y < 4; ++y) {
        for (int x = 1; x < 40; ++x) {
            const int prev = dst[(static_cast<size_t>(y) * 40 + x - 1) * 3 + 1];
            const int cur = dst[(static_cast<size_t>(y) * 40 + x) * 3 + 1];
            if (cur + 1 < prev) mono = false;
        }
    }
    const int first = dst[1];
    const int last = dst[(static_cast<size_t>(39)) * 3 + 1];
    check(mono && first <= 8 && last >= 247,
          "Lanczos-3: gradient downscaled 200 -> 40 stays monotonic, endpoints " +
              std::to_string(first) + ".." + std::to_string(last));
}

void test_resize_parity(Context& ctx, const std::filesystem::path& root) {
    const std::filesystem::path dir = root / "tiny_resize";
    const std::filesystem::path golden_path = root / "golden_vision_resize.json";
    if (!std::filesystem::exists(dir / "config.json") ||
        !std::filesystem::exists(golden_path)) {
        std::cout << "[skip] tiny_resize fixture / golden_vision_resize.json not present\n";
        return;
    }
    Golden golden;
    std::string err;
    if (!parse_golden(golden_path, golden, err)) {
        check(false, "parse golden_vision_resize.json: " + err);
        return;
    }
    ModelSpec spec;
    if (!aila::modelspec::load_from_dir(dir.string(), spec, &err)) {
        check(false, "ModelSpec::load_from_dir(tiny_resize): " + err);
        return;
    }
    ModelWeights weights = LoadModelWeightsFromDir(dir.string(), ctx);
    MuseGlimmerVisionEncoder encoder;
    if (!encoder.load(ctx, weights, spec, dir.string(), &err)) {
        check(false, "encoder.load(tiny_resize): " + err);
        return;
    }
    // processor_config.json max_image_tokens=64 -> square block cap 8x8.
    check(encoder.num_image_tokens(golden.width, golden.height) == 64,
          "num_image_tokens(200x120, cap 64) == 64");
    check(encoder.num_image_tokens(256, 256) == 64,
          "num_image_tokens(256x256, cap 64) clamps to the 8x8 merged-token square cap");
    aila::vision::MuseGlimmerImageGrid grid;
    const bool grid_ok = encoder.image_grid(golden.width, golden.height, &grid);
    check(grid_ok && grid.canvas_w == 32 && grid.canvas_h == 32 && grid.content_w == 32 &&
              grid.content_h == 20 && grid.offset_x == 0 && grid.offset_y == 4 &&
              grid.grid == 8 && grid.tokens == 64,
          "image_grid(200x120): 32x32 square canvas, content 32x20 at (0,4), 8x8 merged tokens");

    std::vector<bf16> out;
    int tokens = 0, gh = 0, gw = 0;
    MuseGlimmerVisionCapture cap;
    cap.enabled = true;
    const auto t0 = std::chrono::steady_clock::now();
    if (!encoder.forward(golden.rgb.data(), golden.width, golden.height, out, &tokens, &gh, &gw,
                         &cap, &err)) {
        check(false, "forward(tiny_resize): " + err);
        return;
    }
    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t0).count();
    std::cout << "[time] tiny_resize 200x120 -> 32x32 letterbox (64 tokens, 2 layers): " << ms
              << " ms/forward (first call incl. plan build + Lanczos-3 resize)\n";
    check(tokens == golden.token_count && gh == 8 && gw == 8,
          "resize forward returned " + std::to_string(tokens) + " tokens on 8x8 grid");

    std::cout << "-- tiny_resize golden parity (Lanczos-3 + letterbox) --\n";
    auto check_named = [&](const std::string& name, const std::vector<float>& got) {
        const GoldenCapture* want = find_capture(golden, name);
        if (!want) {
            check(false, "golden capture missing: " + name);
            return;
        }
        check(static_cast<int64_t>(want->data.size()) == static_cast<int64_t>(got.size()),
              "resize capture " + name + " size matches golden");
        if (static_cast<int64_t>(want->data.size()) == static_cast<int64_t>(got.size())) {
            report_capture(name, got.data(), *want);
        }
    };
    const int hidden = spec.vision.hidden_size;
    check_named("patch_embed", cap.patch_embed);
    check_named("ln_pre", cap.ln_pre);
    const int per_layer = cap.patch_tokens * hidden;
    for (int i = 0; i < encoder.depth(); ++i) {
        std::vector<float> layer(cap.layer_out.begin() + static_cast<size_t>(i) * per_layer,
                                 cap.layer_out.begin() + static_cast<size_t>(i + 1) * per_layer);
        check_named("layer_" + std::to_string(i), layer);
    }
    check_named("ln_post", cap.ln_post);
    check_named("merged", cap.merged);
    check_named("adapter_fc1_gelu", cap.adapter_fc1_gelu);
    check_named("adapter_fc2_gelu", cap.adapter_fc2_gelu);
    check_named("projection", cap.projection);
    check_named("final", cap.final_out);
    const GoldenCapture* want_final = find_capture(golden, "final");
    if (want_final) {
        std::vector<float> got(out.size());
        for (size_t i = 0; i < out.size(); ++i) got[i] = static_cast<float>(out[i]);
        const Stats s = compare(got.data(), want_final->data, static_cast<int64_t>(got.size()));
        std::cout << "  final(bf16 out): max_abs_diff=" << s.max_abs_diff << " rel_l2=" << s.rel_l2
                  << " cosine=" << s.cosine << "\n";
        check(s.cosine >= 0.9995 && s.max_abs_diff <= 0.08,
              "resize final bf16 embeddings match golden (cos>=0.9995, max_abs<=0.08)");
    }
    // Warm timed repeat (cached plan, no re-resize on the host? resize still runs per call).
    std::vector<bf16> out2;
    const auto t1 = std::chrono::steady_clock::now();
    const bool ok2 = encoder.forward(golden.rgb.data(), golden.width, golden.height, out2, &tokens,
                                     &gh, &gw, &err);
    const double ms2 = std::chrono::duration<double, std::milli>(
                           std::chrono::steady_clock::now() - t1).count();
    check(ok2 && out2.size() == out.size() && out2 == out,
          "resize forward repeat is bitwise deterministic");
    std::cout << "[time] tiny_resize warm (cached plan): " << ms2 << " ms/forward, "
              << (ms2 / encoder.depth()) << " ms/layer\n";
    encoder.release();
}

void test_non_square(Context& ctx, const std::filesystem::path& root) {
    const std::filesystem::path dir = root / "tiny";
    std::string err;
    ModelSpec spec;
    if (!aila::modelspec::load_from_dir(dir.string(), spec, &err)) {
        check(false, "ModelSpec::load_from_dir(tiny, non-square): " + err);
        return;
    }
    ModelWeights weights = LoadModelWeightsFromDir(dir.string(), ctx);
    MuseGlimmerVisionEncoder encoder;
    if (!encoder.load(ctx, weights, spec, dir.string(), &err)) {
        check(false, "encoder.load(tiny, non-square): " + err);
        return;
    }
    // 48x24 (2:1 landscape) on align 8: content 48x24, square canvas 48x48, y offset 8.
    aila::vision::MuseGlimmerImageGrid g;
    check(encoder.image_grid(48, 24, &g) && g.canvas_w == 48 && g.canvas_h == 48 &&
              g.content_w == 48 && g.content_h == 24 && g.offset_x == 0 && g.offset_y == 8 &&
              g.grid == 6 && g.tokens == 36,
          "image_grid(48x24): letterbox content 48x24 on 48x48 canvas at (0,8), 6x6 tokens");
    check(encoder.num_image_tokens(48, 24) == 36, "num_image_tokens(48x24) == 36");
    check(encoder.num_image_tokens(24, 48) == 36 &&
              encoder.num_image_tokens(100, 50) == encoder.num_image_tokens(50, 100),
          "landscape/portrait pairs map to the same square token count");

    const std::vector<uint8_t> img = make_image(48, 24, 4242u);
    std::vector<bf16> out;
    int tokens = 0, gh = 0, gw = 0;
    if (!encoder.forward(img.data(), 48, 24, out, &tokens, &gh, &gw, &err)) {
        check(false, "forward(48x24): " + err);
        return;
    }
    check(tokens == 36 && gh == 6 && gw == 6, "48x24 forward yields 36 tokens on a square 6x6 grid");
    bool finite = true;
    double max_abs = 0.0;
    for (auto v : out) {
        const float f = static_cast<float>(v);
        if (!std::isfinite(f)) finite = false;
        max_abs = std::max(max_abs, static_cast<double>(std::fabs(f)));
    }
    check(finite && max_abs > 0.0 && max_abs < 100.0,
          "48x24 letterboxed embeddings finite and bounded (max_abs=" + std::to_string(max_abs) + ")");
    // Portrait 24x48 uses the same square canvas: token count and grid must agree.
    std::vector<bf16> out_portrait;
    check(encoder.forward(make_image(24, 48, 4243u).data(), 24, 48, out_portrait, &tokens, &gh,
                          &gw, &err) &&
              tokens == 36 && gh == 6 && gw == 6,
          "24x48 portrait forward yields the same 6x6 token grid");
    // Determinism.
    std::vector<bf16> out2;
    check(encoder.forward(img.data(), 48, 24, out2, &tokens, &gh, &gw, &err) && out2 == out,
          "48x24 letterboxed forward is bitwise deterministic");

    // 100x75 -> content 96x72 on a 96x96 canvas (x offset 0, y offset 8).
    check(encoder.image_grid(100, 75, &g) && g.canvas_w == 96 && g.content_w == 96 &&
              g.content_h == 72 && g.offset_y == 8 && g.grid == 12,
          "image_grid(100x75): content 96x72 on 96x96 canvas at (0,8), 12x12 blocks");
    // Below one alignment block: both axes clamp to the 1-block minimum canvas (8x8).
    check(encoder.image_grid(3, 2, &g) && g.canvas_w == 8 && g.grid == 1,
          "tiny image (3x2) clamps to a single alignment block");
    encoder.release();
}

void test_config_validation(Context& ctx, const std::filesystem::path& root) {
    const std::filesystem::path tiny = root / "tiny";
    const std::string base_cfg = read_text(tiny / "config.json");
    if (base_cfg.empty()) {
        check(false, "cannot read tiny config.json for validation test");
        return;
    }
    const std::filesystem::path tmp =
        std::filesystem::temp_directory_path() / "aila_mg15_vision_cfg_validation";
    std::error_code ec;
    std::filesystem::remove_all(tmp, ec);
    std::filesystem::create_directories(tmp, ec);
    ModelWeights empty_weights;
    auto expect_load_fails = [&](const std::string& cfg_text, const std::string& proc_text,
                                 const std::string& needle, const std::string& what) {
        std::ofstream(tmp / "config.json", std::ios::binary) << cfg_text;
        std::filesystem::remove(tmp / "processor_config.json", ec);
        if (!proc_text.empty()) {
            std::ofstream(tmp / "processor_config.json", std::ios::binary) << proc_text;
        }
        std::string err;
        ModelSpec spec;
        if (!aila::modelspec::load_from_dir(tmp.string(), spec, &err)) {
            check(false, what + ": ModelSpec load failed: " + err);
            return;
        }
        MuseGlimmerVisionEncoder encoder;
        const bool ok = encoder.load(ctx, empty_weights, spec, tmp.string(), &err);
        check(!ok && !encoder.ready() && err.find(needle) != std::string::npos,
              what + " rejected at load: " + err);
    };
    {
        std::string cfg = base_cfg;
        const std::string from = "\"hidden_act\": \"gelu\"";
        const size_t pos = cfg.find(from);
        if (pos == std::string::npos) {
            check(false, "tiny config.json format changed (hidden_act not found)");
        } else {
            cfg.replace(pos, from.size(), "\"hidden_act\": \"silu\"");
            expect_load_fails(cfg, "", "hidden_act", "vision_config.hidden_act=silu");
        }
    }
    {
        std::string cfg = base_cfg;
        const std::string from = "\"projector_hidden_act\": \"gelu\"";
        const size_t pos = cfg.find(from);
        if (pos == std::string::npos) {
            check(false, "tiny config.json format changed (projector_hidden_act not found)");
        } else {
            cfg.replace(pos, from.size(), "\"projector_hidden_act\": \"silu\"");
            expect_load_fails(cfg, "", "projector_hidden_act", "projector_hidden_act=silu");
        }
    }
    expect_load_fails(base_cfg, "{\"image_processor\": {\"resample\": 2}}", "resample",
                      "processor resample=2 (not LANCZOS)");
    std::filesystem::remove_all(tmp, ec);
}

// Attention perf smoke at real geometry: one window layer, head_dim 96, one head,
// 448x448 image -> 32x32 = 1024 patch tokens in a single window segment. Guards the
// tiled subgroup flash attention against the old O(L^2 * head_dim^2) fallback (which
// took seconds per layer at this geometry).
void test_attention_perf_bench(Context& ctx, const std::filesystem::path& root) {
    const std::filesystem::path dir = root / "bench_window1024";
    if (!std::filesystem::exists(dir / "config.json")) {
        std::cout << "[skip] bench_window1024 fixture not present\n";
        return;
    }
    std::string err;
    ModelSpec spec;
    if (!aila::modelspec::load_from_dir(dir.string(), spec, &err)) {
        check(false, "ModelSpec::load_from_dir(bench_window1024): " + err);
        return;
    }
    ModelWeights weights = LoadModelWeightsFromDir(dir.string(), ctx);
    MuseGlimmerVisionEncoder encoder;
    if (!encoder.load(ctx, weights, spec, dir.string(), &err)) {
        check(false, "encoder.load(bench_window1024): " + err);
        return;
    }
    aila::vision::MuseGlimmerImageGrid g;
    check(encoder.image_grid(448, 448, &g) && g.canvas_w == 448 && g.grid == 16 &&
              g.tokens == 256,
          "bench image_grid(448x448): 448x448 canvas, 16x16 merged tokens");
    const std::vector<uint8_t> img = make_image(448, 448, 991u);
    std::vector<bf16> out;
    int tokens = 0, gh = 0, gw = 0;
    if (!encoder.forward(img.data(), 448, 448, out, &tokens, &gh, &gw, &err)) {
        check(false, "bench forward(448x448): " + err);
        return;
    }
    check(tokens == 256 && gh == 16 && gw == 16, "bench forward yields 256 tokens on 16x16 grid");
    bool finite = true;
    for (auto v : out) finite = finite && std::isfinite(static_cast<float>(v));
    check(finite, "bench forward finite");
    const int repeats = 5;
    double total_ms = 0.0;
    for (int r = 0; r < repeats; ++r) {
        std::vector<bf16> tmp;
        const auto t0 = std::chrono::steady_clock::now();
        const bool ok = encoder.forward(img.data(), 448, 448, tmp, &tokens, &gh, &gw, &err);
        const auto t1 = std::chrono::steady_clock::now();
        if (!ok) {
            check(false, "bench timed forward failed: " + err);
            return;
        }
        total_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
    const double avg_ms = total_ms / repeats;
    std::cout << "[time] attention bench: 1024-token window, head_dim 96, 1 layer: " << avg_ms
              << " ms/forward (includes host patchify + tiny gemms; attention dominates)\n";
    check(avg_ms < 100.0,
          "1024-token window layer at head_dim 96 stays fast (<100 ms, measured " +
              std::to_string(avg_ms) + " ms)");
    encoder.release();
}

// Real-checkpoint smoke: loads only the vision tower + adapter + projection BF16
// weights (809 tensors, ~3.7 GB) from the 6-shard Muse-Glimmer-1.5-30B checkpoint and
// runs one 448x448 and one 1024x1024 forward on the GPU, checking token geometry,
// finiteness/scale and timing. Skipped when the checkpoint directory is absent.
void test_real_model(Context& ctx) {
    std::string dir = env_or_empty("AILA_MUSEGLIMMER_VISION_REAL_DIR");
    if (dir.empty()) dir = "T:/models/meta-models/Muse-Glimmer-1.5-30B-BNB-NF4";
    std::error_code ec;
    if (!std::filesystem::exists(std::filesystem::path(dir) / "config.json", ec)) {
        std::cout << "[skip] real Muse Glimmer checkpoint not present at " << dir << "\n";
        return;
    }
    std::string err;
    ModelSpec spec;
    if (!aila::modelspec::load_from_dir(dir, spec, &err)) {
        check(false, "ModelSpec::load_from_dir(real): " + err);
        return;
    }
    check(spec.vision.enabled && spec.vision.depth == 50 && spec.vision.hidden_size == 1536 &&
              spec.vision.num_heads == 16 && spec.vision.patch_size == 14 &&
              spec.vision.temporal_patch_size == 2 && spec.vision.spatial_merge_size == 2 &&
              spec.vision.pos_emb_height == 32 && spec.vision.pos_emb_width == 32 &&
              spec.vision.out_hidden_size == 6144 && spec.vision.projector_hidden_size == 4096,
          "real vision_config: 50 layers, hidden 1536, 16 heads, patch 14, merge 2, pos 32x32, out 6144");
    ModelWeights weights;
    try {
        weights = LoadModelWeightsLazy(dir, &ctx, /*include_visual=*/true);
    } catch (const std::exception& e) {
        check(false, std::string("LoadModelWeightsLazy(real): ") + e.what());
        return;
    }
    size_t vision_indexed = 0;
    for (const auto& name : weights.host_names()) {
        if (name.rfind("model.vision_tower.", 0) == 0 ||
            name.rfind("model.vision_adapter.", 0) == 0 ||
            name.rfind("model.vision_projection.", 0) == 0) {
            ++vision_indexed;
        }
    }
    check(vision_indexed == 809, "real checkpoint indexes 809 vision tensors (" +
                                     std::to_string(vision_indexed) + ")");
    MuseGlimmerVisionEncoder encoder;
    const auto load0 = std::chrono::steady_clock::now();
    if (!encoder.load(ctx, weights, spec, dir, &err)) {
        check(false, "real encoder.load: " + err);
        return;
    }
    const double load_ms = std::chrono::duration<double, std::milli>(
                               std::chrono::steady_clock::now() - load0).count();
    const size_t released = weights.release_unused_shards(
        {"model.vision_tower.", "model.vision_adapter.", "model.vision_projection."});
    std::cout << "[time] real vision load: " << load_ms << " ms (809 tensors, ~3.7 GB BF16); "
              << "unmapped " << released << " non-vision shards\n";
    check(encoder.ready() && encoder.depth() == 50 && encoder.output_hidden_size() == 6656,
          "real encoder ready: 50 layers, out hidden 6656");
    check(encoder.num_image_tokens(448, 448) == 256, "real num_image_tokens(448x448) == 256");
    check(encoder.num_image_tokens(1024, 1024) == 1296,
          "real num_image_tokens(1024x1024) == 1296 (36x36 merged tokens)");

    auto run_real = [&](int size, uint32_t seed, int expect_tokens, int expect_grid,
                        const char* label) {
        const std::vector<uint8_t> img = make_image(size, size, seed);
        std::vector<bf16> out;
        int tokens = 0, gh = 0, gw = 0;
        const auto t0 = std::chrono::steady_clock::now();
        const bool ok = encoder.forward(img.data(), size, size, out, &tokens, &gh, &gw, &err);
        const double ms = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - t0).count();
        check(ok, std::string(label) + " forward succeeded" + (ok ? "" : (": " + err)));
        if (!ok) return;
        check(tokens == expect_tokens && gh == expect_grid && gw == expect_grid,
              std::string(label) + " yields " + std::to_string(tokens) + " tokens on " +
                  std::to_string(gh) + "x" + std::to_string(gw) + " grid");
        bool finite = true;
        double max_abs = 0.0;
        double sum_abs = 0.0;
        for (auto v : out) {
            const float f = static_cast<float>(v);
            if (!std::isfinite(f)) finite = false;
            const double a = std::fabs(static_cast<double>(f));
            max_abs = std::max(max_abs, a);
            sum_abs += a;
        }
        const double mean_abs = out.empty() ? 0.0 : sum_abs / static_cast<double>(out.size());
        std::cout << "[time] real " << label << ": " << ms << " ms/forward (~"
                  << (ms / encoder.depth()) << " ms/layer incl. non-attention); max_abs="
                  << max_abs << " mean_abs=" << mean_abs << "\n";
        check(finite && max_abs > 1e-4 && max_abs < 1000.0 && mean_abs > 1e-3 && mean_abs < 100.0,
              std::string(label) + " embeddings finite and within sane scale (max_abs=" +
                  std::to_string(max_abs) + ", mean_abs=" + std::to_string(mean_abs) + ")");
        return; // stats printed
    };
    // Warm run (ensures plan cache warm) plus timed repeat for 448x448.
    {
        const std::vector<uint8_t> img = make_image(448, 448, 448u);
        std::vector<bf16> out1;
        int tokens = 0, gh = 0, gw = 0;
        const bool ok = encoder.forward(img.data(), 448, 448, out1, &tokens, &gh, &gw, &err);
        check(ok, "real 448x448 warm-up forward succeeded" + (ok ? "" : (": " + err)));
    }
    run_real(448, 449u, 256, 16, "448x448");
    // Determinism on the real model (repeat 448 once more).
    {
        const std::vector<uint8_t> img = make_image(448, 448, 449u);
        std::vector<bf16> a, b;
        int tokens = 0, gh = 0, gw = 0;
        const bool oka = encoder.forward(img.data(), 448, 448, a, &tokens, &gh, &gw, &err);
        const bool okb = encoder.forward(img.data(), 448, 448, b, &tokens, &gh, &gw, &err);
        check(oka && okb && a == b, "real 448x448 forward is bitwise deterministic");
    }
    run_real(1024, 1024u, 1296, 36, "1024x1024");
    encoder.release();
    check(!encoder.ready(), "real encoder release()");
}

} // namespace

int main() {
    std::cout << "Running AilaMuseGlimmerVisionEncoderTests...\n";
    const std::filesystem::path root = find_fixture_root();
    if (root.empty()) {
        std::cout << "[SKIP] Muse Glimmer vision fixture not found (set AILA_MUSEGLIMMER_VISION_MODEL)\n";
        return 77;
    }
    const std::string golden_env = env_or_empty("AILA_MUSEGLIMMER_VISION_GOLDEN");
    if (!golden_env.empty() && golden_env != (root / "golden_vision.json").string()) {
        std::cout << "[info] AILA_MUSEGLIMMER_VISION_GOLDEN=" << golden_env
                  << " is not used; golden is read from the fixture root\n";
    }
    std::cout << "[info] fixture root: " << root.string() << "\n";

    Context* ctx = nullptr;
    try {
        ctx = new Context();
    } catch (const std::exception& e) {
        std::cout << "[SKIP] no usable SYCL device: " << e.what() << "\n";
        return 77;
    }

    try {
        test_tiny_parity(*ctx, root);
        test_window_isolation(*ctx, root);
        test_lanczos3_resampler();
        test_resize_parity(*ctx, root);
        test_non_square(*ctx, root);
        test_config_validation(*ctx, root);
        test_attention_perf_bench(*ctx, root);
        test_real_model(*ctx);
    } catch (const std::exception& e) {
        std::cerr << "[FAIL] exception: " << e.what() << "\n";
        ++g_failures;
    }
    delete ctx;

    if (g_failures == 0) {
        std::cout << "AilaMuseGlimmerVisionEncoderTests: all checks passed\n";
        return 0;
    }
    std::cout << "AilaMuseGlimmerVisionEncoderTests: " << g_failures << " check(s) failed\n";
    return 1;
}
