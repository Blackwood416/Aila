#include "../TestCommon.hpp"
#include "vision/Gemma4VisionEncoder.hpp"
#include "core/Context.hpp"
#include "utils/ModelSpec.hpp"
#include "utils/SafeTensors.hpp"
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace fs = std::filesystem;

int main(int argc, char** argv) {
    std::cout << "Running DiffusionGemma Vision Unit Tests..." << std::endl;

    std::string cli_model_dir;
    std::string cli_image_path;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--model" && i + 1 < argc) {
            cli_model_dir = argv[++i];
        } else if (arg == "--image" && i + 1 < argc) {
            cli_image_path = argv[++i];
        }
    }

    const std::string model_dir =
        aila::test::resolve_fixture_path(cli_model_dir, "AILA_DIFFUSION_GEMMA_MODEL_DIR");
    const std::string image_path =
        aila::test::resolve_fixture_path(cli_image_path, "AILA_VISION_TEST_IMAGE");

    if (model_dir.empty() || !fs::exists(model_dir)) {
        std::cout << "[SKIP] DiffusionGemma model directory not configured or missing "
                     "(set AILA_DIFFUSION_GEMMA_MODEL_DIR or pass --model <dir>)."
                  << std::endl;
        return aila::test::kSkipReturnCode;
    }
    if (image_path.empty() || !fs::exists(image_path)) {
        std::cout << "[SKIP] Vision test image not configured or missing "
                     "(set AILA_VISION_TEST_IMAGE or pass --image <path>)."
                  << std::endl;
        return aila::test::kSkipReturnCode;
    }

    Context ctx;
    ModelSpec spec;
    spec.family = ModelFamily::DiffusionGemma;

    aila::vision::Gemma4VisionEncoder encoder;

    ModelWeights weights = LoadModelWeightsFromDir(model_dir, ctx);
    if (weights.size() == 0) {
        std::cerr << "[FAIL] LoadModelWeightsFromDir returned zero weights for: " << model_dir
                  << std::endl;
        return 1;
    }

    std::string err;
    if (!encoder.load(ctx, weights, spec, model_dir, &err)) {
        std::cerr << "[FAIL] Load vision encoder failed: " << err << std::endl;
        return 1;
    }

    aila::vision::VisionEncodeResult res;
    if (!encoder.encode_image(image_path, res, &err)) {
        std::cerr << "[FAIL] Encode failed: " << err << std::endl;
        return 1;
    }

    if (res.token_count <= 0) {
        std::cerr << "[FAIL] Expected positive token_count, got " << res.token_count << std::endl;
        return 1;
    }
    if (res.llm_grid_w <= 0 || res.llm_grid_h <= 0) {
        std::cerr << "[FAIL] Expected positive grid dimensions, got "
                  << res.llm_grid_w << "x" << res.llm_grid_h << std::endl;
        return 1;
    }
    if (res.embeddings.empty()) {
        std::cerr << "[FAIL] Encoded embeddings are empty" << std::endl;
        return 1;
    }

    std::cout << "[Test] Encoded tokens: " << res.token_count
              << " (grid: " << res.llm_grid_w << "x" << res.llm_grid_h << ")" << std::endl;

    float min_v = std::numeric_limits<float>::infinity();
    float max_v = -std::numeric_limits<float>::infinity();
    double sum_v = 0.0;
    double sum_sq = 0.0;
    size_t non_finite_count = 0;
    for (auto bf : res.embeddings) {
        const float f = float(bf);
        if (!std::isfinite(f)) {
            ++non_finite_count;
            continue;
        }
        if (f < min_v) min_v = f;
        if (f > max_v) max_v = f;
        sum_v += f;
        sum_sq += static_cast<double>(f) * static_cast<double>(f);
    }
    if (non_finite_count > 0) {
        std::cerr << "[FAIL] Encoded embeddings contain " << non_finite_count
                  << " non-finite value(s)" << std::endl;
        return 1;
    }

    const double inv_n = 1.0 / static_cast<double>(res.embeddings.size());
    const double mean_v = sum_v * inv_n;
    const double variance = std::max(0.0, sum_sq * inv_n - mean_v * mean_v);
    const double std_v = std::sqrt(variance);
    std::cout << "[Test] Embeddings stats: min=" << min_v << " max=" << max_v
              << " mean=" << mean_v << " std=" << std_v << std::endl;
    std::cout << "[Test] Token 0 first values: ";
    const size_t preview_count = std::min<size_t>(8, res.embeddings.size());
    for (size_t i = 0; i < preview_count; ++i) {
        std::cout << float(res.embeddings[i]) << " ";
    }
    std::cout << std::endl;

    std::cout << "All DiffusionGemma Vision Unit Tests PASSED!" << std::endl;
    return 0;
}
