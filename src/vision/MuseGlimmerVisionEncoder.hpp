#pragma once

#include "IVisionEncoder.hpp"
#include "core/Context.hpp"
#include "core/Tensor.hpp"
#include "ops/Ops.hpp"
#include "types/Types.hpp"
#include "utils/SafeTensors.hpp"

#include <cstdint>
#include <deque>
#include <string>
#include <vector>

namespace aila {
namespace vision {

using bf16 = sycl::ext::oneapi::bfloat16;

// Mirrors MuseGlimmerImageProcessor.smart_resize aspect-preserving rescale
// (align = patch_size * merge_size, token cap = max_image_tokens), but the vision
// tower only supports a square position grid, so the resized image is centred on a
// square canvas ("letterbox") padded with normalized 0.0 (mean pixel 127.5, which the
// (x/255 - 0.5) / 0.5 normalization maps to zero). All sizes are in pixels unless
// suffixed with _blocks (alignment blocks = patch * merge).
struct MuseGlimmerImageGrid {
    int canvas_w = 0;          // square canvas side (== canvas_h), multiple of align
    int canvas_h = 0;
    int content_w = 0;         // resized image box inside the canvas (aspect preserving)
    int content_h = 0;
    int offset_x = 0;          // top-left placement of the content box on the canvas
    int offset_y = 0;
    int grid = 0;              // merged token grid side (grid x grid tokens)
    int tokens = 0;            // grid * grid
};

// Separable Lanczos-3 (a = 3) RGB uint8 resampler matching PIL Image.RESAMPLE.LANCZOS
// with antialias: for downscale the filter support is widened by the source/dest ratio
// (support = 3 * max(1, src/dst)) and the tap weights are normalized over the clipped
// support; upscale uses the plain 6-tap Lanczos-3 kernel. Non square scaling uses one
// pass per axis. Exposed publicly so tests can verify the resampler directly.
void resize_rgb_lanczos3(const uint8_t* src, int src_w, int src_h,
                         int dst_w, int dst_h, std::vector<uint8_t>& dst);

// Optional intermediate capture of one forward pass (unit tests / parity checks only).
// Every buffer holds fp32 values converted from the bf16 device activations, in raster
// (patch) order and in the layout documented per field.
struct MuseGlimmerVisionCapture {
    bool enabled = false;

    std::vector<float> patch_embed;      // [patch_tokens, hidden] after patch linear + pos emb
    std::vector<float> ln_pre;           // [patch_tokens, hidden]
    std::vector<float> layer_out;        // [depth, patch_tokens, hidden] after each layer
    std::vector<float> ln_post;          // [patch_tokens, hidden]
    std::vector<float> merged;           // [out_tokens, hidden * merge^2]
    std::vector<float> adapter_fc1_gelu; // [out_tokens, projector_hidden]
    std::vector<float> adapter_fc2_gelu; // [out_tokens, projector_hidden]
    std::vector<float> projection;       // [out_tokens, text_hidden]
    std::vector<float> final_out;        // [out_tokens, text_hidden]

    int patch_tokens = 0;
    int out_tokens = 0;
};

// Muse Glimmer 1.5 vision tower (ViT): patch embedder -> 50 transformer layers with
// window/full attention and axial 2D RoPE -> LayerNorm -> merge_size^2 pixel shuffle
// -> adapter (gelu MLP) -> projection -> weightless RMSNorm.
//
// Standalone module: loads dense BF16 weights by prefix from a ModelWeights container
// (model.vision_tower.*, model.vision_adapter.*, model.vision_projection.*), runs one
// image per forward() call on the SYCL device of the Context, and returns the projected
// token embeddings. Chat/placeholder integration lives in the backend, not here.
//
// Preprocessing follows processor_config.json (MuseGlimmerImageProcessor): rescale 1/255,
// normalize with mean/std 0.5, then patchify with the temporal dimension duplicated.
// The host resampler is separable Lanczos-3 with antialias (PIL LANCZOS semantics).
//
// Non-square inputs: the HF vision tower only supports a square patch grid (its
// position-embedding helper carries a FIXME for non-square grids and swaps heights and
// widths), so this encoder always produces a square canvas: the aspect-preserving
// content box picked by smart_resize is resized with Lanczos-3, centred on a square
// canvas of side = max(content_w, content_h) (block granularity) and padded with
// normalized 0.0. image_grid()/num_image_tokens()/forward() all report the padded
// square grid, and the padding tokens are emitted like any other token (the model has
// no padding mask). Mapping a canvas pixel (cx, cy) back to the source image is
// sx = (cx - offset_x) * width / content_w, sy = (cy - offset_y) * height / content_h;
// a merged token (row, col) covers canvas pixels [col*2*patch, ...], i.e. source
// region x in [(col*2*patch - offset_x)*width/content_w, ...+2*patch*width/content_w]
// (same for y), and is padding when it falls outside [0, content_w) x [0, content_h).
// Square, already aligned inputs are unchanged (no resize, no padding).
class MuseGlimmerVisionEncoder : public IVisionEncoder {
public:
    MuseGlimmerVisionEncoder();
    ~MuseGlimmerVisionEncoder() override;

    // Resolves every vision tensor from `weights` (uploading host-only tensors through `ctx`).
    // `spec.vision` supplies the dimensions; `model_dir` is only used for the optional
    // processor_config.json (image mean/std).
    bool load(Context& ctx,
              ModelWeights& weights,
              const ModelSpec& spec,
              const std::string& model_dir,
              std::string* error_message) override;

    bool ready() const override { return loaded_; }

    // Final embedding width written to the language model (text_config.hidden_size, e.g. 6656).
    int out_hidden_size() const override { return out_hidden_size_; }
    int output_hidden_size() const { return out_hidden_size_; }

    bool encode_image(const std::string& uri,
                      VisionEncodeResult& out,
                      std::string* error_message) override;

    bool encode_image(const ContentPart& part,
                      VisionEncodeResult& out,
                      std::string* error_message) override;

    bool warmup(std::string* error_message) override;
    // Width of the vision tower output before the adapter (hidden_size * merge_size^2).
    int vision_hidden_size() const { return vision_out_hidden_; }
    int depth() const { return depth_; }
    // True when layer `layer_idx` uses window attention (otherwise full attention).
    bool is_window_layer(int layer_idx) const;

    // Number of image tokens forward() returns for a width x height RGB image
    // (after smart resize, square letterbox padding and merge_size^2 pixel shuffle).
    // Equals image_grid(width, height).tokens == grid^2.
    int num_image_tokens(int width, int height) const;

    // Geometry of the square preprocessing canvas for a width x height image.
    bool image_grid(int width, int height, MuseGlimmerImageGrid* out) const;

    // Encodes one RGB uint8 HWC image. `out` receives [out_tokens, output_hidden_size_]
    // bf16 embeddings, `grid_h`/`grid_w` the (always square) merged token grid,
    // `out_tokens` = grid_h * grid_w. Non-square images are letterboxed as documented
    // above; the plan is cached per (width, height) until release().
    bool forward(const uint8_t* rgb,
                 int width,
                 int height,
                 std::vector<bf16>& out,
                 int* out_tokens,
                 int* grid_h,
                 int* grid_w,
                 std::string* error_message);

    // Same as above, optionally filling `capture` with intermediate activations.
    bool forward(const uint8_t* rgb,
                 int width,
                 int height,
                 std::vector<bf16>& out,
                 int* out_tokens,
                 int* grid_h,
                 int* grid_w,
                 MuseGlimmerVisionCapture* capture,
                 std::string* error_message);

    // Synchronizes the context and releases every device buffer owned by the encoder
    // (weights stay in ModelWeights) plus the cached preprocessing plan.
    void release();

private:
    struct DynamicLinearRef {
        size_t byte_offset = 0;
        size_t byte_size = 0;
        int in_features = 0;
        int out_features = 0;
    };

    struct DynamicLayerSlot {
        Tensor q_w, k_w, v_w, proj_w, fc1_w, fc2_w;
        Linear q_proj, k_proj, v_proj, proj, fc1, fc2;
    };

    struct LayerWeights {
        Tensor* norm1_weight = nullptr;
        Tensor* norm1_bias = nullptr;
        Tensor* norm2_weight = nullptr;
        Tensor* norm2_bias = nullptr;
        Linear q_proj;
        Tensor* q_bias = nullptr;
        Linear k_proj;
        Tensor* k_bias = nullptr;
        Linear v_proj;
        Tensor* v_bias = nullptr;
        Linear proj;
        Tensor* proj_bias = nullptr;
        Linear fc1;
        Tensor* fc1_bias = nullptr;
        Linear fc2;
        Tensor* fc2_bias = nullptr;
        // Populated only when AILA_MUSE_VISION_DYNAMIC=1 (weights streamed from host RAM).
        DynamicLinearRef dyn_q, dyn_k, dyn_v, dyn_proj, dyn_fc1, dyn_fc2;
        bool window = false;
    };

    struct Plan {
        int target_w = 0;   // square canvas side in pixels
        int target_h = 0;
        int content_w = 0;  // resized content box inside the canvas
        int content_h = 0;
        int offset_x = 0;   // top-left content placement on the canvas
        int offset_y = 0;
        int grid_h = 0;     // patch grid (always square: grid_h == grid_w)
        int grid_w = 0;
        int patch_tokens = 0;
        int merged_h = 0;
        int merged_w = 0;
        int out_tokens = 0;
        std::vector<int> window_index;  // [patch_tokens] raster token -> window-order slot
        std::vector<int> inverse_index; // [patch_tokens] window-order slot -> raster token
        std::vector<int> pos_w;         // [patch_tokens] window-ordered RoPE coordinates
        std::vector<int> pos_h;
        std::vector<int> win_seg_start; // [patch_tokens] window attention segment per token
        std::vector<int> win_seg_end;
        std::vector<bf16> pos_embed;    // [patch_tokens, hidden] bf16-rounded values
    };

    bool load_tensor(ModelWeights& weights,
                     const std::string& name,
                     Tensor** out,
                     int64_t expected_numel,
                     std::string* error_message);
    bool init_linear(ModelWeights& weights,
                     const std::string& name,
                     int in_features,
                     int out_features,
                     Linear& dst,
                     std::string* error_message);
    Tensor* ensure_bf16(ModelWeights& weights,
                        const std::string& name,
                        std::string* error_message);
    bool read_pos_table(ModelWeights& weights,
                        const std::string& name,
                        int64_t expected_rows,
                        std::string* error_message);
    bool read_preprocessor(const std::string& model_dir);

    bool build_plan(int width, int height, Plan& plan, std::string* error_message) const;
    // Returns the plan for (width, height), rebuilding the single-entry cache on a miss.
    const Plan* plan_for(int width, int height, std::string* error_message);
    bool validate_model_config(const std::string& model_dir, std::string* error_message) const;

    bool forward_impl(const uint8_t* rgb,
                      int width,
                      int height,
                      std::vector<bf16>& out,
                      int* out_tokens,
                      int* grid_h,
                      int* grid_w,
                      MuseGlimmerVisionCapture* capture,
                      std::string* error_message);

    void capture_tensor(Context& ctx, Tensor& src, std::vector<float>& dst);

    bool loaded_ = false;
    Context* ctx_ = nullptr;

    // Single-entry preprocessing plan cache keyed by (width, height); cleared by release().
    int cached_w_ = -1;
    int cached_h_ = -1;
    Plan cached_plan_;

    int depth_ = 0;
    int hidden_size_ = 0;
    int intermediate_size_ = 0;
    int num_heads_ = 0;
    int head_dim_ = 0;
    int patch_size_ = 14;
    int patch_temporal_ = 2;
    int merge_size_ = 2;
    int pos_emb_height_ = 32;
    int pos_emb_width_ = 32;
    int projector_hidden_ = 0;
    int vision_out_hidden_ = 0; // hidden_size * merge_size^2
    int out_hidden_size_ = 0;   // text hidden size (vision_projection rows)
    float layer_norm_eps_ = 1e-5f;
    float rope_theta_ = 10000.0f;
    float text_rms_norm_eps_ = 1e-5f;

    float image_mean_[3] = {0.5f, 0.5f, 0.5f};
    float image_std_[3] = {0.5f, 0.5f, 0.5f};
    int max_image_tokens_ = 4096;

    Linear patch_proj_;
    int patch_dim_ = 0;
    std::vector<float> pos_table_host_; // [pos_emb_height*pos_emb_width, hidden] fp32

    Tensor* ln_pre_weight_ = nullptr;
    Tensor* ln_pre_bias_ = nullptr;
    Tensor* ln_post_weight_ = nullptr;
    Tensor* ln_post_bias_ = nullptr;

    std::vector<LayerWeights> layers_;

    Linear adapter_fc1_;
    Linear adapter_fc2_;
    Linear projection_;

    bool dynamic_layers_ = false;
    void* dyn_host_slab_ = nullptr;
    size_t dyn_host_bytes_ = 0;
    bool dyn_host_pinned_ = false;
    DynamicLayerSlot dyn_slots_[2];

    std::deque<Tensor> owned_weights_; // f32 cast copies created at load
};

} // namespace vision
} // namespace aila
