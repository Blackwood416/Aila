#pragma once

#include "../core/Context.hpp"
#include "../core/Tensor.hpp"
#include "engine/Types.hpp"
#include "GraphControl.hpp"
#include "QsaKvStreamOps.hpp"

using bf16 = sycl::ext::oneapi::bfloat16;
#include "oneapi/dnnl/dnnl.hpp"
#include <sycl/sycl.hpp>
#include <vector>
#include <random>
#include <unordered_map>
#include <string>
#include <cstdint>

// ============================================================
// FP8 (E4M3FN) Conversions
// ============================================================

inline uint8_t float_to_fp8_e4m3fn(float x) {
    const uint32_t bits = sycl::bit_cast<uint32_t>(x);
    const uint32_t sign = (bits >> 24) & 0x80;
    const uint32_t magnitude = bits & 0x7fffffff;
    if (magnitude > 0x7f800000) return 0x7f; // canonical NaN
    if (magnitude >= 0x43e00000) return uint8_t(sign | 0x7e); // finite saturation at 448, including Inf
    if (magnitude < 0x3c800000) { // below 2^-6: subnormal step is 2^-9
        const float scaled = sycl::bit_cast<float>(magnitude) * 512.0f;
        const uint32_t lower = uint32_t(scaled);
        const float fraction = scaled - float(lower);
        const uint32_t rounded = lower + (fraction > 0.5f || (fraction == 0.5f && (lower & 1)));
        return uint8_t(sign | rounded); // rounded=8 carries into the smallest normal
    }
    // Keep three fraction bits, round to nearest even, and rebase exponent 127 -> 7.
    const uint32_t rounded = magnitude + 0x7ffff + ((magnitude >> 20) & 1);
    return uint8_t(sign | ((rounded - 0x3c000000) >> 20));
}

inline float fp8_e4m3fn_to_float(uint8_t val) {
    uint32_t sign = (val >> 7) & 1;
    uint32_t e = (val >> 3) & 0xF;
    uint32_t m = val & 7;

    union { uint32_t u; float f; } res;
    if (e == 0) {
        if (m == 0) {
            res.u = sign << 31;
        } else {
            float sign_val = sign ? -1.0f : 1.0f;
            return sign_val * static_cast<float>(m) * 0.001953125f;
        }
    } else if (e == 15 && m == 7) {
        res.u = 0x7FC00000; // NaN
    } else {
        res.u = (sign << 31) | ((e + 120) << 23) | (m << 20);
    }
    return res.f;
}

// ============================================================
// INT8 KV conversions (opt-in: AILA_KV_QUANT=1 AILA_KV_QUANT_FORMAT=int8)
// ============================================================
// Symmetric signed 8-bit codes in [-127, 127] with a per-(layer, kv_head,
// token) float scale = amax / 127. The per-token scale is required for
// incremental decode: a single per-head scale would silently invalidate codes
// already written whenever a later token had a larger amplitude. Both helpers
// are deterministic IEEE-754 operations (single correctly-rounded division and
// round-to-nearest-even), so the host reference in the microtest reproduces the
// device result bit for bit.
inline int8_t float_to_int8_kv(float value, float scale) {
    if (!(sycl::fabs(value) < 3.402823466e38f)) return int8_t(0); // NaN/Inf
    if (!(scale > 0.0f)) return int8_t(0);
    const float clamped = sycl::clamp(value / scale, -127.0f, 127.0f);
    return static_cast<int8_t>(sycl::rint(clamped));
}

inline float int8_kv_to_float(int8_t code, float scale) {
    return static_cast<float>(code) * scale;
}

// KV cache storage format tag used by the templated attention/write kernels.
// 0 = bf16 (default), 1 = fp8 e4m3, 2 = int8 (per-token f32 scale).
enum KvCacheFormat : int { kKvFmtBf16 = 0, kKvFmtFp8 = 1, kKvFmtInt8 = 2 };

// ============================================================
// Linear 层 (oneDNN MatMul 封装)
// ============================================================
class Linear {
public:
    Linear() = default;

    // weight: [out_features, in_features] (如果 preprocessed=false)
    // weight: [in_features, out_features]  (如果 preprocessed=true)
    void init(Context& ctx, Tensor& weight, int in_features, int out_features,
              bool preprocessed = false, bool prepare_gemv = true);

    // forward: output = input @ weight^T
    // 如果权重已预转置，则计算 input @ weight_ptr
    void forward(Context& ctx, Tensor& input, Tensor& output, int seq_len);
    // Independent decode rows (1..4): preserves single-row GEMV arithmetic
    // while reading weights once across all rows when BF16 GEMV is available.
    void ForwardDecodeRows(Context& ctx, Tensor& input, Tensor& output, int rows);
    // forward with fp32 output (used by large-vocab lm heads to avoid an
    // intermediate bf16 logits buffer).
    void forward_f32(Context& ctx, Tensor& input, Tensor& output, int seq_len);
    void forward_bias(Context& ctx, Tensor& input, Tensor& bias,
                      Tensor& output, int seq_len);
    void forward_bias_gelu_tanh(Context& ctx, Tensor& input, Tensor& bias,
                                Tensor& output, int seq_len);

    Tensor* weight() const { return weight_; }

private:
    Tensor* weight_ = nullptr;
    int in_features_ = 0;
    int out_features_ = 0;
    bool preprocessed_ = false; // 默认 false (原始 [out, in] 布局)

    // Pre-transposed [M, K] weight copy for native GEMV kernel (contiguous access)
    Tensor gemv_weight_;

    // 缓存 decode (seq_len=1) 模式的 primitive
    dnnl::matmul decode_prim_;
    dnnl::memory::desc decode_src_md_;
    dnnl::memory::desc decode_weight_md_;
    dnnl::memory::desc decode_dst_md_;
    bool decode_inited_ = false;

    // 缓存 decode (seq_len=1) 模式创建的 memory 句柄 (避免 USM 重复绑定的极高开销)
    dnnl::memory decode_src_mem_;
    dnnl::memory decode_weight_mem_;
    dnnl::memory decode_dst_mem_;
    dnnl::memory decode_scratchpad_mem_;
    Tensor decode_scratchpad_;
    bool decode_mem_inited_ = false;
    void* decode_src_ptr_ = nullptr;
    void* decode_weight_ptr_ = nullptr;
    void* decode_dst_ptr_ = nullptr;

    // 预缓存 decode args map，避免热循环中每次重构
    std::unordered_map<int, dnnl::memory> decode_args_;

    void ensure_primitive(Context& ctx, int seq_len);
    void ensure_primitive_f32(Context& ctx, int seq_len);
    void ensure_bias_primitive(Context& ctx, int seq_len,
                               dnnl::memory::data_type bias_dtype);
    void ensure_bias_gelu_tanh_primitive(Context& ctx, int seq_len,
                                         dnnl::memory::data_type bias_dtype);

    // 运行时 primitive 缓存 (非 decode 模式)
    struct CachedPrimitive {
        dnnl::matmul prim;
        dnnl::memory::desc src_md;
        dnnl::memory::desc weight_md;
        dnnl::memory::desc dst_md;

        // 句柄缓存
        dnnl::memory src_mem;
        dnnl::memory weight_mem;
        dnnl::memory dst_mem;
        dnnl::memory::desc scratchpad_md;
        bool mem_inited = false;
        void* src_ptr = nullptr;
        void* weight_ptr = nullptr;
        void* dst_ptr = nullptr;

        // 预缓存 args map
        std::unordered_map<int, dnnl::memory> args;
    };

    struct CachedBiasPrimitive {
        dnnl::matmul prim;
        dnnl::memory::desc src_md;
        dnnl::memory::desc weight_md;
        dnnl::memory::desc bias_md;
        dnnl::memory::desc dst_md;

        dnnl::memory src_mem;
        dnnl::memory weight_mem;
        dnnl::memory bias_mem;
        dnnl::memory dst_mem;
        dnnl::memory::desc scratchpad_md;
        bool mem_inited = false;
        void* src_ptr = nullptr;
        void* weight_ptr = nullptr;
        void* bias_ptr = nullptr;
        void* dst_ptr = nullptr;

        std::unordered_map<int, dnnl::memory> args;
    };

    struct CachedBiasGeluTanhPrimitive {
        dnnl::matmul prim;
        dnnl::memory::desc src_md;
        dnnl::memory::desc weight_md;
        dnnl::memory::desc bias_md;
        dnnl::memory::desc dst_md;

        dnnl::memory src_mem;
        dnnl::memory weight_mem;
        dnnl::memory bias_mem;
        dnnl::memory dst_mem;
        dnnl::memory::desc scratchpad_md;
        bool mem_inited = false;
        void* src_ptr = nullptr;
        void* weight_ptr = nullptr;
        void* bias_ptr = nullptr;
        void* dst_ptr = nullptr;

        std::unordered_map<int, dnnl::memory> args;
    };

    std::unordered_map<int, CachedPrimitive> prim_cache_;
    std::unordered_map<int, CachedPrimitive> prim_cache_f32_;
    std::unordered_map<uint64_t, CachedBiasPrimitive> bias_cache_;
    std::unordered_map<uint64_t, CachedBiasGeluTanhPrimitive> bias_gelu_tanh_cache_;
};

// ============================================================
// SYCL Kernel 算子
// ============================================================
namespace ops {

    // Embedding lookup: output[i] = table[token_ids[i]]
    // table: [vocab_size, hidden_size], output: [seq_len, hidden_size]
    void embedding_lookup(Context& ctx, Tensor& table,
                          const int* token_ids_device, int seq_len,
                          Tensor& output, int hidden_size);

    // RMSNorm: output = x / sqrt(mean(x^2) + eps) * weight
    // input/output: [seq_len, hidden_size], weight: [hidden_size]
    void rms_norm(Context& ctx, Tensor& input, Tensor& weight,
                  float eps, Tensor& output, int seq_len, int hidden_size);

    // Multi-row decode RMSNorm: executes the exact seq_len==1 body per row
    // in a single launch, keeping every row bitwise identical to B=1 decode.
    void rms_norm_decode_rows(Context& ctx, Tensor& input, Tensor& weight,
                              float eps, Tensor& output, int rows, int hidden_size);

    // RMSNorm without learned weight (with_scale=false).
    // input/output: [seq_len, hidden_size]
    void rms_norm_unweighted(Context& ctx, Tensor& input, float eps,
                             Tensor& output, int seq_len, int hidden_size);

    // LayerNorm: output = ((x - mean) / sqrt(var + eps)) * weight + bias
    // input/output: [rows, cols], weight/bias: [cols]
    void layer_norm(Context& ctx, Tensor& input, Tensor& weight, Tensor& bias,
                    float eps, Tensor& output, int rows, int cols);

    // Fused: output = rms_norm(input + residual, weight) (writes back to input)
    void fused_add_rms_norm(Context& ctx, Tensor& input, Tensor& residual,
                            Tensor& weight, float eps, Tensor& output,
                            int seq_len, int hidden_size);

    // Multi-row decode FusedAdd-RMSNorm: executes the exact seq_len==1 body
    // per row (including hidden_size 1024/2048 vec8 specializations) in one launch.
    void fused_add_rms_norm_decode_rows(Context& ctx, Tensor& input, Tensor& residual,
                                        Tensor& weight, float eps, Tensor& output,
                                        int rows, int hidden_size);

    // Per-head RMSNorm (Qwen3 QK-norm)
    // x: [seq_len, num_heads * head_dim], weight: [head_dim]
    // Applies RMSNorm independently to each head's [head_dim] vector
    void head_rms_norm(Context& ctx, Tensor& x, Tensor& weight,
                       float eps, int seq_len, int num_heads, int head_dim);

    // output = sigmoid(gate) * input (element-wise)
    void sigmoid_mul(Context& ctx, Tensor& input, Tensor& gate,
                     Tensor& output, int n);

    // RoPE: 对 Q 和 K 施加旋转位置编码 (in-place)
    // q: [seq_len, num_heads_q * head_dim]
    // k: [seq_len, num_kv_heads * head_dim]
    void apply_rope(Context& ctx, Tensor& q, Tensor& k,
                    int seq_len, int start_pos,
                    int num_heads_q, int num_kv_heads, int head_dim,
                    float theta);

    // RoPE with explicit rotary dimension (must be even and <= head_dim).
    void apply_rope_partial(Context& ctx, Tensor& q, Tensor& k,
                            int seq_len, int start_pos,
                            int num_heads_q, int num_kv_heads, int head_dim,
                            int rotary_dim,
                            float theta,
                            bool interleaved = false,
                            const int* pos_t = nullptr,
                            const int* pos_h = nullptr,
                            const int* pos_w = nullptr,
                            int prompt_pos_len = 0,
                            int text_pos_delta = 0,
                            int mrope_section_t = 0,
                            int mrope_section_h = 0,
                            int mrope_section_w = 0,
                            bool proportional = false);

    // 将新 K/V 写到 cache 的指定位置
    // new_kv: [seq_len, num_kv_heads * head_dim]
    // cache: [num_kv_heads, max_seq_len, head_dim] (预分配)
    // scale: [num_kv_heads, max_seq_len] f32, required only when the cache
    // dtype is s8 (INT8 KV, opt-in).
    void copy_to_cache(Context& ctx, Tensor& new_kv, Tensor& cache,
                       int seq_len, int start_pos,
                       int num_heads, int head_dim, int max_seq_len,
                       Tensor* scale = nullptr,
                       Tensor* host_cache = nullptr,
                       const Tensor* page_table = nullptr,
                       Tensor* host_scale = nullptr,
                       const QsaKvSingleHostSegments* host_segments = nullptr);

    // Decode fused prep (seq_len=1):
    // Q/K per-head RMSNorm + RoPE, and write K/V to cache at start_pos.
    void decode_prepare_qkv(Context& ctx,
                            Tensor& q, Tensor& k, Tensor& v,
                            Tensor& rope_freq,
                            Tensor& q_norm_weight, Tensor& k_norm_weight,
                            Tensor& k_cache, Tensor& v_cache,
                            int start_pos,
                            int num_heads_q, int num_kv_heads, int head_dim,
                            float eps, float theta);

    // Decode fused prep with partial RoPE / mRoPE support (seq_len=1):
    // Q/K per-head RMSNorm + partial RoPE, then write K/V to cache.
    void decode_prepare_qkv_partial(Context& ctx,
                                    Tensor& q, Tensor& k, Tensor& v,
                                    Tensor& q_norm_weight, Tensor& k_norm_weight,
                                    Tensor& k_cache, Tensor& v_cache,
                                    int start_pos,
                                    int num_heads_q, int num_kv_heads, int head_dim,
                                    float eps, int rotary_dim, float theta,
                                    bool interleaved = false,
                                    const int* pos_t = nullptr,
                                    const int* pos_h = nullptr,
                                    const int* pos_w = nullptr,
                                    int prompt_pos_len = 0,
                                    int text_pos_delta = 0,
                                    int mrope_section_t = 0,
                                    int mrope_section_h = 0,
                                    int mrope_section_w = 0);

    // Decode fused prep for packed Q+gate layout (seq_len=1):
    // split packed q/gate -> q_out/gate_out, Q/K RMSNorm + partial RoPE, then write K/V to cache.
    void decode_prepare_qgkv_packed_partial(Context& ctx,
                                            Tensor& q_gate_packed, Tensor& k, Tensor& v,
                                            Tensor& q_out, Tensor& gate_out,
                                            Tensor& q_norm_weight, Tensor& k_norm_weight,
                                            Tensor& k_cache, Tensor& v_cache,
                                            int start_pos,
                                            int num_heads_q, int num_kv_heads, int head_dim,
                                            float eps, int rotary_dim, float theta,
                                            bool interleaved = false,
                                            const int* pos_t = nullptr,
                                            const int* pos_h = nullptr,
                                            const int* pos_w = nullptr,
                                            int prompt_pos_len = 0,
                                            int text_pos_delta = 0,
                                            int mrope_section_t = 0,
                                            int mrope_section_h = 0,
                                            int mrope_section_w = 0,
                                            Tensor* k_scale = nullptr,
                                            Tensor* v_scale = nullptr,
                                            int rows = 1,
                                            int qkv_row_stride = 0,
                                            const QsaKvStreamWriteTarget* stream_target = nullptr);

    // Per-row target metadata for multi-row decode_prepare_*_rows (1..4 independent sessions).
    struct DecodePrepareQkvRow {
        Tensor* k_cache = nullptr;
        Tensor* v_cache = nullptr;
        int start_pos = 0;
        const int* pos_t = nullptr;
        const int* pos_h = nullptr;
        const int* pos_w = nullptr;
        int prompt_pos_len = 0;
        int text_pos_delta = 0;
    };

    // Multi-row decode_prepare_qkv for 1..4 independent sequences packed in qkv
    // with row stride qkv_row_stride ([q | k | v]). Bitwise identical per row to B=1.
    void decode_prepare_qkv_rows(Context& ctx,
                                 Tensor& qkv, int qkv_row_stride,
                                 Tensor& rope_freq,
                                 Tensor& q_norm_weight, Tensor& k_norm_weight,
                                 const DecodePrepareQkvRow* rows, int row_count,
                                 int num_heads_q, int num_kv_heads, int head_dim,
                                 float eps, float theta);

    // Multi-row decode_prepare_qkv_partial for 1..4 independent sequences packed in full_qkv
    // with row stride qkv_row_stride ([q | k | v]). Bitwise identical per row to B=1.
    void decode_prepare_qkv_partial_rows(Context& ctx,
                                         Tensor& full_qkv, int qkv_row_stride,
                                         Tensor& q_norm_weight, Tensor& k_norm_weight,
                                         const DecodePrepareQkvRow* rows, int row_count,
                                         int num_heads_q, int num_kv_heads, int head_dim,
                                         float eps, int rotary_dim, float theta,
                                         bool interleaved = false,
                                         int mrope_section_t = 0,
                                         int mrope_section_h = 0,
                                         int mrope_section_w = 0);

    // Multi-row decode_prepare_qgkv_packed_partial for 1..4 independent sequences packed in full_qkv
    // with row stride qkv_row_stride ([q_gate_packed | k | v]). Bitwise identical per row to B=1.
    void decode_prepare_qgkv_packed_partial_rows(Context& ctx,
                                                 Tensor& full_qkv, int qkv_row_stride,
                                                 Tensor& q_out, Tensor& gate_out,
                                                 Tensor& q_norm_weight, Tensor& k_norm_weight,
                                                 const DecodePrepareQkvRow* rows, int row_count,
                                                 int num_heads_q, int num_kv_heads, int head_dim,
                                                 float eps, int rotary_dim, float theta,
                                                 bool interleaved = false,
                                                 int mrope_section_t = 0,
                                                 int mrope_section_h = 0,
                                                 int mrope_section_w = 0);

    // Graph-safe decode preparation. control[start_pos] supplies RoPE and the
    // K/V cache row; control[abort] fail-closes. No host position is required.
    void decode_prepare_qgkv_packed_partial_graph(
        Context& ctx, Tensor& q_gate_packed, Tensor& k, Tensor& v,
        Tensor& q_out, Tensor& gate_out, Tensor& q_norm_weight,
        Tensor& k_norm_weight, Tensor& k_cache, Tensor& v_cache,
        GraphControl control, int num_heads_q, int num_kv_heads,
        int head_dim, float eps, int rotary_dim, float theta,
        bool interleaved = false, const int* pos_t = nullptr,
        const int* pos_h = nullptr, const int* pos_w = nullptr,
        int prompt_pos_len = 0, int text_pos_delta = 0,
        int mrope_section_t = 0, int mrope_section_h = 0,
        int mrope_section_w = 0, Tensor* k_scale = nullptr,
        Tensor* v_scale = nullptr, int layer = 0);

    // GQA Attention (decode 模式, seq_len=1)
    // q:       [1, num_heads * head_dim]
    // k_cache: [num_kv_heads, cached_len, head_dim]
    // v_cache: [num_kv_heads, cached_len, head_dim]
    // output:  [1, num_heads * head_dim]
    void attention_decode(Context& ctx,
                          Tensor& q, Tensor& k_cache, Tensor& v_cache,
                          Tensor& output, Tensor& scores_buf,
                          int num_heads, int num_kv_heads, int head_dim,
                          int cached_len,
                          Tensor* exact_partials_buf = nullptr,
                          const Tensor* gate_buf = nullptr,
                          const int* active_indices = nullptr,
                          int num_active_tokens = 0,
                          const int* active_blocks = nullptr,
                          int num_active_blocks = 0,
                          const Tensor* k_scale = nullptr,
                          const Tensor* v_scale = nullptr);

    // Graph-safe Qwen4Exp block-native sparse-QSA decode.
    //
    // control[graph_control::start_pos] is the absolute current position and
    // the selected full-attention layer slot is the device complete-block
    // count (layer 0 uses graph_control::compressed_blocks). The kernel derives:
    //   visible_len     = start_pos + 1
    //   selected_blocks = min(compressed_blocks, 512)
    //   tail            = visible_len % 4
    //   effective_len   = selected_blocks * 4 + tail
    //   actual_tiles    = ceil(effective_len / 128)
    //
    // active_blocks is the existing s32 layout: ascending selected block IDs,
    // followed by trailing token IDs. Only BF16 KV and head_dim=256 are
    // accepted. The implementation uses the fixed 17-tile 512-block bound.
    //
    // Phase 1 always launches num_heads*MaxTiles work-groups and phase 2
    // always launches num_heads work-groups. Groups beyond actual_tiles exit
    // without touching output or partials. Both phases are no-ops when
    // control[graph_control::abort] is non-zero or the device geometry is
    // invalid; in that case the existing output is preserved.
    void attention_decode_exact_head256_block_native_graph(
        Context& ctx,
        const Tensor& q,
        const Tensor& k_cache,
        const Tensor& v_cache,
        Tensor& output,
        Tensor& partials_buf,
        const Tensor& active_blocks,
        GraphControl control,
        int num_heads,
        int num_kv_heads,
        const Tensor* gate_buf = nullptr,
        int layer = 0);


    // Per-row decode geometry for the multi-row entry point below. Rows are
    // independent sequences, so each carries its own cache and position.
    struct DecodeRowGeometry {
        Tensor* k_cache = nullptr;
        Tensor* v_cache = nullptr;
        int cached_len = 0;
    };

    // GQA Attention for 1..4 independent decode sequences. Each row keeps the
    // single-row kernel body, reduction order and rounding, so a row's output
    // is bitwise identical to calling attention_decode for that row alone.
    // Falls back to per-row attention_decode when any row needs a path that has
    // no multi-row implementation (joint-matrix or exact partial merge).
    // q_row_stride is the distance between consecutive sequences inside q,
    // which is num_heads*head_dim only when q is stored as a dense row stack.
    void attention_decode_rows(Context& ctx,
                               Tensor& q, int q_row_stride, Tensor& output,
                               Tensor& scores_buf, const DecodeRowGeometry* rows,
                               int row_count, int num_heads, int num_kv_heads,
                               int head_dim, int max_cached_len,
                               Tensor* exact_partials_buf = nullptr);

    // Batched multi-row sparse QSA decode attention for 1..4 verify rows
    // (head_dim == 256, block-native active_blocks at stride block_stride).
    // Bit-identical to calling attention_decode per row when start_pos >=
    // block_topk * compress_ratio.
    void attention_decode_qsa_rows(Context& ctx,
                                   Tensor& q, Tensor& k_cache, Tensor& v_cache,
                                   Tensor& output, Tensor& partials_buf,
                                   const Tensor* gate_buf,
                                   const int* active_blocks, int block_stride,
                                   int start_pos, int rows, int num_heads,
                                   int num_kv_heads, int head_dim,
                                   int block_topk, int compress_ratio,
                                   const Tensor* k_scale = nullptr,
                                   const Tensor* v_scale = nullptr);

    // Prefill Attention (seq_len > 1, initial prefill with start_pos=0)
    // q: [seq_len, num_heads * head_dim]
    // k: [seq_len, num_kv_heads * head_dim]  (本次 K, 已 RoPE)
    // v: [seq_len, num_kv_heads * head_dim]  (本次 V)
    // output: [seq_len, num_heads * head_dim]
    // 内含 causal masking + softmax
    void attention_prefill(Context& ctx,
                           Tensor& q, Tensor& k, Tensor& v,
                           Tensor& output, Tensor& scores_buf,
                           int seq_len,
                           int num_heads, int num_kv_heads, int head_dim,
                           const Tensor* gate_buf = nullptr);

    // Bidirectional Attention (vision prefill)
    // q/k/v/output: [seq_len, num_heads * head_dim]
    // scores_buf: [num_heads, seq_len, seq_len]
    void attention_bidi(Context& ctx,
                        Tensor& q, Tensor& k, Tensor& v,
                        Tensor& output, Tensor& scores_buf,
                        int seq_len, int num_heads, int head_dim,
                        float scale = -1.0f);

    // Incremental Prefill Attention (seq_len > 1, start_pos > 0)
    // Q attends to full KV cache [0, start_pos + seq_len) with causal masking.
    // New K/V must already be written to cache before calling this.
    // q:       [seq_len, num_heads * head_dim]
    // k_cache: [num_kv_heads, max_seq_len, head_dim]
    // v_cache: [num_kv_heads, max_seq_len, head_dim]
    // output:  [seq_len, num_heads * head_dim]
    // scores_buf: [num_heads, seq_len, total_len] where total_len = start_pos + seq_len
    void attention_prefill_cached(Context& ctx,
                                  Tensor& q, Tensor& k_cache, Tensor& v_cache,
                                  Tensor& output, Tensor& scores_buf,
                                  int seq_len, int start_pos,
                                  int num_heads, int num_kv_heads,
                                  int head_dim, int max_seq_len,
                                  const Tensor* gate_buf = nullptr,
                                  const Tensor* k_scale = nullptr,
                                  const Tensor* v_scale = nullptr);

    // Masked prefill attention (DiffusionGemma encoder/decoder).
    // q: [q_len, num_heads * head_dim] bf16
    // k/v: [kv_len, num_kv_heads * head_dim] bf16 (already normed + RoPE)
    // mask: [q_len, kv_len] float (0.0 = attend, -inf = block)
    // output: [q_len, num_heads * head_dim] bf16
    // scores_buf: [num_heads, q_len, kv_len] float scratch
    void attention_prefill_masked(Context& ctx,
                                  Tensor& q, Tensor& k, Tensor& v,
                                  Tensor& mask, Tensor& output,
                                  Tensor& scores_buf,
                                  int q_len, int kv_len,
                                  int num_heads, int num_kv_heads,
                                  int head_dim);

    // Phase A4: Batched QSA Prefill Attention (Prompt > 2051)
    // q: [count, num_heads * head_dim] bf16
    // k_cache: [num_kv_heads, max_seq_len, head_dim] bf16
    // v_cache: [num_kv_heads, max_seq_len, head_dim] bf16
    // active_blocks: [count, block_topk + 4] s32
    // output: [count, num_heads * head_dim] bf16
    void attention_prefill_qsa_batched(
        Context& ctx,
        const Tensor& q,
        const Tensor& k_cache,
        const Tensor& v_cache,
        const Tensor& active_blocks,
        Tensor& output,
        int count,
        int start_pos,
        int num_heads,
        int num_kv_heads,
        int head_dim,
        int block_topk,
        int compress_ratio,
        const Tensor* gate_buf = nullptr,
        const Tensor* valid_counts = nullptr,
        const Tensor* k_scale = nullptr,
        const Tensor* v_scale = nullptr);

    void attention_prefill_qsa_batched_host(
        const bf16* q,
        const bf16* k_cache,
        const bf16* v_cache,
        const int* active_blocks,
        bf16* output,
        int count,
        int start_pos,
        int capacity,
        int num_heads,
        int num_kv_heads,
        int head_dim,
        int block_topk,
        int compress_ratio,
        const bf16* gate = nullptr,
        const int* valid_counts = nullptr);


    // SwiGLU: output = silu(gate) * up
    // gate, up, output: [n] (element-wise)
    void swiglu(Context& ctx, Tensor& gate, Tensor& up,
                Tensor& output, int n);

    // Fused SwiGLU on concatenated [gate|up] tensor (decode optimization)
    // gate_up: [2 * ff_dim], output: [ff_dim]
    // Reads first half as gate, second half as up, computes silu(gate)*up
    void fused_gate_up_swiglu(Context& ctx, Tensor& gate_up,
                               Tensor& output, int ff_dim);

    // SnakeBeta activation: output[i] = input[i] + (1.0 / (exp(beta[c]) + 1e-9)) * sin^2(input[i] * exp(alpha[c]))
    // where c is the channel index of element i: c = (i / seq_len) % channels
    // input/output: [N, channels, seq_len]
    void snake_beta(Context& ctx, Tensor& input, Tensor& alpha, Tensor& beta,
                    Tensor& output, int n, int channels, int seq_len);

    // Fused SnakeBeta + Causal Conv1D: applies snake activation to input
    // elements inline during the convolution inner loop, avoiding the
    // intermediate tensor write and a separate kernel launch.
    void snake_causal_conv1d(Context& ctx,
                             Tensor& input, Tensor& weight, Tensor& bias, Tensor& output,
                             Tensor& alpha, Tensor& beta,
                             int batch, int in_ch, int out_ch, int seq_len,
                             int kernel_size, int dilation);

    // Fused kernel=1 causal conv plus residual accumulation:
    // residual_output += conv1d(input, weight, bias). The convolution result is
    // rounded to bf16 before the residual add to match the unfused path.
    void causal_conv1d_k1_residual_add(Context& ctx,
                                       Tensor& input, Tensor& weight, Tensor& bias,
                                       Tensor& residual_output,
                                       int batch, int in_ch, int out_ch, int seq_len);

    // VQ Lookup and optional accumulate:
    // codes: [n_frames, 16] (int32)
    // table: [2048, codebook_dim] (bf16)
    // cb_idx: index in codes cols [0..15]
    // output: [n_frames, codebook_dim] (bf16)
    void vq_lookup_add(Context& ctx, Tensor& codes, Tensor& table,
                       int cb_idx, Tensor& output, int n_frames, int codebook_dim, bool accum);

    // GELU-Tanh activation: x = gelu(x) (in-place)
    void gelu_tanh_inplace(Context& ctx, Tensor& input, int n);

    // output = gelu_tanh(gate) * up (element-wise, n elements)
    void gelu_tanh_gate_mul(Context& ctx, Tensor& gate, Tensor& up,
                            Tensor& output, int n);

    // Fused split + gelu_tanh(gate) * up for [rows, 2*inter_dim] gate_up input
    void gelu_tanh_gate_up_mul_fused(Context& ctx, Tensor& gate_up,
                                     Tensor& output, int rows, int inter_dim);

    // In-place scalar multiply: input[i] *= scale
    void scale_inplace(Context& ctx, Tensor& input, float scale, int n);

    // In-place final logit softcap (fp32): x = tanh(x / cap) * cap
    void logit_softcap_inplace(Context& ctx, Tensor& input, float cap, int n);

    // Bias add: input[row, col] += bias[col] (in-place)
    void bias_add_inplace(Context& ctx, Tensor& input, Tensor& bias, int rows, int cols);

    // 残差连接: a += b (in-place)
    void residual_add(Context& ctx, Tensor& a, Tensor& b, int n);

    // 复制 tensor: dst = src
    void copy_tensor(Context& ctx, Tensor& src, Tensor& dst, int n);

    // Split fused projection output:
    // qkv: [seq_len, q_dim + kv_dim + kv_dim] -> q/k/v
    void split_qkv(Context& ctx, Tensor& qkv, Tensor& q, Tensor& k, Tensor& v,
                   int seq_len, int q_dim, int kv_dim);
    void split_qkv_bias(Context& ctx, Tensor& qkv, Tensor& bias,
                        Tensor& q, Tensor& k, Tensor& v,
                        int seq_len, int q_dim, int kv_dim);

    // Split fused FFN projection output:
    // gate_up: [seq_len, 2 * ff_dim] -> gate/up
    void split_gate_up(Context& ctx, Tensor& gate_up, Tensor& gate, Tensor& up,
                       int seq_len, int ff_dim);

    // Split fused linear-attention projection output:
    // linear_all: [seq_len, qkv_dim + z_dim + a_dim + b_dim]
    //   -> qkv: [seq_len, qkv_dim]
    //   -> z:   [seq_len, z_dim]
    //   -> a:   [seq_len, a_dim]
    //   -> b:   [seq_len, b_dim]
    void split_linear_all(Context& ctx, Tensor& linear_all, Tensor& qkv,
                          Tensor& z, Tensor& a, Tensor& b,
                          int seq_len, int qkv_dim, int z_dim,
                          int a_dim, int b_dim);

    // Split gated attention Q projection output where per-head layout is
    // [q_head | gate_head] and heads are packed consecutively:
    // q_gate: [seq_len, num_heads * (2 * head_dim)]
    //   -> q:    [seq_len, num_heads * head_dim]
    //   -> gate: [seq_len, num_heads * head_dim]
    void split_q_gate(Context& ctx, Tensor& q_gate, Tensor& q, Tensor& gate,
                      int seq_len, int num_heads, int head_dim);

    // Direct split of packed QGKV:
    // src:  [seq_len, num_heads * (2 * head_dim) + 2 * (num_kv_heads * head_dim)]
    // q:    [seq_len, num_heads * head_dim]
    // gate: [seq_len, num_heads * head_dim]
    // k:    [seq_len, num_kv_heads * head_dim]
    // v:    [seq_len, num_kv_heads * head_dim]
    void split_qgkv(Context& ctx, Tensor& src, Tensor& q, Tensor& gate,
                    Tensor& k, Tensor& v, int seq_len,
                    int num_heads, int num_kv_heads, int head_dim);

    // Argmax: 返回 logits 中最大值索引 (旧版，带内部分配)
    int argmax(Context& ctx, Tensor& logits, int vocab_size);

    // Argmax: 将结果写入预先分配好的 d_result 显存指针，避免内部的 allocation 和 sync
    void argmax(Context& ctx, Tensor& logits, int vocab_size, int* d_result);

    // Batched argmax for 1..N dense logits rows [rows, vocab_size] -> d_results[rows].
    // Bitwise/tie-break identical to calling argmax() per row in one launch.
    void argmax_rows(Context& ctx, Tensor& logits, int vocab_size, int rows, int* d_results);

    // Top-k sampling with temperature
    int topk_sample(Context& ctx, Tensor& logits, int vocab_size,
                    float temperature, int top_k);

    // Set sampling RNG seed for deterministic sampling runs.
    void set_sampling_seed(uint64_t seed);

    // Draw a single uniform random number in [0, 1) from the sampling RNG.
    float next_sampling_uniform();

    // Apply repetition/presence/frequency penalties to logits (CPU side).
    // logits_f: float logits array on CPU (size = vocab_size)
    // generated_ids: all tokens generated so far in this turn
    void apply_penalties(float* logits_f, int vocab_size,
                         const std::vector<int>& generated_ids,
                         float repetition_penalty,
                         float presence_penalty,
                         float frequency_penalty);

    // Unified sampling: D2H logits → penalties → temperature → top-k → sample/argmax
    // Returns sampled token ID.
    int sample_with_config(Context& ctx, Tensor& logits, int vocab_size,
                           const GenerationConfig& gen_config,
                           const std::vector<int>& generated_ids);

    // Explicit request-owned RNG for interleaved sessions. The legacy overload
    // retains its thread-local seed behavior.
    int sample_with_config(Context& ctx, Tensor& logits, int vocab_size,
                           const GenerationConfig& gen_config,
                           const std::vector<int>& generated_ids,
                           std::mt19937& rng);

    // Check whether the current generation config can use the device-side
    // no-penalty sampling fast path.
    bool can_use_device_sampling(int vocab_size, const GenerationConfig& gen_config);

    // Device-side sampling for the no-penalty fast path. Writes sampled token ID
    // to d_result without forcing a host synchronization.
    void sample_with_config_device(Context& ctx, Tensor& logits, int vocab_size,
                                   const GenerationConfig& gen_config,
                                   float random_u, int* d_result);

    // Gemma4 MoE router (host). Applies unweighted RMSNorm, scale and
    // root_size, projects to expert logits, softmax over all experts, top-k,
    // renormalize, then multiplies by per_expert_scale.
    void gemma4_router_host(const float* hidden, const float* scale,
                            const float* proj, const float* per_expert_scale,
                            int tokens, int hidden_size, int num_experts,
                            int top_k, std::vector<int>& expert_ids,
                            std::vector<float>& expert_weights);

    // DiffusionGemma block-diffusion device sampling helpers.
    void diffusion_argmax_device(Context& ctx, const float* logits_dev,
                                 int* tokens_dev, int rows, int cols);
    void diffusion_softmax_entropy_device(Context& ctx, const float* logits_dev,
                                          float* entropy_dev, int rows, int cols);
    void diffusion_gumbel_sample_device(Context& ctx, const float* logits_dev,
                                        const uint32_t* seeds_dev,
                                        uint32_t* mt_states_dev,
                                        int* tokens_dev, int rows, int cols);

    // DiffusionGemma block-diffusion host sampling helpers.
    // logits: [rows, cols] bf16; probs: [rows, cols] bf16; entropy: [rows].
    void diffusion_softmax_entropy(const bf16* logits, bf16* probs,
                                   float* entropy, int rows, int cols);
    // out[i] = logits[i] / temperature
    void diffusion_temperature_scale(const float* logits, float* out,
                                     int rows, int cols, float temperature);
    // Entropy-bound acceptance: sum_i^k entropy_i - max(...k) <= bound.
    // entropy: [rows, cols] (rows = batch, cols = canvas positions).
    // accept: [rows, cols] uint8, 1 = accept denoiser token, 0 = keep current.
    void diffusion_accept_mask(const float* entropy, int rows, int cols,
                               float entropy_bound, uint8_t* accept);
    // argmax over cols for each row (host).
    void diffusion_argmax(const float* logits, int* tokens, int rows, int cols);
    // Gumbel-max sampling: tokens[r] = argmax_c logits[r,c] + gumbel(uniform).
    void diffusion_gumbel_sample(const float* logits, const float* uniforms,
                                 int* tokens, int rows, int cols);
    // Renoising: draws a fresh random canvas (mt19937 seeded with `seed`,
    // row-major over every position), keeps accepted positions.
    void diffusion_renoise(int* canvas, const uint8_t* accept, int rows,
                           int cols, int vocab_size, uint64_t seed,
                           int* new_canvas);

    // Vision patchify + normalize: RGB u8 -> patch rows bf16
    // patches: [num_patches, 3 * patch_size * patch_size]
    void vision_patchify_rgb_u8(Context& ctx, const uint8_t* rgb_device, Tensor& patches,
                                int width, int height, int patch_size,
                                float mean0, float mean1, float mean2,
                                float std0, float std1, float std2);

    // Vision position embedding add with optional bilinear interpolation.
    void vision_add_position_embedding(Context& ctx, Tensor& tokens, Tensor& pos_embed,
                                       int patch_grid_w, int patch_grid_h, int hidden_size);

    // Reorder tokens into merge-block order expected by Qwen3.5 vision blocks.
    void vision_reorder_merge_blocks(Context& ctx, Tensor& src, Tensor& dst,
                                     int grid_w, int grid_h, int hidden_size, int merge_size);

    // Vision mRoPE in-place for [num_tokens, num_heads * head_dim].
    void vision_mrope_inplace(Context& ctx, Tensor& x,
                              int num_tokens, int num_heads, int head_dim,
                              const int* pos_y, const int* pos_x);

    // Physical transpose: dst = src^T
    // src: [R, C], dst: [C, R]
    void transpose(Context& ctx, Tensor& src, Tensor& dst);



    // Sinusoidal position embedding (in-place add, used by audio encoder).
    // input: [seq_len, d_model] bf16, modified in-place.
    void sinusoidal_position_embedding(Context& ctx, Tensor& input,
                                       int seq_len, int d_model,
                                       float max_timescale = 10000.0f);

    // Native bf16 GEMV: output[rows, M] = input[rows, K] × weight[M, K]^T
    // Cooperative SG=16 kernel, ~2-3× faster than oneDNN for 1..4 token decode.
    void bf16_gemv_bf16(Context& ctx,
                        Tensor& weight,   // [M, K] bf16 (row-major)
                        const bf16* input, // [rows, K] bf16
                        bf16* output,      // [rows, M] bf16
                        int M, int K,
                        int rows = 1);


    // 2D Prefetch helper for A770
    template <typename T, int Rows, int Cols>
    struct Prefetch2D {
        static inline void prefetch(const T* ptr, int stride, int lid, int wg_size) {
            constexpr int total_items = Rows * Cols;
            for (int idx = lid * 16; idx < total_items; idx += wg_size * 16) {
                int r = idx / Cols;
                int c = idx % Cols;
                if (r < Rows && c < Cols) {
                    sycl::ext::oneapi::experimental::prefetch(ptr + r * stride + c);
                }
            }
        }
    };

    void fused_head_rms_norm_rope_qkv(
        Context& ctx, Tensor& q, Tensor& k, Tensor& v,
        Tensor& q_norm, Tensor& k_norm, Tensor& v_norm,
        int seq_len, int start_pos, int num_heads, int num_kv_heads, int head_dim,
        int rotary_dim, float theta, float eps, bool proportional);

    void fused_post_attn_residual_norms(
        Context& ctx, Tensor& hidden, Tensor& attn_o, Tensor& post_attn_ln,
        Tensor& pre_ff_ln, Tensor& pre_ff_ln_2, Tensor& router_scale,
        Tensor& mlp_normed, Tensor& moe_normed, Tensor& router_scaled,
        int seq_len, int hidden_size, float eps);

    void fused_post_ff_norm_residual_scale(
        Context& ctx, Tensor& hidden, Tensor& ff1, Tensor& ff2, Tensor& post_ff_ln,
        float layer_scalar, int seq_len, int hidden_size, float eps);

    void logits_row_max_inv_sum(
        Context& ctx, const float* logits_ptr, float* row_max_ptr,
        float* row_inv_sum_ptr, int rows, int vocab);

    void router_topk_device(
        Context& ctx, const bf16* router_scores_ptr, const bf16* per_expert_scale_ptr,
        int* expert_ids_dev, float* expert_weights_dev,
        int tokens, int num_experts, int top_k);


    void fused_post_logits_transform_stats_argmax(
        Context& ctx, const bf16* logits_bf16, float* logits_f32,
        int* argmax_dev, float* entropy_dev,
        float* row_max_dev, float* row_inv_sum_dev,
        float cap, float temperature, int rows, int cols);

    void diffusion_accept_renoise_device(
        Context& ctx, const float* entropy_dev, const int* denoiser_dev,
        const int* prev_canvas_dev, int* new_canvas_dev,
        const uint32_t* seeds_dev, float entropy_bound, int vocab_size,
        int num_canvases, int canvas_len);
} // namespace ops
