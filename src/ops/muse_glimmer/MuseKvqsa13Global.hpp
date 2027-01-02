#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <aurex/aurex.hpp>
#include <level_zero/ze_api.h>
#include <sycl/sycl.hpp>

namespace ops {

struct MuseTreeVerifyCtrl;

using bf16 = sycl::ext::oneapi::bfloat16;

// Clean-room Apache-2.0 Muse Glimmer 1.5-30B 13-Global-Layer KVQSA Sparse Attention
// adapter (loads muse_kvqsa_13global.safetensors, rope_theta=0, block_size=4, 4x128).
// Only active when AILA_MUSE_KVQSA_MODEL is set; zero overhead when disabled.
class MuseKvqsa13Global {
public:
    static constexpr int kHeads = 4;
    static constexpr int kDim = 128;
    static constexpr int kBlockSize = 4;
    static constexpr int kPageSize = 64;
    static constexpr int kRawRing = 64;
    static constexpr int kHistBins = 1024;
    static constexpr int kDefaultSinkPages = 2;   // 128 tokens
    static constexpr int kDefaultRecentPages = 4; // 256 tokens

    struct SessionState {
        int max_blocks = 0;
        int n_global = 0;
        int max_pages = 0;
        // Per local global layer (0..n_global-1)
        std::vector<sycl::half*> k_blk;    // [max_blocks, 128] FP16
        std::vector<float*> k_raw_ring;    // [64, 128] FP32
        // Shared per-session scratch
        float* proj_f = nullptr;           // [max_proj_rows, 640] FP32
        int proj_rows_cap = 0;
        sycl::half* q_h = nullptr;         // [16, 4, 128] FP16 (max verify rows = 16)
        sycl::half* q_h_prefill = nullptr; // [q_h_prefill_cap, 4, 128] FP16 (lazy for sparse prefill)
        int q_h_prefill_cap = 0;
        // C12-2c v4: tiny (~2 MiB) VRAM gather buffer for host-resident sparse prefill.
        int8_t* gather_k = nullptr;
        int8_t* gather_v = nullptr;
        float* gather_ks = nullptr;
        float* gather_vs = nullptr;
        int gather_cap = 0;
        int gather_kv_heads = 0;
        float* scores = nullptr;           // [max_blocks] FP32
        uint32_t* hist = nullptr;          // [kHistBins] uint32
        int32_t* active_blocks = nullptr;  // [max_active_blocks] int32 (compacted selected + pinned)
        int32_t* active_count = nullptr;   // [1] int32
        uint32_t* compact_wg_counts = nullptr; // [32] uint32 for multi-WG deterministic compaction
        float* compact_cutoff = nullptr;       // [1] float shared cutoff between count & scatter
        uint64_t* prof_ts = nullptr;           // [7 * n_global] host-visible L0 timestamps (AILA_MUSE_KVQSA_PROF=1)
        double ts_ns_per_tick = 0.0;
        int active_cap = 0;
        sycl::queue* q = nullptr;

        ~SessionState();
        SessionState() = default;
        SessionState(const SessionState&) = delete;
        SessionState& operator=(const SessionState&) = delete;
        SessionState(SessionState&& o) noexcept;
        SessionState& operator=(SessionState&& o) noexcept;
    };

    ~MuseKvqsa13Global();
    MuseKvqsa13Global(const MuseKvqsa13Global&) = delete;
    MuseKvqsa13Global& operator=(const MuseKvqsa13Global&) = delete;

    // Load adapter weights for global layers inside [layer_begin, layer_end).
    // Returns nullptr if path is empty. Throws on invalid/missing tensors.
    static std::unique_ptr<MuseKvqsa13Global> Load(
        sycl::queue& q,
        const std::string& path,
        int hidden_size,
        int layer_begin,
        int layer_end,
        int top_k_blocks = 512,
        int min_sparse_pos = 4096,
        int sink_pages = kDefaultSinkPages,
        int recent_pages = kDefaultRecentPages);

    std::unique_ptr<SessionState> CreateSessionState(sycl::queue& q, int max_seq_len) const;

    // Local global index [0..n_global()-1] for model layer `layer`, or -1 if sliding.
    int GlobalIndex(int layer) const noexcept;
    int NumGlobal() const noexcept { return n_global_; }
    int TopKBlocks() const noexcept { return top_k_blocks_; }
    int MinSparsePos() const noexcept { return min_sparse_pos_; }
    size_t WeightVramBytes() const noexcept { return weight_vram_bytes_; }

    // Prefill (rows >= 1): project K only, RMSNorm with k_norm, update seam ring,
    // and mean-pool + RMSNorm (k_block_norm) any newly closed 4-token blocks into k_blk.
    void PrefillKeys(sycl::queue& q, SessionState& st, int gi,
                     int start_pos, int rows, const bf16* normed_x);

    // Decode (rows == 1): project [Q|K], norm, update seam ring & close block if (pos&3)==3.
    // If pos >= min_sparse_pos_, scores prior blocks, selects deterministic top-K via
    // 1024-bin histogram, writes compacted block ids into st.active_blocks / st.active_count,
    // and returns true (caller should run SparseAttentionDecodeInt8D128).
    bool DecodeUpdateAndSelect(sycl::queue& q, SessionState& st, int gi,
                               int pos, const bf16* normed_x, int* out_num_cand_blocks = nullptr);

    // Sparse GQA-16 INT8 dp4a decode attention over st.active_blocks[0..active_count-1]
    // (each block is 4 contiguous tokens) plus tail tokens [tail_start, pos].
    bool SparseAttentionDecodeInt8D128(
        sycl::queue& q,
        const SessionState& st,
        const bf16* q_ptr,
        const int8_t* k_i8,
        const int8_t* v_i8,
        const float* k_scale,
        const float* v_scale,
        const bf16* gate_ptr,
        bf16* out_ptr,
        int pos,
        int num_heads,
        int num_kv_heads,
        int cache_rows) const;

    // L0 graph-safe decode: appends KVQSA [Q|K] proj + norm + block-close + score/hist +
    // deterministic compact + Split-K=16 ESIMD dp4a Stage-1 sparse/dense INT8 attention.
    // Caller must append ops::append_muse_gi8_stage2_l0 afterwards (after a barrier).
    bool AppendDecodeL0(
        aurex::Context& actx,
        ze_command_list_handle_t cl,
        SessionState& st,
        int gi,
        const bf16* normed_x,
        const bf16* q_ptr,
        const int8_t* k_i8,
        const int8_t* v_i8,
        const float* k_scale,
        const float* v_scale,
        float* partials,
        const aurex::GraphControl* d_ctrl,
        int num_heads,
        int num_kv_heads,
        int cache_rows) const;

    // C12-2c v3: Sparse KVQSA prefill attention (rows > 16) using precomputed k_blk.
    // Falls back (returns false) when candidate blocks <= top_k_blocks_.
    bool PrefillSparseAttentionInt8D128(
        sycl::queue& q,
        SessionState& st,
        int gi,
        const bf16* normed_x,
        const bf16* q_ptr,
        const int8_t* k_i8,
        const int8_t* v_i8,
        const float* k_scale,
        const float* v_scale,
        const bf16* gate_ptr,
        bf16* out_ptr,
        int rows,
        int start_pos,
        int num_heads,
        int num_kv_heads,
        int cache_rows,
        bool kv_on_host = false) const;

    // C12-2d: Multi-row verify (rows in [1..16]) L0 sparse/dense INT8 attention.
    // Reuses k_raw_ring safely (rollback positions are overwritten before unpinning recent_pages).
    bool AppendVerifyL0(
        aurex::Context& actx,
        ze_command_list_handle_t cl,
        SessionState& st,
        int gi,
        const bf16* normed_x,
        const bf16* q_ptr,
        const int8_t* k_i8,
        const int8_t* v_i8,
        const float* k_scale,
        const float* v_scale,
        float* partials,
        const aurex::GraphControl* d_ctrl,
        int rows,
        int num_heads,
        int num_kv_heads,
        int cache_rows,
        const MuseTreeVerifyCtrl* d_tree = nullptr) const;

private:
    MuseKvqsa13Global() = default;

    sycl::queue* q_ = nullptr;
    int hidden_ = 0;
    int layer_begin_ = 0;
    int layer_end_ = 0;
    int n_global_ = 0;
    int top_k_blocks_ = 512;
    int min_sparse_pos_ = 4096;
    int sink_pages_ = kDefaultSinkPages;
    int recent_pages_ = kDefaultRecentPages;
    float eps_ = 1e-5f;
    size_t weight_vram_bytes_ = 0;
    std::vector<int> layer_to_global_;
    std::vector<bf16*> w_qk_;   // [640, hidden] BF16 (first 512 Q, last 128 K)
    std::vector<float*> norms_; // [3 * 128] FP32 = q_norm, k_norm, k_block_norm
};

} // namespace ops
