#pragma once

#include "../core/Context.hpp"
#include "../utils/SafeTensors.hpp"
#include <aurex/ops_mxfp4.hpp>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>
#include <sycl/sycl.hpp>

namespace aila {

using bf16 = sycl::ext::oneapi::bfloat16;

struct Mxfp4SlotGeometry {
    size_t w1_weight_offset = 0;
    size_t w1_weight_bytes = 0;
    size_t w1_scales_offset = 0;
    size_t w1_scales_bytes = 0;
    size_t w2_weight_offset = 0;
    size_t w2_weight_bytes = 0;
    size_t w2_scales_offset = 0;
    size_t w2_scales_bytes = 0;
    size_t slot_bytes = 0;

    static Mxfp4SlotGeometry Make(int L, int Eh);
};

struct MistralLarge5CacheConfig {
    int num_moe_layers = 28;
    int num_experts_per_layer = 512;
    int latent_size = 768;
    int intermediate_size = 4096;
    int top_k = 10;
    float clamp_scale = 16.0f;
    int num_gpu_slots = -1;      // -1 => auto from DXGI VRAM
    int staging_slots = 16;      // per ping-pong bank
    int vram_reserve_mb = 1500;
};

struct MistralLarge5CacheStats {
    uint64_t route_queries = 0;
    uint64_t cache_hits = 0;
    uint64_t cache_misses = 0;
    uint64_t cold_bytes_h2d = 0;

    double hit_rate() const noexcept {
        const uint64_t tot = cache_hits + cache_misses;
        return tot > 0 ? static_cast<double>(cache_hits) / static_cast<double>(tot) : 0.0;
    }
};

// Two-tier OCP MXFP4 expert storage (GPU resident pool + complementary Host RAM arena)
// with double-buffered pinned H2D staging and grouped prefill / dispatched decode.
class MistralLarge5ExpertCache {
public:
    MistralLarge5ExpertCache() = default;
    ~MistralLarge5ExpertCache();

    MistralLarge5ExpertCache(const MistralLarge5ExpertCache&) = delete;
    MistralLarge5ExpertCache& operator=(const MistralLarge5ExpertCache&) = delete;

    // Allocates GPU pool, staging banks, and complementary Host Arena, then streams
    // every MoE layer's experts from ModelWeights (validating no 0xFF E8M0 bytes).
    // `moe_layer_names[l]` is the full safetensors prefix like "language_model.model.layers.3.mlp.".
    bool LoadFromModelWeights(Context& ctx,
                              const ModelWeights& weights,
                              const std::vector<std::string>& moe_layer_prefixes,
                              const MistralLarge5CacheConfig& cfg,
                              std::string* error_message = nullptr);

    // Synthetic initializer for unit tests (populates GPU resident pool + Host Arena).
    bool AllocateSynthetic(Context& ctx,
                           const MistralLarge5CacheConfig& cfg,
                           int num_gpu_slots,
                           std::string* error_message = nullptr);

    void WriteSyntheticExpert(int moe_idx, int expert_id,
                              const uint32_t* w1_w, const uint8_t* w1_s,
                              const uint32_t* w2_w, const uint8_t* w2_s);

    // Executes routed experts for `tokens` rows:
    //   latent_in_bf16: [tokens, L] BF16 (device)
    //   topk_ids_dev  : [tokens, top_k] I32 (device)
    //   rank_acc_f32  : [tokens, top_k, L] F32 (device, overwritten for every valid (t, r))
    void ForwardLayer(Context& ctx,
                      int moe_idx,
                      const bf16* latent_in_bf16,
                      const int32_t* topk_ids_dev,
                      float* rank_acc_f32,
                      int tokens);

    void Release() noexcept;

    int NumGpuSlots() const noexcept { return num_gpu_slots_; }
    int TotalExperts() const noexcept { return total_experts_; }
    size_t GpuPoolBytes() const noexcept { return gpu_pool_bytes_; }
    size_t StagingVramBytes() const noexcept { return staging_vram_bytes_; }
    size_t HostArenaBytes() const noexcept { return host_arena_bytes_; }
    const Mxfp4SlotGeometry& Geometry() const noexcept { return geom_; }
    const MistralLarge5CacheStats& Stats() const noexcept { return stats_; }
    void ResetStats() noexcept { stats_ = {}; }

    static bool ValidateNoE8m0NaN(const uint8_t* scales, size_t bytes);

private:
    bool AllocatePools(Context& ctx, int num_gpu_slots, std::string* error_message);
    void EnsureDispatchScratch(Context& ctx, int max_dispatches);
    void EnsureGroupedScratch(Context& ctx, int max_rows);
    aurex::MoeMxfp4SlotDesc MakeDesc(uint8_t* slot_base) const noexcept;
    uint8_t* HostExpertPtr(int moe_idx, int expert_id) const noexcept;

    Context* ctx_ = nullptr;
    MistralLarge5CacheConfig cfg_{};
    Mxfp4SlotGeometry geom_{};
    int total_experts_ = 0;
    int num_gpu_slots_ = 0;
    size_t gpu_pool_bytes_ = 0;
    size_t staging_vram_bytes_ = 0;
    size_t host_arena_bytes_ = 0;

    // Flat table [num_moe_layers * num_experts_per_layer]: >= 0 GPU slot, -1 host arena
    std::vector<int32_t> slot_table_;

    // GPU resident pool (chunked allocations <= 64 slots)
    std::vector<uint8_t*> gpu_chunks_;
    std::vector<uint8_t*> gpu_slot_ptrs_;
    std::vector<aurex::MoeMxfp4SlotDesc> resident_descs_h_;
    aurex::MoeMxfp4SlotDesc* resident_descs_dev_ = nullptr;

    // Complementary Host RAM arena (aligned_malloc chunks <= 64 experts)
    std::vector<uint8_t*> host_chunks_;
    std::vector<uint8_t*> host_expert_ptrs_;

    // Double-buffered staging (2 banks) + dedicated copy queue
    std::unique_ptr<sycl::queue> copy_q_;
    uint8_t* staging_dev_[2] = {nullptr, nullptr};
    uint8_t* pinned_host_[2] = {nullptr, nullptr};
    aurex::MoeMxfp4SlotDesc* staging_descs_dev_[2] = {nullptr, nullptr};
    std::vector<aurex::MoeMxfp4SlotDesc> staging_descs_h_[2];

    // Reusable execution scratch
    int disp_cap_ = 0;
    bf16* disp_h_dev_ = nullptr;
    int* disp_sel_dev_ = nullptr;
    int* disp_ranks_dev_ = nullptr;
    int* disp_toks_dev_ = nullptr;

    int grp_cap_ = 0;
    bf16* grp_a_dev_ = nullptr;
    bf16* grp_h_dev_ = nullptr;
    float* grp_o_dev_ = nullptr;
    int32_t* grp_off_dev_ = nullptr;

    MistralLarge5CacheStats stats_{};
};

} // namespace aila
