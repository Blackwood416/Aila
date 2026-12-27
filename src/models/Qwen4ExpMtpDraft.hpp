#pragma once

// Checkpoint-backed Qwen4Exp MTP (multi-token prediction) draft head.
// Semantics source: vLLM qwen4_exp/nvidia/mtp.py, residual_linear_shared,
// scheme A. Target and draft share the embedding table and LM head, but never
// KV state. The shared instance owns the draft weights, projections, its own
// 64-slot GPU expert cache and reusable decode scratch; each State owns only
// the draft KV and indexer tensors.

#include "../core/Context.hpp"
#include "../core/Tensor.hpp"
#include "../ops/Bnb4BitLinear.hpp"
#include "../ops/MoeExpertOps.hpp"
#include "../ops/Ops.hpp"
#include "../utils/SafeTensors.hpp"
#include "Qwen4ExpBnb4Backend.hpp"
#include <aurex/ops_hc_moe.hpp>

#include <array>
#include <optional>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

class Qwen4ExpMtpDraft {
public:
    static constexpr int kMtpBatchEmbedTile = 512;
    static constexpr int kMtpStreamResidentTokens = 16384;
    struct State {
        uint64_t state_id = 0;
        uint64_t buffer_gen = 0;
        Qwen4ExpLayerCache cache;
        int capacity = 0;
        int kv_host_allocated_tokens = 0;
        bool kv_host_int8 = false;
        bool gpu_suspended = false;
        std::vector<sycl::ext::oneapi::bfloat16> suspended_indexer_k_tail;
        std::vector<sycl::ext::oneapi::bfloat16> suspended_indexer_compressed_k;
        std::vector<uint8_t> suspended_k;
        std::vector<uint8_t> suspended_v;
        std::vector<float> suspended_k_scale;
        std::vector<float> suspended_v_scale;
        std::vector<sycl::ext::oneapi::bfloat16> suspended_indexer_k;
        int suspended_token_count = 0;
    };

    static bool ShouldStreamKv(int capacity) noexcept {
        return capacity > kMtpStreamResidentTokens;
    }
    static size_t StateDeviceBytes(int capacity, std::optional<bool> int8KvOverride = std::nullopt);

    Qwen4ExpMtpDraft(Context& ctx, Qwen4ExpBnb4Backend& target, ModelWeights& weights);
    ~Qwen4ExpMtpDraft();

    std::unique_ptr<State> CreateState(int capacity);
    void EnsureKvHostCapacity(State& state, int requiredTokens);
    void SuspendState(State& state, int validTokenCount);
    void ResumeState(State& state);

    void Step(State& state, const sycl::ext::oneapi::bfloat16* hidden, int token,
              int position, bool kvOnly = false,
              void (*onBeforeCpuCold)(void*) = nullptr, void* onBeforeCpuColdCtx = nullptr,
              int* greedyOutToken = nullptr, float* greedyOutMargin = nullptr,
              bool syclQueueIdle = false, int asyncKvSlot = -1);
    void StepBatchKvOnly(State& state, const sycl::ext::oneapi::bfloat16* hidden,
                         const int* tokens, int count, int startPosition);
    bool TryCopyHiddenL0Async(sycl::ext::oneapi::bfloat16* dst,
                              const sycl::ext::oneapi::bfloat16* src, size_t elems,
                              uint64_t state_id = 0);
    void FlushAsyncL0Kv();
    void InvalidateState(uint64_t state_id) noexcept;
    bool LastStepUsedL0() const noexcept;
    int NumExpertSlots() const noexcept { return num_slots_; }

private:
    static constexpr int kMaxMtpExperts = 512;
    static constexpr int kMaxMtpExpertsPerStep = 16;
    static constexpr int kMtpBlocksize = 64;
    static constexpr int kMtpNestedBlocksize = 256;

    int num_experts_ = 512;
    int num_slots_ = 64;
    int top_k_ = 10;
    int hidden_ = 2560;
    int hc_hidden_ = 10240;
    int hc_lowrank_ = 320;
    int intermediate_ = 640;
    int shared_inter_ = 640;
    int q_heads_ = 24;
    int kv_heads_ = 2;
    int head_dim_ = 256;
    int q_dim_ = 6144;
    int kv_dim_ = 512;
    int q_proj_dim_ = 12288;
    int fused_qkv_dim_ = 13312;
    float eps_ = 1e-6f;

    struct SlotLayout {
        size_t gu_packed_bytes = 0;
        size_t gu_absmax_bytes = 0;
        size_t dn_packed_bytes = 0;
        size_t dn_absmax_bytes = 0;
        size_t gu_packed_offset = 0;
        size_t gu_absmax_offset = 0;
        size_t dn_packed_offset = 0;
        size_t dn_absmax_offset = 0;
        size_t slot_bytes = 0;
    };

    struct SlotEntry {
        int expert = -1;
        uint64_t last_used = 0;
        sycl::event reader{};
        bool reader_valid = false;
    };

    static void Require(bool ok, const std::string& message);
    Tensor Allocate(int rows, int cols,
                    aila::DType type = aila::DType::bf16);
    Tensor* Norm(const std::string& name, bool addOneBf16 = false);
    void Quant(const std::string& name, Bnb4BitLinear& projection);
    void Quant(const std::string& name, Projection& projection);
    void EraseFusedSource(const std::string& name);
    void Hc(const std::string& prefix, Qwen4ExpHyperConnectionLayer& hc, bool inject);

    void InitExpertCache();
    void ReleaseExpertCache() noexcept;
    std::optional<sycl::event> AcquireExperts(const int* expert_ids, int count, int* out_slots);
    void StageExpert(uint8_t* dst, int expert) const;
    void BuildSlotDev(int slot, int expert, ops::MoeExpertSlotDev& out) const;
    void RecordSlotReaders(const int* slots, int count, const sycl::event& consumer);

    Context& ctx_;
    Qwen4ExpBnb4Backend& target_;
    ModelWeights& weights_;

    Qwen4ExpLayer layer_;
    Qwen4ExpHyperConnectionLayer mixer_;
    Bnb4BitLinear fcEmbedding_;
    Bnb4BitLinear fcHidden_;
    Tensor* normEmbedding_ = nullptr;
    Tensor* normHidden_ = nullptr;
    Tensor embed_;
    Tensor embedNorm_;
    Tensor embedFc_;
    Tensor hiddenNorm_;
    Tensor draftH_;
    Tensor draftDown_;
    // Reusable scratch for streamed MTP KV resolution and batched tail-only indexer K.
    Tensor resolvedBlocks_;
    Tensor resolvedTailIndices_;
    Tensor indexerKStage_;
    // USM host staging for one embedding row. A dedicated host block plus the
    // async H2D event keeps the row upload off the compute queue's critical
    // path: the blocking ctx_.memcpy_h2d would otherwise drain the queue on
    // every draft step.
    static constexpr int kMtpHostEmbedRing = 64;
    sycl::ext::oneapi::bfloat16* hostEmbed_ = nullptr;
    std::array<sycl::event, kMtpHostEmbedRing> hostEmbedEvents_{};
    uint64_t hostEmbedTick_ = 0;
    HostTensorView embeddingTable_;

    sycl::ext::oneapi::bfloat16* batchEmbedHost_ = nullptr;
    sycl::event batchEmbedEvent_{};
    void FreeHostEmbed() noexcept;

    SlotLayout layout_{};
    Bnb4BitHostWeightRef gu_{};
    Bnb4BitHostWeightRef dn_{};
    uint8_t* slot_pool_dev_ = nullptr;
    uint8_t* slot_staging_host_ = nullptr;
    float* gu_nested_absmax_dev_ = nullptr;
    float* dn_nested_absmax_dev_ = nullptr;
    float* gu_nested_quant_map_dev_ = nullptr;
    float* dn_nested_quant_map_dev_ = nullptr;
    size_t gu_nested_per_expert_ = 0;
    size_t dn_nested_per_expert_ = 0;
    float gu_nested_offset_ = 0.0f;
    float dn_nested_offset_ = 0.0f;
    std::vector<SlotEntry> slot_pool_;
    std::array<ops::MoeExpertSlotHost, kMaxMtpExperts> host_slots_{};
    std::array<sycl::event, kMaxMtpExpertsPerStep> staging_copy_{};
    std::array<bool, kMaxMtpExpertsPerStep> staging_copy_valid_{};
    std::unique_ptr<sycl::queue> copy_q_;
    uint64_t tick_ = 0;

    // Native Level Zero single-submit Draft execution (active when all draft experts fit on GPU).
    struct L0DraftCache;
    std::unique_ptr<L0DraftCache> l0_cache_;
    aurex::MoeNf4NestedSlotDesc* d_draft_slots_ = nullptr;
    int32_t* d_draft_slot_map_ = nullptr;
    std::vector<aurex::MoeNf4NestedSlotDesc> h_draft_slots_;
    std::vector<int32_t> h_draft_slot_map_;
    bool draft_slot_map_dirty_ = false;
    bool TryStepL0(State& state, const sycl::ext::oneapi::bfloat16* hidden, int token,
                   int position, bool kvOnly,
                   void (*onBeforeCpuCold)(void*), void* onBeforeCpuColdCtx,
                   int* greedyOutToken, float* greedyOutMargin,
                   bool syclQueueIdle, int asyncKvSlot);
    void ReleaseL0DraftCache() noexcept;

    std::array<ops::MoeExpertSlotDev, kMaxMtpExpertsPerStep> slots_{};
    std::array<int, kMaxMtpExpertsPerStep> slotIds_{};
    sycl::event slot_ready_{};
    bool slot_ready_valid_ = false;

    // Pinned host descriptors for Aurex ESIMD Nested256 MoE decode on draft GPU experts.
    aurex::MoeNf4NestedSlotDesc* esimdSlotsHost_ = nullptr;
    int* esimdRanksHost_ = nullptr;

    // Lightweight async adaptive hot-expert replacement on copy_q_ (zero extra VRAM).
    static constexpr int kMaxDraftPendingSwaps = 2;
    std::array<float, kMaxMtpExperts> routeScore_{};
    uint64_t draftStepCount_ = 0;
    int pendingSwapCount_ = 0;
    std::array<int, kMaxDraftPendingSwaps> pendingSwapSlots_{};
    std::array<int, kMaxDraftPendingSwaps> pendingSwapExperts_{};
    sycl::event pendingSwapEvent_{};
    void CompletePendingDraftSwaps();
    void ScheduleDraftSwaps(const std::vector<bool>& used_slot,
                            const std::array<bool, kMaxMtpExperts>& resident_expert);
};
