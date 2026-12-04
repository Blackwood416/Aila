#pragma once

#include <aurex/aurex.hpp>
#include <level_zero/ze_api.h>

#include <array>
#include <cstdint>
#include <memory>

struct Qwen4ExpL0DecodePlan {
    static constexpr int kMaxLayers = 48;
    static constexpr int kMaxTopK = 32;

    aurex::Context* actx = nullptr;
    uint64_t session_id = 0;
    uint64_t runtime_gen = 0;
    uint64_t topology_gen = 0;
    int session_capacity = 0;
    int rows = 1;
    bool lm_head_q8 = false;
    bool compiled = false;

    // Fingerprint of fixed external buffer addresses used during recording.
    const void* hidden4_ptr = nullptr;
    const void* x_ptr = nullptr;
    const void* y_ptr = nullptr;
    const void* logits_ptr = nullptr;
    const void* x_host_ptr = nullptr;
    const void* cpu_out_host_ptr = nullptr;
    const void* verify_down_ptr = nullptr;
    const void* linear_inputs_ptr = nullptr;

    // Single-queue architecture on actx->ze_compute_queue() (zero cross-queue WDDM context switches).
    // Active strictly in dense full-attention phase (cached_len <= 2051, BF16 resident KV) where all
    // 48 layers run in native Level Zero with zero L0<->SYCL ping-pong:
    //   embed_cl        : 4x 5KB embed->hidden4 + d_ctrl + d_conv_heads upload (batched w/ layer_cl[0])
    //   layer_cl[L]     : Linear (36L) or Dense Full Attention (12L) pre-MoE + router + shared
    //   acc_cl[L]       : Static moe_ordered_accumulate for layer L (reads per-layer pinned r2r/weights)
    //   hot_cl[L][h]    : Lazily recorded static hot expert CLs for hit_count h in 1..top_k
    //   dyn_hot_cl[L]   : Recyclable CL for 256B indexer_k copy (12 Full layers) or rare GPU cold staging
    //   head_cl         : Final mixer HC + Q8 LM Head
    ze_command_list_handle_t embed_cl = nullptr;
    std::array<ze_command_list_handle_t, kMaxLayers> layer_cl{};
    std::array<ze_command_list_handle_t, kMaxLayers> acc_cl{};
    std::array<std::array<ze_command_list_handle_t, kMaxTopK + 1>, kMaxLayers> hot_cl{};
    std::array<ze_command_list_handle_t, kMaxLayers> dyn_hot_cl{};
    ze_command_list_handle_t head_cl = nullptr;

    // Device control blocks updated once per token via static embed_cl (zero graph rebuild).
    aurex::GraphControl* d_ctrl = nullptr;
    int* d_conv_heads = nullptr; // [48] s32
    // Pinned host staging mirrors for embed_cl H2D uploads.
    aurex::GraphControl* h_ctrl = nullptr;
    int* h_conv_heads = nullptr; // [48] s32

    // Static Level Zero Event Pool (host-visible, zero cross-queue events).
    //   [0..47] : ev_route(L)  - signaled after router_softmax_topk512 in layer_cl[L]
    //   [48]    : ev_l0_done   - signaled at end of acc_cl[0] before Layer 1 SYCL PLE
    //   [49]    : ev_head_done - signaled at end of head_cl
    static constexpr uint32_t kEvRouteBase = 0;
    static constexpr uint32_t kEvL0Done = 48;
    static constexpr uint32_t kEvHeadDone = 49;
    static constexpr uint32_t kTotalEvents = 56;

    std::unique_ptr<aurex::EventPool> events;

    ze_event_handle_t ev_route(int L) const { return events->event(kEvRouteBase + static_cast<uint32_t>(L)); }
    ze_event_handle_t ev_l0_done() const { return events->event(kEvL0Done); }
    ze_event_handle_t ev_head_done() const { return events->event(kEvHeadDone); }

    void destroy() noexcept {
        if (actx) {
            try {
                actx->sync_compute();
            } catch (...) {
            }
        }
        auto destroy_cl = [](ze_command_list_handle_t& cl) {
            if (cl) {
                (void)zeCommandListDestroy(cl);
                cl = nullptr;
            }
        };
        destroy_cl(embed_cl);
        for (auto& cl : layer_cl) destroy_cl(cl);
        for (auto& cl : acc_cl) destroy_cl(cl);
        for (auto& row : hot_cl) {
            for (auto& cl : row) destroy_cl(cl);
        }
        for (auto& cl : dyn_hot_cl) destroy_cl(cl);
        destroy_cl(head_cl);
        events.reset();
        if (actx && actx->ze_context()) {
            if (d_ctrl) {
                (void)zeMemFree(actx->ze_context(), d_ctrl);
                d_ctrl = nullptr;
            }
            if (d_conv_heads) {
                (void)zeMemFree(actx->ze_context(), d_conv_heads);
                d_conv_heads = nullptr;
            }
            if (h_ctrl) {
                (void)zeMemFree(actx->ze_context(), h_ctrl);
                h_ctrl = nullptr;
            }
            if (h_conv_heads) {
                (void)zeMemFree(actx->ze_context(), h_conv_heads);
                h_conv_heads = nullptr;
            }
        }
        compiled = false;
        actx = nullptr;
    }

    ~Qwen4ExpL0DecodePlan() noexcept { destroy(); }
};
