#pragma once

#include <aurex/aurex.hpp>
#include <level_zero/ze_api.h>

#include <array>
#include <cstdint>
#include <memory>

struct Qwen4ExpL0DecodePlan {
    static constexpr int kMaxLayers = 48;
    static constexpr int kMaxFullLayers = 16;
    static constexpr int kMaxTopK = 40;

    aurex::Context* actx = nullptr;
    uint64_t session_id = 0;
    uint64_t session_gen = 0;
    uint64_t runtime_gen = 0;
    uint64_t topology_gen = 0;
    int session_capacity = 0;
    int rows = 1;
    int num_full_layers = 0;
    int num_resident_slots = 0;
    int sdpa_split = 64;
    bool lm_head_q8 = false;
    bool lm_head_nf4 = false;
    bool lm_head_mlx = false;
    bool is_mlx4 = false;
    bool is_awq_g128 = false;
    bool ple_l0_enabled = false;
    bool sparse_phase = false;
    bool kv_stream_enabled = false;
    bool kv_int8 = false;
    bool tail_only = false;
    bool head_argmax_enabled = false;
    bool monolithic_enabled = false; // single-submit full_cl synchronized via L0 hardware events
    bool cross_session_batch = false;
    uint32_t sparse_mask = 0;
    uint64_t lru_tick = 0;
    bool compiled = false;
    std::array<uint64_t, 4> batch_session_ids{};
    std::array<uint64_t, 4> batch_session_gens{};
    std::array<int, 4> batch_session_caps{};
    std::array<const void*, 4> batch_k_ptr0{};
    std::array<const void*, 4> batch_v_ptr0{};
    std::array<const void*, 4> batch_k_scale_ptr0{};
    std::array<const void*, 4> batch_v_scale_ptr0{};
    std::array<const void*, 4> batch_indexer_k_ptr0{};
    std::array<const void*, 4> batch_compressed_k_ptr0{};
    std::array<const void*, 4> batch_page_table_ptr0{};
    std::array<const void*, 4> batch_lin_ptr0{};
    std::array<const void*, 4> batch_ple_conv_ptr{};

    uint64_t resident_desc_gen = 0;
    std::array<int, kMaxLayers> full_layer_of{};

    // Fingerprint of fixed external buffer addresses used during recording.
    const void* hidden4_ptr = nullptr;
    const void* x_ptr = nullptr;
    const void* y_ptr = nullptr;
    const void* logits_ptr = nullptr;
    const void* moe_h_ptr = nullptr;
    const void* partials_ptr = nullptr;
    const void* x_host_ptr = nullptr;
    const void* cpu_out_host_ptr = nullptr;
    const void* verify_down_ptr = nullptr;
    const void* linear_inputs_ptr = nullptr;
    const void* dflash2_aux_ptr = nullptr;
    const void* dflash2_linear_ptr = nullptr;
    const void* slot_table_dev_ptr = nullptr;
    const void* qsa_scores_ptr = nullptr;
    const void* qsa_active_ptr = nullptr;
    const void* qsa_resolved_ptr = nullptr;
    const void* k_ptr0 = nullptr;
    const void* v_ptr0 = nullptr;
    const void* k_scale_ptr0 = nullptr;
    const void* v_scale_ptr0 = nullptr;
    const void* indexer_k_ptr0 = nullptr;
    const void* compressed_k_ptr0 = nullptr;
    const void* page_table_ptr0 = nullptr;
    const void* ple_conv_state_ptr = nullptr;
    uint64_t ple_workspace_gen = 0;

    // Single-queue native Level Zero architecture on actx->ze_compute_queue()
    // covering full 262K context (BF16/INT8 KV, resident & streamed KV, dense <=2051 & sparse QSA >2051):
    //   sync_slots_cl   : Static H2D copy h_resident_slots -> d_resident_slots (submitted only on swap gen change)
    //   embed_cl        : 4x embed->hidden4 + d_ctrl + d_conv_heads (+ d_kv_segs if streamed)
    //   layer_cl[L]     : Linear (36/30L) or Full Attention (12/10L) + router + shared + device-routed MoE hot experts
    //   acc_cl[L]       : Static moe_ordered_accumulate for layer L (reads per-layer pinned r2r/weights)
    //   dyn_hot_cl[L]   : Recyclable CL for rare GPU cold staging overflow only
    //   head_cl         : Final mixer HC + Q8 LM Head
    ze_command_list_handle_t sync_slots_cl = nullptr;
    ze_command_list_handle_t embed_cl = nullptr;
    ze_command_list_handle_t ple_cl = nullptr;
    std::array<ze_command_list_handle_t, kMaxLayers> layer_cl{};
    std::array<ze_command_list_handle_t, kMaxLayers> acc_cl{};
    std::array<ze_command_list_handle_t, kMaxLayers> dyn_hot_cl{};
    ze_command_list_handle_t head_cl = nullptr;
    // Monolithic single-submit command list (embed + all layers + PLE + head + argmax)
    // synchronized with host CPU cold experts via L0 hardware events (WaitOnEvents / HostSignal).
    ze_command_list_handle_t full_cl = nullptr;

    // Device control blocks updated once per token via static embed_cl (zero graph rebuild).
    aurex::GraphControl* d_ctrl = nullptr;
    int* d_conv_heads = nullptr; // [rows * 48] s32
    int* d_ple_conv_head = nullptr; // [1] s32
    aurex::MoeNf4NestedSlotDesc* d_resident_slots = nullptr; // [num_resident_slots]
    aurex::MoeMlx4SlotDesc* d_resident_mlx4_slots = nullptr; // [num_resident_slots] (MLX4 only)
    aurex::MoeAwqG128SlotDesc* d_resident_awq_slots = nullptr; // [num_resident_slots] (AWQ g128 only)
    int32_t* d_argmax_scratch = nullptr;                     // [rows * 320] s32
    aurex::ArgmaxMarginResult* d_argmax_out = nullptr;       // [rows]
    aurex::KvStreamWriteDesc* d_kv_segs = nullptr;   // [num_full_layers] (streamed KV only)
    aurex::QsaKvStreamMapDesc* d_kv_maps = nullptr;  // [num_full_layers] (streamed KV only)
    float* d_sdpa_partials = nullptr;                        // fallback only if buf_.decode_attn_partials too small

    // Pinned host staging mirrors for embed_cl / sync_slots_cl H2D uploads.
    aurex::GraphControl* h_ctrl = nullptr;
    int* h_conv_heads = nullptr; // [rows * 48] s32
    int* h_ple_conv_head = nullptr; // [1] s32
    aurex::MoeNf4NestedSlotDesc* h_resident_slots = nullptr;
    aurex::MoeMlx4SlotDesc* h_resident_mlx4_slots = nullptr;
    aurex::MoeAwqG128SlotDesc* h_resident_awq_slots = nullptr;
    aurex::ArgmaxMarginResult* h_argmax_out = nullptr;       // [rows] pinned D2H mirror
    aurex::KvStreamWriteDesc* h_kv_segs = nullptr;

    // Static Level Zero Event Pool (host-visible, zero cross-queue events).
    //   [0..47] : ev_route(L)  - signaled after router_softmax_topk in layer_cl[L]
    //   [48]    : ev_l0_done   - signaled at end of acc_cl[0] before Layer 1 SYCL PLE
    //   [49]    : ev_head_done - signaled at end of head_cl
    static constexpr uint32_t kEvRouteBase = 0;
    static constexpr uint32_t kEvL0Done = 48;
    static constexpr uint32_t kEvHeadDone = 49;
    static constexpr uint32_t kEvCpuDoneBase = 56;
    static constexpr uint32_t kTotalEvents = 112;

    std::unique_ptr<aurex::EventPool> events;

    ze_event_handle_t ev_route(int L) const { return events->event(kEvRouteBase + static_cast<uint32_t>(L)); }
    ze_event_handle_t ev_cpu_done(int L) const { return events->event(kEvCpuDoneBase + static_cast<uint32_t>(L)); }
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
        destroy_cl(sync_slots_cl);
        destroy_cl(embed_cl);
        destroy_cl(ple_cl);
        for (auto& cl : layer_cl) destroy_cl(cl);
        for (auto& cl : acc_cl) destroy_cl(cl);
        for (auto& cl : dyn_hot_cl) destroy_cl(cl);
        destroy_cl(head_cl);
        destroy_cl(full_cl);
        events.reset();
        if (actx && actx->ze_context()) {
            auto free_mem = [zctx = actx->ze_context()](auto*& ptr) {
                if (ptr) {
                    (void)zeMemFree(zctx, ptr);
                    ptr = nullptr;
                }
            };
            free_mem(d_ctrl);
            free_mem(d_conv_heads);
            free_mem(d_ple_conv_head);
            free_mem(d_resident_slots);
            free_mem(d_resident_mlx4_slots);
            free_mem(d_resident_awq_slots);
            free_mem(d_argmax_scratch);
            free_mem(d_argmax_out);
            free_mem(d_kv_segs);
            free_mem(d_kv_maps);
            free_mem(d_sdpa_partials);
            free_mem(h_ctrl);
            free_mem(h_conv_heads);
            free_mem(h_ple_conv_head);
            free_mem(h_resident_slots);
            free_mem(h_resident_mlx4_slots);
            free_mem(h_resident_awq_slots);
            free_mem(h_argmax_out);
            free_mem(h_kv_segs);
        }
        compiled = false;
        actx = nullptr;
    }

    ~Qwen4ExpL0DecodePlan() noexcept { destroy(); }
};
