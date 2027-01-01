#pragma once

#include <aurex/context.hpp>
#include <aurex/memory.hpp>
#include <aurex/types.hpp>
#include <level_zero/ze_api.h>
#include <sycl/sycl.hpp>

#include <cstdint>
#include <memory>
#include <vector>

// Native Level Zero Regular Command List for the Dory 2.0 4B single-token
// decode step. One recorded list replays the whole token (embedding, 14 input
// layers, looped recurrent block with loop seam, 14 output layers, final norm
// and lm_head) with a single zeCommandQueueExecuteCommandLists submission.
struct Dory2L0DecodePlan {
    aurex::Context* actx = nullptr;
    sycl::context sycl_ctx;
    ze_command_list_handle_t cl = nullptr;
    std::unique_ptr<aurex::EventPool> events;

    aurex::GraphControl* d_ctrl = nullptr;
    aurex::GraphControl* h_ctrl = nullptr;
    int32_t* d_token = nullptr;
    int32_t* h_token = nullptr;
    void* d_ctrl_alloc = nullptr;
    void* h_ctrl_alloc = nullptr;
    void* d_token_alloc = nullptr;
    void* h_token_alloc = nullptr;

    const void* token_src = nullptr;
    bool token_host_mode = false;

    std::vector<uint64_t> fingerprint;
    int num_kernels = 0;

    void destroy() noexcept;
    ~Dory2L0DecodePlan() noexcept { destroy(); }
};
