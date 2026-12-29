#pragma once

#include "core/InterGpuTransport.hpp"
#include "core/pipeline/PipelinePlan.hpp"
#include "core/pipeline/StageWorker.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

class Context;

namespace sycl {
inline namespace _V1 {
class context;
class device;
}
} // namespace sycl

namespace aila::pipeline {

struct ChunkDispatchContext {
    int chunk_index = 0;
    int num_chunks = 0;
    int row_offset = 0;
    int chunk_rows = 0;
    uint32_t slot = 0;
    bool is_final_chunk = false;
    aila::multigpu::TransferMeta meta{};
};

// Model-agnostic multi-stage activation relay & pipelined micro-chunk coordinator.
// Composes InterGpuTransport with non-owning stage Context* and StageWorker* views;
// callers keep ownership of peer stages and destroy StageChannel before peers.
class StageChannel {
public:
    StageChannel(std::vector<Context*> stage_ctxs,
                 std::vector<StageWorker*> peer_workers,
                 std::unique_ptr<aila::multigpu::InterGpuTransport> transport);

    static std::unique_ptr<StageChannel> Create(
        const std::vector<Context*>& stage_ctxs,
        const std::vector<StageWorker*>& peer_workers,
        size_t initial_slot_bytes = 256ull * 1024ull);

    const char* Name() const noexcept;
    int StageCount() const noexcept { return static_cast<int>(stage_ctxs_.size()); }
    int BoundaryCount() const noexcept { return stage_ctxs_.empty() ? 0 : StageCount() - 1; }
    bool UsesSharedContext(int boundary) const noexcept;

    void Abort(const char* reason) noexcept;
    void ResetAbort() noexcept;

    aila::multigpu::InterGpuTransport& Transport() noexcept { return *transport_; }
    const aila::multigpu::InterGpuTransport& Transport() const noexcept { return *transport_; }

    // Direct slot-based activation send/recv (used by 2-stage decode & verify ping-pong).
    void SendActivation(int boundary, uint32_t slot,
                        const void* hidden_src, size_t hidden_bytes,
                        const void* aux_src, size_t aux_bytes,
                        const aila::multigpu::TransferMeta& meta);

    aila::multigpu::TransferMeta RecvActivation(int boundary, uint32_t slot,
                                                void* hidden_dst, size_t hidden_bytes,
                                                void* aux_dst, size_t aux_bytes);

    void CopyDeviceToDevice(Context& src_ctx, const void* src_dev,
                            Context& dst_ctx, void* dst_dev,
                            size_t bytes);

    void FetchFromTail(const void* tail_src_dev, void* head_dst_dev, size_t bytes);

    // Synchronous sequential relay across all follower stages 1..S-1 (slot 0).
    // `acquire_peer_buf(peer_idx)` prepares and returns the device destination buffer for stage peer_idx+1;
    // `run_peer(peer_idx)` executes stage peer_idx+1 in-place on that buffer.
    void RelaySync(
        const void* head_src_dev,
        size_t hidden_bytes,
        int rows,
        int start_pos,
        const std::function<void*(int peer_idx)>& acquire_peer_buf,
        const std::function<void(int peer_idx)>& run_peer,
        const std::function<int(int peer_idx)>& start_pos_for_peer = {});

    // Double-buffered (slot = chunk & 1) pipelined micro-chunk execution across all stages.
    // Stage 0 runs on the caller thread while follower stages 1..S-1 run concurrently on `peer_workers_`.
    // On any exception, Aborts the transport so no stage can deadlock, joins all workers,
    // calls ResetAbort(), and rethrows the first observed error.
    void RunPipelinedChunks(
        int total_rows,
        int micro_chunk,
        size_t row_bytes,
        int base_start_pos,
        const std::function<const void*(const ChunkDispatchContext&)>& run_stage0_chunk,
        const std::function<void*(int peer_idx, const ChunkDispatchContext&)>& acquire_peer_buf,
        const std::function<void(int peer_idx, const ChunkDispatchContext&)>& run_peer_chunk,
        const std::function<void(const ChunkDispatchContext&)>& on_tail_chunk = {},
        bool profile_enabled = false);

    // Unified 2-stage Ping-Pong beat execution (Stage 0 on caller, Tail on last peer worker).
    // Preserves Stage 0 exception priority when both stages fail.
    void RunTwoStageBeat(
        bool run_stage0,
        bool run_tail,
        const std::function<void()>& stage0_fn,
        const std::function<void()>& tail_fn);

    // Builds SYCL contexts for follower stages 1..S-1, reusing head_ctx's sycl::context
    // whenever allow_shared_ctx is true and the target device is already a member.
    static std::vector<sycl::context> BuildPeerStageContexts(
        Context& head_ctx,
        const std::vector<sycl::device>& stage_devs,
        bool allow_shared_ctx);

    // Emits `[GpuTelemetry] pp_stage ...` lines parsed by ServerTelemetryCollector.
    static void LogStageTelemetry(const PipelinePlan& plan);

    // Measures H2D/D2H bandwidth across distinct PP GPUs and logs PCIe asymmetry warnings.
    static void ProbePcieTopology(
        const PipelinePlan& plan,
        const std::vector<Context*>& stage_ctxs,
        const char* log_tag = "PP");

private:
    std::vector<Context*> stage_ctxs_;
    std::vector<StageWorker*> peer_workers_;
    std::unique_ptr<aila::multigpu::InterGpuTransport> transport_;
};

} // namespace aila::pipeline
