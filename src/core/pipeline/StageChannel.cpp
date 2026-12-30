#include "core/pipeline/StageChannel.hpp"
#include "core/Context.hpp"
#include "base/Profiling.hpp"

#include <algorithm>
#include <chrono>
#include <stdexcept>
#include <utility>

namespace aila::pipeline {

StageChannel::StageChannel(
    std::vector<Context*> stage_ctxs,
    std::vector<StageWorker*> peer_workers,
    std::unique_ptr<aila::multigpu::InterGpuTransport> transport)
    : stage_ctxs_(std::move(stage_ctxs)),
      peer_workers_(std::move(peer_workers)),
      transport_(std::move(transport)) {
    if (stage_ctxs_.size() < 2 || !transport_) {
        throw std::invalid_argument("StageChannel requires >= 2 stage contexts and a valid transport");
    }
    if (peer_workers_.size() != stage_ctxs_.size() - 1) {
        throw std::invalid_argument("StageChannel peer_workers count must equal stage_count - 1");
    }
    for (Context* c : stage_ctxs_) {
        if (!c) throw std::invalid_argument("StageChannel received null stage context");
    }
    for (StageWorker* w : peer_workers_) {
        if (!w) throw std::invalid_argument("StageChannel received null peer StageWorker");
    }
}

std::unique_ptr<StageChannel> StageChannel::Create(
    const std::vector<Context*>& stage_ctxs,
    const std::vector<StageWorker*>& peer_workers,
    size_t initial_slot_bytes) {
    auto transport = aila::multigpu::CreateHostPinnedTransport(stage_ctxs, initial_slot_bytes);
    return std::make_unique<StageChannel>(stage_ctxs, peer_workers, std::move(transport));
}

const char* StageChannel::Name() const noexcept {
    return transport_ ? transport_->Name() : "none";
}

bool StageChannel::UsesSharedContext(int boundary) const noexcept {
    return transport_ && transport_->UsesSharedContext(boundary);
}

void StageChannel::Abort(const char* reason) noexcept {
    if (transport_) transport_->Abort(reason);
}

void StageChannel::ResetAbort() noexcept {
    if (transport_) transport_->ResetAbort();
}

void StageChannel::SendActivation(
    int boundary, uint32_t slot,
    const void* hidden_src, size_t hidden_bytes,
    const void* aux_src, size_t aux_bytes,
    const aila::multigpu::TransferMeta& meta) {
    if (boundary < 0 || boundary >= BoundaryCount()) {
        throw std::out_of_range("StageChannel::SendActivation: boundary out of range");
    }
    transport_->Send(boundary, slot, *stage_ctxs_[static_cast<size_t>(boundary)],
                     hidden_src, hidden_bytes, aux_src, aux_bytes, meta);
}

aila::multigpu::TransferMeta StageChannel::RecvActivation(
    int boundary, uint32_t slot,
    void* hidden_dst, size_t hidden_bytes,
    void* aux_dst, size_t aux_bytes) {
    if (boundary < 0 || boundary >= BoundaryCount()) {
        throw std::out_of_range("StageChannel::RecvActivation: boundary out of range");
    }
    return transport_->Recv(boundary, slot, *stage_ctxs_[static_cast<size_t>(boundary + 1)],
                            hidden_dst, hidden_bytes, aux_dst, aux_bytes);
}

void StageChannel::CopyDeviceToDevice(
    Context& src_ctx, const void* src_dev,
    Context& dst_ctx, void* dst_dev,
    size_t bytes) {
    transport_->CopyDeviceToDevice(src_ctx, src_dev, dst_ctx, dst_dev, bytes);
}

void StageChannel::FetchFromTail(const void* tail_src_dev, void* head_dst_dev, size_t bytes) {
    transport_->CopyDeviceToDevice(*stage_ctxs_.back(), tail_src_dev,
                                   *stage_ctxs_.front(), head_dst_dev, bytes);
}

void StageChannel::RelaySync(
    const void* head_src_dev,
    size_t hidden_bytes,
    int rows,
    int start_pos,
    const std::function<void*(int peer_idx)>& acquire_peer_buf,
    const std::function<void(int peer_idx)>& run_peer,
    const std::function<int(int peer_idx)>& start_pos_for_peer) {
    const void* cur_src = head_src_dev;
    const int num_peers = BoundaryCount();
    try {
        for (int p = 0; p < num_peers; ++p) {
            void* peer_dst = acquire_peer_buf(p);
            const int pos = start_pos_for_peer ? start_pos_for_peer(p) : start_pos;
            aila::multigpu::TransferMeta meta{};
            meta.rows = rows;
            meta.start_pos = pos;
            meta.hidden_bytes = hidden_bytes;
            meta.sequence_id = static_cast<uint64_t>(pos);

            transport_->Send(p, 0u, *stage_ctxs_[static_cast<size_t>(p)],
                             cur_src, hidden_bytes, nullptr, 0, meta);
            (void)transport_->Recv(p, 0u, *stage_ctxs_[static_cast<size_t>(p + 1)],
                                   peer_dst, hidden_bytes, nullptr, 0);
            run_peer(p);
            cur_src = peer_dst;
        }
    } catch (...) {
        transport_->Abort("StageChannel::RelaySync error");
        transport_->ResetAbort();
        throw;
    }
}

void StageChannel::RunPipelinedChunks(
    int total_rows,
    int micro_chunk,
    size_t row_bytes,
    int base_start_pos,
    const std::function<const void*(const ChunkDispatchContext&)>& run_stage0_chunk,
    const std::function<void*(int peer_idx, const ChunkDispatchContext&)>& acquire_peer_buf,
    const std::function<void(int peer_idx, const ChunkDispatchContext&)>& run_peer_chunk,
    const std::function<void(const ChunkDispatchContext&)>& on_tail_chunk,
    bool profile_enabled) {
    if (total_rows <= 0 || micro_chunk <= 0 || row_bytes == 0) {
        throw std::invalid_argument("StageChannel::RunPipelinedChunks: invalid dimensions");
    }
    const int num_chunks = (total_rows + micro_chunk - 1) / micro_chunk;
    const int num_peers = BoundaryCount();

    transport_->ResetAbort();
    const auto pp_t0 = std::chrono::steady_clock::now();
    auto pp_ms = [&]() -> double {
        return std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - pp_t0).count();
    };

    std::exception_ptr first_error;
    int submitted_peers = 0;
    try {
        for (int p = 0; p < num_peers; ++p) {
            peer_workers_[static_cast<size_t>(p)]->Submit([&, p]() {
                try {
                    for (int c = 0; c < num_chunks; ++c) {
                        ChunkDispatchContext dc{};
                        dc.chunk_index = c;
                        dc.num_chunks = num_chunks;
                        dc.row_offset = c * micro_chunk;
                        dc.chunk_rows = std::min(micro_chunk, total_rows - dc.row_offset);
                        dc.slot = static_cast<uint32_t>(c & 1);
                        dc.is_final_chunk = (c == num_chunks - 1);
                        const size_t chunk_bytes = static_cast<size_t>(dc.chunk_rows) * row_bytes;

                        void* peer_dst = acquire_peer_buf(p, dc);
                        const double tr0 = profile_enabled ? pp_ms() : 0.0;
                        dc.meta = transport_->Recv(
                            p, dc.slot, *stage_ctxs_[static_cast<size_t>(p + 1)],
                            peer_dst, chunk_bytes, nullptr, 0);
                        const double tf0 = profile_enabled ? pp_ms() : 0.0;

                        run_peer_chunk(p, dc);

                        if (profile_enabled) {
                            stage_ctxs_[static_cast<size_t>(p + 1)]->synchronize();
                            const double tf1 = pp_ms();
                            AILA_LOG_INFO("[PP-Prof] Stage%d chunk=%d/%d len=%d recv=[%.1f->%.1f]ms fwd=[%.1f->%.1f]ms (dur=%.1fms)",
                                          p + 1, c, num_chunks, dc.chunk_rows, tr0, tf0, tf0, tf1, tf1 - tf0);
                        }

                        if (p + 1 < num_peers) {
                            transport_->Send(
                                p + 1, dc.slot, *stage_ctxs_[static_cast<size_t>(p + 1)],
                                peer_dst, chunk_bytes, nullptr, 0, dc.meta);
                        } else if (on_tail_chunk) {
                            on_tail_chunk(dc);
                        }
                    }
                } catch (...) {
                    transport_->Abort("StageChannel::RunPipelinedChunks error");
                    throw;
                }
            });
            ++submitted_peers;
        }
    } catch (...) {
        first_error = std::current_exception();
        transport_->Abort("StageChannel::RunPipelinedChunks submit error");
    }

    if (!first_error) {
        try {
            for (int c = 0; c < num_chunks; ++c) {
                ChunkDispatchContext dc{};
                dc.chunk_index = c;
                dc.num_chunks = num_chunks;
                dc.row_offset = c * micro_chunk;
                dc.chunk_rows = std::min(micro_chunk, total_rows - dc.row_offset);
                dc.slot = static_cast<uint32_t>(c & 1);
                dc.is_final_chunk = (c == num_chunks - 1);
                const size_t chunk_bytes = static_cast<size_t>(dc.chunk_rows) * row_bytes;
                dc.meta.rows = dc.chunk_rows;
                dc.meta.start_pos = base_start_pos + dc.row_offset;
                dc.meta.hidden_bytes = chunk_bytes;
                dc.meta.sequence_id = static_cast<uint64_t>(base_start_pos + dc.row_offset);

                const double ts0 = profile_enabled ? pp_ms() : 0.0;
                const void* src_dev = run_stage0_chunk(dc);
                const double tsend0 = profile_enabled ? pp_ms() : 0.0;

                transport_->Send(0, dc.slot, *stage_ctxs_[0], src_dev, chunk_bytes, nullptr, 0, dc.meta);

                if (profile_enabled) {
                    const double tsend1 = pp_ms();
                    AILA_LOG_INFO("[PP-Prof] Stage0 chunk=%d/%d len=%d fwd_submit=[%.1f->%.1f]ms send_sync=[%.1f->%.1f]ms (total=%.1fms)",
                                  c, num_chunks, dc.chunk_rows, ts0, tsend0, tsend0, tsend1, tsend1 - ts0);
                }
            }
        } catch (...) {
            first_error = std::current_exception();
            transport_->Abort("StageChannel::RunPipelinedChunks error");
        }
    }

    for (int p = 0; p < submitted_peers; ++p) {
        std::exception_ptr perr = peer_workers_[static_cast<size_t>(p)]->Wait();
        if (!first_error && perr) first_error = perr;
    }
    if (first_error) {
        transport_->ResetAbort();
        std::rethrow_exception(first_error);
    }
}

void StageChannel::RunTwoStageBeat(
    bool run_stage0,
    bool run_tail,
    const std::function<void()>& stage0_fn,
    const std::function<void()>& tail_fn) {
    StageWorker* tail_worker = peer_workers_.back();
    if (run_tail && run_stage0) {
        tail_worker->Submit([this, &tail_fn]() {
            try {
                if (tail_fn) tail_fn();
            } catch (...) {
                transport_->Abort("StageChannel::RunTwoStageBeat tail error");
                throw;
            }
        });
        std::exception_ptr s0_err;
        try {
            if (stage0_fn) stage0_fn();
        } catch (...) {
            s0_err = std::current_exception();
            transport_->Abort("StageChannel::RunTwoStageBeat stage0 error");
        }
        std::exception_ptr tail_err = tail_worker->Wait();
        if (s0_err || tail_err) {
            transport_->ResetAbort();
            if (s0_err) std::rethrow_exception(s0_err);
            std::rethrow_exception(tail_err);
        }
    } else if (run_stage0) {
        try {
            if (stage0_fn) stage0_fn();
        } catch (...) {
            transport_->Abort("StageChannel::RunTwoStageBeat stage0 error");
            transport_->ResetAbort();
            throw;
        }
    } else if (run_tail) {
        try {
            tail_worker->Submit(tail_fn);
            tail_worker->WaitOrThrow();
        } catch (...) {
            transport_->Abort("StageChannel::RunTwoStageBeat tail error");
            transport_->ResetAbort();
            throw;
        }
    }
}

std::vector<sycl::context> StageChannel::BuildPeerStageContexts(
    Context& head_ctx,
    const std::vector<sycl::device>& stage_devs,
    bool allow_shared_ctx) {
    std::vector<sycl::context> out;
    if (stage_devs.size() < 2) return out;
    const sycl::context head_sycl_ctx = head_ctx.queue().get_context();
    const auto head_ctx_devs = head_sycl_ctx.get_devices();
    std::vector<sycl::device> peer_devs(stage_devs.begin() + 1, stage_devs.end());
    auto peer_sycl_ctxs = Context::build_stage_sycl_contexts(peer_devs);

    out.reserve(peer_devs.size());
    for (size_t i = 0; i < peer_devs.size(); ++i) {
        const bool in_head_ctx = allow_shared_ctx &&
            std::find(head_ctx_devs.begin(), head_ctx_devs.end(), peer_devs[i]) != head_ctx_devs.end();
        out.push_back(in_head_ctx ? head_sycl_ctx : peer_sycl_ctxs[i]);
    }
    return out;
}

void StageChannel::LogStageTelemetry(const PipelinePlan& plan) {
    if (!plan.Enabled()) return;
    const auto all_gpus = Context::enumerate_gpu_devices(/*discrete_only=*/false);
    for (const auto& s : plan.stages) {
        if (s.device_index >= 0 && static_cast<size_t>(s.device_index) < all_gpus.size() &&
            all_gpus[static_cast<size_t>(s.device_index)].has_luid) {
            AILA_LOG_INFO("[GpuTelemetry] pp_stage stage=%d l0_index=%d luid=%s",
                          s.stage_id, s.device_index,
                          Context::format_luid_text(all_gpus[static_cast<size_t>(s.device_index)].luid).c_str());
        }
    }
}

void StageChannel::ProbePcieTopology(
    const PipelinePlan& plan,
    const std::vector<Context*>& stage_ctxs,
    const char* log_tag) {
    if (!plan.Enabled() || !plan.distinct_devices || plan.config.skip_pcie_probe) return;
    if (stage_ctxs.size() != plan.stages.size()) return;
    const auto gpus = Context::enumerate_gpu_devices(/*discrete_only=*/false);
    const char* tag = log_tag ? log_tag : "PP";
    std::vector<aila::multigpu::PcieBandwidthSample> samples;
    samples.reserve(plan.stages.size());
    for (size_t i = 0; i < plan.stages.size(); ++i) {
        const int dev_idx = plan.stages[i].device_index;
        if (dev_idx < 0 || static_cast<size_t>(dev_idx) >= gpus.size() || !stage_ctxs[i]) continue;
        const auto& g = gpus[static_cast<size_t>(dev_idx)];
        const auto bw = stage_ctxs[i]->measure_host_bandwidth_gbps();
        AILA_LOG_INFO("[%s] PCIe probe GPU[%d] '%s' %s (%s) VRAM=%s H2D=%.2f GB/s D2H=%.2f GB/s",
                      tag, dev_idx, g.name.c_str(),
                      aila::multigpu::FormatPciId(g.vendor_id, g.device_id).c_str(),
                      aila::multigpu::GpuArchName(g.arch),
                      aila::multigpu::FormatGiB(g.global_mem_bytes).c_str(),
                      bw.first, bw.second);
        samples.push_back({dev_idx, g.name, bw.first, bw.second});
    }
    for (const auto& w : aila::multigpu::EvaluatePcieAsymmetry(samples, "pp")) {
        AILA_LOG_WARN("[%s] %s", tag, w.c_str());
    }
}

} // namespace aila::pipeline
