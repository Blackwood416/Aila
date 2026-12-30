#include "core/Context.hpp"
#include "core/pipeline/StageChannel.hpp"

#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace aila::pipeline;

void expect(bool cond, const std::string& msg) {
    if (!cond) throw std::runtime_error("StageChannelTests FAILED: " + msg);
}

void run_channel_suite(bool shared_ctx, int num_stages) {
    auto gpus = Context::enumerate_gpu_devices(/*discrete_only=*/false);
    expect(!gpus.empty(), "At least 1 GPU device is required");
    const sycl::device dev0 = gpus[0].device;
    const sycl::device dev_next = (gpus.size() >= 2) ? gpus[1].device : dev0;

    std::vector<sycl::device> stage_devs;
    for (int s = 0; s < num_stages; ++s) {
        stage_devs.push_back((s == 0) ? dev0 : dev_next);
    }

    auto head_sycl_ctxs = Context::build_stage_sycl_contexts(
        shared_ctx ? stage_devs : std::vector<sycl::device>{dev0});
    auto head_ctx = std::make_unique<Context>(head_sycl_ctxs[0], dev0);
    auto peer_sycl_ctxs = StageChannel::BuildPeerStageContexts(*head_ctx, stage_devs, shared_ctx);

    std::vector<std::unique_ptr<Context>> peer_ctxs;
    std::vector<std::unique_ptr<StageWorker>> peer_workers;
    std::vector<Context*> all_ctxs = {head_ctx.get()};
    std::vector<StageWorker*> worker_ptrs;
    for (int s = 1; s < num_stages; ++s) {
        peer_ctxs.push_back(std::make_unique<Context>(peer_sycl_ctxs[static_cast<size_t>(s - 1)], stage_devs[static_cast<size_t>(s)]));
        peer_workers.push_back(std::make_unique<StageWorker>());
        all_ctxs.push_back(peer_ctxs.back().get());
        worker_ptrs.push_back(peer_workers.back().get());
    }

    auto channel = StageChannel::Create(all_ctxs, worker_ptrs, 64ull * 1024ull);
    expect(channel->StageCount() == num_stages, "StageCount mismatch");
    expect(channel->BoundaryCount() == num_stages - 1, "BoundaryCount mismatch");
    if (shared_ctx && dev0 == dev_next) {
        expect(channel->UsesSharedContext(0), "Shared context loopback must use shared context");
    }

    // 1. RelaySync + FetchFromTail (arbitrary non-4*H stride, e.g. MistralLarge5 3-stream size)
    constexpr size_t kBytes = 3 * 768 * 2; // 4608 bytes
    std::vector<uint8_t> src_host(kBytes);
    for (size_t i = 0; i < kBytes; ++i) src_host[i] = static_cast<uint8_t>((i * 29 + 3) & 0xFFu);

    std::vector<void*> stage_bufs(static_cast<size_t>(num_stages), nullptr);
    for (int s = 0; s < num_stages; ++s) {
        stage_bufs[static_cast<size_t>(s)] = all_ctxs[static_cast<size_t>(s)]->alloc_device(kBytes);
    }
    all_ctxs[0]->memcpy_h2d(stage_bufs[0], src_host.data(), kBytes);

    // Each peer XORs its buffer with (peer_idx + 1) on device via simple host roundtrip
    channel->RelaySync(
        stage_bufs[0], kBytes, /*rows=*/1, /*start_pos=*/17,
        [&](int p) -> void* { return stage_bufs[static_cast<size_t>(p + 1)]; },
        [&](int p) {
            Context& c = *all_ctxs[static_cast<size_t>(p + 1)];
            uint8_t* dev_ptr = static_cast<uint8_t*>(stage_bufs[static_cast<size_t>(p + 1)]);
            const uint8_t mask = static_cast<uint8_t>(0x11u * (p + 1));
            c.queue().parallel_for(sycl::range<1>(kBytes), [=](sycl::id<1> id) {
                dev_ptr[id[0]] ^= mask;
            }).wait_and_throw();
        });

    void* fetched_dev = all_ctxs[0]->alloc_device(kBytes);
    channel->FetchFromTail(stage_bufs.back(), fetched_dev, kBytes);
    std::vector<uint8_t> dst_host(kBytes, 0);
    all_ctxs[0]->memcpy_d2h(dst_host.data(), fetched_dev, kBytes);

    uint8_t combined_mask = 0;
    for (int p = 0; p < num_stages - 1; ++p) combined_mask ^= static_cast<uint8_t>(0x11u * (p + 1));
    for (size_t i = 0; i < kBytes; ++i) {
        expect(dst_host[i] == static_cast<uint8_t>(src_host[i] ^ combined_mask),
               "RelaySync + FetchFromTail byte mismatch");
    }

    // 2. Double-buffered RunPipelinedChunks (700 rows, micro_chunk=256 -> 3 chunks: 256, 256, 188)
    constexpr int kTotalRows = 700;
    constexpr int kMicroChunk = 256;
    constexpr size_t kRowBytes = 256;
    const size_t chunk_cap_bytes = static_cast<size_t>(kMicroChunk) * kRowBytes;
    std::vector<void*> pipe_bufs(static_cast<size_t>(num_stages), nullptr);
    for (int s = 0; s < num_stages; ++s) {
        pipe_bufs[static_cast<size_t>(s)] = all_ctxs[static_cast<size_t>(s)]->alloc_device(chunk_cap_bytes);
    }

    std::vector<uint8_t> observed_tail(static_cast<size_t>(kTotalRows) * kRowBytes, 0);
    int tail_chunks_seen = 0;

    channel->RunPipelinedChunks(
        kTotalRows, kMicroChunk, kRowBytes, /*base_start_pos=*/100,
        [&](const ChunkDispatchContext& dc) -> const void* {
            const size_t nbytes = static_cast<size_t>(dc.chunk_rows) * kRowBytes;
            std::vector<uint8_t> h(nbytes);
            for (int r = 0; r < dc.chunk_rows; ++r) {
                const int global_row = dc.row_offset + r;
                for (size_t b = 0; b < kRowBytes; ++b) {
                    h[static_cast<size_t>(r) * kRowBytes + b] =
                        static_cast<uint8_t>((global_row * 7 + static_cast<int>(b)) & 0xFFu);
                }
            }
            all_ctxs[0]->memcpy_h2d(pipe_bufs[0], h.data(), nbytes);
            return pipe_bufs[0];
        },
        [&](int p, const ChunkDispatchContext&) -> void* {
            return pipe_bufs[static_cast<size_t>(p + 1)];
        },
        [&](int p, const ChunkDispatchContext& dc) {
            expect(dc.meta.rows == dc.chunk_rows, "Chunk meta.rows mismatch");
            expect(dc.meta.start_pos == 100 + dc.row_offset, "Chunk meta.start_pos mismatch");
            Context& c = *all_ctxs[static_cast<size_t>(p + 1)];
            uint8_t* ptr = static_cast<uint8_t*>(pipe_bufs[static_cast<size_t>(p + 1)]);
            const size_t nbytes = static_cast<size_t>(dc.chunk_rows) * kRowBytes;
            const uint8_t add = static_cast<uint8_t>(p + 1);
            c.queue().parallel_for(sycl::range<1>(nbytes), [=](sycl::id<1> id) {
                ptr[id[0]] = static_cast<uint8_t>(ptr[id[0]] + add);
            }).wait_and_throw();
        },
        [&](const ChunkDispatchContext& dc) {
            const size_t nbytes = static_cast<size_t>(dc.chunk_rows) * kRowBytes;
            all_ctxs.back()->memcpy_d2h(
                observed_tail.data() + static_cast<size_t>(dc.row_offset) * kRowBytes,
                pipe_bufs.back(), nbytes);
            ++tail_chunks_seen;
        },
        /*profile_enabled=*/false);

    expect(tail_chunks_seen == 3, "Expected 3 pipelined chunks");
    const uint8_t total_add = static_cast<uint8_t>((num_stages - 1) * num_stages / 2);
    for (int r = 0; r < kTotalRows; ++r) {
        for (size_t b = 0; b < kRowBytes; ++b) {
            const uint8_t expected = static_cast<uint8_t>(((r * 7 + static_cast<int>(b)) & 0xFFu) + total_add);
            expect(observed_tail[static_cast<size_t>(r) * kRowBytes + b] == expected,
                   "RunPipelinedChunks data corruption at row " + std::to_string(r));
        }
    }

    // 3. Exception Abort + ResetAbort recovery (must never deadlock)
    bool caught_pipe_err = false;
    try {
        channel->RunPipelinedChunks(
            kTotalRows, kMicroChunk, kRowBytes, 0,
            [&](const ChunkDispatchContext&) -> const void* { return pipe_bufs[0]; },
            [&](int p, const ChunkDispatchContext&) -> void* { return pipe_bufs[static_cast<size_t>(p + 1)]; },
            [&](int p, const ChunkDispatchContext& dc) {
                if (p == 0 && dc.chunk_index == 1) {
                    throw std::runtime_error("injected_stage1_failure");
                }
            });
    } catch (const std::runtime_error& e) {
        caught_pipe_err = (std::string(e.what()).find("injected_stage1_failure") != std::string::npos);
    }
    expect(caught_pipe_err, "Expected injected_stage1_failure without deadlock");

    // Verify channel recovers cleanly after abort
    int recovered_chunks = 0;
    channel->RunPipelinedChunks(
        256, 128, kRowBytes, 0,
        [&](const ChunkDispatchContext&) -> const void* { return pipe_bufs[0]; },
        [&](int p, const ChunkDispatchContext&) -> void* { return pipe_bufs[static_cast<size_t>(p + 1)]; },
        [&](int, const ChunkDispatchContext&) {},
        [&](const ChunkDispatchContext&) { ++recovered_chunks; });
    expect(recovered_chunks == 2, "Channel must recover cleanly after aborted pipeline run");

    // 4. RunTwoStageBeat concurrency & Stage0-first exception priority
    if (num_stages == 2) {
        bool s0_ran = false, tail_ran = false;
        channel->RunTwoStageBeat(true, true, [&]() { s0_ran = true; }, [&]() { tail_ran = true; });
        expect(s0_ran && tail_ran, "RunTwoStageBeat must run both stages");

        bool s0_priority = false;
        try {
            channel->RunTwoStageBeat(
                true, true,
                []() { throw std::runtime_error("s0_err"); },
                []() { throw std::runtime_error("tail_err"); });
        } catch (const std::runtime_error& e) {
            s0_priority = (std::string(e.what()) == "s0_err");
        }
        expect(s0_priority, "RunTwoStageBeat must prioritize stage0 exception over tail exception");

        // Verify RunTwoStageBeat aborts & resets orphaned Ready slots on error so later beats never deadlock
        aila::multigpu::TransferMeta meta{};
        meta.rows = 1;
        meta.hidden_bytes = kRowBytes;
        channel->SendActivation(0, 0u, stage_bufs[0], kRowBytes, nullptr, 0, meta);
        bool caught_beat_err = false;
        try {
            channel->RunTwoStageBeat(
                true, true,
                [&]() {
                    // Stage0 sends into slot 1 while tail throws before draining slot 0
                    channel->SendActivation(0, 1u, stage_bufs[0], kRowBytes, nullptr, 0, meta);
                },
                []() { throw std::runtime_error("tail_beat_boom"); });
        } catch (const std::runtime_error& e) {
            caught_beat_err = (std::string(e.what()) == "tail_beat_boom");
        }
        expect(caught_beat_err, "Expected tail_beat_boom from RunTwoStageBeat");

        // Both slot 0 and slot 1 must have been reset to Empty; reusing slot 0 must not hang
        channel->SendActivation(0, 0u, stage_bufs[0], kRowBytes, nullptr, 0, meta);
        (void)channel->RecvActivation(0, 0u, stage_bufs[1], kRowBytes, nullptr, 0);
    }

    // Teardown in strict reverse order
    all_ctxs[0]->free_device(fetched_dev);
    for (int s = 0; s < num_stages; ++s) {
        all_ctxs[static_cast<size_t>(s)]->free_device(stage_bufs[static_cast<size_t>(s)]);
        all_ctxs[static_cast<size_t>(s)]->free_device(pipe_bufs[static_cast<size_t>(s)]);
    }
    channel.reset();
    peer_workers.clear();
    peer_ctxs.clear();
    head_ctx->synchronize();
    head_ctx->release_execution_resources();
}

} // namespace

int main() {
    try {
        run_channel_suite(/*shared_ctx=*/false, /*num_stages=*/2);
        run_channel_suite(/*shared_ctx=*/true, /*num_stages=*/2);
        run_channel_suite(/*shared_ctx=*/false, /*num_stages=*/3);
        std::cout << "AilaStageChannelTests: passed\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << ex.what() << "\n";
        return 1;
    }
}
