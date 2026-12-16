#include "core/Context.hpp"
#include "core/InterGpuTransport.hpp"
#include "utils/DxgiMemory.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

void require(bool cond, const std::string& msg) {
    if (!cond) {
        throw std::runtime_error("TEST FAILED: " + msg);
    }
}

void fill_bytes(std::vector<uint8_t>& buf, uint8_t seed) {
    for (size_t i = 0; i < buf.size(); ++i) {
        buf[i] = static_cast<uint8_t>((seed + (i * 131u) + (i >> 8)) & 0xFFu);
    }
}

bool verify_bytes(const std::vector<uint8_t>& got, const std::vector<uint8_t>& expected) {
    return got.size() == expected.size() &&
           (got.empty() || std::memcmp(got.data(), expected.data(), got.size()) == 0);
}

void test_device_enum_and_dxgi() {
    auto gpus = Context::enumerate_gpu_devices(/*discrete_only=*/true);
    require(!gpus.empty(), "Expected at least 1 GPU from Context::enumerate_gpu_devices");
    std::cout << "[Test 1] Enumerated " << gpus.size() << " active GPU(s):\n";
    for (const auto& g : gpus) {
        std::cout << "  GPU #" << g.index << ": " << g.name
                  << " | mem=" << (g.global_mem_bytes >> 20) << " MiB"
                  << " | integrated=" << (g.integrated ? "yes" : "no")
                  << " | has_luid=" << (g.has_luid ? "yes" : "no") << "\n";
#ifdef _WIN32
        if (g.has_luid) {
            auto vram = aila::QueryDxgiLocalVramByLuid(g.luid.data());
            require(vram.valid && vram.dedicatedVideoMemoryBytes > 0,
                    "QueryDxgiLocalVramByLuid should return valid VRAM info on Windows");
            std::cout << "    DXGI LUID match OK: dedicated="
                      << (vram.dedicatedVideoMemoryBytes >> 20) << " MiB, budget="
                      << (vram.budgetBytes >> 20) << " MiB\n";
        }
#endif
    }

    // Virtual PP=2: same physical device twice -> must share one sycl::context
    std::vector<sycl::device> vpp_devs = {gpus[0].device, gpus[0].device};
    auto vpp_ctxs = Context::build_stage_sycl_contexts(vpp_devs);
    require(vpp_ctxs.size() == 2, "Expected 2 stage contexts");
    require(vpp_ctxs[0] == vpp_ctxs[1], "Virtual PP=2 on same GPU must share one sycl::context");

    if (gpus.size() >= 2) {
        std::vector<sycl::device> real_devs = {gpus[0].device, gpus[1].device};
        auto real_ctxs = Context::build_stage_sycl_contexts(real_devs);
        require(real_ctxs.size() == 2, "Expected 2 real multi-GPU stage contexts");
        std::cout << "  Real 2-GPU shared sycl::context = "
                  << (real_ctxs[0] == real_ctxs[1] ? "YES" : "NO (cross-platform fallback)") << "\n";
    }
    std::cout << "[Test 1] PASS\n";
}

void run_pipelined_suite(Context& ctx0, Context& ctx1, bool expect_shared, const char* label) {
    using namespace aila::multigpu;
    auto transport = CreateHostPinnedTransport({&ctx0, &ctx1}, 256ull * 1024ull);
    require(transport->BoundaryCount() == 1, "Expected 1 boundary");
    require(transport->UsesSharedContext(0) == expect_shared,
            std::string("Unexpected UsesSharedContext in ") + label);

    // Sizes matching Qwen4Exp: 20KB (1-tok hidden4) + 5KB aux, 80KB (batch=4) + 20KB aux, 16MB micro-chunk
    struct CaseSpec {
        size_t hidden_bytes;
        size_t aux_bytes;
        int batches;
    };
    const std::vector<CaseSpec> cases = {
        {20ull * 1024ull, 5ull * 1024ull, 12},
        {80ull * 1024ull, 20ull * 1024ull, 8},
        {16ull * 1024ull * 1024ull, 0ull, 4},
    };

    const size_t max_hidden = 16ull * 1024ull * 1024ull;
    const size_t max_aux = 20ull * 1024ull;
    void* src_hidden_dev = ctx0.alloc_device(max_hidden);
    void* src_aux_dev = ctx0.alloc_device(max_aux);
    void* dst_hidden_dev = ctx1.alloc_device(max_hidden);
    void* dst_aux_dev = ctx1.alloc_device(max_aux);

    for (const auto& cs : cases) {
        std::vector<std::vector<uint8_t>> expected_hidden(static_cast<size_t>(cs.batches));
        std::vector<std::vector<uint8_t>> expected_aux(static_cast<size_t>(cs.batches));
        for (int k = 0; k < cs.batches; ++k) {
            expected_hidden[k].resize(cs.hidden_bytes);
            expected_aux[k].resize(cs.aux_bytes);
            fill_bytes(expected_hidden[k], static_cast<uint8_t>(0x20 + k * 7));
            fill_bytes(expected_aux[k], static_cast<uint8_t>(0x90 + k * 11));
        }

        std::exception_ptr prod_err;
        std::exception_ptr cons_err;
        auto t0 = std::chrono::steady_clock::now();

        std::thread producer([&]() {
            try {
                for (int k = 0; k < cs.batches; ++k) {
                    const uint32_t slot = static_cast<uint32_t>(k & 1);
                    ctx0.memcpy_h2d(src_hidden_dev, expected_hidden[k].data(), cs.hidden_bytes);
                    if (cs.aux_bytes > 0) {
                        ctx0.memcpy_h2d(src_aux_dev, expected_aux[k].data(), cs.aux_bytes);
                    }
                    TransferMeta meta{};
                    meta.rows = (cs.hidden_bytes == 80ull * 1024ull) ? 4 : 1;
                    meta.start_pos = k * 16;
                    meta.sequence_id = static_cast<uint64_t>(k + 1);
                    transport->Send(0, slot, ctx0,
                                    src_hidden_dev, cs.hidden_bytes,
                                    cs.aux_bytes ? src_aux_dev : nullptr, cs.aux_bytes,
                                    meta);
                }
            } catch (...) {
                prod_err = std::current_exception();
                transport->Abort("producer failed");
            }
        });

        std::thread consumer([&]() {
            try {
                std::vector<uint8_t> got_hidden(cs.hidden_bytes);
                std::vector<uint8_t> got_aux(cs.aux_bytes);
                for (int k = 0; k < cs.batches; ++k) {
                    const uint32_t slot = static_cast<uint32_t>(k & 1);
                    TransferMeta got_meta = transport->Recv(
                        0, slot, ctx1,
                        dst_hidden_dev, cs.hidden_bytes,
                        cs.aux_bytes ? dst_aux_dev : nullptr, cs.aux_bytes);
                    require(got_meta.sequence_id == static_cast<uint64_t>(k + 1), "sequence_id mismatch");
                    require(got_meta.start_pos == k * 16, "start_pos mismatch");
                    require(got_meta.hidden_bytes == cs.hidden_bytes, "hidden_bytes mismatch");
                    require(got_meta.aux_bytes == cs.aux_bytes, "aux_bytes mismatch");

                    ctx1.memcpy_d2h(got_hidden.data(), dst_hidden_dev, cs.hidden_bytes);
                    require(verify_bytes(got_hidden, expected_hidden[k]), "hidden payload mismatch");
                    if (cs.aux_bytes > 0) {
                        ctx1.memcpy_d2h(got_aux.data(), dst_aux_dev, cs.aux_bytes);
                        require(verify_bytes(got_aux, expected_aux[k]), "aux payload mismatch");
                    }
                }
            } catch (...) {
                cons_err = std::current_exception();
                transport->Abort("consumer failed");
            }
        });

        producer.join();
        consumer.join();
        if (prod_err) std::rethrow_exception(prod_err);
        if (cons_err) std::rethrow_exception(cons_err);

        auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        std::cout << "  [" << label << "] hidden=" << (cs.hidden_bytes >> 10) << " KiB, aux="
                  << (cs.aux_bytes >> 10) << " KiB, batches=" << cs.batches
                  << " -> OK (" << ms << " ms total)\n";
    }

    // CopyDeviceToDevice tests: small 20 KiB (single-shot) + large 16 MiB (2-slot pipelined)
    for (size_t sz : {20ull * 1024ull, 16ull * 1024ull * 1024ull}) {
        std::vector<uint8_t> src_h(sz);
        std::vector<uint8_t> dst_h(sz, 0);
        fill_bytes(src_h, static_cast<uint8_t>(0x5A + (sz & 0x1F)));
        ctx0.memcpy_h2d(src_hidden_dev, src_h.data(), sz);
        transport->CopyDeviceToDevice(ctx0, src_hidden_dev, ctx1, dst_hidden_dev, sz);
        ctx1.memcpy_d2h(dst_h.data(), dst_hidden_dev, sz);
        require(verify_bytes(dst_h, src_h), "CopyDeviceToDevice payload mismatch");
    }
    std::cout << "  [" << label << "] CopyDeviceToDevice (20 KiB + 16 MiB) -> OK\n";

    // Abort wakeup & recovery test
    {
        std::atomic<bool> recv_started{false};
        std::atomic<bool> woke_with_error{false};
        std::thread waiter([&]() {
            recv_started.store(true, std::memory_order_release);
            try {
                (void)transport->Recv(0, 0, ctx1, dst_hidden_dev, 4096, nullptr, 0);
            } catch (const std::runtime_error& e) {
                if (std::string(e.what()).find("simulated_fault") != std::string::npos) {
                    woke_with_error.store(true, std::memory_order_release);
                }
            }
        });
        while (!recv_started.load(std::memory_order_acquire)) {
            std::this_thread::yield();
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(15));
        transport->Abort("simulated_fault");
        waiter.join();
        require(woke_with_error.load(std::memory_order_acquire), "Abort did not wake blocked Recv");

        transport->ResetAbort();
        // Verify recovery after ResetAbort
        std::vector<uint8_t> a(4096, 0x3C), b(4096, 0);
        ctx0.memcpy_h2d(src_hidden_dev, a.data(), a.size());
        TransferMeta m{};
        m.rows = 1;
        m.sequence_id = 99;
        transport->Send(0, 0, ctx0, src_hidden_dev, a.size(), nullptr, 0, m);
        auto got = transport->Recv(0, 0, ctx1, dst_hidden_dev, b.size(), nullptr, 0);
        require(got.sequence_id == 99, "Recovery sequence_id mismatch");
        ctx1.memcpy_d2h(b.data(), dst_hidden_dev, b.size());
        require(verify_bytes(b, a), "Recovery payload mismatch");
        std::cout << "  [" << label << "] Abort wakeup & ResetAbort recovery -> OK\n";
    }

    ctx0.free_device(src_hidden_dev);
    ctx0.free_device(src_aux_dev);
    ctx1.free_device(dst_hidden_dev);
    ctx1.free_device(dst_aux_dev);
}

} // namespace

int main() {
    try {
        test_device_enum_and_dxgi();

        auto gpus = Context::enumerate_gpu_devices(/*discrete_only=*/true);
        const sycl::device dev0 = gpus[0].device;
        const sycl::device dev1 = (gpus.size() >= 2) ? gpus[1].device : gpus[0].device;
        const bool is_real_multigpu = (gpus.size() >= 2);

        std::cout << "\n[Test 2] Shared-Context HostPinnedTransport ("
                  << (is_real_multigpu ? "REAL 2-GPU" : "Virtual PP=2 on GPU0") << ")\n";
        {
            auto stage_ctxs = Context::build_stage_sycl_contexts({dev0, dev1});
            Context ctx0(stage_ctxs[0], dev0);
            Context ctx1(stage_ctxs[1], dev1);
            run_pipelined_suite(ctx0, ctx1, stage_ctxs[0] == stage_ctxs[1], "SharedCtx");
        }
        std::cout << "[Test 2] PASS\n";

        std::cout << "\n[Test 3] Cross-Context Fallback HostPinnedTransport\n";
        {
            sycl::context separate_ctx0(dev0);
            sycl::context separate_ctx1(dev1);
            Context ctx0(separate_ctx0, dev0);
            Context ctx1(separate_ctx1, dev1);
            run_pipelined_suite(ctx0, ctx1, false, "SeparateCtx");
        }
        std::cout << "[Test 3] PASS\n";

        std::cout << "\nALL InterGpuTransportTests PASSED!\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << "\n";
        return 1;
    }
}
