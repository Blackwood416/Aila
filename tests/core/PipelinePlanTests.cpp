#include "core/pipeline/PipelineConfig.hpp"
#include "core/pipeline/PipelinePlan.hpp"
#include "core/pipeline/StageWorker.hpp"

#include <atomic>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace aila::pipeline;
using aila::multigpu::GpuArch;
using aila::multigpu::GpuDeviceProfile;

void expect(bool cond, const std::string& msg) {
    if (!cond) throw std::runtime_error("PipelinePlanTests FAILED: " + msg);
}

GpuDeviceProfile make_a770(int idx, uint64_t vram_gb = 16, int driver = 0) {
    GpuDeviceProfile g{};
    g.l0_index = idx;
    g.name = "Intel Arc A770 #" + std::to_string(idx);
    g.vendor_id = 0x8086;
    g.device_id = 0x56A0;
    g.arch = GpuArch::Dg2;
    g.vram_bytes = vram_gb * (1ULL << 30);
    g.integrated = false;
    g.driver_index = driver;
    return g;
}

void test_config_parsers() {
    std::vector<int> out;
    std::string err;

    expect(PipelineConfig::ParseDeviceList("0, 1 ,2", out, &err) &&
           out == std::vector<int>({0, 1, 2}), "ParseDeviceList valid CSV failed");
    expect(!PipelineConfig::ParseDeviceList("0,,1", out, &err), "Empty element must fail");
    expect(!PipelineConfig::ParseDeviceList("0,1,", out, &err), "Trailing comma must fail");
    expect(!PipelineConfig::ParseDeviceList("0,-1", out, &err), "Negative device must fail");
    expect(!PipelineConfig::ParseDeviceList("0,abc", out, &err), "Non-numeric device must fail");

    expect(PipelineConfig::ParseSplitList("24,16", out, &err) &&
           out == std::vector<int>({24, 16}), "ParseSplitList valid CSV failed");
    expect(!PipelineConfig::ParseSplitList("20,0", out, &err), "Zero layer split must fail");
    expect(!PipelineConfig::ParseSplitList("20,2000", out, &err), "Out-of-range split must fail");

    const auto lenient = PipelineConfig::ParseDeviceListLenient(" 0 1, 2 ");
    expect(lenient == std::vector<int>({0, 1, 2}), "ParseDeviceListLenient mismatch");
}

void test_homogeneous_and_alignment_splits() {
    const std::vector<GpuDeviceProfile> gpus = {make_a770(0, 16), make_a770(1, 16)};

    // Qwen4Exp 40L alignment=4 without spec tail -> [20, 20]
    PipelineConfig cfg{};
    cfg.device_indices = {0, 1};
    auto r1 = BuildPipelinePlan(cfg, 40, /*layer_alignment=*/4, /*has_spec_tail=*/false, gpus);
    expect(r1.ok && r1.plan.Enabled() && r1.plan.auto_split_used && r1.plan.distinct_devices,
           "2-GPU 40L auto split failed: " + r1.error);
    expect(r1.plan.FormatSplit() == "20, 20", "Expected 20, 20 got " + r1.plan.FormatSplit());
    expect(r1.plan.stages[0].layer_begin == 0 && r1.plan.stages[0].layer_end == 20, "Stage 0 bounds");
    expect(r1.plan.stages[1].layer_begin == 20 && r1.plan.stages[1].layer_end == 40, "Stage 1 bounds");
    expect(r1.plan.stages[0].owns_layer(19, 40) && !r1.plan.stages[0].owns_layer(20, 40), "owns_layer boundary");
    expect(r1.plan.stages[1].local_layer_index(25, 40) == 5 &&
           r1.plan.stages[1].local_layer_index(10, 40) == -1, "local_layer_index mismatch");

    // Qwen4Exp 40L alignment=4 WITH spec tail -> [24, 16]
    auto r2 = BuildPipelinePlan(cfg, 40, /*layer_alignment=*/4, /*has_spec_tail=*/true, gpus);
    expect(r2.ok && r2.plan.FormatSplit() == "24, 16", "Expected 24, 16 got " + r2.plan.FormatSplit());

    // Non-4-aligned model (e.g., MistralLarge5 28L / MuseGlimmer 52L with alignment=1)
    auto r3 = BuildPipelinePlan(cfg, 30, /*layer_alignment=*/1, /*has_spec_tail=*/false, gpus);
    expect(r3.ok && r3.plan.FormatSplit() == "15, 15", "Alignment=1 30L expected 15, 15");

    // Heterogeneous VRAM 16G + 8G (ratio 2.0 > 1.2)
    const std::vector<GpuDeviceProfile> hetero = {make_a770(0, 16), make_a770(1, 8)};
    auto r4 = BuildPipelinePlan(cfg, 40, /*layer_alignment=*/4, /*has_spec_tail=*/false, hetero);
    expect(r4.ok && r4.plan.stages[0].layer_count(40) > r4.plan.stages[1].layer_count(40),
           "Heterogeneous VRAM split must assign more layers to 16G stage");
    expect(r4.plan.stages[0].layer_count(40) % 4 == 0 && r4.plan.stages[1].layer_count(40) % 4 == 0,
           "Heterogeneous split with alignment=4 must preserve 4-layer alignment");
}

void test_explicit_split_and_virtual_pp_divisors() {
    const std::vector<GpuDeviceProfile> gpus = {make_a770(0, 16), make_a770(1, 16)};

    // Virtual PP (0, 0) blocked unless allow_virtual_pp=true
    PipelineConfig vcfg{};
    vcfg.device_indices = {0, 0};
    auto r_blocked = BuildPipelinePlan(vcfg, 40, 4, false, gpus);
    expect(!r_blocked.ok, "Virtual PP must be rejected without allow_virtual_pp");

    vcfg.allow_virtual_pp = true;
    auto r_vpp = BuildPipelinePlan(vcfg, 40, 4, false, gpus);
    expect(r_vpp.ok && !r_vpp.plan.distinct_devices, "Virtual PP must succeed when allowed");
    // Critical invariant: Stage 0 sees 2 remaining stages on GPU 0, Stage 1 sees 1 remaining stage
    expect(r_vpp.plan.stages[0].total_stages_on_device == 2 &&
           r_vpp.plan.stages[0].vram_share_divisor == 2,
           "Stage 0 virtual PP vram_share_divisor must be 2");
    expect(r_vpp.plan.stages[1].total_stages_on_device == 2 &&
           r_vpp.plan.stages[1].vram_share_divisor == 1,
           "Stage 1 virtual PP vram_share_divisor (remaining) must be 1");

    // Explicit split validation
    PipelineConfig ecfg{};
    ecfg.device_indices = {0, 1};
    ecfg.layer_splits = {12, 28};
    auto r_exp = BuildPipelinePlan(ecfg, 40, 4, false, gpus);
    expect(r_exp.ok && !r_exp.plan.auto_split_used && r_exp.plan.FormatSplit() == "12, 28",
           "Explicit split 12,28 failed");

    ecfg.layer_splits = {12, 20}; // sum != 40
    expect(!BuildPipelinePlan(ecfg, 40, 4, false, gpus).ok, "Mismatched split sum must fail");

    ecfg.layer_splits = {12, 14, 14}; // count != 2
    expect(!BuildPipelinePlan(ecfg, 40, 4, false, gpus).ok, "Mismatched split count must fail");

    // Single stage fallback & validation
    PipelineConfig scfg{};
    auto r_single = BuildPipelinePlan(scfg, 40, 4, false, gpus);
    expect(r_single.ok && !r_single.plan.Enabled() && r_single.plan.StageCount() == 1 &&
           r_single.plan.Head().layer_count(40) == 40,
           "Single-stage fallback mismatch");

    PipelineConfig neg_single{};
    neg_single.device_indices = {-1};
    expect(!BuildPipelinePlan(neg_single, 40, 4, false, gpus).ok,
           "Single-stage negative device index must fail");

    PipelineConfig bad_split_single{};
    bad_split_single.device_indices = {0};
    bad_split_single.layer_splits = {20, 20};
    expect(!BuildPipelinePlan(bad_split_single, 40, 4, false, gpus).ok,
           "Single-stage mismatched split count must fail");

    bad_split_single.layer_splits = {32};
    expect(!BuildPipelinePlan(bad_split_single, 40, 4, false, gpus).ok,
           "Single-stage mismatched split sum must fail");

    // Filtered / reordered gpu_profiles must match by l0_index, not vector position
    const std::vector<GpuDeviceProfile> reordered = {make_a770(3, 8), make_a770(1, 16)};
    PipelineConfig rcfg{};
    rcfg.device_indices = {1, 3};
    auto r_reord = BuildPipelinePlan(rcfg, 40, 4, false, reordered);
    expect(r_reord.ok && r_reord.plan.stages[0].layer_count(40) > r_reord.plan.stages[1].layer_count(40),
           "Reordered gpu_profiles must assign more layers to l0_index=1 (16G) than l0_index=3 (8G)");
}

void test_stage_worker_ordering_and_exceptions() {
    std::vector<int> order;
    {
        StageWorker w;
        for (int i = 0; i < 8; ++i) {
            w.Submit([&order, i]() { order.push_back(i); });
            w.WaitOrThrow();
        }
        expect(order.size() == 8 && order.front() == 0 && order.back() == 7,
               "StageWorker must execute tasks in submission order");

        w.Submit([]() { throw std::runtime_error("worker_boom"); });
        bool caught = false;
        try {
            w.WaitOrThrow();
        } catch (const std::runtime_error& e) {
            caught = (std::string(e.what()) == "worker_boom");
        }
        expect(caught, "StageWorker must propagate exceptions accurately");

        // Worker remains healthy after exception
        std::atomic<int> after{0};
        w.Submit([&after]() { after.store(42); });
        w.WaitOrThrow();
        expect(after.load() == 42, "StageWorker must remain reusable after exception");
    }
}

} // namespace

int main() {
    try {
        test_config_parsers();
        test_homogeneous_and_alignment_splits();
        test_explicit_split_and_virtual_pp_divisors();
        test_stage_worker_ordering_and_exceptions();
        std::cout << "AilaPipelinePlanTests: passed\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << ex.what() << "\n";
        return 1;
    }
}
