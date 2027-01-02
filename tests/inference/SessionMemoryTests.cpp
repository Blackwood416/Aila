#include "memory/SessionMemory.hpp"
#include "base/AllocationBudget.hpp"

#include <climits>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

// Provide storage for EnvUtils extern globals in standalone test binary.
namespace aila::env {
int g_q35_prefill_step_override = 0;
bool g_kv_quant_override = false;
}  // namespace aila::env

namespace {

void Expect(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

template <typename Fn>
void ExpectInvalid(Fn&& fn) {
    try { fn(); }
    catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("Invalid/overflowed memory reservation was accepted");
}

void TestKnownModelShapes() {
    Qwen3Config q3;
    q3.num_hidden_layers = 28;
    q3.num_key_value_heads = 8;
    q3.head_dim = 128;
    const auto dense = aila::memory::qwen3_session_memory(q3, 512);
    Expect(dense.deviceBytes == 58720256 && dense.hostBytes == 0,
           "Qwen3 0.6B BF16 cache must reserve 56 MiB per session");

    Qwen35TextConfig hybrid;
    const auto small = aila::memory::qwen35_session_memory(hybrid, 512, 4);
    // 6 Full KV layers: 6,291,456 B. 18 recurrent layers: 20,201,472 B.
    Expect(small.deviceBytes == 26492928 && small.hostBytes == 101007360,
           "Qwen3.5 0.8B cache/mirror/checkpoint payload differs from known dimensions");
    const auto noSnapshots = aila::memory::qwen35_session_memory(hybrid, 512, 0);
    Expect(noSnapshots.deviceBytes == small.deviceBytes && noSnapshots.hostBytes == 20201472,
           "Disabling checkpoints must retain the host mirror and all device states");
    const auto longer = aila::memory::qwen35_session_memory(hybrid, 1024, 4);
    Expect(longer.deviceBytes == small.deviceBytes + 6291456 && longer.hostBytes == small.hostBytes,
           "Longer context should grow Full KV only, not recurrent states or host snapshots");

    hybrid.num_hidden_layers = 32;
    hybrid.num_key_value_heads = 4;
    hybrid.linear_num_value_heads = 32;
    const auto grouped = aila::memory::qwen35_session_memory(hybrid, 512, 4);
    Expect(grouped.deviceBytes == 69468160 && grouped.hostBytes == 263454720,
           "Grouped DeltaNet heads must size state by value heads and convolution by Q/K/V channels");

    // Qwen3.8-27B (64 layers: 16 full + 48 linear, 4 kv_heads, 256 head_dim, 16:48 linear heads).
    Qwen35TextConfig q27b;
    q27b.hidden_size = 5120;
    q27b.num_attention_heads = 24;
    q27b.num_key_value_heads = 4;
    q27b.head_dim = 256;
    q27b.num_hidden_layers = 64;
    q27b.intermediate_size = 17408;
    q27b.linear_num_key_heads = 16;
    q27b.linear_num_value_heads = 48;
    q27b.linear_key_head_dim = 128;
    q27b.linear_value_head_dim = 128;
    q27b.linear_conv_kernel_dim = 4;
    Expect(is_exact_qwen35_hybrid_27b_spec(q27b) && is_supported_qwen35_hybrid_text_spec(q27b),
           "Qwen3.8-27B text config must be recognized as supported Qwen3.5 Hybrid spec");
    const auto q27bGpu = aila::memory::qwen35_session_memory(q27b, 8192, 0, false);
    const auto q27bOffload = aila::memory::qwen35_session_memory(q27b, 8192, 0, true);
    const size_t q27b8kFullKv = size_t{16} * 4 * 8192 * 256 * 4; // 512 MiB
    Expect(q27bGpu.deviceBytes == q27bOffload.deviceBytes + q27b8kFullKv,
           "Host KV offload must move full-attention KV bytes out of per-session device reservation");
    Expect(q27bOffload.hostBytes == q27bGpu.hostBytes + q27b8kFullKv,
           "Host KV offload must add full-attention KV bytes into per-session host reservation");
}

void TestLayerTypesAndConvolution() {
    Qwen35TextConfig config;
    config.num_hidden_layers = 5;
    config.num_key_value_heads = 2;
    config.head_dim = 3;
    config.linear_num_key_heads = 2;
    config.linear_num_value_heads = 4;
    config.linear_key_head_dim = 3;
    config.linear_value_head_dim = 5;
    config.linear_conv_kernel_dim = 2;
    config.layer_types = {"full_attention", "linear_attention"};
    const auto partial = aila::memory::qwen35_session_memory(config, 7, 2);
    Expect(partial.deviceBytes == 1440 && partial.hostBytes == 3312,
           "Explicit layer types and fallback fourth-layer Full Attention must agree");
    config.layer_types = {"full_attention", "linear_attention", "linear_attention",
                          "full_attention", "linear_attention"};
    const auto explicitPlan = aila::memory::qwen35_session_memory(config, 7, 2);
    Expect(explicitPlan.deviceBytes == partial.deviceBytes && explicitPlan.hostBytes == partial.hostBytes,
           "Explicit plan must match equivalent fallback layers");
    config.linear_conv_kernel_dim = 1;
    const auto noHistory = aila::memory::qwen35_session_memory(config, 7, 2);
    Expect(noHistory.deviceBytes == 1056 && noHistory.hostBytes == 2160,
           "Kernel size one must not reserve convolution history");
}

void TestInvalidAndOverflow() {
    Qwen3Config q3;
    ExpectInvalid([&] { aila::memory::qwen3_session_memory(q3, 0); });
    q3.head_dim = -1;
    ExpectInvalid([&] { aila::memory::qwen3_session_memory(q3, 512); });
    q3.num_hidden_layers = q3.num_key_value_heads = q3.head_dim = INT_MAX;
    ExpectInvalid([&] { aila::memory::qwen3_session_memory(q3, INT_MAX); });

    Qwen35TextConfig hybrid;
    hybrid.layer_types = {"unexpected_attention"};
    ExpectInvalid([&] { aila::memory::qwen35_session_memory(hybrid, 512, 4); });
    hybrid.layer_types.assign(25, "linear_attention");
    ExpectInvalid([&] { aila::memory::qwen35_session_memory(hybrid, 512, 4); });
    hybrid.layer_types.clear();
    hybrid.linear_conv_kernel_dim = 0;
    ExpectInvalid([&] { aila::memory::qwen35_session_memory(hybrid, 512, 4); });
    hybrid.linear_conv_kernel_dim = 4;
    const size_t maximum = std::numeric_limits<size_t>::max();
    ExpectInvalid([&] { aila::memory::qwen35_session_memory(hybrid, 512, maximum); });
    const size_t mirrorBytes = 20201472;
    const size_t safeSnapshots = maximum / mirrorBytes - 1;
    const auto boundary = aila::memory::qwen35_session_memory(hybrid, 512, safeSnapshots);
    Expect(boundary.hostBytes == (safeSnapshots + 1) * mirrorBytes,
           "Largest representable snapshot reservation should remain exact");
    ExpectInvalid([&] { aila::memory::qwen35_session_memory(hybrid, 512, safeSnapshots + 1); });
    hybrid.num_hidden_layers = hybrid.num_key_value_heads = hybrid.head_dim = INT_MAX;
    ExpectInvalid([&] { aila::memory::qwen35_session_memory(hybrid, INT_MAX, 4); });
}

void TestAllocationBudget() {
    using aila::memory::AllocationBudget;
    using aila::memory::AllocationLimitExceeded;
    AllocationBudget budget;
    budget.SetLimit(100);
    budget.Acquire(40, "Device");
    budget.Acquire(60, "Device");
    Expect(budget.Current() == 100 && budget.Peak() == 100 && budget.Count() == 2,
           "Exact allocation budget boundary must be admissible");
    bool rejected = false;
    try { budget.Acquire(1, "Device"); } catch (const AllocationLimitExceeded&) { rejected = true; }
    Expect(rejected && budget.Current() == 100 && budget.Count() == 2 && budget.Peak() == 100,
           "Rejected allocation changed the ledger");
    rejected = false;
    try { budget.SetLimit(99); } catch (const AllocationLimitExceeded&) { rejected = true; }
    Expect(rejected && budget.Limit() == 100, "Failed budget shrink changed the limit");
    budget.Release(60);
    budget.SetLimit(50);
    budget.Acquire(10, "Device");
    budget.Release(40);
    budget.Release(10);
    Expect(budget.Current() == 0 && budget.Count() == 0 && budget.Peak() == 100,
           "Allocation release/reuse lost accounting or its peak");
    budget.SetLimit(0);
    budget.Acquire((std::numeric_limits<size_t>::max)(), "Device");
    rejected = false;
    try { budget.Acquire(1, "Device"); } catch (const AllocationLimitExceeded&) { rejected = true; }
    Expect(rejected && budget.Current() == (std::numeric_limits<size_t>::max)(),
           "Unlimited budget allowed integer overflow");
    budget.Release((std::numeric_limits<size_t>::max)());
}

void TestQwen4ExpSessionMemory() {
    Qwen4ExpTextConfig config; // default constructor is the supported 48-layer geometry
    const auto fixed = aila::memory::qwen4exp_session_memory(config, 2048, 0);
    Expect(fixed.deviceBytes == 176234496 && fixed.hostBytes == 117669888,
           "Qwen4Exp device payload or IPC host mirror differs from the fixed geometry");
    const auto snapshots = aila::memory::qwen4exp_session_memory(config, 2048, 4);
    Expect(snapshots.deviceBytes == fixed.deviceBytes && snapshots.hostBytes == 589824000,
           "Qwen4Exp snapshots must add one PLE copy each without changing the device payload");
    const auto longer = aila::memory::qwen4exp_session_memory(config, 4096, 0);
    Expect(longer.deviceBytes > fixed.deviceBytes && longer.hostBytes == fixed.hostBytes,
           "Longer Qwen4Exp context must grow Full KV/indexer, not the recurrent host mirror");

    // The Session builder hardcodes the 4:1 interval and these head shapes, so
    // a differing config must be rejected before any device reservation.
    Qwen4ExpTextConfig wrongInterval;
    wrongInterval.full_attention_interval = 3;
    ExpectInvalid([&] { aila::memory::qwen4exp_session_memory(wrongInterval, 2048, 0); });
    Qwen4ExpTextConfig wrongPlan;
    wrongPlan.layer_types.assign(48, "linear_attention");
    ExpectInvalid([&] { aila::memory::qwen4exp_session_memory(wrongPlan, 2048, 0); });
    Qwen4ExpTextConfig unsupported;
    unsupported.num_hidden_layers = 24;
    ExpectInvalid([&] { aila::memory::qwen4exp_session_memory(unsupported, 2048, 0); });
    ExpectInvalid([&] { aila::memory::qwen4exp_session_memory(config, 0, 0); });
    ExpectInvalid([&] {
        aila::memory::qwen4exp_session_memory(config, 2048, (std::numeric_limits<size_t>::max)());
    });

    auto set_env = [](const char* k, const char* v) {
#ifdef _WIN32
        _putenv_s(k, v ? v : "");
#else
        if (v) setenv(k, v, 1); else unsetenv(k);
#endif
    };
    set_env("AILA_Q4E_KV_STREAM", "1");
    set_env("AILA_Q4E_KV_RESIDENT_TOKENS", "8208");
    const auto planSmall = aila::memory::qwen4exp_kv_stream_plan(4096);
    Expect(!planSmall.enabled, "KV stream must stay off when capacity fits resident tokens");
    const auto planLarge = aila::memory::qwen4exp_kv_stream_plan(32768);
    Expect(planLarge.enabled && planLarge.residentTokens == 8208 && planLarge.slotCount == 2052 && planLarge.blockCount == 8192,
           "KV stream plan mismatch at 32768 capacity");
    const auto streamedBf16 = aila::memory::qwen4exp_session_memory(config, 32768, 0, 2);
    const auto streamedInt8 = aila::memory::qwen4exp_session_memory(config, 32768, 0, 1);
    set_env("AILA_Q4E_KV_STREAM", nullptr);
    set_env("AILA_Q4E_KV_RESIDENT_TOKENS", nullptr);
    const auto unstreamedBf16 = aila::memory::qwen4exp_session_memory(config, 32768, 0, 2);
    const size_t expectedIndexerTailDevice = size_t{12} * 8 * 128 * 2;
    Expect(streamedBf16.deviceBytes < unstreamedBf16.deviceBytes,
           "Streamed 32K BF16 device reservation must be smaller than unstreamed");
    Expect(streamedBf16.hostBytes == unstreamedBf16.hostBytes + aila::memory::qwen4exp_kv_bytes(config, 32768, 2).total(),
           "Streamed 32K BF16 host reservation must include full host KV without full raw indexer_k");
    Expect(streamedInt8.deviceBytes < streamedBf16.deviceBytes,
           "Streamed 32K INT8 device reservation must be smaller than BF16");
    Expect(streamedInt8.hostBytes == unstreamedBf16.hostBytes + aila::memory::qwen4exp_kv_bytes(config, 32768, 1).total(),
           "Streamed 32K INT8 host reservation must include full int8 host KV without full raw indexer_k");
    (void)expectedIndexerTailDevice;
    Expect(aila::memory::qwen4exp_kv_stream_select_auto_resident_tokens(config, 262144, size_t{500} << 20, 1) == 32768,
           "Auto resident tier should pick 32768 for 500 MiB INT8 262K budget");
    Expect(aila::memory::qwen4exp_kv_stream_select_auto_resident_tokens(config, 262144, size_t{120} << 20, 1) == 8208,
           "Auto resident tier should fall back to 8208 for tight 120 MiB budget");
    Expect(!aila::memory::qwen4exp_kv_stream_plan(32768, 0, 2).enabled,
           "Auto KV stream stays off at 32K BF16");
    Expect(aila::memory::qwen4exp_kv_stream_plan(65536, 0, 2).enabled,
           "Auto KV stream turns on at 64K BF16");
    Expect(!aila::memory::qwen4exp_kv_stream_plan(65536, 0, 1).enabled,
           "Auto KV stream stays off at 64K INT8");
    Expect(aila::memory::qwen4exp_kv_stream_plan(131072, 0, 1).enabled,
           "Auto KV stream turns on at 128K INT8");
}

void TestQwen4ExpSessionResidencyPlan() {
    using aila::memory::qwen4exp_default_requested_resident_sessions;
    using aila::memory::qwen4exp_plan_session_residency;

    // Default requested residency keeps single-stream & TWO_CHAT_CACHE at 1,
    // while real concurrent --sessions N requests N (unless env overrides).
    Expect(qwen4exp_default_requested_resident_sessions(1, false, 0) == 1,
           "sessions=1 should request 1 resident session");
    Expect(qwen4exp_default_requested_resident_sessions(2, true, 0) == 1,
           "TWO_CHAT_CACHE (sessions=1, capacity=2) should still request 1 resident session");
    Expect(qwen4exp_default_requested_resident_sessions(2, false, 0) == 2,
           "concurrent sessions=2 should request 2 resident sessions");
    Expect(qwen4exp_default_requested_resident_sessions(2, false, 1) == 1,
           "explicit env override=1 should cap requested resident sessions to 1");
    Expect(qwen4exp_default_requested_resident_sessions(1, false, 3) == 3,
           "explicit env override=3 should override default");

    constexpr size_t kMiB = size_t{1} << 20;
    const size_t ceiling = 15000 * kMiB;
    const size_t staticAlloc = 3500 * kMiB;
    const size_t fixedReserve = 1800 * kMiB;
    const size_t perSession = 552 * kMiB;
    const size_t minExpert = 1024 * kMiB;

    const auto p1 = qwen4exp_plan_session_residency(
        1, ceiling, staticAlloc, fixedReserve, perSession, minExpert);
    Expect(p1.admittedSessions == 1 && !p1.capped &&
           p1.reservedSessionBytes == perSession &&
           p1.expertCacheBytes == (ceiling - staticAlloc - fixedReserve - perSession),
           "single-session plan must match exact legacy accounting");

    const auto p2 = qwen4exp_plan_session_residency(
        2, ceiling, staticAlloc, fixedReserve, perSession, minExpert);
    Expect(p2.admittedSessions == 2 && !p2.capped &&
           p2.reservedSessionBytes == 2 * perSession &&
           p2.expertCacheBytes == p1.expertCacheBytes - perSession,
           "two-session plan must deduct exactly one extra session from expert cache");

    // Tight VRAM: headroom = 3000 MiB, minExpert = 1024 MiB => 1976 MiB / 552 MiB = 3 sessions fit.
    const auto pCap = qwen4exp_plan_session_residency(
        6, staticAlloc + fixedReserve + 3000 * kMiB, staticAlloc, fixedReserve, perSession, minExpert);
    Expect(pCap.requestedSessions == 6 && pCap.admittedSessions == 3 && pCap.capped &&
           pCap.reservedSessionBytes == 3 * perSession &&
           pCap.expertCacheBytes >= minExpert,
           "oversubscribed residency request must cap cleanly while preserving minExpertCacheBytes");

    // Extreme tight VRAM: must stay safe at 1 session and minExpertCacheBytes without underflow.
    const auto pTight = qwen4exp_plan_session_residency(
        4, staticAlloc + fixedReserve + 500 * kMiB, staticAlloc, fixedReserve, perSession, minExpert);
    Expect(pTight.admittedSessions == 1 && pTight.capped && pTight.expertCacheBytes == minExpert,
           "tight VRAM must fall back to 1 resident session and minimum expert cache");
}

void TestDory2SessionMemory() {
    Dory2TextConfig cfg;
    cfg.num_key_value_heads = 2;
    cfg.head_dim = 8;
    cfg.linear_num_value_heads = 4;
    cfg.linear_value_head_dim = 4;
    cfg.linear_num_key_heads = 2;
    cfg.linear_key_head_dim = 8;
    cfg.linear_num_householder = 3;
    cfg.linear_conv_kernel_dim = 4;
    cfg.n_input_layers = 2;
    cfg.n_recurrent_layers = 3;
    cfg.n_output_layers = 2;
    cfg.n_recurrent_loops = 4;
    // Physical layers: 2 input ("M*"), 3 recurrent ("M*-"), 2 output ("-*").
    // Virtual layers across 4 loops: 5 'M' (1 + 4*1), 6 '*' in per_loop (1 + 4*1 + 1),
    // 3 '*' in last_loop (1 + 1 shared + 1), and 5 '-' (0 bytes).
    cfg.layer_pattern = "M*M*--*";

    // Per-layer sizes at capacity=16:
    //   conv_rows = 3, conv_dim = 3*4*4 + (3+1)*(2*8) = 112
    //   gdp_bytes = 3*112*2 + 4*8*4*4 = 672 + 512 = 1184
    //   kv_bytes  = 2*2*2*8*16 = 1024
    cfg.recurrent_kv_cache_mode = "per_loop";
    const auto perLoop = aila::memory::dory2_session_memory(cfg, 16);
    Expect(perLoop.deviceBytes == 12064 && perLoop.hostBytes == 0,
           "Dory2 per_loop session memory must size all virtual M and * layers");
    const auto perLoopSnapshots = aila::memory::dory2_session_memory(cfg, 16, 4);
    Expect(perLoopSnapshots.deviceBytes == perLoop.deviceBytes &&
               perLoopSnapshots.hostBytes == 5 * 1184 * 4,
           "Dory2 host snapshot reservation must cover all virtual GDP recurrent states");

    cfg.recurrent_kv_cache_mode = "last_loop";
    const auto lastLoop = aila::memory::dory2_session_memory(cfg, 16);
    Expect(lastLoop.deviceBytes == 8992 && lastLoop.hostBytes == 0,
           "Dory2 last_loop must share recurrent * KV cache across loops while retaining input/output * and all M states");
    Expect(perLoop.deviceBytes - lastLoop.deviceBytes == 3 * 1024,
           "Dory2 last_loop savings must equal (loops - 1) copies of recurrent full-attention KV");
    const auto lastLoopSnapshots = aila::memory::dory2_session_memory(cfg, 16, 4);
    Expect(lastLoopSnapshots.deviceBytes == lastLoop.deviceBytes &&
               lastLoopSnapshots.hostBytes == perLoopSnapshots.hostBytes,
           "Dory2 last_loop host snapshot reservation must retain all virtual GDP recurrent states");
    const auto noSnapshots = aila::memory::dory2_session_memory(cfg, 16, 0);
    Expect(noSnapshots.deviceBytes == lastLoop.deviceBytes && noSnapshots.hostBytes == 0,
           "Dory2 maxSnapshots=0 must not reserve snapshot host memory");

    // Doubling capacity grows full-attention '*' KV only, not linear-attention 'M' states.
    cfg.recurrent_kv_cache_mode = "per_loop";
    const auto perLoopDouble = aila::memory::dory2_session_memory(cfg, 32);
    Expect(perLoopDouble.deviceBytes == perLoop.deviceBytes + 6 * 1024 && perLoopDouble.hostBytes == 0,
           "Doubling Dory2 capacity must grow only full-attention KV bytes in per_loop mode");
    cfg.recurrent_kv_cache_mode = "last_loop";
    const auto lastLoopDouble = aila::memory::dory2_session_memory(cfg, 32);
    Expect(lastLoopDouble.deviceBytes == lastLoop.deviceBytes + 3 * 1024 && lastLoopDouble.hostBytes == 0,
           "Doubling Dory2 capacity must grow only shared+non-recurrent KV bytes in last_loop mode");

    // Kernel size 1 drops convolution history (conv_rows == 0), keeping recurrent state only.
    cfg.recurrent_kv_cache_mode = "per_loop";
    cfg.linear_conv_kernel_dim = 1;
    const auto noConvHistory = aila::memory::dory2_session_memory(cfg, 16);
    Expect(noConvHistory.deviceBytes == 5 * 512 + 6 * 1024 && noConvHistory.hostBytes == 0,
           "Dory2 linear_conv_kernel_dim=1 must reserve zero convolution history");

    // Pure MLP pattern reserves zero session KV/GDP bytes.
    cfg.layer_pattern = "-------";
    const auto mlpOnly = aila::memory::dory2_session_memory(cfg, 16);
    Expect(mlpOnly.deviceBytes == 0 && mlpOnly.hostBytes == 0,
           "Dory2 MLP-only pattern must reserve zero session bytes");

    // Invalid dimensions and integer overflows must be rejected.
    Dory2TextConfig bad = cfg;
    bad.linear_conv_kernel_dim = 4;
    bad.layer_pattern = "M*M*--*";
    ExpectInvalid([&] { aila::memory::dory2_session_memory(bad, 0); });
    ExpectInvalid([&] { aila::memory::dory2_session_memory(bad, -4); });

    Dory2TextConfig zeroLoops = bad;
    zeroLoops.n_recurrent_loops = 0;
    ExpectInvalid([&] { aila::memory::dory2_session_memory(zeroLoops, 16); });

    Dory2TextConfig zeroRec = bad;
    zeroRec.n_recurrent_layers = 0;
    ExpectInvalid([&] { aila::memory::dory2_session_memory(zeroRec, 16); });

    Dory2TextConfig zeroConv = bad;
    zeroConv.linear_conv_kernel_dim = 0;
    ExpectInvalid([&] { aila::memory::dory2_session_memory(zeroConv, 16); });

    Dory2TextConfig zeroHouseholder = bad;
    zeroHouseholder.linear_num_householder = 0;
    ExpectInvalid([&] { aila::memory::dory2_session_memory(zeroHouseholder, 16); });

    Dory2TextConfig negHeadDim = bad;
    negHeadDim.head_dim = -1;
    ExpectInvalid([&] { aila::memory::dory2_session_memory(negHeadDim, 16); });

    Dory2TextConfig overflowKv = bad;
    overflowKv.num_key_value_heads = INT_MAX;
    overflowKv.head_dim = INT_MAX;
    ExpectInvalid([&] { aila::memory::dory2_session_memory(overflowKv, INT_MAX); });

    Dory2TextConfig overflowGdp = bad;
    overflowGdp.linear_num_value_heads = INT_MAX;
    overflowGdp.linear_key_head_dim = INT_MAX;
    overflowGdp.linear_value_head_dim = INT_MAX;
    ExpectInvalid([&] { aila::memory::dory2_session_memory(overflowGdp, 16); });
}

} // namespace

int main() {
    try {
        TestKnownModelShapes();
        TestLayerTypesAndConvolution();
        TestInvalidAndOverflow();
        TestAllocationBudget();
        TestQwen4ExpSessionMemory();
        TestQwen4ExpSessionResidencyPlan();
        TestDory2SessionMemory();
        std::cout << "Session memory reservation tests passed (known models, layer plans, overflow, allocation budgets).\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
