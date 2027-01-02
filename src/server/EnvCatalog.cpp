#include "server/EnvCatalog.hpp"

#include "runtime/ChildEnvironment.hpp"
#include "utils/Win32Utf8.hpp"

#include <json/json.h>

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <set>
#include <vector>

namespace aila::server {
namespace {

#ifdef _WIN32
std::wstring Utf8ToWide(std::string_view value) {
    return aila::win32::utf8_to_wide(value, true);
}

std::string WideToUtf8(std::wstring_view value) {
    return aila::win32::wide_to_utf8(value, true);
}
#endif

std::string LowerAscii(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (const unsigned char ch : s) out.push_back(static_cast<char>(std::tolower(ch)));
    return out;
}

} // namespace

const std::vector<EnvVarSpec>& GetEnvCatalog() {
    using aila::ConfigTier;
    static const std::vector<EnvVarSpec> kCatalog = {
        // 0. Global Resources (P1 canonical cross-backend controls)
        {"AILA_VRAM_RESERVE_MB", "Global Resources", "int", "",
         "Global VRAM headroom reserve (MiB) across all backends (empty=backend default: 950/1050/1400 MiB).",
         "Lowering below 800 MiB risks WDDM paging.", ConfigTier::Standard, ""},
        {"AILA_HOST_RAM_BUDGET_MB", "Global Resources", "int", "0",
         "Global host RAM budget cap in MiB for offloaded arenas and host caches (0=auto).", "",
         ConfigTier::Standard, ""},
        {"AILA_CPU_THREADS", "Global Resources", "int", "",
         "Global CPU worker thread count across heterogeneous MoE/MLP/vision backends (empty=auto).", "",
         ConfigTier::Standard, ""},
        {"AILA_CPU_CORE_BASE", "Global Resources", "int", "0",
         "First physical core index of the exclusive worker CPU partition (0=disabled/auto).", "",
         ConfigTier::Standard, ""},
        {"AILA_CPU_CORE_COUNT", "Global Resources", "int", "0",
         "Physical cores in the exclusive worker CPU partition (0=all cores; <4 disables partitioning).", "",
         ConfigTier::Standard, ""},
        {"AILA_CPU_POOL_PIN", "Global Resources", "bool", "1",
         "Pin CPU worker and tile pool threads to physical cores.", "",
         ConfigTier::Standard, ""},
        {"AILA_CPU_POOL_SPIN_US", "Global Resources", "int", "500",
         "Spin duration in microseconds before CpuTilePool workers sleep.", "",
         ConfigTier::Experimental, ""},
        {"AILA_ARENA_FILL_THREADS", "Global Resources", "int", "4",
         "Parallel thread count used to populate host weight arenas at model load (1..16).", "",
         ConfigTier::Experimental, ""},
        {"AILA_PREFILL_CHUNK", "Global Resources", "int", "",
         "Global prompt prefill chunk size across all backends (empty=backend default).", "",
         ConfigTier::Standard, ""},
        {"AILA_GPU_LAYERS", "Global Resources", "int", "-1",
         "Global override for number of offloadable layers resident in GPU VRAM (-1=auto).", "",
         ConfigTier::Standard, ""},
        {"AILA_SKIP_VISION", "Global Resources", "bool", "0",
         "Skip loading/retaining multimodal vision encoder weights for text-only runs.", "",
         ConfigTier::Standard, ""},
        {"AILA_HOST_ARENA_LARGE_PAGES", "Global Resources", "bool", "",
         "Global override for MEM_LARGE_PAGES / hugepages on host weight arenas (empty=backend default).", "",
         ConfigTier::Experimental, ""},

        // 0b. Multi-GPU Topology
        {"AILA_MULTIGPU_MODE", "Multi-GPU", "string", "",
         "Explicit multi-GPU execution mode override (dp / pd / pp).", "",
         ConfigTier::Standard, ""},
        {"AILA_DP_DEVICES", "Multi-GPU", "string", "",
         "Comma-separated Level Zero GPU indices for Data Parallel workers.", "",
         ConfigTier::Standard, ""},
        {"AILA_PP_DEVICES", "Multi-GPU", "string", "",
         "Comma-separated Level Zero GPU indices for Pipeline Parallel stages.", "",
         ConfigTier::Standard, ""},
        {"AILA_PP_SPLIT", "Multi-GPU", "string", "",
         "Explicit per-stage layer split counts or ratios for Pipeline Parallelism.", "",
         ConfigTier::Experimental, ""},
        {"AILA_PP_PREFILL_MICRO_CHUNK", "Multi-GPU", "int", "-1",
         "Pipeline Parallel prefill micro-chunk token count (-1=auto).", "",
         ConfigTier::Experimental, ""},
        {"AILA_PP_PARALLEL_LOAD", "Multi-GPU", "bool", "0",
         "Load Pipeline Parallel follower stages concurrently with Stage 0 (0=sequential, 1=parallel).", "",
         ConfigTier::Experimental, ""},
        {"AILA_PD_PREFILL_DEVICES", "Multi-GPU", "string", "",
         "Comma-separated GPU indices for Prefill workers in Prefill-Decode disaggregation.", "",
         ConfigTier::Standard, ""},
        {"AILA_PD_DECODE_DEVICES", "Multi-GPU", "string", "",
         "Comma-separated GPU indices for Decode workers in Prefill-Decode disaggregation.", "",
         ConfigTier::Standard, ""},
        {"AILA_PD_MIN_PREFILL_TOKENS", "Multi-GPU", "int", "256",
         "Minimum prompt token threshold to route requests to Prefill workers in PD mode.", "",
         ConfigTier::Experimental, ""},

        // 1. General & Logging
        {"AILA_LOG_LEVEL", "General & Logging", "string", "info",
         "Minimum log level: verbose (-1), debug (0), info (1), warning (2), error (3).", "",
         ConfigTier::Standard, ""},
        {"AILA_INIT_WARMUP", "General & Logging", "int", "-1",
         "Init warmup: 0=skip, 1=force, -1=auto.", "",
         ConfigTier::Test, ""},
        {"AILA_INIT_WARMUP_ROWS", "General & Logging", "int", "16",
         "Row count of Qwen4Exp load-time warmup chunk.", "",
         ConfigTier::Test, ""},
        {"AILA_INIT_WARMUP_BATCH", "General & Logging", "int", "1",
         "Decode batch size warmed up at model load (1..4).", "",
         ConfigTier::Experimental, ""},
        {"AILA_DEVICE_SAMPLING", "General & Logging", "bool", "1",
         "Allow GPU device-side sampling (0=force host fallback, 1=GPU).", "",
         ConfigTier::Standard, ""},

        // 2. KV Quantization
        {"AILA_KV_QUANT", "KV Quantization", "bool", "0",
         "Global KV cache quantization fallback for model backends.", "",
         ConfigTier::Standard, ""},
        {"AILA_KV_QUANT_FORMAT", "KV Quantization", "string", "",
         "KV quantization format when AILA_KV_QUANT=1: int8 for symmetric INT8, empty/fp8 for FP8 E4M3.", "",
         ConfigTier::Standard, ""},
        {"AILA_ASR_KV_QUANT", "KV Quantization", "bool", "",
         "ASR-specific KV quantization override (empty inherits global).", "",
         ConfigTier::Standard, ""},
        {"AILA_TTS_KV_QUANT", "KV Quantization", "bool", "",
         "TTS-specific KV quantization override (talker & predictor).", "",
         ConfigTier::Standard, ""},
        {"AILA_VLM_KV_QUANT", "KV Quantization", "bool", "",
         "Qwen3.5 VLM-specific KV quantization override.", "",
         ConfigTier::Standard, ""},

        // 3. BNB4 & Aurex Prefill
        {"AILA_BNB4_FUSED_PREFILL", "BNB4 & Aurex Prefill", "int", "-1",
         "Prefill GEMM mode: 1=fused NF4, 0=dequant+Aurex GEMM, -1=auto.", "",
         ConfigTier::Experimental, ""},
        {"AILA_BNB4_GEMM_XMX", "BNB4 & Aurex Prefill", "bool", "",
         "Process-wide override for Aurex ESIMD NF4 GEMM (empty=auto).", "",
         ConfigTier::Experimental, ""},
        {"AILA_BNB4_ONEDNN_MIN_M", "BNB4 & Aurex Prefill", "int", "128",
         "Minimum sequence length M to route dense NF4 projections to dequant+Aurex GEMM.", "",
         ConfigTier::Experimental, ""},

        // 4. Decode Attention
        {"AILA_Q3_DECODE_GRAPH", "Decode Attention", "bool", "1",
         "Enable native Level Zero Aurex decode graph for single-row Qwen3 NF4/BF16 decode.", "",
         ConfigTier::Test, ""},
        {"AILA_ATTN_DECODE_ROWS", "Decode Attention", "int", "1",
         "Merge eligible decode rows into batched attention launch (1=on, 0=per-row).", "",
         ConfigTier::Experimental, ""},
        {"AILA_ATTN_DECODE_WG", "Decode Attention", "int", "512",
         "Decode attention work-group size.", "",
         ConfigTier::Test, ""},
        {"AILA_ATTN_DECODE_WINDOW", "Decode Attention", "int", "0",
         "Decode sliding window size (0=full context).",
         "Positive values trade quality for throughput at long context.",
         ConfigTier::Experimental, ""},
        {"AILA_ATTN_DECODE_WINDOW_START", "Decode Attention", "int", "-1",
         "Context length threshold to activate decode window (-1=auto).", "",
         ConfigTier::Experimental, ""},
        {"AILA_ATTN_DECODE_SINK", "Decode Attention", "int", "-1",
         "Prefix sink tokens kept with decode window (-1=auto).", "",
         ConfigTier::Experimental, ""},

        // 5. Qwen3.5 Hybrid & Vision
        {"AILA_Q35_DECODE_GRAPH", "Qwen3.5 Hybrid & Vision", "bool", "1",
         "Enable native Level Zero Aurex decode graph for single-row Qwen3.5 Hybrid text decode.", "",
         ConfigTier::Test, ""},
        {"AILA_Q35_LINEAR_DELTA", "Qwen3.5 Hybrid & Vision", "bool", "1",
         "Use GPU DeltaNet recurrent path for Qwen3.5 linear attention.", "",
         ConfigTier::Test, ""},
        {"AILA_Q35_PREFILL_CHUNK", "Qwen3.5 Hybrid & Vision", "int", "512",
         "Legacy prompt prefill chunk size alias (prefer AILA_PREFILL_CHUNK; 8192 for Qwen4Exp, 512 for Qwen3.5).", "",
         ConfigTier::Experimental, "AILA_PREFILL_CHUNK"},
        {"AILA_Q35_PREFILL_STEP", "Qwen3.5 Hybrid & Vision", "int", "64",
         "DeltaNet recurrent-state checkpoint interval.", "",
         ConfigTier::Experimental, ""},
        {"AILA_Q35_PREFILL_XMX", "Qwen3.5 Hybrid & Vision", "bool", "0",
         "Qwen3.5 prefill dense-NF4 XMX Joint Matrix GEMM (defaults to false unless explicitly set).", "",
         ConfigTier::Experimental, ""},
        {"AILA_Q35_DIRECT_TIED_LM_HEAD", "Qwen3.5 Hybrid & Vision", "bool", "0",
         "Force direct tied LM head without transposed copy.", "",
         ConfigTier::Test, ""},
        {"AILA_Q35_HOST_EMBED", "Qwen3.5 Hybrid & Vision", "bool", "",
         "Keep Qwen3.5 embed_tokens on host mmap instead of VRAM (empty=auto for >=9B/27B).", "",
         ConfigTier::Experimental, ""},
        {"AILA_Q35_LM_HEAD_Q8", "Qwen3.5 Hybrid & Vision", "bool", "",
         "Stream-quantize standalone BF16 LM head to block-64 INT8 (empty=auto for >=9B/27B).", "",
         ConfigTier::Experimental, ""},
        {"AILA_Q35_KV_OFFLOAD", "Qwen3.5 Hybrid & Vision", "bool", "",
         "Offload full-attention KV cache to pinned host RAM with 2-slot async prefetch (empty=auto by VRAM budget).", "",
         ConfigTier::Experimental, ""},
        {"AILA_Q35_VRAM_RESERVE_MB", "Qwen3.5 Hybrid & Vision", "int", "1400",
         "Legacy Qwen3.5 VRAM reserve alias (prefer AILA_VRAM_RESERVE_MB).", "",
         ConfigTier::Experimental, "AILA_VRAM_RESERVE_MB"},
        {"AILA_Q35_SKIP_VISION", "Qwen3.5 Hybrid & Vision", "bool", "0",
         "Legacy Qwen3.5 vision skip alias (prefer AILA_SKIP_VISION; saves ~234 MB VRAM).", "",
         ConfigTier::Experimental, "AILA_SKIP_VISION"},
        {"AILA_Q35_VISION_THREADS", "Qwen3.5 Hybrid & Vision", "int", "0",
         "Legacy vision CPU threads alias (prefer AILA_CPU_THREADS; 0=auto).", "",
         ConfigTier::Experimental, "AILA_CPU_THREADS"},
        {"AILA_Q35_VISION_MIN_TOKENS", "Qwen3.5 Hybrid & Vision", "int", "",
         "Override minimum vision tokens.", "",
         ConfigTier::Experimental, ""},
        {"AILA_Q35_VISION_MAX_TOKENS", "Qwen3.5 Hybrid & Vision", "int", "",
         "Override maximum vision tokens.", "",
         ConfigTier::Experimental, ""},
        {"AILA_Q35_VISION_MIN_PIXELS", "Qwen3.5 Hybrid & Vision", "int", "",
         "Override minimum vision pixels.", "",
         ConfigTier::Experimental, ""},
        {"AILA_Q35_VISION_MAX_PIXELS", "Qwen3.5 Hybrid & Vision", "int", "",
         "Override maximum vision pixels.", "",
         ConfigTier::Experimental, ""},

        // 6. Qwen3.8-Flash-Next
        {"AILA_Q4E_EXPERT_CACHE_MB", "Qwen3.8-Flash-Next", "int", "0",
         "GPU expert slot pool budget in MiB (0=auto).", "",
         ConfigTier::Standard, ""},
        {"AILA_Q4E_VRAM_RESERVE_MB", "Qwen3.8-Flash-Next", "int", "1050",
         "Legacy Qwen4Exp VRAM reserve alias (prefer AILA_VRAM_RESERVE_MB).",
         "Clamped by live DXGI budget minus 512 MiB driver safety margin; lowering below 800 MiB risks WDDM paging.",
         ConfigTier::Experimental, "AILA_VRAM_RESERVE_MB"},
        {"AILA_Q4E_MAX_GPU_SLOTS", "Qwen3.8-Flash-Next", "int", "3456",
         "Max resident expert slots in GPU VRAM (3072 with MTP).", "",
         ConfigTier::Experimental, ""},
        {"AILA_Q4E_LM_HEAD_Q8", "Qwen3.8-Flash-Next", "bool", "1",
         "Quantize [248320, 2560] LM head to block-64 INT8 at load.", "",
         ConfigTier::Experimental, ""},
        {"AILA_Q4E_STAGING_SLOTS", "Qwen3.8-Flash-Next", "int", "16",
         "Number of expert slots per GPU staging bank.", "",
         ConfigTier::Experimental, ""},
        {"AILA_Q4E_TWO_CHAT_CACHE", "Qwen3.8-Flash-Next", "bool", "0",
         "Keep two reusable Qwen4Exp sessions with --sessions 1. Only one request runs at a time.",
         "Requires session reuse. A second session can increase host and device memory use.",
         ConfigTier::Standard, ""},
        {"AILA_Q4E_RESIDENT_SESSIONS", "Qwen3.8-Flash-Next", "int", "",
         "Target GPU-resident Qwen4Exp sessions reserved from VRAM at load (empty=auto from --sessions; 1 under TWO_CHAT_CACHE).",
         "Values >1 reserve extra session VRAM from the GPU expert cache to avoid SessionOffload thrashing under concurrent --sessions N.",
         ConfigTier::Standard, ""},
        {"AILA_Q4E_KV_STREAM", "Qwen3.8-Flash-Next", "bool", "",
         "Enable QSA KV streaming (empty=auto at >=64K BF16 / >=128K INT8).", "",
         ConfigTier::Standard, ""},
        {"AILA_Q4E_KV_RESIDENT_TOKENS", "Qwen3.8-Flash-Next", "int", "",
         "Logical KV tokens kept in VRAM pool when KV streaming is enabled.", "",
         ConfigTier::Standard, ""},
        {"AILA_Q4E_KV_HOST_SEGMENT_TOKENS", "Qwen3.8-Flash-Next", "int", "16384",
         "Tokens per pinned host USM KV segment.", "",
         ConfigTier::Experimental, ""},
        {"AILA_Q4E_DXGI_BUDGET", "Qwen3.8-Flash-Next", "bool", "1",
         "Query DXGI LocalBudget - OtherProcessUsage at load.", "",
         ConfigTier::Experimental, ""},
        {"AILA_Q4E_AUTO_DECODE_TRIM", "Qwen3.8-Flash-Next", "bool", "1",
         "Trim phase_scratch to 64 rows post-prefill when DXGI headroom is low.", "",
         ConfigTier::Experimental, ""},
        {"AILA_Q4E_DECODE_TRIM_TRIGGER_MB", "Qwen3.8-Flash-Next", "int", "2048",
         "DXGI available VRAM trigger threshold (MiB) for auto decode trim.", "",
         ConfigTier::Experimental, ""},
        {"AILA_Q4E_CPU_OVERLAP", "Qwen3.8-Flash-Next", "bool", "1",
         "Enable CPU/GPU heterogeneous decode MoE execution.", "",
         ConfigTier::Experimental, ""},
        {"AILA_Q4E_CPU_THREADS", "Qwen3.8-Flash-Next", "int", "",
         "Legacy Qwen4Exp CPU thread alias (prefer AILA_CPU_THREADS; empty=clamp(cores/2, 1, 8)).", "",
         ConfigTier::Experimental, "AILA_CPU_THREADS"},
        {"AILA_Q4E_CPU_POOL_PIN", "Qwen3.8-Flash-Next", "bool", "1",
         "Legacy CPU pool pinning alias (prefer AILA_CPU_POOL_PIN).", "",
         ConfigTier::Experimental, "AILA_CPU_POOL_PIN"},
        {"AILA_Q4E_CPU_CORE_BASE", "Qwen3.8-Flash-Next", "int", "0",
         "Legacy CPU core partition base alias (prefer AILA_CPU_CORE_BASE).", "",
         ConfigTier::Experimental, "AILA_CPU_CORE_BASE"},
        {"AILA_Q4E_CPU_CORE_COUNT", "Qwen3.8-Flash-Next", "int", "0",
         "Legacy CPU core partition count alias (prefer AILA_CPU_CORE_COUNT).", "",
         ConfigTier::Experimental, "AILA_CPU_CORE_COUNT"},
        {"AILA_Q4E_CPU_POOL_SPIN_US", "Qwen3.8-Flash-Next", "int", "500",
         "Legacy CpuTilePool spin alias (prefer AILA_CPU_POOL_SPIN_US).", "",
         ConfigTier::Experimental, "AILA_CPU_POOL_SPIN_US"},
        {"AILA_Q4E_CPU_HANDOFF_SPIN_US", "Qwen3.8-Flash-Next", "int", "500",
         "Spin duration in microseconds for CpuWorker job handoff before CV wait.", "",
         ConfigTier::Experimental, ""},
        {"AILA_Q4E_PLE_HOST_RAM", "Qwen3.8-Flash-Next", "bool", "0",
         "Offload PLE N-gram lookup shards into host RAM (unmaps PLE safetensors, requires +4 GiB RAM headroom).", "",
         ConfigTier::Standard, ""},
        {"AILA_Q4E_DECODE_DEFER_CPU_JOIN", "Qwen3.8-Flash-Next", "bool", "1",
         "Defer CPU cold-expert join from layer L to layer L+1.", "",
         ConfigTier::Test, ""},
        {"AILA_Q4E_ADAPTIVE_SWAP_FREQ", "Qwen3.8-Flash-Next", "int", "8",
         "Decode token interval for online hot-expert cache swaps.", "",
         ConfigTier::Experimental, ""},
        {"AILA_Q4E_MAX_SWAPS", "Qwen3.8-Flash-Next", "int", "4",
         "Max expert swaps executed per swap interval.", "",
         ConfigTier::Experimental, ""},
        {"AILA_Q4E_SERVER_MTP", "Qwen3.8-Flash-Next", "bool", "0",
         "Enable speculative MTP draft/verify runtime on Qwen4Exp.", "",
         ConfigTier::Standard, ""},
        {"AILA_Q4E_MTP_WIDTH", "Qwen3.8-Flash-Next", "int", "2",
         "Maximum MTP speculative window width (2..4).", "",
         ConfigTier::Standard, ""},
        {"AILA_Q4E_MTP_PROMPT_LOOKUP", "Qwen3.8-Flash-Next", "bool", "0",
         "Extend MTP windows up to 4 tokens with text copied from an earlier occurrence in the same session.", "",
         ConfigTier::Experimental, ""},
        {"AILA_Q4E_MTP_MAX_CONTEXT", "Qwen3.8-Flash-Next", "int", "262144",
         "Max context length tracked by MTP before T1 fallback.", "",
         ConfigTier::Standard, ""},
        {"AILA_Q4E_SKIP_VISION", "Qwen3.8-Flash-Next", "bool", "0",
         "Legacy Qwen4Exp vision skip alias (prefer AILA_SKIP_VISION).", "",
         ConfigTier::Experimental, "AILA_SKIP_VISION"},
        {"AILA_DFLASH2_MODEL", "Qwen3.8-Flash-Next", "string", "",
         "Opt-in DFlash 2 speculative drafter directory (text-only greedy and lossless speculative sampling; supports Qwen4Exp, Qwen3.5, and MuseGlimmer).", "",
         ConfigTier::Standard, ""},
        {"AILA_DFLASH2_QUANT", "Qwen3.8-Flash-Next", "string", "nf4",
         "DFlash 2 drafter weight precision: nf4/q2 (default, saves ~360-725 MiB VRAM), bf16, q1, q3, mlx2/mlx3/mlx4/mlx4-all/mlx5/mlx6/mlx8.", "",
         ConfigTier::Standard, ""},
        {"AILA_DFLASH2_GPU_CODEBOOKS", "Qwen3.8-Flash-Next", "bool", "0",
         "Keep DFlash 2 selector codebooks (~242.5 MiB) in VRAM instead of host RAM.", "",
         ConfigTier::Standard, ""},
        {"AILA_Q4E_GDN_CHUNK_MODE", "Qwen3.8-Flash-Next", "int", "1",
         "GDN prefill mode: 0=recurrent, 1=fused FP32 chunk_scan.", "",
         ConfigTier::Experimental, ""},
        {"AILA_Q4E_HOST_EMBED", "Qwen3.8-Flash-Next", "bool", "1",
         "Gather input embeddings from host RAM instead of 1.3 GB VRAM.", "",
         ConfigTier::Experimental, ""},
        {"AILA_Q4E_EMBED_LARGE_PAGES", "Qwen3.8-Flash-Next", "bool", "0",
         "Legacy Qwen4Exp embed large-page alias (prefer AILA_HOST_ARENA_LARGE_PAGES).", "",
         ConfigTier::Experimental, "AILA_HOST_ARENA_LARGE_PAGES"},
        {"AILA_Q4E_L0_DECODE", "Qwen3.8-Flash-Next", "bool", "1",
         "Enable single-queue native Level Zero decode replay on Qwen4Exp (dense and sparse QSA, BF16/INT8 and direct/streamed KV, rows=1..4).", "",
         ConfigTier::Test, ""},
        {"AILA_Q4E_VISION_TEXT_REPLAY", "Qwen3.8-Flash-Next", "bool", "0",
         "Experimental Qwen4Exp L0, MTP and DFlash 2 text decode after images. Requires Aurex RoPE delta support.", "",
         ConfigTier::Experimental, ""},

        // 6b. MuseGlimmer-1.5 & MistralLarge5 (NemoChonk)
        {"AILA_MG_VRAM_RESERVE_MB", "MuseGlimmer / MistralLarge5", "int", "1400",
         "Legacy MuseGlimmer VRAM reserve alias (prefer AILA_VRAM_RESERVE_MB).", "",
         ConfigTier::Experimental, "AILA_VRAM_RESERVE_MB"},
        {"AILA_MG_GPU_LAYERS", "MuseGlimmer / MistralLarge5", "int", "-1",
         "Legacy MuseGlimmer GPU layers alias (prefer AILA_GPU_LAYERS; -1=auto).", "",
         ConfigTier::Experimental, "AILA_GPU_LAYERS"},
        {"AILA_MG_CPU_SPLIT_LAYERS", "MuseGlimmer / MistralLarge5", "int", "-1",
         "Number of Muse-Glimmer MLP layers split across GPU+CPU (-1 = auto from VRAM budget).", "",
         ConfigTier::Experimental, ""},
        {"AILA_MG_CPU_THREADS", "MuseGlimmer / MistralLarge5", "int", "16",
         "Legacy MuseGlimmer CPU thread alias (prefer AILA_CPU_THREADS; clamped to physical cores).", "",
         ConfigTier::Experimental, "AILA_CPU_THREADS"},
        {"AILA_MG_PREFILL_CHUNK", "MuseGlimmer / MistralLarge5", "int", "512",
         "Legacy MuseGlimmer prefill chunk alias (prefer AILA_PREFILL_CHUNK).", "",
         ConfigTier::Experimental, "AILA_PREFILL_CHUNK"},
        {"AILA_MG_L0_GRAPH", "MuseGlimmer / MistralLarge5", "bool", "1",
         "Enable Level Zero segmented decode graph on MuseGlimmer.", "",
         ConfigTier::Test, ""},
        {"AILA_MG_LARGE_PAGES", "MuseGlimmer / MistralLarge5", "bool", "1",
         "Legacy MuseGlimmer large-pages alias (prefer AILA_HOST_ARENA_LARGE_PAGES).", "",
         ConfigTier::Experimental, "AILA_HOST_ARENA_LARGE_PAGES"},
        {"AILA_MG_DFLASH2_DYN_VLEN", "MuseGlimmer / MistralLarge5", "bool", "1",
         "Enable dynamic verify length tuning for MuseGlimmer DFlash2.", "",
         ConfigTier::Experimental, ""},
        {"AILA_MUSE_W4A8_PREFILL", "MuseGlimmer / MistralLarge5", "bool", "1",
         "Enable Aurex native W4A8 (s8 x s4) ESIMD XMX prefill and batched verify/draft GEMM for MuseGlimmer INT4Sym.", "",
         ConfigTier::Test, ""},
        {"AILA_MUSE_W4A8_SWIGLU_MIN_M", "MuseGlimmer / MistralLarge5", "int", "33",
         "Minimum row count M to route fused Gate+Up+SwiGLU through Aurex W4A8 (default 33 with 128x128 tile; 81 = legacy W4A16 VerifyBatch).", "",
         ConfigTier::Test, ""},
        {"AILA_MUSE_W4A8_DOWN_MIN_M", "MuseGlimmer / DFlash-2", "int", "17",
         "Minimum row count M to route wide-K down_proj (in_features>=16384) through Aurex W4A8 (default 17 with 64x128 Split-K=4; 65 = legacy W4A16).", "",
         ConfigTier::Test, ""},
        {"AILA_GPU_WATCHDOG_S", "Core & Diagnostics", "int", "0",
         "Idle-safe GPU scheduler watchdog timeout in seconds (0=off). Exits with code 70 if active GPU work hangs.", "",
         ConfigTier::Standard, ""},
        {"AILA_DFLASH2_FUSED_QKV", "MuseGlimmer / MistralLarge5", "bool", "1",
         "Fuse DFlash2 INT4Sym Q/K/V weights into one matrix for ForwardBlockBatch.", "",
         ConfigTier::Experimental, ""},
        {"AILA_MUSE_DFLASH2_BATCH", "MuseGlimmer / MistralLarge5", "bool", "1",
         "Enable batched DFlash2 draft forward path (ForwardBlockBatch) for INT4Sym drafters.", "",
         ConfigTier::Experimental, ""},
        {"AILA_DF2_FUSE_CONV_RES", "MuseGlimmer / MistralLarge5", "bool", "1",
         "Fuse residual add into DFlash2 grouped convolution kernel in ForwardBlockBatch.", "",
         ConfigTier::Experimental, ""},
        {"AILA_DF2_FUSE_CONV_NORM", "MuseGlimmer / MistralLarge5", "bool", "1",
         "Fuse residual add and RMSNorm into DFlash2 side=1 grouped convolution kernel in ForwardBlockBatch.", "",
         ConfigTier::Experimental, ""},
        {"AILA_DF2_PAR_TREE", "MuseGlimmer / MistralLarge5", "bool", "1",
         "Run CPU DFlash2 draft tree selection in parallel across batch slots using a persistent worker pool.", "",
         ConfigTier::Experimental, ""},
        {"AILA_DF2_BATCH_TIGHT_B", "MuseGlimmer / MistralLarge5", "bool", "1",
         "Shrink DFlash2 ForwardBlockBatch block width to round_up_even(max_prop+1) when trimming tail proposals.", "",
         ConfigTier::Experimental, ""},
        {"AILA_DF2_TRIM_TAIL_PROP", "MuseGlimmer / MistralLarge5", "bool", "1",
         "Trim DFlash2 draft LM-head, Top-K, and selector rows to max_chunk-1 in batch drafting.", "",
         ConfigTier::Experimental, ""},
        {"AILA_MUSE_SUFFIX_DRAFTER", "MuseGlimmer", "bool", "1",
         "Use O(1) dual-hash SuffixDrafter with cursor lock-on and prompt rename learning for greedy prompt lookup.", "",
         ConfigTier::Experimental, ""},
        {"AILA_DF2_PACK_KERNEL", "MuseGlimmer / MistralLarge5", "bool", "1",
         "Use fused GPU pack kernel for DFlash2 batch Q/K/V buffer assembly.", "",
         ConfigTier::Experimental, ""},
        {"AILA_DF2_LPROF", "MuseGlimmer / MistralLarge5", "bool", "0",
         "Log per-stage timing breakdown inside DFlash2DraftModel::ForwardBlockBatch.", "",
         ConfigTier::Test, ""},
        {"AILA_DFLASH2_L0_BF16_GEMM", "MuseGlimmer / MistralLarge5", "bool", "1",
         "Use BF16 GEMM path inside DFlash2 Level Zero draft command lists when available.", "",
         ConfigTier::Experimental, ""},
        {"AILA_L0_PROPS", "MuseGlimmer / MistralLarge5", "bool", "0",
         "Print Level Zero device properties on MuseGlimmer L0 ops initialization.", "",
         ConfigTier::Test, ""},
        {"AILA_MUSE_ATTN_GQA_SPLIT", "MuseGlimmer / MistralLarge5", "bool", "1",
         "Enable Split-K GQA decode attention inside MuseGlimmer L0 decode graph.", "",
         ConfigTier::Experimental, ""},
        {"AILA_MUSE_BATCH_GRAPH", "MuseGlimmer / MistralLarge5", "bool", "1",
         "Enable Level Zero batched decode command-list graph on MuseGlimmerBnb4Backend.", "",
         ConfigTier::Experimental, ""},
        {"AILA_MUSE_BF16_ABSMAX", "MuseGlimmer / MistralLarge5", "bool", "1",
         "Store INT4Sym/NF4 LM head group scales as BF16 in MuseGlimmerBnb4Backend.", "",
         ConfigTier::Experimental, ""},
        {"AILA_MUSE_DECODE_GRAPH", "MuseGlimmer / MistralLarge5", "bool", "1",
         "Enable Level Zero single-token decode graph on MuseGlimmerBnb4Backend.", "",
         ConfigTier::Experimental, ""},
        {"AILA_MUSE_DIRECT_RING_SDPA", "MuseGlimmer / MistralLarge5", "bool", "1",
         "Read sliding-window ring KV directly in MuseGlimmer SDPA kernels.", "",
         ConfigTier::Experimental, ""},
        {"AILA_MUSE_FAST_PREFILL_ATTN", "MuseGlimmer / MistralLarge5", "bool", "1",
         "Use fused GQA16 prefill attention kernel on MuseGlimmerBnb4Backend.", "",
         ConfigTier::Experimental, ""},
        {"AILA_MUSE_FAST_VERIFY_ATTN", "MuseGlimmer / MistralLarge5", "bool", "1",
         "Use fused GQA16 verify attention kernel on MuseGlimmerBnb4Backend.", "",
         ConfigTier::Experimental, ""},
        {"AILA_MUSE_FUSED_NORM", "MuseGlimmer / MistralLarge5", "bool", "1",
         "Fuse post-norm and residual add in MuseGlimmerBnb4Backend verify batch.", "",
         ConfigTier::Experimental, ""},
        {"AILA_MUSE_FUSE_NORM_QUANT", "MuseGlimmer", "bool", "1",
         "Fuse per-row symmetric INT8 activation quantization into post_norm_residual_and_rmsnorm for W4A8 VerifyBatch and prefill.", "",
         ConfigTier::Experimental, ""},
        {"AILA_MUSE_FUSED_PREFILL_NORM", "MuseGlimmer / MistralLarge5", "bool", "1",
         "Fuse post-norm and residual add in MuseGlimmerBnb4Backend prefill.", "",
         ConfigTier::Experimental, ""},
        {"AILA_MUSE_FUSED_PREFILL_PREP", "MuseGlimmer / MistralLarge5", "bool", "1",
         "Fuse QK-norm, RoPE, and KV write during MuseGlimmerBnb4Backend prefill.", "",
         ConfigTier::Experimental, ""},
        {"AILA_MUSE_HOST_EMBED", "MuseGlimmer / MistralLarge5", "bool", "auto",
         "Keep MuseGlimmer embedding table in host RAM for large models.", "",
         ConfigTier::Experimental, ""},
        {"AILA_MUSE_L0_HEAD_ARGMAX", "MuseGlimmer / MistralLarge5", "bool", "1",
         "Fuse greedy argmax-margin epilogue inside MuseGlimmer L0 decode head.", "",
         ConfigTier::Experimental, ""},
        {"AILA_MUSE_LM_HEAD_INT4SYM", "MuseGlimmer / MistralLarge5", "bool", "1",
         "Quantize MuseGlimmer untied LM head to INT4Sym (gs=64) in VRAM.", "",
         ConfigTier::Experimental, ""},
        {"AILA_MUSE_LM_HEAD_NF4", "MuseGlimmer / MistralLarge5", "bool", "0",
         "Fallback opt-in NF4 LM head when AILA_MUSE_LM_HEAD_INT4SYM=0.", "",
         ConfigTier::Experimental, ""},
        {"AILA_MUSE_LM_HEAD_Q8", "MuseGlimmer / MistralLarge5", "bool", "auto",
         "Use W8A16 Q8 LM head when INT4Sym/NF4 LM head is disabled.", "",
         ConfigTier::Experimental, ""},
        {"AILA_MUSE_PARALLEL_LOAD", "MuseGlimmer / MistralLarge5", "bool", "1",
         "Load MuseGlimmer PP follower stages concurrently across GPUs.", "",
         ConfigTier::Experimental, ""},
        {"AILA_MUSE_PP_EVEN_CHUNK", "MuseGlimmer / MistralLarge5", "bool", "1",
         "Balance MuseGlimmer PP prefill micro-chunks evenly across stages.", "",
         ConfigTier::Experimental, ""},
        {"AILA_MUSE_PP_L0_RELAY", "MuseGlimmer / MistralLarge5", "bool", "1",
         "Use L0-backed relay path for MuseGlimmer PP stage activation transfer.", "",
         ConfigTier::Experimental, ""},
        {"AILA_MUSE_PP_PINGPONG", "MuseGlimmer / MistralLarge5", "bool", "1",
         "Enable 2-stage decode/verify ping-pong on MuseGlimmer PP=2.", "",
         ConfigTier::Experimental, ""},
        {"AILA_MUSE_PP_TAIL_CHUNK", "MuseGlimmer / MistralLarge5", "bool", "0",
         "Opt-in short tail micro-chunk for MuseGlimmer PP prefill.", "",
         ConfigTier::Experimental, ""},
        {"AILA_MUSE_PREFILL_CHUNK", "MuseGlimmer / MistralLarge5", "int", "-1",
         "Override MuseGlimmerBnb4Backend prefill chunk size (-1=auto).", "",
         ConfigTier::Experimental, ""},
        {"AILA_MUSE_PREFIX_CACHE", "MuseGlimmer / MistralLarge5", "bool", "0",
         "Enable opt-in host-RAM 64-token radix prefix cache for MuseGlimmer.", "",
         ConfigTier::Experimental, ""},
        {"AILA_MUSE_PREFIX_CACHE_MB", "MuseGlimmer / MistralLarge5", "int", "4096",
         "Host-RAM budget in MiB for MuseGlimmer radix prefix cache.", "",
         ConfigTier::Experimental, ""},
        {"AILA_MUSE_PROFILE_PP_RELAY", "MuseGlimmer / MistralLarge5", "bool", "0",
         "Log MuseGlimmer PP=2 relay timing diagnostics for decode.", "",
         ConfigTier::Test, ""},
        {"AILA_MUSE_PROFILE_VERIFY", "MuseGlimmer / MistralLarge5", "bool", "0",
         "Log per-stage timing breakdown inside MuseGlimmer verify path.", "",
         ConfigTier::Test, ""},
        {"AILA_MUSE_RING_MULT", "MuseGlimmer / MistralLarge5", "int", "2",
         "Sliding-window KV ring multiplier (window * mult; clamped to 2..16).", "",
         ConfigTier::Experimental, ""},
        {"AILA_MUSE_SPLITK_EPILOGUE", "MuseGlimmer / MistralLarge5", "bool", "1",
         "Fuse Split-K epilogue in MuseGlimmer L0 verify graph.", "",
         ConfigTier::Experimental, ""},
        {"AILA_MUSE_VB_BATCH_ATTN", "MuseGlimmer / MistralLarge5", "bool", "1",
         "Use batched attention kernel in MuseGlimmer verify batch.", "",
         ConfigTier::Experimental, ""},
        {"AILA_MUSE_VB_FUSED_SWIGLU", "MuseGlimmer / MistralLarge5", "bool", "1",
         "Use fused SwiGLU down-proj in MuseGlimmer verify batch.", "",
         ConfigTier::Experimental, ""},
        {"AILA_MUSE_VB_LAYER_PROF", "MuseGlimmer / MistralLarge5", "bool", "0",
         "Log per-layer timing breakdown in MuseGlimmer verify batch.", "",
         ConfigTier::Test, ""},
        {"AILA_MUSE_VB_MAX_CHUNK", "MuseGlimmer / MistralLarge5", "int", "12",
         "Maximum per-slot draft chunk width (2..16) inside MuseGlimmer VerifyBatch / PairPP (default 12 = M=48 at c=4).", "",
         ConfigTier::Experimental, ""},
        {"AILA_MUSE_VB_PAIR_PINGPONG", "MuseGlimmer / MistralLarge5", "bool", "1",
         "Enable overlapped 3+3/4+4 Pair Ping-Pong verify batching for c>=6 MuseGlimmer sessions.", "",
         ConfigTier::Experimental, ""},
        {"AILA_MUSE_VB_PAIR_MIN_GROUP", "MuseGlimmer / MistralLarge5", "int", "3",
         "Minimum group size (2..4) for Pair Ping-Pong verify batching (3 keeps c=4 on single VerifyBatch).", "",
         ConfigTier::Experimental, ""},
        {"AILA_MUSE_VERIFY_BATCH_MIN_C", "MuseGlimmer / MistralLarge5", "int", "4",
         "Minimum concurrent sessions (2..4) required to enter MuseGlimmer verify batching (default 4).", "",
         ConfigTier::Experimental, ""},
        {"AILA_MUSE_PRESIZE_ROWS", "MuseGlimmer / MistralLarge5", "int", "768",
         "Pre-size MuseGlimmer runtime/prefill workspace buffers at load() to avoid mid-serving resizes/recompiles.", "",
         ConfigTier::Experimental, ""},
        {"AILA_PREFILL_SHORT_PRIORITY", "Scheduler", "bool", "1",
         "Prioritize short prompts (<=4096t) ahead of long prefills (>=8192t) with anti-starvation cap.", "",
         ConfigTier::Experimental, ""},
        {"AILA_PREFILL_PREEMPT_SLICE", "Scheduler", "int", "2304",
         "Prefill slice cap (tokens) applied only when waiting/runnable short work is queued.", "",
         ConfigTier::Experimental, ""},
        {"AILA_PREFILL_SLICE_MAX", "Scheduler", "int", "0",
         "Optional global prefill slice cap (tokens, >=256; 0 disables global slicing).", "",
         ConfigTier::Experimental, ""},
        {"AILA_PREFILL_INTRA_YIELD", "MuseGlimmer / MistralLarge5", "bool", "1",
         "Enable cooperative 768-row intra-prefill yielding on PP head stage when short work arrives.", "",
         ConfigTier::Experimental, ""},
        {"AILA_DFLASH2_ASYNC_PREQUANT", "DFlash-2", "bool", "1",
         "Pre-quantize DFlash-2 CPU weights via PrewarmQuantCpu during MuseGlimmer load.", "",
         ConfigTier::Experimental, ""},
        {"AILA_STATE_CACHE_DIAG", "State Cache & VRAM Yield", "bool", "0",
         "Emit verbose diagnostics for L2/L3 state cache lookups, checkpoint pruning, and spills.", "",
         ConfigTier::Test, ""},
        {"AILA_STATE_FILE_TRANSFER", "State Cache & VRAM Yield", "bool", "1",
         "Prefer direct worker-to-file streaming transfer for L3 disk state cache entries.", "",
         ConfigTier::Experimental, ""},
        {"AILA_VRAM_YIELD_PREFLIGHT_MARGIN_MB", "State Cache & VRAM Yield", "int", "512",
         "Extra free VRAM safety margin in MiB required before auto/explicit VRAM yield resume.", "",
         ConfigTier::Experimental, ""},
        {"AILA_DFLASH2_PREQUANT_THREADS", "DFlash-2", "int", "8",
         "CPU thread count (1..32) for DFlash-2 pre-quantization.", "",
         ConfigTier::Experimental, ""},
        {"AILA_DFLASH2_DISK_CACHE", "DFlash-2", "bool", "1",
         "Cache pre-quantized DFlash-2 tensors (AIDF2PQ1, FNV-1a keyed) under %LOCALAPPDATA%\\Aila\\df2_cache\\.", "",
         ConfigTier::Standard, ""},
        {"AILA_MUSE_VERIFY_BATCH", "MuseGlimmer / MistralLarge5", "bool", "1",
         "Enable batched DFlash2 verify execution in MuseGlimmerBnb4Backend.", "",
         ConfigTier::Experimental, ""},
        {"AILA_MUSE_VERIFY_GRAPH", "MuseGlimmer / MistralLarge5", "bool", "1",
         "Enable Level Zero M=2..16 verify command-list graph on MuseGlimmerBnb4Backend.", "",
         ConfigTier::Experimental, ""},
        {"AILA_MUSE_VERIFY_L0_PROF", "MuseGlimmer / MistralLarge5", "bool", "0",
         "Log per-layer L0 timestamp breakdown in MuseGlimmer verify graph.", "",
         ConfigTier::Test, ""},
        {"AILA_MUSE_WIRE_I8", "MuseGlimmer / MistralLarge5", "bool", "0",
         "Opt-in symmetric INT8 activation relay for MuseGlimmer PP prefill.", "",
         ConfigTier::Experimental, ""},
        {"AILA_PP_COPY_ENGINE", "MuseGlimmer / MistralLarge5", "bool", "0",
         "Use ordinal-1 L0 Copy Engine for InterGpuTransport pinned-host transfers (default 0).", "",
         ConfigTier::Experimental, ""},
        {"AILA_PP_TEST_FAIL_CHUNK", "MuseGlimmer / MistralLarge5", "int", "-1",
         "Fault-injection hook: fail MuseGlimmer PP prefill at this micro-chunk index (-1=off).", "",
         ConfigTier::Test, ""},
        {"AILA_MUSE_GLOBAL_KV_INT8", "MuseGlimmer / MistralLarge5", "bool", "1",
         "Enable symmetric INT8 KV cache on MuseGlimmer 13 global layers (paired with Stage 6 DPAS).", "",
         ConfigTier::Experimental, ""},
        {"AILA_MUSE_GLOBAL_KV_INT8_DPAS", "MuseGlimmer / MistralLarge5", "bool", "1",
         "Enable Stage 6 INT8-XMX prefill DPAS kernels (required for Stage 4b INT8 KV).", "",
         ConfigTier::Experimental, ""},
        {"AILA_MUSE_GLOBAL_KV_HOST", "MuseGlimmer / MistralLarge5", "bool", "0",
         "Place MuseGlimmer INT8 global KV cache in pinned host RAM.", "",
         ConfigTier::Experimental, ""},
        {"AILA_MUSE_GI8_DECODE_DP4A", "MuseGlimmer / MistralLarge5", "bool", "1",
         "Use dp4a INT8 dot-product kernel for MuseGlimmer global KV decode attention.", "",
         ConfigTier::Experimental, ""},
        {"AILA_MUSE_I8_DPAS_1BAR", "MuseGlimmer / MistralLarge5", "int", "2",
         "Barrier mode for MuseGlimmer INT8-XMX prefill DPAS kernel.", "",
         ConfigTier::Test, ""},
        {"AILA_MUSE_I8_DPAS_G16", "MuseGlimmer / MistralLarge5", "bool", "1",
         "Use G16 tiling in MuseGlimmer INT8-XMX prefill DPAS kernel.", "",
         ConfigTier::Test, ""},
        {"AILA_MUSE_I8_DPAS_8ROW", "MuseGlimmer / MistralLarge5", "bool", "1",
         "Use 8-row Q tiling in MuseGlimmer INT8-XMX prefill DPAS kernel.", "",
         ConfigTier::Test, ""},
        {"AILA_MUSE_I8_DPAS_STREAM", "MuseGlimmer / MistralLarge5", "int", "2",
         "Streaming cache hint mode for MuseGlimmer INT8-XMX prefill DPAS.", "",
         ConfigTier::Test, ""},
        {"AILA_MUSE_RING_PREFILL_INT8", "MuseGlimmer / MistralLarge5", "bool", "0",
         "Closed NO-GO: disabled by default; INT8 sliding-window ring KV prefill.", "",
         ConfigTier::Test, ""},
        {"AILA_MUSE_KVQSA_MODEL", "MuseGlimmer / MistralLarge5", "string", "",
         "Opt-in path to KVQSA-13Global sparse attention adapter weights.", "",
         ConfigTier::Experimental, ""},
        {"AILA_MUSE_KVQSA_TOPK", "MuseGlimmer / MistralLarge5", "int", "512",
         "Top-K pages retained per query in KVQSA-13Global sparse attention.", "",
         ConfigTier::Experimental, ""},
        {"AILA_MUSE_KVQSA_MIN_POS", "MuseGlimmer / MistralLarge5", "int", "4096",
         "Minimum context position before KVQSA-13Global sparse decode activates.", "",
         ConfigTier::Experimental, ""},
        {"AILA_MUSE_KVQSA_PREFILL", "MuseGlimmer / MistralLarge5", "bool", "0",
         "Enable opt-in KVQSA-13Global sparse attention during long prefill.", "",
         ConfigTier::Experimental, ""},
        {"AILA_MUSE_KVQSA_PREFILL_MIN_POS", "MuseGlimmer / MistralLarge5", "int", "16384",
         "Minimum context position before KVQSA-13Global sparse prefill activates.", "",
         ConfigTier::Experimental, ""},
        {"AILA_MUSE_KVQSA_SINK_PAGES", "MuseGlimmer / MistralLarge5", "int", "2",
         "Initial sink pages always retained by KVQSA-13Global.", "",
         ConfigTier::Experimental, ""},
        {"AILA_MUSE_KVQSA_RECENT_PAGES", "MuseGlimmer / MistralLarge5", "int", "4",
         "Trailing recent pages always retained by KVQSA-13Global.", "",
         ConfigTier::Experimental, ""},
        {"AILA_MUSE_KVQSA_PREFILL_SUBROWS", "MuseGlimmer / MistralLarge5", "int", "768",
         "Rows processed per sub-tile in KVQSA-13Global sparse prefill (default 768).", "",
         ConfigTier::Experimental, ""},
        {"AILA_MUSE_KVQSA_FAST_COMPACT", "MuseGlimmer / MistralLarge5", "bool", "1",
         "Use 32-WG deterministic 2-phase KVQSA-13Global compaction kernel (2.36x faster).", "",
         ConfigTier::Experimental, ""},
        {"AILA_MUSE_KVQSA_PROF", "MuseGlimmer / MistralLarge5", "bool", "0",
         "Enable opt-in L0 timestamp profiling inside KVQSA-13Global kernels.", "",
         ConfigTier::Test, ""},
        {"AILA_MUSE_VERIFY_SLIDING_XMX", "MuseGlimmer / MistralLarge5", "bool", "1",
         "Use XMX dpas stage-1 kernel for MuseGlimmer sliding verify attention (M>=4).", "",
         ConfigTier::Experimental, ""},
        {"AILA_MUSE_XMX_PREFILL_ATTN", "MuseGlimmer / MistralLarge5", "bool", "1",
         "Enable XMX dpas GQA16 BF16 prefill attention kernel on MuseGlimmer.", "",
         ConfigTier::Experimental, ""},
        {"AILA_MUSE_XMX_PREFILL_32KEY", "MuseGlimmer / MistralLarge5", "bool", "1",
         "Use 32-key tile variant in MuseGlimmer XMX prefill attention.", "",
         ConfigTier::Test, ""},
        {"AILA_MUSE_XMX_PREFILL_4ROW", "MuseGlimmer / MistralLarge5", "bool", "1",
         "Use 4-row Q variant in MuseGlimmer XMX prefill attention.", "",
         ConfigTier::Test, ""},
        {"AILA_MUSE_XMX_SINGLE_P", "MuseGlimmer / MistralLarge5", "bool", "1",
         "Use single-pass softmax scaling in MuseGlimmer XMX prefill attention.", "",
         ConfigTier::Test, ""},
        {"AILA_MUSE_VISION", "MuseGlimmer / MistralLarge5", "bool", "0",
         "Enable opt-in 50-layer BF16 ViT-G vision encoder for MuseGlimmer image inputs.", "",
         ConfigTier::Experimental, ""},
        {"AILA_MUSE_VISION_DYNAMIC", "MuseGlimmer", "bool", "0",
         "Stream MuseGlimmer ViT-G layer weights from host RAM through 2 ping-pong GPU slots (saves ~3.4 GiB VRAM on Stage 0).", "",
         ConfigTier::Experimental, ""},
        {"AILA_DEFAULT_REASONING_EFFORT", "Chat", "string", "",
         "Override template default reasoning effort level when supported by the loaded chat template.", "",
         ConfigTier::Experimental, ""},
        {"AILA_PIN_CURRENT_DATE", "Chat", "string", "auto",
         "Pin strftime_now('%Y-%m-%d') per conversation prefix (auto, off, or YYYY-MM-DD) to keep KV prefix caches valid across midnight.", "",
         ConfigTier::Experimental, ""},
        {"AILA_ML5_VRAM_RESERVE_MB", "MuseGlimmer / MistralLarge5", "int", "950",
         "Legacy MistralLarge5 VRAM reserve alias (prefer AILA_VRAM_RESERVE_MB).", "",
         ConfigTier::Experimental, "AILA_VRAM_RESERVE_MB"},
        {"AILA_ML5_PREFILL_CHUNK", "MuseGlimmer / MistralLarge5", "int", "1024",
         "Legacy MistralLarge5 prefill chunk alias (prefer AILA_PREFILL_CHUNK).", "",
         ConfigTier::Experimental, "AILA_PREFILL_CHUNK"},
        {"AILA_ML5_CPU_THREADS", "MuseGlimmer / MistralLarge5", "int", "0",
         "Legacy MistralLarge5 CPU thread alias (prefer AILA_CPU_THREADS; 0=auto).", "",
         ConfigTier::Experimental, "AILA_CPU_THREADS"},
        {"AILA_ML5_L0_DECODE", "MuseGlimmer / MistralLarge5", "bool", "1",
         "Enable Level Zero decode graph on MistralLarge5/NemoChonk.", "",
         ConfigTier::Test, ""},
        {"AILA_ML5_HOST_ARENA_LARGE_PAGES", "MuseGlimmer / MistralLarge5", "bool", "1",
         "Legacy MistralLarge5 large-pages alias (prefer AILA_HOST_ARENA_LARGE_PAGES).", "",
         ConfigTier::Experimental, "AILA_HOST_ARENA_LARGE_PAGES"},
        {"AILA_ML5_MAX_SWAPS", "MuseGlimmer / MistralLarge5", "int", "4",
         "Maximum adaptive expert cache swaps per adaptive swap interval for MistralLarge5 (0 disables adaptive swapping).", "",
         ConfigTier::Experimental, ""},
        {"AILA_ML5_CPU_OVERLAP", "MuseGlimmer / MistralLarge5", "bool", "1",
         "Overlap CPU cold experts with GPU hot experts on MistralLarge5.", "",
         ConfigTier::Experimental, ""},
        {"AILA_MISTRAL_REASONING_EFFORT", "MuseGlimmer / MistralLarge5", "string", "low",
         "Default Tekken v15 reasoning_effort for MistralLarge5/NemoChonk (low / high / max / none).", "",
         ConfigTier::Standard, ""},

        // 6c. Dory 2.0 4B
        {"AILA_DORY2_LOOPS", "Dory2 4B", "int", "auto",
         "Recurrent loop count override for Dory2 4B (auto/0 uses config n_recurrent_loops; 1..loop_conditioning_max_loops overrides).", "",
         ConfigTier::Experimental, ""},
        {"AILA_DORY2_KV_CACHE", "Dory2 4B", "string", "auto",
         "Recurrent attention KV cache mode for Dory2 4B: auto uses config recurrent_kv_cache_mode; per_loop or last_loop overrides.", "",
         ConfigTier::Experimental, ""},
        {"AILA_DORY2_PREFILL_CHUNK", "Dory2 4B", "int", "128",
         "Prefill chunk size in tokens for Dory2 4B.", "",
         ConfigTier::Experimental, ""},
        {"AILA_DORY2_L0_GRAPH", "Dory2 4B", "bool", "1",
         "Enable (1) or disable (0) the native Level Zero decode graph for Dory2 4B MLX affine.", "",
         ConfigTier::Experimental, ""},
        {"AILA_DORY2_DISABLE_FUSE", "Dory2 4B", "bool", "0",
         "Disable horizontal projection fusion in Dory2 4B for A/B debugging.", "",
         ConfigTier::Test, ""},
        {"AILA_DORY2_CHECK_FUSE", "Dory2 4B", "bool", "0",
         "Enable numerical cross-check between fused and unfused Dory2 4B projections.", "",
         ConfigTier::Test, ""},

        // 7. ASR / TTS / YOLO / DiffusionGemma
        {"AILA_BF16_GEMV", "ASR / TTS / YOLO / DiffusionGemma", "int", "1",
         "Native BF16 GEMV kernel for BF16 linear decode & TTS (0=fallback).", "",
         ConfigTier::Test, ""},
        {"AILA_YOLO_DUMP_DIR", "ASR / TTS / YOLO / DiffusionGemma", "path", "",
         "Directory to dump YOLO debug visualizations and predictions.", "",
         ConfigTier::Test, ""},
        {"AILA_NO_MROPE", "ASR / TTS / YOLO / DiffusionGemma", "bool", "0",
         "Disable multimodal rotary position IDs in ASR/Align media workers (debug/compatibility).", "",
         ConfigTier::Test, ""},
        {"AILA_DIFFUSION_STEPS", "ASR / TTS / YOLO / DiffusionGemma", "int", "25",
         "Override DiffusionGemma max denoising steps per 256-token canvas.", "",
         ConfigTier::Standard, ""},
        {"AILA_DG_RELEASE_VISION", "ASR / TTS / YOLO / DiffusionGemma", "bool", "0",
         "Legacy DiffusionGemma vision release alias (prefer AILA_SKIP_VISION).", "",
         ConfigTier::Experimental, "AILA_SKIP_VISION"},
        {"AILA_DG_MOE_BATCHED", "ASR / TTS / YOLO / DiffusionGemma", "int", "1",
         "DiffusionGemma batched MoE transfer path.", "",
         ConfigTier::Test, ""},
        {"AILA_DG_MOE_GPU", "ASR / TTS / YOLO / DiffusionGemma", "bool", "0",
         "GPU-resident MoE output accumulation for DiffusionGemma.", "",
         ConfigTier::Experimental, ""},

        // 8. Device & Runtime Passthrough
        {"ONEAPI_DEVICE_SELECTOR", "Device & Runtime Passthrough", "string", "",
         "Select SYCL backend/device (e.g. level_zero:0).", "",
         ConfigTier::Standard, ""},
        {"ZE_AFFINITY_MASK", "Device & Runtime Passthrough", "string", "",
         "Level Zero GPU affinity mask (e.g. 0 or 0.0).", "",
         ConfigTier::Standard, ""},
        {"ZE_FLAT_DEVICE_HIERARCHY", "Device & Runtime Passthrough", "string", "",
         "Level Zero device hierarchy mode (COMPOSITE or FLAT).", "",
         ConfigTier::Experimental, ""},
        {"AILA_WORKER_ENV_PASSTHROUGH", "Device & Runtime Passthrough", "string", "",
         "Semicolon-separated scrubbed runtime var names to forward to Worker.",
         "CLI/OS-only; cannot be persisted via restart_required.env.",
         ConfigTier::Test, ""},
        {"AILA_KEEP_SYCL_CACHE_PERSISTENT", "Device & Runtime Passthrough", "bool", "0",
         "Keep inherited SYCL_CACHE_PERSISTENT instead of forcing 0.",
         "DANGEROUS: SYCL_CACHE_PERSISTENT=1 crashes the bundled DPC++ runtime (issue #4).",
         ConfigTier::Test, ""},
        {"UR_L0_BATCH_SIZE", "Device & Runtime Passthrough", "int", "64",
         "Unified Runtime Level Zero batch size.",
         "Scrubbed runtime variable; pass via CLI --env or OS environment.",
         ConfigTier::Experimental, ""},
        {"UR_L0_USE_COPY_ENGINE", "Device & Runtime Passthrough", "bool", "1",
         "Enable Level Zero dedicated copy engine.",
         "Scrubbed runtime variable; pass via CLI --env or OS environment.",
         ConfigTier::Experimental, ""},
        {"UR_L0_USE_IMMEDIATE_COMMANDLISTS", "Device & Runtime Passthrough", "bool", "0",
         "Enable Level Zero immediate command lists.",
         "Scrubbed runtime variable; pass via CLI --env or OS environment.",
         ConfigTier::Experimental, ""},
        {"SYCL_CACHE_PERSISTENT", "Device & Runtime Passthrough", "bool", "0",
         "DPC++ persistent kernel cache.",
         "DANGEROUS: Setting 1 crashes bundled oneAPI runtime unless runtime bug is fixed (issue #4).",
         ConfigTier::Test, ""},

        // 9. Profiling & Debug
        {"AILA_SERVER_TOOL_DIAGNOSTICS", "Profiling & Debug", "bool", "0",
         "Log invalid tool-call blocks at WARN in AilaServer.", "",
         ConfigTier::Test, ""},
        {"AILA_SERVER_PREFIX_DIAG", "Profiling & Debug", "bool", "0",
         "Log prefix-cache take/keep/truncate diagnostics at WARN.", "",
         ConfigTier::Test, ""},
        {"AILA_PROFILE_Q4E_DECODE", "Profiling & Debug", "bool", "0",
         "Per-forward Qwen4Exp decode timing and cache/DMA summary.", "",
         ConfigTier::Test, ""},
        {"AILA_PROFILE_Q35_PREFILL", "Profiling & Debug", "bool", "0",
         "Profile Qwen3.5 prefill operations.", "",
         ConfigTier::Test, ""},
        {"AILA_PROFILE_Q35_DECODE", "Profiling & Debug", "bool", "0",
         "Profile Qwen3.5 decode steps.", "",
         ConfigTier::Test, ""},
        {"AILA_PROFILE_Q3_PREFILL", "Profiling & Debug", "bool", "0",
         "Profile Qwen3 / Qwen3-ASR prefill operations.", "",
         ConfigTier::Test, ""},
        {"AILA_PROFILE_Q3_DECODE", "Profiling & Debug", "bool", "0",
         "Profile Qwen3 / Qwen3-ASR decode operations.", "",
         ConfigTier::Test, ""},
        {"AILA_TTS_PROFILE", "Profiling & Debug", "bool", "0",
         "Enable detailed TTS stage profiling (talker, mimi, text proj).", "",
         ConfigTier::Test, ""},
        {"AILA_TTS_VOICE_CACHE", "TTS Voice Cache", "bool", "1",
         "Cache prepared reference codec embeddings on the device for ICL voice cloning.", "",
         ConfigTier::Standard, ""},
        {"AILA_TTS_VOICE_CACHE_BYTES", "TTS Voice Cache", "int", "16777216",
         "Hard device-byte budget for the TTS voice prompt cache (clamped to 0..1 GiB).", "",
         ConfigTier::Experimental, ""},
        {"AILA_TTS_VOICE_CACHE_ENTRIES", "TTS Voice Cache", "int", "4",
         "Maximum number of TTS voice prompt cache entries (clamped to 0..256).", "",
         ConfigTier::Experimental, ""},
        {"AILA_TTS_VOICE_CACHE_TTL_MS", "TTS Voice Cache", "int", "300000",
         "Idle TTL for TTS voice prompt cache entries; 0 disables expiration.", "",
         ConfigTier::Experimental, ""},
        {"AILA_VOXCPM2_DISABLE_WARMUP", "Profiling & Debug", "bool", "0",
         "Skip VoxCPM2 load-time SYCL kernel warmup (diagnostic only; first synthesis pays JIT latency).",
         "Diagnostic only; first request will be slower.",
         ConfigTier::Test, ""},
        {"AILA_EXECUTION_TRACE_DIR", "Profiling & Debug", "path", "",
         "Directory for per-domain JSONL execution traces.",
         "Diagnostic only; alters host timing.",
         ConfigTier::Test, ""},
    };
    return kCatalog;
}

#ifndef _WIN32
bool IsScrubbedRuntimeEnvKey(std::string_view key) {
    if (key.empty()) return false;
    const std::wstring wkey(key.begin(), key.end());
    return aila::runtime::is_scrubbed_runtime_variable(wkey);
}

std::optional<std::string> ReadProcessEnvUtf8(std::string_view key) {
    if (key.empty()) return std::nullopt;
    const char* value = std::getenv(std::string(key).c_str());
    if (value == nullptr) return std::nullopt;
    return std::string(value);
}

bool SetProcessEnvUtf8(std::string_view key, std::string_view value) {
    if (key.empty() || key.find('=') != std::string_view::npos) return false;
    return ::setenv(std::string(key).c_str(), std::string(value).c_str(), 1) == 0;
}

bool UnsetProcessEnvUtf8(std::string_view key) {
    if (key.empty() || key.find('=') != std::string_view::npos) return false;
    return ::unsetenv(std::string(key).c_str()) == 0;
}
#else
bool IsScrubbedRuntimeEnvKey(std::string_view key) {
    const std::wstring wkey = Utf8ToWide(key);
    if (wkey.empty()) return false;
    return aila::runtime::is_scrubbed_runtime_variable(wkey);
}

std::optional<std::string> ReadProcessEnvUtf8(std::string_view key) {
    const std::wstring wkey = Utf8ToWide(key);
    if (wkey.empty()) return std::nullopt;
    SetLastError(ERROR_SUCCESS);
    const DWORD needed = GetEnvironmentVariableW(wkey.c_str(), nullptr, 0);
    if (needed == 0) {
        if (GetLastError() == ERROR_ENVVAR_NOT_FOUND) {
            return std::nullopt;
        }
        return std::string{};
    }
    std::wstring buf(needed, L'\0');
    const DWORD copied = GetEnvironmentVariableW(wkey.c_str(), buf.data(), needed);
    if (copied == 0 && GetLastError() == ERROR_ENVVAR_NOT_FOUND) {
        return std::nullopt;
    }
    buf.resize(copied);
    return WideToUtf8(buf);
}

bool SetProcessEnvUtf8(std::string_view key, std::string_view value) {
    const std::wstring wkey = Utf8ToWide(key);
    if (wkey.empty()) return false;
    const std::wstring wval = Utf8ToWide(value);
    if (!value.empty() && wval.empty()) return false;
    return _wputenv_s(wkey.c_str(), wval.c_str()) == 0;
}

bool UnsetProcessEnvUtf8(std::string_view key) {
    if (key.empty() || key.find('=') != std::string_view::npos) return false;
    const std::wstring wkey = Utf8ToWide(key);
    if (wkey.empty()) return false;
    // _wputenv_s with an empty value removes the variable from both the CRT
    // environ block and the Win32 environment block. SetEnvironmentVariableW
    // would only update the latter, leaving getenv() readers with a stale value.
    return _wputenv_s(wkey.c_str(), L"") == 0;
}
#endif

Json::Value EnvCatalogToJson() {
    Json::Value arr(Json::arrayValue);
    for (const auto& spec : GetEnvCatalog()) {
        Json::Value item(Json::objectValue);
        item["key"] = std::string(spec.key);
        item["group"] = std::string(spec.group);
        item["type"] = std::string(spec.type);
        item["default_val"] = std::string(spec.defaultVal);
        item["description"] = std::string(spec.description);
        item["safety_note"] = std::string(spec.safetyNote);
        item["scrubbed"] = IsScrubbedRuntimeEnvKey(spec.key);
        item["tier"] = std::string(aila::ConfigTierToString(spec.tier));
        if (!spec.canonicalKey.empty()) {
            item["canonical_key"] = std::string(spec.canonicalKey);
        }
        arr.append(std::move(item));
    }
    return arr;
}

std::vector<std::string> CollectNonStandardEnvOverrides(
    const std::map<std::string, std::string>& activeEnv) {
    std::vector<std::string> findings;
    for (const auto& spec : GetEnvCatalog()) {
        if (spec.tier == aila::ConfigTier::Standard) continue;
        std::optional<std::string> val;
        if (const auto it = activeEnv.find(std::string(spec.key)); it != activeEnv.end() && !it->second.empty()) {
            val = it->second;
        } else if (auto envVal = ReadProcessEnvUtf8(spec.key); envVal && !envVal->empty()) {
            val = std::move(envVal);
        }
        if (!val.has_value()) continue;
        std::string entry = std::string(spec.key) + "=" + *val + " (" +
                            std::string(aila::ConfigTierToString(spec.tier));
        if (!spec.canonicalKey.empty()) {
            entry += ", deprecated alias for " + std::string(spec.canonicalKey);
        }
        entry += ")";
        findings.push_back(std::move(entry));
    }
    return findings;
}

Json::Value BuildActiveEnvEffectiveJson(const std::map<std::string, std::string>& /*activeEnv*/,
                                        const std::map<std::string, std::string>& /*savedEnv*/) {
    // Only expose live host process values for cataloged environment variables.
    // Uncataloged keys in activeEnv/savedEnv must not be looked up in the host
    // environment, as they could otherwise be used to read arbitrary process secrets.
    Json::Value obj(Json::objectValue);
    for (const auto& spec : GetEnvCatalog()) {
        if (const auto val = ReadProcessEnvUtf8(spec.key)) {
            obj[std::string(spec.key)] = *val;
        }
    }
    return obj;
}

bool IsDeniedConfigEnvKey(std::string_view key) noexcept {
    if (key.empty()) return true;
    auto eqInsensitive = [](std::string_view a, std::string_view b) noexcept {
        if (a.size() != b.size()) return false;
        for (size_t i = 0; i < a.size(); ++i) {
            const unsigned char ca = static_cast<unsigned char>(a[i]);
            const unsigned char cb = static_cast<unsigned char>(b[i]);
            const unsigned char ua = (ca >= 'a' && ca <= 'z') ? static_cast<unsigned char>(ca - ('a' - 'A')) : ca;
            const unsigned char ub = (cb >= 'a' && cb <= 'z') ? static_cast<unsigned char>(cb - ('a' - 'A')) : cb;
            if (ua != ub) return false;
        }
        return true;
    };
    auto startsWithInsensitive = [&](std::string_view s, std::string_view prefix) noexcept {
        if (s.size() < prefix.size()) return false;
        return eqInsensitive(s.substr(0, prefix.size()), prefix);
    };

    static constexpr std::string_view kDeniedPrefixes[] = {
        "LD_",
        "DYLD_",
        "XPTI_",
        "UR_",
        "ZES_",
        "ZET_",
        "ZE_ENABLE_",
        "OCL_ICD_",
        "SYCL_CACHE_",
        "__KMP_REGISTERED_LIB_",
    };
    for (const std::string_view prefix : kDeniedPrefixes) {
        if (startsWithInsensitive(key, prefix)) {
            return true;
        }
    }
    if (eqInsensitive(key, "PATH") || eqInsensitive(key, "AILA_WORKER_ENV_PASSTHROUGH")) {
        return true;
    }
    return false;
}

bool IsAllowedConfigEnvKey(std::string_view key) noexcept {
    if (IsDeniedConfigEnvKey(key)) {
        return false;
    }
    for (const auto& spec : GetEnvCatalog()) {
        if (spec.key == key) {
            return true;
        }
    }
    return false;
}

size_t ApplyStartupEnvOverrides(const std::map<std::string, std::string>& configEnv,
                                const std::map<std::string, std::string>& cliEnv) {
    size_t applied = 0;
    std::vector<std::string> scrubbedKeys;

    for (const auto& [key, val] : configEnv) {
        if (!IsAllowedConfigEnvKey(key)) {
            continue;
        }
        if (cliEnv.find(key) != cliEnv.end()) {
            continue; // --env overrides config
        }
        // Pre-existing OS env vars take precedence over config env.
        if (!ReadProcessEnvUtf8(key).has_value()) {
            if (SetProcessEnvUtf8(key, val)) {
                ++applied;
            }
        }
    }

    for (const auto& [key, val] : cliEnv) {
        if (SetProcessEnvUtf8(key, val)) {
            ++applied;
        }
        if (IsScrubbedRuntimeEnvKey(key)) {
            scrubbedKeys.push_back(key);
        }
    }

    if (!scrubbedKeys.empty()) {
        std::string currentPassthrough = ReadProcessEnvUtf8("AILA_WORKER_ENV_PASSTHROUGH").value_or("");
        std::set<std::string> seenLower;
        size_t offset = 0;
        while (offset <= currentPassthrough.size()) {
            size_t sep = currentPassthrough.find(';', offset);
            if (sep == std::string::npos) sep = currentPassthrough.size();
            std::string_view part(currentPassthrough.data() + offset, sep - offset);
            while (!part.empty() && (part.front() == ' ' || part.front() == '\t')) part.remove_prefix(1);
            while (!part.empty() && (part.back() == ' ' || part.back() == '\t')) part.remove_suffix(1);
            if (!part.empty()) seenLower.insert(LowerAscii(part));
            offset = sep + 1;
        }
        bool modified = false;
        for (const auto& k : scrubbedKeys) {
            const std::string lower = LowerAscii(k);
            if (seenLower.insert(lower).second) {
                if (!currentPassthrough.empty() && currentPassthrough.back() != ';') {
                    currentPassthrough.push_back(';');
                }
                currentPassthrough.append(k);
                modified = true;
            }
        }
        if (modified) {
            SetProcessEnvUtf8("AILA_WORKER_ENV_PASSTHROUGH", currentPassthrough);
        }
    }

    return applied;
}

} // namespace aila::server
