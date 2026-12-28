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
    static const std::vector<EnvVarSpec> kCatalog = {
        // 1. General & Logging
        {"AILA_LOG_LEVEL", "General & Logging", "string", "info",
         "Minimum log level: verbose (-1), debug (0), info (1), warning (2), error (3).", ""},
        {"AILA_INIT_WARMUP", "General & Logging", "int", "-1",
         "Init warmup: 0=skip, 1=force, -1=auto.", ""},
        {"AILA_INIT_WARMUP_ROWS", "General & Logging", "int", "16",
         "Row count of Qwen4Exp load-time warmup chunk.", ""},
        {"AILA_INIT_WARMUP_BATCH", "General & Logging", "int", "1",
         "Decode batch size warmed up at model load (1..4).", ""},
        {"AILA_DEVICE_SAMPLING", "General & Logging", "bool", "1",
         "Allow GPU device-side sampling (0=force host fallback, 1=GPU).", ""},

        // 2. KV Quantization
        {"AILA_KV_QUANT", "KV Quantization", "bool", "0",
         "Global KV cache quantization fallback for model backends.", ""},
        {"AILA_ASR_KV_QUANT", "KV Quantization", "bool", "",
         "ASR-specific KV quantization override (empty inherits global).", ""},
        {"AILA_TTS_KV_QUANT", "KV Quantization", "bool", "",
         "TTS-specific KV quantization override (talker & predictor).", ""},
        {"AILA_VLM_KV_QUANT", "KV Quantization", "bool", "",
         "Qwen3.5 VLM-specific KV quantization override.", ""},

        // 3. BNB4 & Aurex Prefill
        {"AILA_BNB4_FUSED_PREFILL", "BNB4 & Aurex Prefill", "int", "-1",
         "Prefill GEMM mode: 1=fused NF4, 0=dequant+Aurex GEMM, -1=auto.", ""},
        {"AILA_BNB4_GEMM_XMX", "BNB4 & Aurex Prefill", "bool", "",
         "Process-wide override for Aurex ESIMD NF4 GEMM (empty=auto).", ""},
        {"AILA_BNB4_ONEDNN_MIN_M", "BNB4 & Aurex Prefill", "int", "128",
         "Minimum sequence length M to route dense NF4 projections to dequant+Aurex GEMM.", ""},

        // 4. Decode Attention
        {"AILA_Q3_DECODE_GRAPH", "Decode Attention", "bool", "1",
         "Enable native Level Zero Aurex decode graph for single-row Qwen3 NF4/BF16 decode.", ""},
        {"AILA_ATTN_DECODE_ROWS", "Decode Attention", "int", "1",
         "Merge eligible decode rows into batched attention launch (1=on, 0=per-row).", ""},
        {"AILA_ATTN_DECODE_WG", "Decode Attention", "int", "512",
         "Decode attention work-group size.", ""},
        {"AILA_ATTN_DECODE_WINDOW", "Decode Attention", "int", "0",
         "Decode sliding window size (0=full context).",
         "Positive values trade quality for throughput at long context."},
        {"AILA_ATTN_DECODE_WINDOW_START", "Decode Attention", "int", "-1",
         "Context length threshold to activate decode window (-1=auto).", ""},
        {"AILA_ATTN_DECODE_SINK", "Decode Attention", "int", "-1",
         "Prefix sink tokens kept with decode window (-1=auto).", ""},

        // 5. Qwen3.5 Hybrid & Vision
        {"AILA_Q35_DECODE_GRAPH", "Qwen3.5 Hybrid & Vision", "bool", "1",
         "Enable native Level Zero Aurex decode graph for single-row Qwen3.5 Hybrid text decode.", ""},
        {"AILA_Q35_LINEAR_DELTA", "Qwen3.5 Hybrid & Vision", "bool", "1",
         "Use GPU DeltaNet recurrent path for Qwen3.5 linear attention.", ""},
        {"AILA_Q35_PREFILL_CHUNK", "Qwen3.5 Hybrid & Vision", "int", "512",
         "Prompt prefill chunk size (8192 for Qwen4Exp, 512 for Qwen3.5).", ""},
        {"AILA_Q35_PREFILL_STEP", "Qwen3.5 Hybrid & Vision", "int", "64",
         "DeltaNet recurrent-state checkpoint interval.", ""},
        {"AILA_Q35_PREFILL_XMX", "Qwen3.5 Hybrid & Vision", "bool", "0",
         "Qwen3.5 prefill dense-NF4 XMX Joint Matrix GEMM (defaults to false unless explicitly set).", ""},
        {"AILA_Q35_DIRECT_TIED_LM_HEAD", "Qwen3.5 Hybrid & Vision", "bool", "0",
         "Force direct tied LM head without transposed copy.", ""},
        {"AILA_Q35_HOST_EMBED", "Qwen3.5 Hybrid & Vision", "bool", "",
         "Keep Qwen3.5 embed_tokens on host mmap instead of VRAM (empty=auto for >=9B/27B).", ""},
        {"AILA_Q35_LM_HEAD_Q8", "Qwen3.5 Hybrid & Vision", "bool", "",
         "Stream-quantize standalone BF16 LM head to block-64 INT8 (empty=auto for >=9B/27B).", ""},
        {"AILA_Q35_KV_OFFLOAD", "Qwen3.5 Hybrid & Vision", "bool", "",
         "Offload full-attention KV cache to pinned host RAM with 2-slot async prefetch (empty=auto by VRAM budget).", ""},
        {"AILA_Q35_VRAM_RESERVE_MB", "Qwen3.5 Hybrid & Vision", "int", "1400",
         "VRAM headroom (MiB) reserved before auto-enabling Qwen3.5 host KV offload.", ""},
        {"AILA_Q35_SKIP_VISION", "Qwen3.5 Hybrid & Vision", "bool", "0",
         "Skip loading Qwen3.5 vision encoder weights (saves ~234 MB VRAM for text-only runs).", ""},
        {"AILA_Q35_VISION_THREADS", "Qwen3.5 Hybrid & Vision", "int", "0",
         "CPU threads for vision preprocessing (0=auto).", ""},
        {"AILA_Q35_VISION_MIN_TOKENS", "Qwen3.5 Hybrid & Vision", "int", "",
         "Override minimum vision tokens.", ""},
        {"AILA_Q35_VISION_MAX_TOKENS", "Qwen3.5 Hybrid & Vision", "int", "",
         "Override maximum vision tokens.", ""},
        {"AILA_Q35_VISION_MIN_PIXELS", "Qwen3.5 Hybrid & Vision", "int", "",
         "Override minimum vision pixels.", ""},
        {"AILA_Q35_VISION_MAX_PIXELS", "Qwen3.5 Hybrid & Vision", "int", "",
         "Override maximum vision pixels.", ""},

        // 6. Qwen3.8-Flash-Next
        {"AILA_Q4E_EXPERT_CACHE_MB", "Qwen3.8-Flash-Next", "int", "0",
         "GPU expert slot pool budget in MiB (0=auto).", ""},
        {"AILA_Q4E_VRAM_RESERVE_MB", "Qwen3.8-Flash-Next", "int", "1050",
         "VRAM headroom reserved by auto expert cache (MiB).",
         "Clamped by live DXGI budget minus 512 MiB driver safety margin; lowering below 800 MiB risks WDDM paging."},
        {"AILA_Q4E_MAX_GPU_SLOTS", "Qwen3.8-Flash-Next", "int", "3456",
         "Max resident expert slots in GPU VRAM (3072 with MTP).", ""},
        {"AILA_Q4E_LM_HEAD_Q8", "Qwen3.8-Flash-Next", "bool", "1",
         "Quantize [248320, 2560] LM head to block-64 INT8 at load.", ""},
        {"AILA_Q4E_STAGING_SLOTS", "Qwen3.8-Flash-Next", "int", "16",
         "Number of expert slots per GPU staging bank.", ""},
        {"AILA_Q4E_SYSTEM_TOOLS_CACHE", "Qwen3.8-Flash-Next", "bool", "0",
         "Retain one exact system/tools checkpoint for single-worker Qwen4Exp on Linux.",
         "Requires session reuse and host shared memory. For trusted single-tenant servers only."},
        {"AILA_Q4E_TWO_CHAT_CACHE", "Qwen3.8-Flash-Next", "bool", "0",
         "Keep two reusable Qwen4Exp sessions with --sessions 1. Only one request runs at a time.",
         "Requires session reuse. A second session can increase host and device memory use."},
        {"AILA_Q4E_RESIDENT_SESSIONS", "Qwen3.8-Flash-Next", "int", "",
         "Target GPU-resident Qwen4Exp sessions reserved from VRAM at load (empty=auto from --sessions; 1 under TWO_CHAT_CACHE).",
         "Values >1 reserve extra session VRAM from the GPU expert cache to avoid SessionOffload thrashing under concurrent --sessions N."},
        {"AILA_Q4E_KV_STREAM", "Qwen3.8-Flash-Next", "bool", "",
         "Enable QSA KV streaming (empty=auto at >=64K BF16 / >=128K INT8).", ""},
        {"AILA_Q4E_KV_RESIDENT_TOKENS", "Qwen3.8-Flash-Next", "int", "",
         "Logical KV tokens kept in VRAM pool when KV streaming is enabled.", ""},
        {"AILA_Q4E_KV_HOST_SEGMENT_TOKENS", "Qwen3.8-Flash-Next", "int", "16384",
         "Tokens per pinned host USM KV segment.", ""},
        {"AILA_Q4E_DXGI_BUDGET", "Qwen3.8-Flash-Next", "bool", "1",
         "Query DXGI LocalBudget - OtherProcessUsage at load.", ""},
        {"AILA_Q4E_AUTO_DECODE_TRIM", "Qwen3.8-Flash-Next", "bool", "1",
         "Trim phase_scratch to 64 rows post-prefill when DXGI headroom is low.", ""},
        {"AILA_Q4E_DECODE_TRIM_TRIGGER_MB", "Qwen3.8-Flash-Next", "int", "2048",
         "DXGI available VRAM trigger threshold (MiB) for auto decode trim.", ""},
        {"AILA_Q4E_CPU_OVERLAP", "Qwen3.8-Flash-Next", "bool", "1",
         "Enable CPU/GPU heterogeneous decode MoE execution.", ""},
        {"AILA_Q4E_CPU_THREADS", "Qwen3.8-Flash-Next", "int", "",
         "CpuTilePool worker thread count (empty=clamp(cores/2, 1, 8)).", ""},
        {"AILA_Q4E_CPU_POOL_PIN", "Qwen3.8-Flash-Next", "bool", "1",
         "Pin decode, PLE, CpuWorker, and CpuTilePool threads to physical cores.", ""},
        {"AILA_Q4E_CPU_CORE_BASE", "Qwen3.8-Flash-Next", "int", "0",
         "First physical core index of the exclusive worker CPU partition (0=disabled/auto).", ""},
        {"AILA_Q4E_CPU_CORE_COUNT", "Qwen3.8-Flash-Next", "int", "0",
         "Physical cores in the exclusive worker CPU partition (0=all cores; <4 disables partitioning).", ""},
        {"AILA_Q4E_CPU_POOL_SPIN_US", "Qwen3.8-Flash-Next", "int", "500",
         "Spin duration in microseconds before CpuTilePool workers sleep.", ""},
        {"AILA_Q4E_CPU_HANDOFF_SPIN_US", "Qwen3.8-Flash-Next", "int", "500",
         "Spin duration in microseconds for CpuWorker job handoff before CV wait.", ""},
        {"AILA_Q4E_PLE_HOST_RAM", "Qwen3.8-Flash-Next", "bool", "0",
         "Offload PLE N-gram lookup shards into host RAM (unmaps PLE safetensors, requires +4 GiB RAM headroom).", ""},
        {"AILA_Q4E_DECODE_DEFER_CPU_JOIN", "Qwen3.8-Flash-Next", "bool", "1",
         "Defer CPU cold-expert join from layer L to layer L+1.", ""},
        {"AILA_Q4E_ADAPTIVE_SWAP_FREQ", "Qwen3.8-Flash-Next", "int", "8",
         "Decode token interval for online hot-expert cache swaps.", ""},
        {"AILA_Q4E_MAX_SWAPS", "Qwen3.8-Flash-Next", "int", "4",
         "Max expert swaps executed per swap interval.", ""},
        {"AILA_Q4E_SERVER_MTP", "Qwen3.8-Flash-Next", "bool", "0",
         "Enable speculative MTP draft/verify runtime on Qwen4Exp.", ""},
        {"AILA_Q4E_MTP_WIDTH", "Qwen3.8-Flash-Next", "int", "2",
         "Maximum MTP speculative window width (2..4).", ""},
        {"AILA_Q4E_MTP_MAX_CONTEXT", "Qwen3.8-Flash-Next", "int", "262144",
         "Max context length tracked by MTP before T1 fallback.", ""},
        {"AILA_DFLASH2_MODEL", "Qwen3.8-Flash-Next", "string", "",
         "Opt-in DFlash 2 speculative drafter directory (text-only greedy and lossless speculative sampling; supports Qwen4Exp, Qwen3.5, and MuseGlimmer).", ""},
        {"AILA_DFLASH2_QUANT", "Qwen3.8-Flash-Next", "string", "nf4",
         "DFlash 2 drafter weight precision: nf4/q2 (default, saves ~360-725 MiB VRAM), bf16, q1, q3, mlx2/mlx3/mlx4/mlx4-all/mlx5/mlx6/mlx8.", ""},
        {"AILA_DFLASH2_GPU_CODEBOOKS", "Qwen3.8-Flash-Next", "bool", "0",
         "Keep DFlash 2 selector codebooks (~242.5 MiB) in VRAM instead of host RAM.", ""},
        {"AILA_Q4E_GDN_CHUNK_MODE", "Qwen3.8-Flash-Next", "int", "1",
         "GDN prefill mode: 0=recurrent, 1=fused FP32 chunk_scan.", ""},
        {"AILA_Q4E_HOST_EMBED", "Qwen3.8-Flash-Next", "bool", "1",
         "Gather input embeddings from host RAM instead of 1.3 GB VRAM.", ""},
        {"AILA_Q4E_EMBED_LARGE_PAGES", "Qwen3.8-Flash-Next", "bool", "0",
         "Lock host embed_tokens in MEM_LARGE_PAGES.", ""},
        {"AILA_Q4E_L0_DECODE", "Qwen3.8-Flash-Next", "bool", "1",
         "Enable single-queue native Level Zero decode replay on Qwen4Exp (dense and sparse QSA, BF16/INT8 and direct/streamed KV, rows=1..4).", ""},
        {"AILA_Q4E_VISION_TEXT_REPLAY", "Qwen3.8-Flash-Next", "bool", "0",
         "Experimental Qwen4Exp L0 and MTP text decode after images. Requires Aurex RoPE delta support.", ""},


        // 6b. MuseGlimmer-1.5 & MistralLarge5 (NemoChonk)
        {"AILA_MG_VRAM_RESERVE_MB", "MuseGlimmer / MistralLarge5", "int", "1400",
         "VRAM safety reserve (MiB) when sizing MuseGlimmer GPU/CPU MLP split.", ""},
        {"AILA_MG_GPU_LAYERS", "MuseGlimmer / MistralLarge5", "int", "-1",
         "Override number of MuseGlimmer MLP layers resident in VRAM (-1=auto).", ""},
        {"AILA_MG_CPU_SPLIT_LAYERS", "MuseGlimmer / MistralLarge5", "int", "-1",
         "Number of Muse-Glimmer MLP layers split across GPU+CPU (-1 = auto from VRAM budget).", ""},
        {"AILA_MG_CPU_THREADS", "MuseGlimmer / MistralLarge5", "int", "16",
         "Worker thread count for MuseGlimmer AVX2 CPU MLP offload (clamped to physical cores; 0 clamps to 1).", ""},
        {"AILA_MG_PREFILL_CHUNK", "MuseGlimmer / MistralLarge5", "int", "512",
         "Prefill chunk size for DFlash 2 MuseGlimmer prefill (DFlash2Runtime::PrefillMuseGlimmer).", ""},
        {"AILA_MG_L0_GRAPH", "MuseGlimmer / MistralLarge5", "bool", "1",
         "Enable Level Zero segmented decode graph on MuseGlimmer.", ""},
        {"AILA_MG_LARGE_PAGES", "MuseGlimmer / MistralLarge5", "bool", "1",
         "Use MEM_LARGE_PAGES for MuseGlimmer host Q8 MLP arena when available.", ""},
        {"AILA_MG_DFLASH2_DYN_VLEN", "MuseGlimmer / MistralLarge5", "bool", "1",
         "Enable dynamic verify length tuning for MuseGlimmer DFlash2.", ""},
        {"AILA_ML5_VRAM_RESERVE_MB", "MuseGlimmer / MistralLarge5", "int", "950",
         "VRAM safety reserve (MiB) when sizing MistralLarge5/NemoChonk expert cache.", ""},
        {"AILA_ML5_PREFILL_CHUNK", "MuseGlimmer / MistralLarge5", "int", "1024",
         "Prefill chunk size for MistralLarge5/NemoChonk.", ""},
        {"AILA_ML5_CPU_THREADS", "MuseGlimmer / MistralLarge5", "int", "0",
         "Worker thread count for MistralLarge5 CPU cold-expert pool (0=auto).", ""},
        {"AILA_ML5_L0_DECODE", "MuseGlimmer / MistralLarge5", "bool", "1",
         "Enable Level Zero decode graph on MistralLarge5/NemoChonk.", ""},
        {"AILA_ML5_HOST_ARENA_LARGE_PAGES", "MuseGlimmer / MistralLarge5", "bool", "1",
         "Use MEM_LARGE_PAGES for MistralLarge5 host expert arena when available.", ""},
        {"AILA_ML5_MAX_SWAPS", "MuseGlimmer / MistralLarge5", "int", "4",
         "Maximum adaptive expert cache swaps per adaptive swap interval for MistralLarge5 (0 disables adaptive swapping).", ""},
        {"AILA_ML5_CPU_OVERLAP", "MuseGlimmer / MistralLarge5", "bool", "1",
         "Overlap CPU cold experts with GPU hot experts on MistralLarge5.", ""},
        {"AILA_MISTRAL_REASONING_EFFORT", "MuseGlimmer / MistralLarge5", "string", "low",
         "Default Tekken v15 reasoning_effort for MistralLarge5/NemoChonk (low / high / max / none).", ""},

        // 7. ASR / TTS / YOLO / DiffusionGemma
        {"AILA_BF16_GEMV", "ASR / TTS / YOLO / DiffusionGemma", "int", "1",
         "Native BF16 GEMV kernel for BF16 linear decode & TTS (0=fallback).", ""},
        {"AILA_YOLO_DUMP_DIR", "ASR / TTS / YOLO / DiffusionGemma", "path", "",
         "Directory to dump YOLO debug visualizations and predictions.", ""},
        {"AILA_NO_MROPE", "ASR / TTS / YOLO / DiffusionGemma", "bool", "0",
         "Disable multimodal rotary position IDs in ASR/Align media workers (debug/compatibility).", ""},
        {"AILA_DIFFUSION_STEPS", "ASR / TTS / YOLO / DiffusionGemma", "int", "25",
         "Override DiffusionGemma max denoising steps per 256-token canvas.", ""},
        {"AILA_DG_RELEASE_VISION", "ASR / TTS / YOLO / DiffusionGemma", "bool", "0",
         "Free DiffusionGemma vision tower weights at load (text-only mode, saves VRAM).", ""},
        {"AILA_DG_MOE_BATCHED", "ASR / TTS / YOLO / DiffusionGemma", "int", "1",
         "DiffusionGemma batched MoE transfer path.", ""},
        {"AILA_DG_MOE_GPU", "ASR / TTS / YOLO / DiffusionGemma", "bool", "0",
         "GPU-resident MoE output accumulation for DiffusionGemma.", ""},

        // 8. Device & Runtime Passthrough
        {"ONEAPI_DEVICE_SELECTOR", "Device & Runtime Passthrough", "string", "",
         "Select SYCL backend/device (e.g. level_zero:0).", ""},
        {"ZE_AFFINITY_MASK", "Device & Runtime Passthrough", "string", "",
         "Level Zero GPU affinity mask (e.g. 0 or 0.0).", ""},
        {"ZE_FLAT_DEVICE_HIERARCHY", "Device & Runtime Passthrough", "string", "",
         "Level Zero device hierarchy mode (COMPOSITE or FLAT).", ""},
        {"AILA_WORKER_ENV_PASSTHROUGH", "Device & Runtime Passthrough", "string", "",
         "Semicolon-separated scrubbed runtime var names to forward to Worker.",
         "CLI/OS-only; cannot be persisted via restart_required.env."},
        {"AILA_KEEP_SYCL_CACHE_PERSISTENT", "Device & Runtime Passthrough", "bool", "0",
         "Keep inherited SYCL_CACHE_PERSISTENT instead of forcing 0.",
         "DANGEROUS: SYCL_CACHE_PERSISTENT=1 crashes the bundled DPC++ runtime (issue #4)."},
        {"UR_L0_BATCH_SIZE", "Device & Runtime Passthrough", "int", "64",
         "Unified Runtime Level Zero batch size.",
         "Scrubbed runtime variable; pass via CLI --env or OS environment."},
        {"UR_L0_USE_COPY_ENGINE", "Device & Runtime Passthrough", "bool", "1",
         "Enable Level Zero dedicated copy engine.",
         "Scrubbed runtime variable; pass via CLI --env or OS environment."},
        {"UR_L0_USE_IMMEDIATE_COMMANDLISTS", "Device & Runtime Passthrough", "bool", "0",
         "Enable Level Zero immediate command lists.",
         "Scrubbed runtime variable; pass via CLI --env or OS environment."},
        {"SYCL_CACHE_PERSISTENT", "Device & Runtime Passthrough", "bool", "0",
         "DPC++ persistent kernel cache.",
         "DANGEROUS: Setting 1 crashes bundled oneAPI runtime unless runtime bug is fixed (issue #4)."},

        // 9. Profiling & Debug
        {"AILA_SERVER_TOOL_DIAGNOSTICS", "Profiling & Debug", "bool", "0",
         "Log invalid tool-call blocks at WARN in AilaServer.", ""},
        {"AILA_SERVER_PREFIX_DIAG", "Profiling & Debug", "bool", "0",
         "Log prefix-cache take/keep/truncate diagnostics at WARN.", ""},
        {"AILA_PROFILE_Q4E_DECODE", "Profiling & Debug", "bool", "0",
         "Per-forward Qwen4Exp decode timing and cache/DMA summary.", ""},
        {"AILA_PROFILE_Q35_PREFILL", "Profiling & Debug", "bool", "0",
         "Profile Qwen3.5 prefill operations.", ""},
        {"AILA_PROFILE_Q35_DECODE", "Profiling & Debug", "bool", "0",
         "Profile Qwen3.5 decode steps.", ""},
        {"AILA_PROFILE_Q3_PREFILL", "Profiling & Debug", "bool", "0",
         "Profile Qwen3 / Qwen3-ASR prefill operations.", ""},
        {"AILA_PROFILE_Q3_DECODE", "Profiling & Debug", "bool", "0",
         "Profile Qwen3 / Qwen3-ASR decode operations.", ""},
        {"AILA_TTS_PROFILE", "Profiling & Debug", "bool", "0",
         "Enable detailed TTS stage profiling (talker, mimi, text proj).", ""},
        {"AILA_TTS_VOICE_CACHE", "TTS Voice Cache", "bool", "1",
         "Cache prepared reference codec embeddings on the device for ICL voice cloning.", ""},
        {"AILA_TTS_VOICE_CACHE_BYTES", "TTS Voice Cache", "int", "16777216",
         "Hard device-byte budget for the TTS voice prompt cache (clamped to 0..1 GiB).", ""},
        {"AILA_TTS_VOICE_CACHE_ENTRIES", "TTS Voice Cache", "int", "4",
         "Maximum number of TTS voice prompt cache entries (clamped to 0..256).", ""},
        {"AILA_TTS_VOICE_CACHE_TTL_MS", "TTS Voice Cache", "int", "300000",
         "Idle TTL for TTS voice prompt cache entries; 0 disables expiration.", ""},
        {"AILA_VOXCPM2_DISABLE_WARMUP", "Profiling & Debug", "bool", "0",
         "Skip VoxCPM2 load-time SYCL kernel warmup (diagnostic only; first synthesis pays JIT latency).",
         "Diagnostic only; first request will be slower."},
        {"AILA_EXECUTION_TRACE_DIR", "Profiling & Debug", "path", "",
         "Directory for per-domain JSONL execution traces.",
         "Diagnostic only; alters host timing."},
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
        arr.append(std::move(item));
    }
    return arr;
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
