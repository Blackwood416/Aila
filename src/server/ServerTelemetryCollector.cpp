#include "server/ServerTelemetryCollector.hpp"
#include "base/ResourceConfig.hpp"

#include "runtime/BackendCatalog.hpp"

#include "base/EnvUtils.hpp"

#include <algorithm>
#include <cstdlib>

namespace aila::server {
using namespace aila::server::detail;
namespace {

using namespace std::chrono_literals;
namespace wire = ipc::v2;
namespace host = runtime;

} // namespace

Json::Value RequestRecord::ToJson() const {
    Json::Value value;
    value["id"] = id;
    value["status"] = status;
    value["finish_reason"] = finishReason;
    value["timestamp_ms"] = Json::Int64(timestampMs);
    value["prompt_tokens"] = Json::UInt64(promptTokens);
    value["generated_tokens"] = generated ? Json::Value(Json::UInt64(*generated)) : Json::Value();
    value["peak_pending_bytes"] = Json::UInt64(peakPending);
    value["pause_ticks"] = Json::UInt64(pauses);
    value["cached_prompt_tokens"] = Json::UInt64(cachedPromptTokens);
    value["decode_tok_per_s"] = decodeTokPerS;
    value["prefill_tok_per_s"] = prefillTokPerS;
    value["ttft_ms"] = ttftMs;
    value["duration_ms"] = Json::Int64(durationMs);
    value["vram_hit_rate"] = vramHitRate ? Json::Value(*vramHitRate) : Json::Value();
    if (workerIndex) value["worker_index"] = Json::UInt64(*workerIndex);
    return value;
}

ServerTelemetryCollector::~ServerTelemetryCollector() {
    StopMemorySampling();
    StopTelemetrySampling();
}

void ServerTelemetryCollector::InitFromOptions(const ServerOptions& options) {
    std::lock_guard<std::mutex> lock(telemetryMutex_);
    envCopy_ = options.env;
    startedAt_ = Clock::now();
    const auto* backendDesc = runtime::FindBackend(options.backend);
    engineTelemetry_.isMoe = backendDesc != nullptr && backendDesc->isMoe;

    std::string dfModel;
    if (const auto it = options.env.find("AILA_DFLASH2_MODEL"); it != options.env.end()) {
        dfModel = it->second;
    } else if (const char* envDf = std::getenv("AILA_DFLASH2_MODEL")) {
        dfModel = envDf;
    }
    engineTelemetry_.dflash2Enabled = !dfModel.empty();
    if (engineTelemetry_.dflash2Enabled) {
        if (const auto it = options.env.find("AILA_DFLASH2_QUANT"); it != options.env.end() && !it->second.empty()) {
            engineTelemetry_.dflash2Quant = it->second;
        } else if (const char* envQ = std::getenv("AILA_DFLASH2_QUANT"); envQ && *envQ) {
            engineTelemetry_.dflash2Quant = envQ;
        } else {
            engineTelemetry_.dflash2Quant = "nf4";
        }
        std::string cbVal;
        if (const auto it = options.env.find("AILA_DFLASH2_GPU_CODEBOOKS"); it != options.env.end()) {
            cbVal = it->second;
        } else if (const char* envCb = std::getenv("AILA_DFLASH2_GPU_CODEBOOKS")) {
            cbVal = envCb;
        }
        engineTelemetry_.dflash2CodebooksOnHost = !(cbVal == "1" || cbVal == "true" || cbVal == "on");
    }
    engineTelemetry_.mtpEnabled = (options.mtp == "on") && !engineTelemetry_.dflash2Enabled;
    if (const auto it = options.env.find("AILA_Q4E_PLE_HOST_RAM"); it != options.env.end()) {
        engineTelemetry_.pleHostRam = (it->second == "1" || it->second == "true" || it->second == "on");
    }
    if (const auto it = options.env.find("AILA_CPU_THREADS"); it != options.env.end()) {
        const int parsed = std::atoi(it->second.c_str());
        if (parsed >= 1 && parsed <= 18) configuredCpuThreads_ = parsed;
    } else if (const auto itLegacy = options.env.find("AILA_Q4E_CPU_THREADS"); itLegacy != options.env.end()) {
        const int parsed = std::atoi(itLegacy->second.c_str());
        if (parsed >= 1 && parsed <= 18) configuredCpuThreads_ = parsed;
    } else if (auto envThreads = aila::config::ResolveOptionalCpuThreads("AILA_Q4E_CPU_THREADS")) {
        if (*envThreads >= 1 && *envThreads <= 18) configuredCpuThreads_ = *envThreads;
    }
}

void ServerTelemetryCollector::ApplyMetadataLocked(
    const std::string& workerSource,
    const wire::EngineTelemetryMetadata& meta) {
    auto recordKnownLuid = [&](const std::string& luid) {
        if (luid.empty()) return;
        const std::string key = LowerAsciiCopy(luid);
        const bool exists = std::any_of(
            engineTelemetry_.knownL0Luids.begin(),
            engineTelemetry_.knownL0Luids.end(),
            [&](const std::string& cur) { return LowerAsciiCopy(cur) == key; });
        if (!exists) engineTelemetry_.knownL0Luids.push_back(luid);
    };

    if (!meta.workerDeviceLuid.empty()) {
        recordKnownLuid(meta.workerDeviceLuid);
        if (!workerSource.empty()) {
            engineTelemetry_.workerSourceToLuid[workerSource] = meta.workerDeviceLuid;
        }
    }
    for (const auto& g : meta.gpuMappings) {
        if (g.luid.empty()) continue;
        recordKnownLuid(g.luid);
        if (g.ppStage >= 0) {
            engineTelemetry_.ppStageLuids[g.ppStage] = g.luid;
            if (g.l0Index >= 0 &&
                engineTelemetry_.l0IndexToLuid.find(g.l0Index) == engineTelemetry_.l0IndexToLuid.end()) {
                engineTelemetry_.l0IndexToLuid[g.l0Index] = g.luid;
            }
        } else if (!g.scoped && g.l0Index >= 0) {
            engineTelemetry_.l0IndexToLuid[g.l0Index] = g.luid;
        }
    }
    if (!meta.moeStages.empty()) {
        auto& stageMap = engineTelemetry_.workerStageExperts[workerSource];
        stageMap.clear();
        for (const auto& s : meta.moeStages) {
            auto& sc = stageMap[static_cast<int>(s.stageId)];
            sc.vram = static_cast<int64_t>(s.expertsVram);
            sc.ram = static_cast<int64_t>(s.expertsRam);
            sc.ramGib = s.expertsRamGib;
        }
        const auto agg = detail::AggregateWorkerStageExperts(engineTelemetry_.workerStageExperts);
        if (agg.valid) {
            engineTelemetry_.isMoe = true;
            engineTelemetry_.expertsVram = agg.vram;
            engineTelemetry_.expertsRam = agg.ram;
            engineTelemetry_.expertsTotal = agg.total;
            engineTelemetry_.expertsRamGib = agg.ramGib;
        }
    }
    if (meta.pleHostRam) engineTelemetry_.pleHostRam = *meta.pleHostRam;
    if (meta.pleRamGib) engineTelemetry_.pleRamGib = *meta.pleRamGib;
    if (meta.dflash2Enabled) {
        engineTelemetry_.dflash2Enabled = *meta.dflash2Enabled;
        if (engineTelemetry_.dflash2Enabled) engineTelemetry_.mtpEnabled = false;
    }
    if (!meta.dflash2Quant.empty()) engineTelemetry_.dflash2Quant = meta.dflash2Quant;
    if (meta.dflash2BlockSize && *meta.dflash2BlockSize > 0) {
        engineTelemetry_.dflash2BlockSize = static_cast<int>(*meta.dflash2BlockSize);
    }
    if (meta.dflash2CodebooksOnHost) engineTelemetry_.dflash2CodebooksOnHost = *meta.dflash2CodebooksOnHost;
    if (meta.dflash2DraftVramMb) engineTelemetry_.dflash2DraftVramMb = *meta.dflash2DraftVramMb;
    if (meta.dflash2SessionKvMb) engineTelemetry_.dflash2SessionKvMb = *meta.dflash2SessionKvMb;
    if (meta.mtpEnabled) {
        engineTelemetry_.mtpEnabled = *meta.mtpEnabled && !engineTelemetry_.dflash2Enabled;
    }
    if (meta.mtpWidth) engineTelemetry_.mtpWidth = static_cast<int>(*meta.mtpWidth);
    if (meta.mtpDraftSlots) engineTelemetry_.mtpDraftSlots = static_cast<int>(*meta.mtpDraftSlots);
    if (meta.layers) engineTelemetry_.layers = static_cast<int>(*meta.layers);
    if (meta.linearLayers) engineTelemetry_.linearLayers = static_cast<int>(*meta.linearLayers);
}

void ServerTelemetryCollector::ObserveModelTelemetry(
    const std::string& workerSource,
    const wire::EngineTelemetryMetadata& meta) {
    std::lock_guard<std::mutex> lock(telemetryMutex_);
    ApplyMetadataLocked(workerSource, meta);
}

void ServerTelemetryCollector::ObserveTelemetryEvent(
    const std::string& workerSource,
    const wire::EngineTelemetryEvent& event) {
    std::lock_guard<std::mutex> lock(telemetryMutex_);
    if (event.metadata) {
        ApplyMetadataLocked(workerSource, *event.metadata);
    }
    if (event.vramHitRate) {
        const double hr = *event.vramHitRate;
        engineTelemetry_.vramHitRate = (hr <= 1.0 && hr > 0.0) ? (hr * 100.0) : hr;
    }
    if (event.mtpAcceptRate) {
        const double ar = *event.mtpAcceptRate;
        engineTelemetry_.mtpAcceptRate = (ar <= 1.0 && ar > 0.0) ? (ar * 100.0) : ar;
    }
    if (event.mtpAvgWindow) {
        engineTelemetry_.mtpAvgWindow = *event.mtpAvgWindow;
    }
}

void ServerTelemetryCollector::ObserveLogLine(const ServerLogEntry& entry) {
    const bool isLlmWorkerLog = entry.source == "worker:llm" ||
        entry.source.rfind("worker:llm:", 0) == 0 ||
        entry.source.rfind("worker:prefill:", 0) == 0 ||
        entry.source.rfind("worker:decode:", 0) == 0;
    if (!isLlmWorkerLog && entry.source != "aila") return;
    const std::string_view msg = entry.message;
    std::lock_guard<std::mutex> lock(telemetryMutex_);
    if (msg.find("[GpuTelemetry]") != std::string_view::npos) {
        auto recordKnownLuid = [&](const std::string& luid) {
            if (luid.empty()) return;
            const std::string key = LowerAsciiCopy(luid);
            const bool exists = std::any_of(
                engineTelemetry_.knownL0Luids.begin(),
                engineTelemetry_.knownL0Luids.end(),
                [&](const std::string& cur) { return LowerAsciiCopy(cur) == key; });
            if (!exists) engineTelemetry_.knownL0Luids.push_back(luid);
        };
        std::string luid;
        if (ParseStringAfterToken(msg, "luid=", luid) && !luid.empty()) {
            recordKnownLuid(luid);
            if (msg.find("pp_stage ") != std::string_view::npos) {
                int64_t stageId = -1, l0Idx = -1;
                if (ParseIntAfterToken(msg, "stage=", stageId) && stageId >= 0) {
                    engineTelemetry_.ppStageLuids[static_cast<int>(stageId)] = luid;
                }
                if (ParseIntAfterToken(msg, "l0_index=", l0Idx) && l0Idx >= 0 &&
                    engineTelemetry_.l0IndexToLuid.find(static_cast<int>(l0Idx)) == engineTelemetry_.l0IndexToLuid.end()) {
                    engineTelemetry_.l0IndexToLuid[static_cast<int>(l0Idx)] = luid;
                }
            } else if (msg.find("l0_device ") != std::string_view::npos) {
                int64_t l0Idx = -1, scoped = 1;
                ParseIntAfterToken(msg, "scoped=", scoped);
                if (scoped == 0 && ParseIntAfterToken(msg, "index=", l0Idx) && l0Idx >= 0) {
                    engineTelemetry_.l0IndexToLuid[static_cast<int>(l0Idx)] = luid;
                }
            } else if (msg.find("worker_device ") != std::string_view::npos) {
                engineTelemetry_.workerSourceToLuid[entry.source] = luid;
            }
        }
    }
    if (msg.find("Loading native RAM complement:") != std::string_view::npos) {
        int64_t ramExp = 0, gpuExp = 0;
        double ramGib = 0.0;
        const bool hasRam = ParseIntAfterToken(msg, "Loading native RAM complement: ", ramExp);
        const bool hasRamGib = ParseAfterToken(msg, "experts, ", ramGib);
        const bool hasGpu = ParseIntAfterToken(msg, "GPU-only experts=", gpuExp);
        if (hasRam || hasGpu) {
            int stageId = 0;
            int64_t parsedStage = -1;
            if (ParseIntAfterToken(msg, "stage=", parsedStage) && parsedStage >= 0) {
                stageId = static_cast<int>(parsedStage);
            } else {
                const auto ppInfo = detail::ReadPpTopologyEnv(envCopy_);
                if (ppInfo.Enabled() && ppInfo.devices.size() > 1) {
                    int& seq = engineTelemetry_.workerUnlabeledStageSeq[entry.source];
                    stageId = seq % static_cast<int>(ppInfo.devices.size());
                    ++seq;
                }
            }
            auto& stageMap = engineTelemetry_.workerStageExperts[entry.source];
            if (stageId == 0) {
                stageMap.clear();
            }
            auto& sc = stageMap[stageId];
            if (hasRam) sc.ram = ramExp;
            if (hasRamGib) sc.ramGib = ramGib;
            if (hasGpu) sc.vram = gpuExp;
            const auto agg = detail::AggregateWorkerStageExperts(engineTelemetry_.workerStageExperts);
            if (agg.valid) {
                engineTelemetry_.isMoe = true;
                engineTelemetry_.expertsVram = agg.vram;
                engineTelemetry_.expertsRam = agg.ram;
                engineTelemetry_.expertsTotal = agg.total;
                engineTelemetry_.expertsRamGib = agg.ramGib;
            }
        }
    }
    if (msg.find("[Qwen4ExpPle] Offloaded ") != std::string_view::npos) {
        engineTelemetry_.pleHostRam = true;
        double gib = 0.0;
        if (ParseAfterToken(msg, "host RAM (", gib)) {
            engineTelemetry_.pleRamGib = gib;
        }
    }
    if (msg.find("[Q4E MTP]") != std::string_view::npos) {
        int64_t en = 0, w = 0, l = 0, lin = 0, ds = 0;
        if (ParseIntAfterToken(msg, "enabled=", en)) {
            engineTelemetry_.mtpEnabled = (en != 0) && !engineTelemetry_.dflash2Enabled;
        }
        if (ParseIntAfterToken(msg, "width=", w)) engineTelemetry_.mtpWidth = static_cast<int>(w);
        if (ParseIntAfterToken(msg, "layers=", l)) engineTelemetry_.layers = static_cast<int>(l);
        if (ParseIntAfterToken(msg, "linear=", lin)) engineTelemetry_.linearLayers = static_cast<int>(lin);
        if (ParseIntAfterToken(msg, "draft_slots=", ds)) engineTelemetry_.mtpDraftSlots = static_cast<int>(ds);
    }
    if (msg.find("[DFlash2]") != std::string_view::npos) {
        if (msg.find("Loaded ") != std::string_view::npos) {
            engineTelemetry_.dflash2Enabled = true;
            engineTelemetry_.mtpEnabled = false;
            std::string q;
            if (ParseStringAfterToken(msg, "quant=", q)) engineTelemetry_.dflash2Quant = std::move(q);
            int64_t b = 0;
            if (ParseIntAfterToken(msg, "block=", b) && b > 0) engineTelemetry_.dflash2BlockSize = static_cast<int>(b);
            double vramMb = 0.0;
            if (ParseAfterToken(msg, "vram=", vramMb) && vramMb > 0.0) engineTelemetry_.dflash2DraftVramMb = vramMb;
        } else if (msg.find("Server drafter ready ") != std::string_view::npos) {
            engineTelemetry_.dflash2Enabled = true;
            engineTelemetry_.mtpEnabled = false;
            std::string q;
            if (ParseStringAfterToken(msg, "quant=", q)) engineTelemetry_.dflash2Quant = std::move(q);
            int64_t cb = 0, bs = 0;
            if (ParseIntAfterToken(msg, "codebooks_on_host=", cb)) engineTelemetry_.dflash2CodebooksOnHost = (cb != 0);
            if (ParseIntAfterToken(msg, "block_size=", bs) && bs > 0) engineTelemetry_.dflash2BlockSize = static_cast<int>(bs);
            double kvMb = 0.0;
            if (ParseAfterToken(msg, "session_kv=", kvMb) && kvMb >= 0.0) engineTelemetry_.dflash2SessionKvMb = kvMb;
        }
    }
    if (msg.find("hit_rate=") != std::string_view::npos) {
        double hr = 0.0;
        if (ParseAfterToken(msg, "hit_rate=", hr)) {
            engineTelemetry_.vramHitRate = (hr <= 1.0 && hr > 0.0) ? (hr * 100.0) : hr;
        }
    }
    if (msg.find("accept_rate=") != std::string_view::npos) {
        double ar = 0.0;
        if (ParseAfterToken(msg, "accept_rate=", ar)) {
            engineTelemetry_.mtpAcceptRate = (ar <= 1.0 && ar > 0.0) ? (ar * 100.0) : ar;
        }
    }
    if (msg.find("em_per_win=") != std::string_view::npos) {
        double em = 0.0;
        if (ParseAfterToken(msg, "em_per_win=", em)) {
            engineTelemetry_.mtpAvgWindow = em;
        }
    }
}

void ServerTelemetryCollector::RecordRequestStart(uint64_t promptTokens, uint64_t cachedTokens) {
    std::lock_guard<std::mutex> lock(telemetryMutex_);
    lastPromptTokens_ = promptTokens;
    lastCachedTokens_ = cachedTokens;
}

void ServerTelemetryCollector::RecordFirstToken(double prefillTokPerS, double ttftMs) {
    std::lock_guard<std::mutex> lock(telemetryMutex_);
    lastTtftMs_ = ttftMs;
    if (prefillTokPerS > 0.0) {
        lastPrefillTokPerS_ = prefillTokPerS;
        pendingPrefillPeakTps_ = std::max(pendingPrefillPeakTps_, prefillTokPerS);
    }
}

void ServerTelemetryCollector::RecordToken(double liveDecodeTps) {
    totalTokensGenerated_.fetch_add(1, std::memory_order_relaxed);
    if (liveDecodeTps > 0.0) {
        lastDecodeTokPerS_.store(liveDecodeTps, std::memory_order_relaxed);
    }
}

void ServerTelemetryCollector::UpdateLastDecodeTokPerS(double tokPerS) noexcept {
    if (tokPerS > 0.0) {
        lastDecodeTokPerS_.store(tokPerS, std::memory_order_relaxed);
    }
}

void ServerTelemetryCollector::AtomicMax(std::atomic<uint64_t>& target, uint64_t value) noexcept {
    uint64_t current = target.load(std::memory_order_relaxed);
    while (value > current && !target.compare_exchange_weak(current, value, std::memory_order_relaxed)) {}
}

void ServerTelemetryCollector::ObserveTransport(size_t pending, size_t handoff, bool paused) noexcept {
    AtomicMax(peakPending_, static_cast<uint64_t>(pending));
    AtomicMax(peakHandoff_, static_cast<uint64_t>(handoff));
    if (paused) pauseTicks_.fetch_add(1, std::memory_order_relaxed);
}

std::vector<std::string> ServerTelemetryCollector::BuildEffectiveL0LuidOrderLocked(
    const std::vector<std::string>& workerLogSources) const {
    std::vector<std::string> ordered;
    auto appendUnique = [&](const std::string& luid) {
        if (luid.empty()) return;
        const std::string key = LowerAsciiCopy(luid);
        const bool exists = std::any_of(ordered.begin(), ordered.end(),
            [&](const std::string& cur) { return LowerAsciiCopy(cur) == key; });
        if (!exists) ordered.push_back(luid);
    };
    if (!engineTelemetry_.l0IndexToLuid.empty()) {
        for (const auto& [idx, luid] : engineTelemetry_.l0IndexToLuid) {
            (void)idx;
            appendUnique(luid);
        }
    } else if (!workerLogSources.empty()) {
        for (const auto& src : workerLogSources) {
            const auto it = engineTelemetry_.workerSourceToLuid.find(src);
            if (it != engineTelemetry_.workerSourceToLuid.end()) appendUnique(it->second);
        }
    }
    for (const auto& luid : engineTelemetry_.knownL0Luids) {
        appendUnique(luid);
    }
    return ordered;
}

bool ServerTelemetryCollector::HasUserTelemetryGpuOverride() {
    return !aila::env::read_string("AILA_TELEMETRY_GPU_LUID", "").empty() ||
           !aila::env::read_string("AILA_TELEMETRY_GPU_NAME", "").empty();
}

int64_t ServerTelemetryCollector::NowUnixMs() noexcept {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
}

std::string ServerTelemetryCollector::ResolveLuidForSelectorLocked(std::string_view selector) const {
    if (selector.empty()) return {};
    size_t pos = selector.size();
    while (pos > 0 && selector[pos - 1] >= '0' && selector[pos - 1] <= '9') --pos;
    if (pos == selector.size()) return {};
    try {
        const int idx = std::stoi(std::string(selector.substr(pos)));
        const auto it = engineTelemetry_.l0IndexToLuid.find(idx);
        if (it != engineTelemetry_.l0IndexToLuid.end()) return it->second;
    } catch (...) {}
    return {};
}

std::vector<std::string> ServerTelemetryCollector::BuildPpDeviceLuidStringsLocked(
    const std::vector<std::string>& ppDevices) const {
    std::vector<std::string> out;
    out.reserve(ppDevices.size());
    for (size_t s = 0; s < ppDevices.size(); ++s) {
        const auto it = engineTelemetry_.ppStageLuids.find(static_cast<int>(s));
        if (it != engineTelemetry_.ppStageLuids.end()) {
            out.push_back(it->second);
        } else {
            out.push_back(ResolveLuidForSelectorLocked(ppDevices[s]));
        }
    }
    return out;
}

std::vector<std::string> ServerTelemetryCollector::BuildEffectiveL0LuidOrder(
    const std::vector<std::string>& workerLogSources) const {
    std::lock_guard<std::mutex> lock(telemetryMutex_);
    return BuildEffectiveL0LuidOrderLocked(workerLogSources);
}

std::string ServerTelemetryCollector::ResolveWorkerLuid(
    const std::string& workerLogSource,
    std::string_view deviceSelector) const {
    std::lock_guard<std::mutex> lock(telemetryMutex_);
    const auto it = engineTelemetry_.workerSourceToLuid.find(workerLogSource);
    if (it != engineTelemetry_.workerSourceToLuid.end()) return it->second;
    return ResolveLuidForSelectorLocked(deviceSelector);
}

std::vector<std::string> ServerTelemetryCollector::BuildPpDeviceLuidStrings(
    const std::vector<std::string>& ppDevices) const {
    std::lock_guard<std::mutex> lock(telemetryMutex_);
    return BuildPpDeviceLuidStringsLocked(ppDevices);
}

Json::Value ServerTelemetryCollector::BuildPpDeviceLuids(
    const std::vector<std::string>& ppDevices) const {
    const auto luids = BuildPpDeviceLuidStrings(ppDevices);
    Json::Value arr(Json::arrayValue);
    for (const auto& luid : luids) arr.append(luid);
    return arr;
}

EngineTelemetryState ServerTelemetryCollector::SnapshotEngineState() const {
    std::lock_guard<std::mutex> lock(telemetryMutex_);
    return engineTelemetry_;
}

RuntimeMemoryReportState ServerTelemetryCollector::SnapshotRuntimeMemory() const {
    std::lock_guard<std::mutex> lock(telemetryMutex_);
    return {memoryInfo_, memoryError_, memoryObservedAt_, memorySamples_,
            memoryBusySamples_, memoryFailures_, memorySamplingStopped_};
}

TransportMetricsSnapshot ServerTelemetryCollector::SnapshotTransportMetrics() const noexcept {
    return {peakPending_.load(std::memory_order_relaxed),
            peakHandoff_.load(std::memory_order_relaxed),
            pauseTicks_.load(std::memory_order_relaxed)};
}

std::optional<double> ServerTelemetryCollector::CurrentVramHitRate() const {
    std::lock_guard<std::mutex> lock(telemetryMutex_);
    return engineTelemetry_.vramHitRate;
}

bool ServerTelemetryCollector::HasActiveConsumerLeaseLocked(Clock::time_point now) const noexcept {
    return hasTelemetryConsumerLease_ && now < telemetryLeaseUntil_;
}

void ServerTelemetryCollector::ConfigureTelemetrySamplingForTest(
    std::chrono::milliseconds sampleInterval,
    std::chrono::milliseconds consumerLease,
    TelemetrySamplerHooks hooks) {
    std::lock_guard<std::mutex> lock(telemetryMutex_);
    if (sampleInterval > 0ms) telemetrySampleInterval_ = sampleInterval;
    if (consumerLease >= 0ms) telemetryConsumerLease_ = consumerLease;
    testSamplerHooks_ = std::move(hooks);
}

bool ServerTelemetryCollector::IsTelemetrySamplingPaused() const {
    std::lock_guard<std::mutex> lock(telemetryMutex_);
    return telemetrySamplingPaused_;
}

void ServerTelemetryCollector::StartTelemetrySampling(
    std::function<double()> liveDecodeProvider,
    std::function<std::vector<std::string>()> workerLogSourcesProvider,
    bool installGlobalLogObserver) {
    std::chrono::milliseconds sampleInterval = kDefaultTelemetrySampleInterval;
    TelemetrySamplerHooks customHooks;
    {
        std::lock_guard<std::mutex> lock(telemetryMutex_);
        if (!telemetrySamplingStopped_) return;
        telemetryStopRequested_ = false;
        telemetrySamplingStopped_ = false;
        telemetrySamplingPaused_ = false;
        logObserverInstalled_ = installGlobalLogObserver;
        sampleInterval = telemetrySampleInterval_;
        customHooks = testSamplerHooks_;
    }
    if (installGlobalLogObserver) {
        DefaultServerLog().SetObserver([this](const ServerLogEntry& entry) {
            ObserveLogLine(entry);
        });
    }
    // Prewarm process-global telemetry backends (Linux Level Zero Sysman) on the
    // caller thread before spawning background I/O or sampling threads.
    if (!customHooks.sample) {
        PrewarmSystemTelemetry();
    }
    telemetryThread_ = std::thread([this,
                                    sampleInterval,
                                    customHooks = std::move(customHooks),
                                    liveDecode = std::move(liveDecodeProvider),
                                    logSources = std::move(workerLogSourcesProvider)] {
        std::unique_ptr<SystemTelemetrySampler> ownedSampler;
        if (!customHooks.sample) {
            ownedSampler = std::make_unique<SystemTelemetrySampler>();
        }
        auto doSample = [&]() -> HardwareSnapshot {
            return customHooks.sample ? customHooks.sample() : ownedSampler->Sample();
        };
        auto doResetBaselines = [&]() {
            if (customHooks.resetBaselines) {
                customHooks.resetBaselines();
            } else if (ownedSampler) {
                ownedSampler->ResetBaselines();
            }
        };

        constexpr size_t kMaxHistory = 60;
        bool needResetBeforeSample = false;
        while (true) {
            if (needResetBeforeSample) {
                doResetBaselines();
                needResetBeforeSample = false;
            }
            const HardwareSnapshot hw = doSample();
            const double liveDecodeTps = liveDecode ? liveDecode() : 0.0;
            const std::vector<std::string> workerSources = logSources ? logSources() : std::vector<std::string>{};
            {
                std::unique_lock<std::mutex> lock(telemetryMutex_);
                if (telemetryStopRequested_) break;
                const HardwareSnapshot effectiveHw = FilterAndOrderHardwareGpus(
                    hw, BuildEffectiveL0LuidOrderLocked(workerSources), HasUserTelemetryGpuOverride());
                latestHardware_ = effectiveHw;
                if (configuredCpuThreads_ <= 0 && hw.cpuPhysicalCores > 0) {
                    configuredCpuThreads_ = std::clamp(hw.cpuPhysicalCores / 2, 1, 8);
                }
                TelemetryHistoryPoint pt;
                pt.decodeTps = liveDecodeTps;
                pt.prefillTps = pendingPrefillPeakTps_;
                pendingPrefillPeakTps_ = 0.0;
                pt.gpuLoadPct = effectiveHw.gpuLoadPct;
                uint64_t vramBytes = effectiveHw.vramUsedBytes;
                if (vramBytes == 0 && memoryInfo_ && memoryInfo_->usage) {
                    vramBytes = memoryInfo_->usage->deviceBytes;
                }
                pt.vramUsedGb = static_cast<double>(vramBytes) / double(1ULL << 30);
                pt.cpuPct = effectiveHw.cpuPct;
                pt.ramUsedGb = static_cast<double>(effectiveHw.ramUsedBytes) / double(1ULL << 30);
                pt.diskReadMbs = effectiveHw.diskReadMbS;
                pt.diskWriteMbs = effectiveHw.diskWriteMbS;
                if (telemetryHistory_.size() >= kMaxHistory) telemetryHistory_.pop_front();
                telemetryHistory_.push_back(pt);

                if (!HasActiveConsumerLeaseLocked(Clock::now())) {
                    telemetrySamplingPaused_ = true;
                    telemetryChanged_.wait(lock, [&] {
                        return telemetryStopRequested_ || HasActiveConsumerLeaseLocked(Clock::now());
                    });
                    telemetrySamplingPaused_ = false;
                    if (telemetryStopRequested_) break;
                    needResetBeforeSample = true;
                    continue;
                }

                if (telemetryChanged_.wait_for(lock, sampleInterval, [&] { return telemetryStopRequested_; })) {
                    break;
                }
                if (!HasActiveConsumerLeaseLocked(Clock::now())) {
                    telemetrySamplingPaused_ = true;
                    telemetryChanged_.wait(lock, [&] {
                        return telemetryStopRequested_ || HasActiveConsumerLeaseLocked(Clock::now());
                    });
                    telemetrySamplingPaused_ = false;
                    if (telemetryStopRequested_) break;
                    needResetBeforeSample = true;
                }
            }
        }
        std::lock_guard<std::mutex> lock(telemetryMutex_);
        telemetrySamplingPaused_ = false;
        telemetrySamplingStopped_ = true;
    });
}

void ServerTelemetryCollector::StopTelemetrySampling() {
    bool clearObserver = false;
    {
        std::lock_guard<std::mutex> lock(telemetryMutex_);
        telemetryStopRequested_ = true;
        clearObserver = logObserverInstalled_;
        logObserverInstalled_ = false;
    }
    if (clearObserver) {
        DefaultServerLog().SetObserver({});
    }
    telemetryChanged_.notify_all();
    if (telemetryThread_.joinable()) telemetryThread_.join();
}

void ServerTelemetryCollector::StartMemorySampling(
    std::chrono::milliseconds interval,
    uint64_t expectedDevLimit,
    uint64_t expectedPinnedLimit,
    std::function<std::vector<std::shared_ptr<host::InferenceClient>>()> clientsProvider,
    std::function<void(const std::vector<WorkerMemorySampleResult>&)> onPerWorkerSample) {
    if (interval == 0ms || !clientsProvider) return;
    if (clientsProvider().empty()) return;
    {
        std::lock_guard<std::mutex> lock(telemetryMutex_);
        if (!memorySamplingStopped_) return;
        memoryStopRequested_ = false;
        memorySamplingStopped_ = false;
    }
    memoryThread_ = std::thread([this, interval, expectedDevLimit, expectedPinnedLimit,
                                 clientsProvider = std::move(clientsProvider),
                                 onPerWorkerSample = std::move(onPerWorkerSample)] {
        while (true) {
            {
                std::lock_guard<std::mutex> lock(telemetryMutex_);
                if (memoryStopRequested_) break;
            }
            const auto snapClients = clientsProvider();
            std::vector<WorkerMemorySampleResult> perWorker(snapClients.size());
            size_t deadWorkers = 0;
            for (size_t i = 0; i < snapClients.size(); ++i) {
                auto& c = snapClients[i];
                auto& out = perWorker[i];
                if (!c) { out.dead = true; ++deadWorkers; continue; }
                try {
                    out.info = c->QueryMemory(1s);
                    if (out.info->usage &&
                        (out.info->usage->deviceLimitBytes != expectedDevLimit ||
                         out.info->usage->pinnedHostLimitBytes != expectedPinnedLimit)) {
                        out.info.reset();
                        out.error = "limit_mismatch";
                    }
                } catch (const host::InferenceClientError& failure) {
                    out.error = failure.Code() == host::ClientErrorCode::Timeout ? "timeout" : "query_failed";
                    out.errorDetail = failure.what();
                    out.dead = (failure.Code() == host::ClientErrorCode::Closed);
                } catch (const std::exception& failure) {
                    out.error = "query_failed";
                    out.errorDetail = failure.what();
                } catch (...) {
                    out.error = "query_failed";
                }
                const auto status = c->Snapshot().status;
                if (status == wire::DomainStatus::Closed || status == wire::DomainStatus::Faulted) {
                    out.dead = true;
                }
                if (out.dead) ++deadWorkers;
            }

            std::optional<wire::RuntimeMemoryInfo> aggSample;
            const char* aggError = nullptr;
            bool anyBusy = false;
            bool anyUninitialized = false;
            bool anyUsage = false;
            wire::RuntimeMemoryInfo combined{};
            wire::RuntimeMemoryUsage sumUsage{};
            for (const auto& s : perWorker) {
                if (s.info) {
                    if (s.info->state == wire::RuntimeMemoryState::Busy) anyBusy = true;
                    else if (s.info->state == wire::RuntimeMemoryState::Uninitialized) anyUninitialized = true;
                    if (s.info->usage) {
                        anyUsage = true;
                        sumUsage.deviceBytes += s.info->usage->deviceBytes;
                        sumUsage.peakDeviceBytes += s.info->usage->peakDeviceBytes;
                        sumUsage.pinnedHostBytes += s.info->usage->pinnedHostBytes;
                        sumUsage.peakPinnedHostBytes += s.info->usage->peakPinnedHostBytes;
                        sumUsage.deviceAllocations += s.info->usage->deviceAllocations;
                        sumUsage.pinnedHostAllocations += s.info->usage->pinnedHostAllocations;
                        sumUsage.deviceLimitBytes += s.info->usage->deviceLimitBytes;
                        sumUsage.pinnedHostLimitBytes += s.info->usage->pinnedHostLimitBytes;
                    }
                } else if (s.error && !aggError) {
                    aggError = s.error;
                }
            }
            if (anyBusy && !aggError) {
                combined.state = wire::RuntimeMemoryState::Busy;
                aggSample = combined;
            } else if (anyUsage) {
                combined.state = wire::RuntimeMemoryState::Ready;
                combined.usage = sumUsage;
                aggSample = combined;
            } else if (anyUninitialized && !aggError) {
                combined.state = wire::RuntimeMemoryState::Uninitialized;
                aggSample = combined;
            }

            if (onPerWorkerSample) {
                onPerWorkerSample(perWorker);
            }

            std::unique_lock<std::mutex> lock(telemetryMutex_);
            memoryObservedAt_ = Clock::now();
            memoryInfo_ = std::move(aggSample);
            memoryError_ = memoryInfo_ ? nullptr : aggError;
            ++memorySamples_;
            if (memoryError_) {
                ++memoryFailures_;
            } else if (memoryInfo_ && memoryInfo_->state == wire::RuntimeMemoryState::Busy) {
                ++memoryBusySamples_;
            }
            if (deadWorkers == perWorker.size() && !perWorker.empty()) {
                break;
            }
            if (memoryChanged_.wait_for(lock, interval, [&] { return memoryStopRequested_; })) break;
        }
        std::lock_guard<std::mutex> lock(telemetryMutex_);
        memorySamplingStopped_ = true;
    });
}

void ServerTelemetryCollector::StopMemorySampling() {
    {
        std::lock_guard<std::mutex> lock(telemetryMutex_);
        memoryStopRequested_ = true;
    }
    memoryChanged_.notify_all();
    if (memoryThread_.joinable()) memoryThread_.join();
}

void ServerTelemetryCollector::PopulateSnapshot(
    TelemetrySnapshot& snap,
    const std::vector<std::string>& workerLogSources,
    const std::vector<std::string>& ppDevices,
    uint64_t fallbackUsmDeviceBytes) const {
    snap.lastDecodeSnap = lastDecodeTokPerS_.load(std::memory_order_relaxed);
    snap.totalTokensGenerated = totalTokensGenerated_.load(std::memory_order_relaxed);
    snap.timestampMs = NowUnixMs();

    // Hold telemetryMutex_ strictly while copying plain C++ state; all JSON
    // construction happens in SerializeTelemetrySnapshot() after the lock is released.
    bool shouldNotifySampler = false;
    {
        std::lock_guard<std::mutex> lock(telemetryMutex_);
        const auto now = Clock::now();
        if (telemetryConsumerLease_ > 0ms) {
            const auto leaseUntil = now + telemetryConsumerLease_;
            if (!hasTelemetryConsumerLease_ || leaseUntil > telemetryLeaseUntil_) {
                telemetryLeaseUntil_ = leaseUntil;
                hasTelemetryConsumerLease_ = true;
            }
            shouldNotifySampler = telemetrySamplingPaused_;
        }
        snap.uptimeS = std::chrono::duration_cast<std::chrono::seconds>(now - startedAt_).count();
        if (snap.ppEnabled) {
            snap.ppDeviceLuids = BuildPpDeviceLuidStringsLocked(ppDevices);
        }
        snap.lastPrefillTokPerS = lastPrefillTokPerS_;
        snap.lastTtftMs = lastTtftMs_;
        snap.lastPromptTokens = lastPromptTokens_;
        snap.lastCachedTokens = lastCachedTokens_;
        snap.latestHardware = latestHardware_;
        snap.effectiveL0LuidOrder = BuildEffectiveL0LuidOrderLocked(workerLogSources);
        snap.hasUserTelemetryGpuOverride = HasUserTelemetryGpuOverride();
        if (memoryInfo_ && memoryInfo_->usage) {
            snap.usmDevice = memoryInfo_->usage->deviceBytes;
        } else {
            snap.usmDevice = fallbackUsmDeviceBytes;
        }
        snap.configuredCpuThreads = configuredCpuThreads_;
        snap.engineTelemetry = engineTelemetry_;
        snap.history.assign(telemetryHistory_.begin(), telemetryHistory_.end());

        for (auto& ws : snap.workers) {
            if (ws.index < workerLogSources.size()) {
                const auto it = engineTelemetry_.workerSourceToLuid.find(workerLogSources[ws.index]);
                if (it != engineTelemetry_.workerSourceToLuid.end()) {
                    ws.deviceLuid = it->second;
                    continue;
                }
            }
            ws.deviceLuid = ResolveLuidForSelectorLocked(ws.deviceSelector);
        }
    }
    if (shouldNotifySampler) {
        telemetryChanged_.notify_all();
    }
}

Json::Value ServerTelemetryCollector::SerializeTelemetrySnapshot(const TelemetrySnapshot& snap) {
    Json::Value root(Json::objectValue);
    root["timestamp_ms"] = Json::Int64(snap.timestampMs);
    root["uptime_s"] = Json::Int64(snap.uptimeS);

    auto& mdl = root["model"];
    mdl["id"] = snap.modelId;
    mdl["backend"] = snap.backend;
    mdl["kv_type"] = snap.kvType;
    mdl["context_tokens"] = snap.maxContextTokens;
    mdl["max_sessions"] = snap.totalMaxSessions;
    mdl["per_worker_sessions"] = snap.perWorkerSessions;
    mdl["dp_size"] = Json::UInt64(snap.dpSize);
    mdl["pp_mode"] = snap.ppEnabled;
    if (snap.ppEnabled) {
        mdl["pp_stages"] = Json::UInt64(snap.ppDevices.size());
        Json::Value ppArr(Json::arrayValue);
        for (const auto& dev : snap.ppDevices) ppArr.append(dev);
        mdl["pp_devices"] = std::move(ppArr);
        Json::Value ppLuidArr(Json::arrayValue);
        for (const auto& luid : snap.ppDeviceLuids) ppLuidArr.append(luid);
        mdl["pp_device_luids"] = std::move(ppLuidArr);
        if (!snap.ppStageLayers.empty()) mdl["pp_stage_layers"] = snap.ppStageLayers;
    }
    mdl["pd_mode"] = snap.pdMode;
    if (snap.pdMode) {
        mdl["prefill_workers"] = Json::UInt64(snap.prefillWorkers);
        mdl["decode_workers"] = Json::UInt64(snap.decodeWorkers);
        mdl["healthy_prefill_workers"] = Json::UInt64(snap.healthyPrefillWorkers);
        mdl["healthy_decode_workers"] = Json::UInt64(snap.healthyDecodeWorkers);
        mdl["pd_min_prefill_tokens"] = Json::UInt64(snap.pdMinPrefillTokens);
        mdl["pd_routed_requests"] = Json::UInt64(snap.pdRouted);
        mdl["pd_bypassed_requests"] = Json::UInt64(snap.pdBypassed);
        mdl["pd_fallback_requests"] = Json::UInt64(snap.pdFallback);
        mdl["pd_last_transfer_bytes"] = Json::UInt64(snap.pdLastTransferBytes);
        mdl["pd_last_transfer_ms"] = snap.pdLastTransferMs;
    }
    mdl["max_decode_batch_size"] = snap.maxDecodeBatchSize;
    mdl["prefill_chunk_size"] = snap.prefillChunkSize;
    mdl["host"] = snap.host;
    mdl["port"] = Json::UInt(snap.port);

    uint64_t activeRunning = 0;
    uint64_t activeTokens = 0;
    uint64_t activePrompt = 0;
    uint64_t activeCached = 0;
    uint64_t activeMaxNew = 0;
    double liveDecodeTps = 0.0;
    double activePrefillTps = 0.0;
    bool anyReading = false;
    bool anyGenerating = false;
    uint64_t maxContextUsed = 0;
    uint64_t lockedSessions = 0;

    Json::Value slotsArr(Json::arrayValue);
    uint32_t slotNum = 1;
    for (const auto& a : snap.activeSlots) {
        ++activeRunning;
        if (a.hasFirstToken) anyGenerating = true;
        else anyReading = true;
        activeTokens += a.liveTokens;
        activePrompt += a.promptTokens;
        activeCached += a.cachedPromptTokens;
        activeMaxNew += a.maxNewTokens;
        liveDecodeTps += a.liveDecodeTps;
        if (a.prefillTokPerS > 0.0) activePrefillTps = a.prefillTokPerS;
        const uint64_t ctxUsed = a.promptTokens + a.liveTokens;
        maxContextUsed = std::max(maxContextUsed, ctxUsed);

        Json::Value s(Json::objectValue);
        if (a.sessionLocked) ++lockedSessions;
        s["slot"] = Json::UInt(slotNum++);
        if (a.workerIndex) s["worker_index"] = Json::UInt64(*a.workerIndex);
        s["state"] = a.hasFirstToken ? "generating" : "reading";
        s["request_id"] = a.requestId;
        s["session_id"] = Json::UInt64(a.sessionId);
        s["locked"] = a.sessionLocked;
        s["mode"] = "chat";
        s["live_tok_per_s"] = a.liveDecodeTps;
        s["last_tok_per_s"] = a.hasFirstToken ? a.liveDecodeTps : snap.lastDecodeSnap;
        s["output_tokens"] = Json::UInt64(a.liveTokens);
        s["max_new_tokens"] = Json::UInt64(a.maxNewTokens);
        s["prompt_tokens"] = Json::UInt64(a.promptTokens);
        s["cached_tokens"] = Json::UInt64(a.cachedPromptTokens);
        s["context_used"] = Json::UInt64(ctxUsed);
        s["context_capacity"] = snap.maxContextTokens;
        s["cache_hit_pct"] = a.promptTokens > 0
            ? (100.0 * static_cast<double>(a.cachedPromptTokens) / static_cast<double>(a.promptTokens))
            : 0.0;
        s["prefill_tok_per_s"] = a.prefillTokPerS;
        s["ttft_ms"] = a.ttftMs;
        s["elapsed_ms"] = Json::Int64(a.elapsedMs);
        slotsArr.append(std::move(s));
    }

    for (const auto& cs : snap.cachedSlots) {
        if (slotNum > snap.totalSlotCap) break;
        maxContextUsed = std::max(maxContextUsed, cs.ctxUsed);
        Json::Value s(Json::objectValue);
        if (cs.locked) ++lockedSessions;
        s["slot"] = Json::UInt(slotNum++);
        if (snap.workerCount > 1) s["worker_index"] = Json::UInt64(cs.workerIndex);
        s["state"] = "idle";
        s["request_id"] = "";
        s["session_id"] = Json::UInt64(cs.sessionId);
        s["locked"] = cs.locked;
        s["mode"] = "cached";
        s["live_tok_per_s"] = 0.0;
        s["last_tok_per_s"] = snap.lastDecodeSnap;
        s["output_tokens"] = Json::UInt64(0);
        s["max_new_tokens"] = Json::UInt64(snap.maxNewTokens);
        s["prompt_tokens"] = Json::UInt64(cs.ctxUsed);
        s["cached_tokens"] = Json::UInt64(cs.ctxUsed);
        s["context_used"] = Json::UInt64(cs.ctxUsed);
        s["context_capacity"] = snap.maxContextTokens;
        s["cache_hit_pct"] = cs.ctxUsed > 0 ? 100.0 : 0.0;
        s["prefill_tok_per_s"] = snap.lastPrefillTokPerS;
        s["ttft_ms"] = snap.lastTtftMs;
        s["elapsed_ms"] = Json::Int64(0);
        slotsArr.append(std::move(s));
    }
    while (slotNum <= snap.totalSlotCap) {
        Json::Value s(Json::objectValue);
        s["slot"] = Json::UInt(slotNum++);
        s["state"] = "idle";
        s["request_id"] = "";
        s["session_id"] = Json::UInt64(0);
        s["locked"] = false;
        s["mode"] = "idle";
        s["live_tok_per_s"] = 0.0;
        s["last_tok_per_s"] = 0.0;
        s["output_tokens"] = Json::UInt64(0);
        s["max_new_tokens"] = Json::UInt64(snap.maxNewTokens);
        s["prompt_tokens"] = Json::UInt64(0);
        s["cached_tokens"] = Json::UInt64(0);
        s["context_used"] = Json::UInt64(0);
        s["context_capacity"] = snap.maxContextTokens;
        s["cache_hit_pct"] = 0.0;
        s["prefill_tok_per_s"] = 0.0;
        s["ttft_ms"] = 0.0;
        s["elapsed_ms"] = Json::Int64(0);
        slotsArr.append(std::move(s));
    }

    std::string modelState = "idle";
    std::string phase = "idle";
    if (snap.initFailed) {
        modelState = "error";
    } else if (!snap.isReady) {
        modelState = "initializing";
        phase = snap.initStage;
    } else if (anyGenerating) {
        modelState = "generating";
        phase = "generating";
    } else if (anyReading) {
        modelState = "reading";
        phase = "prefilling";
    }

    auto& st = root["state"];
    st["model_state"] = modelState;
    st["phase"] = phase;
    st["active_requests"] = Json::UInt64(activeRunning);
    st["queued_requests"] = Json::UInt64(0);
    st["active_tokens_generated"] = Json::UInt64(activeTokens);
    st["active_prompt_tokens"] = Json::UInt64(activePrompt);
    st["active_cached_tokens"] = Json::UInt64(activeCached);
    st["active_max_new_tokens"] = Json::UInt64(activeMaxNew);
    st["active_progress_pct"] = (activeMaxNew > 0 && activeTokens > 0)
        ? std::min(100.0, 100.0 * static_cast<double>(activeTokens) / static_cast<double>(activeMaxNew))
        : 0.0;
    st["error_message"] = snap.initFailed ? snap.initDetail : "";

    auto& spd = root["speed"];
    spd["decode_tok_per_s"] = liveDecodeTps;
    spd["last_decode_tok_per_s"] = snap.lastDecodeSnap;
    spd["prefill_tok_per_s"] = (activePrefillTps > 0.0) ? activePrefillTps : snap.lastPrefillTokPerS;
    spd["last_ttft_ms"] = snap.lastTtftMs;
    spd["last_prompt_tokens"] = Json::UInt64(snap.lastPromptTokens);
    spd["last_cached_tokens"] = Json::UInt64(snap.lastCachedTokens);
    spd["total_requests_served"] = Json::UInt64(snap.totalRequestsServed);
    spd["total_tokens_generated"] = Json::UInt64(snap.totalTokensGenerated);

    const HardwareSnapshot effectiveHardware = FilterAndOrderHardwareGpus(
        snap.latestHardware, snap.effectiveL0LuidOrder, snap.hasUserTelemetryGpuOverride);
    auto& hw = root["hardware"];
    hw["gpu_name"] = effectiveHardware.gpuName;
    hw["gpu_load_pct"] = effectiveHardware.gpuLoadPct ? Json::Value(*effectiveHardware.gpuLoadPct) : Json::Value();
    hw["vram_used_bytes"] = Json::UInt64(effectiveHardware.vramUsedBytes > 0 ? effectiveHardware.vramUsedBytes : snap.usmDevice);
    hw["vram_budget_bytes"] = Json::UInt64(effectiveHardware.vramBudgetBytes);
    hw["vram_total_bytes"] = Json::UInt64(effectiveHardware.vramTotalBytes);
    hw["usm_device_bytes"] = Json::UInt64(snap.usmDevice);
    hw["cpu_pct"] = effectiveHardware.cpuPct;
    hw["cpu_physical_cores"] = effectiveHardware.cpuPhysicalCores;
    hw["cpu_logical_cores"] = effectiveHardware.cpuLogicalCores;
    hw["cpu_configured_threads"] = snap.configuredCpuThreads;
    hw["ram_used_bytes"] = Json::UInt64(effectiveHardware.ramUsedBytes);
    hw["ram_total_bytes"] = Json::UInt64(effectiveHardware.ramTotalBytes);
    hw["ram_avail_bytes"] = Json::UInt64(effectiveHardware.ramAvailBytes);
    hw["disk_read_mb_s"] = effectiveHardware.diskReadMbS ? Json::Value(*effectiveHardware.diskReadMbS) : Json::Value();
    hw["disk_write_mb_s"] = effectiveHardware.diskWriteMbS ? Json::Value(*effectiveHardware.diskWriteMbS) : Json::Value();
    hw["gpu_count"] = Json::UInt64(effectiveHardware.gpus.size());
    Json::Value gpusArr(Json::arrayValue);
    for (const auto& gpu : effectiveHardware.gpus) {
        Json::Value gj(Json::objectValue);
        gj["index"] = Json::UInt(gpu.index);
        gj["name"] = gpu.name;
        gj["luid"] = gpu.luidText;
        gj["load_pct"] = gpu.loadPct ? Json::Value(*gpu.loadPct) : Json::Value();
        gj["vram_used_bytes"] = Json::UInt64(gpu.vramUsedBytes);
        gj["vram_budget_bytes"] = Json::UInt64(gpu.vramBudgetBytes);
        gj["vram_total_bytes"] = Json::UInt64(gpu.vramTotalBytes);
        gpusArr.append(std::move(gj));
    }
    hw["gpus"] = std::move(gpusArr);

    auto& eng = root["engine"];
    eng["is_moe"] = snap.engineTelemetry.isMoe;
    eng["experts_vram"] = Json::Int64(snap.engineTelemetry.expertsVram);
    eng["experts_ram"] = Json::Int64(snap.engineTelemetry.expertsRam);
    eng["experts_total"] = Json::Int64(snap.engineTelemetry.expertsTotal);
    eng["experts_ram_gib"] = snap.engineTelemetry.expertsRamGib;
    eng["vram_hit_rate"] = snap.engineTelemetry.vramHitRate ? Json::Value(*snap.engineTelemetry.vramHitRate) : Json::Value();
    eng["ple_host_ram"] = snap.engineTelemetry.pleHostRam;
    eng["ple_ram_gib"] = snap.engineTelemetry.pleRamGib;
    eng["mtp_enabled"] = snap.engineTelemetry.mtpEnabled;
    eng["mtp_width"] = snap.engineTelemetry.mtpWidth;
    eng["mtp_draft_slots"] = snap.engineTelemetry.mtpDraftSlots;
    eng["mtp_accept_rate"] = snap.engineTelemetry.mtpAcceptRate ? Json::Value(*snap.engineTelemetry.mtpAcceptRate) : Json::Value();
    eng["mtp_avg_window"] = snap.engineTelemetry.mtpAvgWindow ? Json::Value(*snap.engineTelemetry.mtpAvgWindow) : Json::Value();
    eng["dflash2_enabled"] = snap.engineTelemetry.dflash2Enabled;
    eng["dflash2_quant"] = snap.engineTelemetry.dflash2Quant;
    eng["dflash2_block_size"] = snap.engineTelemetry.dflash2BlockSize;
    eng["dflash2_codebooks_on_host"] = snap.engineTelemetry.dflash2CodebooksOnHost;
    eng["dflash2_draft_vram_mb"] = snap.engineTelemetry.dflash2DraftVramMb;
    eng["dflash2_session_kv_mb"] = snap.engineTelemetry.dflash2SessionKvMb;
    eng["layers"] = snap.engineTelemetry.layers;
    eng["linear_layers"] = snap.engineTelemetry.linearLayers;
    eng["prefix_cache_enabled"] = snap.reuseSessions;
    eng["prefix_cache_capacity"] = snap.reuseSessions ? snap.totalSlotCap : 0u;
    eng["prefix_cache_hits"] = Json::UInt64(snap.prefixHits);
    eng["prefix_cache_reused_tokens"] = Json::UInt64(snap.cachedPromptTokens);
    eng["prefix_cache_idle_sessions"] = Json::UInt64(snap.totalIdleCached);
    eng["prefix_cache_locked_sessions"] = Json::UInt64(lockedSessions);
    eng["context_used_tokens"] = Json::UInt64(maxContextUsed);
    eng["context_capacity_tokens"] = snap.maxContextTokens;

    root["slots"] = std::move(slotsArr);

    Json::Value workersArr(Json::arrayValue);
    for (const auto& ws : snap.workers) {
        Json::Value wj(Json::objectValue);
        wj["index"] = Json::UInt64(ws.index);
        wj["role"] = WorkerRoleName(ws.role);
        wj["device_selector"] = ws.deviceSelector;
        if (!ws.deviceLuid.empty()) wj["device_luid"] = ws.deviceLuid;
        wj["status"] = ws.status;
        wj["active_requests"] = Json::UInt64(ws.activeRequests);
        wj["max_sessions"] = ws.maxSessions;
        wj["cached_sessions"] = Json::UInt64(ws.cachedSessions);
        wj["prefix_hits"] = Json::UInt64(ws.prefixHits);
        wj["reused_tokens"] = Json::UInt64(ws.reusedTokens);
        wj["total_served"] = Json::UInt64(ws.totalServed);
        wj["total_failed"] = Json::UInt64(ws.totalFailed);
        wj["live_decode_tok_per_s"] = ws.liveDecodeTokPerS;
        wj["usm_device_bytes"] = Json::UInt64(ws.usmDeviceBytes);
        workersArr.append(std::move(wj));
    }
    root["workers"] = std::move(workersArr);

    auto& hist = root["history"];
    hist["interval_ms"] = 1000;
    Json::Value hDecode(Json::arrayValue), hPrefill(Json::arrayValue), hGpu(Json::arrayValue);
    Json::Value hVram(Json::arrayValue), hCpu(Json::arrayValue), hRam(Json::arrayValue);
    Json::Value hDiskR(Json::arrayValue), hDiskW(Json::arrayValue);
    for (const auto& pt : snap.history) {
        hDecode.append(pt.decodeTps);
        hPrefill.append(pt.prefillTps);
        hGpu.append(pt.gpuLoadPct ? Json::Value(*pt.gpuLoadPct) : Json::Value());
        hVram.append(pt.vramUsedGb);
        hCpu.append(pt.cpuPct);
        hRam.append(pt.ramUsedGb);
        hDiskR.append(pt.diskReadMbs ? Json::Value(*pt.diskReadMbs) : Json::Value());
        hDiskW.append(pt.diskWriteMbs ? Json::Value(*pt.diskWriteMbs) : Json::Value());
    }
    hist["decode_tps"] = std::move(hDecode);
    hist["prefill_tps"] = std::move(hPrefill);
    hist["gpu_load_pct"] = std::move(hGpu);
    hist["vram_used_gb"] = std::move(hVram);
    hist["cpu_pct"] = std::move(hCpu);
    hist["ram_used_gb"] = std::move(hRam);
    hist["disk_read_mbs"] = std::move(hDiskR);
    hist["disk_write_mbs"] = std::move(hDiskW);

    Json::Value recArr(Json::arrayValue);
    for (const auto& rec : snap.recentReversed) {
        recArr.append(rec.ToJson());
    }
    root["recent_requests"] = std::move(recArr);

    if (snap.latestLog) {
        auto& lg = root["latest_log"];
        lg["seq"] = Json::UInt64(snap.latestLog->seq);
        lg["timestamp"] = snap.latestLog->timestamp;
        lg["level"] = snap.latestLog->level;
        lg["source"] = snap.latestLog->source;
        lg["message"] = snap.latestLog->message;
    } else {
        root["latest_log"] = Json::Value();
    }
    return root;
}

} // namespace aila::server
