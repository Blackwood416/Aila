#include "server/TuiDashboard.hpp"
#include "server/TuiInternal.hpp"

#include <json/json.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace aila::server::tui {
namespace {
using namespace detail;

std::string JsonToDisplayString(const Json::Value& v) {
    if (v.isNull()) return "null";
    if (v.isBool()) return v.asBool() ? "true" : "false";
    if (v.isString()) return SanitizeTuiText(v.asString());
    if (v.isInt64()) return std::to_string(v.asInt64());
    if (v.isUInt64()) return std::to_string(v.asUInt64());
    if (v.isDouble()) return FmtDouble(v.asDouble(), 2);
    if (v.isObject() || v.isArray()) return "(" + std::to_string(v.size()) + " entries)";
    return {};
}

} // namespace

bool ParseTelemetryJson(const Json::Value& root, TuiSnapshot& out) {
    if (!root.isObject()) return false;
    out.connected = true;
    out.isDemo = false;
    out.timestampMs = root.get("timestamp_ms", Json::Int64(0)).asInt64();
    out.uptimeS = root.get("uptime_s", Json::Int64(0)).asInt64();

    if (const auto& m = root["model"]; m.isObject()) {
        out.modelId = SanitizeTuiText(m.get("id", out.modelId).asString());
        out.backend = SanitizeTuiText(m.get("backend", out.backend).asString());
        out.kvType = SanitizeTuiText(m.get("kv_type", out.kvType).asString());
        out.contextTokens = m.get("context_tokens", out.contextTokens).asUInt();
        out.maxSessions = m.get("max_sessions", out.maxSessions).asUInt();
        out.dpSize = m.get("dp_size", out.dpSize).asUInt();
        out.ppMode = m.get("pp_mode", false).asBool();
        out.ppStages = m.get("pp_stages", 0u).asUInt();
        out.ppDevices.clear();
        if (const auto& ppd = m["pp_devices"]; ppd.isArray()) {
            for (const auto& item : ppd) {
                if (item.isString()) out.ppDevices.push_back(SanitizeTuiText(item.asString()));
            }
        }
        out.ppStageLayers = SanitizeTuiText(m.get("pp_stage_layers", "").asString());
        out.pdMode = m.get("pd_mode", false).asBool();
        out.prefillWorkers = m.get("prefill_workers", 0u).asUInt();
        out.decodeWorkers = m.get("decode_workers", 0u).asUInt();
        out.healthyPrefillWorkers = m.get("healthy_prefill_workers", 0u).asUInt();
        out.healthyDecodeWorkers = m.get("healthy_decode_workers", 0u).asUInt();
        out.pdRoutedRequests = m.get("pd_routed_requests", Json::UInt64(0)).asUInt64();
        out.pdBypassedRequests = m.get("pd_bypassed_requests", Json::UInt64(0)).asUInt64();
        out.pdFallbackRequests = m.get("pd_fallback_requests", Json::UInt64(0)).asUInt64();
        out.pdLastTransferBytes = m.get("pd_last_transfer_bytes", Json::UInt64(0)).asUInt64();
        out.pdLastTransferMs = m.get("pd_last_transfer_ms", 0.0).asDouble();
        out.maxDecodeBatchSize = m.get("max_decode_batch_size", out.maxDecodeBatchSize).asUInt();
        out.prefillChunkSize = m.get("prefill_chunk_size", out.prefillChunkSize).asUInt();
        out.host = SanitizeTuiText(m.get("host", out.host).asString());
        out.port = static_cast<uint16_t>(m.get("port", Json::UInt(out.port)).asUInt());
        out.endpointLabel = out.host + ":" + std::to_string(out.port);
    }

    if (const auto& st = root["state"]; st.isObject()) {
        out.modelState = SanitizeTuiText(st.get("model_state", "idle").asString());
        out.phase = SanitizeTuiText(st.get("phase", "idle").asString());
        out.activeRequests = st.get("active_requests", Json::UInt64(0)).asUInt64();
        out.queuedRequests = st.get("queued_requests", Json::UInt64(0)).asUInt64();
        out.activeTokensGenerated = st.get("active_tokens_generated", Json::UInt64(0)).asUInt64();
        out.activePromptTokens = st.get("active_prompt_tokens", Json::UInt64(0)).asUInt64();
        out.activeCachedTokens = st.get("active_cached_tokens", Json::UInt64(0)).asUInt64();
        out.activeMaxNewTokens = st.get("active_max_new_tokens", Json::UInt64(0)).asUInt64();
        out.activeProgressPct = st.get("active_progress_pct", 0.0).asDouble();
        out.errorMessage = SanitizeTuiText(st.get("error_message", "").asString());
    }

    if (const auto& sp = root["speed"]; sp.isObject()) {
        out.decodeTokPerS = sp.get("decode_tok_per_s", 0.0).asDouble();
        out.lastDecodeTokPerS = sp.get("last_decode_tok_per_s", 0.0).asDouble();
        out.prefillTokPerS = sp.get("prefill_tok_per_s", 0.0).asDouble();
        out.lastTtftMs = sp.get("last_ttft_ms", 0.0).asDouble();
        out.lastPromptTokens = sp.get("last_prompt_tokens", Json::UInt64(0)).asUInt64();
        out.lastCachedTokens = sp.get("last_cached_tokens", Json::UInt64(0)).asUInt64();
        out.totalRequestsServed = sp.get("total_requests_served", Json::UInt64(0)).asUInt64();
        out.totalTokensGenerated = sp.get("total_tokens_generated", Json::UInt64(0)).asUInt64();
    }

    if (const auto& hw = root["hardware"]; hw.isObject()) {
        out.gpuName = SanitizeTuiText(hw.get("gpu_name", out.gpuName).asString());
        out.hasGpuLoad = hw["gpu_load_pct"].isNumeric();
        out.gpuLoadPct = out.hasGpuLoad ? hw["gpu_load_pct"].asDouble() : 0.0;
        out.vramUsedBytes = hw.get("vram_used_bytes", Json::UInt64(0)).asUInt64();
        out.vramBudgetBytes = hw.get("vram_budget_bytes", Json::UInt64(0)).asUInt64();
        out.vramTotalBytes = hw.get("vram_total_bytes", Json::UInt64(0)).asUInt64();
        out.usmDeviceBytes = hw.get("usm_device_bytes", Json::UInt64(0)).asUInt64();
        out.cpuPct = hw.get("cpu_pct", 0.0).asDouble();
        out.cpuPhysicalCores = hw.get("cpu_physical_cores", 0u).asUInt();
        out.cpuLogicalCores = hw.get("cpu_logical_cores", 0u).asUInt();
        out.cpuConfiguredThreads = hw.get("cpu_configured_threads", 0u).asUInt();
        out.ramUsedBytes = hw.get("ram_used_bytes", Json::UInt64(0)).asUInt64();
        out.ramTotalBytes = hw.get("ram_total_bytes", Json::UInt64(0)).asUInt64();
        out.ramAvailBytes = hw.get("ram_avail_bytes", Json::UInt64(0)).asUInt64();
        out.hasDiskRead = hw["disk_read_mb_s"].isNumeric();
        out.diskReadMbS = out.hasDiskRead ? hw["disk_read_mb_s"].asDouble() : 0.0;
        out.hasDiskWrite = hw["disk_write_mb_s"].isNumeric();
        out.diskWriteMbS = out.hasDiskWrite ? hw["disk_write_mb_s"].asDouble() : 0.0;
        out.gpus.clear();
        if (const auto& ga = hw["gpus"]; ga.isArray()) {
            for (const auto& item : ga) {
                if (!item.isObject()) continue;
                TuiGpuInfo gi;
                gi.index = item.get("index", 0u).asUInt();
                gi.name = SanitizeTuiText(item.get("name", "").asString());
                gi.hasLoad = item["load_pct"].isNumeric();
                gi.loadPct = gi.hasLoad ? item["load_pct"].asDouble() : 0.0;
                gi.vramUsedBytes = item.get("vram_used_bytes", Json::UInt64(0)).asUInt64();
                gi.vramBudgetBytes = item.get("vram_budget_bytes", Json::UInt64(0)).asUInt64();
                gi.vramTotalBytes = item.get("vram_total_bytes", Json::UInt64(0)).asUInt64();
                out.gpus.push_back(std::move(gi));
            }
        }
    }

    if (const auto& eng = root["engine"]; eng.isObject()) {
        out.isMoe = eng.get("is_moe", false).asBool();
        out.expertsVram = eng.get("experts_vram", Json::Int64(0)).asInt64();
        out.expertsRam = eng.get("experts_ram", Json::Int64(0)).asInt64();
        out.expertsTotal = eng.get("experts_total", Json::Int64(0)).asInt64();
        out.expertsRamGib = eng.get("experts_ram_gib", 0.0).asDouble();
        out.hasVramHitRate = eng["vram_hit_rate"].isNumeric();
        out.vramHitRate = out.hasVramHitRate ? eng["vram_hit_rate"].asDouble() : 0.0;
        out.pleHostRam = eng.get("ple_host_ram", false).asBool();
        out.pleRamGib = eng.get("ple_ram_gib", 0.0).asDouble();
        out.mtpEnabled = eng.get("mtp_enabled", false).asBool();
        out.mtpWidth = eng.get("mtp_width", 0u).asUInt();
        out.mtpDraftSlots = eng.get("mtp_draft_slots", 0u).asUInt();
        if (eng.get("dflash2_enabled", false).asBool()) {
            const int dfBlock = eng.get("dflash2_block_size", 0).asInt();
            out.speculativeLabel = dfBlock > 0 ? ("DFlash 2 B=" + std::to_string(dfBlock)) : "DFlash 2";
        }
        out.hasMtpAcceptRate = eng["mtp_accept_rate"].isNumeric();
        out.mtpAcceptRate = out.hasMtpAcceptRate ? eng["mtp_accept_rate"].asDouble() : 0.0;
        out.hasMtpAvgWindow = eng["mtp_avg_window"].isNumeric();
        out.mtpAvgWindow = out.hasMtpAvgWindow ? eng["mtp_avg_window"].asDouble() : 0.0;
        out.layers = eng.get("layers", 0).asInt();
        out.linearLayers = eng.get("linear_layers", 0).asInt();
        out.prefixCacheEnabled = eng.get("prefix_cache_enabled", true).asBool();
        out.prefixCacheHits = eng.get("prefix_cache_hits", Json::UInt64(0)).asUInt64();
        out.prefixCacheReusedTokens = eng.get("prefix_cache_reused_tokens", Json::UInt64(0)).asUInt64();
        out.prefixCacheIdleSessions = eng.get("prefix_cache_idle_sessions", Json::UInt64(0)).asUInt64();
        out.contextUsedTokens = eng.get("context_used_tokens", Json::UInt64(0)).asUInt64();
        out.contextCapacityTokens = eng.get("context_capacity_tokens", Json::UInt64(0)).asUInt64();
    }

    auto readDoubleArr = [](const Json::Value& arr, std::vector<double>& dst) {
        dst.clear();
        if (!arr.isArray()) return;
        dst.reserve(arr.size());
        for (const auto& v : arr) {
            dst.push_back(v.isNumeric() ? v.asDouble() : 0.0);
        }
    };
    if (const auto& hist = root["history"]; hist.isObject()) {
        readDoubleArr(hist["decode_tps"], out.histDecodeTps);
        readDoubleArr(hist["prefill_tps"], out.histPrefillTps);
        readDoubleArr(hist["gpu_load_pct"], out.histGpuLoadPct);
        readDoubleArr(hist["vram_used_gb"], out.histVramUsedGb);
        readDoubleArr(hist["cpu_pct"], out.histCpuPct);
        readDoubleArr(hist["ram_used_gb"], out.histRamUsedGb);
    }

    out.workers.clear();
    if (const auto& workers = root["workers"]; workers.isArray()) {
        for (const auto& w : workers) {
            if (!w.isObject()) continue;
            TuiWorkerInfo wi;
            wi.index = w.get("index", 0u).asUInt();
            wi.role = SanitizeTuiText(w.get("role", "unified").asString());
            wi.deviceSelector = SanitizeTuiText(w.get("device_selector", "").asString());
            wi.status = SanitizeTuiText(w.get("status", "unknown").asString());
            wi.activeRequests = w.get("active_requests", Json::UInt64(0)).asUInt64();
            wi.maxSessions = w.get("max_sessions", 0u).asUInt();
            wi.cachedSessions = w.get("cached_sessions", Json::UInt64(0)).asUInt64();
            wi.prefixHits = w.get("prefix_hits", Json::UInt64(0)).asUInt64();
            wi.totalServed = w.get("total_served", Json::UInt64(0)).asUInt64();
            wi.totalFailed = w.get("total_failed", Json::UInt64(0)).asUInt64();
            wi.liveDecodeTokPerS = w.get("live_decode_tok_per_s", 0.0).asDouble();
            wi.usmDeviceBytes = w.get("usm_device_bytes", Json::UInt64(0)).asUInt64();
            out.workers.push_back(std::move(wi));
        }
    }

    out.slots.clear();
    if (const auto& slots = root["slots"]; slots.isArray()) {
        for (const auto& s : slots) {
            if (!s.isObject()) continue;
            TuiSlotInfo info;
            info.slot = s.get("slot", 0u).asUInt();
            if (s.isMember("worker_index") && s["worker_index"].isNumeric()) {
                info.workerIndex = s["worker_index"].asInt();
            }
            info.state = SanitizeTuiText(s.get("state", "idle").asString());
            info.requestId = SanitizeTuiText(s.get("request_id", "").asString());
            info.mode = SanitizeTuiText(s.get("mode", "idle").asString());
            info.liveTokPerS = s.get("live_tok_per_s", 0.0).asDouble();
            info.lastTokPerS = s.get("last_tok_per_s", 0.0).asDouble();
            info.outputTokens = s.get("output_tokens", Json::UInt64(0)).asUInt64();
            info.maxNewTokens = s.get("max_new_tokens", Json::UInt64(0)).asUInt64();
            info.promptTokens = s.get("prompt_tokens", Json::UInt64(0)).asUInt64();
            info.cachedTokens = s.get("cached_tokens", Json::UInt64(0)).asUInt64();
            info.contextUsed = s.get("context_used", Json::UInt64(0)).asUInt64();
            info.contextCapacity = s.get("context_capacity", Json::UInt64(0)).asUInt64();
            info.cacheHitPct = s.get("cache_hit_pct", 0.0).asDouble();
            info.prefillTokPerS = s.get("prefill_tok_per_s", 0.0).asDouble();
            info.ttftMs = s.get("ttft_ms", 0.0).asDouble();
            info.elapsedMs = s.get("elapsed_ms", Json::Int64(0)).asInt64();
            out.slots.push_back(std::move(info));
        }
    }

    out.recentRequests.clear();
    if (const auto& recs = root["recent_requests"]; recs.isArray()) {
        for (const auto& r : recs) {
            if (!r.isObject()) continue;
            TuiRequestRecord rec;
            rec.id = SanitizeTuiText(r.get("id", "").asString());
            rec.status = SanitizeTuiText(r.get("status", "").asString());
            rec.finishReason = SanitizeTuiText(r.get("finish_reason", "").asString());
            rec.error = SanitizeTuiText(r.get("error", "").asString());
            rec.promptTokens = r.get("prompt_tokens", Json::UInt64(0)).asUInt64();
            rec.cachedPromptTokens = r.get("cached_prompt_tokens", Json::UInt64(0)).asUInt64();
            rec.generatedTokens = r.get("generated_tokens", Json::UInt64(0)).asUInt64();
            rec.ttftMs = r.get("ttft_ms", 0.0).asDouble();
            rec.durationMs = r.get("duration_ms", 0.0).asDouble();
            rec.prefillTokPerS = r.get("prefill_tok_per_s", 0.0).asDouble();
            rec.tokPerS = r.get("tok_per_s", 0.0).asDouble();
            rec.streamed = r.get("streamed", false).asBool();
            rec.unclosedThinking = r.get("unclosed_thinking", false).asBool();
            rec.stopByToken = r.get("stop_by_token", false).asBool();
            rec.stopTokenId = r.get("stop_token_id", -1).asInt();
            out.recentRequests.push_back(std::move(rec));
        }
    }

    out.runtime = TuiRuntimeLifecycleInfo{};
    if (const auto& rt = root["runtime"]; rt.isObject()) {
        out.runtime.available = true;
        out.runtime.state = SanitizeTuiText(rt.get("state", "active").asString());
        out.runtime.level = SanitizeTuiText(rt.get("level", "none").asString());
        out.runtime.autoResume = rt.get("auto_resume", true).asBool();
        out.runtime.leaseId = SanitizeTuiText(rt.get("lease_id", "").asString());
        out.runtime.reason = SanitizeTuiText(rt.get("reason", "").asString());
        out.runtime.leaseExpiresAtMs = rt.get("lease_expires_at_ms", Json::UInt64(0)).asUInt64();
        out.runtime.leaseRemainingMs = rt.get("lease_remaining_ms", Json::UInt64(0)).asUInt64();
        out.runtime.suspendedAtMs = rt.get("suspended_at_ms", Json::UInt64(0)).asUInt64();
        out.runtime.preservedSessions = rt.get("preserved_sessions", Json::UInt64(0)).asUInt64();
        out.runtime.lastRestoredSessions = rt.get("last_restored_sessions", Json::UInt64(0)).asUInt64();
        out.runtime.exportedBytes = rt.get("exported_bytes", Json::UInt64(0)).asUInt64();
        out.runtime.vramBeforeBytes = rt.get("vram_before_bytes", Json::UInt64(0)).asUInt64();
        out.runtime.vramAfterBytes = rt.get("vram_after_bytes", Json::UInt64(0)).asUInt64();
        out.runtime.vramReclaimedBytes = rt.get("vram_reclaimed_bytes", Json::UInt64(0)).asUInt64();
        out.runtime.yieldCount = rt.get("yield_count", Json::UInt64(0)).asUInt64();
        out.runtime.resumeCount = rt.get("resume_count", Json::UInt64(0)).asUInt64();
        out.runtime.lastError = SanitizeTuiText(rt.get("last_error", "").asString());
    }

    out.stateCache = TuiStateCacheInfo{};
    if (const auto& sc = root["state_cache"]; sc.isObject()) {
        out.stateCache.available = true;
        out.stateCache.enabled = sc.get("enabled", false).asBool();
        out.stateCache.ramEnabled = sc.get("ram_enabled", false).asBool();
        out.stateCache.diskEnabled = sc.get("disk_enabled", false).asBool();
        out.stateCache.ramMaxBytes = sc.get("ram_max_bytes", Json::UInt64(0)).asUInt64();
        out.stateCache.ramUsedBytes = sc.get("ram_used_bytes", Json::UInt64(0)).asUInt64();
        out.stateCache.ramEntries = sc.get("ram_entries", Json::UInt64(0)).asUInt64();
        out.stateCache.diskMaxBytes = sc.get("disk_max_bytes", Json::UInt64(0)).asUInt64();
        out.stateCache.diskUsedBytes = sc.get("disk_used_bytes", Json::UInt64(0)).asUInt64();
        out.stateCache.diskEntries = sc.get("disk_entries", Json::UInt64(0)).asUInt64();
        out.stateCache.diskMinTokens = sc.get("disk_min_tokens", Json::UInt64(0)).asUInt64();
        out.stateCache.diskDir = SanitizeTuiText(sc.get("disk_dir", "").asString());
        out.stateCache.pinnedEntries = sc.get("pinned_entries", Json::UInt64(0)).asUInt64();
        out.stateCache.yieldPreservedEntries = sc.get("yield_preserved_entries", Json::UInt64(0)).asUInt64();
        out.stateCache.restoreHits = sc.get("restore_hits", Json::UInt64(0)).asUInt64();
        out.stateCache.partialRestoreHits = sc.get("partial_restore_hits", Json::UInt64(0)).asUInt64();
        out.stateCache.restoreMisses = sc.get("restore_misses", Json::UInt64(0)).asUInt64();
        out.stateCache.spillsStored = sc.get("spills_stored", Json::UInt64(0)).asUInt64();
        out.stateCache.directFileSpills = sc.get("direct_file_spills", Json::UInt64(0)).asUInt64();
        out.stateCache.ramEvictions = sc.get("ram_evictions", Json::UInt64(0)).asUInt64();
        out.stateCache.diskEvictions = sc.get("disk_evictions", Json::UInt64(0)).asUInt64();
        out.stateCache.checksumFailures = sc.get("checksum_failures", Json::UInt64(0)).asUInt64();
        out.stateCache.restoreFailures = sc.get("restore_failures", Json::UInt64(0)).asUInt64();
        out.stateCache.diskWrites = sc.get("disk_writes", Json::UInt64(0)).asUInt64();
        out.stateCache.diskReads = sc.get("disk_reads", Json::UInt64(0)).asUInt64();
        out.stateCache.diskPendingBytes = sc.get("disk_pending_bytes", Json::UInt64(0)).asUInt64();
        if (const auto& arr = sc["entries"]; arr.isArray()) {
            for (const auto& item : arr) {
                if (!item.isObject()) continue;
                TuiStateCacheEntry e;
                e.id = item.get("id", Json::UInt64(0)).asUInt64();
                e.tier = SanitizeTuiText(item.get("tier", "ram").asString());
                e.truncationMode = SanitizeTuiText(item.get("truncation_mode", "").asString());
                e.tokenCount = item.get("token_count", Json::UInt64(0)).asUInt64();
                e.byteSize = item.get("byte_size", Json::UInt64(0)).asUInt64();
                e.hitCount = item.get("hit_count", Json::UInt64(0)).asUInt64();
                e.pinned = item.get("pinned", false).asBool();
                e.yieldPreserved = item.get("yield_preserved", false).asBool();
                e.hasDraftState = item.get("has_draft_state", false).asBool();
                e.checkpointCount = item.get("checkpoint_count", Json::UInt64(0)).asUInt64();
                out.stateCache.entries.push_back(std::move(e));
            }
        }
    }
    return true;
}

bool ParseLogsJson(const Json::Value& root, std::vector<TuiLogEntry>& out, uint64_t* latestSeqOut) {
    if (!root.isObject() || !root["entries"].isArray()) return false;
    out.clear();
    if (latestSeqOut) *latestSeqOut = root.get("latest_seq", Json::UInt64(0)).asUInt64();
    for (const auto& e : root["entries"]) {
        if (!e.isObject()) continue;
        TuiLogEntry entry;
        entry.seq = e.get("seq", Json::UInt64(0)).asUInt64();
        entry.timestamp = SanitizeTuiText(e.get("timestamp", "").asString());
        entry.level = SanitizeTuiText(e.get("level", "info").asString());
        entry.source = SanitizeTuiText(e.get("source", "").asString());
        entry.message = SanitizeTuiText(e.get("message", "").asString());
        entry.numericLevel = e.get("numeric_level", 1).asInt();
        out.push_back(std::move(entry));
    }
    return true;
}

bool ParseConfigJson(const Json::Value& root, TuiConfigSnapshot& out) {
    if (!root.isObject()) return false;
    out.valid = true;
    out.restartPending = root.get("restart_pending", false).asBool();
    out.initializing = root.get("initializing", false).asBool();
    out.configPath = SanitizeTuiText(root.get("config_path", "").asString());
    out.items.clear();

    const auto& active = root["active"];
    const auto& saved = root["saved"];
    auto collectSection = [&](const char* sectionName) {
        if (!active.isObject() || !active[sectionName].isObject()) return;
        const auto& aSec = active[sectionName];
        const Json::Value emptyObj(Json::objectValue);
        const auto& sSec = (saved.isObject() && saved[sectionName].isObject()) ? saved[sectionName] : emptyObj;
        for (const auto& key : aSec.getMemberNames()) {
            TuiConfigItem item;
            item.section = sectionName;
            item.key = SanitizeTuiText(key);
            item.activeValue = JsonToDisplayString(aSec[key]);
            item.savedValue = sSec.isObject() && sSec.isMember(key) ? JsonToDisplayString(sSec[key]) : item.activeValue;
            item.differs = (item.activeValue != item.savedValue);
            out.items.push_back(std::move(item));
        }
    };
    collectSection("immediate");
    collectSection("restart_required");
    return true;
}

// ---------------------------------------------------------------------------
// Realistic Demo Telemetry Generator (for offline TUI tuning)
// ---------------------------------------------------------------------------
TuiSnapshot GenerateDemoSnapshot(uint64_t tick, TuiDemoScenario scenario) {
    TuiSnapshot s;
    s.connected = true;
    s.isDemo = true;
    s.endpointLabel = "127.0.0.1:8080";
    s.timestampMs = 1765280000000LL + static_cast<int64_t>(tick) * 250;
    s.uptimeS = 8078 + static_cast<int64_t>(tick / 4);

    s.modelId = "Qwen4-35B-A3B-BNB-NF4";
    s.backend = "qwen4exp_nf4";
    s.kvType = "bf16";
    s.contextTokens = 8192;
    s.maxSessions = 4;
    s.maxDecodeBatchSize = 1;
    s.prefillChunkSize = 8192;
    s.host = "127.0.0.1";
    s.port = 8080;

    s.gpuName = "Intel(R) Arc(TM) A770 Graphics";
    s.hasGpuLoad = true;
    s.vramTotalBytes = 16ULL * 1024ULL * 1024ULL * 1024ULL;
    s.vramBudgetBytes = 15489ULL * 1024ULL * 1024ULL;
    s.usmDeviceBytes = 13680ULL * 1024ULL * 1024ULL;
    s.vramUsedBytes = 14192ULL * 1024ULL * 1024ULL;
    s.cpuPhysicalCores = 18;
    s.cpuLogicalCores = 36;
    s.cpuConfiguredThreads = 8;
    s.ramTotalBytes = 64ULL * 1024ULL * 1024ULL * 1024ULL;
    s.ramUsedBytes = 19ULL * 1024ULL * 1024ULL * 1024ULL;
    s.ramAvailBytes = s.ramTotalBytes - s.ramUsedBytes;
    s.hasDiskRead = true;
    s.hasDiskWrite = true;
    s.diskReadMbS = 0.0;
    s.diskWriteMbS = 0.4;

    s.isMoe = true;
    s.expertsVram = 7224;
    s.expertsRam = 3016;
    s.expertsTotal = 10240;
    s.expertsRamGib = 4.58;
    s.hasVramHitRate = true;
    s.vramHitRate = 0.986;
    s.pleHostRam = false;
    s.pleRamGib = 0.0;
    s.speculativeLabel = "DFlash 2 Q2/nf4 (B=8, EAL=4.81)";
    s.layers = 40;
    s.linearLayers = 30;
    s.prefixCacheEnabled = true;
    s.prefixCacheHits = 42;
    s.prefixCacheReusedTokens = 89420;
    s.prefixCacheIdleSessions = 1;
    s.contextUsedTokens = 2176;
    s.contextCapacityTokens = 8192;

    const double wave = std::sin(static_cast<double>(tick) * 0.28);
    const double wave2 = std::cos(static_cast<double>(tick) * 0.19);

    s.totalRequestsServed = 128 + tick / 20;
    s.totalTokensGenerated = 48320 + tick * 6;
    s.lastTtftMs = 42.6;
    s.lastPromptTokens = 2048;
    s.lastCachedTokens = 1920;

    if (scenario == TuiDemoScenario::Generating) {
        s.modelState = "generating";
        s.phase = "generating";
        s.activeRequests = 1;
        s.decodeTokPerS = 122.4 + 4.8 * wave;
        s.lastDecodeTokPerS = s.decodeTokPerS;
        s.prefillTokPerS = 1842.0;
        s.gpuLoadPct = 96.0 + 3.0 * wave;
        s.cpuPct = 24.5 + 4.0 * wave2;
        s.activeTokensGenerated = 180 + (tick * 3) % 320;
        s.activePromptTokens = 2048;
        s.activeCachedTokens = 1920;
        s.activeMaxNewTokens = 512;
        s.activeProgressPct = static_cast<double>(s.activeTokensGenerated) * 100.0 / 512.0;
    } else if (scenario == TuiDemoScenario::Prefilling) {
        s.modelState = "reading";
        s.phase = "prefilling";
        s.activeRequests = 1;
        s.decodeTokPerS = 0.0;
        s.lastDecodeTokPerS = 124.2;
        s.prefillTokPerS = 2095.0 + 60.0 * wave;
        s.gpuLoadPct = 99.0;
        s.cpuPct = 36.0 + 5.0 * wave;
        s.diskReadMbS = 18.4;
        s.activePromptTokens = 8192;
        s.activeCachedTokens = 0;
        s.activeMaxNewTokens = 1024;
    } else if (scenario == TuiDemoScenario::Idle) {
        s.modelState = "idle";
        s.phase = "idle";
        s.activeRequests = 0;
        s.decodeTokPerS = 0.0;
        s.lastDecodeTokPerS = 126.9;
        s.prefillTokPerS = 1839.7;
        s.gpuLoadPct = 1.8 + 0.8 * wave;
        s.cpuPct = 3.2;
        s.vramUsedBytes = 13680ULL * 1024ULL * 1024ULL;
    } else {
        s.modelState = "error";
        s.phase = "error";
        s.activeRequests = 0;
        s.decodeTokPerS = 0.0;
        s.lastDecodeTokPerS = 95.6;
        s.prefillTokPerS = 1738.9;
        s.gpuLoadPct = 0.0;
        s.cpuPct = 12.0;
        s.vramUsedBytes = 15210ULL * 1024ULL * 1024ULL;
        s.errorMessage = "VRAM headroom below reserve (1790 MB); adaptive swap throttled";
    }

    // 60-point synthetic telemetry history
    for (int i = 0; i < 60; ++i) {
        const double t = static_cast<double>(i + static_cast<int>(tick));
        double d = 112.0 + 14.0 * std::sin(t * 0.22) + 5.0 * std::cos(t * 0.45);
        double p = 1750.0 + 280.0 * std::sin(t * 0.14);
        if (i > 48 && scenario == TuiDemoScenario::Idle) d = 0.0;
        if (i > 52 && scenario == TuiDemoScenario::Prefilling) {
            d = 0.0;
            p = 2120.0 + 40.0 * std::sin(t);
        }
        if (i > 50 && scenario == TuiDemoScenario::Alert) d = 18.0;
        s.histDecodeTps.push_back(std::max(0.0, d));
        s.histPrefillTps.push_back(std::max(0.0, p));
    }

    // 4 Slots
    {
        TuiSlotInfo s1;
        s1.slot = 1;
        if (scenario == TuiDemoScenario::Generating) {
            s1.state = "generating";
            s1.mode = "chat";
            s1.requestId = "chatcmpl-9c81a2-1";
            s1.outputTokens = s.activeTokensGenerated;
            s1.maxNewTokens = 512;
            s1.promptTokens = 2048;
            s1.cachedTokens = 1920;
            s1.contextUsed = s1.promptTokens + s1.outputTokens;
            s1.contextCapacity = s.contextTokens;
            s1.cacheHitPct = 93.8;
            s1.liveTokPerS = s.decodeTokPerS;
            s1.ttftMs = 42.6;
            s1.elapsedMs = 1480 + static_cast<int64_t>((tick % 20) * 250);
        } else if (scenario == TuiDemoScenario::Prefilling) {
            s1.state = "reading";
            s1.mode = "chat";
            s1.requestId = "chatcmpl-9c81a2-2";
            s1.promptTokens = 8192;
            s1.contextUsed = 4096 + static_cast<uint64_t>((tick % 8) * 512);
            s1.contextCapacity = s.contextTokens;
            s1.prefillTokPerS = s.prefillTokPerS;
            s1.elapsedMs = 1850;
        } else {
            s1.state = "idle";
            s1.mode = "cached";
            s1.contextUsed = 2048;
            s1.contextCapacity = s.contextTokens;
            s1.cacheHitPct = 100.0;
            s1.lastTokPerS = s.lastDecodeTokPerS;
        }
        s.slots.push_back(std::move(s1));

        TuiSlotInfo s2;
        s2.slot = 2;
        s2.state = "idle";
        s2.mode = "cached";
        s2.contextUsed = 1280;
        s2.contextCapacity = s.contextTokens;
        s2.cacheHitPct = 100.0;
        s2.lastTokPerS = 120.7;
        s.slots.push_back(std::move(s2));

        for (uint32_t k = 3; k <= 4; ++k) {
            TuiSlotInfo sk;
            sk.slot = k;
            sk.state = "idle";
            sk.mode = "idle";
            sk.contextCapacity = s.contextTokens;
            s.slots.push_back(std::move(sk));
        }
    }

    // Recent requests
    s.recentRequests = {
        {"chatcmpl-9c81a2-128", "completed", "stop", "", 2048, 1920, 384, 42.6, 3092.4, 1842.0, 126.9, true, false, true, 248046},
        {"chatcmpl-9c81a2-127", "completed", "stop", "", 512, 480, 256, 38.1, 2110.2, 1690.5, 123.5, true, false, true, 248046},
        {"chatcmpl-9c81a2-126", "completed", "length", "", 4096, 0, 512, 2226.5, 7316.5, 1839.7, 100.6, true, true, false, -1},
        {"chatcmpl-9c81a2-125", "completed", "stop", "", 128, 0, 96, 74.2, 1078.4, 1712.0, 95.6, false, false, true, 248046},
        {"chatcmpl-9c81a2-124", "cancelled", "cancelled", "Client disconnected during SSE drain", 1024, 512, 44, 58.0, 492.0, 1788.0, 118.2, true, false, false, -1},
    };

    // Logs
    s.logs = {
        {101, "2026-12-09 19:56:01.112", "info", "worker:llm", "[Qwen4Exp] Memory Admission: Total=15933MB Static=1922MB Experts=7224/3016", 1},
        {102, "2026-12-09 19:56:01.405", "info", "worker:llm", "[DFlash2] Drafter ready (Q2/nf4, codebooks_host=1, vram=151.4MB)", 1},
        {103, "2026-12-09 19:56:02.018", "info", "http", "Listening on http://127.0.0.1:8080 (WebUI + OpenAI API)", 1},
        {104, "2026-12-09 19:56:14.720", "info", "http", "finished id=chatcmpl-9c81a2-127 completed gen=256 (123.5 t/s)", 1},
        {105, "2026-12-09 19:56:18.334", "warning", "http", "finished id=chatcmpl-9c81a2-124 cancelled disconnect gen=44", 2},
        {106, "2026-12-09 19:56:22.901", "info", "worker:llm", "[DFlash2] step=48 EAL=4.81 decode=126.9 tok/s (Split-K K=16)", 1},
        {107, "2026-12-09 19:56:23.118", "info", "kv-cache", "prefix reused 1920/2048 prompt tokens (hit=93.8%)", 1},
        {108, "2026-12-09 19:56:24.002", "debug", "l0-usm", "device pool headroom 2144 MB free (0 eviction stalls)", 0},
        {109, "2026-12-09 19:56:25.440", "info", "worker:llm", "[DFlash2] step=56 EAL=4.89 decode=127.4 tok/s", 1},
        {110, "2026-12-09 19:56:26.810", "warning", "moe", "hot cluster pinned +12 experts in fast VRAM resident tier", 2},
        {111, "2026-12-09 19:56:27.950", "info", "worker:llm", "[DFlash2] step=64 EAL=4.84 decode=125.8 tok/s", 1},
    };
    if (scenario == TuiDemoScenario::Alert) {
        s.logs.push_back({112, "2026-12-09 19:56:25.004", "error", "telemetry", s.errorMessage, 3});
    }

    // Config preview items
    s.config.valid = true;
    s.config.configPath = "aila-server.json";
    s.config.items = {
        {"immediate", "model_id", s.modelId, s.modelId, false},
        {"immediate", "log_level", "info", "info", false},
        {"immediate", "default_temperature", "0.60", "0.60", false},
        {"immediate", "max_new_tokens", "0 (auto)", "0 (auto)", false},
        {"immediate", "stream_stall_ms", "30000", "30000", false},
        {"restart_required", "backend", s.backend, s.backend, false},
        {"restart_required", "kv_type", s.kvType, s.kvType, false},
        {"restart_required", "context", "8192", "8192", false},
        {"restart_required", "prefill_chunk_size", "8192", "8192", false},
        {"restart_required", "sessions", "4", "4", false},
        {"restart_required", "reuse_sessions", "true", "true", false},
        {"restart_required", "mtp", "off (dflash2)", "auto", true},
    };

    // Runtime lifecycle & tiered state cache preview
    s.runtime.available = true;
    s.runtime.state = (scenario == TuiDemoScenario::Alert) ? "suspended" : "active";
    s.runtime.level = (scenario == TuiDemoScenario::Alert) ? "full_vram_yield" : "none";
    s.runtime.autoResume = true;
    s.runtime.leaseId = (scenario == TuiDemoScenario::Alert) ? "lease-demo-comfyui" : "";
    s.runtime.reason = (scenario == TuiDemoScenario::Alert) ? "comfyui_image_gen" : "";
    s.runtime.leaseRemainingMs = (scenario == TuiDemoScenario::Alert) ? 142000u : 0u;
    s.runtime.preservedSessions = 2u;
    s.runtime.lastRestoredSessions = 2u;
    s.runtime.exportedBytes = 384ULL * 1024ULL * 1024ULL;
    s.runtime.vramBeforeBytes = 14300ULL * 1024ULL * 1024ULL;
    s.runtime.vramAfterBytes = 180ULL * 1024ULL * 1024ULL;
    s.runtime.vramReclaimedBytes = 14120ULL * 1024ULL * 1024ULL;
    s.runtime.yieldCount = 3u;
    s.runtime.resumeCount = 2u;

    s.stateCache.available = true;
    s.stateCache.enabled = true;
    s.stateCache.ramEnabled = true;
    s.stateCache.diskEnabled = true;
    s.stateCache.ramMaxBytes = 4096ULL * 1024ULL * 1024ULL;
    s.stateCache.ramUsedBytes = 640ULL * 1024ULL * 1024ULL;
    s.stateCache.ramEntries = 2u;
    s.stateCache.diskMaxBytes = 16384ULL * 1024ULL * 1024ULL;
    s.stateCache.diskUsedBytes = 1420ULL * 1024ULL * 1024ULL;
    s.stateCache.diskEntries = 3u;
    s.stateCache.diskMinTokens = 512u;
    s.stateCache.diskDir = "state-cache";
    s.stateCache.pinnedEntries = 1u;
    s.stateCache.yieldPreservedEntries = 1u;
    s.stateCache.restoreHits = 11u;
    s.stateCache.partialRestoreHits = 3u;
    s.stateCache.restoreMisses = 2u;
    s.stateCache.spillsStored = 6u;
    s.stateCache.directFileSpills = 2u;
    s.stateCache.diskWrites = 4u;
    s.stateCache.diskReads = 5u;
    s.stateCache.entries = {
        {101u, "ram+disk", "checkpoint", 6144u, 288ULL * 1024ULL * 1024ULL, 5u, true, true, true, 6u},
        {102u, "ram", "checkpoint", 3072u, 152ULL * 1024ULL * 1024ULL, 3u, false, false, false, 3u},
        {103u, "disk", "exact_only", 12288u, 590ULL * 1024ULL * 1024ULL, 2u, false, false, false, 0u},
    };
    return s;
}


} // namespace aila::server::tui
