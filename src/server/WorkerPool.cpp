#include "server/WorkerPool.hpp"

#include "base/EnvUtils.hpp"
#include "base/Profiling.hpp"
#include "ipc/SharedMemorySegment.hpp"
#include <cstring>

#include <algorithm>
#include <cstdio>
#include <limits>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <unistd.h>
#endif

namespace aila::server {
namespace {

using namespace std::chrono_literals;
namespace wire = ipc::v2;
namespace host = runtime;

constexpr uint64_t kSessionReuseMinPercent = 90;

inline uint64_t MixSplit64(uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

size_t ClampLcpToVisionSpans(size_t lcp,
                             const std::vector<VisionTokenSpan>& cachedSpans,
                             const std::vector<VisionTokenSpan>& promptSpans) noexcept {
    if (lcp == 0) return 0;
    size_t ci = 0;
    size_t pi = 0;
    while (true) {
        const bool hasC = (ci < cachedSpans.size() && cachedSpans[ci].startToken < lcp);
        const bool hasP = (pi < promptSpans.size() && promptSpans[pi].startToken < lcp);
        if (!hasC && !hasP) break;
        if (!hasC) {
            lcp = std::min(lcp, promptSpans[pi].startToken);
            break;
        }
        if (!hasP) {
            lcp = std::min(lcp, cachedSpans[ci].startToken);
            break;
        }
        const auto& cs = cachedSpans[ci];
        const auto& ps = promptSpans[pi];
        if (cs.startToken != ps.startToken || cs.endToken != ps.endToken || cs.sha256 != ps.sha256) {
            lcp = std::min(lcp, std::min(cs.startToken, ps.startToken));
            break;
        }
        if (cs.endToken > lcp) {
            lcp = std::min(lcp, cs.startToken);
            break;
        }
        ++ci;
        ++pi;
    }
    return lcp;
}

size_t ComputeFastMultimodalPrefixLcp(const std::vector<int32_t>& cachedTokens,
                                      const std::vector<PrefixBlockHash>& cachedHashes,
                                      const std::vector<VisionTokenSpan>& cachedSpans,
                                      const std::vector<int32_t>& promptTokens,
                                      const std::vector<PrefixBlockHash>& promptHashes,
                                      const std::vector<VisionTokenSpan>& promptSpans,
                                      size_t maxPrefix) noexcept {
    const size_t limit = std::min({cachedTokens.size(), promptTokens.size(), maxPrefix});
    if (limit == 0 || cachedTokens[0] != promptTokens[0]) return 0;

    constexpr size_t kBlock = WorkerPool::kPrefixBlockSize;
    const size_t fullBlocks = limit / kBlock;
    size_t start = 0;
    if (fullBlocks > 0 && cachedHashes.size() >= fullBlocks && promptHashes.size() >= fullBlocks) {
        // Binary search the first block whose cumulative 128-bit prefix hash differs.
        size_t lo = 0;
        size_t hi = fullBlocks;
        while (lo < hi) {
            const size_t mid = lo + ((hi - lo) >> 1);
            if (cachedHashes[mid] == promptHashes[mid]) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        start = lo * kBlock;
    }

    size_t lcp = start;
    while (lcp < limit && cachedTokens[lcp] == promptTokens[lcp]) ++lcp;
    if (lcp == 0) return 0;
    if (cachedSpans.empty() && promptSpans.empty()) return lcp;
    return ClampLcpToVisionSpans(lcp, cachedSpans, promptSpans);
}

bool PrefixDiagEnabled() noexcept {
    static const bool enabled = aila::env::read_flag("AILA_SERVER_PREFIX_DIAG", false);
    return enabled;
}

unsigned long CurrentPid() noexcept {
#ifdef _WIN32
    return static_cast<unsigned long>(::GetCurrentProcessId());
#else
    return static_cast<unsigned long>(::getpid());
#endif
}

} // namespace

WorkerPool::WorkerPool(bool reuseSessions, bool pdMode)
    : reuseSessions_(reuseSessions), pdMode_(pdMode) {}

WorkerPool::~WorkerPool() {
    StopSmartSpillThread(/*drain=*/false);
    StopPdReleaseThread();
}

std::vector<PrefixBlockHash> WorkerPool::ComputeBlockPrefixHashes(const std::vector<int32_t>& tokens) {
    const size_t blocks = tokens.size() / kPrefixBlockSize;
    std::vector<PrefixBlockHash> out;
    if (blocks == 0) return out;
    out.reserve(blocks);
    uint64_t h1 = 0xcbf29ce484222325ULL;
    uint64_t h2 = 0x84222325cbf29ce4ULL;
    for (size_t b = 0; b < blocks; ++b) {
        const size_t base = b * kPrefixBlockSize;
        for (size_t j = 0; j < kPrefixBlockSize; ++j) {
            const uint64_t tok = static_cast<uint64_t>(static_cast<uint32_t>(tokens[base + j]));
            h1 ^= tok + 0x9e3779b97f4a7c15ULL + (h1 << 6) + (h1 >> 2);
            h1 *= 0x100000001b3ULL;
            h2 = MixSplit64(h2 ^ (tok * 0x9e3779b185ebca87ULL));
        }
        out.push_back(PrefixBlockHash{h1, h2});
    }
    return out;
}

void WorkerPool::Configure(bool reuseSessions, bool pdMode) noexcept {
    std::lock_guard<std::mutex> lock(poolMutex_);
    reuseSessions_ = reuseSessions;
    pdMode_ = pdMode;
}

void WorkerPool::ConfigureStateCache(StateCacheConfig config, std::string modelKey) {
    {
        std::lock_guard<std::mutex> lock(poolMutex_);
        stateCacheModelKey_ = std::move(modelKey);
    }
    stateStore_.Configure(std::move(config));
}

bool WorkerPool::HasPendingSmartSpillWork() const {
    std::lock_guard<std::mutex> lock(smartSpillMutex_);
    return !smartSpillQueue_.empty() || smartSpillInFlight_ > 0;
}

bool WorkerPool::ShouldAttemptSpill(size_t workerIndex, size_t tokenLen,
                                    bool hasImages, bool bypassMin) const {
    if (tokenLen == 0) return false;
    bool supports = false;
    {
        std::lock_guard<std::mutex> lock(poolMutex_);
        if (workerIndex >= workers_.size() || !workers_[workerIndex].client) return false;
        supports = workers_[workerIndex].supportsStateTransfer;
    }
    if (!supports) return false;
    return stateStore_.ShouldSpill(tokenLen, hasImages, supports, bypassMin);
}

bool WorkerPool::SpillSessionState(size_t workerIndex,
                                   const std::shared_ptr<runtime::InferenceSession>& session,
                                   const std::vector<int32_t>& tokens,
                                   const std::vector<VisionTokenSpan>& imageSpans,
                                   std::chrono::milliseconds timeout,
                                   StateEntryPriority priority,
                                   YieldSnapshotTier snapshotTier,
                                   uint64_t* outExportedBytes) {
    if (!session || tokens.empty()) return false;
    std::shared_ptr<runtime::InferenceClient> client;
    std::string fingerprint;
    bool supports = false;
    bool supportsV2 = false;
    aila::state::StateTruncationMode defaultTruncMode = aila::state::StateTruncationMode::ExactOnly;
    {
        std::lock_guard<std::mutex> lock(poolMutex_);
        if (workerIndex >= workers_.size()) return false;
        supports = workers_[workerIndex].supportsStateTransfer;
        supportsV2 = workers_[workerIndex].supportsStateSnapshotV2;
        defaultTruncMode = workers_[workerIndex].truncationMode;
        fingerprint = workers_[workerIndex].modelFingerprint;
        client = workers_[workerIndex].client;
    }
    if (!supports || !client) return false;
    const bool hasImages = !imageSpans.empty();
    const bool bypassMin = (priority == StateEntryPriority::Pinned ||
                            priority == StateEntryPriority::YieldPreserved);
    if (!stateStore_.ShouldSpill(tokens.size(), hasImages, supports, bypassMin)) return false;

    const auto cacheCfg = stateStore_.Config();
    const bool fileTransferEnv = aila::env::read_flag("AILA_STATE_FILE_TRANSFER", true);
    const bool diskTierEnabled = cacheCfg.diskBytes > 0 && !cacheCfg.diskDir.empty();
    const bool preferDirectFile =
        supportsV2 && fileTransferEnv && diskTierEnabled &&
        (snapshotTier == YieldSnapshotTier::Disk ||
         (cacheCfg.ramBytes == 0 && (bypassMin || tokens.size() >= cacheCfg.diskMinTokens)));

    if (preferDirectFile) {
        const auto stagePath = stateStore_.AllocateStagingPath();
        if (!stagePath.empty()) {
            wire::StateTransferInfo info;
            try {
                info = session->ExportStateToFile(stagePath.u8string(), timeout);
            } catch (const std::exception& err) {
                std::error_code ec;
                std::filesystem::remove(stagePath, ec);
                AILA_LOG_WARN("[StateCache] file export failed worker=%zu tokens=%zu: %s",
                              workerIndex, tokens.size(), err.what());
                stateStore_.NoteSpillFailure();
                return false;
            } catch (...) {
                std::error_code ec;
                std::filesystem::remove(stagePath, ec);
                stateStore_.NoteSpillFailure();
                return false;
            }
            if (info.transferBytes == 0) {
                std::error_code ec;
                std::filesystem::remove(stagePath, ec);
                stateStore_.NoteSpillFailure();
                return false;
            }
            StateStoreRequest req;
            req.fingerprint = !info.stateFingerprint.empty() ? info.stateFingerprint : fingerprint;
            req.tokens = tokens;
            req.imageSpans = imageSpans;
            req.truncationMode = info.truncationMode.value_or(defaultTruncMode);
            req.checkpointLengths = info.checkpointLengths;
            req.priority = priority;
            req.forcePersistToDisk = true;
            req.keepInRam = false;
            req.hasDraftState = info.hasDraftState;
            const uint64_t entryId = stateStore_.AdoptStagedFile(std::move(req), stagePath);
            if (entryId != 0) {
                if (outExportedBytes) *outExportedBytes = info.transferBytes;
                AILA_LOG_INFO("[StateCache] direct-file spill worker=%zu tokens=%zu bytes=%llu id=%llu ck=%zu",
                              workerIndex, tokens.size(),
                              static_cast<unsigned long long>(info.transferBytes),
                              static_cast<unsigned long long>(entryId),
                              info.checkpointLengths.size());
                return true;
            }
            return false;
        }
    }

    const uint64_t seq = stateTransferSeq_.fetch_add(1, std::memory_order_relaxed) + 1;
    const std::string requestKey =
        "aila_sc_exp_" + std::to_string(CurrentPid()) + "_" + std::to_string(seq);
    wire::StateTransferInfo info;
    try {
        info = session->ExportState(requestKey, timeout);
    } catch (const std::exception& err) {
        AILA_LOG_WARN("[StateCache] export failed worker=%zu tokens=%zu: %s",
                      workerIndex, tokens.size(), err.what());
        stateStore_.NoteSpillFailure();
        return false;
    } catch (...) {
        stateStore_.NoteSpillFailure();
        return false;
    }
    if (info.transferBytes == 0 || info.transferKey.empty()) {
        stateStore_.NoteSpillFailure();
        return false;
    }
    auto bytes = std::make_shared<std::vector<uint8_t>>();
    bool released = false;
    try {
        const size_t transferBytes = static_cast<size_t>(info.transferBytes);
        auto segment = ipc::SharedMemorySegment::OpenReadOnly(info.transferKey, transferBytes);
        bytes->resize(transferBytes);
        std::memcpy(bytes->data(), segment.Data(), transferBytes);
        segment.Close();
        try { client->ReleaseTransfer(info.transferKey, std::chrono::milliseconds(5000)); } catch (...) {}
        released = true;
    } catch (...) {
        if (!released) {
            try { client->ReleaseTransfer(info.transferKey, std::chrono::milliseconds(5000)); } catch (...) {}
        }
        stateStore_.NoteSpillFailure();
        return false;
    }

    StateStoreRequest req;
    req.fingerprint = !info.stateFingerprint.empty() ? info.stateFingerprint : fingerprint;
    req.tokens = tokens;
    req.imageSpans = imageSpans;
    req.truncationMode = info.truncationMode.value_or(defaultTruncMode);
    req.checkpointLengths = info.checkpointLengths;
    req.priority = priority;
    req.forcePersistToDisk = (snapshotTier == YieldSnapshotTier::Disk) ||
                             (priority == StateEntryPriority::YieldPreserved && snapshotTier == YieldSnapshotTier::Auto && diskTierEnabled);
    req.keepInRam = (snapshotTier != YieldSnapshotTier::Disk);
    req.hasDraftState = info.hasDraftState;

    const uint64_t entryId = stateStore_.StoreRam(std::move(req), std::move(bytes));
    if (entryId != 0) {
        if (outExportedBytes) *outExportedBytes = info.transferBytes;
        AILA_LOG_INFO("[StateCache] spill worker=%zu tokens=%zu bytes=%llu id=%llu ck=%zu",
                      workerIndex, tokens.size(),
                      static_cast<unsigned long long>(info.transferBytes),
                      static_cast<unsigned long long>(entryId),
                      info.checkpointLengths.size());
        return true;
    }
    return false;
}

std::optional<StateCacheMatch> WorkerPool::FindCachedState(
    size_t workerIndex,
    const std::vector<int32_t>& prompt,
    const std::vector<VisionTokenSpan>& promptSpans,
    size_t minUsableTokens) {
    std::string fingerprint;
    bool supports = false;
    {
        std::lock_guard<std::mutex> lock(poolMutex_);
        if (workerIndex >= workers_.size()) return std::nullopt;
        supports = workers_[workerIndex].supportsStateTransfer;
        fingerprint = workers_[workerIndex].modelFingerprint;
    }
    if (!supports || prompt.empty()) return std::nullopt;
    return stateStore_.FindBestMatch(fingerprint, prompt, promptSpans, minUsableTokens, /*allowPartial=*/true);
}

bool WorkerPool::RestoreSessionState(size_t workerIndex,
                                     const std::shared_ptr<runtime::InferenceSession>& session,
                                     const StateCacheMatch& match,
                                     std::chrono::milliseconds timeout,
                                     uint32_t* outContextLength) {
    if (!session) return false;
    bool supportsV2 = false;
    {
        std::lock_guard<std::mutex> lock(poolMutex_);
        if (workerIndex < workers_.size()) {
            supportsV2 = workers_[workerIndex].supportsStateSnapshotV2;
        }
    }
    const bool fileTransferEnv = aila::env::read_flag("AILA_STATE_FILE_TRANSFER", true);
    if (match.fromDisk && !match.diskStatePath.empty() && supportsV2 && fileTransferEnv) {
        try {
            // Keep match.diskReadLease alive across the entire worker file import.
            const auto info = session->ImportStateFromFile(match.diskStatePath.u8string(), timeout);
            const bool ok = info.contextLength.has_value() && *info.contextLength > 0;
            if (ok) {
                stateStore_.NoteDiskDirectRead();
            } else {
                stateStore_.NoteRestoreFailure();
            }
            if (outContextLength) *outContextLength = info.contextLength.value_or(0);
            return ok;
        } catch (const host::InferenceClientError& e) {
            if (e.RemoteCode() == wire::ErrorCode::InvalidArgument ||
                e.RemoteCode() == wire::ErrorCode::UnsupportedModel) {
                stateStore_.NoteRestoreFailure();
                (void)stateStore_.Evict(match.id, /*includePinned=*/true);
                AILA_LOG_WARN("[StateCache] direct disk restore rejected (evicted corrupt/mismatched entry id=%llu): %s",
                              static_cast<unsigned long long>(match.id), e.what());
                return false;
            }
            throw;
        }
    }
    auto bytes = match.ramBytes ? match.ramBytes : stateStore_.LoadVerifiedBytes(match);
    if (!bytes || bytes->empty()) return false;
    const uint64_t seq = stateTransferSeq_.fetch_add(1, std::memory_order_relaxed) + 1;
    const std::string importKey =
        "aila_sc_imp_" + std::to_string(CurrentPid()) + "_" + std::to_string(seq);
    auto segment = ipc::SharedMemorySegment::Create(importKey, bytes->size());
    std::memcpy(segment.Data(), bytes->data(), bytes->size());
    try {
        const auto info = session->ImportState(importKey, bytes->size(), timeout);
        segment.Close();
        if (outContextLength) *outContextLength = info.contextLength.value_or(0);
        return info.contextLength.has_value() && *info.contextLength > 0;
    } catch (const host::InferenceClientError& e) {
        segment.Close();
        if (e.RemoteCode() == wire::ErrorCode::InvalidArgument ||
            e.RemoteCode() == wire::ErrorCode::UnsupportedModel) {
            stateStore_.NoteRestoreFailure();
            (void)stateStore_.Evict(match.id, /*includePinned=*/true);
            AILA_LOG_WARN("[StateCache] SHM restore rejected (evicted entry id=%llu): %s",
                          static_cast<unsigned long long>(match.id), e.what());
            return false;
        }
        throw;
    }
}

bool WorkerPool::EnqueueSmartSpill(size_t workerIndex,
                                   std::shared_ptr<runtime::InferenceSession> session,
                                   std::vector<int32_t> tokens,
                                   std::vector<VisionTokenSpan> imageSpans,
                                   std::chrono::milliseconds timeout,
                                   StateEntryPriority priority) noexcept {
    if (!session) return false;
    try {
        std::lock_guard<std::mutex> lock(smartSpillMutex_);
        constexpr size_t kMaxSmartSpillQueueDepth = 4;
        if (smartSpillStop_ || smartSpillQueue_.size() >= kMaxSmartSpillQueueDepth) return false;
        if (!smartSpillThread_.joinable()) {
            smartSpillStop_ = false;
            smartSpillDrainOnStop_ = false;
            smartSpillThread_ = std::thread([this] { SmartSpillLoop(); });
        }
        smartSpillQueue_.push_back(SmartSpillJob{
            workerIndex, std::move(session), std::move(tokens), std::move(imageSpans), timeout, priority});
    } catch (...) {
        return false;
    }
    smartSpillCv_.notify_one();
    return true;
}

void WorkerPool::DrainSmartSpillQueue() noexcept {
    std::unique_lock<std::mutex> lock(smartSpillMutex_);
    if (!smartSpillThread_.joinable()) return;
    smartSpillCv_.wait(lock, [&] { return smartSpillQueue_.empty() && smartSpillInFlight_ == 0; });
}

void WorkerPool::StopSmartSpillThread(bool drain) noexcept {
    std::deque<SmartSpillJob> dropped;
    {
        std::lock_guard<std::mutex> lock(smartSpillMutex_);
        smartSpillStop_ = true;
        smartSpillDrainOnStop_ = drain;
        if (!drain) {
            dropped.swap(smartSpillQueue_);
        }
    }
    smartSpillCv_.notify_all();
    if (smartSpillThread_.joinable()) {
        try { smartSpillThread_.join(); } catch (...) {}
    }
    {
        std::lock_guard<std::mutex> lock(smartSpillMutex_);
        smartSpillStop_ = false;
        smartSpillDrainOnStop_ = false;
    }
    for (auto& job : dropped) {
        if (job.session) {
            try { job.session->Release(); } catch (...) {}
        }
    }
    if (!dropped.empty()) {
        {
            std::lock_guard<std::mutex> lock(poolMutex_);
            ++capacityReleaseSeq_;
            ++slotChangeSeq_;
        }
        slotAvailableCv_.notify_all();
    }
}

void WorkerPool::SmartSpillLoop() noexcept {
    for (;;) {
        SmartSpillJob job;
        {
            std::unique_lock<std::mutex> lock(smartSpillMutex_);
            smartSpillCv_.wait(lock, [&] { return smartSpillStop_ || !smartSpillQueue_.empty(); });
            if (smartSpillQueue_.empty()) {
                if (smartSpillStop_) return;
                continue;
            }
            job = std::move(smartSpillQueue_.front());
            smartSpillQueue_.pop_front();
            ++smartSpillInFlight_;
        }
        try {
            (void)SpillSessionState(job.workerIndex, job.session, job.tokens,
                                    job.imageSpans, job.timeout, job.priority, YieldSnapshotTier::Auto);
        } catch (...) {}
        if (job.session) {
            try { job.session->Release(); } catch (...) {}
        }
        {
            std::lock_guard<std::mutex> lock(poolMutex_);
            ++capacityReleaseSeq_;
            ++slotChangeSeq_;
        }
        slotAvailableCv_.notify_all();
        bool stopNow = false;
        {
            std::lock_guard<std::mutex> lock(smartSpillMutex_);
            if (smartSpillInFlight_ > 0) --smartSpillInFlight_;
            stopNow = smartSpillStop_ && !smartSpillDrainOnStop_ && smartSpillQueue_.empty();
        }
        smartSpillCv_.notify_all();
        if (stopNow) return;
    }
}

SessionPreserveSummary WorkerPool::PreserveAllCachedSessionsForYield(const YieldRequest& req) {
    SessionPreserveSummary summary;
    DrainSmartSpillQueue();

    struct PendingExport {
        size_t workerIndex = 0;
        std::shared_ptr<runtime::InferenceSession> session;
        std::vector<int32_t> tokens;
        std::vector<VisionTokenSpan> imageSpans;
        bool locked = false;
        bool supportsTransfer = false;
    };
    std::vector<PendingExport> toExport;
    {
        std::lock_guard<std::mutex> lock(poolMutex_);
        for (size_t wi = 0; wi < workers_.size(); ++wi) {
            auto& w = workers_[wi];
            for (const auto& cs : w.cachedSessions) {
                if (!cs.session || cs.tokens.empty()) continue;
                toExport.push_back({wi, cs.session, cs.tokens, cs.imageSpans, cs.locked, w.supportsStateTransfer});
            }
        }
    }
    std::sort(toExport.begin(), toExport.end(), [](const PendingExport& a, const PendingExport& b) {
        if (a.locked != b.locked) return a.locked;
        return a.tokens.size() > b.tokens.size();
    });

    for (const auto& item : toExport) {
        if (!item.supportsTransfer || !item.imageSpans.empty()) {
            ++summary.skippedUnsupported;
            continue;
        }
        uint64_t bytes = 0;
        const bool ok = SpillSessionState(
            item.workerIndex, item.session, item.tokens, item.imageSpans,
            std::chrono::milliseconds(60000),
            StateEntryPriority::YieldPreserved, req.snapshotTier, &bytes);
        if (ok) {
            ++summary.preservedSessions;
            summary.exportedBytes += bytes;
        } else {
            ++summary.skippedOther;
            if (summary.errorMessage.empty()) {
                summary.errorMessage = "Failed to preserve one or more cached sessions into state cache";
            }
        }
    }
    if (req.snapshotTier == YieldSnapshotTier::Disk) {
        (void)stateStore_.FlushAllToDisk(/*includeShort=*/true);
        stateStore_.WaitDiskIdle();
        // Only drop RAM copies for entries that are durably present on disk; never discard un-flushed entries.
        (void)stateStore_.DemoteDiskBackedRam();
    } else if (summary.preservedSessions > 0) {
        stateStore_.WaitDiskIdle();
    }
    return summary;
}

bool WorkerPool::ReleaseAllCachedSessionsAndTrim(std::chrono::milliseconds timeout, std::string& errOut) {
    DrainSmartSpillQueue();
    std::vector<std::shared_ptr<runtime::InferenceSession>> sessionsToRelease;
    std::vector<std::shared_ptr<runtime::InferenceClient>> clientsToTrim;
    {
        std::lock_guard<std::mutex> lock(poolMutex_);
        for (auto& w : workers_) {
            for (auto& cs : w.cachedSessions) {
                if (cs.session) sessionsToRelease.push_back(std::move(cs.session));
            }
            w.cachedSessions.clear();
            if (w.client && w.supportsTrimMemory) {
                clientsToTrim.push_back(w.client);
            }
        }
        ++capacityReleaseSeq_;
        ++slotChangeSeq_;
    }
    slotAvailableCv_.notify_all();
    for (auto& s : sessionsToRelease) {
        try { s->Release(); } catch (...) {}
    }
    bool ok = true;
    for (auto& c : clientsToTrim) {
        try {
            (void)c->TrimMemory(timeout);
        } catch (const std::exception& e) {
            ok = false;
            errOut = e.what();
        } catch (...) {
            ok = false;
            errOut = "Worker TrimMemory failed";
        }
    }
    return ok;
}

size_t WorkerPool::RestoreYieldPreservedSessions(RestoreSessionPolicy policy,
                                                 std::chrono::milliseconds timeout) {
    if (policy == RestoreSessionPolicy::None) return 0;
    std::string fp;
    size_t targetWorker = 0;
    std::shared_ptr<runtime::InferenceModel> model;
    uint32_t cap = 0;
    {
        std::lock_guard<std::mutex> lock(poolMutex_);
        for (size_t wi = 0; wi < workers_.size(); ++wi) {
            if (workers_[wi].model && workers_[wi].supportsStateTransfer && workers_[wi].sessionCapacity > 0) {
                targetWorker = wi;
                fp = workers_[wi].modelFingerprint;
                model = workers_[wi].model;
                cap = workers_[wi].sessionCapacity;
                break;
            }
        }
    }
    if (!model || fp.empty() || cap == 0) return 0;

    const size_t maxRestore = (policy == RestoreSessionPolicy::Latest) ? 1u : static_cast<size_t>(cap);
    const auto matches = stateStore_.ListYieldPreserved(fp, maxRestore);
    size_t restored = 0;
    for (const auto& match : matches) {
        if (policy == RestoreSessionPolicy::Locked && !match.pinned) continue;
        try {
            auto session = model->CreateSession(timeout);
            uint32_t ctxLen = 0;
            if (RestoreSessionState(targetWorker, session, match, timeout, &ctxLen) &&
                ctxLen == match.tokens.size()) {
                CachedSession cs;
                cs.session = std::move(session);
                cs.tokens = match.tokens;
                cs.imageSpans = match.imageSpans;
                cs.locked = match.pinned;
                cs.blockPrefixHashes = ComputeBlockPrefixHashes(cs.tokens);
                KeepSession(targetWorker, std::move(cs));
                ++restored;
            } else {
                session->Release();
            }
        } catch (const std::exception& e) {
            AILA_LOG_WARN("[VramYield] eager session restore failed id=%llu: %s",
                          static_cast<unsigned long long>(match.id), e.what());
        } catch (...) {}
    }
    (void)stateStore_.ClearYieldPreservedFlag(fp);
    return restored;
}

void WorkerPool::SetStopping(bool stopping) noexcept {
    {
        std::lock_guard<std::mutex> lock(poolMutex_);
        stopping_.store(stopping);
        ++slotChangeSeq_;
        ++capacityReleaseSeq_;
    }
    slotAvailableCv_.notify_all();
}

uint64_t WorkerPool::SlotChangeSeq() const noexcept {
    std::lock_guard<std::mutex> lock(poolMutex_);
    return slotChangeSeq_;
}

bool WorkerPool::WaitForSlotChange(uint64_t observedSeq,
                                   std::chrono::steady_clock::time_point deadline) const {
    std::unique_lock<std::mutex> lock(poolMutex_);
    return slotAvailableCv_.wait_until(lock, deadline, [&] {
        return slotChangeSeq_ != observedSeq || stopping_.load();
    });
}

uint64_t WorkerPool::CapacityReleaseSeq() const noexcept {
    std::lock_guard<std::mutex> lock(poolMutex_);
    return capacityReleaseSeq_;
}

bool WorkerPool::WaitForCapacityRelease(uint64_t observedSeq,
                                        std::chrono::steady_clock::time_point deadline) const {
    std::unique_lock<std::mutex> lock(poolMutex_);
    return slotAvailableCv_.wait_until(lock, deadline, [&] {
        return capacityReleaseSeq_ != observedSeq || stopping_.load();
    });
}

uint64_t WorkerPool::EncodePublicSessionIdLocked(size_t workerIndex, uint64_t localSessionId) const noexcept {
    if (localSessionId == 0) return 0;
    if (workers_.size() <= 1) return localSessionId;
    return static_cast<uint64_t>(workerIndex + 1) * 1000000ULL + localSessionId;
}

uint64_t WorkerPool::EncodePublicSessionId(size_t workerIndex, uint64_t localSessionId) const {
    std::lock_guard<std::mutex> lock(poolMutex_);
    return EncodePublicSessionIdLocked(workerIndex, localSessionId);
}

WorkerPool::PublishSummary WorkerPool::SetWorkers(std::vector<LlmWorkerInstance> loadedWorkers, uint32_t defaultContext) {
    PublishSummary summary;
    summary.minContext = defaultContext;
    std::vector<LlmWorkerInstance> oldWorkers;
    {
        std::lock_guard<std::mutex> lock(poolMutex_);
        if (permanentStopped_) {
            oldWorkers = std::move(loadedWorkers);
            loadedWorkers.clear();
        } else {
            stopping_.store(false);
            shutdownCompleted_ = false;
            oldWorkers = std::move(workers_);
            workers_ = std::move(loadedWorkers);
        }
        bool hasVisionCap = false;
        for (size_t i = 0; i < workers_.size(); ++i) {
            workers_[i].index = i;
            for (auto& cs : workers_[i].cachedSessions) {
                if (cs.blockPrefixHashes.size() != cs.tokens.size() / kPrefixBlockSize) {
                    cs.blockPrefixHashes = ComputeBlockPrefixHashes(cs.tokens);
                }
            }
            if (workers_[i].model) {
                const auto& info = workers_[i].model->Info();
                const uint32_t seq = info.maxSequenceLength;
                summary.minContext = summary.hasContext ? std::min(summary.minContext, seq) : seq;
                summary.hasContext = true;
                const auto& caps = info.capabilities;
                const bool wVision = std::find(caps.begin(), caps.end(), "vision_input_v1") != caps.end();
                summary.hasVision = (i == 0) ? wVision : (summary.hasVision && wVision);
                workers_[i].supportsStateTransfer =
                    std::find(caps.begin(), caps.end(), "state_transfer_v1") != caps.end() ||
                    std::find(caps.begin(), caps.end(), "state_snapshot_v2") != caps.end();
                workers_[i].supportsStateSnapshotV2 =
                    std::find(caps.begin(), caps.end(), "state_snapshot_v2") != caps.end();
                workers_[i].truncationMode = info.stateTruncationMode.value_or(
                    aila::state::StateTruncationMode::Checkpoints);
                if (!info.stateFingerprint.empty()) {
                    workers_[i].modelFingerprint = info.stateFingerprint;
                } else {
                    std::string raw = stateCacheModelKey_ + "|caps=";
                    for (const auto& cap : caps) { raw += cap; raw.push_back(','); }
                    raw += "|vocab=" + std::to_string(info.vocabSize) +
                           "|ctx=" + std::to_string(info.maxSequenceLength) +
                           "|res=" + std::to_string(info.sessionReservationBytes);
                    workers_[i].modelFingerprint = aila::state::Sha256::HashHex(raw);
                }
            }
            if (workers_[i].client) {
                workers_[i].supportsTrimMemory = workers_[i].client->SupportsTrimMemory();
                if (!workers_[i].supportsStateSnapshotV2) {
                    workers_[i].supportsStateSnapshotV2 =
                        workers_[i].supportsStateTransfer && workers_[i].client->SupportsStateSnapshotV2();
                }
            }
            if (workers_[i].client) {
                const uint32_t wMaxVis = workers_[i].client->MaxVisionImages();
                summary.maxVisionImages = hasVisionCap ? std::min(summary.maxVisionImages, wMaxVis) : wMaxVis;
                hasVisionCap = true;
            }
        }
        visionTokenCountCache_.clear();
        visionTokenCountOrder_.clear();
        ++slotChangeSeq_;
        ++capacityReleaseSeq_;
    }
    slotAvailableCv_.notify_all();
    // Destroy previous worker captures/sessions outside poolMutex_.
    oldWorkers.clear();
    return summary;
}

size_t WorkerPool::WorkerCount() const {
    std::lock_guard<std::mutex> lock(poolMutex_);
    return workers_.size();
}

std::vector<std::shared_ptr<host::InferenceClient>> WorkerPool::SnapshotClients() const {
    std::lock_guard<std::mutex> lock(poolMutex_);
    std::vector<std::shared_ptr<host::InferenceClient>> out;
    out.reserve(workers_.size());
    for (const auto& w : workers_) out.push_back(w.client);
    return out;
}

std::vector<std::string> WorkerPool::SnapshotLogSources() const {
    std::lock_guard<std::mutex> lock(poolMutex_);
    std::vector<std::string> out;
    out.reserve(workers_.size());
    for (const auto& w : workers_) out.push_back(w.logSource);
    return out;
}

std::vector<WorkerPoolHealthSnap> WorkerPool::SnapshotForHealth() const {
    std::lock_guard<std::mutex> lock(poolMutex_);
    std::vector<WorkerPoolHealthSnap> out;
    out.reserve(workers_.size());
    for (const auto& w : workers_) {
        size_t lockedCount = 0;
        for (const auto& cs : w.cachedSessions) {
            if (cs.locked) ++lockedCount;
        }
        out.push_back(WorkerPoolHealthSnap{
            w.index, w.role, w.maxSessions, w.deviceSelector, w.logSource,
            w.client, w.model, w.activeSlots, w.cachedSessions.size(), lockedCount,
            w.prefixHits, w.cachedPromptTokens, w.totalServed, w.totalFailed, w.memoryInfo
        });
    }
    return out;
}

std::shared_ptr<host::InferenceClient> WorkerPool::WorkerClientAt(size_t workerIndex) const {
    std::lock_guard<std::mutex> lock(poolMutex_);
    if (workerIndex < workers_.size()) return workers_[workerIndex].client;
    return nullptr;
}

uint32_t WorkerPool::WorkerPrefillChunkSizeAt(size_t workerIndex, uint32_t fallbackChunkSize) const {
    std::lock_guard<std::mutex> lock(poolMutex_);
    if (workerIndex < workers_.size() && workers_[workerIndex].prefillChunkSize > 0) {
        return workers_[workerIndex].prefillChunkSize;
    }
    return fallbackChunkSize;
}

bool WorkerPool::LlmDomainDead() const {
    struct RoleClient { WorkerRole role; std::shared_ptr<host::InferenceClient> client; };
    std::vector<RoleClient> snap;
    bool pdMode = false;
    {
        std::lock_guard<std::mutex> lock(poolMutex_);
        pdMode = pdMode_;
        snap.reserve(workers_.size());
        for (const auto& w : workers_) snap.push_back({w.role, w.client});
    }
    if (snap.empty()) return false;
    size_t relevantCount = 0;
    size_t deadCount = 0;
    for (const auto& rc : snap) {
        if (pdMode && rc.role != WorkerRole::Decode) continue;
        ++relevantCount;
        if (!rc.client) { ++deadCount; continue; }
        const auto status = rc.client->Snapshot().status;
        if (status == wire::DomainStatus::Faulted || status == wire::DomainStatus::Closed) {
            ++deadCount;
        }
    }
    return relevantCount > 0 && deadCount == relevantCount;
}

bool WorkerPool::HasHealthyWorkersWithRole(WorkerRole role) const {
    std::vector<std::shared_ptr<host::InferenceClient>> clients;
    {
        std::lock_guard<std::mutex> lock(poolMutex_);
        for (const auto& w : workers_) {
            if (w.role == role && w.model && w.client) clients.push_back(w.client);
        }
    }
    for (const auto& c : clients) {
        if (c && c->Snapshot().status == wire::DomainStatus::Ready) return true;
    }
    return false;
}

size_t WorkerPool::EstimateBestPrefixLcp(WorkerRole role,
                                         const std::vector<int32_t>& prompt,
                                         const std::vector<VisionTokenSpan>& spans) const {
    if (prompt.size() <= 1) return 0;
    const auto promptHashes = ComputeBlockPrefixHashes(prompt);
    std::lock_guard<std::mutex> lock(poolMutex_);
    if (!reuseSessions_) return 0;
    const size_t maxPrefix = prompt.size() - 1;
    size_t bestLcp = 0;
    for (const auto& w : workers_) {
        if (w.role != role || !w.model) continue;
        for (const auto& cs : w.cachedSessions) {
            const size_t lcp = ComputeFastMultimodalPrefixLcp(
                cs.tokens, cs.blockPrefixHashes, cs.imageSpans, prompt, promptHashes, spans, maxPrefix);
            if (lcp > bestLcp) bestLcp = lcp;
        }
    }
    return bestLcp;
}

std::pair<size_t, size_t> WorkerPool::EstimateBestPdPrefixLcps(const std::vector<int32_t>& prompt,
                                                               const std::vector<VisionTokenSpan>& spans) const {
    if (prompt.size() <= 1) return {0u, 0u};
    const auto promptHashes = ComputeBlockPrefixHashes(prompt);
    std::lock_guard<std::mutex> lock(poolMutex_);
    if (!reuseSessions_) return {0u, 0u};
    const size_t maxPrefix = prompt.size() - 1;
    size_t bestDecodeLcp = 0;
    size_t bestPrefillLcp = 0;
    for (const auto& w : workers_) {
        if (!w.model || (w.role != WorkerRole::Decode && w.role != WorkerRole::Prefill)) continue;
        size_t& targetBest = (w.role == WorkerRole::Decode) ? bestDecodeLcp : bestPrefillLcp;
        for (const auto& cs : w.cachedSessions) {
            const size_t lcp = ComputeFastMultimodalPrefixLcp(
                cs.tokens, cs.blockPrefixHashes, cs.imageSpans, prompt, promptHashes, spans, maxPrefix);
            if (lcp > targetBest) targetBest = lcp;
        }
    }
    return {bestDecodeLcp, bestPrefillLcp};
}

TakeSessionResult WorkerPool::AcquireWorkerSession(
    const std::vector<int32_t>& prompt,
    const std::vector<VisionTokenSpan>& promptSpans,
    bool allowFullMatch,
    bool forceEvict,
    const std::vector<bool>& skipWorkers,
    std::optional<WorkerRole> requiredRole,
    bool allowReuse) {
    // Precompute incoming prompt block prefix hashes outside poolMutex_.
    const std::vector<PrefixBlockHash> promptHashes =
        (allowReuse && prompt.size() >= kPrefixBlockSize) ? ComputeBlockPrefixHashes(prompt) : std::vector<PrefixBlockHash>{};

    // Snapshot worker health outside poolMutex_ to preserve strict lock ordering.
    const auto snapClients = SnapshotClients();
    std::vector<bool> workerHealthy(snapClients.size(), false);
    for (size_t i = 0; i < snapClients.size(); ++i) {
        if (i < skipWorkers.size() && skipWorkers[i]) continue;
        if (snapClients[i] && snapClients[i]->Snapshot().status == wire::DomainStatus::Ready) {
            workerHealthy[i] = true;
        }
    }

    TakeSessionResult result;
    std::vector<std::string> diagLines;
    {
        std::lock_guard<std::mutex> lock(poolMutex_);
        const size_t W = workers_.size();
        if (W == 0) {
            result.noHealthyWorkers = true;
            return result;
        }
        size_t healthyCount = 0;
        size_t availableCount = 0;
        for (size_t wi = 0; wi < W; ++wi) {
            if (requiredRole && workers_[wi].role != *requiredRole) continue;
            const bool ok = wi < workerHealthy.size() && workerHealthy[wi] && workers_[wi].model != nullptr;
            if (!ok) continue;
            ++healthyCount;
            if (workers_[wi].activeSlots < workers_[wi].maxSessions) {
                ++availableCount;
            }
        }
        if (healthyCount == 0) {
            result.noHealthyWorkers = true;
            return result;
        }
        if (availableCount == 0) {
            result.allWorkersBusy = true;
            return result;
        }

        const size_t maxPrefix = allowFullMatch
            ? prompt.size()
            : (prompt.size() > 1 ? prompt.size() - 1 : 0);

        bool hasStrong = false;
        size_t strongWorker = 0;
        size_t strongSlot = 0;
        size_t strongBestLcp = 0;
        bool strongBestExact = false;
        size_t strongWorkerLoad = std::numeric_limits<size_t>::max();

        if (reuseSessions_ && allowReuse && maxPrefix > 0) {
            for (size_t wi = 0; wi < W; ++wi) {
                if (requiredRole && workers_[wi].role != *requiredRole) continue;
                if (!(wi < workerHealthy.size() && workerHealthy[wi] && workers_[wi].model)) continue;
                if (workers_[wi].activeSlots >= workers_[wi].maxSessions) continue;
                auto& csList = workers_[wi].cachedSessions;
                for (size_t si = 0; si < csList.size(); ++si) {
                    const auto& tokens = csList[si].tokens;
                    const auto& spans = csList[si].imageSpans;
                    const size_t lcp = ComputeFastMultimodalPrefixLcp(
                        tokens, csList[si].blockPrefixHashes, spans, prompt, promptHashes, promptSpans, maxPrefix);
                    const bool exact = (lcp == tokens.size());
                    const bool strong = !tokens.empty() &&
                        detail::IsStrongPrefixCacheMatch(lcp, tokens.size(), kSessionReuseMinPercent);
                    if (strong) {
                        const bool better = !hasStrong ||
                            lcp > strongBestLcp ||
                            (lcp == strongBestLcp && exact && !strongBestExact) ||
                            (lcp == strongBestLcp && exact == strongBestExact && workers_[wi].activeSlots < strongWorkerLoad);
                        if (better) {
                            hasStrong = true;
                            strongWorker = wi;
                            strongSlot = si;
                            strongBestLcp = lcp;
                            strongBestExact = exact;
                            strongWorkerLoad = workers_[wi].activeSlots;
                        }
                    }
                }
            }
        }

        size_t chosenWorker = 0;
        size_t selectedSlot = 0;
        size_t bestLcp = 0;
        bool bestExact = false;
        bool haveCachedCandidate = false;

        if (hasStrong) {
            chosenWorker = strongWorker;
            selectedSlot = strongSlot;
            bestLcp = strongBestLcp;
            bestExact = strongBestExact;
            haveCachedCandidate = true;
        } else {
            bool foundWorker = false;
            size_t bestLoad = std::numeric_limits<size_t>::max();
            bool bestNeedsEvict = true;
            bool bestCanSatisfy = false;
            size_t bestRrDist = std::numeric_limits<size_t>::max();
            for (size_t wi = 0; wi < W; ++wi) {
                if (requiredRole && workers_[wi].role != *requiredRole) continue;
                if (!(wi < workerHealthy.size() && workerHealthy[wi] && workers_[wi].model)) continue;
                if (workers_[wi].activeSlots >= workers_[wi].maxSessions) continue;
                const auto& w = workers_[wi];
                const uint32_t cap = w.sessionCapacity;
                bool hasEmptyIdle = false;
                for (const auto& cs : w.cachedSessions) {
                    if (!cs.locked && cs.tokens.empty() && cs.imageSpans.empty()) {
                        hasEmptyIdle = true;
                        break;
                    }
                }
                const bool needsEvict = !hasEmptyIdle && (w.cachedSessions.size() + w.activeSlots >= cap);
                bool hasUnlocked = false;
                for (const auto& cs : w.cachedSessions) {
                    if (!cs.locked) { hasUnlocked = true; break; }
                }
                const bool canSatisfy = (!needsEvict) || hasUnlocked;
                const size_t rrDist = (wi + W - (rrCursor_ % W)) % W;
                const bool better = !foundWorker ||
                    (canSatisfy && !bestCanSatisfy) ||
                    (canSatisfy == bestCanSatisfy && w.activeSlots < bestLoad) ||
                    (canSatisfy == bestCanSatisfy && w.activeSlots == bestLoad && !needsEvict && bestNeedsEvict) ||
                    (canSatisfy == bestCanSatisfy && w.activeSlots == bestLoad && needsEvict == bestNeedsEvict && rrDist < bestRrDist);
                if (better) {
                    foundWorker = true;
                    chosenWorker = wi;
                    bestLoad = w.activeSlots;
                    bestNeedsEvict = needsEvict;
                    bestCanSatisfy = canSatisfy;
                    bestRrDist = rrDist;
                }
            }
            rrCursor_ = (chosenWorker + 1) % W;

            auto& w = workers_[chosenWorker];
            if (reuseSessions_ && !w.cachedSessions.empty()) {
                for (size_t i = 0; i < w.cachedSessions.size(); ++i) {
                    if (!w.cachedSessions[i].locked &&
                        w.cachedSessions[i].tokens.empty() &&
                        w.cachedSessions[i].imageSpans.empty()) {
                        haveCachedCandidate = true;
                        selectedSlot = i;
                        bestLcp = 0;
                        bestExact = true;
                        break;
                    }
                }
                if (!haveCachedCandidate && (forceEvict || w.cachedSessions.size() + w.activeSlots >= w.sessionCapacity)) {
                    auto slotLcpAt = [&](size_t idx) noexcept -> size_t {
                        if (!allowReuse || maxPrefix == 0) return 0;
                        const auto& cs = w.cachedSessions[idx];
                        return ComputeFastMultimodalPrefixLcp(
                            cs.tokens, cs.blockPrefixHashes, cs.imageSpans, prompt, promptHashes, promptSpans, maxPrefix);
                    };
                    for (size_t i = 0; i < w.cachedSessions.size(); ++i) {
                        if (w.cachedSessions[i].locked) continue;
                        const size_t candLen = w.cachedSessions[i].tokens.size();
                        const size_t candLcp = slotLcpAt(i);
                        const bool promptMatch = maxPrefix > 0 &&
                            (static_cast<uint64_t>(candLcp) * 100ULL >= static_cast<uint64_t>(maxPrefix) * kSessionReuseMinPercent);
                        if (promptMatch && (!haveCachedCandidate || candLcp > bestLcp ||
                            (candLcp == bestLcp && candLen < w.cachedSessions[selectedSlot].tokens.size()))) {
                            haveCachedCandidate = true;
                            selectedSlot = i;
                            bestLcp = candLcp;
                            bestExact = (candLcp == candLen);
                        }
                    }
                    if (!haveCachedCandidate) {
                        for (size_t i = 0; i < w.cachedSessions.size(); ++i) {
                            if (w.cachedSessions[i].locked) continue;
                            const size_t candLen = w.cachedSessions[i].tokens.size();
                            const size_t candLcp = slotLcpAt(i);
                            const detail::PrefixCacheVictimCandidate cand{
                                w.cachedSessions[i].tokens.empty() && w.cachedSessions[i].imageSpans.empty(),
                                !w.cachedSessions[i].imageSpans.empty(),
                                candLen,
                                w.cachedSessions[i].lastUsedSeq,
                                candLcp,
                            };
                            bool betterVictim = !haveCachedCandidate;
                            if (!betterVictim) {
                                const detail::PrefixCacheVictimCandidate cur{
                                    w.cachedSessions[selectedSlot].tokens.empty() && w.cachedSessions[selectedSlot].imageSpans.empty(),
                                    !w.cachedSessions[selectedSlot].imageSpans.empty(),
                                    w.cachedSessions[selectedSlot].tokens.size(),
                                    w.cachedSessions[selectedSlot].lastUsedSeq,
                                    bestLcp,
                                };
                                betterVictim = detail::IsBetterPrefixCacheVictim(cand, cur);
                            }
                            if (betterVictim) {
                                haveCachedCandidate = true;
                                selectedSlot = i;
                                bestLcp = candLcp;
                                bestExact = (candLcp == candLen);
                            }
                        }
                    }
                }
            }
        }

        auto& target = workers_[chosenWorker];
        if (PrefixDiagEnabled()) {
            diagLines.reserve(target.cachedSessions.size() + 1);
            char buf[512];
            for (size_t i = 0; i < target.cachedSessions.size(); ++i) {
                const auto& tokens = target.cachedSessions[i].tokens;
                const auto& spans = target.cachedSessions[i].imageSpans;
                const size_t diagCommon = std::min(tokens.size(), prompt.size());
                size_t diverge = 0;
                while (diverge < diagCommon && tokens[diverge] == prompt[diverge]) ++diverge;
                const size_t slotLcp = (allowReuse && maxPrefix > 0)
                    ? ComputeFastMultimodalPrefixLcp(tokens, target.cachedSessions[i].blockPrefixHashes, spans,
                                                     prompt, promptHashes, promptSpans, maxPrefix)
                    : 0;
                const bool slotExact = (slotLcp == tokens.size());
                std::snprintf(buf, sizeof(buf),
                    "[PfxDiag] take worker=%zu slot=%zu cached_len=%zu cached_imgs=%zu locked=%d prompt_len=%zu prompt_imgs=%zu "
                    "diverge_at=%zu lcp=%zu exact=%d cached_tok=%lld prompt_tok=%lld",
                    chosenWorker, i, tokens.size(), spans.size(), target.cachedSessions[i].locked ? 1 : 0,
                    prompt.size(), promptSpans.size(), diverge, slotLcp, slotExact ? 1 : 0,
                    diverge < tokens.size() ? static_cast<long long>(tokens[diverge]) : -1LL,
                    diverge < prompt.size() ? static_cast<long long>(prompt[diverge]) : -1LL);
                diagLines.emplace_back(buf);
            }
            std::snprintf(buf, sizeof(buf),
                "[PfxDiag] take worker=%zu prompt_len=%zu prompt_imgs=%zu idle=%zu selected=%d selected_slot=%zu selected_len=%zu lcp=%zu exact=%d strong=%d force=%d",
                chosenWorker, prompt.size(), promptSpans.size(), target.cachedSessions.size(),
                haveCachedCandidate ? 1 : 0,
                haveCachedCandidate ? selectedSlot : 0,
                haveCachedCandidate ? target.cachedSessions[selectedSlot].tokens.size() : 0,
                haveCachedCandidate ? bestLcp : 0, haveCachedCandidate && bestExact ? 1 : 0,
                hasStrong ? 1 : 0, forceEvict ? 1 : 0);
            diagLines.emplace_back(buf);
        }

        result.workerIndex = chosenWorker;
        result.model = target.model;
        result.slotAcquired = true;
        ++target.activeSlots;
        if (haveCachedCandidate) {
            result.session = std::move(target.cachedSessions[selectedSlot].session);
            result.cachedTokens = target.cachedSessions[selectedSlot].tokens.size();
            result.cachedTokenIds = std::move(target.cachedSessions[selectedSlot].tokens);
            result.cachedImageSpans = std::move(target.cachedSessions[selectedSlot].imageSpans);
            result.commonPrefix = bestLcp;
            result.locked = target.cachedSessions[selectedSlot].locked;
            target.cachedSessions.erase(target.cachedSessions.begin() + static_cast<std::ptrdiff_t>(selectedSlot));
        }
    }
    for (const auto& line : diagLines) {
        AILA_LOG_WARN("%s", line.c_str());
    }
    return result;
}

void WorkerPool::ReleaseWorkerSlot(size_t workerIndex) noexcept {
    bool released = false;
    {
        std::lock_guard<std::mutex> lock(poolMutex_);
        if (workerIndex < workers_.size() && workers_[workerIndex].activeSlots > 0) {
            --workers_[workerIndex].activeSlots;
            ++slotChangeSeq_;
            ++capacityReleaseSeq_;
            released = true;
        }
    }
    if (released) {
        slotAvailableCv_.notify_all();
    }
}

void WorkerPool::RollbackWorkerSlot(size_t workerIndex) noexcept {
    bool rolledBack = false;
    {
        std::lock_guard<std::mutex> lock(poolMutex_);
        if (workerIndex < workers_.size() && workers_[workerIndex].activeSlots > 0) {
            --workers_[workerIndex].activeSlots;
            ++slotChangeSeq_;
            rolledBack = true;
        }
    }
    if (rolledBack) {
        slotAvailableCv_.notify_all();
    }
}

void WorkerPool::KeepSession(size_t workerIndex, CachedSession value,
                             std::chrono::milliseconds spillTimeout) {
    if (value.blockPrefixHashes.size() != value.tokens.size() / kPrefixBlockSize) {
        value.blockPrefixHashes = ComputeBlockPrefixHashes(value.tokens);
    }
    std::vector<CachedSession> evicted;
    const bool diag = PrefixDiagEnabled();
    size_t diagTokens = 0, diagImgs = 0, diagIdleBefore = 0, diagEvicted = 0;
    bool diagLocked = false, diagStored = false;
    uint32_t diagCap = 0;
    bool notifySlot = false;
    bool allowSpill = true;
    {
        std::lock_guard<std::mutex> lock(poolMutex_);
        allowSpill = !stopping_.load();
        bool keep = workerIndex < workers_.size() && reuseSessions_ &&
                    !stopping_.load() && workers_[workerIndex].maxSessions > 0;
        size_t evictedCount = 0;
        if (keep) {
            auto& csList = workers_[workerIndex].cachedSessions;
            const uint32_t workerCap = workers_[workerIndex].sessionCapacity;
            if (!value.tokens.empty() || !value.imageSpans.empty()) {
                value.lastUsedSeq = ++cacheLruSeq_;
            } else {
                value.lastUsedSeq = 0;
            }
            while (csList.size() >= workerCap) {
                std::optional<size_t> victim;
                for (size_t i = 0; i < csList.size(); ++i) {
                    if (csList[i].locked) continue;
                    if (!victim) {
                        victim = i;
                        continue;
                    }
                    const detail::PrefixCacheVictimCandidate cand{
                        csList[i].tokens.empty() && csList[i].imageSpans.empty(),
                        !csList[i].imageSpans.empty(),
                        csList[i].tokens.size(),
                        csList[i].lastUsedSeq,
                        0,
                    };
                    const detail::PrefixCacheVictimCandidate cur{
                        csList[*victim].tokens.empty() && csList[*victim].imageSpans.empty(),
                        !csList[*victim].imageSpans.empty(),
                        csList[*victim].tokens.size(),
                        csList[*victim].lastUsedSeq,
                        0,
                    };
                    if (detail::IsBetterPrefixCacheVictim(cand, cur)) {
                        victim = i;
                    }
                }
                if (!victim) {
                    keep = false;
                    break;
                }
                if (csList[*victim].session) {
                    evicted.push_back(std::move(csList[*victim]));
                }
                csList.erase(csList.begin() + static_cast<std::ptrdiff_t>(*victim));
                ++evictedCount;
            }
            if (diag) {
                diagTokens = value.tokens.size();
                diagImgs = value.imageSpans.size();
                diagLocked = value.locked;
                diagIdleBefore = csList.size() + evictedCount;
                diagCap = workerCap;
                diagEvicted = evictedCount;
                diagStored = keep;
            }
            if (keep) {
                const bool unlocked = !value.locked;
                csList.push_back(std::move(value));
                ++slotChangeSeq_;
                if (unlocked || evictedCount > 0) {
                    ++capacityReleaseSeq_;
                }
                notifySlot = true;
            } else if (value.session) {
                evicted.push_back(std::move(value));
            }
        } else if (value.session) {
            evicted.push_back(std::move(value));
        }
    }
    if (notifySlot) {
        slotAvailableCv_.notify_all();
    }
    if (diag) {
        AILA_LOG_WARN("[PfxDiag] keep worker=%zu tokens=%zu imgs=%zu locked=%d idle_before=%zu cap=%u evicted=%zu stored=%d",
            workerIndex, diagTokens, diagImgs, diagLocked ? 1 : 0,
            diagIdleBefore, diagCap, diagEvicted, diagStored ? 1 : 0);
    }
    bool releasedEvicted = false;
    for (auto& cs : evicted) {
        if (!cs.session) continue;
        bool queued = false;
        if (allowSpill && ShouldAttemptSpill(workerIndex, cs.tokens.size(), !cs.imageSpans.empty())) {
            const auto prio = cs.locked
                ? StateEntryPriority::Pinned
                : (cs.tokens.size() >= detail::kLongConversationProtectTokens
                       ? StateEntryPriority::LongConversation
                       : StateEntryPriority::Normal);
            if (stateStore_.WouldAdmit(cs.tokens.size(), 1, prio, false)) {
                queued = EnqueueSmartSpill(workerIndex, cs.session, std::move(cs.tokens),
                                           std::move(cs.imageSpans), spillTimeout, prio);
            }
        }
        if (!queued) {
            cs.session->Release();
            releasedEvicted = true;
        }
    }
    if (releasedEvicted) {
        {
            std::lock_guard<std::mutex> lock(poolMutex_);
            ++capacityReleaseSeq_;
        }
        slotAvailableCv_.notify_all();
    }
}

bool WorkerPool::SetCachedSessionLock(uint64_t publicSessionId, bool locked) {
    if (publicSessionId == 0) return false;
    bool unlockedNotify = false;
    bool found = false;
    {
        std::lock_guard<std::mutex> lock(poolMutex_);
        for (size_t wi = 0; wi < workers_.size() && !found; ++wi) {
            for (auto& cs : workers_[wi].cachedSessions) {
                if (cs.session && EncodePublicSessionIdLocked(wi, cs.session->Info().sessionId) == publicSessionId) {
                    const bool wasLocked = cs.locked;
                    cs.locked = locked;
                    if (wasLocked && !locked) {
                        ++slotChangeSeq_;
                        ++capacityReleaseSeq_;
                        unlockedNotify = true;
                    }
                    found = true;
                    break;
                }
            }
        }
    }
    if (unlockedNotify) {
        slotAvailableCv_.notify_all();
    }
    return found;
}

bool WorkerPool::HasUnlockedCachedSession(std::optional<size_t> workerIndex) const {
    std::lock_guard<std::mutex> lock(poolMutex_);
    if (workerIndex) {
        if (*workerIndex >= workers_.size()) return false;
        return std::any_of(workers_[*workerIndex].cachedSessions.begin(),
            workers_[*workerIndex].cachedSessions.end(),
            [](const CachedSession& cs) { return !cs.locked; });
    }
    for (const auto& w : workers_) {
        if (std::any_of(w.cachedSessions.begin(), w.cachedSessions.end(),
                        [](const CachedSession& cs) { return !cs.locked; })) {
            return true;
        }
    }
    return false;
}

bool WorkerPool::HasAvailableOrUnlockedSlot(std::optional<size_t> workerIndex, uint32_t defaultSessionCapacity) const {
    std::lock_guard<std::mutex> lock(poolMutex_);
    auto checkWorker = [&](const LlmWorkerInstance& w) {
        for (const auto& cs : w.cachedSessions) {
            if (!cs.locked) return true;
        }
        const uint32_t cap = w.sessionCapacity > 0 ? w.sessionCapacity : defaultSessionCapacity;
        return w.cachedSessions.size() < cap;
    };
    if (workerIndex) {
        return *workerIndex < workers_.size() && checkWorker(workers_[*workerIndex]);
    }
    for (const auto& w : workers_) {
        if (checkWorker(w)) return true;
    }
    return false;
}

void WorkerPool::RecordCacheHit(size_t workerIndex, uint64_t reusedTokens) {
    std::lock_guard<std::mutex> lock(poolMutex_);
    if (reusedTokens) ++prefixHits_;
    cachedPromptTokens_ += reusedTokens;
    if (workerIndex < workers_.size()) {
        workers_[workerIndex].cachedPromptTokens += reusedTokens;
        if (reusedTokens) ++workers_[workerIndex].prefixHits;
    }
}

void WorkerPool::RecordWorkerOutcome(size_t workerIndex, bool failed) {
    std::lock_guard<std::mutex> lock(poolMutex_);
    if (workerIndex < workers_.size()) {
        if (failed) ++workers_[workerIndex].totalFailed;
        else ++workers_[workerIndex].totalServed;
    }
}

void WorkerPool::ApplyMemorySamples(const std::vector<WorkerMemorySampleResult>& perWorker,
                                    std::vector<std::string>& warningsOut) {
    std::lock_guard<std::mutex> lock(poolMutex_);
    for (size_t i = 0; i < perWorker.size() && i < workers_.size(); ++i) {
        auto& w = workers_[i];
        w.memoryInfo = perWorker[i].info;
        w.memoryError = perWorker[i].error;
        ++w.memorySamples;
        if (perWorker[i].error) {
            ++w.memoryFailures;
            warningsOut.push_back("Runtime memory query failed on " + w.logSource + " (" +
                perWorker[i].error + (perWorker[i].errorDetail.empty() ? "" : (": " + perWorker[i].errorDetail)) + ")");
        } else if (w.memoryInfo && w.memoryInfo->state == wire::RuntimeMemoryState::Busy) {
            ++w.memoryBusySamples;
        }
    }
}

std::vector<std::optional<uint32_t>> WorkerPool::LookupVisionTokenCounts(const std::vector<std::string>& hashes) const {
    std::lock_guard<std::mutex> lock(poolMutex_);
    std::vector<std::optional<uint32_t>> out;
    out.reserve(hashes.size());
    for (const auto& h : hashes) {
        const auto it = visionTokenCountCache_.find(h);
        if (it != visionTokenCountCache_.end()) out.push_back(it->second);
        else out.push_back(std::nullopt);
    }
    return out;
}

void WorkerPool::RememberVisionTokenCounts(const std::vector<std::string>& hashes, const std::vector<uint32_t>& counts) {
    if (hashes.size() != counts.size()) return;
    std::lock_guard<std::mutex> lock(poolMutex_);
    constexpr size_t kMaxCachedVisionImages = 256;
    for (size_t i = 0; i < hashes.size(); ++i) {
        if (hashes[i].empty() || counts[i] == 0) continue;
        const auto [it, inserted] = visionTokenCountCache_.emplace(hashes[i], counts[i]);
        if (inserted) {
            visionTokenCountOrder_.push_back(hashes[i]);
            while (visionTokenCountOrder_.size() > kMaxCachedVisionImages) {
                visionTokenCountCache_.erase(visionTokenCountOrder_.front());
                visionTokenCountOrder_.pop_front();
            }
        } else {
            it->second = counts[i];
        }
    }
}

void WorkerPool::ClearVisionTokenCountCache() {
    std::lock_guard<std::mutex> lock(poolMutex_);
    visionTokenCountCache_.clear();
    visionTokenCountOrder_.clear();
}

void WorkerPool::RecordPdRouted(uint64_t bytes, uint64_t us) noexcept {
    pdRoutedRequests_.fetch_add(1);
    pdLastTransferBytes_.store(bytes);
    pdLastTransferUs_.store(us);
}

PdMetricsSnapshot WorkerPool::SnapshotPdMetrics() const noexcept {
    return {pdRoutedRequests_.load(), pdBypassedRequests_.load(), pdFallbackRequests_.load(),
            pdLastTransferBytes_.load(), pdLastTransferUs_.load()};
}

std::string WorkerPool::NextPdTransferKey() {
    const uint64_t seq = ++pdTransferSeq_;
    return "aila_pd_" + std::to_string(CurrentPid()) + "_" + std::to_string(seq);
}

bool WorkerPool::EnqueuePdRelease(size_t workerIndex,
                                  std::shared_ptr<host::InferenceClient> client,
                                  std::string key) noexcept {
    if (!client || key.empty()) return false;
    try {
        std::lock_guard<std::mutex> lock(pdReleaseMutex_);
        if (pdReleaseStop_) return false;
        if (!pdReleaseThread_.joinable()) {
            pdReleaseThread_ = std::thread([this] { PdReleaseLoop(); });
        }
        pdReleaseQueue_.push_back(PdReleaseJob{workerIndex, std::move(client), std::move(key)});
        try {
            ++pdPendingReleaseByWorker_[workerIndex];
        } catch (...) {
            pdReleaseQueue_.pop_back();
            throw;
        }
    } catch (...) {
        return false;
    }
    pdReleaseCv_.notify_one();
    return true;
}

void WorkerPool::WaitForPendingPdRelease(size_t workerIndex, std::chrono::milliseconds timeout) {
    std::unique_lock<std::mutex> lock(pdReleaseMutex_);
    pdReleaseCv_.wait_for(lock, timeout, [&] {
        auto it = pdPendingReleaseByWorker_.find(workerIndex);
        return it == pdPendingReleaseByWorker_.end() || it->second == 0;
    });
}

void WorkerPool::StopPdReleaseThread(bool permanent) noexcept {
    {
        std::lock_guard<std::mutex> lock(pdReleaseMutex_);
        pdReleaseStop_ = true;
    }
    pdReleaseCv_.notify_all();
    if (pdReleaseThread_.joinable()) {
        try { pdReleaseThread_.join(); } catch (...) {}
    }
    if (!permanent) {
        std::lock_guard<std::mutex> lock(pdReleaseMutex_);
        pdReleaseStop_ = false;
    }
}

void WorkerPool::PdReleaseLoop() noexcept {
    for (;;) {
        PdReleaseJob job;
        {
            std::unique_lock<std::mutex> lock(pdReleaseMutex_);
            pdReleaseCv_.wait(lock, [&] { return !pdReleaseQueue_.empty() || pdReleaseStop_; });
            if (pdReleaseQueue_.empty()) {
                if (pdReleaseStop_) return;
                continue;
            }
            job = std::move(pdReleaseQueue_.front());
            pdReleaseQueue_.pop_front();
        }
        try {
            if (job.client) job.client->ReleaseTransfer(std::move(job.key), 5s);
        } catch (...) {}
        {
            std::lock_guard<std::mutex> lock(pdReleaseMutex_);
            auto it = pdPendingReleaseByWorker_.find(job.workerIndex);
            if (it != pdPendingReleaseByWorker_.end() && it->second > 0) {
                if (--it->second == 0) pdPendingReleaseByWorker_.erase(it);
            }
        }
        pdReleaseCv_.notify_all();
    }
}

PoolTelemetryData WorkerPool::CaptureTelemetryData(
    const std::vector<host::InferenceClientSnapshot>& workerIpcSnaps,
    const std::vector<TelemetryActiveSnap>& activeSlots) const {
    PoolTelemetryData data;
    std::lock_guard<std::mutex> lock(poolMutex_);
    data.workerCount = workers_.size();
    data.totalPrefixHits = prefixHits_;
    data.totalCachedPromptTokens = cachedPromptTokens_;
    data.workerLogSources.reserve(workers_.size());
    data.workers.reserve(workers_.size());
    for (size_t wi = 0; wi < workers_.size(); ++wi) {
        const auto& w = workers_[wi];
        data.workerLogSources.push_back(w.logSource);
        data.totalIdleCached += w.cachedSessions.size();
        for (const auto& cs : w.cachedSessions) {
            TelemetryCachedSlotSnap c;
            c.workerIndex = wi;
            c.sessionId = cs.session ? EncodePublicSessionIdLocked(wi, cs.session->Info().sessionId) : 0;
            c.locked = cs.locked;
            c.ctxUsed = static_cast<uint64_t>(cs.tokens.size());
            data.cachedSlots.push_back(c);
        }
        double wLiveTps = 0.0;
        for (const auto& a : activeSlots) {
            if (a.workerIndex && *a.workerIndex == wi && a.hasFirstToken) {
                wLiveTps += a.liveDecodeTps;
            }
        }
        uint64_t wUsmBytes = 0;
        if (w.memoryInfo && w.memoryInfo->usage) {
            wUsmBytes = w.memoryInfo->usage->deviceBytes;
        } else if (w.model && w.model->Info().memory) {
            wUsmBytes = w.model->Info().memory->residentDeviceBytes;
        }
        if (w.model && w.model->Info().memory) {
            data.fallbackUsmDeviceBytes += w.model->Info().memory->residentDeviceBytes;
        }
        TelemetryWorkerSnap ws;
        ws.index = wi;
        ws.role = w.role;
        ws.deviceSelector = w.deviceSelector;
        ws.status = wi < workerIpcSnaps.size()
            ? std::string(wire::to_string(workerIpcSnaps[wi].status))
            : std::string("unknown");
        ws.activeRequests = w.activeSlots;
        ws.maxSessions = w.maxSessions;
        ws.cachedSessions = w.cachedSessions.size();
        ws.prefixHits = w.prefixHits;
        ws.reusedTokens = w.cachedPromptTokens;
        ws.totalServed = w.totalServed;
        ws.totalFailed = w.totalFailed;
        ws.liveDecodeTokPerS = wLiveTps;
        ws.usmDeviceBytes = wUsmBytes;
        data.workers.push_back(std::move(ws));
    }
    return data;
}

bool WorkerPool::TeardownWorkersInternal(std::chrono::milliseconds shutdownTimeout, bool permanent) {
    StopSmartSpillThread(/*drain=*/!permanent);
    StopPdReleaseThread(permanent);
    std::vector<std::shared_ptr<runtime::InferenceSession>> sessionsToRelease;
    std::vector<std::shared_ptr<runtime::InferenceModel>> modelsToRelease;
    std::vector<std::pair<std::string, std::shared_ptr<runtime::InferenceClient>>> clientsToShutdown;
    std::vector<std::unique_ptr<WorkerTelemetryCapture>> telemetriesToStop;
    std::vector<std::unique_ptr<detail::WorkerLogCapture>> logsToStop;
    {
        std::lock_guard<std::mutex> lock(poolMutex_);
        if (permanent) {
            permanentStopped_ = true;
            stopping_.store(true);
            if (shutdownCompleted_) return true;
            shutdownCompleted_ = true;
        }
        for (auto& w : workers_) {
            for (auto& cs : w.cachedSessions) {
                if (cs.session) sessionsToRelease.push_back(std::move(cs.session));
            }
            w.cachedSessions.clear();
            if (w.workerTelemetry) telemetriesToStop.push_back(std::move(w.workerTelemetry));
            if (w.workerLog) logsToStop.push_back(std::move(w.workerLog));
            if (w.model) modelsToRelease.push_back(w.model);
            if (w.client) {
                const std::string src = w.logSource.empty() ? std::string("worker:llm") : w.logSource;
                clientsToShutdown.emplace_back(src, w.client);
            }
        }
        if (!permanent) {
            workers_.clear();
            ++slotChangeSeq_;
            ++capacityReleaseSeq_;
        }
    }
    slotAvailableCv_.notify_all();
    for (auto& t : telemetriesToStop) t->Stop();
    for (auto& s : sessionsToRelease) s->Release();
    for (auto& m : modelsToRelease) m->Release();
    bool graceful = true;
    for (auto& [src, c] : clientsToShutdown) {
        try {
            c->Shutdown(shutdownTimeout);
        } catch (const std::exception& error) {
            graceful = false;
            DefaultServerLog().Error(src, std::string("Worker shutdown error: ") + error.what());
        } catch (...) {
            graceful = false;
            DefaultServerLog().Error(src, "Worker shutdown error: unknown exception");
        }
    }
    logsToStop.clear();
    if (permanent) {
        stateStore_.WaitDiskIdle();
    }
    return graceful;
}

bool WorkerPool::SuspendAllWorkers(std::chrono::milliseconds shutdownTimeout) {
    return TeardownWorkersInternal(shutdownTimeout, /*permanent=*/false);
}

bool WorkerPool::ShutdownAllWorkers(std::chrono::milliseconds shutdownTimeout) {
    return TeardownWorkersInternal(shutdownTimeout, /*permanent=*/true);
}

} // namespace aila::server
