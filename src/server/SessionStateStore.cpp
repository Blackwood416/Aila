#include "server/SessionStateStore.hpp"

#include "base/Profiling.hpp"

#include <algorithm>
#include <unordered_set>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <system_error>

namespace aila::server {
namespace {

constexpr char kMetaMagic[8] = {'A', 'I', 'L', 'A', 'S', 'M', '0', '1'};
constexpr uint32_t kMetaVersion = 1;

uint64_t NowMs() {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count());
}

void DeleteFiles(const std::vector<std::filesystem::path>& paths) noexcept {
    for (const auto& path : paths) {
        if (path.empty()) continue;
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
}

void AppendBytes(std::vector<uint8_t>& out, const void* data, size_t size) {
    if (size == 0) return;
    const size_t pos = out.size();
    out.resize(pos + size);
    std::memcpy(out.data() + pos, data, size);
}

template <typename T>
void AppendPod(std::vector<uint8_t>& out, const T& val) {
    static_assert(std::is_trivially_copyable_v<T>);
    AppendBytes(out, &val, sizeof(T));
}

bool ReadExact(std::istream& in, void* dst, size_t size) {
    if (size == 0) return true;
    in.read(static_cast<char*>(dst), static_cast<std::streamsize>(size));
    return static_cast<size_t>(in.gcount()) == size && in.good();
}

bool AtomicRenameReplace(const std::filesystem::path& src, const std::filesystem::path& dst) noexcept {
    std::error_code ec;
    std::filesystem::rename(src, dst, ec);
    if (!ec) return true;
    std::error_code rmEc;
    std::filesystem::remove(dst, rmEc);
    ec.clear();
    std::filesystem::rename(src, dst, ec);
    if (!ec) return true;
    // Cross-volume (EXDEV) fallback: copy to sibling tmp on destination filesystem, then rename.
    auto copyTmp = dst;
    copyTmp += ".xdev.tmp";
    std::error_code cpEc;
    std::filesystem::copy_file(src, copyTmp, std::filesystem::copy_options::overwrite_existing, cpEc);
    if (!cpEc) {
        ec.clear();
        std::filesystem::rename(copyTmp, dst, ec);
        if (!ec) {
            std::filesystem::remove(src, rmEc);
            return true;
        }
        std::filesystem::remove(copyTmp, rmEc);
    }
    std::filesystem::remove(src, rmEc);
    return false;
}

uint64_t HashFileFastChecksum(const std::filesystem::path& path, size_t* outSize = nullptr) {
    std::error_code ec;
    const auto sz = std::filesystem::file_size(path, ec);
    if (ec || sz == 0) return 0;
    if (outSize) *outSize = static_cast<size_t>(sz);
    std::ifstream in(path, std::ios::binary);
    if (!in.is_open()) return 0;
    aila::state::FastChecksum64 hasher;
    std::vector<uint8_t> buf((std::min<size_t>)(static_cast<size_t>(sz), 1u << 20));
    size_t rem = static_cast<size_t>(sz);
    while (rem > 0) {
        const size_t n = (std::min)(rem, buf.size());
        in.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(n));
        if (static_cast<size_t>(in.gcount()) != n) return 0;
        hasher.Update(buf.data(), n);
        rem -= n;
    }
    return hasher.Digest();
}

} // namespace

std::string SessionStateStore::FingerprintDirName(const std::string& fingerprint) {
    if (fingerprint.size() >= 16) {
        bool allHex = true;
        for (size_t i = 0; i < 16; ++i) {
            const char c = fingerprint[i];
            if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F'))) {
                allHex = false;
                break;
            }
        }
        if (allHex) return fingerprint.substr(0, 16);
    }
    return aila::state::Sha256::HashHex(fingerprint).substr(0, 16);
}

std::string SessionStateStore::StateFileName(uint64_t id) {
    return "entry_" + std::to_string(id) + ".state";
}

std::string SessionStateStore::MetaFileName(uint64_t id) {
    return "entry_" + std::to_string(id) + ".meta";
}

std::vector<SessionStateStore::BlockHashPair> SessionStateStore::ComputeBlockHashes(
    const std::vector<int32_t>& tokens) {
    const size_t blocks = tokens.size() / kPrefixBlockTokens;
    std::vector<BlockHashPair> out;
    out.reserve(blocks);
    uint64_t h1 = 0xcbf29ce484222325ULL;
    uint64_t h2 = 0x84222325cbf29ce4ULL;
    for (size_t b = 0; b < blocks; ++b) {
        const int32_t* ptr = tokens.data() + b * kPrefixBlockTokens;
        h1 = aila::state::FastChecksum64::Hash(ptr, kPrefixBlockTokens * sizeof(int32_t), h1);
        h2 = aila::state::FastChecksum64::Hash(ptr, kPrefixBlockTokens * sizeof(int32_t), h2 ^ 0x9E3779B97F4A7C15ULL);
        out.push_back({h1, h2});
    }
    return out;
}

uint64_t SessionStateStore::ContentKey(const std::vector<int32_t>& tokens) noexcept {
    if (tokens.empty()) return 0;
    return aila::state::FastChecksum64::Hash(
        tokens.data(), tokens.size() * sizeof(int32_t),
        0x517CC1B727220A95ULL ^ static_cast<uint64_t>(tokens.size()));
}

double SessionStateStore::HitMultiplier(uint64_t hits) noexcept {
    return 1.0 + 0.5 * std::log2(1.0 + static_cast<double>(hits));
}

int SessionStateStore::EffectivePriorityRank(const Entry& e, size_t protectTokens) noexcept {
    if (e.yieldPreserved) return 4;
    if (e.pinned) return 3;
    if (e.priority == StateEntryPriority::YieldPreserved) return 4;
    if (e.priority == StateEntryPriority::Pinned) return 3;
    if (e.priority == StateEntryPriority::LongConversation || e.tokens.size() >= protectTokens) return 2;
    return 1;
}

int SessionStateStore::IncomingPriorityRank(size_t tokenCount, StateEntryPriority prio,
                                            size_t protectTokens) noexcept {
    if (prio == StateEntryPriority::YieldPreserved) return 4;
    if (prio == StateEntryPriority::Pinned) return 3;
    if (prio == StateEntryPriority::LongConversation || tokenCount >= protectTokens) return 2;
    return 1;
}

size_t SessionStateStore::ComputeUsablePrefix(
    const Entry& entry, size_t lcp, size_t minRequired, bool allowPartial) noexcept {
    const size_t len = entry.tokens.size();
    if (lcp >= len) {
        return len >= minRequired ? len : 0;
    }
    if (!allowPartial) return 0;
    switch (entry.truncationMode) {
        case aila::state::StateTruncationMode::ExactOnly:
            return 0;
        case aila::state::StateTruncationMode::Arbitrary:
            return lcp >= minRequired ? lcp : 0;
        case aila::state::StateTruncationMode::Checkpoints: {
            if (entry.checkpointLengths.empty()) return 0;
            // checkpointLengths is sorted ascending; pick largest checkpoint <= lcp.
            auto it = std::upper_bound(entry.checkpointLengths.begin(),
                                       entry.checkpointLengths.end(),
                                       static_cast<uint32_t>(lcp));
            if (it == entry.checkpointLengths.begin()) return 0;
            const size_t bestCk = static_cast<size_t>(*std::prev(it));
            return bestCk >= minRequired ? bestCk : 0;
        }
    }
    return 0;
}

struct SessionStateStore::FileLeaseRegistry {
    std::mutex mtx;
    std::unordered_map<std::string, size_t> activeReads;
    std::unordered_map<std::string, std::filesystem::path> deferredDeletes;

    void TryFlushDeferredLocked() {
        for (auto it = deferredDeletes.begin(); it != deferredDeletes.end();) {
            if (activeReads.find(it->first) != activeReads.end()) {
                ++it;
                continue;
            }
            std::error_code ec;
            const bool removed = std::filesystem::remove(it->second, ec);
            if (removed || !std::filesystem::exists(it->second, ec)) {
                it = deferredDeletes.erase(it);
            } else {
                ++it;
            }
        }
    }
};

void SessionStateStore::DeleteOrDeferFiles(const std::vector<std::filesystem::path>& paths) {
    if (!fileLeases_) {
        DeleteFiles(paths);
        return;
    }
    std::vector<std::filesystem::path> immediate;
    {
        std::lock_guard<std::mutex> lock(fileLeases_->mtx);
        fileLeases_->TryFlushDeferredLocked();
        for (const auto& p : paths) {
            if (p.empty()) continue;
            const std::string key = p.u8string();
            if (fileLeases_->activeReads.find(key) != fileLeases_->activeReads.end()) {
                fileLeases_->deferredDeletes[key] = p;
            } else {
                immediate.push_back(p);
            }
        }
    }
    for (const auto& p : immediate) {
        std::error_code ec;
        std::filesystem::remove(p, ec);
        if (ec && std::filesystem::exists(p, ec)) {
            std::lock_guard<std::mutex> lock(fileLeases_->mtx);
            fileLeases_->deferredDeletes[p.u8string()] = p;
        }
    }
}

std::shared_ptr<void> SessionStateStore::AcquireDiskReadLease(const std::filesystem::path& statePath) {
    if (!fileLeases_ || statePath.empty()) return nullptr;
    const std::string key = statePath.u8string();
    auto reg = fileLeases_;
    {
        std::lock_guard<std::mutex> lock(reg->mtx);
        ++reg->activeReads[key];
    }
    return std::shared_ptr<void>(nullptr, [reg, key](void*) {
        std::filesystem::path toRemove;
        {
            std::lock_guard<std::mutex> lock(reg->mtx);
            auto it = reg->activeReads.find(key);
            if (it != reg->activeReads.end()) {
                if (it->second <= 1) {
                    reg->activeReads.erase(it);
                    auto dit = reg->deferredDeletes.find(key);
                    if (dit != reg->deferredDeletes.end()) {
                        toRemove = dit->second;
                        reg->deferredDeletes.erase(dit);
                    }
                } else {
                    --it->second;
                }
            }
        }
        if (!toRemove.empty()) {
            std::error_code ec;
            std::filesystem::remove(toRemove, ec);
            if (ec && std::filesystem::exists(toRemove, ec)) {
                std::lock_guard<std::mutex> lock(reg->mtx);
                reg->deferredDeletes[key] = toRemove;
            }
        }
    });
}

SessionStateStore::SessionStateStore(StateCacheConfig config)
    : fileLeases_(std::make_shared<FileLeaseRegistry>()) {
    Configure(std::move(config));
}

SessionStateStore::~SessionStateStore() {
    WaitDiskIdle();
    {
        std::lock_guard<std::mutex> lock(diskMutex_);
        diskStop_ = true;
    }
    diskCv_.notify_all();
    if (diskThread_.joinable()) {
        try { diskThread_.join(); } catch (...) {}
    }
}

void SessionStateStore::EnsureDiskThreadStarted() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!config_.enabled || config_.diskBytes == 0 || config_.diskDir.empty()) return;
    }
    std::lock_guard<std::mutex> lock(diskMutex_);
    if (diskThreadStarted_) return;
    diskStop_ = false;
    diskThreadStarted_ = true;
    try {
        diskThread_ = std::thread([this] { DiskWriterLoop(); });
    } catch (...) {
        diskThreadStarted_ = false;
    }
}

void SessionStateStore::Configure(StateCacheConfig config) {
    WaitDiskIdle();
    std::vector<std::filesystem::path> filesToDelete;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        ++storeGeneration_;
        config_ = std::move(config);
        entries_.clear();
        frequency_.clear();
        frequencyOrder_.clear();
        ramBytesUsed_ = 0;
        diskBytesUsed_ = 0;
        diskPendingBytes_ = 0;
        useSeq_ = 0;
        if (config_.enabled && config_.diskBytes > 0 && !config_.diskDir.empty()) {
            std::error_code ec;
            std::filesystem::create_directories(config_.diskDir / ".staging", ec);
            if (!ec) ScanDiskLocked(filesToDelete);
        }
    }
    DeleteOrDeferFiles(filesToDelete);
    EnsureDiskThreadStarted();
}

StateCacheConfig SessionStateStore::Config() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return config_;
}

bool SessionStateStore::ShouldSpill(size_t tokenLen, bool hasImages,
                                    bool hasStateTransfer, bool bypassMinTokens) const noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!config_.enabled || !hasStateTransfer || hasImages) return false;
    if (config_.ramBytes == 0 && config_.diskBytes == 0) return false;
    if (tokenLen == 0) return false;
    return bypassMinTokens ? true : (tokenLen >= config_.minTokens);
}

size_t SessionStateStore::QueueLimitBytesLocked() const noexcept {
    if (config_.diskQueueMaxBytes == 0) return config_.diskBytes;
    return (std::min)(config_.diskBytes, config_.diskQueueMaxBytes);
}

double SessionStateStore::EntryDensityLocked(const Entry& entry) const noexcept {
    double value = static_cast<double>(entry.tokens.size()) * HitMultiplier(entry.hitCount);
    const int rank = EffectivePriorityRank(entry, config_.protectTokens);
    if (rank >= 4) value *= 64.0;
    else if (rank == 3) value *= 16.0;
    else if (rank == 2) value *= 4.0;
    const uint64_t age = useSeq_ >= entry.lastUsedSeq ? useSeq_ - entry.lastUsedSeq : 0;
    const double recency = 0.75 + 0.25 * std::exp(-static_cast<double>(age) / 512.0);
    return value * recency / static_cast<double>((std::max<size_t>)(1, entry.payloadBytes));
}

double SessionStateStore::IncomingDensity(size_t tokenCount, size_t payloadBytes,
                                          uint64_t hits, StateEntryPriority prio) const noexcept {
    double value = static_cast<double>(tokenCount) * HitMultiplier(hits);
    const int rank = IncomingPriorityRank(tokenCount, prio, config_.protectTokens);
    if (rank >= 4) value *= 64.0;
    else if (rank == 3) value *= 16.0;
    else if (rank == 2) value *= 4.0;
    return value / static_cast<double>((std::max<size_t>)(1, payloadBytes));
}

uint32_t SessionStateStore::FrequencyForLocked(uint64_t key) const noexcept {
    const auto it = frequency_.find(key);
    return it == frequency_.end() ? 0u : it->second;
}

void SessionStateStore::RememberUseLocked(uint64_t key) {
    constexpr size_t kMaxFrequencyKeys = 1024;
    auto it = frequency_.find(key);
    if (it != frequency_.end()) {
        if (it->second < (std::numeric_limits<uint32_t>::max)()) ++it->second;
        return;
    }
    frequency_.emplace(key, 1u);
    frequencyOrder_.push_back(key);
    while (frequencyOrder_.size() > kMaxFrequencyKeys) {
        frequency_.erase(frequencyOrder_.front());
        frequencyOrder_.pop_front();
    }
}

bool SessionStateStore::WouldAdmit(size_t tokenCount, size_t payloadBytes,
                                   StateEntryPriority priority, bool forcePersistToDisk) const {
    if (tokenCount == 0 || payloadBytes == 0) return false;
    std::lock_guard<std::mutex> lock(mutex_);
    if (!config_.enabled) return false;
    const bool bypassMin = (priority == StateEntryPriority::Pinned ||
                            priority == StateEntryPriority::YieldPreserved ||
                            forcePersistToDisk);
    if (!bypassMin && tokenCount < config_.minTokens) return false;
    const int inRank = IncomingPriorityRank(tokenCount, priority, config_.protectTokens);
    const double inDensity = IncomingDensity(tokenCount, payloadBytes, 0, priority);

    if (config_.ramBytes > 0 && payloadBytes <= config_.ramBytes) {
        if (ramBytesUsed_ + payloadBytes <= config_.ramBytes) return true;
        size_t freeable = 0;
        for (const auto& [id, e] : entries_) {
            (void)id;
            if (!e.ramBytes) continue;
            const int eRank = EffectivePriorityRank(e, config_.protectTokens);
            if (e.onDisk || eRank < inRank || (eRank == inRank && EntryDensityLocked(e) <= inDensity)) {
                freeable += e.payloadBytes;
            }
        }
        if (ramBytesUsed_ - (std::min)(ramBytesUsed_, freeable) + payloadBytes <= config_.ramBytes) {
            return true;
        }
    }
    if (config_.diskBytes > 0 && !config_.diskDir.empty() && payloadBytes <= config_.diskBytes &&
        (forcePersistToDisk || priority == StateEntryPriority::YieldPreserved ||
         tokenCount >= config_.diskMinTokens)) {
        if (diskPendingBytes_ + payloadBytes > QueueLimitBytesLocked()) return false;
        const size_t used = diskBytesUsed_ + diskPendingBytes_;
        if (used + payloadBytes <= config_.diskBytes) return true;
        size_t freeable = 0;
        for (const auto& [id, e] : entries_) {
            (void)id;
            if (!e.onDisk) continue;
            const int eRank = EffectivePriorityRank(e, config_.protectTokens);
            if (eRank < inRank || (eRank == inRank && EntryDensityLocked(e) <= inDensity)) {
                freeable += e.payloadBytes;
            }
        }
        if (used - (std::min)(used, freeable) + payloadBytes <= config_.diskBytes) return true;
    }
    return false;
}

std::filesystem::path SessionStateStore::AllocateStagingPath() {
    std::filesystem::path dir;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        dir = config_.diskDir;
    }
    if (dir.empty()) return {};
    const auto stagingDir = dir / ".staging";
    std::error_code ec;
    std::filesystem::create_directories(stagingDir, ec);
    const uint64_t seq = stagingSeq_.fetch_add(1, std::memory_order_relaxed) + 1;
    return stagingDir / ("stage_" + std::to_string(NowMs()) + "_" + std::to_string(seq) + ".state.tmp");
}

bool SessionStateStore::AdmitRamLocked(size_t bytes, int incomingRank, double incomingDensity,
                                       std::vector<std::filesystem::path>& filesToDelete) {
    if (config_.ramBytes == 0 || bytes > config_.ramBytes) return false;
    while (ramBytesUsed_ + bytes > config_.ramBytes) {
        uint64_t victimId = 0;
        bool victimHasDisk = false;
        int victimRank = 999;
        double victimDensity = std::numeric_limits<double>::infinity();
        uint64_t victimSeq = (std::numeric_limits<uint64_t>::max)();
        for (const auto& [id, entry] : entries_) {
            if (!entry.ramBytes) continue;
            const int rank = EffectivePriorityRank(entry, config_.protectTokens);
            // Protected entries (Pinned/YieldPreserved) are never evicted from RAM unless
            // they have a safe disk copy OR incoming is of equal/higher priority.
            if (!entry.onDisk && rank >= 3 && incomingRank < rank) continue;
            const double density = EntryDensityLocked(entry);
            bool betterVictim = false;
            if (victimId == 0) {
                betterVictim = true;
            } else if (entry.onDisk != victimHasDisk) {
                // Always prefer demoting disk-backed entries first (zero data loss!).
                betterVictim = entry.onDisk;
            } else if (rank != victimRank) {
                betterVictim = rank < victimRank;
            } else if (density != victimDensity) {
                betterVictim = density < victimDensity;
            } else {
                betterVictim = entry.lastUsedSeq < victimSeq;
            }
            if (betterVictim) {
                victimId = id;
                victimHasDisk = entry.onDisk;
                victimRank = rank;
                victimDensity = density;
                victimSeq = entry.lastUsedSeq;
            }
        }
        if (victimId == 0) return false;
        auto it = entries_.find(victimId);
        if (it == entries_.end()) return false;
        Entry& victim = it->second;
        if (victim.onDisk) {
            victim.ramBytes.reset();
            ramBytesUsed_ -= (std::min)(ramBytesUsed_, victim.payloadBytes);
            ++stats_.ramEvictions;
            continue;
        }
        if (victimRank > incomingRank || (victimRank == incomingRank && victimDensity > incomingDensity)) {
            return false;
        }
        EraseEntryLocked(it, filesToDelete);
        ++stats_.ramEvictions;
    }
    return true;
}

bool SessionStateStore::ReserveDiskLocked(size_t bytes, int incomingRank, double incomingDensity,
                                          std::vector<std::filesystem::path>& filesToDelete) {
    if (config_.diskBytes == 0 || bytes > config_.diskBytes) return false;
    if (diskPendingBytes_ + bytes > QueueLimitBytesLocked()) return false;
    const size_t used = diskBytesUsed_ + diskPendingBytes_;
    if (used + bytes <= config_.diskBytes) return true;

    struct Cand {
        int rank = 0;
        double density = 0.0;
        uint64_t seq = 0;
        uint64_t id = 0;
    };
    std::vector<Cand> cands;
    for (const auto& [id, e] : entries_) {
        if (!e.onDisk) continue;
        const int rank = EffectivePriorityRank(e, config_.protectTokens);
        if (rank >= 3 && incomingRank < rank) continue;
        cands.push_back({rank, EntryDensityLocked(e), e.lastUsedSeq, id});
    }
    std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
        if (a.rank != b.rank) return a.rank < b.rank;
        if (a.density != b.density) return a.density < b.density;
        return a.seq < b.seq;
    });
    size_t freeable = 0;
    std::vector<uint64_t> victims;
    for (const auto& c : cands) {
        if (c.rank > incomingRank || (c.rank == incomingRank && c.density > incomingDensity)) break;
        auto it = entries_.find(c.id);
        if (it == entries_.end() || !it->second.onDisk) continue;
        freeable += it->second.payloadBytes;
        victims.push_back(c.id);
        if (used - freeable + bytes <= config_.diskBytes) break;
    }
    if (used < freeable || used - freeable + bytes > config_.diskBytes) return false;
    for (uint64_t vid : victims) {
        auto it = entries_.find(vid);
        if (it == entries_.end()) continue;
        const bool hasRam = it->second.ramBytes != nullptr;
        RemoveDiskCopyLocked(it->second, filesToDelete);
        ++stats_.diskEvictions;
        if (!hasRam) entries_.erase(it);
    }
    return true;
}

void SessionStateStore::RemoveDiskCopyLocked(Entry& entry,
                                             std::vector<std::filesystem::path>& filesToDelete) {
    if (!entry.onDisk) return;
    if (!entry.diskStatePath.empty()) filesToDelete.push_back(entry.diskStatePath);
    if (!entry.diskMetaPath.empty()) filesToDelete.push_back(entry.diskMetaPath);
    diskBytesUsed_ -= (std::min)(diskBytesUsed_, entry.payloadBytes);
    entry.onDisk = false;
    entry.diskStatePath.clear();
    entry.diskMetaPath.clear();
}

void SessionStateStore::EraseEntryLocked(std::unordered_map<uint64_t, Entry>::iterator it,
                                         std::vector<std::filesystem::path>& filesToDelete) {
    if (it == entries_.end()) return;
    Entry& e = it->second;
    if (e.ramBytes) ramBytesUsed_ -= (std::min)(ramBytesUsed_, e.payloadBytes);
    if (e.onDisk) RemoveDiskCopyLocked(e, filesToDelete);
    entries_.erase(it);
}

void SessionStateStore::CleanupExpiredLocked(uint64_t nowMs,
                                             std::vector<std::filesystem::path>& filesToDelete) {
    if (config_.ttlMs == 0) return;
    for (auto it = entries_.begin(); it != entries_.end();) {
        const Entry& e = it->second;
        if (!e.pinned && !e.yieldPreserved &&
            nowMs > e.createdAtMs && nowMs - e.createdAtMs > config_.ttlMs) {
            auto next = std::next(it);
            EraseEntryLocked(it, filesToDelete);
            ++stats_.ttlExpirations;
            it = next;
        } else {
            ++it;
        }
    }
}

uint64_t SessionStateStore::StoreRam(StateStoreRequest req,
                                     std::shared_ptr<const std::vector<uint8_t>> bytes) {
    if (!bytes || bytes->empty() || req.tokens.empty() || req.fingerprint.empty()) return 0;
    const size_t payloadBytes = bytes->size();
    const uint64_t payloadChecksum = aila::state::FastChecksum64::Hash(bytes->data(), payloadBytes);
    std::sort(req.checkpointLengths.begin(), req.checkpointLengths.end());
    req.checkpointLengths.erase(
        std::unique(req.checkpointLengths.begin(), req.checkpointLengths.end()),
        req.checkpointLengths.end());

    std::vector<std::filesystem::path> filesToDelete;
    DiskWriteJob diskJob;
    bool scheduleDisk = false;
    uint64_t resultId = 0;

    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!config_.enabled) return 0;
        const uint64_t nowMs = NowMs();
        CleanupExpiredLocked(nowMs, filesToDelete);
        const uint64_t contentKey = ContentKey(req.tokens);
        const uint32_t hits = FrequencyForLocked(contentKey);
        const bool isProtected = (req.priority == StateEntryPriority::Pinned ||
                                  req.priority == StateEntryPriority::YieldPreserved);

        // Lineage deduplication (preserve pinned entries; supersede strictly shorter unpinned ancestors).
        bool redundant = false;
        bool inheritedPinned = false;
        std::vector<uint64_t> replaceIds;
        for (const auto& [id, entry] : entries_) {
            if (entry.fingerprint != req.fingerprint) continue;
            if (entry.imageSpans.size() != req.imageSpans.size()) continue;
            if (entry.tokens == req.tokens) {
                if (entry.pinned) inheritedPinned = true;
                replaceIds.push_back(id);
                continue;
            }
            if (!isProtected && entry.tokens.size() > req.tokens.size() &&
                std::equal(req.tokens.begin(), req.tokens.end(), entry.tokens.begin())) {
                redundant = true;
                break;
            }
            if (!entry.pinned && !entry.yieldPreserved &&
                entry.tokens.size() < req.tokens.size() &&
                std::equal(entry.tokens.begin(), entry.tokens.end(), req.tokens.begin())) {
                replaceIds.push_back(id);
            }
        }
        if (redundant) {
            ++stats_.spillsRejected;
        } else {
            const StateEntryPriority effectivePrio = (inheritedPinned && req.priority != StateEntryPriority::YieldPreserved)
                ? StateEntryPriority::Pinned : req.priority;
            const int inRank = IncomingPriorityRank(req.tokens.size(), effectivePrio, config_.protectTokens);
            const double inDensity = IncomingDensity(req.tokens.size(), payloadBytes, hits, effectivePrio);
            const bool canFitRam = req.keepInRam && config_.ramBytes >= payloadBytes;
            const bool diskEligible = config_.diskBytes > 0 && !config_.diskDir.empty() &&
                payloadBytes <= config_.diskBytes &&
                (req.forcePersistToDisk || effectivePrio == StateEntryPriority::YieldPreserved ||
                 inheritedPinned || req.tokens.size() >= config_.diskMinTokens);
            if (!canFitRam && !diskEligible) {
                ++stats_.spillsRejected;
            } else {
                for (uint64_t rid : replaceIds) {
                    auto old = entries_.find(rid);
                    if (old != entries_.end()) EraseEntryLocked(old, filesToDelete);
                }
                const bool ramAdmitted = canFitRam &&
                    AdmitRamLocked(payloadBytes, inRank, inDensity, filesToDelete);
                const bool diskAdmitted = diskEligible &&
                    ReserveDiskLocked(payloadBytes, inRank, inDensity, filesToDelete);

                if (!ramAdmitted && !diskAdmitted) {
                    ++stats_.spillsRejected;
                } else {
                    Entry entry;
                    entry.id = nextId_++;
                    entry.fingerprint = std::move(req.fingerprint);
                    entry.blockHashes = ComputeBlockHashes(req.tokens);
                    entry.tokens = std::move(req.tokens);
                    entry.imageSpans = std::move(req.imageSpans);
                    entry.truncationMode = req.truncationMode;
                    entry.checkpointLengths = std::move(req.checkpointLengths);
                    entry.priority = effectivePrio;
                    entry.pinned = inheritedPinned || (effectivePrio == StateEntryPriority::Pinned);
                    entry.yieldPreserved = (effectivePrio == StateEntryPriority::YieldPreserved);
                    entry.hasDraftState = req.hasDraftState;
                    entry.payloadBytes = payloadBytes;
                    entry.payloadChecksum = payloadChecksum;
                    entry.ramBytes = ramAdmitted ? bytes : nullptr;
                    entry.diskWritePending = diskAdmitted;
                    entry.lastUsedSeq = ++useSeq_;
                    entry.hitCount = hits;
                    entry.createdAtMs = nowMs;
                    entry.contentKey = contentKey;
                    if (ramAdmitted) ramBytesUsed_ += payloadBytes;
                    resultId = entry.id;

                    if (diskAdmitted) {
                        const auto fpDir = config_.diskDir / FingerprintDirName(entry.fingerprint);
                        diskJob.id = entry.id;
                        diskJob.fingerprint = entry.fingerprint;
                        diskJob.tokens = entry.tokens;
                        diskJob.imageSpans = entry.imageSpans;
                        diskJob.truncationMode = entry.truncationMode;
                        diskJob.checkpointLengths = entry.checkpointLengths;
                        diskJob.priority = entry.priority;
                        diskJob.pinned = entry.pinned;
                        diskJob.yieldPreserved = entry.yieldPreserved;
                        diskJob.hasDraftState = entry.hasDraftState;
                        diskJob.bytes = bytes;
                        diskJob.payloadBytes = payloadBytes;
                        diskJob.payloadChecksum = payloadChecksum;
                        diskJob.createdAtMs = nowMs;
                        diskJob.stateFinalPath = fpDir / StateFileName(entry.id);
                        diskJob.stateTmpPath = diskJob.stateFinalPath;
                        diskJob.stateTmpPath += ".tmp";
                        diskJob.metaFinalPath = fpDir / MetaFileName(entry.id);
                        diskJob.metaTmpPath = diskJob.metaFinalPath;
                        diskJob.metaTmpPath += ".tmp";
                        diskPendingBytes_ += payloadBytes;
                        scheduleDisk = true;
                    }
                    entries_.emplace(entry.id, std::move(entry));
                    ++stats_.spillsStored;
                }
            }
        }
    }

    DeleteOrDeferFiles(filesToDelete);
    if (scheduleDisk) {
        EnsureDiskThreadStarted();
        {
            std::lock_guard<std::mutex> lock(diskMutex_);
            diskQueue_.push_back(std::move(diskJob));
        }
        diskCv_.notify_one();
    }
    return resultId;
}

uint64_t SessionStateStore::AdoptStagedFile(StateStoreRequest req,
                                            const std::filesystem::path& stagingFilePath) {
    if (req.tokens.empty() || req.fingerprint.empty() || stagingFilePath.empty()) return 0;
    size_t payloadBytes = 0;
    uint64_t checksum = 0;
    // Fast header inspection if this is a unified AILASS01 envelope; otherwise compute file checksum.
    if (auto envSummary = aila::state::InspectEnvelopeFile(stagingFilePath)) {
        payloadBytes = static_cast<size_t>(envSummary->header.totalEnvelopeBytes);
        checksum = envSummary->header.payloadChecksum;
        if (req.checkpointLengths.empty() && !envSummary->checkpointLengths.empty()) {
            req.checkpointLengths = envSummary->checkpointLengths;
        }
        req.truncationMode = envSummary->TruncationMode();
    } else {
        checksum = HashFileFastChecksum(stagingFilePath, &payloadBytes);
    }
    if (payloadBytes == 0 || checksum == 0) {
        std::error_code ec;
        std::filesystem::remove(stagingFilePath, ec);
        NoteSpillFailure();
        return 0;
    }

    std::sort(req.checkpointLengths.begin(), req.checkpointLengths.end());
    req.checkpointLengths.erase(
        std::unique(req.checkpointLengths.begin(), req.checkpointLengths.end()),
        req.checkpointLengths.end());

    std::vector<std::filesystem::path> filesToDelete;
    uint64_t entryId = 0;
    uint64_t adoptGen = 0;
    bool adoptPinned = false;
    StateEntryPriority adoptPriority = req.priority;
    std::filesystem::path finalStatePath;
    std::filesystem::path metaTmpPath;
    std::filesystem::path finalMetaPath;
    uint64_t nowMs = NowMs();

    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!config_.enabled || config_.diskBytes == 0 || config_.diskDir.empty()) {
            filesToDelete.push_back(stagingFilePath);
            ++stats_.spillsRejected;
        } else {
            CleanupExpiredLocked(nowMs, filesToDelete);
            const uint64_t contentKey = ContentKey(req.tokens);
            const uint32_t hits = FrequencyForLocked(contentKey);
            bool inheritedPinned = false;
            for (const auto& [id, e] : entries_) {
                (void)id;
                if (e.fingerprint == req.fingerprint && e.tokens == req.tokens && e.pinned) {
                    inheritedPinned = true;
                    break;
                }
            }
            const StateEntryPriority effPrio = (inheritedPinned && req.priority != StateEntryPriority::YieldPreserved)
                ? StateEntryPriority::Pinned : req.priority;
            const int effRank = IncomingPriorityRank(req.tokens.size(), effPrio, config_.protectTokens);
            const double effDensity = IncomingDensity(req.tokens.size(), payloadBytes, hits, effPrio);

            if (!ReserveDiskLocked(payloadBytes, effRank, effDensity, filesToDelete)) {
                filesToDelete.push_back(stagingFilePath);
                ++stats_.spillsRejected;
            } else {
                entryId = nextId_++;
                diskPendingBytes_ += payloadBytes;
                adoptGen = storeGeneration_;
                adoptPinned = inheritedPinned || (effPrio == StateEntryPriority::Pinned);
                adoptPriority = effPrio;
                const auto fpDir = config_.diskDir / FingerprintDirName(req.fingerprint);
                std::error_code ec;
                std::filesystem::create_directories(fpDir, ec);
                finalStatePath = fpDir / StateFileName(entryId);
                finalMetaPath = fpDir / MetaFileName(entryId);
                metaTmpPath = finalMetaPath;
                metaTmpPath += ".tmp";
            }
        }
    }
    DeleteOrDeferFiles(filesToDelete);
    if (entryId == 0) return 0;

    // RAII guard ensures diskPendingBytes_ is never leaked on exception and never
    // underflows/corrupts a newer storeGeneration_ after concurrent Configure/Clear.
    struct PendingBytesGuard {
        SessionStateStore* self;
        uint64_t expectedGen;
        size_t bytes;
        bool active = true;
        void ReleaseLocked() noexcept {
            if (!active) return;
            if (self->storeGeneration_ == expectedGen) {
                self->diskPendingBytes_ -= (std::min)(self->diskPendingBytes_, bytes);
            }
            active = false;
        }
        ~PendingBytesGuard() {
            if (!active) return;
            std::lock_guard<std::mutex> lock(self->mutex_);
            ReleaseLocked();
        }
    } pendingGuard{this, adoptGen, payloadBytes};

    if (!AtomicRenameReplace(stagingFilePath, finalStatePath) ||
        !WriteMetaFileAtomic(metaTmpPath, finalMetaPath, entryId, req.fingerprint, req.tokens,
                             req.imageSpans, req.truncationMode, req.checkpointLengths,
                             adoptPriority, adoptPinned,
                             adoptPriority == StateEntryPriority::YieldPreserved,
                             req.hasDraftState, payloadBytes, checksum, nowMs)) {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            pendingGuard.ReleaseLocked();
        }
        DeleteOrDeferFiles({finalStatePath, metaTmpPath, finalMetaPath});
        NoteSpillFailure();
        return 0;
    }

    std::vector<std::filesystem::path> postFilesToDelete;
    bool committed = false;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        pendingGuard.ReleaseLocked();
        if (adoptGen != storeGeneration_ || !config_.enabled) {
            postFilesToDelete.push_back(finalStatePath);
            postFilesToDelete.push_back(finalMetaPath);
        } else {
            std::vector<uint64_t> replaceIds;
            for (const auto& [id, e] : entries_) {
                if (e.fingerprint != req.fingerprint) continue;
                if (e.tokens == req.tokens) {
                    if (e.pinned) adoptPinned = true;
                    replaceIds.push_back(id);
                } else if (!e.pinned && !e.yieldPreserved && e.tokens.size() < req.tokens.size() &&
                           std::equal(e.tokens.begin(), e.tokens.end(), req.tokens.begin())) {
                    replaceIds.push_back(id);
                }
            }
            for (uint64_t rid : replaceIds) {
                auto old = entries_.find(rid);
                if (old != entries_.end()) EraseEntryLocked(old, postFilesToDelete);
            }
            Entry entry;
            entry.id = entryId;
            entry.fingerprint = std::move(req.fingerprint);
            entry.blockHashes = ComputeBlockHashes(req.tokens);
            entry.tokens = std::move(req.tokens);
            entry.imageSpans = std::move(req.imageSpans);
            entry.truncationMode = req.truncationMode;
            entry.checkpointLengths = std::move(req.checkpointLengths);
            entry.priority = adoptPriority;
            entry.pinned = adoptPinned;
            entry.yieldPreserved = (adoptPriority == StateEntryPriority::YieldPreserved);
            entry.hasDraftState = req.hasDraftState;
            entry.onDisk = true;
            entry.diskStatePath = finalStatePath;
            entry.diskMetaPath = finalMetaPath;
            entry.payloadBytes = payloadBytes;
            entry.payloadChecksum = checksum;
            entry.lastUsedSeq = ++useSeq_;
            entry.contentKey = ContentKey(entry.tokens);
            entry.hitCount = FrequencyForLocked(entry.contentKey);
            entry.createdAtMs = nowMs;
            diskBytesUsed_ += payloadBytes;
            entries_.emplace(entry.id, std::move(entry));
            ++stats_.spillsStored;
            ++stats_.directFileSpills;
            ++stats_.diskWrites;
            committed = true;
        }
    }
    DeleteOrDeferFiles(postFilesToDelete);
    return committed ? entryId : 0;
}

std::optional<StateCacheMatch> SessionStateStore::FindBestMatch(
    const std::string& fingerprint,
    const std::vector<int32_t>& prompt,
    const std::vector<VisionTokenSpan>& promptSpans,
    size_t minUsableTokens,
    bool allowPartial) {
    if (prompt.size() <= 1 || fingerprint.empty()) return std::nullopt;
    const auto promptBlocks = ComputeBlockHashes(prompt);
    const size_t maxLcp = prompt.size() - 1;

    std::vector<std::filesystem::path> filesToDelete;
    std::optional<StateCacheMatch> result;

    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!config_.enabled) return std::nullopt;
        CleanupExpiredLocked(NowMs(), filesToDelete);

        uint64_t bestId = 0;
        size_t bestUsable = 0;
        bool bestExact = false;
        bool bestRam = false;
        uint64_t bestSeq = 0;

        for (const auto& [id, entry] : entries_) {
            if (entry.fingerprint != fingerprint) continue;
            if (!entry.ramBytes && !entry.onDisk) continue;
            if (entry.imageSpans.size() != promptSpans.size()) continue;
            if (!entry.imageSpans.empty()) continue; // Vision spans reserved for M3.

            const size_t required = (entry.pinned || entry.yieldPreserved)
                ? (std::max<size_t>)(minUsableTokens, 1u)
                : (std::max)(minUsableTokens, config_.minTokens);
            const size_t limit = (std::min)(entry.tokens.size(), maxLcp);
            if (limit < required) continue;
            if (!allowPartial && limit < entry.tokens.size()) continue;

            // Fast O(L/64) block-hash prefix scan before exact token tail comparison.
            const size_t maxBlocks = (std::min)(entry.blockHashes.size(), promptBlocks.size());
            size_t matchedBlocks = 0;
            while (matchedBlocks < maxBlocks &&
                   entry.blockHashes[matchedBlocks] == promptBlocks[matchedBlocks]) {
                ++matchedBlocks;
            }
            size_t lcp = matchedBlocks * kPrefixBlockTokens;
            if (lcp > limit) lcp = limit;
            while (lcp < limit && entry.tokens[lcp] == prompt[lcp]) ++lcp;
            if (lcp < required) continue;

            const size_t usable = ComputeUsablePrefix(entry, lcp, required, allowPartial);
            if (usable == 0) continue;

            const bool exact = (usable == entry.tokens.size());
            const bool inRam = (entry.ramBytes != nullptr);
            bool better = (bestId == 0);
            if (!better) {
                if (usable != bestUsable) better = usable > bestUsable;
                else if (exact != bestExact) better = exact;
                else if (inRam != bestRam) better = inRam;
                else better = entry.lastUsedSeq > bestSeq;
            }
            if (better) {
                bestId = id;
                bestUsable = usable;
                bestExact = exact;
                bestRam = inRam;
                bestSeq = entry.lastUsedSeq;
            }
        }

        if (bestId == 0) {
            ++stats_.restoreMisses;
        } else {
            auto it = entries_.find(bestId);
            if (it != entries_.end()) {
                Entry& e = it->second;
                e.lastUsedSeq = ++useSeq_;
                ++e.hitCount;
                RememberUseLocked(e.contentKey);
                ++stats_.restoreHits;
                if (!bestExact) ++stats_.partialRestoreHits;

                StateCacheMatch m;
                m.id = e.id;
                m.fingerprint = e.fingerprint;
                m.tokens = e.tokens;
                m.imageSpans = e.imageSpans;
                m.truncationMode = e.truncationMode;
                m.checkpointLengths = e.checkpointLengths;
                m.ramBytes = e.ramBytes; // Non-destructive shared ownership!
                m.diskStatePath = e.onDisk ? e.diskStatePath : std::filesystem::path{};
                if (e.onDisk && !e.diskStatePath.empty()) {
                    m.diskReadLease = AcquireDiskReadLease(e.diskStatePath);
                }
                m.payloadBytes = e.payloadBytes;
                m.usablePrefix = bestUsable;
                m.exactPrefix = bestExact;
                m.fromDisk = (e.ramBytes == nullptr);
                m.pinned = e.pinned;
                m.yieldPreserved = e.yieldPreserved;
                result = std::move(m);
            }
        }
    }

    DeleteOrDeferFiles(filesToDelete);
    return result;
}

std::shared_ptr<const std::vector<uint8_t>> SessionStateStore::LoadVerifiedBytes(
    const StateCacheMatch& match) {
    if (match.ramBytes) return match.ramBytes;
    if (match.diskStatePath.empty()) return nullptr;

    uint64_t expectedChecksum = 0;
    size_t expectedBytes = match.payloadBytes;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = entries_.find(match.id);
        if (it != entries_.end()) {
            expectedChecksum = it->second.payloadChecksum;
            expectedBytes = it->second.payloadBytes;
        }
    }

    auto buf = std::make_shared<std::vector<uint8_t>>(expectedBytes);
    {
        std::ifstream in(match.diskStatePath, std::ios::binary);
        if (!in.is_open() || !ReadExact(in, buf->data(), expectedBytes)) {
            NoteRestoreFailure();
            return nullptr;
        }
    }

    bool checksumOk = true;
    if (aila::state::StateEnvelopeReader::IsEnvelopeBuffer(buf->data(), buf->size())) {
        try {
            aila::state::MemoryStateSource src(buf->data(), buf->size());
            aila::state::StateEnvelopeReader reader(src, /*verifyPayloadChecksum=*/true);
            if (expectedChecksum != 0 && reader.Header().payloadChecksum != expectedChecksum) {
                checksumOk = false;
            }
        } catch (...) {
            checksumOk = false;
        }
    } else if (expectedChecksum != 0) {
        if (aila::state::FastChecksum64::Hash(buf->data(), buf->size()) != expectedChecksum) {
            checksumOk = false;
        }
    }

    if (!checksumOk) {
        std::vector<std::filesystem::path> badFiles;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            ++stats_.checksumFailures;
            auto it = entries_.find(match.id);
            if (it != entries_.end()) EraseEntryLocked(it, badFiles);
        }
        DeleteOrDeferFiles(badFiles);
        return nullptr;
    }

    // Optionally promote to L2 RAM (non-destructively keeping the disk copy!).
    std::vector<std::filesystem::path> evictedFiles;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        ++stats_.diskReads;
        auto it = entries_.find(match.id);
        if (it != entries_.end() && !it->second.ramBytes && config_.ramBytes >= expectedBytes) {
            const int rank = EffectivePriorityRank(it->second, config_.protectTokens);
            const double density = EntryDensityLocked(it->second);
            if (AdmitRamLocked(expectedBytes, rank, density, evictedFiles)) {
                it->second.ramBytes = buf;
                ramBytesUsed_ += expectedBytes;
            }
        }
    }
    DeleteOrDeferFiles(evictedFiles);
    return buf;
}

std::vector<StateCacheMatch> SessionStateStore::ListYieldPreserved(
    const std::string& fingerprint, size_t maxCount) {
    std::vector<StateCacheMatch> out;
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<const Entry*> cands;
    for (const auto& [id, e] : entries_) {
        (void)id;
        if (!e.yieldPreserved) continue;
        if (!fingerprint.empty() && e.fingerprint != fingerprint) continue;
        if (!e.ramBytes && !e.onDisk) continue;
        cands.push_back(&e);
    }
    std::sort(cands.begin(), cands.end(), [](const Entry* a, const Entry* b) {
        if (a->pinned != b->pinned) return a->pinned;
        if (a->tokens.size() != b->tokens.size()) return a->tokens.size() > b->tokens.size();
        return a->lastUsedSeq > b->lastUsedSeq;
    });
    for (const Entry* e : cands) {
        if (out.size() >= maxCount) break;
        StateCacheMatch m;
        m.id = e->id;
        m.fingerprint = e->fingerprint;
        m.tokens = e->tokens;
        m.imageSpans = e->imageSpans;
        m.truncationMode = e->truncationMode;
        m.checkpointLengths = e->checkpointLengths;
        m.ramBytes = e->ramBytes;
        m.diskStatePath = e->onDisk ? e->diskStatePath : std::filesystem::path{};
        if (e->onDisk && !e->diskStatePath.empty()) {
            m.diskReadLease = AcquireDiskReadLease(e->diskStatePath);
        }
        m.payloadBytes = e->payloadBytes;
        m.usablePrefix = e->tokens.size();
        m.exactPrefix = true;
        m.fromDisk = (e->ramBytes == nullptr);
        m.pinned = e->pinned;
        m.yieldPreserved = e->yieldPreserved;
        out.push_back(std::move(m));
    }
    return out;
}

size_t SessionStateStore::ClearYieldPreservedFlag(const std::string& fingerprint) {
    size_t count = 0;
    std::lock_guard<std::mutex> lock(mutex_);
    for (auto& [id, e] : entries_) {
        (void)id;
        if (!e.yieldPreserved) continue;
        if (!fingerprint.empty() && e.fingerprint != fingerprint) continue;
        e.yieldPreserved = false;
        if (!e.pinned) {
            e.priority = e.tokens.size() >= config_.protectTokens
                ? StateEntryPriority::LongConversation
                : StateEntryPriority::Normal;
        }
        ++count;
    }
    return count;
}

std::vector<StateCacheEntryView> SessionStateStore::ListEntries() const {
    std::vector<StateCacheEntryView> out;
    std::lock_guard<std::mutex> lock(mutex_);
    out.reserve(entries_.size());
    for (const auto& [id, e] : entries_) {
        (void)id;
        StateCacheEntryView v;
        v.id = e.id;
        v.tokenCount = e.tokens.size();
        v.payloadBytes = e.payloadBytes;
        v.inRam = (e.ramBytes != nullptr);
        v.onDisk = e.onDisk;
        v.pinned = e.pinned;
        v.yieldPreserved = e.yieldPreserved;
        v.hasDraftState = e.hasDraftState;
        v.truncationMode = e.truncationMode;
        v.checkpointCount = e.checkpointLengths.size();
        v.hitCount = e.hitCount;
        v.createdAtMs = e.createdAtMs;
        v.lastUsedSeq = e.lastUsedSeq;
        out.push_back(v);
    }
    std::sort(out.begin(), out.end(), [](const StateCacheEntryView& a, const StateCacheEntryView& b) {
        return a.lastUsedSeq > b.lastUsedSeq;
    });
    return out;
}

bool SessionStateStore::SetPinned(uint64_t id, bool pinned) {
    struct MetaRewrite {
        bool needed = false;
        std::filesystem::path metaFinal;
        std::filesystem::path metaTmp;
        uint64_t id = 0;
        std::string fingerprint;
        std::vector<int32_t> tokens;
        std::vector<VisionTokenSpan> spans;
        aila::state::StateTruncationMode truncMode = aila::state::StateTruncationMode::ExactOnly;
        std::vector<uint32_t> checkpoints;
        StateEntryPriority priority = StateEntryPriority::Normal;
        bool pinned = false;
        bool yieldPreserved = false;
        bool hasDraftState = false;
        size_t payloadBytes = 0;
        uint64_t payloadChecksum = 0;
        uint64_t createdAtMs = 0;
    } rw;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = entries_.find(id);
        if (it == entries_.end()) return false;
        it->second.pinned = pinned;
        if (pinned) {
            it->second.priority = it->second.yieldPreserved
                ? StateEntryPriority::YieldPreserved
                : StateEntryPriority::Pinned;
        } else if (!it->second.yieldPreserved) {
            it->second.priority = it->second.tokens.size() >= config_.protectTokens
                ? StateEntryPriority::LongConversation
                : StateEntryPriority::Normal;
        }
        if (it->second.onDisk && !it->second.diskMetaPath.empty()) {
            rw.needed = true;
            rw.metaFinal = it->second.diskMetaPath;
            rw.metaTmp = it->second.diskMetaPath;
            rw.metaTmp += ".pin." + std::to_string(stagingSeq_.fetch_add(1, std::memory_order_relaxed) + 1) + ".tmp";
            rw.id = it->second.id;
            rw.fingerprint = it->second.fingerprint;
            rw.tokens = it->second.tokens;
            rw.spans = it->second.imageSpans;
            rw.truncMode = it->second.truncationMode;
            rw.checkpoints = it->second.checkpointLengths;
            rw.priority = it->second.priority;
            rw.pinned = it->second.pinned;
            rw.yieldPreserved = it->second.yieldPreserved;
            rw.hasDraftState = it->second.hasDraftState;
            rw.payloadBytes = it->second.payloadBytes;
            rw.payloadChecksum = it->second.payloadChecksum;
            rw.createdAtMs = it->second.createdAtMs;
        }
    }
    if (rw.needed) {
        // Serialize metadata rewrites and re-verify entry is still live on disk before publishing,
        // preventing concurrent SetPinned collisions or resurrecting an evicted entry's .meta file.
        std::lock_guard<std::mutex> metaLock(metaWriteMutex_);
        bool stillLive = false;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            auto it = entries_.find(rw.id);
            if (it != entries_.end() && it->second.onDisk && it->second.diskMetaPath == rw.metaFinal) {
                rw.pinned = it->second.pinned;
                rw.priority = it->second.priority;
                rw.yieldPreserved = it->second.yieldPreserved;
                stillLive = true;
            }
        }
        if (stillLive) {
            (void)WriteMetaFileAtomic(rw.metaTmp, rw.metaFinal, rw.id, rw.fingerprint, rw.tokens,
                                      rw.spans, rw.truncMode, rw.checkpoints, rw.priority, rw.pinned,
                                      rw.yieldPreserved, rw.hasDraftState, rw.payloadBytes,
                                      rw.payloadChecksum, rw.createdAtMs);
        }
    }
    return true;
}

bool SessionStateStore::Evict(uint64_t id, bool includePinned) {
    std::vector<std::filesystem::path> filesToDelete;
    bool removed = false;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = entries_.find(id);
        if (it != entries_.end()) {
            if (!includePinned && (it->second.pinned || it->second.yieldPreserved)) return false;
            EraseEntryLocked(it, filesToDelete);
            removed = true;
        }
    }
    DeleteOrDeferFiles(filesToDelete);
    return removed;
}

SessionStateStore::ClearResult SessionStateStore::Clear(StateClearScope scope, bool includePinned) {
    if (scope == StateClearScope::Disk || scope == StateClearScope::All) {
        WaitDiskIdle();
    }
    std::vector<std::filesystem::path> filesToDelete;
    ClearResult res;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (scope == StateClearScope::Disk || scope == StateClearScope::All) {
            ++storeGeneration_;
        }
        for (auto it = entries_.begin(); it != entries_.end();) {
            Entry& e = it->second;
            if (!includePinned && (e.pinned || e.yieldPreserved)) {
                ++it;
                continue;
            }
            if (scope == StateClearScope::Ram) {
                if (e.ramBytes) {
                    res.freedRamBytes += e.payloadBytes;
                    ramBytesUsed_ -= (std::min)(ramBytesUsed_, e.payloadBytes);
                    e.ramBytes.reset();
                    ++res.evictedCount;
                }
                if (!e.onDisk) {
                    it = entries_.erase(it);
                } else {
                    ++it;
                }
            } else if (scope == StateClearScope::Disk) {
                if (e.onDisk) {
                    res.freedDiskBytes += e.payloadBytes;
                    RemoveDiskCopyLocked(e, filesToDelete);
                    ++res.evictedCount;
                }
                if (!e.ramBytes) {
                    it = entries_.erase(it);
                } else {
                    ++it;
                }
            } else {
                if (e.ramBytes) res.freedRamBytes += e.payloadBytes;
                if (e.onDisk) res.freedDiskBytes += e.payloadBytes;
                ++res.evictedCount;
                auto next = std::next(it);
                EraseEntryLocked(it, filesToDelete);
                it = next;
            }
        }
    }
    DeleteOrDeferFiles(filesToDelete);
    return res;
}

SessionStateStore::ClearResult SessionStateStore::DemoteDiskBackedRam() {
    ClearResult res;
    std::lock_guard<std::mutex> lock(mutex_);
    for (auto& [id, e] : entries_) {
        (void)id;
        if (!e.onDisk || !e.ramBytes) continue;
        res.freedRamBytes += e.payloadBytes;
        ramBytesUsed_ -= (std::min)(ramBytesUsed_, e.payloadBytes);
        e.ramBytes.reset();
        ++res.evictedCount;
    }
    return res;
}

SessionStateStore::FlushResult SessionStateStore::FlushAllToDisk(bool includeShort) {
    FlushResult res;
    std::vector<DiskWriteJob> jobs;
    std::vector<std::filesystem::path> filesToDelete;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!config_.enabled || config_.diskBytes == 0 || config_.diskDir.empty()) return res;
        for (auto& [id, e] : entries_) {
            (void)id;
            if (e.onDisk || e.diskWritePending || !e.ramBytes) continue;
            if (!includeShort && !e.pinned && !e.yieldPreserved && e.tokens.size() < config_.diskMinTokens) {
                continue;
            }
            const int rank = EffectivePriorityRank(e, config_.protectTokens);
            const double density = EntryDensityLocked(e);
            if (!ReserveDiskLocked(e.payloadBytes, rank, density, filesToDelete)) continue;
            const auto fpDir = config_.diskDir / FingerprintDirName(e.fingerprint);
            DiskWriteJob job;
            job.id = e.id;
            job.fingerprint = e.fingerprint;
            job.tokens = e.tokens;
            job.imageSpans = e.imageSpans;
            job.truncationMode = e.truncationMode;
            job.checkpointLengths = e.checkpointLengths;
            job.priority = e.priority;
            job.pinned = e.pinned;
            job.yieldPreserved = e.yieldPreserved;
            job.hasDraftState = e.hasDraftState;
            job.bytes = e.ramBytes;
            job.payloadBytes = e.payloadBytes;
            job.payloadChecksum = e.payloadChecksum;
            job.createdAtMs = e.createdAtMs;
            job.stateFinalPath = fpDir / StateFileName(e.id);
            job.stateTmpPath = job.stateFinalPath;
            job.stateTmpPath += ".tmp";
            job.metaFinalPath = fpDir / MetaFileName(e.id);
            job.metaTmpPath = job.metaFinalPath;
            job.metaTmpPath += ".tmp";
            e.diskWritePending = true;
            diskPendingBytes_ += e.payloadBytes;
            ++res.scheduledCount;
            res.flushedBytes += e.payloadBytes;
            jobs.push_back(std::move(job));
        }
    }
    DeleteOrDeferFiles(filesToDelete);
    if (!jobs.empty()) {
        EnsureDiskThreadStarted();
        {
            std::lock_guard<std::mutex> lock(diskMutex_);
            for (auto& j : jobs) diskQueue_.push_back(std::move(j));
        }
        diskCv_.notify_all();
    }
    WaitDiskIdle();
    return res;
}

void SessionStateStore::NoteSpillFailure() {
    std::lock_guard<std::mutex> lock(mutex_);
    ++stats_.spillsFailed;
}

void SessionStateStore::NoteRestoreFailure() {
    std::lock_guard<std::mutex> lock(mutex_);
    ++stats_.restoreFailures;
}

void SessionStateStore::NoteDiskDirectRead() {
    std::lock_guard<std::mutex> lock(mutex_);
    ++stats_.diskReads;
}

StateCacheStats SessionStateStore::Stats() const {
    std::lock_guard<std::mutex> lock(mutex_);
    StateCacheStats out = stats_;
    out.ramEntries = 0;
    out.diskEntries = 0;
    out.pinnedEntries = 0;
    out.yieldPreservedEntries = 0;
    for (const auto& [id, e] : entries_) {
        (void)id;
        if (e.ramBytes) ++out.ramEntries;
        if (e.onDisk) ++out.diskEntries;
        if (e.pinned) ++out.pinnedEntries;
        if (e.yieldPreserved) ++out.yieldPreservedEntries;
    }
    out.ramBytes = ramBytesUsed_;
    out.diskBytes = diskBytesUsed_;
    out.diskPendingBytes = diskPendingBytes_;
    return out;
}

void SessionStateStore::WaitDiskIdle() {
    std::unique_lock<std::mutex> lock(diskMutex_);
    if (!diskThreadStarted_) return;
    diskCv_.wait(lock, [&] { return diskQueue_.empty() && diskInFlight_ == 0; });
}

size_t SessionStateStore::CleanupExpired() {
    std::vector<std::filesystem::path> filesToDelete;
    size_t removed = 0;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        const uint64_t before = stats_.ttlExpirations;
        CleanupExpiredLocked(NowMs(), filesToDelete);
        removed = static_cast<size_t>(stats_.ttlExpirations - before);
    }
    DeleteOrDeferFiles(filesToDelete);
    return removed;
}

bool SessionStateStore::WriteMetaFileAtomic(
    const std::filesystem::path& tmpPath,
    const std::filesystem::path& finalPath,
    uint64_t id,
    const std::string& fingerprint,
    const std::vector<int32_t>& tokens,
    const std::vector<VisionTokenSpan>& spans,
    aila::state::StateTruncationMode truncMode,
    const std::vector<uint32_t>& checkpoints,
    StateEntryPriority priority,
    bool pinned,
    bool yieldPreserved,
    bool hasDraftState,
    size_t payloadBytes,
    uint64_t payloadChecksum,
    uint64_t createdAtMs) {
    std::vector<uint8_t> body;
    body.reserve(128 + fingerprint.size() + tokens.size() * 4 + checkpoints.size() * 4 + spans.size() * 84);
    AppendPod(body, id);
    AppendPod(body, static_cast<uint64_t>(payloadBytes));
    AppendPod(body, payloadChecksum);
    AppendPod(body, createdAtMs);
    AppendPod(body, static_cast<uint32_t>(tokens.size()));
    AppendPod(body, static_cast<uint32_t>(checkpoints.size()));
    AppendPod(body, static_cast<uint32_t>(spans.size()));
    AppendPod(body, static_cast<uint32_t>(fingerprint.size()));
    const uint8_t flags = static_cast<uint8_t>(
        (pinned ? 1u : 0u) | (yieldPreserved ? 2u : 0u) | (hasDraftState ? 4u : 0u));
    AppendPod(body, static_cast<uint8_t>(truncMode));
    AppendPod(body, static_cast<uint8_t>(priority));
    AppendPod(body, flags);
    AppendPod(body, static_cast<uint8_t>(0));
    AppendBytes(body, fingerprint.data(), fingerprint.size());
    if (!tokens.empty()) AppendBytes(body, tokens.data(), tokens.size() * sizeof(int32_t));
    if (!checkpoints.empty()) AppendBytes(body, checkpoints.data(), checkpoints.size() * sizeof(uint32_t));
    for (const auto& sp : spans) {
        AppendPod(body, static_cast<uint64_t>(sp.startToken));
        AppendPod(body, static_cast<uint64_t>(sp.endToken));
        AppendPod(body, static_cast<uint32_t>(sp.sha256.size()));
        AppendBytes(body, sp.sha256.data(), sp.sha256.size());
    }
    const uint32_t crc = aila::state::Crc32c(body.data(), body.size());
    const uint32_t bodyBytes = static_cast<uint32_t>(body.size());

    std::error_code ec;
    std::filesystem::create_directories(finalPath.parent_path(), ec);
    if (ec) return false;
    {
        std::ofstream out(tmpPath, std::ios::binary | std::ios::trunc);
        if (!out.is_open()) return false;
        out.write(kMetaMagic, sizeof(kMetaMagic));
        out.write(reinterpret_cast<const char*>(&kMetaVersion), sizeof(kMetaVersion));
        out.write(reinterpret_cast<const char*>(&crc), sizeof(crc));
        out.write(reinterpret_cast<const char*>(&bodyBytes), sizeof(bodyBytes));
        out.write(reinterpret_cast<const char*>(body.data()), static_cast<std::streamsize>(body.size()));
        out.flush();
        if (!out.good()) {
            out.close();
            std::filesystem::remove(tmpPath, ec);
            return false;
        }
    }
    return AtomicRenameReplace(tmpPath, finalPath);
}

bool SessionStateStore::ReadMetaFile(const std::filesystem::path& metaPath, Entry& outEntry) {
    std::ifstream in(metaPath, std::ios::binary);
    if (!in.is_open()) return false;
    char magic[8]{};
    uint32_t version = 0, crc = 0, bodyBytes = 0;
    if (!ReadExact(in, magic, sizeof(magic)) ||
        std::memcmp(magic, kMetaMagic, sizeof(kMetaMagic)) != 0 ||
        !ReadExact(in, &version, sizeof(version)) || version != kMetaVersion ||
        !ReadExact(in, &crc, sizeof(crc)) ||
        !ReadExact(in, &bodyBytes, sizeof(bodyBytes)) ||
        bodyBytes == 0 || bodyBytes > (64u << 20)) {
        return false;
    }
    std::vector<uint8_t> body(bodyBytes);
    if (!ReadExact(in, body.data(), bodyBytes)) return false;
    if (aila::state::Crc32c(body.data(), body.size()) != crc) return false;

    size_t pos = 0;
    auto take = [&](void* dst, size_t n) -> bool {
        if (n > body.size() - pos) return false;
        if (n > 0) std::memcpy(dst, body.data() + pos, n);
        pos += n;
        return true;
    };

    uint64_t id = 0, payloadBytes = 0, payloadChecksum = 0, createdAtMs = 0;
    uint32_t tokenCount = 0, ckCount = 0, spanCount = 0, fpLen = 0;
    uint8_t truncMode = 0, prio = 1, flags = 0, pad = 0;
    if (!take(&id, sizeof(id)) || !take(&payloadBytes, sizeof(payloadBytes)) ||
        !take(&payloadChecksum, sizeof(payloadChecksum)) || !take(&createdAtMs, sizeof(createdAtMs)) ||
        !take(&tokenCount, sizeof(tokenCount)) || !take(&ckCount, sizeof(ckCount)) ||
        !take(&spanCount, sizeof(spanCount)) || !take(&fpLen, sizeof(fpLen)) ||
        !take(&truncMode, 1) || !take(&prio, 1) || !take(&flags, 1) || !take(&pad, 1)) {
        return false;
    }
    if (id == 0 || payloadBytes == 0 || tokenCount == 0 || tokenCount > (8u << 20) ||
        ckCount > aila::state::kMaxEnvelopeCheckpoints || spanCount > 1024 ||
        fpLen == 0 || fpLen > 4096 ||
        truncMode > static_cast<uint8_t>(aila::state::StateTruncationMode::Checkpoints) ||
        prio > static_cast<uint8_t>(StateEntryPriority::YieldPreserved)) {
        return false;
    }
    outEntry.id = id;
    outEntry.payloadBytes = static_cast<size_t>(payloadBytes);
    outEntry.payloadChecksum = payloadChecksum;
    outEntry.createdAtMs = createdAtMs;
    outEntry.truncationMode = static_cast<aila::state::StateTruncationMode>(truncMode);
    outEntry.priority = static_cast<StateEntryPriority>(prio);
    outEntry.pinned = (flags & 1u) != 0;
    outEntry.yieldPreserved = (flags & 2u) != 0;
    outEntry.hasDraftState = (flags & 4u) != 0;

    outEntry.fingerprint.resize(fpLen);
    if (!take(outEntry.fingerprint.data(), fpLen)) return false;
    outEntry.tokens.resize(tokenCount);
    if (!take(outEntry.tokens.data(), static_cast<size_t>(tokenCount) * sizeof(int32_t))) return false;
    outEntry.checkpointLengths.resize(ckCount);
    if (ckCount > 0 && !take(outEntry.checkpointLengths.data(), static_cast<size_t>(ckCount) * sizeof(uint32_t))) {
        return false;
    }
    for (size_t i = 0; i < outEntry.checkpointLengths.size(); ++i) {
        if (outEntry.checkpointLengths[i] > tokenCount ||
            (i > 0 && outEntry.checkpointLengths[i] <= outEntry.checkpointLengths[i - 1])) {
            return false;
        }
    }
    outEntry.imageSpans.clear();
    outEntry.imageSpans.reserve(spanCount);
    for (uint32_t i = 0; i < spanCount; ++i) {
        VisionTokenSpan sp;
        uint64_t s = 0, e = 0;
        uint32_t sl = 0;
        if (!take(&s, sizeof(s)) || !take(&e, sizeof(e)) || !take(&sl, sizeof(sl)) || sl > 1024) {
            return false;
        }
        sp.startToken = static_cast<size_t>(s);
        sp.endToken = static_cast<size_t>(e);
        sp.sha256.resize(sl);
        if (!take(sp.sha256.data(), sl)) return false;
        outEntry.imageSpans.push_back(std::move(sp));
    }
    outEntry.blockHashes = ComputeBlockHashes(outEntry.tokens);
    outEntry.contentKey = ContentKey(outEntry.tokens);
    return pos == body.size();
}

bool SessionStateStore::WriteDiskJobFiles(const DiskWriteJob& job) {
    std::error_code ec;
    std::filesystem::create_directories(job.stateFinalPath.parent_path(), ec);
    if (ec) return false;
    {
        std::ofstream out(job.stateTmpPath, std::ios::binary | std::ios::trunc);
        if (!out.is_open()) return false;
        if (job.bytes && !job.bytes->empty()) {
            out.write(reinterpret_cast<const char*>(job.bytes->data()),
                      static_cast<std::streamsize>(job.bytes->size()));
        }
        out.flush();
        if (!out.good()) {
            out.close();
            std::filesystem::remove(job.stateTmpPath, ec);
            return false;
        }
    }
    if (!AtomicRenameReplace(job.stateTmpPath, job.stateFinalPath)) return false;
    if (!WriteMetaFileAtomic(job.metaTmpPath, job.metaFinalPath, job.id, job.fingerprint, job.tokens,
                             job.imageSpans, job.truncationMode, job.checkpointLengths,
                             job.priority, job.pinned, job.yieldPreserved, job.hasDraftState,
                             job.payloadBytes, job.payloadChecksum, job.createdAtMs)) {
        std::filesystem::remove(job.stateFinalPath, ec);
        return false;
    }
    return true;
}

void SessionStateStore::DiskWriterLoop() {
    for (;;) {
        DiskWriteJob job;
        {
            std::unique_lock<std::mutex> lock(diskMutex_);
            diskCv_.wait(lock, [&] { return diskStop_ || !diskQueue_.empty(); });
            if (diskQueue_.empty()) {
                if (diskStop_) break;
                continue;
            }
            job = std::move(diskQueue_.front());
            diskQueue_.pop_front();
            ++diskInFlight_;
        }
        const bool ok = WriteDiskJobFiles(job);
        std::vector<std::filesystem::path> deleteAfter;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            diskPendingBytes_ -= (std::min)(diskPendingBytes_, job.payloadBytes);
            auto it = entries_.find(job.id);
            if (it != entries_.end()) {
                it->second.diskWritePending = false;
            }
            if (!ok) {
                ++stats_.diskWriteFailures;
                deleteAfter.push_back(job.stateTmpPath);
                deleteAfter.push_back(job.metaTmpPath);
            } else if (it == entries_.end()) {
                deleteAfter.push_back(job.stateFinalPath);
                deleteAfter.push_back(job.metaFinalPath);
            } else {
                if (!it->second.onDisk) {
                    it->second.onDisk = true;
                    diskBytesUsed_ += job.payloadBytes;
                }
                it->second.diskStatePath = job.stateFinalPath;
                it->second.diskMetaPath = job.metaFinalPath;
                ++stats_.diskWrites;
            }
        }
        DeleteOrDeferFiles(deleteAfter);
        {
            std::lock_guard<std::mutex> lock(diskMutex_);
            if (diskInFlight_ > 0) --diskInFlight_;
        }
        diskCv_.notify_all();
    }
}

void SessionStateStore::ScanDiskLocked(std::vector<std::filesystem::path>& filesToDelete) {
    std::error_code ec;
    if (!std::filesystem::is_directory(config_.diskDir, ec)) return;
    const uint64_t nowMs = NowMs();

    // Clean orphaned staging temp files from previous runs.
    const auto stagingDir = config_.diskDir / ".staging";
    if (std::filesystem::is_directory(stagingDir, ec)) {
        for (const auto& item : std::filesystem::directory_iterator(stagingDir, ec)) {
            if (ec) break;
            if (item.is_regular_file(ec)) filesToDelete.push_back(item.path());
        }
    }

    auto processMeta = [&](const std::filesystem::path& metaPath) {
        const auto name = metaPath.filename().u8string();
        if (name.rfind("entry_", 0) != 0 || name.size() < 5 ||
            name.substr(name.size() - 5) != ".meta") {
            return;
        }
        Entry entry;
        if (!ReadMetaFile(metaPath, entry)) {
            filesToDelete.push_back(metaPath);
            return;
        }
        const auto statePath = metaPath.parent_path() / StateFileName(entry.id);
        std::error_code stEc;
        const auto stSize = std::filesystem::file_size(statePath, stEc);
        if (stEc || stSize != entry.payloadBytes) {
            filesToDelete.push_back(metaPath);
            filesToDelete.push_back(statePath);
            return;
        }
        if (config_.ttlMs > 0 && !entry.pinned && !entry.yieldPreserved &&
            entry.createdAtMs > 0 && nowMs > entry.createdAtMs &&
            nowMs - entry.createdAtMs > config_.ttlMs) {
            filesToDelete.push_back(metaPath);
            filesToDelete.push_back(statePath);
            ++stats_.ttlExpirations;
            return;
        }
        if (entries_.find(entry.id) != entries_.end()) return;
        entry.onDisk = true;
        entry.diskStatePath = statePath;
        entry.diskMetaPath = metaPath;
        entry.lastUsedSeq = ++useSeq_;
        entry.hitCount = FrequencyForLocked(entry.contentKey);
        diskBytesUsed_ += entry.payloadBytes;
        if (entry.id >= nextId_) nextId_ = entry.id + 1;
        entries_.emplace(entry.id, std::move(entry));
    };

    std::vector<std::filesystem::path> allRegularFiles;
    for (const auto& item : std::filesystem::directory_iterator(config_.diskDir, ec)) {
        if (ec) break;
        if (item.path().filename().u8string() == ".staging") continue;
        if (item.is_directory(ec)) {
            for (const auto& child : std::filesystem::directory_iterator(item.path(), ec)) {
                if (ec) break;
                if (child.is_regular_file(ec)) {
                    allRegularFiles.push_back(child.path());
                    processMeta(child.path());
                }
            }
        } else if (item.is_regular_file(ec)) {
            allRegularFiles.push_back(item.path());
            processMeta(item.path());
        }
    }
    // Reclaim orphaned .state and .tmp files that have no valid indexed .meta entry.
    std::unordered_set<std::string> livePaths;
    livePaths.reserve(entries_.size() * 2);
    for (const auto& [id, e] : entries_) {
        (void)id;
        if (!e.diskStatePath.empty()) livePaths.insert(e.diskStatePath.u8string());
        if (!e.diskMetaPath.empty()) livePaths.insert(e.diskMetaPath.u8string());
    }
    for (const auto& p : allRegularFiles) {
        const auto ext = p.extension().u8string();
        if ((ext == ".state" || ext == ".tmp") && livePaths.find(p.u8string()) == livePaths.end()) {
            filesToDelete.push_back(p);
        }
    }

    // Enforce disk budget on startup.
    while (diskBytesUsed_ > config_.diskBytes && !entries_.empty()) {
        uint64_t victimId = 0;
        int victimRank = 999;
        double victimDensity = std::numeric_limits<double>::infinity();
        for (const auto& [id, e] : entries_) {
            if (!e.onDisk) continue;
            const int rank = EffectivePriorityRank(e, config_.protectTokens);
            const double density = EntryDensityLocked(e);
            if (victimId == 0 || rank < victimRank ||
                (rank == victimRank && density < victimDensity)) {
                victimId = id;
                victimRank = rank;
                victimDensity = density;
            }
        }
        if (victimId == 0) break;
        auto it = entries_.find(victimId);
        if (it == entries_.end()) break;
        EraseEntryLocked(it, filesToDelete);
        ++stats_.diskEvictions;
    }
}

} // namespace aila::server
