#pragma once

#include "base/SessionStateEnvelope.hpp"
#include "server/ChatCodec.hpp"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace aila::server {

enum class StateEntryPriority : uint8_t {
    Normal = 1,
    LongConversation = 2,
    Pinned = 3,
    YieldPreserved = 4,
};

enum class StateClearScope : uint8_t {
    Ram = 0,
    Disk = 1,
    All = 2,
};

struct StateCacheConfig {
    bool enabled = true;
    // Default 8 GiB host-RAM cache budget (0 disables RAM tier).
    size_t ramBytes = 8ull * 1024ull * 1024ull * 1024ull;
    // Default 16 GiB disk persistence budget (0 disables disk tier).
    size_t diskBytes = 16ull * 1024ull * 1024ull * 1024ull;
    // Normal eviction disk threshold (default 32K tokens; YieldPreserved / forcePersist bypasses this).
    size_t diskMinTokens = 32u * 1024u;
    // Minimum cached token count eligible for normal spill/restore.
    size_t minTokens = 512;
    // Long-conversation protection threshold used by priority/value scoring.
    size_t protectTokens = 4096;
    // TTL expiration in milliseconds (default 7 days; 0 disables TTL).
    uint64_t ttlMs = 7ull * 24ull * 60ull * 60ull * 1000ull;
    // Bound on queued async background disk write payloads (0 = diskBytes).
    size_t diskQueueMaxBytes = 8ull * 1024ull * 1024ull * 1024ull;
    // Threshold (bytes) above which direct worker-to-file disk transfer is preferred when supported.
    size_t directFileThresholdBytes = 64ull * 1024ull * 1024ull;
    std::filesystem::path diskDir;
};

struct StateCacheStats {
    uint64_t ramEntries = 0;
    uint64_t diskEntries = 0;
    uint64_t pinnedEntries = 0;
    uint64_t yieldPreservedEntries = 0;
    uint64_t ramBytes = 0;
    uint64_t diskBytes = 0;
    uint64_t diskPendingBytes = 0;
    uint64_t spillsStored = 0;
    uint64_t spillsRejected = 0;
    uint64_t spillsFailed = 0;
    uint64_t directFileSpills = 0;
    uint64_t restoreHits = 0;
    uint64_t partialRestoreHits = 0;
    uint64_t restoreMisses = 0;
    uint64_t restoreFailures = 0;
    uint64_t ramEvictions = 0;
    uint64_t diskEvictions = 0;
    uint64_t diskWrites = 0;
    uint64_t diskWriteFailures = 0;
    uint64_t diskReads = 0;
    uint64_t ttlExpirations = 0;
    uint64_t checksumFailures = 0;
};

struct StateStoreRequest {
    std::string fingerprint;
    std::vector<int32_t> tokens;
    std::vector<VisionTokenSpan> imageSpans;
    aila::state::StateTruncationMode truncationMode = aila::state::StateTruncationMode::ExactOnly;
    std::vector<uint32_t> checkpointLengths;
    StateEntryPriority priority = StateEntryPriority::Normal;
    bool forcePersistToDisk = false;
    bool keepInRam = true;
    bool hasDraftState = false;
};

struct StateCacheMatch {
    uint64_t id = 0;
    std::string fingerprint;
    std::vector<int32_t> tokens;
    std::vector<VisionTokenSpan> imageSpans;
    aila::state::StateTruncationMode truncationMode = aila::state::StateTruncationMode::ExactOnly;
    std::vector<uint32_t> checkpointLengths;
    // Non-null when served directly from L2 RAM (zero-copy shared ownership).
    std::shared_ptr<const std::vector<uint8_t>> ramBytes;
    // Non-empty when backed by a verified L3 disk .state file (direct worker import or on-demand read).
    std::filesystem::path diskStatePath;
    // RAII read lease keeping diskStatePath alive on disk until direct import/read finishes.
    std::shared_ptr<void> diskReadLease;
    size_t payloadBytes = 0;
    // Guaranteed-usable restored prefix length (exact tokens.size(), arbitrary LCP, or valid checkpoint <= LCP).
    size_t usablePrefix = 0;
    bool exactPrefix = false;
    bool fromDisk = false;
    bool pinned = false;
    bool yieldPreserved = false;
};

struct StateCacheEntryView {
    uint64_t id = 0;
    size_t tokenCount = 0;
    size_t payloadBytes = 0;
    bool inRam = false;
    bool onDisk = false;
    bool pinned = false;
    bool yieldPreserved = false;
    bool hasDraftState = false;
    aila::state::StateTruncationMode truncationMode = aila::state::StateTruncationMode::ExactOnly;
    size_t checkpointCount = 0;
    uint64_t hitCount = 0;
    uint64_t createdAtMs = 0;
    uint64_t lastUsedSeq = 0;
};

// Deep module unifying L2 Host-RAM and L3 Disk session state persistence.
// Features:
//  - Non-destructive read/lease (shared_ptr<const vector<uint8_t>> / retained disk files)
//  - 64-token rolling block prefix index for fast candidate filtering
//  - Checkpoint-aware partial matching (Arbitrary / Checkpoints / ExactOnly) -> zero wasted imports
//  - Priority tiers (YieldPreserved > Pinned > LongConversation > Normal) + value-density eviction
//  - Hybrid transfer: RAM buffer storage + direct-file adoption (AdoptStagedFile) eliminating 3x RAM spikes
//  - Atomic .tmp -> rename disk writes, FastChecksum64 integrity, TTL expiration, and full management API
class SessionStateStore final {
public:
    static constexpr size_t kPrefixBlockTokens = 64;

    explicit SessionStateStore(StateCacheConfig config = {});
    ~SessionStateStore();
    SessionStateStore(const SessionStateStore&) = delete;
    SessionStateStore& operator=(const SessionStateStore&) = delete;

    void Configure(StateCacheConfig config);
    StateCacheConfig Config() const;

    bool ShouldSpill(size_t tokenLen, bool hasImages, bool hasStateTransfer,
                     bool bypassMinTokens = false) const noexcept;
    bool WouldAdmit(size_t tokenCount, size_t payloadBytes,
                    StateEntryPriority priority = StateEntryPriority::Normal,
                    bool forcePersistToDisk = false) const;

    // Allocates a unique staging path inside <diskDir>/.staging/ for direct worker file export.
    std::filesystem::path AllocateStagingPath();

    // Stores an in-memory payload in L2 RAM and optionally schedules async L3 Disk persistence.
    uint64_t StoreRam(StateStoreRequest req, std::shared_ptr<const std::vector<uint8_t>> bytes);

    // Atomically adopts a worker-written .state file directly into L3 Disk (zero Server RAM spike!).
    // Optionally loads a RAM copy too if req.keepInRam && fits RAM budget.
    uint64_t AdoptStagedFile(StateStoreRequest req, const std::filesystem::path& stagingFilePath);

    // Non-destructive best-prefix lookup honoring truncationMode + checkpointLengths.
    // Returns a shared RAM payload and/or retained disk .state path without deleting the entry.
    std::optional<StateCacheMatch> FindBestMatch(
        const std::string& fingerprint,
        const std::vector<int32_t>& prompt,
        const std::vector<VisionTokenSpan>& promptSpans,
        size_t minUsableTokens,
        bool allowPartial = true);

    // Loads & checksum-verifies bytes from a disk-backed match when caller needs a RAM buffer (e.g. SHM import).
    // Promotes to L2 RAM if budget permits without deleting the disk file.
    std::shared_ptr<const std::vector<uint8_t>> LoadVerifiedBytes(const StateCacheMatch& match);

    // Returns entries tagged as YieldPreserved (most valuable / recent first) for eager resume restore.
    std::vector<StateCacheMatch> ListYieldPreserved(const std::string& fingerprint, size_t maxCount = 8);

    // Releases YieldPreserved protection flag on entries (downgrading to LongConversation/Normal) after resume.
    size_t ClearYieldPreservedFlag(const std::string& fingerprint = {});

    // Management operations
    std::vector<StateCacheEntryView> ListEntries() const;
    bool SetPinned(uint64_t id, bool pinned);
    bool Evict(uint64_t id, bool includePinned = true);
    struct ClearResult {
        size_t evictedCount = 0;
        size_t freedRamBytes = 0;
        size_t freedDiskBytes = 0;
    };
    ClearResult Clear(StateClearScope scope, bool includePinned = false);
    // Safely releases RAM copies ONLY for entries already durably present on L3 disk.
    ClearResult DemoteDiskBackedRam();
    // Forces all eligible RAM-only entries (e.g. pinned/long or all) to flush to disk immediately.
    struct FlushResult {
        size_t scheduledCount = 0;
        size_t flushedBytes = 0;
    };
    FlushResult FlushAllToDisk(bool includeShort = false);

    void NoteSpillFailure();
    void NoteRestoreFailure();
    void NoteDiskDirectRead();
    StateCacheStats Stats() const;
    void WaitDiskIdle();
    size_t CleanupExpired();

    static std::string FingerprintDirName(const std::string& fingerprint);
    static std::string StateFileName(uint64_t id);
    static std::string MetaFileName(uint64_t id);

private:
    struct BlockHashPair {
        uint64_t h1 = 0;
        uint64_t h2 = 0;
        bool operator==(const BlockHashPair& o) const noexcept { return h1 == o.h1 && h2 == o.h2; }
    };

    struct Entry {
        uint64_t id = 0;
        std::string fingerprint;
        std::vector<int32_t> tokens;
        std::vector<BlockHashPair> blockHashes;
        std::vector<VisionTokenSpan> imageSpans;
        aila::state::StateTruncationMode truncationMode = aila::state::StateTruncationMode::ExactOnly;
        std::vector<uint32_t> checkpointLengths;
        StateEntryPriority priority = StateEntryPriority::Normal;
        bool pinned = false;
        bool yieldPreserved = false;
        bool hasDraftState = false;
        std::shared_ptr<const std::vector<uint8_t>> ramBytes;
        bool onDisk = false;
        bool diskWritePending = false;
        std::filesystem::path diskStatePath;
        std::filesystem::path diskMetaPath;
        size_t payloadBytes = 0;
        uint64_t payloadChecksum = 0;
        uint64_t lastUsedSeq = 0;
        uint64_t hitCount = 0;
        uint64_t createdAtMs = 0;
        uint64_t contentKey = 0;
    };

    struct DiskWriteJob {
        uint64_t id = 0;
        std::string fingerprint;
        std::vector<int32_t> tokens;
        std::vector<VisionTokenSpan> imageSpans;
        aila::state::StateTruncationMode truncationMode = aila::state::StateTruncationMode::ExactOnly;
        std::vector<uint32_t> checkpointLengths;
        StateEntryPriority priority = StateEntryPriority::Normal;
        bool pinned = false;
        bool yieldPreserved = false;
        bool hasDraftState = false;
        std::shared_ptr<const std::vector<uint8_t>> bytes;
        size_t payloadBytes = 0;
        uint64_t payloadChecksum = 0;
        uint64_t createdAtMs = 0;
        std::filesystem::path stateTmpPath;
        std::filesystem::path stateFinalPath;
        std::filesystem::path metaTmpPath;
        std::filesystem::path metaFinalPath;
    };

    static std::vector<BlockHashPair> ComputeBlockHashes(const std::vector<int32_t>& tokens);
    static uint64_t ContentKey(const std::vector<int32_t>& tokens) noexcept;
    static double HitMultiplier(uint64_t hits) noexcept;
    static int EffectivePriorityRank(const Entry& e, size_t protectTokens) noexcept;
    static int IncomingPriorityRank(size_t tokenCount, StateEntryPriority prio, size_t protectTokens) noexcept;
    static size_t ComputeUsablePrefix(const Entry& entry, size_t lcp, size_t minRequired, bool allowPartial) noexcept;

    double EntryDensityLocked(const Entry& entry) const noexcept;
    double IncomingDensity(size_t tokenCount, size_t payloadBytes, uint64_t hits,
                           StateEntryPriority prio) const noexcept;
    uint32_t FrequencyForLocked(uint64_t key) const noexcept;
    void RememberUseLocked(uint64_t key);
    size_t QueueLimitBytesLocked() const noexcept;

    bool AdmitRamLocked(size_t bytes, int incomingRank, double incomingDensity,
                        std::vector<std::filesystem::path>& filesToDelete);
    bool ReserveDiskLocked(size_t bytes, int incomingRank, double incomingDensity,
                           std::vector<std::filesystem::path>& filesToDelete);
    void RemoveDiskCopyLocked(Entry& entry, std::vector<std::filesystem::path>& filesToDelete);
    void EraseEntryLocked(std::unordered_map<uint64_t, Entry>::iterator it,
                          std::vector<std::filesystem::path>& filesToDelete);
    void CleanupExpiredLocked(uint64_t nowMs, std::vector<std::filesystem::path>& filesToDelete);
    void EnsureDiskThreadStarted();
    void DiskWriterLoop();
    void ScanDiskLocked(std::vector<std::filesystem::path>& filesToDelete);
    void DeleteOrDeferFiles(const std::vector<std::filesystem::path>& paths);
    std::shared_ptr<void> AcquireDiskReadLease(const std::filesystem::path& statePath);

    static bool WriteMetaFileAtomic(const std::filesystem::path& tmpPath,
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
                                    uint64_t createdAtMs);
    static bool ReadMetaFile(const std::filesystem::path& metaPath, Entry& outEntry);
    static bool WriteDiskJobFiles(const DiskWriteJob& job);

    struct FileLeaseRegistry;
    std::shared_ptr<FileLeaseRegistry> fileLeases_;

    StateCacheConfig config_;
    mutable std::mutex mutex_;
    std::unordered_map<uint64_t, Entry> entries_;
    uint64_t storeGeneration_ = 1;
    uint64_t nextId_ = 1;
    uint64_t useSeq_ = 0;
    size_t ramBytesUsed_ = 0;
    size_t diskBytesUsed_ = 0;
    size_t diskPendingBytes_ = 0;
    StateCacheStats stats_;
    std::unordered_map<uint64_t, uint32_t> frequency_;
    std::deque<uint64_t> frequencyOrder_;
    std::atomic<uint64_t> stagingSeq_{0};

    std::mutex metaWriteMutex_;
    std::mutex diskMutex_;
    std::condition_variable diskCv_;
    std::deque<DiskWriteJob> diskQueue_;
    size_t diskInFlight_ = 0;
    bool diskStop_ = false;
    bool diskThreadStarted_ = false;
    std::thread diskThread_;
};

} // namespace aila::server
