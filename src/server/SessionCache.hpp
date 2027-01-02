#pragma once

#include "server/ChatCodec.hpp"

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

// Smart KV Cache: decouples logical cached sessions from the small set of
// GPU-resident worker slots. Evicted sessions are serialized (via the Worker
// session_state_transfer_v1 state export/import path) into a byte-budgeted
// host-RAM tier and, for long conversations, a byte-budgeted disk tier.
struct SmartCacheConfig {
    bool enabled = true;
    // Default 8 GiB host RAM cache budget.
    size_t ramBytes = 8ull * 1024ull * 1024ull * 1024ull;
    // Default 16 GiB disk persistence budget.
    size_t diskBytes = 16ull * 1024ull * 1024ull * 1024ull;
    // Disk persistence only stores long conversations by default (>= 48K tokens).
    size_t diskMinTokens = 48u * 1024u;
    // Minimum cached token count eligible for spill/restore.
    size_t minTokens = 512;
    // Long-conversation protection threshold used by the value function.
    size_t protectTokens = 4096;
    // Entries older than this are expired by cleanup (0 disables TTL expiry).
    uint64_t ttlMs = 7ull * 24ull * 60ull * 60ull * 1000ull;
    // Bound on queued background disk write payloads (0 = diskBytes).
    size_t diskQueueMaxBytes = 8ull * 1024ull * 1024ull * 1024ull;
    // Partial restore is attempted only when the divergence is within this
    // many tokens of the cached tail (matches N recent recurrent snapshots).
    size_t partialRestoreTailTokens = 16u * 1024u;
    std::filesystem::path diskDir;
};

struct SmartCacheStats {
    uint64_t ramEntries = 0;
    uint64_t diskEntries = 0;
    uint64_t ramBytes = 0;
    uint64_t diskBytes = 0;
    uint64_t diskPendingBytes = 0;
    uint64_t spillsStored = 0;
    uint64_t spillsRejected = 0;
    uint64_t spillsFailed = 0;
    uint64_t restoreHits = 0;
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

// A serialized session state blob returned by the prefix lookup APIs.
struct SmartCacheMatch {
    uint64_t id = 0;
    std::string fingerprint;
    std::vector<int32_t> tokens;
    std::vector<VisionTokenSpan> imageSpans;
    std::shared_ptr<std::vector<uint8_t>> bytes;
    size_t payloadBytes = 0;
    // Longest usable prefix of `tokens` matched against the incoming prompt.
    // Equal to tokens.size() for a complete-prefix match.
    size_t matchedPrefix = 0;
    bool fromDisk = false;
};

class SessionCache final {
public:
    explicit SessionCache(SmartCacheConfig config = {});
    ~SessionCache();
    SessionCache(const SessionCache&) = delete;
    SessionCache& operator=(const SessionCache&) = delete;

    void Configure(SmartCacheConfig config);
    SmartCacheConfig Config() const;
    const SmartCacheConfig& ConfigRef() const noexcept { return config_; }

    // True when a spill of this session is worthwhile under current policy.
    bool ShouldSpill(size_t tokenLen, bool hasImages, bool hasStateTransfer) const noexcept;

    // Read-only admission preview for a blob with the given token count and
    // payload size. Used by callers to skip expensive state exports early.
    bool WouldAdmit(size_t tokenCount, size_t payloadBytes) const;

    // Stores a session state blob. Applies duplicate/prefix de-duplication,
    // value-density admission control (protects long conversations from short
    // side requests), and schedules a background disk write for long sessions.
    // Returns the entry id, or 0 when the blob was rejected.
    uint64_t Store(const std::string& fingerprint,
                   const std::vector<int32_t>& tokens,
                   const std::vector<VisionTokenSpan>& imageSpans,
                   std::shared_ptr<std::vector<uint8_t>> bytes);

    // Complete-prefix lookup: cached tokens must be a strict prefix of prompt.
    std::optional<SmartCacheMatch> FindFullPrefixMatch(
        const std::string& fingerprint,
        const std::vector<int32_t>& prompt,
        const std::vector<VisionTokenSpan>& promptSpans,
        size_t minTokens);

    // Best-prefix lookup: complete prefix or partial prefix near the cached
    // tail (bounded by partialRestoreTailTokens). matchedPrefix reports the
    // usable LCP; callers truncate the restored session to it.
    std::optional<SmartCacheMatch> FindBestPrefixMatch(
        const std::string& fingerprint,
        const std::vector<int32_t>& prompt,
        const std::vector<VisionTokenSpan>& promptSpans,
        size_t minTokens);

    // Removes an entry (and its disk file) by id. Returns true if removed.
    bool Erase(uint64_t id);

    void NoteSpillFailure();
    void NoteRestoreFailure();
    SmartCacheStats Stats() const;
    // Waits for queued background disk writes to finish (used by tests/shutdown).
    void FlushDisk();
    // Removes expired entries according to ttlMs. Returns entries removed.
    size_t CleanupExpired();
    void Clear();

    // Exposed for unit tests / diagnostics.
    static std::string EntryFileName(uint64_t id);
    static std::string FingerprintDirectoryName(const std::string& fingerprint);

private:
    struct Entry {
        uint64_t id = 0;
        std::string fingerprint;
        std::vector<int32_t> tokens;
        std::vector<VisionTokenSpan> imageSpans;
        std::shared_ptr<std::vector<uint8_t>> ramBytes;
        bool onDisk = false;
        std::filesystem::path diskPath;
        size_t payloadBytes = 0;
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
        std::shared_ptr<std::vector<uint8_t>> bytes;
        std::filesystem::path tmpPath;
        std::filesystem::path finalPath;
        size_t payloadBytes = 0;
        uint64_t createdAtMs = 0;
    };

    static uint64_t ContentKey(const std::vector<int32_t>& tokens) noexcept;
    static uint64_t PayloadChecksum(const uint8_t* data, size_t size) noexcept;
    static double HitMultiplier(uint64_t hits) noexcept;

    double EntryDensityLocked(const Entry& entry) const noexcept;
    double IncomingDensity(size_t tokenCount, size_t payloadBytes, uint64_t hits) const noexcept;
    uint32_t FrequencyForLocked(uint64_t key) const noexcept;
    void RememberUseLocked(uint64_t key);

    // Under lock: ensure RAM budget can accept `bytes` under value-density
    // admission. Collects orphaned disk files into `filesToDelete`.
    bool AdmitRamLocked(size_t bytes, double incomingDensity,
                        std::vector<std::filesystem::path>& filesToDelete);
    // Under lock: evicts lowest-density disk entries to make room for `bytes`.
    bool ReserveDiskLocked(size_t bytes, double incomingDensity,
                           std::vector<std::filesystem::path>& filesToDelete);
    void EraseEntryLocked(std::unordered_map<uint64_t, Entry>::iterator it,
                          std::vector<std::filesystem::path>& filesToDelete);
    void RemoveDiskCopyLocked(Entry& entry, std::vector<std::filesystem::path>& filesToDelete);
    std::optional<SmartCacheMatch> LoadDiskEntry(uint64_t id, const std::filesystem::path& path);
    std::optional<SmartCacheMatch> FindMatch(
        const std::string& fingerprint,
        const std::vector<int32_t>& prompt,
        const std::vector<VisionTokenSpan>& promptSpans,
        size_t minTokens,
        bool allowPartial);
    void CleanupExpiredLocked(uint64_t nowMs,
                              std::vector<std::filesystem::path>& filesToDelete);
    size_t QueueLimitBytes() const noexcept;

    void DiskWriterLoop();
    void ScanDiskLocked(std::vector<std::filesystem::path>& filesToDelete);
    bool WriteDiskFile(const DiskWriteJob& job) const;
    static bool ReadDiskHeader(const std::filesystem::path& path,
                               std::string& fingerprint,
                               std::vector<int32_t>& tokens,
                               std::vector<VisionTokenSpan>& spans,
                               uint64_t& entryId,
                               size_t& payloadBytes,
                               size_t& payloadOffset,
                               uint64_t& checksum,
                               uint64_t& createdAtMs);
    static std::vector<uint8_t> EncodeDiskHeader(uint64_t id,
                                                 const std::string& fingerprint,
                                                 const std::vector<int32_t>& tokens,
                                                 const std::vector<VisionTokenSpan>& imageSpans,
                                                 size_t payloadBytes,
                                                 uint64_t checksum,
                                                 uint64_t createdAtMs);

    SmartCacheConfig config_;
    mutable std::mutex mutex_;
    std::unordered_map<uint64_t, Entry> entries_;
    uint64_t nextId_ = 1;
    uint64_t useSeq_ = 0;
    size_t ramBytesUsed_ = 0;
    size_t diskBytesUsed_ = 0;
    size_t diskPendingBytes_ = 0;
    SmartCacheStats stats_;
    // Small bounded frequency sketch keyed by token content hash.
    std::unordered_map<uint64_t, uint32_t> frequency_;
    std::deque<uint64_t> frequencyOrder_;
    uint64_t lastExpiryCleanupMs_ = 0;

    std::mutex diskMutex_;
    std::condition_variable diskCv_;
    std::deque<DiskWriteJob> diskQueue_;
    size_t diskInFlight_ = 0;
    bool diskStop_ = false;
    bool diskThreadStarted_ = false;
    std::thread diskThread_;
};

} // namespace aila::server
