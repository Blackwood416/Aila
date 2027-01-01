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
};

// A serialized session state blob returned by FindFullPrefixMatch.
struct SmartCacheMatch {
    uint64_t id = 0;
    std::string fingerprint;
    std::vector<int32_t> tokens;
    std::vector<VisionTokenSpan> imageSpans;
    std::shared_ptr<std::vector<uint8_t>> bytes;
    size_t payloadBytes = 0;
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

    // Stores a session state blob. Applies duplicate/prefix de-duplication,
    // RAM admission control (protects long conversations from short side
    // requests), and schedules a background disk write for long conversations.
    // Returns the entry id, or 0 when the blob was rejected.
    uint64_t Store(const std::string& fingerprint,
                   const std::vector<int32_t>& tokens,
                   const std::vector<VisionTokenSpan>& imageSpans,
                   std::shared_ptr<std::vector<uint8_t>> bytes);

    // Finds the longest cached entry whose complete token sequence is a strict
    // prefix of `prompt`, removes it from the cache and returns its payload.
    // Strict prefix (cached tokens < prompt tokens) keeps at least one prompt
    // token uncached so generation can run normally after restore.
    std::optional<SmartCacheMatch> FindFullPrefixMatch(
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
    void Clear();

    // Exposed for unit tests / diagnostics.
    static std::string EntryFileName(uint64_t id);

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
    };

    double EntryValueLocked(const Entry& entry) const noexcept;
    static double EntryValue(const Entry& entry, size_t protectTokens) noexcept;

    // Under lock: ensure RAM budget can accept `bytes`. Returns true when
    // accepted; collects disk files that became orphaned into `filesToDelete`.
    bool AdmitRamLocked(size_t bytes, double incomingValue, std::vector<std::filesystem::path>& filesToDelete);
    // Under lock: evicts lowest-value disk entries to make room for `bytes`.
    // Returns false without evicting anything when an existing disk entry is
    // more valuable than the incoming blob.
    bool ReserveDiskLocked(size_t bytes, double incomingValue, std::vector<std::filesystem::path>& filesToDelete);
    void EraseEntryLocked(std::unordered_map<uint64_t, Entry>::iterator it,
                          std::vector<std::filesystem::path>& filesToDelete);
    void RemoveDiskCopyLocked(Entry& entry, std::vector<std::filesystem::path>& filesToDelete);
    std::optional<SmartCacheMatch> LoadDiskEntry(uint64_t id, std::filesystem::path path);

    void DiskWriterLoop();
    void ScanDiskLocked(std::vector<std::filesystem::path>& filesToDelete);
    bool WriteDiskFile(const DiskWriteJob& job) const;
    static bool ReadDiskHeader(const std::filesystem::path& path,
                               std::string& fingerprint,
                               std::vector<int32_t>& tokens,
                               std::vector<VisionTokenSpan>& spans,
                               uint64_t& entryId,
                               size_t& payloadBytes,
                               size_t& payloadOffset);
    static std::vector<uint8_t> EncodeDiskHeader(uint64_t id,
                                                 const std::string& fingerprint,
                                                 const std::vector<int32_t>& tokens,
                                                 const std::vector<VisionTokenSpan>& imageSpans,
                                                 size_t payloadBytes);

    SmartCacheConfig config_;
    mutable std::mutex mutex_;
    std::unordered_map<uint64_t, Entry> entries_;
    uint64_t nextId_ = 1;
    uint64_t useSeq_ = 0;
    size_t ramBytesUsed_ = 0;
    size_t diskBytesUsed_ = 0;
    size_t diskPendingBytes_ = 0;
    SmartCacheStats stats_;

    std::mutex diskMutex_;
    std::condition_variable diskCv_;
    std::deque<DiskWriteJob> diskQueue_;
    size_t diskInFlight_ = 0;
    bool diskStop_ = false;
    bool diskThreadStarted_ = false;
    std::thread diskThread_;
};

} // namespace aila::server
