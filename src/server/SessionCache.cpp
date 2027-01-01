#include "server/SessionCache.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <system_error>

namespace aila::server {
namespace {

constexpr char kDiskMagic[8] = {'A', 'I', 'L', 'A', 'S', 'C', '0', '1'};
constexpr uint32_t kDiskVersion = 1;
constexpr size_t kFixedHeaderBytes = 56;

void AppendBytes(std::vector<uint8_t>& out, const void* data, size_t size) {
    if (size == 0) return;
    const size_t pos = out.size();
    out.resize(pos + size);
    std::memcpy(out.data() + pos, data, size);
}

void AppendU32(std::vector<uint8_t>& out, uint32_t value) {
    AppendBytes(out, &value, sizeof(value));
}

void AppendU64(std::vector<uint8_t>& out, uint64_t value) {
    AppendBytes(out, &value, sizeof(value));
}

bool ReadPod(std::istream& in, void* dst, size_t size) {
    if (size == 0) return true;
    in.read(static_cast<char*>(dst), static_cast<std::streamsize>(size));
    return static_cast<size_t>(in.gcount()) == size && in.good();
}

uint64_t NowMs() {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count());
}

void DeleteFiles(const std::vector<std::filesystem::path>& paths) noexcept {
    for (const auto& path : paths) {
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
}

} // namespace

std::string SessionCache::EntryFileName(uint64_t id) {
    return "entry_" + std::to_string(id) + ".sc";
}

SessionCache::SessionCache(SmartCacheConfig config) {
    Configure(std::move(config));
}

SessionCache::~SessionCache() {
    FlushDisk();
    {
        std::lock_guard<std::mutex> lock(diskMutex_);
        diskStop_ = true;
    }
    diskCv_.notify_all();
    if (diskThread_.joinable()) {
        try { diskThread_.join(); } catch (...) {}
    }
}

void SessionCache::Configure(SmartCacheConfig config) {
    std::vector<std::filesystem::path> filesToDelete;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        config_ = std::move(config);
        for (auto& [id, entry] : entries_) {
            (void)id;
            if (entry.onDisk && !entry.diskPath.empty()) filesToDelete.push_back(entry.diskPath);
        }
        entries_.clear();
        ramBytesUsed_ = 0;
        diskBytesUsed_ = 0;
        diskPendingBytes_ = 0;
        useSeq_ = 0;
        if (config_.enabled && config_.diskBytes > 0 && !config_.diskDir.empty()) {
            std::error_code ec;
            std::filesystem::create_directories(config_.diskDir, ec);
            if (!ec) ScanDiskLocked(filesToDelete);
        }
    }
    DeleteFiles(filesToDelete);
    if (!diskThreadStarted_ && config_.enabled && config_.diskBytes > 0 && !config_.diskDir.empty()) {
        std::lock_guard<std::mutex> lock(diskMutex_);
        if (!diskThreadStarted_) {
            diskStop_ = false;
            diskThreadStarted_ = true;
            try {
                diskThread_ = std::thread([this] { DiskWriterLoop(); });
            } catch (...) {
                diskThreadStarted_ = false;
            }
        }
    }
}

SmartCacheConfig SessionCache::Config() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return config_;
}

bool SessionCache::ShouldSpill(size_t tokenLen, bool hasImages, bool hasStateTransfer) const noexcept {
    if (!config_.enabled || !hasStateTransfer || hasImages) return false;
    if (config_.ramBytes == 0 && config_.diskBytes == 0) return false;
    return tokenLen >= config_.minTokens;
}

double SessionCache::EntryValue(const Entry& entry, size_t protectTokens) noexcept {
    double value = static_cast<double>(entry.tokens.size()) *
                   (1.0 + 0.25 * std::log2(1.0 + static_cast<double>(entry.hitCount)));
    if (entry.tokens.size() >= protectTokens) value *= 4.0;
    return value;
}

double SessionCache::EntryValueLocked(const Entry& entry) const noexcept {
    return EntryValue(entry, config_.protectTokens);
}

bool SessionCache::AdmitRamLocked(size_t bytes,
                                  double incomingValue,
                                  std::vector<std::filesystem::path>& filesToDelete) {
    if (config_.ramBytes == 0 || bytes > config_.ramBytes) return false;
    while (ramBytesUsed_ + bytes > config_.ramBytes) {
        uint64_t victimId = 0;
        double victimCost = std::numeric_limits<double>::infinity();
        uint64_t victimSeq = 0;
        for (const auto& [id, entry] : entries_) {
            if (!entry.ramBytes) continue;
            const double value = EntryValueLocked(entry);
            // Demoting a entry that still has a disk copy costs no data loss.
            const double cost = entry.onDisk ? value * 0.25 : value;
            if (victimId == 0 || cost < victimCost ||
                (cost == victimCost && entry.lastUsedSeq < victimSeq)) {
                victimId = id;
                victimCost = cost;
                victimSeq = entry.lastUsedSeq;
            }
        }
        if (victimId == 0) return false;
        auto it = entries_.find(victimId);
        if (it == entries_.end()) return false;
        Entry& victim = it->second;
        if (victim.onDisk) {
            victim.ramBytes.reset();
            ramBytesUsed_ -= victim.payloadBytes;
            ++stats_.ramEvictions;
            continue;
        }
        if (EntryValueLocked(victim) > incomingValue) {
            // Admission control: never let a cheaper short side request evict
            // a more valuable cached conversation.
            return false;
        }
        const uint64_t seq = victim.lastUsedSeq;
        ramBytesUsed_ -= victim.payloadBytes;
        if (!victim.diskPath.empty()) filesToDelete.push_back(victim.diskPath);
        entries_.erase(it);
        (void)seq;
        ++stats_.ramEvictions;
    }
    return true;
}

bool SessionCache::ReserveDiskLocked(size_t bytes,
                                     double incomingValue,
                                     std::vector<std::filesystem::path>& filesToDelete) {
    if (config_.diskBytes == 0 || bytes > config_.diskBytes) return false;
    const size_t used = diskBytesUsed_ + diskPendingBytes_;
    if (used + bytes <= config_.diskBytes) return true;
    std::vector<std::pair<double, uint64_t>> candidates;
    candidates.reserve(entries_.size());
    for (const auto& [id, entry] : entries_) {
        if (!entry.onDisk) continue;
        const double value = EntryValueLocked(entry);
        candidates.emplace_back(value, id);
    }
    std::sort(candidates.begin(), candidates.end(), [&](const auto& a, const auto& b) {
        if (a.first != b.first) return a.first < b.first;
        const auto ia = entries_.find(a.second);
        const auto ib = entries_.find(b.second);
        return (ia != entries_.end() && ib != entries_.end())
            ? ia->second.lastUsedSeq < ib->second.lastUsedSeq : a.second < b.second;
    });
    size_t freeable = 0;
    std::vector<uint64_t> victims;
    for (const auto& [value, id] : candidates) {
        if (value > incomingValue) break;
        auto it = entries_.find(id);
        if (it == entries_.end() || !it->second.onDisk) continue;
        freeable += it->second.payloadBytes;
        victims.push_back(id);
        if (used - freeable + bytes <= config_.diskBytes) break;
    }
    if (used < freeable || used - freeable + bytes > config_.diskBytes) return false;
    for (const uint64_t id : victims) {
        auto it = entries_.find(id);
        if (it == entries_.end()) continue;
        Entry& victim = it->second;
        if (!victim.diskPath.empty()) filesToDelete.push_back(victim.diskPath);
        diskBytesUsed_ -= victim.payloadBytes;
        victim.onDisk = false;
        victim.diskPath.clear();
        ++stats_.diskEvictions;
        if (!victim.ramBytes) entries_.erase(it);
    }
    return true;
}

void SessionCache::RemoveDiskCopyLocked(Entry& entry, std::vector<std::filesystem::path>& filesToDelete) {
    if (!entry.onDisk) return;
    if (!entry.diskPath.empty()) filesToDelete.push_back(entry.diskPath);
    diskBytesUsed_ -= entry.payloadBytes;
    entry.onDisk = false;
    entry.diskPath.clear();
}

void SessionCache::EraseEntryLocked(std::unordered_map<uint64_t, Entry>::iterator it,
                                    std::vector<std::filesystem::path>& filesToDelete) {
    if (it == entries_.end()) return;
    Entry& entry = it->second;
    if (entry.ramBytes) ramBytesUsed_ -= entry.payloadBytes;
    if (entry.onDisk) {
        if (!entry.diskPath.empty()) filesToDelete.push_back(entry.diskPath);
        diskBytesUsed_ -= entry.payloadBytes;
    } else if (!entry.diskPath.empty()) {
        // Pending background write owns this path; it will discard it if the
        // entry is gone by the time the write finishes.
    }
    entries_.erase(it);
}

uint64_t SessionCache::Store(const std::string& fingerprint,
                             const std::vector<int32_t>& tokens,
                             const std::vector<VisionTokenSpan>& imageSpans,
                             std::shared_ptr<std::vector<uint8_t>> bytes) {
    if (!bytes || bytes->empty() || tokens.empty()) return 0;
    const size_t payloadBytes = bytes->size();
    std::vector<std::filesystem::path> filesToDelete;
    DiskWriteJob diskJob;
    bool scheduleDisk = false;
    uint64_t resultId = 0;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!config_.enabled) return 0;
        bool redundant = false;
        std::vector<uint64_t> replaceIds;
        for (const auto& [id, entry] : entries_) {
            if (entry.fingerprint != fingerprint) continue;
            if (entry.tokens == tokens) {
                replaceIds.push_back(id);
                continue;
            }
            if (entry.tokens.size() > tokens.size() &&
                std::equal(tokens.begin(), tokens.end(), entry.tokens.begin())) {
                redundant = true;
                break;
            }
            if (entry.tokens.size() < tokens.size() &&
                std::equal(entry.tokens.begin(), entry.tokens.end(), tokens.begin())) {
                replaceIds.push_back(id);
            }
        }
        if (redundant) {
            ++stats_.spillsRejected;
            return 0;
        }

        const double incomingValue =
            static_cast<double>(tokens.size()) *
            (tokens.size() >= config_.protectTokens ? 4.0 : 1.0);
        // Exact duplicates or shorter prefixes superseded by this longer blob
        // must not count against the incoming blob's own admission.
        for (const uint64_t id : replaceIds) {
            auto old = entries_.find(id);
            if (old != entries_.end()) EraseEntryLocked(old, filesToDelete);
        }
        const bool ramAdmitted =
            config_.ramBytes >= payloadBytes && AdmitRamLocked(payloadBytes, incomingValue, filesToDelete);
        const bool diskEligible =
            config_.diskBytes > 0 && !config_.diskDir.empty() &&
            tokens.size() >= config_.diskMinTokens && payloadBytes <= config_.diskBytes;
        const bool diskAdmitted =
            diskEligible && ReserveDiskLocked(payloadBytes, incomingValue, filesToDelete);
        if (!ramAdmitted && !diskAdmitted) {
            DeleteFiles(filesToDelete);
            ++stats_.spillsRejected;
            return 0;
        }

        Entry entry;
        entry.id = nextId_++;
        entry.fingerprint = fingerprint;
        entry.tokens = tokens;
        entry.imageSpans = imageSpans;
        entry.payloadBytes = payloadBytes;
        entry.ramBytes = ramAdmitted ? bytes : nullptr;
        entry.lastUsedSeq = ++useSeq_;
        entry.createdAtMs = NowMs();
        if (ramAdmitted) ramBytesUsed_ += payloadBytes;
        resultId = entry.id;

        if (diskAdmitted) {
            const std::string fileName = EntryFileName(entry.id);
            diskJob.id = entry.id;
            diskJob.fingerprint = fingerprint;
            diskJob.tokens = tokens;
            diskJob.imageSpans = imageSpans;
            diskJob.bytes = bytes;
            diskJob.payloadBytes = payloadBytes;
            diskJob.finalPath = config_.diskDir / fileName;
            diskJob.tmpPath = config_.diskDir / (fileName + ".tmp");
            diskPendingBytes_ += payloadBytes;
            scheduleDisk = true;
        }
        entries_.emplace(entry.id, std::move(entry));
        ++stats_.spillsStored;
    }
    DeleteFiles(filesToDelete);
    if (scheduleDisk) {
        {
            std::lock_guard<std::mutex> lock(diskMutex_);
            diskQueue_.push_back(std::move(diskJob));
        }
        diskCv_.notify_one();
    }
    return resultId;
}

bool SessionCache::ReadDiskHeader(const std::filesystem::path& path,
                                  std::string& fingerprint,
                                  std::vector<int32_t>& tokens,
                                  std::vector<VisionTokenSpan>& spans,
                                  uint64_t& entryId,
                                  size_t& payloadBytes,
                                  size_t& payloadOffset) {
    std::ifstream in(path, std::ios::binary);
    if (!in.is_open()) return false;
    char magic[8]{};
    if (!ReadPod(in, magic, sizeof(magic)) || std::memcmp(magic, kDiskMagic, sizeof(kDiskMagic)) != 0) {
        return false;
    }
    uint32_t version = 0, reserved = 0, fingerprintLen = 0, pad = 0;
    uint64_t id = 0, payload = 0, tokenCount = 0, spanCount = 0;
    if (!ReadPod(in, &version, sizeof(version)) || version != kDiskVersion ||
        !ReadPod(in, &reserved, sizeof(reserved)) ||
        !ReadPod(in, &id, sizeof(id)) ||
        !ReadPod(in, &payload, sizeof(payload)) ||
        !ReadPod(in, &tokenCount, sizeof(tokenCount)) ||
        !ReadPod(in, &spanCount, sizeof(spanCount)) ||
        !ReadPod(in, &fingerprintLen, sizeof(fingerprintLen)) ||
        !ReadPod(in, &pad, sizeof(pad))) {
        return false;
    }
    (void)reserved;
    (void)pad;
    if (id == 0 || payload == 0 || payload > (1ull << 42) ||
        tokenCount == 0 || tokenCount > (8ull << 20) ||
        spanCount > 1024 || fingerprintLen == 0 || fingerprintLen > 4096) {
        return false;
    }
    fingerprint.resize(fingerprintLen);
    if (!ReadPod(in, fingerprint.data(), fingerprintLen)) return false;
    tokens.resize(static_cast<size_t>(tokenCount));
    if (!ReadPod(in, tokens.data(), static_cast<size_t>(tokenCount) * sizeof(int32_t))) return false;
    spans.clear();
    spans.reserve(static_cast<size_t>(spanCount));
    for (uint64_t i = 0; i < spanCount; ++i) {
        VisionTokenSpan span;
        uint64_t start = 0, end = 0;
        uint32_t shaLen = 0;
        if (!ReadPod(in, &start, sizeof(start)) ||
            !ReadPod(in, &end, sizeof(end)) ||
            !ReadPod(in, &shaLen, sizeof(shaLen)) ||
            shaLen > 1024) {
            return false;
        }
        span.startToken = static_cast<size_t>(start);
        span.endToken = static_cast<size_t>(end);
        span.sha256.resize(shaLen);
        if (!ReadPod(in, span.sha256.data(), shaLen)) return false;
        spans.push_back(std::move(span));
    }
    const std::streampos pos = in.tellg();
    if (pos < 0) return false;
    payloadOffset = static_cast<size_t>(pos);
    std::error_code ec;
    const auto fileSize = std::filesystem::file_size(path, ec);
    if (ec || fileSize != static_cast<uint64_t>(payloadOffset) + payload) return false;
    entryId = id;
    payloadBytes = static_cast<size_t>(payload);
    return true;
}

std::vector<uint8_t> SessionCache::EncodeDiskHeader(uint64_t id,
                                                    const std::string& fingerprint,
                                                    const std::vector<int32_t>& tokens,
                                                    const std::vector<VisionTokenSpan>& imageSpans,
                                                    size_t payloadBytes) {
    std::vector<uint8_t> header;
    header.reserve(kFixedHeaderBytes + fingerprint.size() + tokens.size() * sizeof(int32_t) +
                   imageSpans.size() * 84 + 64);
    AppendBytes(header, kDiskMagic, sizeof(kDiskMagic));
    AppendU32(header, kDiskVersion);
    AppendU32(header, 0);
    AppendU64(header, id);
    AppendU64(header, static_cast<uint64_t>(payloadBytes));
    AppendU64(header, static_cast<uint64_t>(tokens.size()));
    AppendU64(header, static_cast<uint64_t>(imageSpans.size()));
    AppendU32(header, static_cast<uint32_t>(fingerprint.size()));
    AppendU32(header, 0);
    AppendBytes(header, fingerprint.data(), fingerprint.size());
    if (!tokens.empty()) AppendBytes(header, tokens.data(), tokens.size() * sizeof(int32_t));
    for (const auto& span : imageSpans) {
        AppendU64(header, static_cast<uint64_t>(span.startToken));
        AppendU64(header, static_cast<uint64_t>(span.endToken));
        AppendU32(header, static_cast<uint32_t>(span.sha256.size()));
        AppendBytes(header, span.sha256.data(), span.sha256.size());
    }
    return header;
}

bool SessionCache::WriteDiskFile(const DiskWriteJob& job) const {
    std::error_code ec;
    std::filesystem::create_directories(job.finalPath.parent_path(), ec);
    if (ec) return false;
    const std::vector<uint8_t> header =
        EncodeDiskHeader(job.id, job.fingerprint, job.tokens, job.imageSpans, job.payloadBytes);
    {
        std::ofstream out(job.tmpPath, std::ios::binary | std::ios::trunc);
        if (!out.is_open()) return false;
        if (!header.empty()) {
            out.write(reinterpret_cast<const char*>(header.data()),
                      static_cast<std::streamsize>(header.size()));
        }
        if (job.bytes && !job.bytes->empty()) {
            out.write(reinterpret_cast<const char*>(job.bytes->data()),
                      static_cast<std::streamsize>(job.bytes->size()));
        }
        out.flush();
        if (!out.good()) {
            out.close();
            std::filesystem::remove(job.tmpPath, ec);
            return false;
        }
    }
    std::filesystem::rename(job.tmpPath, job.finalPath, ec);
    if (ec) {
        std::filesystem::remove(job.finalPath, ec);
        ec.clear();
        std::filesystem::rename(job.tmpPath, job.finalPath, ec);
    }
    if (ec) {
        std::filesystem::remove(job.tmpPath, ec);
        return false;
    }
    return true;
}

void SessionCache::DiskWriterLoop() {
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
        const bool ok = WriteDiskFile(job);
        std::vector<std::filesystem::path> deleteAfter;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            diskPendingBytes_ -= std::min(diskPendingBytes_, job.payloadBytes);
            auto it = entries_.find(job.id);
            if (!ok) {
                ++stats_.diskWriteFailures;
            } else if (it == entries_.end()) {
                deleteAfter.push_back(job.finalPath);
            } else {
                it->second.onDisk = true;
                it->second.diskPath = job.finalPath;
                diskBytesUsed_ += job.payloadBytes;
                ++stats_.diskWrites;
            }
        }
        DeleteFiles(deleteAfter);
        {
            std::lock_guard<std::mutex> lock(diskMutex_);
            if (diskInFlight_ > 0) --diskInFlight_;
        }
        diskCv_.notify_all();
    }
}

void SessionCache::ScanDiskLocked(std::vector<std::filesystem::path>& filesToDelete) {
    std::error_code ec;
    if (!std::filesystem::is_directory(config_.diskDir, ec)) return;
    std::vector<std::filesystem::path> files;
    for (const auto& item : std::filesystem::directory_iterator(config_.diskDir, ec)) {
        if (ec) break;
        if (!item.is_regular_file(ec)) continue;
        const auto name = item.path().filename().u8string();
        if (name.rfind("entry_", 0) != 0 || name.size() < 3 ||
            name.substr(name.size() - 3) != ".sc") {
            continue;
        }
        files.push_back(item.path());
    }
    std::sort(files.begin(), files.end());
    for (const auto& path : files) {
        std::string fingerprint;
        std::vector<int32_t> tokens;
        std::vector<VisionTokenSpan> spans;
        uint64_t id = 0;
        size_t payloadBytes = 0;
        size_t payloadOffset = 0;
        if (!ReadDiskHeader(path, fingerprint, tokens, spans, id, payloadBytes, payloadOffset)) {
            continue;
        }
        (void)payloadOffset;
        if (entries_.find(id) != entries_.end()) continue;
        Entry entry;
        entry.id = id;
        entry.fingerprint = std::move(fingerprint);
        entry.tokens = std::move(tokens);
        entry.imageSpans = std::move(spans);
        entry.onDisk = true;
        entry.diskPath = path;
        entry.payloadBytes = payloadBytes;
        entry.lastUsedSeq = ++useSeq_;
        entry.createdAtMs = NowMs();
        entries_.emplace(id, std::move(entry));
        diskBytesUsed_ += payloadBytes;
        if (id >= nextId_) nextId_ = id + 1;
    }
    // Enforce disk budget on startup by dropping the least valuable long entries.
    while (diskBytesUsed_ > config_.diskBytes && !entries_.empty()) {
        uint64_t victimId = 0;
        double victimValue = std::numeric_limits<double>::infinity();
        for (const auto& [id, entry] : entries_) {
            if (!entry.onDisk) continue;
            const double value = EntryValueLocked(entry);
            if (victimId == 0 || value < victimValue) {
                victimId = id;
                victimValue = value;
            }
        }
        if (victimId == 0) break;
        auto it = entries_.find(victimId);
        if (it == entries_.end()) break;
        EraseEntryLocked(it, filesToDelete);
    }
}

std::optional<SmartCacheMatch> SessionCache::LoadDiskEntry(uint64_t id, std::filesystem::path path) {
    std::string fingerprint;
    std::vector<int32_t> tokens;
    std::vector<VisionTokenSpan> spans;
    uint64_t fileId = 0;
    size_t payloadBytes = 0;
    size_t payloadOffset = 0;
    if (!ReadDiskHeader(path, fingerprint, tokens, spans, fileId, payloadBytes, payloadOffset) ||
        fileId != id) {
        return std::nullopt;
    }
    auto bytes = std::make_shared<std::vector<uint8_t>>(payloadBytes);
    {
        std::ifstream in(path, std::ios::binary);
        if (!in.is_open()) return std::nullopt;
        in.seekg(static_cast<std::streamoff>(payloadOffset), std::ios::beg);
        if (!in.good()) return std::nullopt;
        if (!ReadPod(in, bytes->data(), payloadBytes)) return std::nullopt;
    }
    {
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
    {
        std::lock_guard<std::mutex> lock(mutex_);
        ++stats_.diskReads;
    }
    SmartCacheMatch match;
    match.id = id;
    match.fingerprint = std::move(fingerprint);
    match.tokens = std::move(tokens);
    match.imageSpans = std::move(spans);
    match.bytes = std::move(bytes);
    match.payloadBytes = payloadBytes;
    match.fromDisk = true;
    return match;
}

std::optional<SmartCacheMatch> SessionCache::FindFullPrefixMatch(
    const std::string& fingerprint,
    const std::vector<int32_t>& prompt,
    const std::vector<VisionTokenSpan>& promptSpans,
    size_t minTokens) {
    if (prompt.empty()) return std::nullopt;
    Entry chosen;
    bool haveChosen = false;
    std::filesystem::path chosenDiskPath;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        const size_t required = std::max(minTokens, config_.minTokens);
        for (const auto& [id, entry] : entries_) {
            (void)id;
            if (!config_.enabled || entry.fingerprint != fingerprint) continue;
            if (!entry.ramBytes && !entry.onDisk) continue;
            const size_t len = entry.tokens.size();
            if (len < required || len >= prompt.size()) continue;
            if (entry.imageSpans.size() != promptSpans.size()) continue;
            if (!entry.imageSpans.empty()) continue;  // text-only cache tier
            if (!std::equal(entry.tokens.begin(), entry.tokens.end(), prompt.begin())) continue;
            bool better = !haveChosen;
            if (!better) {
                if (len != chosen.tokens.size()) {
                    better = len > chosen.tokens.size();
                } else if ((entry.ramBytes != nullptr) != (chosen.ramBytes != nullptr)) {
                    better = entry.ramBytes != nullptr;
                } else {
                    better = entry.lastUsedSeq > chosen.lastUsedSeq;
                }
            }
            if (better) {
                chosen = entry;
                haveChosen = true;
            }
        }
        if (!haveChosen) {
            ++stats_.restoreMisses;
            return std::nullopt;
        }
        auto it = entries_.find(chosen.id);
        if (it == entries_.end()) return std::nullopt;
        if (chosen.ramBytes) ramBytesUsed_ -= chosen.payloadBytes;
        if (chosen.onDisk) diskBytesUsed_ -= chosen.payloadBytes;
        chosenDiskPath = chosen.onDisk ? chosen.diskPath : std::filesystem::path{};
        entries_.erase(it);
        ++stats_.restoreHits;
    }
    if (chosen.ramBytes) {
        if (!chosenDiskPath.empty()) {
            std::error_code ec;
            std::filesystem::remove(chosenDiskPath, ec);
        }
        SmartCacheMatch match;
        match.id = chosen.id;
        match.fingerprint = std::move(chosen.fingerprint);
        match.tokens = std::move(chosen.tokens);
        match.imageSpans = std::move(chosen.imageSpans);
        match.bytes = std::move(chosen.ramBytes);
        match.payloadBytes = chosen.payloadBytes;
        match.fromDisk = false;
        return match;
    }
    if (chosenDiskPath.empty()) {
        std::lock_guard<std::mutex> lock(mutex_);
        ++stats_.restoreFailures;
        return std::nullopt;
    }
    auto loaded = LoadDiskEntry(chosen.id, chosenDiskPath);
    if (!loaded) {
        std::lock_guard<std::mutex> lock(mutex_);
        ++stats_.restoreFailures;
        return std::nullopt;
    }
    loaded->fingerprint = chosen.fingerprint;
    return loaded;
}

bool SessionCache::Erase(uint64_t id) {
    std::vector<std::filesystem::path> filesToDelete;
    bool erased = false;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = entries_.find(id);
        if (it != entries_.end()) {
            EraseEntryLocked(it, filesToDelete);
            erased = true;
        }
    }
    DeleteFiles(filesToDelete);
    return erased;
}

void SessionCache::NoteSpillFailure() {
    std::lock_guard<std::mutex> lock(mutex_);
    ++stats_.spillsFailed;
}

void SessionCache::NoteRestoreFailure() {
    std::lock_guard<std::mutex> lock(mutex_);
    ++stats_.restoreFailures;
}

SmartCacheStats SessionCache::Stats() const {
    SmartCacheStats out;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        out = stats_;
        for (const auto& [id, entry] : entries_) {
            (void)id;
            if (entry.ramBytes) ++out.ramEntries;
            if (entry.onDisk) ++out.diskEntries;
        }
        out.ramBytes = ramBytesUsed_;
        out.diskBytes = diskBytesUsed_;
        out.diskPendingBytes = diskPendingBytes_;
    }
    return out;
}

void SessionCache::FlushDisk() {
    if (!diskThreadStarted_) return;
    std::unique_lock<std::mutex> lock(diskMutex_);
    diskCv_.wait(lock, [&] { return diskQueue_.empty() && diskInFlight_ == 0; });
}

void SessionCache::Clear() {
    std::vector<std::filesystem::path> filesToDelete;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        for (auto& [id, entry] : entries_) {
            (void)id;
            if (entry.onDisk && !entry.diskPath.empty()) filesToDelete.push_back(entry.diskPath);
        }
        entries_.clear();
        ramBytesUsed_ = 0;
        diskBytesUsed_ = 0;
        // Pending disk writes keep their reserved bytes until their job finishes;
        // they will be discarded because the entry no longer exists.
    }
    DeleteFiles(filesToDelete);
}

} // namespace aila::server
