#pragma once
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <json/json.h>
#include "runtime/InferenceClient.hpp"
#include "server/PinnedSystemPrefix.hpp"
#ifndef _WIN32
#include <sys/statvfs.h>
#endif

namespace aila::server::detail {
inline bool RecoverableSystemPrefixError(const runtime::InferenceClientError& e) noexcept {
    if (e.Code() != runtime::ClientErrorCode::RemoteError || !e.RemoteCode()) return false;
    using E = ipc::v2::ErrorCode;
    return *e.RemoteCode() == E::ResourceLimit || *e.RemoteCode() == E::RequestFailed ||
        *e.RemoteCode() == E::InvalidArgument || *e.RemoteCode() == E::UnsupportedCapability ||
        *e.RemoteCode() == E::UnsupportedModel;
}
constexpr size_t kSystemPrefixMinTokens = 8192;
constexpr size_t kSystemPrefixMaxTokens = 32768;
constexpr uint64_t kSystemPrefixMaxBytes = 1ull << 30;
inline bool SystemPrefixEligible(size_t tokens) noexcept {
    return tokens >= kSystemPrefixMinTokens && tokens <= kSystemPrefixMaxTokens;
}
inline bool PublishSystemPrefix(std::shared_ptr<const PinnedSystemPrefix>& slot,
                                std::shared_ptr<const PinnedSystemPrefix> candidate) {
    if (!candidate || !SystemPrefixEligible(candidate->tokens.size())) return false;
    slot = std::move(candidate); // Atomic under caller's prefix mutex; old release is RAII.
    return true;
}
// Conservative upper bound for the audited 40-layer/32-value-head Qwen4:
// full indexer rows (even when tail-only), BF16 KV, ceil compressed blocks,
// PLE with <=10240 channels, plus full-prefix (not merely ring) DFlash2 KV.
inline uint64_t SystemPrefixUpperBytes(size_t n, bool draft) noexcept {
    return 96 + 16 + 9ull * 10240 * 4 +
        30ull * (24 + 32ull * 128 * 128 * 4 + 3ull * 8192 * 4) +
        10ull * (24 + (n / 4 + 1) * 256 + n * 256 + 4ull * n * 256 * 2) +
        (draft ? 48 + 5ull * 2 * n * 2 * 128 * 2 : 0);
}
inline bool SystemPrefixResourcesAllow(uint64_t bytes, uint64_t availableRam,
                                       uint64_t availableShm, bool explicitHostBudget) noexcept {
    return !explicitHostBudget && bytes > 0 && bytes <= kSystemPrefixMaxBytes &&
        availableRam >= 3 * bytes + (1ull << 30) &&
        availableShm >= bytes + (256ull << 20);
}
struct SystemPrefixResources { uint64_t ram = 0, shm = 0; };
inline SystemPrefixResources ReadSystemPrefixResources() {
    SystemPrefixResources result;
#ifndef _WIN32
    struct statvfs v{};
    if (::statvfs("/dev/shm", &v) == 0)
        result.shm = static_cast<uint64_t>(v.f_bavail) * v.f_frsize;
    std::ifstream mem("/proc/meminfo");
    std::string line;
    while (std::getline(mem, line)) {
        if (line.rfind("MemAvailable:", 0) == 0) {
            try { result.ram = std::stoull(line.substr(13)) * 1024; }
            catch (...) { result.ram = 0; }
            break;
        }
    }
    // Respect visible cgroup-v2 hard limits as well as machine MemAvailable.
    // Missing/unreadable finite limit counters fail closed.
    const auto capAt = [&](const std::filesystem::path& dir) {
        std::ifstream maximum(dir / "memory.max");
        std::string limit;
        if (!(maximum >> limit) || limit == "max") return;
        std::ifstream current(dir / "memory.current");
        uint64_t used = 0;
        try {
            if (!(current >> used)) { result.ram = 0; return; }
            const auto max = std::stoull(limit);
            result.ram = std::min<uint64_t>(result.ram, used < max ? max - used : 0);
        } catch (...) { result.ram = 0; }
    };
    const std::filesystem::path cgRoot("/sys/fs/cgroup");
    capAt(cgRoot);
    std::ifstream groups("/proc/self/cgroup");
    bool sawV2 = false;
    while (std::getline(groups, line)) {
        if (line.rfind("0::/", 0) != 0) continue;
        sawV2 = true;
        const auto relative = std::filesystem::path(line.substr(4));
        bool safe = true;
        for (const auto& part : relative) if (part == "..") safe = false;
        if (!safe) { result.ram = 0; break; }
        auto dir = cgRoot / relative;
        std::error_code ec;
        if (!std::filesystem::is_directory(dir, ec)) break; // Namespace root already capped above.
        while (dir != cgRoot && dir != dir.parent_path()) { capAt(dir); dir = dir.parent_path(); }
        break;
    }
    if (!sawV2) result.ram = 0;
#endif
    return result; // Missing observations fail closed; never invent headroom.
}
inline bool ReadPrefixConfig(const std::filesystem::path& path, Json::Value& root) {
    std::error_code ec;
    const auto size = std::filesystem::file_size(path, ec);
    if (ec || size > 1048576) return false;
    std::ifstream input(path);
    Json::CharReaderBuilder builder;
    std::string error;
    return input && Json::parseFromStream(builder, input, &root, &error);
}
inline bool AuditedSystemPrefixGeometry(const std::filesystem::path& model,
                                         const std::filesystem::path& draft, bool mtpOff) {
    Json::Value config;
    if (!ReadPrefixConfig(model / "config.json", config)) return false;
    const auto& c = config.isMember("text_config") ? config["text_config"] : config;
    if (c.get("num_hidden_layers", 0).asInt() != 40 || c.get("hidden_size", 0).asInt() != 2048 ||
        c.get("num_key_value_heads", 0).asInt() != 2 || c.get("head_dim", 0).asInt() != 256 ||
        c.get("linear_num_key_heads", 0).asInt() != 16 ||
        c.get("linear_num_value_heads", 0).asInt() != 32 ||
        c.get("full_attention_interval", 0).asInt() != 4 ||
        c.get("hc_count", 0).asInt() != 4 || c.get("linear_key_head_dim", 0).asInt() != 128 ||
        c.get("indexer_compress_ratio", 0).asInt() != 4 || c.get("indexer_head_dim", 0).asInt() != 128 ||
        c.get("linear_value_head_dim", 0).asInt() != 128 ||
        c.get("linear_conv_kernel_dim", 0).asInt() != 4) return false;
    if (c.isMember("layer_types")) {
        if (!c["layer_types"].isArray() || c["layer_types"].size() != 40) return false;
        for (Json::ArrayIndex i = 0; i < 40; ++i)
            if (c["layer_types"][i].asString() != ((i + 1) % 4 ? "linear_attention" : "full_attention")) return false;
    }
    if (draft.empty()) return mtpOff; // Built-in MTP not audited by this policy.
    Json::Value d;
    return ReadPrefixConfig(draft / "config.json", d) &&
        d.get("num_hidden_layers", 0).asInt() == 5 &&
        d.get("num_key_value_heads", 0).asInt() == 2 && d.get("head_dim", 0).asInt() == 128 &&
        d.get("sliding_window", 0).asInt() == 2048 && d.get("use_sliding_window", false).asBool();
}
// Host mirror of existing, versioned transfer headers; never changes wire ABI.
struct SystemPrefixTargetHeader {
    char magic[8]; uint32_t version, flags;
    int32_t layers, length, int8kv, valueHeads, convChannels, kvHeads, headDim,
        indexerDim, pleLength, pleChannels;
    uint64_t bytes, reserved[4];
};
struct SystemPrefixDraftHeader {
    char magic[8]; uint32_t version;
    int32_t length, start, count, layers, heads, dim, window;
    uint64_t bytes;
};
static_assert(sizeof(SystemPrefixTargetHeader) == 96);
static_assert(sizeof(SystemPrefixDraftHeader) == 48);
inline bool ValidateSystemPrefixTransfer(const void* source, uint64_t bytes, size_t tokens,
                                          bool expectDraft) noexcept {
    if (!source || bytes < 96 || bytes > kSystemPrefixMaxBytes || !SystemPrefixEligible(tokens)) return false;
    SystemPrefixTargetHeader h{};
    std::memcpy(&h, source, sizeof(h));
    if (std::memcmp(h.magic, "AILAQ4E1", 8) || h.version != 1 || h.bytes != bytes ||
        h.length != static_cast<int32_t>(tokens) || h.layers != 40 ||
        h.valueHeads != 32 || h.convChannels != 8192 || h.kvHeads != 2 || h.headDim != 256 ||
        h.indexerDim != 128 || h.pleLength != 9 || h.pleChannels <= 0 || h.pleChannels > 10240) return false;
    if (!expectDraft) return h.flags == 0 && h.reserved[0] == 0;
    if (h.flags != 2 || h.reserved[0] < 48 || h.reserved[0] > bytes - 96) return false;
    SystemPrefixDraftHeader d{};
    const auto* tail = static_cast<const unsigned char*>(source) + bytes - h.reserved[0];
    std::memcpy(&d, tail, sizeof(d));
    if (std::memcmp(d.magic, "AILADF21", 8) || d.version != 1 || d.bytes != h.reserved[0] ||
        d.length != static_cast<int32_t>(tokens) || d.start < 0 || d.count <= 0 ||
        d.count > static_cast<int32_t>(tokens) || d.start != d.length - d.count ||
        d.layers != 5 || d.heads != 2 || d.dim != 128 || d.window != 2048 ||
        d.count < std::min<int32_t>(d.length, 2048)) return false;
    return d.bytes == 48 + 5ull * 2 * static_cast<uint64_t>(d.count) * 2 * 128 * 2;
}
} // namespace aila::server::detail
