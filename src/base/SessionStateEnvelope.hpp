#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

// Pure host-only unified session state envelope & integrity primitives.
// Zero internal module dependencies, zero SYCL/oneDNN headers.
namespace aila::state {

inline constexpr char kEnvelopeMagic[8] = {'A', 'I', 'L', 'A', 'S', 'S', '0', '1'};
inline constexpr uint32_t kEnvelopeFormatVersion = 1;
inline constexpr size_t kEnvelopeSectionAlign = 64;
inline constexpr uint32_t kMaxEnvelopeSections = 64;
inline constexpr uint32_t kMaxEnvelopeCheckpoints = 256;

enum class StateTruncationMode : uint8_t {
    ExactOnly = 0,
    Arbitrary = 1,
    Checkpoints = 2,
};

inline constexpr std::string_view ToString(StateTruncationMode mode) noexcept {
    switch (mode) {
        case StateTruncationMode::ExactOnly:   return "exact";
        case StateTruncationMode::Arbitrary:   return "arbitrary";
        case StateTruncationMode::Checkpoints: return "checkpoints";
    }
    return "exact";
}

inline bool ParseTruncationMode(std::string_view text, StateTruncationMode& out) noexcept {
    if (text == "exact") {
        out = StateTruncationMode::ExactOnly;
        return true;
    }
    if (text == "arbitrary") {
        out = StateTruncationMode::Arbitrary;
        return true;
    }
    if (text == "checkpoints") {
        out = StateTruncationMode::Checkpoints;
        return true;
    }
    return false;
}

enum class StateKvDtype : uint8_t {
    Unknown = 0,
    Bf16 = 1,
    Fp8E4M3 = 2,
    Int8Sym = 3,
};

enum class StateSectionKind : uint16_t {
    MainLayerState = 1,
    RecurrentCheckpoints = 2,
    SpeculativeDraft = 3,
    VisionMropeMeta = 4,
};

namespace EnvelopeFlags {
inline constexpr uint16_t kNone = 0;
inline constexpr uint16_t kHasDraft = 1u << 0;
inline constexpr uint16_t kHasVisionMrope = 1u << 1;
inline constexpr uint16_t kPipelineLogicalLayers = 1u << 2;
} // namespace EnvelopeFlags

inline constexpr size_t AlignUp64(size_t value) noexcept {
    return (value + (kEnvelopeSectionAlign - 1u)) & ~(kEnvelopeSectionAlign - 1u);
}

inline size_t CheckedAddSize(size_t a, size_t b) {
    if (b > (std::numeric_limits<size_t>::max)() - a) {
        throw std::overflow_error("SessionStateEnvelope size overflow");
    }
    return a + b;
}

// ============================================================================
// Self-contained SHA-256 (FIPS 180-4) for cryptographic model fingerprints
// ============================================================================
class Sha256 final {
public:
    Sha256() noexcept { Reset(); }

    void Reset() noexcept {
        state_ = {
            0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
            0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
        };
        bitLen_ = 0;
        bufLen_ = 0;
    }

    void Update(const void* data, size_t len) noexcept {
        if (!data || len == 0) return;
        const auto* bytes = static_cast<const uint8_t*>(data);
        size_t i = 0;
        if (bufLen_ > 0) {
            const size_t need = 64 - bufLen_;
            const size_t take = (std::min)(need, len);
            std::memcpy(buf_.data() + bufLen_, bytes, take);
            bufLen_ += take;
            i += take;
            if (bufLen_ == 64) {
                Transform(buf_.data());
                bitLen_ += 512;
                bufLen_ = 0;
            }
        }
        while (i + 64 <= len) {
            Transform(bytes + i);
            bitLen_ += 512;
            i += 64;
        }
        if (i < len) {
            bufLen_ = len - i;
            std::memcpy(buf_.data(), bytes + i, bufLen_);
        }
    }

    void Update(std::string_view sv) noexcept {
        Update(sv.data(), sv.size());
    }

    void UpdateU64(uint64_t v) noexcept {
        uint8_t le[8];
        for (int i = 0; i < 8; ++i) le[i] = static_cast<uint8_t>((v >> (i * 8)) & 0xFFu);
        Update(le, sizeof(le));
    }

    std::array<uint8_t, 32> FinalBytes() noexcept {
        const uint64_t totalBits = bitLen_ + static_cast<uint64_t>(bufLen_) * 8u;
        buf_[bufLen_++] = 0x80u;
        if (bufLen_ > 56) {
            std::memset(buf_.data() + bufLen_, 0, 64 - bufLen_);
            Transform(buf_.data());
            bufLen_ = 0;
        }
        std::memset(buf_.data() + bufLen_, 0, 56 - bufLen_);
        for (int i = 0; i < 8; ++i) {
            buf_[56 + i] = static_cast<uint8_t>((totalBits >> ((7 - i) * 8)) & 0xFFu);
        }
        Transform(buf_.data());
        std::array<uint8_t, 32> out{};
        for (size_t i = 0; i < 8; ++i) {
            out[i * 4 + 0] = static_cast<uint8_t>((state_[i] >> 24) & 0xFFu);
            out[i * 4 + 1] = static_cast<uint8_t>((state_[i] >> 16) & 0xFFu);
            out[i * 4 + 2] = static_cast<uint8_t>((state_[i] >> 8) & 0xFFu);
            out[i * 4 + 3] = static_cast<uint8_t>(state_[i] & 0xFFu);
        }
        Reset();
        return out;
    }

    static std::string ToHex(const std::array<uint8_t, 32>& digest) {
        static constexpr char kHex[] = "0123456789abcdef";
        std::string out(64, '0');
        for (size_t i = 0; i < 32; ++i) {
            out[i * 2 + 0] = kHex[(digest[i] >> 4) & 0x0Fu];
            out[i * 2 + 1] = kHex[digest[i] & 0x0Fu];
        }
        return out;
    }

    static bool ParseHex(std::string_view hex, std::array<uint8_t, 32>& out) noexcept {
        if (hex.size() != 64) return false;
        auto nibble = [](char c) noexcept -> int {
            if (c >= '0' && c <= '9') return c - '0';
            if (c >= 'a' && c <= 'f') return c - 'a' + 10;
            if (c >= 'A' && c <= 'F') return c - 'A' + 10;
            return -1;
        };
        for (size_t i = 0; i < 32; ++i) {
            const int hi = nibble(hex[i * 2]);
            const int lo = nibble(hex[i * 2 + 1]);
            if (hi < 0 || lo < 0) return false;
            out[i] = static_cast<uint8_t>((hi << 4) | lo);
        }
        return true;
    }

    std::string FinalHex() { return ToHex(FinalBytes()); }

    static std::array<uint8_t, 32> HashBytes(std::string_view data) noexcept {
        Sha256 h;
        h.Update(data);
        return h.FinalBytes();
    }

    static std::string HashHex(std::string_view data) {
        return ToHex(HashBytes(data));
    }

private:
    static constexpr uint32_t Rotr(uint32_t x, uint32_t n) noexcept {
        return (x >> n) | (x << (32u - n));
    }

    void Transform(const uint8_t block[64]) noexcept {
        static constexpr uint32_t k[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
            0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
            0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
            0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
            0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
            0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
            0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
            0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
            0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(block[i * 4 + 0]) << 24) |
                   (static_cast<uint32_t>(block[i * 4 + 1]) << 16) |
                   (static_cast<uint32_t>(block[i * 4 + 2]) << 8) |
                   static_cast<uint32_t>(block[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = Rotr(w[i - 15], 7) ^ Rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = Rotr(w[i - 2], 17) ^ Rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = state_[0], b = state_[1], c = state_[2], d = state_[3];
        uint32_t e = state_[4], f = state_[5], g = state_[6], h = state_[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = Rotr(e, 6) ^ Rotr(e, 11) ^ Rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = h + S1 + ch + k[i] + w[i];
            const uint32_t S0 = Rotr(a, 2) ^ Rotr(a, 13) ^ Rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;
            h = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        state_[0] += a; state_[1] += b; state_[2] += c; state_[3] += d;
        state_[4] += e; state_[5] += f; state_[6] += g; state_[7] += h;
    }

    std::array<uint32_t, 8> state_{};
    uint64_t bitLen_ = 0;
    std::array<uint8_t, 64> buf_{};
    size_t bufLen_ = 0;
};

// ============================================================================
// CRC32C (Castagnoli) for small headers & Fast 4-stripe 64-bit stream checksum
// ============================================================================
inline uint32_t Crc32cUpdate(uint32_t crc, const void* data, size_t len) noexcept {
    static const auto table = []() {
        std::array<uint32_t, 256> t{};
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int b = 0; b < 8; ++b) {
                c = (c & 1u) ? (0x82F63B78u ^ (c >> 1)) : (c >> 1);
            }
            t[i] = c;
        }
        return t;
    }();
    uint32_t c = ~crc;
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < len; ++i) {
        c = table[(c ^ p[i]) & 0xFFu] ^ (c >> 8);
    }
    return ~c;
}

inline uint32_t Crc32c(const void* data, size_t len) noexcept {
    return Crc32cUpdate(0u, data, len);
}

// High-throughput portable 64-bit streaming checksum (XXH64-inspired 4-lane stripe).
// Processes 32 bytes per iteration; multi-GB payloads hash at multi-GB/s in portable C++.
class FastChecksum64 final {
public:
    explicit FastChecksum64(uint64_t seed = 0x9E3779B185EBCA87ULL) noexcept { Reset(seed); }

    void Reset(uint64_t seed = 0x9E3779B185EBCA87ULL) noexcept {
        seed_ = seed;
        v1_ = seed + kPrime1 + kPrime2;
        v2_ = seed + kPrime2;
        v3_ = seed;
        v4_ = seed - kPrime1;
        totalLen_ = 0;
        bufLen_ = 0;
    }

    void Update(const void* data, size_t len) noexcept {
        if (!data || len == 0) return;
        const auto* p = static_cast<const uint8_t*>(data);
        totalLen_ += len;
        if (bufLen_ + len < 32) {
            std::memcpy(buf_.data() + bufLen_, p, len);
            bufLen_ += len;
            return;
        }
        const uint8_t* end = p + len;
        if (bufLen_ > 0) {
            const size_t fill = 32 - bufLen_;
            std::memcpy(buf_.data() + bufLen_, p, fill);
            ProcessStripe(buf_.data());
            p += fill;
            bufLen_ = 0;
        }
        while (p + 32 <= end) {
            ProcessStripe(p);
            p += 32;
        }
        if (p < end) {
            bufLen_ = static_cast<size_t>(end - p);
            std::memcpy(buf_.data(), p, bufLen_);
        }
    }

    uint64_t Digest() const noexcept {
        uint64_t h = 0;
        if (totalLen_ >= 32) {
            h = Rotl(v1_, 1) + Rotl(v2_, 7) + Rotl(v3_, 12) + Rotl(v4_, 18);
            h = MergeRound(h, v1_);
            h = MergeRound(h, v2_);
            h = MergeRound(h, v3_);
            h = MergeRound(h, v4_);
        } else {
            h = seed_ + kPrime5;
        }
        h += totalLen_;
        const uint8_t* p = buf_.data();
        const uint8_t* end = p + bufLen_;
        while (p + 8 <= end) {
            const uint64_t k1 = Round(0, ReadU64(p));
            h ^= k1;
            h = Rotl(h, 27) * kPrime1 + kPrime4;
            p += 8;
        }
        while (p + 4 <= end) {
            uint32_t v32 = 0;
            std::memcpy(&v32, p, 4);
            h ^= static_cast<uint64_t>(v32) * kPrime1;
            h = Rotl(h, 23) * kPrime2 + kPrime3;
            p += 4;
        }
        while (p < end) {
            h ^= static_cast<uint64_t>(*p++) * kPrime5;
            h = Rotl(h, 11) * kPrime1;
        }
        h ^= h >> 33;
        h *= kPrime2;
        h ^= h >> 29;
        h *= kPrime3;
        h ^= h >> 32;
        return h == 0 ? 1ULL : h;
    }

    static uint64_t Hash(const void* data, size_t len, uint64_t seed = 0x9E3779B185EBCA87ULL) noexcept {
        FastChecksum64 h(seed);
        h.Update(data, len);
        return h.Digest();
    }

private:
    static constexpr uint64_t kPrime1 = 11400714785074694791ULL;
    static constexpr uint64_t kPrime2 = 14029467366897019727ULL;
    static constexpr uint64_t kPrime3 = 1609587929392839161ULL;
    static constexpr uint64_t kPrime4 = 9650029242287828579ULL;
    static constexpr uint64_t kPrime5 = 2870177450012600261ULL;

    static constexpr uint64_t Rotl(uint64_t x, int r) noexcept {
        return (x << r) | (x >> (64 - r));
    }

    static uint64_t ReadU64(const uint8_t* p) noexcept {
        uint64_t v = 0;
        std::memcpy(&v, p, sizeof(v));
        return v;
    }

    static uint64_t Round(uint64_t acc, uint64_t input) noexcept {
        acc += input * kPrime2;
        acc = Rotl(acc, 31);
        acc *= kPrime1;
        return acc;
    }

    static uint64_t MergeRound(uint64_t acc, uint64_t val) noexcept {
        val = Round(0, val);
        acc ^= val;
        acc = acc * kPrime1 + kPrime4;
        return acc;
    }

    void ProcessStripe(const uint8_t* p) noexcept {
        v1_ = Round(v1_, ReadU64(p + 0));
        v2_ = Round(v2_, ReadU64(p + 8));
        v3_ = Round(v3_, ReadU64(p + 16));
        v4_ = Round(v4_, ReadU64(p + 24));
    }

    uint64_t seed_ = 0;
    uint64_t v1_ = 0, v2_ = 0, v3_ = 0, v4_ = 0;
    uint64_t totalLen_ = 0;
    std::array<uint8_t, 32> buf_{};
    size_t bufLen_ = 0;
};

// ============================================================================
// Unified Binary Envelope Structures (AILASS01)
// ============================================================================
struct alignas(64) StateEnvelopeHeader {
    char magic[8];                // "AILASS01"
    uint32_t formatVersion;       // = 1
    uint32_t headerCrc32c;        // CRC32C over header (with headerCrc32c=0) + section table + checkpoint array
    uint32_t modelFamilyId;       // ModelFamily enum
    uint32_t familyCodecVersion;  // Per-family version
    uint8_t truncationMode;       // StateTruncationMode
    uint8_t kvDtype;              // StateKvDtype
    uint16_t flags;               // EnvelopeFlags
    uint32_t contextLength;       // Restorable context length in tokens
    uint32_t numLayers;           // Logical model layer count
    uint32_t sectionCount;        // Number of StateSectionDesc entries
    uint32_t checkpointCount;     // Number of uint32_t checkpoint lengths following section table
    uint32_t reserved0;
    uint64_t totalEnvelopeBytes;  // Total serialized size (bytes)
    uint64_t sectionTableOffset;  // Byte offset of section table (64B aligned)
    uint64_t payloadOffset;       // Byte offset of first section payload (64B aligned)
    uint64_t payloadChecksum;     // FastChecksum64 over [payloadOffset, totalEnvelopeBytes)
    uint8_t baseFingerprint[32];  // SHA-256 of model/weights/tokenizer/quant/kv/LoRA
    uint8_t reservedTail[8];
};
static_assert(sizeof(StateEnvelopeHeader) == 128, "StateEnvelopeHeader must be 128 bytes");

struct StateSectionDesc {
    uint16_t kind;                // StateSectionKind
    uint16_t flags;               // Section-specific flags (e.g., draft flags)
    uint32_t subId;               // Optional sub-id / codec tag
    uint64_t offset;              // Absolute byte offset in envelope (64B aligned)
    uint64_t rawBytes;            // Uncompressed payload size
    uint64_t storedBytes;         // Stored payload size in envelope
    uint64_t sectionChecksum;     // FastChecksum64 of section bytes
    uint64_t reserved;
};
static_assert(sizeof(StateSectionDesc) == 48, "StateSectionDesc must be 48 bytes");

struct StateEnvelopeSummary {
    StateEnvelopeHeader header{};
    std::vector<StateSectionDesc> sections;
    std::vector<uint32_t> checkpointLengths;

    StateTruncationMode TruncationMode() const noexcept {
        return static_cast<StateTruncationMode>(header.truncationMode);
    }

    std::string FingerprintHex() const {
        std::array<uint8_t, 32> fp{};
        std::memcpy(fp.data(), header.baseFingerprint, 32);
        return Sha256::ToHex(fp);
    }

    const StateSectionDesc* FindSection(StateSectionKind kind, uint32_t subId = 0) const noexcept {
        for (const auto& sec : sections) {
            if (sec.kind == static_cast<uint16_t>(kind) && sec.subId == subId) {
                return &sec;
            }
        }
        return nullptr;
    }
};

inline bool IsValidTransferFilePath(std::string_view path) noexcept {
    if (path.empty() || path.size() > 4096) return false;
    if (path.find('\0') != std::string_view::npos) return false;
    try {
        const auto p = std::filesystem::u8path(std::string(path));
#ifdef _WIN32
        const bool looksWinAbs = path.size() >= 3 &&
            ((path[0] >= 'A' && path[0] <= 'Z') || (path[0] >= 'a' && path[0] <= 'z')) &&
            path[1] == ':' && (path[2] == '/' || path[2] == '\\');
        if (!p.is_absolute() && !looksWinAbs) return false;
#else
        if (!p.is_absolute()) return false;
#endif
        for (const auto& part : p) {
            if (part == "..") return false;
        }
        const auto fn = p.filename().u8string();
        if (fn.empty() || fn == "." || fn == "..") return false;
        return true;
    } catch (...) {
        return false;
    }
}

inline bool IsAllowedStateFileExtension(std::string_view path) noexcept {
    try {
        const auto ext = std::filesystem::u8path(std::string(path)).extension().u8string();
        return ext == ".state" || ext == ".tmp";
    } catch (...) {
        return false;
    }
}

inline bool IsPathWithinDirectory(const std::filesystem::path& filePath,
                                  const std::filesystem::path& allowedDir) noexcept {
    if (allowedDir.empty()) return true;
    try {
        std::error_code ec1, ec2;
        const auto canonDir = std::filesystem::weakly_canonical(allowedDir, ec1);
        const auto canonFile = std::filesystem::weakly_canonical(filePath, ec2);
        if (ec1 || ec2 || canonDir.empty() || canonFile.empty()) return false;
        auto dit = canonDir.begin();
        auto fit = canonFile.begin();
        for (; dit != canonDir.end(); ++dit) {
            if (dit->empty()) continue;
            if (fit == canonFile.end()) return false;
#ifdef _WIN32
            auto a = dit->u8string();
            auto b = fit->u8string();
            for (char& ch : a) if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
            for (char& ch : b) if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
            if (a != b) return false;
#else
            if (*dit != *fit) return false;
#endif
            ++fit;
        }
        return fit != canonFile.end();
    } catch (...) {
        return false;
    }
}

inline uint32_t ComputeEnvelopeMetadataCrc(
    const StateEnvelopeHeader& header,
    const std::vector<StateSectionDesc>& sections,
    const std::vector<uint32_t>& checkpoints) noexcept {
    StateEnvelopeHeader copy = header;
    copy.headerCrc32c = 0;
    uint32_t crc = Crc32cUpdate(0u, &copy, sizeof(copy));
    if (!sections.empty()) {
        crc = Crc32cUpdate(crc, sections.data(), sections.size() * sizeof(StateSectionDesc));
    }
    if (!checkpoints.empty()) {
        crc = Crc32cUpdate(crc, checkpoints.data(), checkpoints.size() * sizeof(uint32_t));
    }
    return crc;
}

// ============================================================================
// Sink & Source abstractions (Memory SHM buffer OR Streaming Disk File)
// ============================================================================
class IStateSink {
public:
    virtual ~IStateSink() = default;
    virtual void Write(const void* data, size_t bytes) = 0;
    virtual void WriteAt(size_t offset, const void* data, size_t bytes) = 0;
    virtual void WriteZeroes(size_t bytes) = 0;
    virtual size_t Tell() const noexcept = 0;
    virtual void Flush() {}
};

class MemoryStateSink final : public IStateSink {
public:
    MemoryStateSink(void* dst, size_t capacity) noexcept
        : dst_(static_cast<uint8_t*>(dst)), capacity_(capacity) {}

    void Write(const void* data, size_t bytes) override {
        if (bytes == 0) return;
        if (!dst_ || bytes > capacity_ - pos_) {
            throw std::runtime_error("MemoryStateSink overflow");
        }
        std::memcpy(dst_ + pos_, data, bytes);
        pos_ += bytes;
    }

    void WriteAt(size_t offset, const void* data, size_t bytes) override {
        if (bytes == 0) return;
        if (!dst_ || offset > capacity_ || bytes > capacity_ - offset) {
            throw std::runtime_error("MemoryStateSink::WriteAt out of bounds");
        }
        std::memcpy(dst_ + offset, data, bytes);
    }

    void WriteZeroes(size_t bytes) override {
        if (bytes == 0) return;
        if (!dst_ || bytes > capacity_ - pos_) {
            throw std::runtime_error("MemoryStateSink::WriteZeroes overflow");
        }
        std::memset(dst_ + pos_, 0, bytes);
        pos_ += bytes;
    }

    size_t Tell() const noexcept override { return pos_; }
    uint8_t* Data() noexcept { return dst_; }
    size_t Capacity() const noexcept { return capacity_; }

private:
    uint8_t* dst_ = nullptr;
    size_t capacity_ = 0;
    size_t pos_ = 0;
};

class FileStateSink final : public IStateSink {
public:
    explicit FileStateSink(const std::filesystem::path& path)
        : path_(path) {
        std::error_code ec;
        if (path_.has_parent_path()) {
            std::filesystem::create_directories(path_.parent_path(), ec);
        }
        out_.open(path_, std::ios::binary | std::ios::in | std::ios::out | std::ios::trunc);
        if (!out_.is_open()) {
            // Create file first if in|out|trunc fails on some libstdc++/MSVC combos.
            std::ofstream creator(path_, std::ios::binary | std::ios::trunc);
            creator.close();
            out_.open(path_, std::ios::binary | std::ios::in | std::ios::out | std::ios::trunc);
        }
        if (!out_.is_open()) {
            throw std::runtime_error("FileStateSink failed to open path: " + path_.u8string());
        }
    }

    void Write(const void* data, size_t bytes) override {
        if (bytes == 0) return;
        out_.write(static_cast<const char*>(data), static_cast<std::streamsize>(bytes));
        if (!out_.good()) {
            throw std::runtime_error("FileStateSink write failed");
        }
        pos_ += bytes;
    }

    void WriteAt(size_t offset, const void* data, size_t bytes) override {
        if (bytes == 0) return;
        out_.seekp(static_cast<std::streamoff>(offset), std::ios::beg);
        out_.write(static_cast<const char*>(data), static_cast<std::streamsize>(bytes));
        if (!out_.good()) {
            throw std::runtime_error("FileStateSink::WriteAt failed");
        }
        out_.seekp(static_cast<std::streamoff>(pos_), std::ios::beg);
        if (!out_.good()) {
            throw std::runtime_error("FileStateSink restore seek failed");
        }
    }

    void WriteZeroes(size_t bytes) override {
        if (bytes == 0) return;
        static constexpr std::array<uint8_t, 4096> kZeros{};
        size_t rem = bytes;
        while (rem > 0) {
            const size_t chunk = (std::min)(rem, kZeros.size());
            Write(kZeros.data(), chunk);
            rem -= chunk;
        }
    }

    size_t Tell() const noexcept override { return pos_; }

    void Flush() override {
        out_.flush();
        if (!out_.good()) {
            throw std::runtime_error("FileStateSink flush failed");
        }
    }

private:
    std::filesystem::path path_;
    std::fstream out_;
    size_t pos_ = 0;
};

class IStateSource {
public:
    virtual ~IStateSource() = default;
    virtual size_t Size() const noexcept = 0;
    virtual void ReadAt(size_t offset, void* dst, size_t bytes) const = 0;
    // Non-null when source is directly memory-mapped or resident in contiguous RAM.
    virtual const uint8_t* ContiguousData() const noexcept { return nullptr; }
};

class MemoryStateSource final : public IStateSource {
public:
    MemoryStateSource(const void* src, size_t size) noexcept
        : src_(static_cast<const uint8_t*>(src)), size_(size) {}

    size_t Size() const noexcept override { return size_; }

    void ReadAt(size_t offset, void* dst, size_t bytes) const override {
        if (bytes == 0) return;
        if (!src_ || offset > size_ || bytes > size_ - offset) {
            throw std::invalid_argument("MemoryStateSource::ReadAt out of bounds");
        }
        std::memcpy(dst, src_ + offset, bytes);
    }

    const uint8_t* ContiguousData() const noexcept override { return src_; }

private:
    const uint8_t* src_ = nullptr;
    size_t size_ = 0;
};

class FileStateSource final : public IStateSource {
public:
    explicit FileStateSource(const std::filesystem::path& path) {
        std::error_code ec;
        const auto sz = std::filesystem::file_size(path, ec);
        if (ec) {
            throw std::invalid_argument("FileStateSource cannot stat file: " + path.u8string());
        }
        size_ = static_cast<size_t>(sz);
        in_.open(path, std::ios::binary);
        if (!in_.is_open()) {
            throw std::invalid_argument("FileStateSource cannot open file: " + path.u8string());
        }
    }

    size_t Size() const noexcept override { return size_; }

    void ReadAt(size_t offset, void* dst, size_t bytes) const override {
        if (bytes == 0) return;
        if (offset > size_ || bytes > size_ - offset) {
            throw std::invalid_argument("FileStateSource::ReadAt out of bounds");
        }
        std::lock_guard<std::mutex> lock(ioMutex_);
        in_.clear();
        in_.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
        in_.read(static_cast<char*>(dst), static_cast<std::streamsize>(bytes));
        if (static_cast<size_t>(in_.gcount()) != bytes || !in_.good()) {
            throw std::invalid_argument("FileStateSource short read");
        }
    }

private:
    mutable std::mutex ioMutex_;
    mutable std::ifstream in_;
    size_t size_ = 0;
};

// ============================================================================
// StateEnvelopeBuilder & StateEnvelopeReader
// ============================================================================
inline size_t ComputeEnvelopeMetadataBytes(uint32_t maxSections, uint32_t checkpointCount) noexcept {
    const size_t raw = sizeof(StateEnvelopeHeader) +
                       static_cast<size_t>(maxSections) * sizeof(StateSectionDesc) +
                       static_cast<size_t>(checkpointCount) * sizeof(uint32_t);
    return AlignUp64(raw);
}

class StateEnvelopeBuilder final {
public:
    struct InitParams {
        uint32_t modelFamilyId = 0;
        uint32_t familyCodecVersion = 1;
        StateTruncationMode truncationMode = StateTruncationMode::ExactOnly;
        StateKvDtype kvDtype = StateKvDtype::Unknown;
        uint16_t flags = EnvelopeFlags::kNone;
        uint32_t contextLength = 0;
        uint32_t numLayers = 0;
        uint32_t reservedSectionSlots = 8;
        std::array<uint8_t, 32> baseFingerprint{};
        std::vector<uint32_t> checkpointLengths;
    };

    StateEnvelopeBuilder(IStateSink& sink, const InitParams& params)
        : sink_(sink),
          maxSections_((std::max<uint32_t>)(1u, (std::min<uint32_t>)(params.reservedSectionSlots, kMaxEnvelopeSections))),
          checkpoints_(params.checkpointLengths) {
        std::sort(checkpoints_.begin(), checkpoints_.end());
        checkpoints_.erase(std::unique(checkpoints_.begin(), checkpoints_.end()), checkpoints_.end());
        if (checkpoints_.size() > kMaxEnvelopeCheckpoints) {
            checkpoints_.erase(checkpoints_.begin(),
                               checkpoints_.begin() + static_cast<std::ptrdiff_t>(checkpoints_.size() - kMaxEnvelopeCheckpoints));
        }

        std::memset(&header_, 0, sizeof(header_));
        std::memcpy(header_.magic, kEnvelopeMagic, sizeof(kEnvelopeMagic));
        header_.formatVersion = kEnvelopeFormatVersion;
        header_.modelFamilyId = params.modelFamilyId;
        header_.familyCodecVersion = params.familyCodecVersion;
        header_.truncationMode = static_cast<uint8_t>(params.truncationMode);
        header_.kvDtype = static_cast<uint8_t>(params.kvDtype);
        header_.flags = params.flags;
        header_.contextLength = params.contextLength;
        header_.numLayers = params.numLayers;
        header_.checkpointCount = static_cast<uint32_t>(checkpoints_.size());
        header_.sectionTableOffset = sizeof(StateEnvelopeHeader);
        std::memcpy(header_.baseFingerprint, params.baseFingerprint.data(), 32);

        payloadStart_ = ComputeEnvelopeMetadataBytes(maxSections_, header_.checkpointCount);
        header_.payloadOffset = payloadStart_;
        // Reserve metadata header space; patched cleanly in Finalize().
        sink_.WriteZeroes(payloadStart_);
    }

    void AddFlags(uint16_t extra) noexcept { header_.flags |= extra; }

    void BeginSection(StateSectionKind kind, uint32_t subId = 0, uint16_t flags = 0) {
        if (inSection_) throw std::runtime_error("StateEnvelopeBuilder: nested section");
        if (sections_.size() >= maxSections_) {
            throw std::runtime_error("StateEnvelopeBuilder: exceeded reserved section slots");
        }
        const size_t cur = sink_.Tell();
        const size_t aligned = AlignUp64(cur);
        if (aligned > cur) {
            WritePadding(aligned - cur);
        }
        currentDesc_ = {};
        currentDesc_.kind = static_cast<uint16_t>(kind);
        currentDesc_.flags = flags;
        currentDesc_.subId = subId;
        currentDesc_.offset = sink_.Tell();
        sectionHasher_.Reset();
        inSection_ = true;
    }

    void WriteSectionBytes(const void* data, size_t bytes) {
        if (!inSection_) throw std::runtime_error("StateEnvelopeBuilder: write outside section");
        if (bytes == 0) return;
        sink_.Write(data, bytes);
        sectionHasher_.Update(data, bytes);
        payloadHasher_.Update(data, bytes);
        currentDesc_.rawBytes += bytes;
        currentDesc_.storedBytes += bytes;
    }

    template <typename T>
    void WriteSectionPod(const T& pod) {
        static_assert(std::is_trivially_copyable_v<T>);
        WriteSectionBytes(&pod, sizeof(T));
    }

    void EndSection() {
        if (!inSection_) throw std::runtime_error("StateEnvelopeBuilder: EndSection without BeginSection");
        currentDesc_.sectionChecksum = sectionHasher_.Digest();
        sections_.push_back(currentDesc_);
        inSection_ = false;
    }

    // Convenience helper to emit a single contiguous section in one call.
    void WriteSection(StateSectionKind kind, const void* data, size_t bytes,
                      uint32_t subId = 0, uint16_t flags = 0) {
        BeginSection(kind, subId, flags);
        WriteSectionBytes(data, bytes);
        EndSection();
    }

    size_t Finalize() {
        if (inSection_) throw std::runtime_error("StateEnvelopeBuilder: unclosed section");
        if (finalized_) return totalBytes_;
        totalBytes_ = sink_.Tell();
        header_.sectionCount = static_cast<uint32_t>(sections_.size());
        header_.totalEnvelopeBytes = totalBytes_;
        header_.payloadChecksum = payloadHasher_.Digest();
        header_.headerCrc32c = ComputeEnvelopeMetadataCrc(header_, sections_, checkpoints_);

        sink_.WriteAt(0, &header_, sizeof(header_));
        size_t metaOff = sizeof(StateEnvelopeHeader);
        if (!sections_.empty()) {
            const size_t secBytes = sections_.size() * sizeof(StateSectionDesc);
            sink_.WriteAt(metaOff, sections_.data(), secBytes);
            metaOff += secBytes;
        }
        if (!checkpoints_.empty()) {
            const size_t ckBytes = checkpoints_.size() * sizeof(uint32_t);
            sink_.WriteAt(metaOff, checkpoints_.data(), ckBytes);
        }
        sink_.Flush();
        finalized_ = true;
        return totalBytes_;
    }

    const StateEnvelopeHeader& Header() const noexcept { return header_; }
    const std::vector<uint32_t>& Checkpoints() const noexcept { return checkpoints_; }

private:
    void WritePadding(size_t padBytes) {
        static constexpr std::array<uint8_t, 64> kPad{};
        size_t rem = padBytes;
        while (rem > 0) {
            const size_t chunk = (std::min)(rem, kPad.size());
            sink_.Write(kPad.data(), chunk);
            payloadHasher_.Update(kPad.data(), chunk);
            rem -= chunk;
        }
    }

    IStateSink& sink_;
    uint32_t maxSections_ = 0;
    size_t payloadStart_ = 0;
    StateEnvelopeHeader header_{};
    std::vector<StateSectionDesc> sections_;
    std::vector<uint32_t> checkpoints_;
    FastChecksum64 payloadHasher_;
    FastChecksum64 sectionHasher_;
    StateSectionDesc currentDesc_{};
    bool inSection_ = false;
    bool finalized_ = false;
    size_t totalBytes_ = 0;
};

class StateEnvelopeReader final {
public:
    explicit StateEnvelopeReader(const IStateSource& source, bool verifyPayloadChecksum = true)
        : source_(source) {
        const size_t totalSize = source_.Size();
        if (totalSize < sizeof(StateEnvelopeHeader)) {
            throw std::invalid_argument("StateEnvelopeReader: buffer smaller than header");
        }
        source_.ReadAt(0, &summary_.header, sizeof(StateEnvelopeHeader));
        if (std::memcmp(summary_.header.magic, kEnvelopeMagic, sizeof(kEnvelopeMagic)) != 0) {
            throw std::invalid_argument("StateEnvelopeReader: magic mismatch");
        }
        if (summary_.header.formatVersion != kEnvelopeFormatVersion) {
            throw std::invalid_argument("StateEnvelopeReader: unsupported format version");
        }
        if (summary_.header.truncationMode > static_cast<uint8_t>(StateTruncationMode::Checkpoints)) {
            throw std::invalid_argument("StateEnvelopeReader: invalid truncation mode");
        }
        if (summary_.header.totalEnvelopeBytes != totalSize ||
            summary_.header.sectionCount > kMaxEnvelopeSections ||
            summary_.header.checkpointCount > kMaxEnvelopeCheckpoints ||
            summary_.header.sectionTableOffset != sizeof(StateEnvelopeHeader)) {
            throw std::invalid_argument("StateEnvelopeReader: invalid envelope geometry");
        }
        const size_t secBytes = static_cast<size_t>(summary_.header.sectionCount) * sizeof(StateSectionDesc);
        const size_t ckBytes = static_cast<size_t>(summary_.header.checkpointCount) * sizeof(uint32_t);
        const size_t metaEnd = CheckedAddSize(sizeof(StateEnvelopeHeader), CheckedAddSize(secBytes, ckBytes));
        if (metaEnd > summary_.header.payloadOffset || summary_.header.payloadOffset > totalSize) {
            throw std::invalid_argument("StateEnvelopeReader: metadata overlaps payload");
        }
        summary_.sections.resize(summary_.header.sectionCount);
        if (secBytes > 0) {
            source_.ReadAt(sizeof(StateEnvelopeHeader), summary_.sections.data(), secBytes);
        }
        summary_.checkpointLengths.resize(summary_.header.checkpointCount);
        if (ckBytes > 0) {
            source_.ReadAt(sizeof(StateEnvelopeHeader) + secBytes,
                           summary_.checkpointLengths.data(), ckBytes);
        }
        for (size_t i = 0; i < summary_.checkpointLengths.size(); ++i) {
            if (summary_.checkpointLengths[i] > summary_.header.contextLength ||
                (i > 0 && summary_.checkpointLengths[i] <= summary_.checkpointLengths[i - 1])) {
                throw std::invalid_argument("StateEnvelopeReader: invalid checkpoint ordering");
            }
        }
        const uint32_t expectedCrc = ComputeEnvelopeMetadataCrc(
            summary_.header, summary_.sections, summary_.checkpointLengths);
        if (expectedCrc != summary_.header.headerCrc32c) {
            throw std::invalid_argument("StateEnvelopeReader: header CRC32C mismatch");
        }
        for (const auto& sec : summary_.sections) {
            if (sec.offset < summary_.header.payloadOffset ||
                sec.offset > totalSize ||
                sec.storedBytes > totalSize - sec.offset) {
                throw std::invalid_argument("StateEnvelopeReader: section out of bounds");
            }
        }
        if (verifyPayloadChecksum) {
            VerifyFullPayloadChecksum();
        }
    }

    static bool IsEnvelopeBuffer(const void* data, size_t size) noexcept {
        return data != nullptr && size >= sizeof(kEnvelopeMagic) &&
               std::memcmp(data, kEnvelopeMagic, sizeof(kEnvelopeMagic)) == 0;
    }

    const StateEnvelopeSummary& Summary() const noexcept { return summary_; }
    const StateEnvelopeHeader& Header() const noexcept { return summary_.header; }
    const StateSectionDesc* FindSection(StateSectionKind kind, uint32_t subId = 0) const noexcept {
        return summary_.FindSection(kind, subId);
    }

    // Reads a section into a contiguous vector and verifies its section checksum.
    std::vector<uint8_t> ReadSectionCopy(const StateSectionDesc& sec,
                                         size_t maxBytes = (1024ull << 20)) const {
        if (sec.storedBytes > maxBytes) {
            throw std::invalid_argument("StateEnvelopeReader: section exceeds ReadSectionCopy limit");
        }
        std::vector<uint8_t> buf(static_cast<size_t>(sec.storedBytes));
        if (!buf.empty()) {
            source_.ReadAt(static_cast<size_t>(sec.offset), buf.data(), buf.size());
        }
        if (FastChecksum64::Hash(buf.data(), buf.size()) != sec.sectionChecksum) {
            throw std::invalid_argument("StateEnvelopeReader: section checksum mismatch");
        }
        return buf;
    }

    // Zero-copy pointer if contiguous in memory; otherwise nullptr (caller uses ReadAt / ReadSectionCopy).
    const uint8_t* ContiguousSectionData(const StateSectionDesc& sec) const noexcept {
        const uint8_t* base = source_.ContiguousData();
        return base ? (base + sec.offset) : nullptr;
    }

    void ReadSectionSlice(const StateSectionDesc& sec, size_t relOffset, void* dst, size_t bytes) const {
        if (relOffset > sec.storedBytes || bytes > sec.storedBytes - relOffset) {
            throw std::invalid_argument("StateEnvelopeReader::ReadSectionSlice out of bounds");
        }
        source_.ReadAt(static_cast<size_t>(sec.offset) + relOffset, dst, bytes);
    }

private:
    void VerifyFullPayloadChecksum() const {
        const size_t start = static_cast<size_t>(summary_.header.payloadOffset);
        const size_t total = static_cast<size_t>(summary_.header.totalEnvelopeBytes);
        const size_t payloadLen = total - start;
        if (const uint8_t* base = source_.ContiguousData()) {
            const uint64_t got = FastChecksum64::Hash(base + start, payloadLen);
            if (got != summary_.header.payloadChecksum) {
                throw std::invalid_argument("StateEnvelopeReader: payload checksum mismatch");
            }
            return;
        }
        FastChecksum64 hasher;
        std::vector<uint8_t> chunk((std::min<size_t>)(payloadLen, 1u << 20));
        size_t pos = start;
        while (pos < total) {
            const size_t n = (std::min)(chunk.size(), total - pos);
            source_.ReadAt(pos, chunk.data(), n);
            hasher.Update(chunk.data(), n);
            pos += n;
        }
        if (hasher.Digest() != summary_.header.payloadChecksum) {
            throw std::invalid_argument("StateEnvelopeReader: payload checksum mismatch");
        }
    }

    const IStateSource& source_;
    StateEnvelopeSummary summary_;
};

// Lightweight header-only inspection of a disk envelope file (reads only metadata, not GB payload).
inline std::optional<StateEnvelopeSummary> InspectEnvelopeFile(const std::filesystem::path& path) noexcept {
    try {
        FileStateSource source(path);
        StateEnvelopeReader reader(source, /*verifyPayloadChecksum=*/false);
        return reader.Summary();
    } catch (...) {
        return std::nullopt;
    }
}

} // namespace aila::state
