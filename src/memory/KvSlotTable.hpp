#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace aila::memory {

inline constexpr uint32_t kInvalidBatchSlot = UINT32_MAX;
inline constexpr size_t kMaxBatchDecodeRows = 4;

enum class KvLayerKind : uint8_t {
    FullAttention = 0,   // Linear growth [0, pos], kv_cap == max_seq_len
    SlidingWindow = 1,   // Ring buffer write = pos % kv_cap, attend = [max(0, pos - W + 1), pos]
    RecurrentLinear = 2, // Fixed-size SSM/DeltaNet + circular Conv1D (ring_size = K - 1)
    SparseFull = 3,      // Full KV + sparse indexer/QSA/DSA switching at sparse_threshold
};

struct KvLayerSpec {
    KvLayerKind kind = KvLayerKind::FullAttention;
    int kv_cap = 0;         // Full/Sparse: max_seq_len; Sliding: min(max_seq_len, W + pad); Recurrent: 0
    int sliding_window = 0; // Valid when kind == SlidingWindow
    int conv_ring_size = 0; // Valid when kind == RecurrentLinear (e.g., K - 1 = 3)
};

struct KvAccessWindow {
    int logical_pos = 0;        // Write position (= pre-step current_len)
    int physical_write_pos = 0; // Full/Sparse: logical_pos; Sliding: logical_pos % kv_cap
    int attend_begin = 0;       // Full: 0; Sliding: max(0, logical_pos - W + 1)
    int attend_len = 0;         // logical_pos - attend_begin + 1
    bool use_sparse = false;    // SparseFull && sparse_threshold > 0 && logical_pos >= sparse_threshold
};

// Pure-CPU model-agnostic KV layer geometry & window calculator.
class KvSlotLayout {
public:
    KvSlotLayout() = default;
    explicit KvSlotLayout(std::vector<KvLayerSpec> layers, int sparse_threshold = 0)
        : layers_(std::move(layers)), sparse_threshold_(std::max(0, sparse_threshold)) {
        for (const auto& l : layers_) {
            if (l.kind == KvLayerKind::RecurrentLinear && l.conv_ring_size > max_conv_ring_size_) {
                max_conv_ring_size_ = l.conv_ring_size;
            }
        }
    }

    size_t NumLayers() const noexcept { return layers_.size(); }
    const KvLayerSpec& Layer(size_t layer_idx) const {
        if (layer_idx >= layers_.size()) {
            throw std::out_of_range("KvSlotLayout::Layer: index out of range");
        }
        return layers_[layer_idx];
    }
    int SparseThreshold() const noexcept { return sparse_threshold_; }
    int MaxConvRingSize() const noexcept { return max_conv_ring_size_; }

    bool IsSparseAt(int logical_pos) const noexcept {
        return sparse_threshold_ > 0 && logical_pos >= sparse_threshold_;
    }

    KvAccessWindow ComputeAccess(size_t layer_idx, int logical_pos) const {
        const auto& spec = Layer(layer_idx);
        if (logical_pos < 0) {
            throw std::invalid_argument("KvSlotLayout::ComputeAccess: negative logical_pos");
        }
        KvAccessWindow win{};
        win.logical_pos = logical_pos;
        switch (spec.kind) {
            case KvLayerKind::RecurrentLinear:
                win.physical_write_pos = 0;
                win.attend_begin = logical_pos;
                win.attend_len = 1;
                win.use_sparse = false;
                return win;
            case KvLayerKind::SlidingWindow: {
                if (spec.kv_cap <= 0 || spec.sliding_window <= 0) {
                    throw std::invalid_argument("KvSlotLayout::ComputeAccess: invalid sliding window spec");
                }
                win.physical_write_pos = logical_pos % spec.kv_cap;
                win.attend_begin = std::max(0, logical_pos - spec.sliding_window + 1);
                win.attend_len = logical_pos - win.attend_begin + 1;
                win.use_sparse = false;
                return win;
            }
            case KvLayerKind::SparseFull:
                win.physical_write_pos = logical_pos;
                win.attend_begin = 0;
                win.attend_len = logical_pos + 1;
                win.use_sparse = IsSparseAt(logical_pos);
                return win;
            case KvLayerKind::FullAttention:
            default:
                win.physical_write_pos = logical_pos;
                win.attend_begin = 0;
                win.attend_len = logical_pos + 1;
                win.use_sparse = false;
                return win;
        }
    }

    bool CanKeepSlidingWindowOnTruncate(size_t layer_idx, int current_len, int target_len) const noexcept {
        if (layer_idx >= layers_.size() || target_len < 0 || target_len > current_len) return false;
        const auto& spec = layers_[layer_idx];
        if (spec.kind != KvLayerKind::SlidingWindow) return true;
        if (target_len == 0 || spec.kv_cap <= 0 || spec.sliding_window <= 0) return target_len == 0;
        // All positions in [max(0, target_len - sliding_window), target_len) must not have been
        // overwritten by writes up to current_len (ring buffer overwrites pos p when current_len - p > kv_cap).
        const int needed_oldest = std::max(0, target_len - spec.sliding_window);
        const int oldest_surviving = std::max(0, current_len - spec.kv_cap);
        return needed_oldest >= oldest_surviving;
    }

    static size_t CheckedSlotOffsetBytes(uint32_t slot_id, size_t slot_stride_bytes) {
        if (slot_id == kInvalidBatchSlot) {
            throw std::invalid_argument("KvSlotLayout::CheckedSlotOffsetBytes: invalid slot_id");
        }
        if (slot_stride_bytes > 0 &&
            static_cast<size_t>(slot_id) > (std::numeric_limits<size_t>::max)() / slot_stride_bytes) {
            throw std::overflow_error("KvSlotLayout::CheckedSlotOffsetBytes: byte offset overflow");
        }
        return static_cast<size_t>(slot_id) * slot_stride_bytes;
    }

private:
    std::vector<KvLayerSpec> layers_;
    int sparse_threshold_ = 0;
    int max_conv_ring_size_ = 0;
};

// Type-erased device-address & geometry fingerprint for a session's KV/state buffers.
// Allows zero-SYCL plan/graph identity matching and suspend/resume invalidation.
struct KvSlotBinding {
    std::array<const void*, 8> device_ptrs{};
    uint64_t backend_tag = 0;

    bool operator==(const KvSlotBinding& o) const noexcept {
        return device_ptrs == o.device_ptrs && backend_tag == o.backend_tag;
    }
    bool operator!=(const KvSlotBinding& o) const noexcept { return !(*this == o); }
};

} // namespace aila::memory
