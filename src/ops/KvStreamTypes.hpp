#pragma once

#include <cstdint>

namespace ops {

struct QsaKvHostSegments {
    static constexpr int kMaxSegments = 16;
    void* k[kMaxSegments]{};
    void* v[kMaxSegments]{};
    float* k_scale[kMaxSegments]{};
    float* v_scale[kMaxSegments]{};
    int host_capacity = 0;
    int segment_tokens = 0;
    int last_segment_tokens = 0;
    int num_segments = 0;
};

struct QsaKvSingleHostSegments {
    static constexpr int kMaxSegments = 16;
    void* data[kMaxSegments]{};
    float* scale[kMaxSegments]{};
    int host_capacity = 0;
    int segment_tokens = 0;
    int last_segment_tokens = 0;
    int num_segments = 0;
};

// Optional dual-write target for decode_prepare_qgkv_packed_partial when KV is streamed:
// writes always go to host_k/host_v at logical active_pos, and also to VRAM slots if
// page_table[active_pos / 4] >= 0.
struct QsaKvStreamWriteTarget {
    void* host_k = nullptr;
    void* host_v = nullptr;
    float* host_k_scale = nullptr;
    float* host_v_scale = nullptr;
    QsaKvHostSegments segments{};
    const int32_t* page_table = nullptr;
    int host_capacity = 0;
};

} // namespace ops
