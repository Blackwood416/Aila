#include "MoeExpertOps.hpp"
#include "MoeExpertOpsInternal.hpp"
#include <sycl/ext/intel/math.hpp>
#include <type_traits>
#include "utils/EnvUtils.hpp"

namespace ops {

using moe_detail::kDefaultNf4QuantMap;
using moe_detail::load_expert_absmax;

namespace {

// These kernels intentionally approximate NF4 arithmetic. They keep the
// resident descriptor layout, nested-scale reconstruction and BF16 SwiGLU
// storage boundary, while replacing eight floating multiplies with two
// signed packed dot products. The default NF4 codebook has max(abs)=1.
inline bool moe_q8_isfinite(float value) {
    // The engine builds with -ffast-math. Inspect exponent bits so its
    // finite-math assumption cannot erase the quantizer's sanitization.
    return (sycl::bit_cast<uint32_t>(value) & 0x7f800000u) != 0x7f800000u;
}

inline int32_t moe_q8_dot_acc(int32_t packed_a, int32_t packed_b, int32_t acc) {
    // Same signed-byte multiply/add idiom as oneAPI dot_acc(int32,int32,int32).
    // The vendor header defines non-inline external overloads, so including
    // it in both this runtime TU and the prototype tests violates ODR.
    const int8_t* a = reinterpret_cast<const int8_t*>(&packed_a);
    const int8_t* b = reinterpret_cast<const int8_t*>(&packed_b);
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3] + acc;
}

bool moe_q8_fast_rte_enabled() {
    static const bool enabled = aila::env::read_flag("AILA_Q4E_GPU_Q8_FAST_RTE", false);
    return enabled;
}

inline int8_t quantize_moe_q8_value(float value, float maximum, bool fast_rte) {
    if (!moe_q8_isfinite(value) || !(maximum > 0.0f) || !moe_q8_isfinite(maximum)) return 0;
    if (fast_rte && maximum > 0x1p-110f && maximum <= 0x1p120f) {
        // Approximate reciprocal supplies a candidate integer. BF16 values
        // times these small integers are exact in f32; scaled half-thresholds
        // repair the candidate and preserve the exact rational RTE decision.
        // The range keeps reciprocal/threshold arithmetic away from FTZ and
        // overflow; extreme blocks retain the correctly rounded division.
        int magnitude = static_cast<int>(sycl::rint(sycl::clamp(sycl::fabs(value) * (127.0f / maximum), 0.0f, 127.0f)));
        const float numerator = sycl::fma(sycl::fabs(value), 254.0f / 256.0f, 0.0f);
        const float lower = sycl::fma(maximum, static_cast<float>(2 * magnitude - 1) / 256.0f, 0.0f);
        const float upper = sycl::fma(maximum, static_cast<float>(2 * magnitude + 1) / 256.0f, 0.0f);
        if (numerator > upper || (numerator == upper && (magnitude & 1))) ++magnitude;
        else if (numerator < lower || (numerator == lower && (magnitude & 1))) --magnitude;
        return static_cast<int8_t>(value < 0.0f ? -magnitude : magnitude);
    }
    // BF16 * 127 is exact in f32. Correctly rounded division prevents the
    // engine's fast-math reciprocal from moving exact half-way RTE ties.
    // Scale large BF16 inputs by a power of two first to keep v*127 finite.
    const float ratio = maximum > 0x1p120f
        ? sycl::ext::intel::math::fdiv_rn(sycl::fma(value, 127.0f / 256.0f, 0.0f), maximum / 256.0f)
        : sycl::ext::intel::math::fdiv_rn(value * 127.0f, maximum);
    const float rounded = sycl::rint(sycl::clamp(ratio, -127.0f, 127.0f));
    return static_cast<int8_t>(rounded);
}

template <typename QuantMap>
inline int32_t pack_moe_nf4_q8_half(uint32_t packed, int half, const QuantMap& qmap) {
    const uint32_t bytes = packed >> (half * 16);
    // NF4 packs the first logical element into each byte's HIGH nibble.
    const uint32_t p0 = static_cast<uint32_t>(qmap[(bytes >> 4) & 15]) & 255u;
    const uint32_t p1 = static_cast<uint32_t>(qmap[bytes & 15]) & 255u;
    const uint32_t p2 = static_cast<uint32_t>(qmap[(bytes >> 12) & 15]) & 255u;
    const uint32_t p3 = static_cast<uint32_t>(qmap[(bytes >> 8) & 15]) & 255u;
    return sycl::bit_cast<int32_t>(p0 | (p1 << 8) | (p2 << 16) | (p3 << 24));
}

size_t moe_q8_max_work_group_size(Context& ctx) {
    const sycl::device device = ctx.queue().get_device();
    // One cached device per submitting thread. Distinct Context objects may
    // share a device; switching devices refreshes the physical capability.
    thread_local sycl::device cached_device = device;
    thread_local size_t cached_max = cached_device.get_info<sycl::info::device::max_work_group_size>();
    if (device != cached_device) {
        cached_device = device;
        cached_max = device.get_info<sycl::info::device::max_work_group_size>();
    }
    return cached_max;
}

// A complete work-group owns one rank/block; masked ranks exit uniformly
// before any work-group collective. This is also the non-WG1024 fallback.
sycl::event launch_moe_quantize_q8_64(Context& ctx, const bf16* input,
    int8_t* quantized, float* scales, int ranks, int features, const int* selected) {
    constexpr int wg = 64;
    const int blocks = features / 64;
    const bool fast_rte = moe_q8_fast_rte_enabled();
    return ctx.queue().submit([&](sycl::handler& cgh) {
        cgh.parallel_for(sycl::nd_range<1>(size_t(ranks) * blocks * wg, wg),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const size_t block = item.get_group(0);
                const int rank = static_cast<int>(block / blocks);
                if (selected && selected[rank] < 0) return;
                const size_t index = block * 64 + item.get_local_id(0);
                uint16_t bits = reinterpret_cast<const uint16_t*>(input)[index];
                if ((bits & 0x7f80u) == 0x7f80u) bits = 0;
                const float value = static_cast<float>(sycl::bit_cast<bf16>(bits));
                const float magnitude = sycl::fabs(value);
                const float maximum = sycl::reduce_over_group(item.get_group(), magnitude, sycl::maximum<float>());
                const float scale = maximum / 127.0f;
                if (item.get_local_id(0) == 0) scales[block] = scale;
                quantized[index] = quantize_moe_q8_value(value, maximum, fast_rte);
            });
    });
}

// Shared by the retired resident path and the adaptive decode path. With
// selected == nullptr every rank uses its own descriptor index (adaptive),
// and token_ids selects the Q8 input row per rank (nullptr means token 0).
// Descriptors and tokens are passed as either device-visible pointers or
// by-value 16-entry mirrors captured into the kernel (matching the BF16
// grouped path, so no raw host stack pointer is ever dereferenced on device).
template <typename Tokens>
inline int moe_q8_token_of(const Tokens& tokens, int rank) {
    if constexpr (std::is_pointer_v<Tokens>) return tokens ? tokens[rank] : 0;
    else return tokens[static_cast<size_t>(rank)];
}

template <bool UseNested, int WorkGroup, bool FixedNested256 = false,
          typename Slots, typename Tokens = const int*>
sycl::event launch_moe_resident_gate_up_q8_64(Context& ctx,
    const Slots& descriptors, const int* selected,
    const int8_t* xq, const float* xs, bf16* h, int8_t* hq, float* hs,
    int top_k, int hidden, int intermediate, Tokens token_ids = nullptr,
    const sycl::event* dep_event = nullptr) {
    constexpr int sg_size = 16;
    constexpr int rows_per_group = WorkGroup / sg_size;
    const int groups_per_rank = intermediate / rows_per_group;
    const int packed_per_row = hidden / 2;
    const int blocks_per_row = hidden / 64;
    constexpr float lut_scale = 1.0f / 127.0f;
    const bool fast_rte = moe_q8_fast_rte_enabled();
    return ctx.queue().submit([&](sycl::handler& cgh) {
        if (dep_event && *dep_event != sycl::event{}) {
            cgh.depends_on(*dep_event);
        }
        sycl::local_accessor<int32_t, 1> qmap(sycl::range<1>(16), cgh);
        sycl::local_accessor<float, 1> h_block(sycl::range<1>(64), cgh);
        sycl::local_accessor<float, 1> h_scale(sycl::range<1>(1), cgh);
        cgh.parallel_for(sycl::nd_range<1>(size_t(top_k) * groups_per_rank * WorkGroup, WorkGroup),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const int rank = static_cast<int>(item.get_group(0) / groups_per_rank);
                const int tile = static_cast<int>(item.get_group(0) % groups_per_rank);
                const int slot_index = selected ? selected[rank] : rank;
                // I%64 and rows_per_group|64 ensure the ENTIRE WG shares rank.
                if (slot_index < 0) return;
                const size_t token_base = static_cast<size_t>(moe_q8_token_of(token_ids, rank)) * hidden;
                const int8_t* xq_token = xq + token_base;
                const float* xs_token = xs + token_base / 64;
                const int lid = static_cast<int>(item.get_local_id(0));
                const int sg_id = lid / sg_size;
                const int lane = lid % sg_size;
                const int row = tile * rows_per_group + sg_id;
                if (lid < 16) qmap[lid] = static_cast<int32_t>(sycl::rint(kDefaultNf4QuantMap[lid] * 127.0f));
                item.barrier(sycl::access::fence_space::local_space);
                const auto sg = item.get_sub_group();
                const auto& slot = descriptors[slot_index];
                const size_t gate_bytes = size_t(row) * packed_per_row;
                const size_t up_bytes = size_t(row + intermediate) * packed_per_row;
                const size_t gate_blocks = size_t(row) * blocks_per_row;
                const size_t up_blocks = size_t(row + intermediate) * blocks_per_row;
                float gate_acc = 0.0f;
                float up_acc = 0.0f;
                for (int byte_offset = lane * 4; byte_offset < packed_per_row; byte_offset += sg_size * 4) {
                    const uint32_t g4 = *reinterpret_cast<const uint32_t*>(slot.gate_up_packed + gate_bytes + byte_offset);
                    const uint32_t u4 = *reinterpret_cast<const uint32_t*>(slot.gate_up_packed + up_bytes + byte_offset);
                    const int input_block = byte_offset / 32;
                    const float ga_leader = (lane == 0 || lane == 8)
                        ? load_expert_absmax<UseNested, FixedNested256>(slot.gate_up_absmax, slot.gate_up_nested, gate_blocks + input_block) : 0.0f;
                    const float ua_leader = (lane == 0 || lane == 8)
                        ? load_expert_absmax<UseNested, FixedNested256>(slot.gate_up_absmax, slot.gate_up_nested, up_blocks + input_block) : 0.0f;
                    const float ga0 = sycl::group_broadcast(sg, ga_leader, 0);
                    const float ga8 = sycl::group_broadcast(sg, ga_leader, 8);
                    const float ua0 = sycl::group_broadcast(sg, ua_leader, 0);
                    const float ua8 = sycl::group_broadcast(sg, ua_leader, 8);
                    const float ga = lane < 8 ? ga0 : ga8;
                    const float ua = lane < 8 ? ua0 : ua8;
                    const int8_t* input = xq_token + byte_offset * 2;
                    const int32_t x0 = *reinterpret_cast<const int32_t*>(input);
                    const int32_t x1 = *reinterpret_cast<const int32_t*>(input + 4);
                    const int32_t gate_dot = moe_q8_dot_acc(pack_moe_nf4_q8_half(g4, 0, qmap), x0, 0)
                        + moe_q8_dot_acc(pack_moe_nf4_q8_half(g4, 1, qmap), x1, 0);
                    const int32_t up_dot = moe_q8_dot_acc(pack_moe_nf4_q8_half(u4, 0, qmap), x0, 0)
                        + moe_q8_dot_acc(pack_moe_nf4_q8_half(u4, 1, qmap), x1, 0);
                    const float input_scale = xs_token[input_block];
                    gate_acc = sycl::fma(static_cast<float>(gate_dot), (ga * lut_scale) * input_scale, gate_acc);
                    up_acc = sycl::fma(static_cast<float>(up_dot), (ua * lut_scale) * input_scale, up_acc);
                }
                const float gate = sycl::reduce_over_group(sg, gate_acc, sycl::plus<float>());
                const float up = sycl::reduce_over_group(sg, up_acc, sycl::plus<float>());
                if (lane == 0) {
                    const float silu_gate = gate / (1.0f + sycl::native::exp(-gate));
                    const bf16 rounded = bf16(silu_gate * up);
                    h[size_t(rank) * intermediate + row] = rounded;
                    if constexpr (WorkGroup == 1024) {
                        uint16_t bits = sycl::bit_cast<uint16_t>(rounded);
                        if ((bits & 0x7f80u) == 0x7f80u) bits = 0;
                        h_block[sg_id] = static_cast<float>(sycl::bit_cast<bf16>(bits));
                    }
                }
                if constexpr (WorkGroup == 1024) {
                    item.barrier(sycl::access::fence_space::local_space);
                    if (sg_id == 0) {
                        float magnitude = 0.0f;
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const float value = h_block[lane + j * sg_size];
                            magnitude = sycl::max(magnitude, sycl::fabs(value));
                        }
                        const float maximum = sycl::reduce_over_group(sg, magnitude, sycl::maximum<float>());
                        if (lane == 0) {
                            h_scale[0] = maximum;
                            hs[size_t(rank) * (intermediate / 64) + tile] = maximum / 127.0f;
                        }
                    }
                    item.barrier(sycl::access::fence_space::local_space);
                    if (lane == 0) hq[size_t(rank) * intermediate + row] = quantize_moe_q8_value(h_block[sg_id], h_scale[0], fast_rte);
                }
            });
    });
}

// Shared by the retired resident path and the adaptive decode path. With
// selected == nullptr every rank uses its own descriptor index. When
// decode_top_k is positive the rank result lands in the (token, ranks[rank])
// slot of the decode-wide down accumulator instead of the compact
// [top_k, hidden] resident buffer.
template <bool UseNested, bool FixedNested256 = false, typename Slots,
          typename Tokens = const int*, typename Ranks = const int*>
sycl::event launch_moe_resident_down_q8_64(Context& ctx,
    const Slots& descriptors, const int* selected,
    const int8_t* hq, const float* hs, float* down,
    int top_k, int hidden, int intermediate, Tokens token_ids = nullptr,
    Ranks ranks = nullptr, int decode_top_k = 0,
    const sycl::event* dep_event = nullptr) {
    constexpr int wg = 256, sg_size = 16, rows_per_group = wg / sg_size;
    constexpr float lut_scale = 1.0f / 127.0f;
    const int groups_per_rank = hidden / rows_per_group;
    const int packed_per_row = intermediate / 2;
    const int blocks_per_row = intermediate / 64;
    return ctx.queue().submit([&](sycl::handler& cgh) {
        if (dep_event && *dep_event != sycl::event{}) {
            cgh.depends_on(*dep_event);
        }
        sycl::local_accessor<int32_t, 1> qmap(sycl::range<1>(16), cgh);
        cgh.parallel_for(sycl::nd_range<1>(size_t(top_k) * groups_per_rank * wg, wg),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const int rank = static_cast<int>(item.get_group(0) / groups_per_rank);
                const int slot_index = selected ? selected[rank] : rank;
                if (slot_index < 0) return;
                const int lid = static_cast<int>(item.get_local_id(0));
                const int lane = lid % sg_size;
                const int row = static_cast<int>(item.get_group(0) % groups_per_rank) * rows_per_group + lid / sg_size;
                if (lid < 16) qmap[lid] = static_cast<int32_t>(sycl::rint(kDefaultNf4QuantMap[lid] * 127.0f));
                item.barrier(sycl::access::fence_space::local_space);
                const auto sg = item.get_sub_group();
                const auto& slot = descriptors[slot_index];
                const size_t bytes_base = size_t(row) * packed_per_row;
                const size_t blocks_base = size_t(row) * blocks_per_row;
                const int8_t* input = hq + size_t(rank) * intermediate;
                const float* scales = hs + size_t(rank) * blocks_per_row;
                float acc = 0.0f;
                for (int byte_offset = lane * 4; byte_offset < packed_per_row; byte_offset += sg_size * 4) {
                    const uint32_t d4 = *reinterpret_cast<const uint32_t*>(slot.down_packed + bytes_base + byte_offset);
                    const int input_block = byte_offset / 32;
                    const float da_leader = (lane == 0 || lane == 8)
                        ? load_expert_absmax<UseNested, FixedNested256>(slot.down_absmax, slot.down_nested, blocks_base + input_block) : 0.0f;
                    const float da0 = sycl::group_broadcast(sg, da_leader, 0);
                    const float da8 = sycl::group_broadcast(sg, da_leader, 8);
                    const float da = lane < 8 ? da0 : da8;
                    const int32_t x0 = *reinterpret_cast<const int32_t*>(input + byte_offset * 2);
                    const int32_t x1 = *reinterpret_cast<const int32_t*>(input + byte_offset * 2 + 4);
                    const int32_t dot = moe_q8_dot_acc(pack_moe_nf4_q8_half(d4, 0, qmap), x0, 0)
                        + moe_q8_dot_acc(pack_moe_nf4_q8_half(d4, 1, qmap), x1, 0);
                    acc = sycl::fma(static_cast<float>(dot), (da * lut_scale) * scales[input_block], acc);
                }
                const float sum = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
                if (lane == 0) {
                    // The adaptive decode accumulator is indexed by the
                    // (token, rank) route slot, exactly like the BF16 path;
                    // the resident path keeps its compact [top_k, hidden] form.
                    size_t out_rank = static_cast<size_t>(rank);
                    if (decode_top_k > 0) {
                        out_rank = static_cast<size_t>(moe_q8_token_of(token_ids, rank)) *
                                       static_cast<size_t>(decode_top_k) +
                                   static_cast<size_t>(moe_q8_token_of(ranks, rank));
                    }
                    down[out_rank * hidden + row] = sum;
                }
            });
    });
}

template <bool UseNested, bool FixedNested256 = false>
sycl::event launch_moe_decode_gate_up_swiglu_grouped(
    Context& ctx,
    const std::array<MoeExpertSlotDev, 16>& slot_ptrs,
    const std::array<int, 16>& token_ptrs,
    const float* quant_map,
    const bf16* x,
    bf16* h,
    int num_active_experts,
    int in_features,
    int intermediate_size,
    int blocksize,
    const sycl::event* dep_event = nullptr) {
    const int packed_bytes_per_row = in_features / 2;
    const int blocks_per_row = in_features / blocksize;
    constexpr size_t wg_size = 256;
    constexpr size_t sub_group_size = 16;
    constexpr size_t rows_per_group = wg_size / sub_group_size;
    const size_t total_rows = static_cast<size_t>(num_active_experts) * intermediate_size;
    const size_t num_groups = (total_rows + rows_per_group - 1) / rows_per_group;

    return ctx.queue().submit([&](sycl::handler& cgh) {
        if (dep_event && *dep_event != sycl::event{}) {
            cgh.depends_on(*dep_event);
        }
        sycl::local_accessor<float, 1> qmap(sycl::range<1>(16), cgh);

        cgh.parallel_for(
            sycl::nd_range<1>(num_groups * wg_size, wg_size),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                using vec8 = sycl::vec<bf16, 8>;
                const int lid = static_cast<int>(item.get_local_id(0));
                const int sg_id = lid / sub_group_size;
                const int sg_lane = lid % sub_group_size;
                const size_t global_row = item.get_group(0) * rows_per_group + sg_id;
                const int stride = static_cast<int>(sub_group_size) * 4;

                if (lid < 16) {
                    qmap[lid] = quant_map ? quant_map[lid] : kDefaultNf4QuantMap[lid];
                }
                item.barrier(sycl::access::fence_space::local_space);

                float gate_acc = 0.0f;
                float up_acc = 0.0f;
                if (global_row < total_rows) {
                    const int expert_idx = static_cast<int>(global_row / intermediate_size);
                    const int row = static_cast<int>(global_row % intermediate_size);
                    const auto& slot = slot_ptrs[static_cast<size_t>(expert_idx)];

                    const size_t gate_byte_base = static_cast<size_t>(row) * packed_bytes_per_row;
                    const size_t gate_block_base = static_cast<size_t>(row) * blocks_per_row;
                    const size_t up_byte_base = static_cast<size_t>(row + intermediate_size) * packed_bytes_per_row;
                    const size_t up_block_base = static_cast<size_t>(row + intermediate_size) * blocks_per_row;
                    const uint8_t* gate_packed_row = slot.gate_up_packed + gate_byte_base;
                    const uint8_t* up_packed_row = slot.gate_up_packed + up_byte_base;
                    const int token = token_ptrs[static_cast<size_t>(expert_idx)];
                    const bf16* token_x = x + static_cast<size_t>(token) * in_features;

                    int byte_offset = sg_lane * 4;
                    for (; byte_offset + 3 < packed_bytes_per_row; byte_offset += stride) {
                        const uint32_t g4 = *reinterpret_cast<const uint32_t*>(gate_packed_row + byte_offset);
                        const uint32_t u4 = *reinterpret_cast<const uint32_t*>(up_packed_row + byte_offset);
                        const size_t gate_scale_index = gate_block_base + (byte_offset / (blocksize / 2));
                        const size_t up_scale_index = up_block_base + (byte_offset / (blocksize / 2));
                        float ga;
                        float ua;
                        if (blocksize == 64) {
                            // Each half-subgroup shares one outer scale block.
                            // Use fixed broadcast sources because subgroup
                            // collectives require a uniform source lane.
                            const int leader = sg_lane < 8 ? 0 : 8;
                            const float ga_leader = (sg_lane == 0 || sg_lane == 8)
                                ? load_expert_absmax<UseNested, FixedNested256>(
                                      slot.gate_up_absmax, slot.gate_up_nested, gate_scale_index)
                                : 0.0f;
                            const float ua_leader = (sg_lane == 0 || sg_lane == 8)
                                ? load_expert_absmax<UseNested, FixedNested256>(
                                      slot.gate_up_absmax, slot.gate_up_nested, up_scale_index)
                                : 0.0f;
                            const float ga0 = sycl::group_broadcast(
                                item.get_sub_group(), ga_leader, 0);
                            const float ga8 = sycl::group_broadcast(
                                item.get_sub_group(), ga_leader, 8);
                            const float ua0 = sycl::group_broadcast(
                                item.get_sub_group(), ua_leader, 0);
                            const float ua8 = sycl::group_broadcast(
                                item.get_sub_group(), ua_leader, 8);
                            ga = sg_lane < 8 ? ga0 : ga8;
                            ua = sg_lane < 8 ? ua0 : ua8;
                        } else {
                            ga = load_expert_absmax<UseNested, FixedNested256>(
                                slot.gate_up_absmax, slot.gate_up_nested, gate_scale_index);
                            ua = load_expert_absmax<UseNested, FixedNested256>(
                                slot.gate_up_absmax, slot.gate_up_nested, up_scale_index);
                        }
                        const vec8 in_v = *reinterpret_cast<const vec8*>(token_x + byte_offset * 2);

                        const uint8_t gb0 = static_cast<uint8_t>(g4);
                        const uint8_t gb1 = static_cast<uint8_t>(g4 >> 8);
                        const uint8_t gb2 = static_cast<uint8_t>(g4 >> 16);
                        const uint8_t gb3 = static_cast<uint8_t>(g4 >> 24);
                        const uint8_t ub0 = static_cast<uint8_t>(u4);
                        const uint8_t ub1 = static_cast<uint8_t>(u4 >> 8);
                        const uint8_t ub2 = static_cast<uint8_t>(u4 >> 16);
                        const uint8_t ub3 = static_cast<uint8_t>(u4 >> 24);

                        gate_acc = sycl::fma(static_cast<float>(in_v[0]), qmap[gb0 >> 4] * ga, gate_acc);
                        gate_acc = sycl::fma(static_cast<float>(in_v[1]), qmap[gb0 & 0xF] * ga, gate_acc);
                        gate_acc = sycl::fma(static_cast<float>(in_v[2]), qmap[gb1 >> 4] * ga, gate_acc);
                        gate_acc = sycl::fma(static_cast<float>(in_v[3]), qmap[gb1 & 0xF] * ga, gate_acc);
                        gate_acc = sycl::fma(static_cast<float>(in_v[4]), qmap[gb2 >> 4] * ga, gate_acc);
                        gate_acc = sycl::fma(static_cast<float>(in_v[5]), qmap[gb2 & 0xF] * ga, gate_acc);
                        gate_acc = sycl::fma(static_cast<float>(in_v[6]), qmap[gb3 >> 4] * ga, gate_acc);
                        gate_acc = sycl::fma(static_cast<float>(in_v[7]), qmap[gb3 & 0xF] * ga, gate_acc);

                        up_acc = sycl::fma(static_cast<float>(in_v[0]), qmap[ub0 >> 4] * ua, up_acc);
                        up_acc = sycl::fma(static_cast<float>(in_v[1]), qmap[ub0 & 0xF] * ua, up_acc);
                        up_acc = sycl::fma(static_cast<float>(in_v[2]), qmap[ub1 >> 4] * ua, up_acc);
                        up_acc = sycl::fma(static_cast<float>(in_v[3]), qmap[ub1 & 0xF] * ua, up_acc);
                        up_acc = sycl::fma(static_cast<float>(in_v[4]), qmap[ub2 >> 4] * ua, up_acc);
                        up_acc = sycl::fma(static_cast<float>(in_v[5]), qmap[ub2 & 0xF] * ua, up_acc);
                        up_acc = sycl::fma(static_cast<float>(in_v[6]), qmap[ub3 >> 4] * ua, up_acc);
                        up_acc = sycl::fma(static_cast<float>(in_v[7]), qmap[ub3 & 0xF] * ua, up_acc);
                    }
                }

                float gate_sum = sycl::reduce_over_group(item.get_sub_group(), gate_acc, sycl::plus<>());
                float up_sum = sycl::reduce_over_group(item.get_sub_group(), up_acc, sycl::plus<>());

                if (sg_lane == 0 && global_row < total_rows) {
                    const float silu_gate = gate_sum / (1.0f + sycl::native::exp(-gate_sum));
                    h[global_row] = bf16(silu_gate * up_sum);
                }
            });
    });
}

template <bool UseNested, bool Resident = false, bool FixedNested256 = false>
sycl::event launch_moe_decode_gate_up_swiglu_grouped_dev(
    Context& ctx,
    const MoeExpertSlotDev* slots,
    const int* token_ids,
    const float* quant_map,
    const bf16* x,
    bf16* h,
    int num_active_experts,
    int in_features,
    int intermediate_size,
    int blocksize,
    const sycl::event* dep_event = nullptr, const int* resident_slots = nullptr) {
    const int packed_bytes_per_row = in_features / 2;
    const int blocks_per_row = in_features / blocksize;
    constexpr size_t wg_size = 256;
    constexpr size_t sub_group_size = 16;
    constexpr size_t rows_per_group = wg_size / sub_group_size;
    const size_t total_rows = static_cast<size_t>(num_active_experts) * intermediate_size;
    const size_t num_groups = (total_rows + rows_per_group - 1) / rows_per_group;

    return ctx.queue().submit([&](sycl::handler& cgh) {
        if (dep_event && *dep_event != sycl::event{}) {
            cgh.depends_on(*dep_event);
        }
        sycl::local_accessor<float, 1> qmap(sycl::range<1>(16), cgh);

        cgh.parallel_for(
            sycl::nd_range<1>(num_groups * wg_size, wg_size),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                using vec8 = sycl::vec<bf16, 8>;
                const int lid = static_cast<int>(item.get_local_id(0));
                const int sg_id = lid / sub_group_size;
                const int sg_lane = lid % sub_group_size;
                const size_t global_row = item.get_group(0) * rows_per_group + sg_id;
                const int stride = static_cast<int>(sub_group_size) * 4;

                if (lid < 16) {
                    qmap[lid] = quant_map ? quant_map[lid] : kDefaultNf4QuantMap[lid];
                }
                item.barrier(sycl::access::fence_space::local_space);

                float gate_acc = 0.0f;
                float up_acc = 0.0f;
                if (global_row < total_rows) {
                    const int expert_idx = static_cast<int>(global_row / intermediate_size);
                    const int row = static_cast<int>(global_row % intermediate_size);
                    const int slot_index = Resident ? resident_slots[expert_idx] : expert_idx;
                    // All lanes of this subgroup share the rank. The only
                    // work-group barrier is above this uniform subgroup exit.
                    if constexpr (Resident) { if (slot_index < 0) return; }
                    const auto& slot = slots[slot_index];

                    const size_t gate_byte_base = static_cast<size_t>(row) * packed_bytes_per_row;
                    const size_t gate_block_base = static_cast<size_t>(row) * blocks_per_row;
                    const size_t up_byte_base = static_cast<size_t>(row + intermediate_size) * packed_bytes_per_row;
                    const size_t up_block_base = static_cast<size_t>(row + intermediate_size) * blocks_per_row;

                    int byte_offset = sg_lane * 4;
                    for (; byte_offset + 3 < packed_bytes_per_row; byte_offset += stride) {
                        const uint32_t g4 = *reinterpret_cast<const uint32_t*>(
                            slot.gate_up_packed + gate_byte_base + byte_offset);
                        const uint32_t u4 = *reinterpret_cast<const uint32_t*>(
                            slot.gate_up_packed + up_byte_base + byte_offset);
                        const size_t gate_scale_index = gate_block_base + (byte_offset / (blocksize / 2));
                        const size_t up_scale_index = up_block_base + (byte_offset / (blocksize / 2));
                        float ga;
                        float ua;
                        if (blocksize == 64) {
                            const float ga_leader = (sg_lane == 0 || sg_lane == 8)
                                ? load_expert_absmax<UseNested, FixedNested256>(
                                      slot.gate_up_absmax, slot.gate_up_nested, gate_scale_index)
                                : 0.0f;
                            const float ua_leader = (sg_lane == 0 || sg_lane == 8)
                                ? load_expert_absmax<UseNested, FixedNested256>(
                                      slot.gate_up_absmax, slot.gate_up_nested, up_scale_index)
                                : 0.0f;
                            const float ga0 = sycl::group_broadcast(
                                item.get_sub_group(), ga_leader, 0);
                            const float ga8 = sycl::group_broadcast(
                                item.get_sub_group(), ga_leader, 8);
                            const float ua0 = sycl::group_broadcast(
                                item.get_sub_group(), ua_leader, 0);
                            const float ua8 = sycl::group_broadcast(
                                item.get_sub_group(), ua_leader, 8);
                            ga = sg_lane < 8 ? ga0 : ga8;
                            ua = sg_lane < 8 ? ua0 : ua8;
                        } else {
                            ga = load_expert_absmax<UseNested, FixedNested256>(
                                slot.gate_up_absmax, slot.gate_up_nested, gate_scale_index);
                            ua = load_expert_absmax<UseNested, FixedNested256>(
                                slot.gate_up_absmax, slot.gate_up_nested, up_scale_index);
                        }
                        const int token = token_ids ? token_ids[expert_idx] : 0;
                        const bf16* token_x = x + static_cast<size_t>(token) * in_features;
                        const vec8 in_v = *reinterpret_cast<const vec8*>(token_x + byte_offset * 2);

                        const uint8_t gb0 = static_cast<uint8_t>(g4);
                        const uint8_t gb1 = static_cast<uint8_t>(g4 >> 8);
                        const uint8_t gb2 = static_cast<uint8_t>(g4 >> 16);
                        const uint8_t gb3 = static_cast<uint8_t>(g4 >> 24);
                        const uint8_t ub0 = static_cast<uint8_t>(u4);
                        const uint8_t ub1 = static_cast<uint8_t>(u4 >> 8);
                        const uint8_t ub2 = static_cast<uint8_t>(u4 >> 16);
                        const uint8_t ub3 = static_cast<uint8_t>(u4 >> 24);

                        gate_acc = sycl::fma(static_cast<float>(in_v[0]), qmap[gb0 >> 4] * ga, gate_acc);
                        gate_acc = sycl::fma(static_cast<float>(in_v[1]), qmap[gb0 & 0xF] * ga, gate_acc);
                        gate_acc = sycl::fma(static_cast<float>(in_v[2]), qmap[gb1 >> 4] * ga, gate_acc);
                        gate_acc = sycl::fma(static_cast<float>(in_v[3]), qmap[gb1 & 0xF] * ga, gate_acc);
                        gate_acc = sycl::fma(static_cast<float>(in_v[4]), qmap[gb2 >> 4] * ga, gate_acc);
                        gate_acc = sycl::fma(static_cast<float>(in_v[5]), qmap[gb2 & 0xF] * ga, gate_acc);
                        gate_acc = sycl::fma(static_cast<float>(in_v[6]), qmap[gb3 >> 4] * ga, gate_acc);
                        gate_acc = sycl::fma(static_cast<float>(in_v[7]), qmap[gb3 & 0xF] * ga, gate_acc);

                        up_acc = sycl::fma(static_cast<float>(in_v[0]), qmap[ub0 >> 4] * ua, up_acc);
                        up_acc = sycl::fma(static_cast<float>(in_v[1]), qmap[ub0 & 0xF] * ua, up_acc);
                        up_acc = sycl::fma(static_cast<float>(in_v[2]), qmap[ub1 >> 4] * ua, up_acc);
                        up_acc = sycl::fma(static_cast<float>(in_v[3]), qmap[ub1 & 0xF] * ua, up_acc);
                        up_acc = sycl::fma(static_cast<float>(in_v[4]), qmap[ub2 >> 4] * ua, up_acc);
                        up_acc = sycl::fma(static_cast<float>(in_v[5]), qmap[ub2 & 0xF] * ua, up_acc);
                        up_acc = sycl::fma(static_cast<float>(in_v[6]), qmap[ub3 >> 4] * ua, up_acc);
                        up_acc = sycl::fma(static_cast<float>(in_v[7]), qmap[ub3 & 0xF] * ua, up_acc);
                    }
                }

                float gate_sum = sycl::reduce_over_group(item.get_sub_group(), gate_acc, sycl::plus<>());
                float up_sum = sycl::reduce_over_group(item.get_sub_group(), up_acc, sycl::plus<>());

                if (sg_lane == 0 && global_row < total_rows) {
                    const float silu_gate = gate_sum / (1.0f + sycl::native::exp(-gate_sum));
                    h[global_row] = bf16(silu_gate * up_sum);
                }
            });
    });
}

template <bool UseNested, bool FixedNested256 = false>
sycl::event launch_moe_decode_down_weighted_accumulate(
    Context& ctx,
    const std::array<MoeExpertSlotDev, 16>& slot_ptrs,
    const std::array<float, 16>& weight_ptrs,
    const float* quant_map,
    const bf16* h,
    float* acc_f32,
    bf16* out_bf16,
    int num_active_experts,
    int in_features,
    int out_features,
    int blocksize,
    const bf16* shared_out,
    const bf16* shared_gate) {
    const int packed_bytes_per_row = in_features / 2;
    const int blocks_per_row = in_features / blocksize;
    const int k_capped = std::min(num_active_experts, 16);
    constexpr size_t wg_size = 256;
    constexpr size_t sub_group_size = 16;
    constexpr size_t rows_per_group = wg_size / sub_group_size;
    const size_t num_groups = (static_cast<size_t>(out_features) + rows_per_group - 1) / rows_per_group;

    return ctx.queue().submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> qmap(sycl::range<1>(16), cgh);

        cgh.parallel_for(
            sycl::nd_range<1>(num_groups * wg_size, wg_size),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                using vec8 = sycl::vec<bf16, 8>;
                const int lid = static_cast<int>(item.get_local_id(0));
                const int sg_id = lid / sub_group_size;
                const int sg_lane = lid % sub_group_size;
                const size_t row = item.get_group(0) * rows_per_group + sg_id;
                const int stride = static_cast<int>(sub_group_size) * 4;

                if (lid < 16) {
                    qmap[lid] = quant_map ? quant_map[lid] : kDefaultNf4QuantMap[lid];
                }
                item.barrier(sycl::access::fence_space::local_space);

                float total_val = 0.0f;
                if (row < static_cast<size_t>(out_features)) {
                    for (int e = 0; e < k_capped; ++e) {
                        const float w_exp = weight_ptrs[static_cast<size_t>(e)];
                        if (w_exp == 0.0f) continue;

                        const auto& slot = slot_ptrs[static_cast<size_t>(e)];
                        const size_t byte_base = row * packed_bytes_per_row;
                        const size_t block_base = row * blocks_per_row;
                        const bf16* in_expert = h + static_cast<size_t>(e) * in_features;

                        float expert_acc = 0.0f;
                        int byte_offset = sg_lane * 4;
                        for (; byte_offset + 3 < packed_bytes_per_row; byte_offset += stride) {
                            const uint32_t d4 = *reinterpret_cast<const uint32_t*>(
                                slot.down_packed + byte_base + byte_offset);
                            const size_t scale_index = block_base + (byte_offset / (blocksize / 2));
                            float da;
                            if (blocksize == 64) {
                                const float da_leader = (sg_lane == 0 || sg_lane == 8)
                                    ? load_expert_absmax<UseNested, FixedNested256>(
                                          slot.down_absmax, slot.down_nested, scale_index)
                                    : 0.0f;
                                const float da0 = sycl::group_broadcast(
                                    item.get_sub_group(), da_leader, 0);
                                const float da8 = sycl::group_broadcast(
                                    item.get_sub_group(), da_leader, 8);
                                da = sg_lane < 8 ? da0 : da8;
                            } else {
                                da = load_expert_absmax<UseNested, FixedNested256>(
                                    slot.down_absmax, slot.down_nested, scale_index);
                            }
                            const vec8 in_v = *reinterpret_cast<const vec8*>(in_expert + byte_offset * 2);

                            const uint8_t db0 = static_cast<uint8_t>(d4);
                            const uint8_t db1 = static_cast<uint8_t>(d4 >> 8);
                            const uint8_t db2 = static_cast<uint8_t>(d4 >> 16);
                            const uint8_t db3 = static_cast<uint8_t>(d4 >> 24);

                            expert_acc = sycl::fma(static_cast<float>(in_v[0]), qmap[db0 >> 4] * da, expert_acc);
                            expert_acc = sycl::fma(static_cast<float>(in_v[1]), qmap[db0 & 0xF] * da, expert_acc);
                            expert_acc = sycl::fma(static_cast<float>(in_v[2]), qmap[db1 >> 4] * da, expert_acc);
                            expert_acc = sycl::fma(static_cast<float>(in_v[3]), qmap[db1 & 0xF] * da, expert_acc);
                            expert_acc = sycl::fma(static_cast<float>(in_v[4]), qmap[db2 >> 4] * da, expert_acc);
                            expert_acc = sycl::fma(static_cast<float>(in_v[5]), qmap[db2 & 0xF] * da, expert_acc);
                            expert_acc = sycl::fma(static_cast<float>(in_v[6]), qmap[db3 >> 4] * da, expert_acc);
                            expert_acc = sycl::fma(static_cast<float>(in_v[7]), qmap[db3 & 0xF] * da, expert_acc);
                        }
                        float expert_sum = sycl::reduce_over_group(item.get_sub_group(), expert_acc, sycl::plus<>());
                        total_val += w_exp * expert_sum;
                    }
                }

                if (sg_lane == 0 && row < static_cast<size_t>(out_features)) {
                    if (acc_f32) {
                        acc_f32[row] += total_val;
                    }
                    if (out_bf16) {
                        const bf16 routed = bf16(acc_f32 ? acc_f32[row] : total_val);
                        if (shared_out && shared_gate) {
                            const float gate = static_cast<float>(shared_gate[0]);
                            const float gate_act = 1.0f / (1.0f + sycl::native::exp(-gate));
                            out_bf16[row] = bf16(static_cast<float>(routed) +
                                                 gate_act * static_cast<float>(shared_out[row]));
                        } else {
                            out_bf16[row] = routed;
                        }
                    }
                }
            });
    });
}

template <bool UseNested, bool FixedNested256 = false>
sycl::event launch_moe_decode_down_to_rank_f32(
    Context& ctx,
    const std::array<MoeExpertSlotDev, 16>& slot_ptrs,
    const std::array<int, 16>& rank_ptrs,
    const std::array<int, 16>& token_ptrs,
    const bf16* h,
    float* down_acc,
    int num_active_experts,
    int top_k,
    int in_features,
    int out_features,
    int blocksize,
    const float* quant_map,
    const sycl::event* dep_event) {
    const int packed_bytes_per_row = in_features / 2;
    const int blocks_per_row = in_features / blocksize;
    constexpr size_t wg_size = 256;
    constexpr size_t sub_group_size = 16;
    constexpr size_t rows_per_group = wg_size / sub_group_size;
    const size_t total_rows = static_cast<size_t>(num_active_experts) * out_features;
    const size_t num_groups = (total_rows + rows_per_group - 1) / rows_per_group;

    return ctx.queue().submit([&](sycl::handler& cgh) {
        if (dep_event && *dep_event != sycl::event{}) {
            cgh.depends_on(*dep_event);
        }
        sycl::local_accessor<float, 1> qmap(sycl::range<1>(16), cgh);

        cgh.parallel_for(
            sycl::nd_range<1>(num_groups * wg_size, wg_size),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                using vec8 = sycl::vec<bf16, 8>;
                const int lid = static_cast<int>(item.get_local_id(0));
                const int sg_id = lid / sub_group_size;
                const int sg_lane = lid % sub_group_size;
                const size_t global_row = item.get_group(0) * rows_per_group + sg_id;
                const int stride = static_cast<int>(sub_group_size) * 4;

                if (lid < 16) {
                    qmap[lid] = quant_map ? quant_map[lid] : kDefaultNf4QuantMap[lid];
                }
                item.barrier(sycl::access::fence_space::local_space);

                float expert_acc = 0.0f;
                size_t out_pos = 0;
                if (global_row < total_rows) {
                    const int expert_idx = static_cast<int>(global_row / out_features);
                    const int row = static_cast<int>(global_row % out_features);
                    const auto& slot = slot_ptrs[static_cast<size_t>(expert_idx)];
                    const int token = token_ptrs[static_cast<size_t>(expert_idx)];
                    const int rank = rank_ptrs[static_cast<size_t>(expert_idx)];
                    const bf16* in_expert = h + static_cast<size_t>(expert_idx) * in_features;
                    out_pos = (static_cast<size_t>(token) * top_k + rank) * out_features + row;

                    const size_t byte_base = static_cast<size_t>(row) * packed_bytes_per_row;
                    const size_t block_base = static_cast<size_t>(row) * blocks_per_row;
                    const uint8_t* down_packed_row = slot.down_packed + byte_base;

                    int byte_offset = sg_lane * 4;
                    for (; byte_offset + 3 < packed_bytes_per_row; byte_offset += stride) {
                        const uint32_t d4 = *reinterpret_cast<const uint32_t*>(down_packed_row + byte_offset);
                        const size_t scale_index = block_base + (byte_offset / (blocksize / 2));
                        float da;
                        if (blocksize == 64) {
                            const float da_leader = (sg_lane == 0 || sg_lane == 8)
                                ? load_expert_absmax<UseNested, FixedNested256>(
                                      slot.down_absmax, slot.down_nested, scale_index)
                                : 0.0f;
                            const float da0 = sycl::group_broadcast(
                                item.get_sub_group(), da_leader, 0);
                            const float da8 = sycl::group_broadcast(
                                item.get_sub_group(), da_leader, 8);
                            da = sg_lane < 8 ? da0 : da8;
                        } else {
                            da = load_expert_absmax<UseNested, FixedNested256>(
                                slot.down_absmax, slot.down_nested, scale_index);
                        }
                        const vec8 in_v = *reinterpret_cast<const vec8*>(in_expert + byte_offset * 2);

                        const uint8_t db0 = static_cast<uint8_t>(d4);
                        const uint8_t db1 = static_cast<uint8_t>(d4 >> 8);
                        const uint8_t db2 = static_cast<uint8_t>(d4 >> 16);
                        const uint8_t db3 = static_cast<uint8_t>(d4 >> 24);

                        expert_acc = sycl::fma(static_cast<float>(in_v[0]), qmap[db0 >> 4] * da, expert_acc);
                        expert_acc = sycl::fma(static_cast<float>(in_v[1]), qmap[db0 & 0xF] * da, expert_acc);
                        expert_acc = sycl::fma(static_cast<float>(in_v[2]), qmap[db1 >> 4] * da, expert_acc);
                        expert_acc = sycl::fma(static_cast<float>(in_v[3]), qmap[db1 & 0xF] * da, expert_acc);
                        expert_acc = sycl::fma(static_cast<float>(in_v[4]), qmap[db2 >> 4] * da, expert_acc);
                        expert_acc = sycl::fma(static_cast<float>(in_v[5]), qmap[db2 & 0xF] * da, expert_acc);
                        expert_acc = sycl::fma(static_cast<float>(in_v[6]), qmap[db3 >> 4] * da, expert_acc);
                        expert_acc = sycl::fma(static_cast<float>(in_v[7]), qmap[db3 & 0xF] * da, expert_acc);
                    }
                }

                float expert_sum = sycl::reduce_over_group(item.get_sub_group(), expert_acc, sycl::plus<>());
                if (sg_lane == 0 && global_row < total_rows) {
                    down_acc[out_pos] = expert_sum;
                }
            });
    });
}

template <bool UseNested, bool Resident = false, bool FixedNested256 = false>
sycl::event launch_moe_decode_down_to_rank_f32_dev(
    Context& ctx,
    const MoeExpertSlotDev* slots,
    const int* ranks,
    const int* token_ids,
    const bf16* h,
    float* down_acc,
    int num_active_experts,
    int top_k,
    int in_features,
    int out_features,
    int blocksize,
    const float* quant_map,
    const sycl::event* dep_event, const int* resident_slots = nullptr) {
    const int packed_bytes_per_row = in_features / 2;
    const int blocks_per_row = in_features / blocksize;
    constexpr size_t wg_size = 256;
    constexpr size_t sub_group_size = 16;
    constexpr size_t rows_per_group = wg_size / sub_group_size;
    const size_t total_rows = static_cast<size_t>(num_active_experts) * out_features;
    const size_t num_groups = (total_rows + rows_per_group - 1) / rows_per_group;

    return ctx.queue().submit([&](sycl::handler& cgh) {
        if (dep_event && *dep_event != sycl::event{}) {
            cgh.depends_on(*dep_event);
        }
        sycl::local_accessor<float, 1> qmap(sycl::range<1>(16), cgh);

        cgh.parallel_for(
            sycl::nd_range<1>(num_groups * wg_size, wg_size),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                using vec8 = sycl::vec<bf16, 8>;
                const int lid = static_cast<int>(item.get_local_id(0));
                const int sg_id = lid / sub_group_size;
                const int sg_lane = lid % sub_group_size;
                const size_t global_row = item.get_group(0) * rows_per_group + sg_id;
                const int stride = static_cast<int>(sub_group_size) * 4;

                if (lid < 16) {
                    qmap[lid] = quant_map ? quant_map[lid] : kDefaultNf4QuantMap[lid];
                }
                item.barrier(sycl::access::fence_space::local_space);

                float expert_acc = 0.0f;
                if (global_row < total_rows) {
                    const int expert_idx = static_cast<int>(global_row / out_features);
                    const int row = static_cast<int>(global_row % out_features);
                    const int slot_index = Resident ? resident_slots[expert_idx] : expert_idx;
                    // All lanes of this subgroup share the rank. The only
                    // work-group barrier is above this uniform subgroup exit.
                    if constexpr (Resident) { if (slot_index < 0) return; }
                    const auto& slot = slots[slot_index];
                    const int token = token_ids ? token_ids[expert_idx] : 0;
                    const int rank = Resident ? expert_idx : ranks[expert_idx];
                    const bf16* in_expert = h + static_cast<size_t>(expert_idx) * in_features;

                    const size_t byte_base = static_cast<size_t>(row) * packed_bytes_per_row;
                    const size_t block_base = static_cast<size_t>(row) * blocks_per_row;

                    int byte_offset = sg_lane * 4;
                    for (; byte_offset + 3 < packed_bytes_per_row; byte_offset += stride) {
                        const uint32_t d4 = *reinterpret_cast<const uint32_t*>(
                            slot.down_packed + byte_base + byte_offset);
                        const size_t scale_index = block_base + (byte_offset / (blocksize / 2));
                        float da;
                        if (blocksize == 64) {
                            const float da_leader = (sg_lane == 0 || sg_lane == 8)
                                ? load_expert_absmax<UseNested, FixedNested256>(
                                      slot.down_absmax, slot.down_nested, scale_index)
                                : 0.0f;
                            const float da0 = sycl::group_broadcast(
                                item.get_sub_group(), da_leader, 0);
                            const float da8 = sycl::group_broadcast(
                                item.get_sub_group(), da_leader, 8);
                            da = sg_lane < 8 ? da0 : da8;
                        } else {
                            da = load_expert_absmax<UseNested, FixedNested256>(
                                slot.down_absmax, slot.down_nested, scale_index);
                        }
                        const vec8 in_v = *reinterpret_cast<const vec8*>(in_expert + byte_offset * 2);

                        const uint8_t db0 = static_cast<uint8_t>(d4);
                        const uint8_t db1 = static_cast<uint8_t>(d4 >> 8);
                        const uint8_t db2 = static_cast<uint8_t>(d4 >> 16);
                        const uint8_t db3 = static_cast<uint8_t>(d4 >> 24);

                        expert_acc = sycl::fma(static_cast<float>(in_v[0]), qmap[db0 >> 4] * da, expert_acc);
                        expert_acc = sycl::fma(static_cast<float>(in_v[1]), qmap[db0 & 0xF] * da, expert_acc);
                        expert_acc = sycl::fma(static_cast<float>(in_v[2]), qmap[db1 >> 4] * da, expert_acc);
                        expert_acc = sycl::fma(static_cast<float>(in_v[3]), qmap[db1 & 0xF] * da, expert_acc);
                        expert_acc = sycl::fma(static_cast<float>(in_v[4]), qmap[db2 >> 4] * da, expert_acc);
                        expert_acc = sycl::fma(static_cast<float>(in_v[5]), qmap[db2 & 0xF] * da, expert_acc);
                        expert_acc = sycl::fma(static_cast<float>(in_v[6]), qmap[db3 >> 4] * da, expert_acc);
                        expert_acc = sycl::fma(static_cast<float>(in_v[7]), qmap[db3 & 0xF] * da, expert_acc);
                    }
                }

                float expert_sum = sycl::reduce_over_group(item.get_sub_group(), expert_acc, sycl::plus<>());
                if (sg_lane == 0 && global_row < total_rows) {
                    const int expert_idx = static_cast<int>(global_row / out_features);
                    const int row = static_cast<int>(global_row % out_features);
                    const int token = token_ids ? token_ids[expert_idx] : 0;
                    const int rank = Resident ? expert_idx : ranks[expert_idx];
                    const size_t out_pos = (static_cast<size_t>(token) * top_k + rank) * out_features + row;
                    down_acc[out_pos] = expert_sum;
                }
            });
    });
}

} // namespace

sycl::event moe_resident_classify(Context& ctx, const int* ids, const float* weights,
    const int* table, int* selected, int* host_ids, float* host_weights, int* host_selected,
    int top_k, int experts) {
    if (top_k < 1 || top_k > 16) throw std::invalid_argument("Resident top-k bound");
    return ctx.queue().parallel_for(sycl::range<1>(16), [=](sycl::id<1> index) [[sycl::reqd_sub_group_size(16)]] {
        const int rank = index[0];
        if (rank < top_k) {
            const int expert = ids[rank];
            const int slot = expert >= 0 && expert < experts ? table[expert] : -1;
            selected[rank] = slot; host_selected[rank] = slot;
            host_ids[rank] = expert; host_weights[rank] = weights[rank];
        }
    });
}

sycl::event moe_resident_classify_device(Context& ctx, const int* ids,
    const int* table, int* selected, int top_k, int experts) {
    if (top_k < 1 || top_k > 16)
        throw std::invalid_argument("Resident top-k bound");
    return ctx.queue().parallel_for(
        sycl::range<1>(16),
        [=](sycl::id<1> index) [[sycl::reqd_sub_group_size(16)]] {
            const int rank = static_cast<int>(index[0]);
            if (rank < top_k) {
                const int expert = ids[rank];
                selected[rank] =
                    expert >= 0 && expert < experts
                        ? table[expert]
                        : -1;
            }
        });
}

sycl::event moe_resident_gate_up(Context& ctx, const MoeExpertSlotDev* descriptors,
    const int* selected, const bf16* x, bf16* h, int top_k, int hidden, int intermediate, bool nested,
    bool nested_fixed256) {
    if (top_k < 1 || top_k > 16 || hidden % 64 || intermediate % 16)
        throw std::invalid_argument("Resident gate/up shape");
    if (nested) return nested_fixed256 ? launch_moe_decode_gate_up_swiglu_grouped_dev<true,true,true>(ctx,descriptors,nullptr,nullptr,x,h,top_k,hidden,intermediate,64,nullptr,selected)
        : launch_moe_decode_gate_up_swiglu_grouped_dev<true,true,false>(ctx,descriptors,nullptr,nullptr,x,h,top_k,hidden,intermediate,64,nullptr,selected);
    return launch_moe_decode_gate_up_swiglu_grouped_dev<false,true>(ctx,descriptors,nullptr,nullptr,x,h,top_k,hidden,intermediate,64,nullptr,selected);
}

sycl::event moe_resident_down(Context& ctx, const MoeExpertSlotDev* descriptors,
    const int* selected, const bf16* h, float* down, int top_k, int hidden, int intermediate, bool nested,
    bool nested_fixed256) {
    if (top_k < 1 || top_k > 16 || hidden % 16 || intermediate % 64)
        throw std::invalid_argument("Resident down shape");
    if (nested) return nested_fixed256 ? launch_moe_decode_down_to_rank_f32_dev<true,true,true>(ctx,descriptors,nullptr,nullptr,h,down,top_k,top_k,intermediate,hidden,64,nullptr,nullptr,selected)
        : launch_moe_decode_down_to_rank_f32_dev<true,true,false>(ctx,descriptors,nullptr,nullptr,h,down,top_k,top_k,intermediate,hidden,64,nullptr,nullptr,selected);
    return launch_moe_decode_down_to_rank_f32_dev<false,true>(ctx,descriptors,nullptr,nullptr,h,down,top_k,top_k,intermediate,hidden,64,nullptr,nullptr,selected);
}

sycl::event quantize_moe_input_q8_64(Context& ctx, const bf16* x,
    int8_t* xq, float* xs, int hidden) {
    if (hidden <= 0 || hidden % 64 || !x || !xq || !xs)
        throw std::invalid_argument("Resident Q8 input shape or arena");
    return launch_moe_quantize_q8_64(ctx, x, xq, xs, 1, hidden, nullptr);
}

sycl::event moe_resident_gate_up_q8_64(Context& ctx, const MoeExpertSlotDev* descriptors,
    const int* selected, const int8_t* xq, const float* xs, bf16* h,
    int8_t* hq, float* hs, int top_k, int hidden, int intermediate, bool nested,
    bool nested_fixed256) {
    if (top_k < 1 || top_k > 16 || hidden <= 0 || hidden % 64 ||
        intermediate <= 0 || intermediate % 64 || !descriptors || !selected ||
        !xq || !xs || !h || !hq || !hs)
        throw std::invalid_argument("Resident Q8 gate/up shape or arena");
    // A770 provides WG1024. Keep a portable fallback for devices whose
    // physical work-group limit is smaller; it quantizes rounded h separately.
    const size_t max_group = moe_q8_max_work_group_size(ctx);
    if (max_group >= 1024) {
        if (nested) return nested_fixed256 ? launch_moe_resident_gate_up_q8_64<true,1024,true>(ctx, descriptors, selected, xq, xs, h, hq, hs, top_k, hidden, intermediate)
            : launch_moe_resident_gate_up_q8_64<true,1024,false>(ctx, descriptors, selected, xq, xs, h, hq, hs, top_k, hidden, intermediate);
        return launch_moe_resident_gate_up_q8_64<false,1024>(ctx, descriptors, selected, xq, xs, h, hq, hs, top_k, hidden, intermediate);
    }
    if (max_group < 256) throw std::invalid_argument("Resident Q8 gate/up needs work-group size >=256");
    if (nested) { if (nested_fixed256) launch_moe_resident_gate_up_q8_64<true,256,true>(ctx, descriptors, selected, xq, xs, h, hq, hs, top_k, hidden, intermediate);
        else launch_moe_resident_gate_up_q8_64<true,256,false>(ctx, descriptors, selected, xq, xs, h, hq, hs, top_k, hidden, intermediate); }
    else launch_moe_resident_gate_up_q8_64<false,256>(ctx, descriptors, selected, xq, xs, h, hq, hs, top_k, hidden, intermediate);
    return launch_moe_quantize_q8_64(ctx, h, hq, hs, top_k, intermediate, selected);
}

sycl::event moe_resident_down_q8_64(Context& ctx, const MoeExpertSlotDev* descriptors,
    const int* selected, const int8_t* hq, const float* hs, float* down,
    int top_k, int hidden, int intermediate, bool nested, bool nested_fixed256) {
    if (top_k < 1 || top_k > 16 || hidden <= 0 || hidden % 64 ||
        intermediate <= 0 || intermediate % 64 || !descriptors || !selected ||
        !hq || !hs || !down)
        throw std::invalid_argument("Resident Q8 down shape or arena");
    if (nested) return nested_fixed256 ? launch_moe_resident_down_q8_64<true,true>(ctx, descriptors, selected, hq, hs, down, top_k, hidden, intermediate)
        : launch_moe_resident_down_q8_64<true,false>(ctx, descriptors, selected, hq, hs, down, top_k, hidden, intermediate);
    return launch_moe_resident_down_q8_64<false>(ctx, descriptors, selected, hq, hs, down, top_k, hidden, intermediate);
}

sycl::event quantize_moe_input_q8_64_rows(Context& ctx, const bf16* x,
    int8_t* xq, float* xs, int rows, int hidden) {
    if (rows <= 0 || hidden <= 0 || hidden % 64 || !x || !xq || !xs)
        throw std::invalid_argument("Adaptive Q8 input shape or arena");
    return launch_moe_quantize_q8_64(ctx, x, xq, xs, rows, hidden, nullptr);
}

// Adaptive decode Q8 gate/up. Reuses the resident signed-dot kernel with the
// per-rank token offset; descriptor arrays that live in host USM are mirrored
// into kernel by-value arrays exactly like the BF16 grouped path.
sycl::event moe_decode_gate_up_swiglu_grouped_q8(
    Context& ctx,
    const MoeExpertSlotDev* slots,
    const int8_t* xq,
    const float* xs,
    bf16* h,
    int8_t* hq,
    float* hs,
    int num_active_experts,
    int in_features,
    int intermediate_size,
    const int* token_ids,
    const sycl::event* dep_event,
    bool use_nested,
    bool nested_fixed256) {
    if (num_active_experts <= 0) return {};
    if (in_features <= 0 || in_features % 64 || intermediate_size <= 0 ||
        intermediate_size % 64 || !slots || !xq || !xs || !h || !hq || !hs)
        throw std::invalid_argument("Adaptive Q8 gate/up shape or arena");

    bool is_nested = use_nested;
    const auto alloc_type = sycl::get_pointer_type(slots, ctx.queue().get_context());
    const bool is_device = (alloc_type == sycl::usm::alloc::device);
    if (!is_nested && !is_device) {
        is_nested = (slots[0].gate_up_nested.codes != nullptr);
    }

    const size_t max_group = moe_q8_max_work_group_size(ctx);
    if (max_group < 256)
        throw std::invalid_argument("Adaptive Q8 gate/up needs work-group size >=256");
    // WG1024 fuses SwiGLU quantization into the projection; smaller devices
    // write the BF16 boundary first and quantize it in a second pass.
    // AILA_Q4E_GPU_Q8_ADAPTIVE_WG is an opt-in experiment knob: 0 keeps the
    // automatic choice, 256 forces the two-pass WG256 grid.
    static const int wg_override = aila::env::read_int("AILA_Q4E_GPU_Q8_ADAPTIVE_WG", 0);
    const bool fused = wg_override == 0 ? (max_group >= 1024)
                                        : (wg_override >= 1024 && max_group >= 1024);

    auto launch = [&](const auto& descriptor_source, const auto& tokens) -> sycl::event {
        if (fused) {
            if (is_nested) {
                if (nested_fixed256) return launch_moe_resident_gate_up_q8_64<true, 1024, true>(
                    ctx, descriptor_source, nullptr, xq, xs, h, hq, hs, num_active_experts, in_features,
                    intermediate_size, tokens, dep_event);
                return launch_moe_resident_gate_up_q8_64<true, 1024, false>(
                    ctx, descriptor_source, nullptr, xq, xs, h, hq, hs, num_active_experts, in_features,
                    intermediate_size, tokens, dep_event);
            }
            return launch_moe_resident_gate_up_q8_64<false, 1024>(
                ctx, descriptor_source, nullptr, xq, xs, h, hq, hs, num_active_experts, in_features,
                intermediate_size, tokens, dep_event);
        }
        if (is_nested) {
            if (nested_fixed256) launch_moe_resident_gate_up_q8_64<true, 256, true>(
                ctx, descriptor_source, nullptr, xq, xs, h, hq, hs, num_active_experts, in_features,
                intermediate_size, tokens, dep_event);
            else launch_moe_resident_gate_up_q8_64<true, 256, false>(
                ctx, descriptor_source, nullptr, xq, xs, h, hq, hs, num_active_experts, in_features,
                intermediate_size, tokens, dep_event);
        } else {
            launch_moe_resident_gate_up_q8_64<false, 256>(
                ctx, descriptor_source, nullptr, xq, xs, h, hq, hs, num_active_experts, in_features,
                intermediate_size, tokens, dep_event);
        }
        return launch_moe_quantize_q8_64(ctx, h, hq, hs, num_active_experts, intermediate_size, nullptr);
    };

    if (!is_device) {
        if (num_active_experts > 16)
            throw std::invalid_argument("Adaptive Q8 gate/up host descriptor array exceeds 16 experts");
        std::array<MoeExpertSlotDev, 16> slot_ptrs{};
        std::array<int, 16> token_ptrs{};
        for (int i = 0; i < num_active_experts; ++i) {
            slot_ptrs[static_cast<size_t>(i)] = slots[i];
            token_ptrs[static_cast<size_t>(i)] = token_ids ? token_ids[i] : 0;
        }
        return launch(slot_ptrs, token_ptrs);
    }
    return launch(slots, token_ids);
}

sycl::event moe_decode_down_to_rank_f32_q8(
    Context& ctx,
    const MoeExpertSlotDev* slots,
    const int* ranks,
    const int8_t* hq,
    const float* hs,
    float* down_acc,
    int num_active_experts,
    int top_k,
    int in_features,
    int out_features,
    const int* token_ids,
    const sycl::event* dep_event,
    bool use_nested,
    bool nested_fixed256) {
    if (num_active_experts <= 0 || out_features <= 0 || in_features <= 0) return {};
    if (in_features % 64 || out_features % 64 || top_k < 1 || top_k > 16 ||
        !slots || !hq || !hs || !down_acc)
        throw std::invalid_argument("Adaptive Q8 down shape or arena");

    bool is_nested = use_nested;
    const auto alloc_type = sycl::get_pointer_type(slots, ctx.queue().get_context());
    const bool is_device = (alloc_type == sycl::usm::alloc::device);
    if (!is_nested && !is_device) {
        is_nested = (slots[0].down_nested.codes != nullptr);
    }

    auto launch = [&](const auto& descriptor_source, const auto& tokens,
                      const auto& route_ranks) -> sycl::event {
        if (is_nested) {
            if (nested_fixed256) return launch_moe_resident_down_q8_64<true, true>(
                ctx, descriptor_source, nullptr, hq, hs, down_acc, num_active_experts, out_features,
                in_features, tokens, route_ranks, top_k, dep_event);
            return launch_moe_resident_down_q8_64<true, false>(
                ctx, descriptor_source, nullptr, hq, hs, down_acc, num_active_experts, out_features,
                in_features, tokens, route_ranks, top_k, dep_event);
        }
        return launch_moe_resident_down_q8_64<false>(
            ctx, descriptor_source, nullptr, hq, hs, down_acc, num_active_experts, out_features,
            in_features, tokens, route_ranks, top_k, dep_event);
    };

    if (!ranks)
        throw std::invalid_argument("Adaptive Q8 down needs the route rank map");
    if (!is_device) {
        if (num_active_experts > 16)
            throw std::invalid_argument("Adaptive Q8 down host descriptor array exceeds 16 experts");
        std::array<MoeExpertSlotDev, 16> slot_ptrs{};
        std::array<int, 16> token_ptrs{};
        std::array<int, 16> rank_ptrs{};
        for (int i = 0; i < num_active_experts; ++i) {
            slot_ptrs[static_cast<size_t>(i)] = slots[i];
            token_ptrs[static_cast<size_t>(i)] = token_ids ? token_ids[i] : 0;
            rank_ptrs[static_cast<size_t>(i)] = ranks[i];
        }
        return launch(slot_ptrs, token_ptrs, rank_ptrs);
    }
    return launch(slots, token_ids, ranks);
}

sycl::event moe_decode_gate_up_swiglu_grouped(
    Context& ctx,
    const MoeExpertSlotDev* slots,
    const float* quant_map,
    const bf16* x,
    bf16* h,
    int num_active_experts,
    int in_features,
    int intermediate_size,
    int blocksize,
    const sycl::event* dep_event,
    const int* token_ids,
    bool use_nested,
    bool nested_fixed256) {
    if (num_active_experts <= 0) return {};

    bool is_nested = use_nested;
    const bool host_descriptors = nested_fixed256 && num_active_experts <= 16;
    const bool is_device = !host_descriptors &&
        (sycl::get_pointer_type(slots, ctx.queue().get_context()) == sycl::usm::alloc::device);
    if (!is_nested && slots != nullptr && !is_device) {
        is_nested = (slots[0].gate_up_nested.codes != nullptr);
    }

    if (!is_device && num_active_experts <= 16) {
        std::array<MoeExpertSlotDev, 16> slot_ptrs{};
        std::array<int, 16> token_ptrs{};
        for (int i = 0; i < num_active_experts; ++i) {
            slot_ptrs[static_cast<size_t>(i)] = slots[i];
            token_ptrs[static_cast<size_t>(i)] = token_ids ? token_ids[i] : 0;
        }

        if (is_nested) {
            if (nested_fixed256) return launch_moe_decode_gate_up_swiglu_grouped<true, true>(
                ctx, slot_ptrs, token_ptrs, quant_map, x, h, num_active_experts,
                in_features, intermediate_size, blocksize, dep_event);
            return launch_moe_decode_gate_up_swiglu_grouped<true, false>(
                ctx, slot_ptrs, token_ptrs, quant_map, x, h, num_active_experts,
                in_features, intermediate_size, blocksize, dep_event);
        }
        return launch_moe_decode_gate_up_swiglu_grouped<false>(
            ctx, slot_ptrs, token_ptrs, quant_map, x, h, num_active_experts,
            in_features, intermediate_size, blocksize, dep_event);
    }

    if (is_nested) {
        if (nested_fixed256) return launch_moe_decode_gate_up_swiglu_grouped_dev<true, false, true>(
            ctx, slots, token_ids, quant_map, x, h, num_active_experts,
            in_features, intermediate_size, blocksize, dep_event);
        return launch_moe_decode_gate_up_swiglu_grouped_dev<true, false, false>(
            ctx, slots, token_ids, quant_map, x, h, num_active_experts,
            in_features, intermediate_size, blocksize, dep_event);
    }
    return launch_moe_decode_gate_up_swiglu_grouped_dev<false>(
        ctx, slots, token_ids, quant_map, x, h, num_active_experts,
        in_features, intermediate_size, blocksize, dep_event);
}

sycl::event moe_decode_down_weighted_accumulate(
    Context& ctx,
    const MoeExpertSlotDev* slots,
    const float* quant_map,
    const float* weights,
    const bf16* h,
    float* acc_f32,
    bf16* out_bf16,
    int num_active_experts,
    int in_features,
    int out_features,
    int blocksize,
    const bf16* shared_out,
    const bf16* shared_gate,
    bool nested_fixed256) {
    if (num_active_experts <= 0) return {};

    std::array<MoeExpertSlotDev, 16> slot_ptrs{};
    std::array<float, 16> weight_ptrs{};
    const int k_capped = std::min(num_active_experts, 16);
    for (int i = 0; i < k_capped; ++i) {
        slot_ptrs[static_cast<size_t>(i)] = slots[i];
        weight_ptrs[static_cast<size_t>(i)] = weights[i];
    }

    if (slots[0].down_nested.codes != nullptr) {
        if (nested_fixed256) return launch_moe_decode_down_weighted_accumulate<true, true>(
            ctx, slot_ptrs, weight_ptrs, quant_map, h, acc_f32, out_bf16,
            num_active_experts, in_features, out_features, blocksize,
            shared_out, shared_gate);
        return launch_moe_decode_down_weighted_accumulate<true, false>(
            ctx, slot_ptrs, weight_ptrs, quant_map, h, acc_f32, out_bf16,
            num_active_experts, in_features, out_features, blocksize,
            shared_out, shared_gate);
    }
    return launch_moe_decode_down_weighted_accumulate<false>(
        ctx, slot_ptrs, weight_ptrs, quant_map, h, acc_f32, out_bf16,
        num_active_experts, in_features, out_features, blocksize,
        shared_out, shared_gate);
}

sycl::event moe_decode_down_to_rank_f32(
    Context& ctx,
    const MoeExpertSlotDev* slots,
    const int* ranks,
    const bf16* h,
    float* down_acc,
    int num_active_experts,
    int top_k,
    int in_features,
    int out_features,
    int blocksize,
    const int* token_ids,
    const float* quant_map,
    const sycl::event* dep_event,
    bool use_nested,
    bool nested_fixed256) {
    if (num_active_experts <= 0 || out_features <= 0 || in_features <= 0) return {};

    bool is_nested = use_nested;
    const bool host_descriptors = nested_fixed256 && num_active_experts <= 16;
    const bool is_device = !host_descriptors &&
        (sycl::get_pointer_type(slots, ctx.queue().get_context()) == sycl::usm::alloc::device);
    if (!is_nested && slots != nullptr && !is_device) {
        is_nested = (slots[0].down_nested.codes != nullptr);
    }

    if (!is_device && num_active_experts <= 16) {
        std::array<MoeExpertSlotDev, 16> slot_ptrs{};
        std::array<int, 16> rank_ptrs{};
        std::array<int, 16> token_ptrs{};
        const int k_capped = std::min(num_active_experts, 16);
        for (int i = 0; i < k_capped; ++i) {
            slot_ptrs[static_cast<size_t>(i)] = slots[i];
            rank_ptrs[static_cast<size_t>(i)] = ranks[i];
            token_ptrs[static_cast<size_t>(i)] = token_ids ? token_ids[i] : 0;
        }

        if (is_nested) {
            if (nested_fixed256) return launch_moe_decode_down_to_rank_f32<true, true>(
                ctx, slot_ptrs, rank_ptrs, token_ptrs, h, down_acc,
                num_active_experts, top_k, in_features, out_features, blocksize,
                quant_map, dep_event);
            return launch_moe_decode_down_to_rank_f32<true, false>(
                ctx, slot_ptrs, rank_ptrs, token_ptrs, h, down_acc,
                num_active_experts, top_k, in_features, out_features, blocksize,
                quant_map, dep_event);
        }
        return launch_moe_decode_down_to_rank_f32<false>(
            ctx, slot_ptrs, rank_ptrs, token_ptrs, h, down_acc,
            num_active_experts, top_k, in_features, out_features, blocksize,
            quant_map, dep_event);
    }

    if (is_nested) {
        if (nested_fixed256) return launch_moe_decode_down_to_rank_f32_dev<true, false, true>(
            ctx, slots, ranks, token_ids, h, down_acc,
            num_active_experts, top_k, in_features, out_features, blocksize,
            quant_map, dep_event);
        return launch_moe_decode_down_to_rank_f32_dev<true, false, false>(
            ctx, slots, ranks, token_ids, h, down_acc,
            num_active_experts, top_k, in_features, out_features, blocksize,
            quant_map, dep_event);
    }
    return launch_moe_decode_down_to_rank_f32_dev<false>(
        ctx, slots, ranks, token_ids, h, down_acc,
        num_active_experts, top_k, in_features, out_features, blocksize,
        quant_map, dep_event);
}

sycl::event moe_ordered_accumulate_down_rows(
    Context& ctx,
    const float* down_acc,
    const float* weights,
    bf16* y,
    int tokens,
    int top_k,
    int out_features,
    const bf16* shared_out,
    const bf16* shared_gate,
    const sycl::event* dep_event,
    const void* cpu_result_packet) {
    if (cpu_result_packet && (tokens != 1 || top_k > 16)) {
        throw std::invalid_argument("CPU result packet requires one token and at most 16 ranks");
    }
    if (tokens <= 0 || out_features <= 0) return {};
    if (cpu_result_packet == nullptr && (out_features % 4 == 0)) {
        const size_t vecs_per_row = static_cast<size_t>(out_features) / 4;
        constexpr size_t wg_col = 64;
        const size_t padded_cols = ((vecs_per_row + wg_col - 1) / wg_col) * wg_col;
        return ctx.queue().submit([&](sycl::handler& cgh) {
            if (dep_event && *dep_event != sycl::event{}) {
                cgh.depends_on(*dep_event);
            }
            cgh.parallel_for(
                sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(tokens), padded_cols),
                                  sycl::range<2>(1, wg_col)),
                [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(16)]] {
                    const int token = static_cast<int>(item.get_global_id(0));
                    const size_t c4 = item.get_global_id(1);
                    if (c4 >= vecs_per_row) return;
                    const size_t row0 = c4 * 4;
                    const size_t token_base = static_cast<size_t>(token) * top_k;
                    sycl::vec<float, 4> total_val(0.0f);
                    for (int k = 0; k < top_k; ++k) {
                        const float w_exp = weights[token_base + k];
                        const sycl::vec<float, 4> v =
                            *reinterpret_cast<const sycl::vec<float, 4>*>(
                                down_acc + (token_base + k) * static_cast<size_t>(out_features) + row0);
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            total_val[j] += w_exp * v[j];
                        }
                    }
                    const size_t y_off = static_cast<size_t>(token) * static_cast<size_t>(out_features) + row0;
                    sycl::vec<bf16, 4> out4;
                    if (shared_out && shared_gate) {
                        const float gate = static_cast<float>(shared_gate[token]);
                        const float gate_act = 1.0f / (1.0f + sycl::native::exp(-gate));
                        const sycl::vec<bf16, 4> sh4 =
                            *reinterpret_cast<const sycl::vec<bf16, 4>*>(shared_out + y_off);
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const bf16 routed = bf16(total_val[j]);
                            out4[j] = bf16(static_cast<float>(routed) +
                                           gate_act * static_cast<float>(sh4[j]));
                        }
                    } else {
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            out4[j] = bf16(total_val[j]);
                        }
                    }
                    *reinterpret_cast<sycl::vec<bf16, 4>*>(y + y_off) = out4;
                });
        });
    }
    constexpr size_t wg_size = 256;
    const size_t total_elements = static_cast<size_t>(tokens) * out_features;
    const size_t num_wgs = (total_elements + wg_size - 1) / wg_size;
    const auto* cpu_ranks = static_cast<const int*>(cpu_result_packet);
    const auto* cpu_down = cpu_ranks ? reinterpret_cast<const float*>(cpu_ranks + 16) : nullptr;

    return ctx.queue().submit([&](sycl::handler& cgh) {
        if (dep_event && *dep_event != sycl::event{}) {
            cgh.depends_on(*dep_event);
        }
        cgh.parallel_for(
            sycl::nd_range<1>(num_wgs * wg_size, wg_size),
            [=](sycl::nd_item<1> item) {
                const size_t gid = item.get_global_id(0);
                if (gid < total_elements) {
                    const int token = static_cast<int>(gid / out_features);
                    const int row = static_cast<int>(gid % out_features);

                    float total_val = 0.0f;
                    const size_t token_base = static_cast<size_t>(token) * top_k;
                    for (int k = 0; k < top_k; ++k) {
                        const float w_exp = weights[token_base + k];
                        const int cpu_row = cpu_ranks ? cpu_ranks[k] : -1;
                        const float val = cpu_row >= 0 ? cpu_down[size_t(cpu_row) * out_features + row]
                                                       : down_acc[(token_base + k) * out_features + row];
                        total_val += w_exp * val;
                    }

                    const bf16 routed = bf16(total_val);
                    if (shared_out && shared_gate) {
                        const float gate = static_cast<float>(shared_gate[token]);
                        const float gate_act = 1.0f / (1.0f + sycl::native::exp(-gate));
                        y[gid] = bf16(static_cast<float>(routed) +
                                      gate_act * static_cast<float>(shared_out[gid]));
                    } else {
                        y[gid] = routed;
                    }
                }
            });
    });
}

sycl::event moe_ordered_accumulate_cpu_host_rows(
    Context& ctx, const float* down_acc, const float* weights, bf16* y,
    int tokens, int top_k, int out_features, const MoeCpuHostDownRows& cpu_host_rows,
    const bf16* shared_out, const bf16* shared_gate, const sycl::event* dep_event) {
    if (tokens != 1 || top_k <= 0 || top_k > 16 || out_features <= 0 ||
        !cpu_host_rows.values || cpu_host_rows.rows <= 0 || cpu_host_rows.rows > 16)
        throw std::invalid_argument("CPU host rows require one token and at most 16 ranks");
    if (!cpu_host_rows.has_host_weights && !weights)
        throw std::invalid_argument("CPU host rows need host or device route weights");
    for (int k = 0; k < top_k; ++k)
        if (cpu_host_rows.rank_to_row[k] < -1 || cpu_host_rows.rank_to_row[k] >= cpu_host_rows.rows)
            throw std::invalid_argument("CPU host row mapping is out of range");
    const MoeCpuHostDownRows host_rows = cpu_host_rows;
    const bool vec4_aligned = (out_features % 4 == 0) &&
        (reinterpret_cast<uintptr_t>(host_rows.values) % 16 == 0) &&
        (reinterpret_cast<uintptr_t>(down_acc) % 16 == 0) &&
        (reinterpret_cast<uintptr_t>(y) % 8 == 0) &&
        (shared_out == nullptr || reinterpret_cast<uintptr_t>(shared_out) % 8 == 0);
    if (vec4_aligned) {
        const size_t vecs_per_row = static_cast<size_t>(out_features) / 4;
        constexpr size_t wg_col = 64;
        const size_t padded_cols = ((vecs_per_row + wg_col - 1) / wg_col) * wg_col;
        return ctx.queue().submit([&](sycl::handler& cgh) {
            if (dep_event && *dep_event != sycl::event{}) cgh.depends_on(*dep_event);
            cgh.parallel_for(
                sycl::nd_range<2>(sycl::range<2>(1, padded_cols),
                                  sycl::range<2>(1, wg_col)),
                [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(16)]] {
                    const size_t c4 = item.get_global_id(1);
                    if (c4 >= vecs_per_row) return;
                    const size_t row0 = c4 * 4;
                    sycl::vec<float, 4> total_val(0.0f);
                    for (int k = 0; k < top_k; ++k) {
                        const float w_exp = host_rows.has_host_weights
                            ? host_rows.host_weights[k] : weights[k];
                        const int cpu_row = host_rows.rank_to_row[k];
                        const float* src = cpu_row >= 0
                            ? host_rows.values + size_t(cpu_row) * out_features + row0
                            : down_acc + size_t(k) * out_features + row0;
                        const sycl::vec<float, 4> v =
                            *reinterpret_cast<const sycl::vec<float, 4>*>(src);
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            total_val[j] += w_exp * v[j];
                        }
                    }
                    sycl::vec<bf16, 4> out4;
                    if (shared_out && shared_gate) {
                        const float gate = static_cast<float>(shared_gate[0]);
                        const float gate_act = 1.0f / (1.0f + sycl::native::exp(-gate));
                        const sycl::vec<bf16, 4> sh4 =
                            *reinterpret_cast<const sycl::vec<bf16, 4>*>(shared_out + row0);
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const bf16 routed = bf16(total_val[j]);
                            out4[j] = bf16(static_cast<float>(routed) +
                                           gate_act * static_cast<float>(sh4[j]));
                        }
                    } else {
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            out4[j] = bf16(total_val[j]);
                        }
                    }
                    *reinterpret_cast<sycl::vec<bf16, 4>*>(y + row0) = out4;
                });
        });
    }
    constexpr size_t wg_size = 256;
    const size_t num_wgs = (static_cast<size_t>(out_features) + wg_size - 1) / wg_size;
    return ctx.queue().submit([&](sycl::handler& cgh) {
        if (dep_event && *dep_event != sycl::event{}) cgh.depends_on(*dep_event);
        cgh.parallel_for(sycl::nd_range<1>(num_wgs * wg_size, wg_size),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const size_t row = item.get_global_id(0);
                if (row >= static_cast<size_t>(out_features)) return;
                float total_val = 0.0f;
                for (int k = 0; k < top_k; ++k) {
                    const float w_exp = host_rows.has_host_weights
                        ? host_rows.host_weights[k] : weights[k];
                    const int cpu_row = host_rows.rank_to_row[k];
                    const float val = cpu_row >= 0 ? host_rows.values[size_t(cpu_row) * out_features + row]
                                                   : down_acc[size_t(k) * out_features + row];
                    total_val += w_exp * val;
                }
                const bf16 routed = bf16(total_val);
                if (shared_out && shared_gate) {
                    const float gate = static_cast<float>(shared_gate[0]);
                    const float gate_act = 1.0f / (1.0f + sycl::native::exp(-gate));
                    y[row] = bf16(static_cast<float>(routed) +
                                  gate_act * static_cast<float>(shared_out[row]));
                } else y[row] = routed;
            });
    });
}

sycl::event moe_ordered_accumulate_cpu_host_rows_batch(
    Context& ctx, const float* down_acc, bf16* y,
    int tokens, int top_k, int out_features, const MoeCpuHostDownRows* cpu_host_rows,
    const bf16* shared_out, const bf16* shared_gate, const sycl::event* dep_event) {
    if (tokens < 1 || tokens > 4 || top_k <= 0 || top_k > 16 || out_features <= 0 || !cpu_host_rows)
        throw std::invalid_argument("CPU host rows batch requires 1..4 tokens and at most 16 ranks");
    if (tokens == 1) {
        return moe_ordered_accumulate_cpu_host_rows(
            ctx, down_acc, nullptr, y, 1, top_k, out_features, cpu_host_rows[0],
            shared_out, shared_gate, dep_event);
    }
    std::array<MoeCpuHostDownRows, 4> rows_pack{};
    bool vec4_aligned = (out_features % 4 == 0) &&
        (reinterpret_cast<uintptr_t>(down_acc) % 16 == 0) &&
        (reinterpret_cast<uintptr_t>(y) % 8 == 0) &&
        (shared_out == nullptr || reinterpret_cast<uintptr_t>(shared_out) % 8 == 0);
    for (int t = 0; t < tokens; ++t) {
        const auto& hr = cpu_host_rows[t];
        if (!hr.values || hr.rows <= 0 || hr.rows > 16 || !hr.has_host_weights)
            throw std::invalid_argument("CPU host rows batch entry invalid");
        for (int k = 0; k < top_k; ++k)
            if (hr.rank_to_row[k] < -1 || hr.rank_to_row[k] >= hr.rows)
                throw std::invalid_argument("CPU host row mapping is out of range");
        rows_pack[static_cast<size_t>(t)] = hr;
        vec4_aligned = vec4_aligned && (reinterpret_cast<uintptr_t>(hr.values) % 16 == 0);
    }
    if (vec4_aligned) {
        const size_t vecs_per_row = static_cast<size_t>(out_features) / 4;
        constexpr size_t wg_col = 64;
        const size_t padded_cols = ((vecs_per_row + wg_col - 1) / wg_col) * wg_col;
        return ctx.queue().submit([&](sycl::handler& cgh) {
            if (dep_event && *dep_event != sycl::event{}) cgh.depends_on(*dep_event);
            cgh.parallel_for(
                sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(tokens), padded_cols),
                                  sycl::range<2>(1, wg_col)),
                [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(16)]] {
                    const size_t t = item.get_global_id(0);
                    const size_t c4 = item.get_global_id(1);
                    if (t >= static_cast<size_t>(tokens) || c4 >= vecs_per_row) return;
                    const auto& host_rows = rows_pack[t];
                    const float* row_down = down_acc + t * static_cast<size_t>(top_k) * out_features;
                    bf16* y_t = y + t * static_cast<size_t>(out_features);
                    const size_t row0 = c4 * 4;
                    sycl::vec<float, 4> total_val(0.0f);
                    for (int k = 0; k < top_k; ++k) {
                        const float w_exp = host_rows.host_weights[k];
                        const int cpu_row = host_rows.rank_to_row[k];
                        const float* src = cpu_row >= 0
                            ? host_rows.values + size_t(cpu_row) * out_features + row0
                            : row_down + size_t(k) * out_features + row0;
                        const sycl::vec<float, 4> v =
                            *reinterpret_cast<const sycl::vec<float, 4>*>(src);
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            total_val[j] += w_exp * v[j];
                        }
                    }
                    sycl::vec<bf16, 4> out4;
                    if (shared_out && shared_gate) {
                        const float gate = static_cast<float>(shared_gate[t]);
                        const float gate_act = 1.0f / (1.0f + sycl::native::exp(-gate));
                        const sycl::vec<bf16, 4> sh4 =
                            *reinterpret_cast<const sycl::vec<bf16, 4>*>(
                                shared_out + t * static_cast<size_t>(out_features) + row0);
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const bf16 routed = bf16(total_val[j]);
                            out4[j] = bf16(static_cast<float>(routed) +
                                           gate_act * static_cast<float>(sh4[j]));
                        }
                    } else {
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            out4[j] = bf16(total_val[j]);
                        }
                    }
                    *reinterpret_cast<sycl::vec<bf16, 4>*>(y_t + row0) = out4;
                });
        });
    }
    constexpr size_t wg_size = 256;
    const size_t num_wgs = (static_cast<size_t>(out_features) + wg_size - 1) / wg_size;
    return ctx.queue().submit([&](sycl::handler& cgh) {
        if (dep_event && *dep_event != sycl::event{}) cgh.depends_on(*dep_event);
        cgh.parallel_for(sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(tokens), num_wgs * wg_size),
                                           sycl::range<2>(1, wg_size)),
            [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(16)]] {
                const size_t t = item.get_global_id(0);
                const size_t row = item.get_global_id(1);
                if (t >= static_cast<size_t>(tokens) || row >= static_cast<size_t>(out_features)) return;
                const auto& host_rows = rows_pack[t];
                const float* row_down = down_acc + t * static_cast<size_t>(top_k) * out_features;
                bf16* y_t = y + t * static_cast<size_t>(out_features);
                float total_val = 0.0f;
                for (int k = 0; k < top_k; ++k) {
                    const float w_exp = host_rows.host_weights[k];
                    const int cpu_row = host_rows.rank_to_row[k];
                    const float val = cpu_row >= 0 ? host_rows.values[size_t(cpu_row) * out_features + row]
                                                   : row_down[size_t(k) * out_features + row];
                    total_val += w_exp * val;
                }
                const bf16 routed = bf16(total_val);
                if (shared_out && shared_gate) {
                    const float gate = static_cast<float>(shared_gate[t]);
                    const float gate_act = 1.0f / (1.0f + sycl::native::exp(-gate));
                    y_t[row] = bf16(static_cast<float>(routed) +
                                    gate_act * static_cast<float>(shared_out[t * static_cast<size_t>(out_features) + row]));
                } else y_t[row] = routed;
            });
    });
}

} // namespace ops
