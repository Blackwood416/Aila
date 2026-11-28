#include "MoeExpertOps.hpp"
#include "MoeExpertOpsInternal.hpp"
#include <sycl/ext/intel/math.hpp>
#include <type_traits>
#include "utils/EnvUtils.hpp"

namespace ops {

using moe_detail::kDefaultNf4QuantMap;
using moe_detail::load_expert_absmax;

namespace {

template <bool UseNested, bool FixedNested256 = false>
sycl::event launch_moe_prefill_gate_up_rows(
    Context& ctx,
    const MoeExpertSlotDev* slots,
    const float* quant_map,
    const bf16* x,
    bf16* h,
    int tokens,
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
    const size_t total_rows = static_cast<size_t>(tokens) * num_active_experts * intermediate_size;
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
                    const size_t expert_intermediate = static_cast<size_t>(num_active_experts) * intermediate_size;
                    const int token = static_cast<int>(global_row / expert_intermediate);
                    const size_t rem = global_row % expert_intermediate;
                    const int expert_idx = static_cast<int>(rem / intermediate_size);
                    const int row = static_cast<int>(rem % intermediate_size);

                    const auto& slot = slots[static_cast<size_t>(token) * num_active_experts + expert_idx];
                    const bf16* x_token = x + static_cast<size_t>(token) * in_features;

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
                        const vec8 in_v = *reinterpret_cast<const vec8*>(x_token + byte_offset * 2);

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
sycl::event launch_moe_prefill_down_rows(
    Context& ctx,
    const MoeExpertSlotDev* slots,
    const float* weights,
    const float* quant_map,
    const bf16* h,
    bf16* y,
    int tokens,
    int num_active_experts,
    int in_features,
    int out_features,
    int blocksize,
    const bf16* shared_out = nullptr,
    const bf16* shared_gate = nullptr,
    const sycl::event* dep_event = nullptr) {
    const int packed_bytes_per_row = in_features / 2;
    const int blocks_per_row = in_features / blocksize;
    constexpr size_t wg_size = 256;
    constexpr size_t sub_group_size = 16;
    constexpr size_t rows_per_group = wg_size / sub_group_size;
    const size_t total_rows = static_cast<size_t>(tokens) * out_features;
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

                float total_val = 0.0f;
                if (global_row < total_rows) {
                    const int token = static_cast<int>(global_row / out_features);
                    const size_t row = global_row % out_features;
                    const size_t byte_base = row * packed_bytes_per_row;
                    const size_t block_base = row * blocks_per_row;
                    const size_t token_expert_base = static_cast<size_t>(token) * num_active_experts;
                    const bf16* h_token = h + token_expert_base * in_features;

                    float exp_weights[16];
                    const int k_capped = std::min(num_active_experts, 16);
                    for (int e = 0; e < k_capped; ++e) {
                        exp_weights[e] = weights[token_expert_base + e];
                    }

                    for (int e = 0; e < num_active_experts; ++e) {
                        const float w_exp = (e < 16) ? exp_weights[e] : weights[token_expert_base + e];
                        if (w_exp == 0.0f) continue;

                        const auto& slot = slots[token_expert_base + e];
                        const bf16* in_expert = h_token + static_cast<size_t>(e) * in_features;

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

                if (sg_lane == 0 && global_row < total_rows) {
                    const int token = static_cast<int>(global_row / out_features);
                    const bf16 routed = bf16(total_val);
                    if (shared_out && shared_gate) {
                        const float gate = static_cast<float>(shared_gate[token]);
                        const float gate_act = 1.0f / (1.0f + sycl::native::exp(-gate));
                        y[global_row] = bf16(static_cast<float>(routed) +
                                             gate_act * static_cast<float>(shared_out[global_row]));
                    } else {
                        y[global_row] = routed;
                    }
                }
            });
    });
}

// ---------------------------------------------------------------------------
// P9 / AILA_Q4E_PREFILL_ACT_SLM: activation-row staging in SLM.
//
// Every expert-major prefill kernel below maps one 16-lane sub-group to one
// output row, and the 16 sub-groups of a work-group walk 16 consecutive rows.
// The per-activation row count (intermediate_size for gate/up, out_features
// for down) is a multiple of 16 in every production shape, so all 16
// sub-groups of a work-group belong to the same activation, yet each of them
// re-reads that whole activation row from global/L1. With this flag the work
// group stages its activation row(s) once in SLM and every sub-group then
// reads the same element offsets from SLM.
//
// The staged bytes, every consumer index and every FMA/reduce order are
// unchanged, so the kernels stay bit-exact; only the memory space of the
// activation loads changes. Default 0 keeps the historical global reads.
// ---------------------------------------------------------------------------
constexpr int kQ4eActSlmMaxBytes = 32 * 1024; // >32 KB/WG costs residency [A770]
bool q4e_prefill_act_slm_enabled() {
    static const bool enabled = aila::env::read_flag("AILA_Q4E_PREFILL_ACT_SLM", false);
    return enabled;
}
// rows_per_group == wg_size / sub_group_size == 16 in all of these kernels.
// The staging is only valid when one work-group serves one activation (or one
// quad of activations), which needs features_per_act % rows_per_group == 0;
// the cooperative vec8 copy needs in_features % 8 == 0.
bool q4e_act_slm_shape_ok(int in_features, int features_per_act, int acts_per_wg) {
    if (in_features <= 0 || features_per_act <= 0) return false;
    if ((in_features % 8) != 0) return false;
    if ((features_per_act % 16) != 0) return false;
    const int tile_bytes = acts_per_wg * in_features * static_cast<int>(sizeof(bf16));
    return tile_bytes <= kQ4eActSlmMaxBytes;
}

template <bool UseNested, bool FixedNested256 = false, bool ActSlm = false>
sycl::event launch_moe_expert_major_prefill_gate_up(
    Context& ctx,
    const MoeExpertSlotDev* slots,
    const int* token_ids,
    const int* ranks,
    const float* quant_map,
    const bf16* x,
    bf16* h,
    int total_acts,
    int top_k,
    int in_features,
    int intermediate_size,
    int blocksize,
    const sycl::event* dep_event = nullptr) {
    const int packed_bytes_per_row = in_features / 2;
    const int blocks_per_row = in_features / blocksize;
    constexpr size_t wg_size = 256;
    constexpr size_t sub_group_size = 16;
    constexpr size_t rows_per_group = wg_size / sub_group_size;
    const size_t total_rows = static_cast<size_t>(total_acts) * intermediate_size;
    const size_t num_groups = (total_rows + rows_per_group - 1) / rows_per_group;

    return ctx.queue().submit([&](sycl::handler& cgh) {
        if (dep_event && *dep_event != sycl::event{}) {
            cgh.depends_on(*dep_event);
        }
        sycl::local_accessor<float, 1> qmap(sycl::range<1>(16), cgh);
        // P9: this work-group's activation row, staged once for all 16 sub-groups.
        sycl::local_accessor<bf16, 1> x_slm(
            sycl::range<1>(ActSlm ? in_features : 1), cgh);

        cgh.parallel_for(
            sycl::nd_range<1>(num_groups * wg_size, wg_size),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                using vec8 = sycl::vec<bf16, 8>;
                const int lid = static_cast<int>(item.get_local_id(0));
                const int sg_id = lid / sub_group_size;
                const int sg_lane = lid % sub_group_size;
                const size_t global_row = item.get_group(0) * rows_per_group + sg_id;
                const size_t wg_base_row = item.get_group(0) * rows_per_group; // uniform
                const bool wg_active = wg_base_row < total_rows;               // uniform
                const int stride = static_cast<int>(sub_group_size) * 4;

                if (lid < 16) {
                    qmap[lid] = quant_map ? quant_map[lid] : kDefaultNf4QuantMap[lid];
                }
                bf16* const x_slm_ptr = x_slm.get_multi_ptr<sycl::access::decorated::no>().get();
                if constexpr (ActSlm) {
                    // Every lane of this work-group consumes act_idx =
                    // wg_base_row / intermediate_size: the dispatcher only enables
                    // this path when intermediate_size % rows_per_group == 0, so no
                    // work-group straddles two activations.
                    if (wg_active) {
                        const int act_idx = static_cast<int>(wg_base_row / intermediate_size);
                        const bf16* src = x + static_cast<size_t>(token_ids[act_idx]) * in_features;
                        for (int e = lid * 8; e < in_features;
                             e += static_cast<int>(wg_size) * 8) {
                            *reinterpret_cast<vec8*>(x_slm_ptr + e) =
                                *reinterpret_cast<const vec8*>(src + e);
                        }
                    }
                }
                item.barrier(sycl::access::fence_space::local_space);

                float gate_acc = 0.0f;
                float up_acc = 0.0f;
                if (global_row < total_rows) {
                    const int act_idx = static_cast<int>(global_row / intermediate_size);
                    const int row = static_cast<int>(global_row % intermediate_size);

                    const auto& slot = slots[act_idx];
                    const int token = token_ids[act_idx];
                    const bf16* x_token = x + static_cast<size_t>(token) * in_features;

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
                        vec8 in_v;
                        if constexpr (ActSlm) {
                            in_v = *reinterpret_cast<const vec8*>(x_slm_ptr + byte_offset * 2);
                        } else {
                            in_v = *reinterpret_cast<const vec8*>(x_token + byte_offset * 2);
                        }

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
                    const int act_idx = static_cast<int>(global_row / intermediate_size);
                    const int row = static_cast<int>(global_row % intermediate_size);
                    const int token = token_ids[act_idx];
                    const int rank = ranks[act_idx];
                    const float silu_gate = gate_sum / (1.0f + sycl::native::exp(-gate_sum));
                    const size_t out_pos = (static_cast<size_t>(token) * top_k + rank) * intermediate_size + row;
                    h[out_pos] = bf16(silu_gate * up_sum);
                }
            });
    });
}

template <bool UseNested, bool Compact = false, bool FixedNested256 = false, bool ActSlm = false>
sycl::event launch_moe_expert_major_prefill_down(
    Context& ctx,
    const MoeExpertSlotDev* slots,
    const int* token_ids,
    const int* ranks,
    const float* quant_map,
    const bf16* h,
    float* down_acc,
    int total_acts,
    int top_k,
    int in_features,
    int out_features,
    int blocksize,
    const sycl::event* dep_event = nullptr) {
    const int packed_bytes_per_row = in_features / 2;
    const int blocks_per_row = in_features / blocksize;
    constexpr size_t wg_size = 256;
    constexpr size_t sub_group_size = 16;
    constexpr size_t rows_per_group = wg_size / sub_group_size;
    const size_t total_rows = static_cast<size_t>(total_acts) * out_features;
    const size_t num_groups = (total_rows + rows_per_group - 1) / rows_per_group;

    return ctx.queue().submit([&](sycl::handler& cgh) {
        if (dep_event && *dep_event != sycl::event{}) {
            cgh.depends_on(*dep_event);
        }
        sycl::local_accessor<float, 1> qmap(sycl::range<1>(16), cgh);
        // P9: this work-group's h row, staged once for all 16 sub-groups.
        sycl::local_accessor<bf16, 1> x_slm(
            sycl::range<1>(ActSlm ? in_features : 1), cgh);

        cgh.parallel_for(
            sycl::nd_range<1>(num_groups * wg_size, wg_size),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                using vec8 = sycl::vec<bf16, 8>;
                const int lid = static_cast<int>(item.get_local_id(0));
                const int sg_id = lid / sub_group_size;
                const int sg_lane = lid % sub_group_size;
                const size_t global_row = item.get_group(0) * rows_per_group + sg_id;
                const size_t wg_base_row = item.get_group(0) * rows_per_group; // uniform
                const bool wg_active = wg_base_row < total_rows;               // uniform
                const int stride = static_cast<int>(sub_group_size) * 4;

                if (lid < 16) {
                    qmap[lid] = quant_map ? quant_map[lid] : kDefaultNf4QuantMap[lid];
                }
                bf16* const x_slm_ptr = x_slm.get_multi_ptr<sycl::access::decorated::no>().get();
                if constexpr (ActSlm) {
                    // Every lane of this work-group consumes act_idx =
                    // wg_base_row / out_features: the dispatcher only enables this
                    // path when out_features % rows_per_group == 0, so no work-group
                    // straddles two activations.
                    if (wg_active) {
                        const int act_idx = static_cast<int>(wg_base_row / out_features);
                        const int act_token = token_ids[act_idx];
                        const int act_rank = ranks[act_idx];
                        const bf16* src = h +
                            (static_cast<size_t>(act_token) * top_k + act_rank) * in_features;
                        for (int e = lid * 8; e < in_features;
                             e += static_cast<int>(wg_size) * 8) {
                            *reinterpret_cast<vec8*>(x_slm_ptr + e) =
                                *reinterpret_cast<const vec8*>(src + e);
                        }
                    }
                }
                item.barrier(sycl::access::fence_space::local_space);

                float expert_acc = 0.0f;
                if (global_row < total_rows) {
                    const int act_idx = static_cast<int>(global_row / out_features);
                    const int row = static_cast<int>(global_row % out_features);

                    const auto& slot = slots[act_idx];
                    const int token = token_ids[act_idx];
                    const int rank = ranks[act_idx];
                    const bf16* in_expert = h + (static_cast<size_t>(token) * top_k + rank) * in_features;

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
                        vec8 in_v;
                        if constexpr (ActSlm) {
                            in_v = *reinterpret_cast<const vec8*>(x_slm_ptr + byte_offset * 2);
                        } else {
                            in_v = *reinterpret_cast<const vec8*>(in_expert + byte_offset * 2);
                        }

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
                    const int act_idx = static_cast<int>(global_row / out_features);
                    const int row = static_cast<int>(global_row % out_features);
                    const int token = token_ids[act_idx];
                    const int rank = ranks[act_idx];
                    const size_t out_pos = (Compact ? size_t(act_idx) : size_t(token) * top_k + rank) * out_features + row;
                    down_acc[out_pos] = expert_sum;
                }
            });
    });
}

template <bool UseNested, bool FixedNested256 = false>
sycl::event launch_moe_expert_major_prefill_gate_up_2token(
    Context& ctx,
    const MoeExpertSlotDev* slots,
    const int* token_ids,
    const int* ranks,
    const float* quant_map,
    const bf16* x,
    bf16* h,
    int total_pairs,
    int top_k,
    int in_features,
    int intermediate_size,
    int blocksize,
    const sycl::event* dep_event = nullptr) {
    const int packed_bytes_per_row = in_features / 2;
    const int blocks_per_row = in_features / blocksize;
    constexpr size_t wg_size = 256;
    constexpr size_t sub_group_size = 16;
    constexpr size_t rows_per_group = wg_size / sub_group_size;
    const size_t total_rows = static_cast<size_t>(total_pairs) * intermediate_size;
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

                float gate_acc0 = 0.0f;
                float up_acc0 = 0.0f;
                float gate_acc1 = 0.0f;
                float up_acc1 = 0.0f;

                if (global_row < total_rows) {
                    const int pair_idx = static_cast<int>(global_row / intermediate_size);
                    const int row = static_cast<int>(global_row % intermediate_size);

                    const auto& slot = slots[pair_idx * 2];
                    const int token0 = token_ids[pair_idx * 2];
                    const int token1 = token_ids[pair_idx * 2 + 1];
                    const bf16* x_token0 = x + static_cast<size_t>(token0) * in_features;
                    const bf16* x_token1 = x + static_cast<size_t>(token1) * in_features;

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
                        const vec8 in_v0 = *reinterpret_cast<const vec8*>(x_token0 + byte_offset * 2);
                        const vec8 in_v1 = *reinterpret_cast<const vec8*>(x_token1 + byte_offset * 2);

                        const uint8_t gb0 = static_cast<uint8_t>(g4);
                        const uint8_t gb1 = static_cast<uint8_t>(g4 >> 8);
                        const uint8_t gb2 = static_cast<uint8_t>(g4 >> 16);
                        const uint8_t gb3 = static_cast<uint8_t>(g4 >> 24);
                        const uint8_t ub0 = static_cast<uint8_t>(u4);
                        const uint8_t ub1 = static_cast<uint8_t>(u4 >> 8);
                        const uint8_t ub2 = static_cast<uint8_t>(u4 >> 16);
                        const uint8_t ub3 = static_cast<uint8_t>(u4 >> 24);

                        const float gw0 = qmap[gb0 >> 4] * ga;
                        const float gw1 = qmap[gb0 & 0xF] * ga;
                        const float gw2 = qmap[gb1 >> 4] * ga;
                        const float gw3 = qmap[gb1 & 0xF] * ga;
                        const float gw4 = qmap[gb2 >> 4] * ga;
                        const float gw5 = qmap[gb2 & 0xF] * ga;
                        const float gw6 = qmap[gb3 >> 4] * ga;
                        const float gw7 = qmap[gb3 & 0xF] * ga;

                        gate_acc0 = sycl::fma(static_cast<float>(in_v0[0]), gw0, gate_acc0);
                        gate_acc1 = sycl::fma(static_cast<float>(in_v1[0]), gw0, gate_acc1);
                        gate_acc0 = sycl::fma(static_cast<float>(in_v0[1]), gw1, gate_acc0);
                        gate_acc1 = sycl::fma(static_cast<float>(in_v1[1]), gw1, gate_acc1);
                        gate_acc0 = sycl::fma(static_cast<float>(in_v0[2]), gw2, gate_acc0);
                        gate_acc1 = sycl::fma(static_cast<float>(in_v1[2]), gw2, gate_acc1);
                        gate_acc0 = sycl::fma(static_cast<float>(in_v0[3]), gw3, gate_acc0);
                        gate_acc1 = sycl::fma(static_cast<float>(in_v1[3]), gw3, gate_acc1);
                        gate_acc0 = sycl::fma(static_cast<float>(in_v0[4]), gw4, gate_acc0);
                        gate_acc1 = sycl::fma(static_cast<float>(in_v1[4]), gw4, gate_acc1);
                        gate_acc0 = sycl::fma(static_cast<float>(in_v0[5]), gw5, gate_acc0);
                        gate_acc1 = sycl::fma(static_cast<float>(in_v1[5]), gw5, gate_acc1);
                        gate_acc0 = sycl::fma(static_cast<float>(in_v0[6]), gw6, gate_acc0);
                        gate_acc1 = sycl::fma(static_cast<float>(in_v1[6]), gw6, gate_acc1);
                        gate_acc0 = sycl::fma(static_cast<float>(in_v0[7]), gw7, gate_acc0);
                        gate_acc1 = sycl::fma(static_cast<float>(in_v1[7]), gw7, gate_acc1);

                        const float uw0 = qmap[ub0 >> 4] * ua;
                        const float uw1 = qmap[ub0 & 0xF] * ua;
                        const float uw2 = qmap[ub1 >> 4] * ua;
                        const float uw3 = qmap[ub1 & 0xF] * ua;
                        const float uw4 = qmap[ub2 >> 4] * ua;
                        const float uw5 = qmap[ub2 & 0xF] * ua;
                        const float uw6 = qmap[ub3 >> 4] * ua;
                        const float uw7 = qmap[ub3 & 0xF] * ua;

                        up_acc0 = sycl::fma(static_cast<float>(in_v0[0]), uw0, up_acc0);
                        up_acc1 = sycl::fma(static_cast<float>(in_v1[0]), uw0, up_acc1);
                        up_acc0 = sycl::fma(static_cast<float>(in_v0[1]), uw1, up_acc0);
                        up_acc1 = sycl::fma(static_cast<float>(in_v1[1]), uw1, up_acc1);
                        up_acc0 = sycl::fma(static_cast<float>(in_v0[2]), uw2, up_acc0);
                        up_acc1 = sycl::fma(static_cast<float>(in_v1[2]), uw2, up_acc1);
                        up_acc0 = sycl::fma(static_cast<float>(in_v0[3]), uw3, up_acc0);
                        up_acc1 = sycl::fma(static_cast<float>(in_v1[3]), uw3, up_acc1);
                        up_acc0 = sycl::fma(static_cast<float>(in_v0[4]), uw4, up_acc0);
                        up_acc1 = sycl::fma(static_cast<float>(in_v1[4]), uw4, up_acc1);
                        up_acc0 = sycl::fma(static_cast<float>(in_v0[5]), uw5, up_acc0);
                        up_acc1 = sycl::fma(static_cast<float>(in_v1[5]), uw5, up_acc1);
                        up_acc0 = sycl::fma(static_cast<float>(in_v0[6]), uw6, up_acc0);
                        up_acc1 = sycl::fma(static_cast<float>(in_v1[6]), uw6, up_acc1);
                        up_acc0 = sycl::fma(static_cast<float>(in_v0[7]), uw7, up_acc0);
                        up_acc1 = sycl::fma(static_cast<float>(in_v1[7]), uw7, up_acc1);
                    }
                }

                float gate_sum0 = sycl::reduce_over_group(item.get_sub_group(), gate_acc0, sycl::plus<>());
                float up_sum0 = sycl::reduce_over_group(item.get_sub_group(), up_acc0, sycl::plus<>());
                float gate_sum1 = sycl::reduce_over_group(item.get_sub_group(), gate_acc1, sycl::plus<>());
                float up_sum1 = sycl::reduce_over_group(item.get_sub_group(), up_acc1, sycl::plus<>());

                if (sg_lane == 0 && global_row < total_rows) {
                    const int pair_idx = static_cast<int>(global_row / intermediate_size);
                    const int row = static_cast<int>(global_row % intermediate_size);

                    const int token0 = token_ids[pair_idx * 2];
                    const int rank0 = ranks[pair_idx * 2];
                    const float silu_gate0 = gate_sum0 / (1.0f + sycl::native::exp(-gate_sum0));
                    const size_t out_pos0 = (static_cast<size_t>(token0) * top_k + rank0) * intermediate_size + row;
                    h[out_pos0] = bf16(silu_gate0 * up_sum0);

                    const int token1 = token_ids[pair_idx * 2 + 1];
                    const int rank1 = ranks[pair_idx * 2 + 1];
                    const float silu_gate1 = gate_sum1 / (1.0f + sycl::native::exp(-gate_sum1));
                    const size_t out_pos1 = (static_cast<size_t>(token1) * top_k + rank1) * intermediate_size + row;
                    h[out_pos1] = bf16(silu_gate1 * up_sum1);
                }
            });
    });
}

template <bool UseNested, bool Compact = false, bool FixedNested256 = false>
sycl::event launch_moe_expert_major_prefill_down_2token(
    Context& ctx,
    const MoeExpertSlotDev* slots,
    const int* token_ids,
    const int* ranks,
    const float* quant_map,
    const bf16* h,
    float* down_acc,
    int total_pairs,
    int top_k,
    int in_features,
    int out_features,
    int blocksize,
    const sycl::event* dep_event = nullptr) {
    const int packed_bytes_per_row = in_features / 2;
    const int blocks_per_row = in_features / blocksize;
    constexpr size_t wg_size = 256;
    constexpr size_t sub_group_size = 16;
    constexpr size_t rows_per_group = wg_size / sub_group_size;
    const size_t total_rows = static_cast<size_t>(total_pairs) * out_features;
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

                float expert_acc0 = 0.0f;
                float expert_acc1 = 0.0f;

                if (global_row < total_rows) {
                    const int pair_idx = static_cast<int>(global_row / out_features);
                    const int row = static_cast<int>(global_row % out_features);

                    const auto& slot = slots[pair_idx * 2];
                    const int token0 = token_ids[pair_idx * 2];
                    const int rank0 = ranks[pair_idx * 2];
                    const int token1 = token_ids[pair_idx * 2 + 1];
                    const int rank1 = ranks[pair_idx * 2 + 1];

                    const bf16* in_expert0 = h + (static_cast<size_t>(token0) * top_k + rank0) * in_features;
                    const bf16* in_expert1 = h + (static_cast<size_t>(token1) * top_k + rank1) * in_features;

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
                        const vec8 in_v0 = *reinterpret_cast<const vec8*>(in_expert0 + byte_offset * 2);
                        const vec8 in_v1 = *reinterpret_cast<const vec8*>(in_expert1 + byte_offset * 2);

                        const uint8_t db0 = static_cast<uint8_t>(d4);
                        const uint8_t db1 = static_cast<uint8_t>(d4 >> 8);
                        const uint8_t db2 = static_cast<uint8_t>(d4 >> 16);
                        const uint8_t db3 = static_cast<uint8_t>(d4 >> 24);

                        const float dw0 = qmap[db0 >> 4] * da;
                        const float dw1 = qmap[db0 & 0xF] * da;
                        const float dw2 = qmap[db1 >> 4] * da;
                        const float dw3 = qmap[db1 & 0xF] * da;
                        const float dw4 = qmap[db2 >> 4] * da;
                        const float dw5 = qmap[db2 & 0xF] * da;
                        const float dw6 = qmap[db3 >> 4] * da;
                        const float dw7 = qmap[db3 & 0xF] * da;

                        expert_acc0 = sycl::fma(static_cast<float>(in_v0[0]), dw0, expert_acc0);
                        expert_acc1 = sycl::fma(static_cast<float>(in_v1[0]), dw0, expert_acc1);
                        expert_acc0 = sycl::fma(static_cast<float>(in_v0[1]), dw1, expert_acc0);
                        expert_acc1 = sycl::fma(static_cast<float>(in_v1[1]), dw1, expert_acc1);
                        expert_acc0 = sycl::fma(static_cast<float>(in_v0[2]), dw2, expert_acc0);
                        expert_acc1 = sycl::fma(static_cast<float>(in_v1[2]), dw2, expert_acc1);
                        expert_acc0 = sycl::fma(static_cast<float>(in_v0[3]), dw3, expert_acc0);
                        expert_acc1 = sycl::fma(static_cast<float>(in_v1[3]), dw3, expert_acc1);
                        expert_acc0 = sycl::fma(static_cast<float>(in_v0[4]), dw4, expert_acc0);
                        expert_acc1 = sycl::fma(static_cast<float>(in_v1[4]), dw4, expert_acc1);
                        expert_acc0 = sycl::fma(static_cast<float>(in_v0[5]), dw5, expert_acc0);
                        expert_acc1 = sycl::fma(static_cast<float>(in_v1[5]), dw5, expert_acc1);
                        expert_acc0 = sycl::fma(static_cast<float>(in_v0[6]), dw6, expert_acc0);
                        expert_acc1 = sycl::fma(static_cast<float>(in_v1[6]), dw6, expert_acc1);
                        expert_acc0 = sycl::fma(static_cast<float>(in_v0[7]), dw7, expert_acc0);
                        expert_acc1 = sycl::fma(static_cast<float>(in_v1[7]), dw7, expert_acc1);
                    }
                }

                float expert_sum0 = sycl::reduce_over_group(item.get_sub_group(), expert_acc0, sycl::plus<>());
                float expert_sum1 = sycl::reduce_over_group(item.get_sub_group(), expert_acc1, sycl::plus<>());

                if (sg_lane == 0 && global_row < total_rows) {
                    const int pair_idx = static_cast<int>(global_row / out_features);
                    const int row = static_cast<int>(global_row % out_features);

                    const int token0 = token_ids[pair_idx * 2];
                    const int rank0 = ranks[pair_idx * 2];
                    const size_t out_pos0 = (Compact ? size_t(pair_idx * 2 + 0) : size_t(token0) * top_k + rank0) * out_features + row;
                    down_acc[out_pos0] = expert_sum0;

                    const int token1 = token_ids[pair_idx * 2 + 1];
                    const int rank1 = ranks[pair_idx * 2 + 1];
                    const size_t out_pos1 = (Compact ? size_t(pair_idx * 2 + 1) : size_t(token1) * top_k + rank1) * out_features + row;
                    down_acc[out_pos1] = expert_sum1;
                }
            });
    });
}

template <bool UseNested, bool FixedNested256 = false, bool ActSlm = false>
sycl::event launch_moe_expert_major_prefill_gate_up_4token(
    Context& ctx,
    const MoeExpertSlotDev* slots,
    const int* token_ids,
    const int* ranks,
    const float* quant_map,
    const bf16* x,
    bf16* h,
    int total_quads,
    int top_k,
    int in_features,
    int intermediate_size,
    int blocksize,
    const sycl::event* dep_event = nullptr) {
    const int packed_bytes_per_row = in_features / 2;
    const int blocks_per_row = in_features / blocksize;
    constexpr size_t wg_size = 256;
    constexpr size_t sub_group_size = 16;
    constexpr size_t rows_per_group = wg_size / sub_group_size;
    const size_t total_rows = static_cast<size_t>(total_quads) * intermediate_size;
    const size_t num_groups = (total_rows + rows_per_group - 1) / rows_per_group;

    return ctx.queue().submit([&](sycl::handler& cgh) {
        if (dep_event && *dep_event != sycl::event{}) {
            cgh.depends_on(*dep_event);
        }
        sycl::local_accessor<float, 1> qmap(sycl::range<1>(16), cgh);
        // P9: the quad's four activation rows, staged once for all 16 sub-groups.
        sycl::local_accessor<bf16, 1> x_slm(
            sycl::range<1>(ActSlm ? 4 * in_features : 1), cgh);

        cgh.parallel_for(
            sycl::nd_range<1>(num_groups * wg_size, wg_size),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                using vec8 = sycl::vec<bf16, 8>;
                const int lid = static_cast<int>(item.get_local_id(0));
                const int sg_id = lid / sub_group_size;
                const int sg_lane = lid % sub_group_size;
                const size_t global_row = item.get_group(0) * rows_per_group + sg_id;
                const size_t wg_base_row = item.get_group(0) * rows_per_group; // uniform
                const bool wg_active = wg_base_row < total_rows;               // uniform
                const int stride = static_cast<int>(sub_group_size) * 4;

                if (lid < 16) {
                    qmap[lid] = quant_map ? quant_map[lid] : kDefaultNf4QuantMap[lid];
                }
                bf16* const x_slm_ptr = x_slm.get_multi_ptr<sycl::access::decorated::no>().get();
                if constexpr (ActSlm) {
                    // quad_idx is work-group uniform: the dispatcher only enables
                    // this path when intermediate_size % rows_per_group == 0.
                    if (wg_active) {
                        const int quad_idx = static_cast<int>(wg_base_row / intermediate_size);
                        const int base = quad_idx * 4;
                        const bf16* src0 = x + static_cast<size_t>(token_ids[base + 0]) * in_features;
                        const bf16* src1 = x + static_cast<size_t>(token_ids[base + 1]) * in_features;
                        const bf16* src2 = x + static_cast<size_t>(token_ids[base + 2]) * in_features;
                        const bf16* src3 = x + static_cast<size_t>(token_ids[base + 3]) * in_features;
                        for (int e = lid * 8; e < in_features;
                             e += static_cast<int>(wg_size) * 8) {
                            *reinterpret_cast<vec8*>(x_slm_ptr + e) =
                                *reinterpret_cast<const vec8*>(src0 + e);
                            *reinterpret_cast<vec8*>(x_slm_ptr + in_features + e) =
                                *reinterpret_cast<const vec8*>(src1 + e);
                            *reinterpret_cast<vec8*>(x_slm_ptr + 2 * in_features + e) =
                                *reinterpret_cast<const vec8*>(src2 + e);
                            *reinterpret_cast<vec8*>(x_slm_ptr + 3 * in_features + e) =
                                *reinterpret_cast<const vec8*>(src3 + e);
                        }
                    }
                }
                item.barrier(sycl::access::fence_space::local_space);

                float gate_acc0 = 0.0f;
                float up_acc0 = 0.0f;
                float gate_acc1 = 0.0f;
                float up_acc1 = 0.0f;
                float gate_acc2 = 0.0f;
                float up_acc2 = 0.0f;
                float gate_acc3 = 0.0f;
                float up_acc3 = 0.0f;

                if (global_row < total_rows) {
                    const int quad_idx = static_cast<int>(global_row / intermediate_size);
                    const int row = static_cast<int>(global_row % intermediate_size);

                    const auto& slot = slots[quad_idx * 4];
                    const int token0 = token_ids[quad_idx * 4];
                    const int token1 = token_ids[quad_idx * 4 + 1];
                    const int token2 = token_ids[quad_idx * 4 + 2];
                    const int token3 = token_ids[quad_idx * 4 + 3];
                    const bf16* x_token0 = x + static_cast<size_t>(token0) * in_features;
                    const bf16* x_token1 = x + static_cast<size_t>(token1) * in_features;
                    const bf16* x_token2 = x + static_cast<size_t>(token2) * in_features;
                    const bf16* x_token3 = x + static_cast<size_t>(token3) * in_features;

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
                        vec8 in_v0;
                        vec8 in_v1;
                        vec8 in_v2;
                        vec8 in_v3;
                        if constexpr (ActSlm) {
                            const int elem_offset = byte_offset * 2;
                            in_v0 = *reinterpret_cast<const vec8*>(x_slm_ptr + elem_offset);
                            in_v1 = *reinterpret_cast<const vec8*>(x_slm_ptr + in_features + elem_offset);
                            in_v2 = *reinterpret_cast<const vec8*>(x_slm_ptr + 2 * in_features + elem_offset);
                            in_v3 = *reinterpret_cast<const vec8*>(x_slm_ptr + 3 * in_features + elem_offset);
                        } else {
                            in_v0 = *reinterpret_cast<const vec8*>(x_token0 + byte_offset * 2);
                            in_v1 = *reinterpret_cast<const vec8*>(x_token1 + byte_offset * 2);
                            in_v2 = *reinterpret_cast<const vec8*>(x_token2 + byte_offset * 2);
                            in_v3 = *reinterpret_cast<const vec8*>(x_token3 + byte_offset * 2);
                        }

                        const uint8_t gb0 = static_cast<uint8_t>(g4);
                        const uint8_t gb1 = static_cast<uint8_t>(g4 >> 8);
                        const uint8_t gb2 = static_cast<uint8_t>(g4 >> 16);
                        const uint8_t gb3 = static_cast<uint8_t>(g4 >> 24);
                        const uint8_t ub0 = static_cast<uint8_t>(u4);
                        const uint8_t ub1 = static_cast<uint8_t>(u4 >> 8);
                        const uint8_t ub2 = static_cast<uint8_t>(u4 >> 16);
                        const uint8_t ub3 = static_cast<uint8_t>(u4 >> 24);

                        const float gw0 = qmap[gb0 >> 4] * ga;
                        const float gw1 = qmap[gb0 & 0xF] * ga;
                        const float gw2 = qmap[gb1 >> 4] * ga;
                        const float gw3 = qmap[gb1 & 0xF] * ga;
                        const float gw4 = qmap[gb2 >> 4] * ga;
                        const float gw5 = qmap[gb2 & 0xF] * ga;
                        const float gw6 = qmap[gb3 >> 4] * ga;
                        const float gw7 = qmap[gb3 & 0xF] * ga;

                        gate_acc0 = sycl::fma(static_cast<float>(in_v0[0]), gw0, gate_acc0);
                        gate_acc1 = sycl::fma(static_cast<float>(in_v1[0]), gw0, gate_acc1);
                        gate_acc2 = sycl::fma(static_cast<float>(in_v2[0]), gw0, gate_acc2);
                        gate_acc3 = sycl::fma(static_cast<float>(in_v3[0]), gw0, gate_acc3);
                        gate_acc0 = sycl::fma(static_cast<float>(in_v0[1]), gw1, gate_acc0);
                        gate_acc1 = sycl::fma(static_cast<float>(in_v1[1]), gw1, gate_acc1);
                        gate_acc2 = sycl::fma(static_cast<float>(in_v2[1]), gw1, gate_acc2);
                        gate_acc3 = sycl::fma(static_cast<float>(in_v3[1]), gw1, gate_acc3);
                        gate_acc0 = sycl::fma(static_cast<float>(in_v0[2]), gw2, gate_acc0);
                        gate_acc1 = sycl::fma(static_cast<float>(in_v1[2]), gw2, gate_acc1);
                        gate_acc2 = sycl::fma(static_cast<float>(in_v2[2]), gw2, gate_acc2);
                        gate_acc3 = sycl::fma(static_cast<float>(in_v3[2]), gw2, gate_acc3);
                        gate_acc0 = sycl::fma(static_cast<float>(in_v0[3]), gw3, gate_acc0);
                        gate_acc1 = sycl::fma(static_cast<float>(in_v1[3]), gw3, gate_acc1);
                        gate_acc2 = sycl::fma(static_cast<float>(in_v2[3]), gw3, gate_acc2);
                        gate_acc3 = sycl::fma(static_cast<float>(in_v3[3]), gw3, gate_acc3);
                        gate_acc0 = sycl::fma(static_cast<float>(in_v0[4]), gw4, gate_acc0);
                        gate_acc1 = sycl::fma(static_cast<float>(in_v1[4]), gw4, gate_acc1);
                        gate_acc2 = sycl::fma(static_cast<float>(in_v2[4]), gw4, gate_acc2);
                        gate_acc3 = sycl::fma(static_cast<float>(in_v3[4]), gw4, gate_acc3);
                        gate_acc0 = sycl::fma(static_cast<float>(in_v0[5]), gw5, gate_acc0);
                        gate_acc1 = sycl::fma(static_cast<float>(in_v1[5]), gw5, gate_acc1);
                        gate_acc2 = sycl::fma(static_cast<float>(in_v2[5]), gw5, gate_acc2);
                        gate_acc3 = sycl::fma(static_cast<float>(in_v3[5]), gw5, gate_acc3);
                        gate_acc0 = sycl::fma(static_cast<float>(in_v0[6]), gw6, gate_acc0);
                        gate_acc1 = sycl::fma(static_cast<float>(in_v1[6]), gw6, gate_acc1);
                        gate_acc2 = sycl::fma(static_cast<float>(in_v2[6]), gw6, gate_acc2);
                        gate_acc3 = sycl::fma(static_cast<float>(in_v3[6]), gw6, gate_acc3);
                        gate_acc0 = sycl::fma(static_cast<float>(in_v0[7]), gw7, gate_acc0);
                        gate_acc1 = sycl::fma(static_cast<float>(in_v1[7]), gw7, gate_acc1);
                        gate_acc2 = sycl::fma(static_cast<float>(in_v2[7]), gw7, gate_acc2);
                        gate_acc3 = sycl::fma(static_cast<float>(in_v3[7]), gw7, gate_acc3);

                        const float uw0 = qmap[ub0 >> 4] * ua;
                        const float uw1 = qmap[ub0 & 0xF] * ua;
                        const float uw2 = qmap[ub1 >> 4] * ua;
                        const float uw3 = qmap[ub1 & 0xF] * ua;
                        const float uw4 = qmap[ub2 >> 4] * ua;
                        const float uw5 = qmap[ub2 & 0xF] * ua;
                        const float uw6 = qmap[ub3 >> 4] * ua;
                        const float uw7 = qmap[ub3 & 0xF] * ua;

                        up_acc0 = sycl::fma(static_cast<float>(in_v0[0]), uw0, up_acc0);
                        up_acc1 = sycl::fma(static_cast<float>(in_v1[0]), uw0, up_acc1);
                        up_acc2 = sycl::fma(static_cast<float>(in_v2[0]), uw0, up_acc2);
                        up_acc3 = sycl::fma(static_cast<float>(in_v3[0]), uw0, up_acc3);
                        up_acc0 = sycl::fma(static_cast<float>(in_v0[1]), uw1, up_acc0);
                        up_acc1 = sycl::fma(static_cast<float>(in_v1[1]), uw1, up_acc1);
                        up_acc2 = sycl::fma(static_cast<float>(in_v2[1]), uw1, up_acc2);
                        up_acc3 = sycl::fma(static_cast<float>(in_v3[1]), uw1, up_acc3);
                        up_acc0 = sycl::fma(static_cast<float>(in_v0[2]), uw2, up_acc0);
                        up_acc1 = sycl::fma(static_cast<float>(in_v1[2]), uw2, up_acc1);
                        up_acc2 = sycl::fma(static_cast<float>(in_v2[2]), uw2, up_acc2);
                        up_acc3 = sycl::fma(static_cast<float>(in_v3[2]), uw2, up_acc3);
                        up_acc0 = sycl::fma(static_cast<float>(in_v0[3]), uw3, up_acc0);
                        up_acc1 = sycl::fma(static_cast<float>(in_v1[3]), uw3, up_acc1);
                        up_acc2 = sycl::fma(static_cast<float>(in_v2[3]), uw3, up_acc2);
                        up_acc3 = sycl::fma(static_cast<float>(in_v3[3]), uw3, up_acc3);
                        up_acc0 = sycl::fma(static_cast<float>(in_v0[4]), uw4, up_acc0);
                        up_acc1 = sycl::fma(static_cast<float>(in_v1[4]), uw4, up_acc1);
                        up_acc2 = sycl::fma(static_cast<float>(in_v2[4]), uw4, up_acc2);
                        up_acc3 = sycl::fma(static_cast<float>(in_v3[4]), uw4, up_acc3);
                        up_acc0 = sycl::fma(static_cast<float>(in_v0[5]), uw5, up_acc0);
                        up_acc1 = sycl::fma(static_cast<float>(in_v1[5]), uw5, up_acc1);
                        up_acc2 = sycl::fma(static_cast<float>(in_v2[5]), uw5, up_acc2);
                        up_acc3 = sycl::fma(static_cast<float>(in_v3[5]), uw5, up_acc3);
                        up_acc0 = sycl::fma(static_cast<float>(in_v0[6]), uw6, up_acc0);
                        up_acc1 = sycl::fma(static_cast<float>(in_v1[6]), uw6, up_acc1);
                        up_acc2 = sycl::fma(static_cast<float>(in_v2[6]), uw6, up_acc2);
                        up_acc3 = sycl::fma(static_cast<float>(in_v3[6]), uw6, up_acc3);
                        up_acc0 = sycl::fma(static_cast<float>(in_v0[7]), uw7, up_acc0);
                        up_acc1 = sycl::fma(static_cast<float>(in_v1[7]), uw7, up_acc1);
                        up_acc2 = sycl::fma(static_cast<float>(in_v2[7]), uw7, up_acc2);
                        up_acc3 = sycl::fma(static_cast<float>(in_v3[7]), uw7, up_acc3);
                    }
                }

                float gate_sum0 = sycl::reduce_over_group(item.get_sub_group(), gate_acc0, sycl::plus<>());
                float up_sum0 = sycl::reduce_over_group(item.get_sub_group(), up_acc0, sycl::plus<>());
                float gate_sum1 = sycl::reduce_over_group(item.get_sub_group(), gate_acc1, sycl::plus<>());
                float up_sum1 = sycl::reduce_over_group(item.get_sub_group(), up_acc1, sycl::plus<>());
                float gate_sum2 = sycl::reduce_over_group(item.get_sub_group(), gate_acc2, sycl::plus<>());
                float up_sum2 = sycl::reduce_over_group(item.get_sub_group(), up_acc2, sycl::plus<>());
                float gate_sum3 = sycl::reduce_over_group(item.get_sub_group(), gate_acc3, sycl::plus<>());
                float up_sum3 = sycl::reduce_over_group(item.get_sub_group(), up_acc3, sycl::plus<>());

                if (sg_lane == 0 && global_row < total_rows) {
                    const int quad_idx = static_cast<int>(global_row / intermediate_size);
                    const int row = static_cast<int>(global_row % intermediate_size);

                    const int token0 = token_ids[quad_idx * 4];
                    const int rank0 = ranks[quad_idx * 4];
                    const float silu_gate0 = gate_sum0 / (1.0f + sycl::native::exp(-gate_sum0));
                    const size_t out_pos0 = (static_cast<size_t>(token0) * top_k + rank0) * intermediate_size + row;
                    h[out_pos0] = bf16(silu_gate0 * up_sum0);

                    const int token1 = token_ids[quad_idx * 4 + 1];
                    const int rank1 = ranks[quad_idx * 4 + 1];
                    const float silu_gate1 = gate_sum1 / (1.0f + sycl::native::exp(-gate_sum1));
                    const size_t out_pos1 = (static_cast<size_t>(token1) * top_k + rank1) * intermediate_size + row;
                    h[out_pos1] = bf16(silu_gate1 * up_sum1);

                    const int token2 = token_ids[quad_idx * 4 + 2];
                    const int rank2 = ranks[quad_idx * 4 + 2];
                    const float silu_gate2 = gate_sum2 / (1.0f + sycl::native::exp(-gate_sum2));
                    const size_t out_pos2 = (static_cast<size_t>(token2) * top_k + rank2) * intermediate_size + row;
                    h[out_pos2] = bf16(silu_gate2 * up_sum2);

                    const int token3 = token_ids[quad_idx * 4 + 3];
                    const int rank3 = ranks[quad_idx * 4 + 3];
                    const float silu_gate3 = gate_sum3 / (1.0f + sycl::native::exp(-gate_sum3));
                    const size_t out_pos3 = (static_cast<size_t>(token3) * top_k + rank3) * intermediate_size + row;
                    h[out_pos3] = bf16(silu_gate3 * up_sum3);
                }
            });
    });
}

// Phase Q4E WG-share: same per-(quad,row) arithmetic and reduction order as the
// 4-token triple, but the workgroup mapping is regrouped so that ShareQuads
// subgroups stream the same weight rows for different token quads. Every
// subgroup still owns exactly one (quad, row) pair, so the per-token FMA
// chains, scale broadcasts and reduce_over_group order are unchanged and the
// results stay bit-exact against the 4-token path.
template <bool UseNested, bool FixedNested256 = false, int ShareQuads = 2>
sycl::event launch_moe_expert_major_prefill_gate_up_4token_wgshare(
    Context& ctx,
    const MoeExpertSlotDev* slots,
    const int* token_ids,
    const int* ranks,
    const float* quant_map,
    const bf16* x,
    bf16* h,
    int total_quads,
    int top_k,
    int in_features,
    int intermediate_size,
    int blocksize,
    const sycl::event* dep_event = nullptr) {
    const int packed_bytes_per_row = in_features / 2;
    const int blocks_per_row = in_features / blocksize;
    constexpr size_t wg_size = 256;
    constexpr size_t sub_group_size = 16;
    constexpr size_t rows_per_wg = (wg_size / sub_group_size) / static_cast<size_t>(ShareQuads);
    static_assert(ShareQuads == 2 || ShareQuads == 4 || ShareQuads == 8,
                  "ShareQuads must be 2, 4 or 8");
    const int row_blocks = (intermediate_size + static_cast<int>(rows_per_wg) - 1) / static_cast<int>(rows_per_wg);
    const int quad_groups = (total_quads + ShareQuads - 1) / ShareQuads;
    const size_t num_groups = static_cast<size_t>(row_blocks) * static_cast<size_t>(quad_groups);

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
                const int row_block = static_cast<int>(item.get_group(0)) / quad_groups;
                const int quad_group = static_cast<int>(item.get_group(0)) % quad_groups;
                const int row = row_block * static_cast<int>(rows_per_wg) + sg_id / ShareQuads;
                const int quad_idx = quad_group * ShareQuads + sg_id % ShareQuads;
                const int stride = static_cast<int>(sub_group_size) * 4;

                if (lid < 16) {
                    qmap[lid] = quant_map ? quant_map[lid] : kDefaultNf4QuantMap[lid];
                }
                item.barrier(sycl::access::fence_space::local_space);

                float gate_acc0 = 0.0f;
                float up_acc0 = 0.0f;
                float gate_acc1 = 0.0f;
                float up_acc1 = 0.0f;
                float gate_acc2 = 0.0f;
                float up_acc2 = 0.0f;
                float gate_acc3 = 0.0f;
                float up_acc3 = 0.0f;

                if (row < intermediate_size && quad_idx < total_quads) {

                    const auto& slot = slots[quad_idx * 4];
                    const int token0 = token_ids[quad_idx * 4];
                    const int token1 = token_ids[quad_idx * 4 + 1];
                    const int token2 = token_ids[quad_idx * 4 + 2];
                    const int token3 = token_ids[quad_idx * 4 + 3];
                    const bf16* x_token0 = x + static_cast<size_t>(token0) * in_features;
                    const bf16* x_token1 = x + static_cast<size_t>(token1) * in_features;
                    const bf16* x_token2 = x + static_cast<size_t>(token2) * in_features;
                    const bf16* x_token3 = x + static_cast<size_t>(token3) * in_features;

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
                        const vec8 in_v0 = *reinterpret_cast<const vec8*>(x_token0 + byte_offset * 2);
                        const vec8 in_v1 = *reinterpret_cast<const vec8*>(x_token1 + byte_offset * 2);
                        const vec8 in_v2 = *reinterpret_cast<const vec8*>(x_token2 + byte_offset * 2);
                        const vec8 in_v3 = *reinterpret_cast<const vec8*>(x_token3 + byte_offset * 2);

                        const uint8_t gb0 = static_cast<uint8_t>(g4);
                        const uint8_t gb1 = static_cast<uint8_t>(g4 >> 8);
                        const uint8_t gb2 = static_cast<uint8_t>(g4 >> 16);
                        const uint8_t gb3 = static_cast<uint8_t>(g4 >> 24);
                        const uint8_t ub0 = static_cast<uint8_t>(u4);
                        const uint8_t ub1 = static_cast<uint8_t>(u4 >> 8);
                        const uint8_t ub2 = static_cast<uint8_t>(u4 >> 16);
                        const uint8_t ub3 = static_cast<uint8_t>(u4 >> 24);

                        const float gw0 = qmap[gb0 >> 4] * ga;
                        const float gw1 = qmap[gb0 & 0xF] * ga;
                        const float gw2 = qmap[gb1 >> 4] * ga;
                        const float gw3 = qmap[gb1 & 0xF] * ga;
                        const float gw4 = qmap[gb2 >> 4] * ga;
                        const float gw5 = qmap[gb2 & 0xF] * ga;
                        const float gw6 = qmap[gb3 >> 4] * ga;
                        const float gw7 = qmap[gb3 & 0xF] * ga;

                        gate_acc0 = sycl::fma(static_cast<float>(in_v0[0]), gw0, gate_acc0);
                        gate_acc1 = sycl::fma(static_cast<float>(in_v1[0]), gw0, gate_acc1);
                        gate_acc2 = sycl::fma(static_cast<float>(in_v2[0]), gw0, gate_acc2);
                        gate_acc3 = sycl::fma(static_cast<float>(in_v3[0]), gw0, gate_acc3);
                        gate_acc0 = sycl::fma(static_cast<float>(in_v0[1]), gw1, gate_acc0);
                        gate_acc1 = sycl::fma(static_cast<float>(in_v1[1]), gw1, gate_acc1);
                        gate_acc2 = sycl::fma(static_cast<float>(in_v2[1]), gw1, gate_acc2);
                        gate_acc3 = sycl::fma(static_cast<float>(in_v3[1]), gw1, gate_acc3);
                        gate_acc0 = sycl::fma(static_cast<float>(in_v0[2]), gw2, gate_acc0);
                        gate_acc1 = sycl::fma(static_cast<float>(in_v1[2]), gw2, gate_acc1);
                        gate_acc2 = sycl::fma(static_cast<float>(in_v2[2]), gw2, gate_acc2);
                        gate_acc3 = sycl::fma(static_cast<float>(in_v3[2]), gw2, gate_acc3);
                        gate_acc0 = sycl::fma(static_cast<float>(in_v0[3]), gw3, gate_acc0);
                        gate_acc1 = sycl::fma(static_cast<float>(in_v1[3]), gw3, gate_acc1);
                        gate_acc2 = sycl::fma(static_cast<float>(in_v2[3]), gw3, gate_acc2);
                        gate_acc3 = sycl::fma(static_cast<float>(in_v3[3]), gw3, gate_acc3);
                        gate_acc0 = sycl::fma(static_cast<float>(in_v0[4]), gw4, gate_acc0);
                        gate_acc1 = sycl::fma(static_cast<float>(in_v1[4]), gw4, gate_acc1);
                        gate_acc2 = sycl::fma(static_cast<float>(in_v2[4]), gw4, gate_acc2);
                        gate_acc3 = sycl::fma(static_cast<float>(in_v3[4]), gw4, gate_acc3);
                        gate_acc0 = sycl::fma(static_cast<float>(in_v0[5]), gw5, gate_acc0);
                        gate_acc1 = sycl::fma(static_cast<float>(in_v1[5]), gw5, gate_acc1);
                        gate_acc2 = sycl::fma(static_cast<float>(in_v2[5]), gw5, gate_acc2);
                        gate_acc3 = sycl::fma(static_cast<float>(in_v3[5]), gw5, gate_acc3);
                        gate_acc0 = sycl::fma(static_cast<float>(in_v0[6]), gw6, gate_acc0);
                        gate_acc1 = sycl::fma(static_cast<float>(in_v1[6]), gw6, gate_acc1);
                        gate_acc2 = sycl::fma(static_cast<float>(in_v2[6]), gw6, gate_acc2);
                        gate_acc3 = sycl::fma(static_cast<float>(in_v3[6]), gw6, gate_acc3);
                        gate_acc0 = sycl::fma(static_cast<float>(in_v0[7]), gw7, gate_acc0);
                        gate_acc1 = sycl::fma(static_cast<float>(in_v1[7]), gw7, gate_acc1);
                        gate_acc2 = sycl::fma(static_cast<float>(in_v2[7]), gw7, gate_acc2);
                        gate_acc3 = sycl::fma(static_cast<float>(in_v3[7]), gw7, gate_acc3);

                        const float uw0 = qmap[ub0 >> 4] * ua;
                        const float uw1 = qmap[ub0 & 0xF] * ua;
                        const float uw2 = qmap[ub1 >> 4] * ua;
                        const float uw3 = qmap[ub1 & 0xF] * ua;
                        const float uw4 = qmap[ub2 >> 4] * ua;
                        const float uw5 = qmap[ub2 & 0xF] * ua;
                        const float uw6 = qmap[ub3 >> 4] * ua;
                        const float uw7 = qmap[ub3 & 0xF] * ua;

                        up_acc0 = sycl::fma(static_cast<float>(in_v0[0]), uw0, up_acc0);
                        up_acc1 = sycl::fma(static_cast<float>(in_v1[0]), uw0, up_acc1);
                        up_acc2 = sycl::fma(static_cast<float>(in_v2[0]), uw0, up_acc2);
                        up_acc3 = sycl::fma(static_cast<float>(in_v3[0]), uw0, up_acc3);
                        up_acc0 = sycl::fma(static_cast<float>(in_v0[1]), uw1, up_acc0);
                        up_acc1 = sycl::fma(static_cast<float>(in_v1[1]), uw1, up_acc1);
                        up_acc2 = sycl::fma(static_cast<float>(in_v2[1]), uw1, up_acc2);
                        up_acc3 = sycl::fma(static_cast<float>(in_v3[1]), uw1, up_acc3);
                        up_acc0 = sycl::fma(static_cast<float>(in_v0[2]), uw2, up_acc0);
                        up_acc1 = sycl::fma(static_cast<float>(in_v1[2]), uw2, up_acc1);
                        up_acc2 = sycl::fma(static_cast<float>(in_v2[2]), uw2, up_acc2);
                        up_acc3 = sycl::fma(static_cast<float>(in_v3[2]), uw2, up_acc3);
                        up_acc0 = sycl::fma(static_cast<float>(in_v0[3]), uw3, up_acc0);
                        up_acc1 = sycl::fma(static_cast<float>(in_v1[3]), uw3, up_acc1);
                        up_acc2 = sycl::fma(static_cast<float>(in_v2[3]), uw3, up_acc2);
                        up_acc3 = sycl::fma(static_cast<float>(in_v3[3]), uw3, up_acc3);
                        up_acc0 = sycl::fma(static_cast<float>(in_v0[4]), uw4, up_acc0);
                        up_acc1 = sycl::fma(static_cast<float>(in_v1[4]), uw4, up_acc1);
                        up_acc2 = sycl::fma(static_cast<float>(in_v2[4]), uw4, up_acc2);
                        up_acc3 = sycl::fma(static_cast<float>(in_v3[4]), uw4, up_acc3);
                        up_acc0 = sycl::fma(static_cast<float>(in_v0[5]), uw5, up_acc0);
                        up_acc1 = sycl::fma(static_cast<float>(in_v1[5]), uw5, up_acc1);
                        up_acc2 = sycl::fma(static_cast<float>(in_v2[5]), uw5, up_acc2);
                        up_acc3 = sycl::fma(static_cast<float>(in_v3[5]), uw5, up_acc3);
                        up_acc0 = sycl::fma(static_cast<float>(in_v0[6]), uw6, up_acc0);
                        up_acc1 = sycl::fma(static_cast<float>(in_v1[6]), uw6, up_acc1);
                        up_acc2 = sycl::fma(static_cast<float>(in_v2[6]), uw6, up_acc2);
                        up_acc3 = sycl::fma(static_cast<float>(in_v3[6]), uw6, up_acc3);
                        up_acc0 = sycl::fma(static_cast<float>(in_v0[7]), uw7, up_acc0);
                        up_acc1 = sycl::fma(static_cast<float>(in_v1[7]), uw7, up_acc1);
                        up_acc2 = sycl::fma(static_cast<float>(in_v2[7]), uw7, up_acc2);
                        up_acc3 = sycl::fma(static_cast<float>(in_v3[7]), uw7, up_acc3);
                    }
                }

                float gate_sum0 = sycl::reduce_over_group(item.get_sub_group(), gate_acc0, sycl::plus<>());
                float up_sum0 = sycl::reduce_over_group(item.get_sub_group(), up_acc0, sycl::plus<>());
                float gate_sum1 = sycl::reduce_over_group(item.get_sub_group(), gate_acc1, sycl::plus<>());
                float up_sum1 = sycl::reduce_over_group(item.get_sub_group(), up_acc1, sycl::plus<>());
                float gate_sum2 = sycl::reduce_over_group(item.get_sub_group(), gate_acc2, sycl::plus<>());
                float up_sum2 = sycl::reduce_over_group(item.get_sub_group(), up_acc2, sycl::plus<>());
                float gate_sum3 = sycl::reduce_over_group(item.get_sub_group(), gate_acc3, sycl::plus<>());
                float up_sum3 = sycl::reduce_over_group(item.get_sub_group(), up_acc3, sycl::plus<>());

                if (sg_lane == 0 && row < intermediate_size && quad_idx < total_quads) {

                    const int token0 = token_ids[quad_idx * 4];
                    const int rank0 = ranks[quad_idx * 4];
                    const float silu_gate0 = gate_sum0 / (1.0f + sycl::native::exp(-gate_sum0));
                    const size_t out_pos0 = (static_cast<size_t>(token0) * top_k + rank0) * intermediate_size + row;
                    h[out_pos0] = bf16(silu_gate0 * up_sum0);

                    const int token1 = token_ids[quad_idx * 4 + 1];
                    const int rank1 = ranks[quad_idx * 4 + 1];
                    const float silu_gate1 = gate_sum1 / (1.0f + sycl::native::exp(-gate_sum1));
                    const size_t out_pos1 = (static_cast<size_t>(token1) * top_k + rank1) * intermediate_size + row;
                    h[out_pos1] = bf16(silu_gate1 * up_sum1);

                    const int token2 = token_ids[quad_idx * 4 + 2];
                    const int rank2 = ranks[quad_idx * 4 + 2];
                    const float silu_gate2 = gate_sum2 / (1.0f + sycl::native::exp(-gate_sum2));
                    const size_t out_pos2 = (static_cast<size_t>(token2) * top_k + rank2) * intermediate_size + row;
                    h[out_pos2] = bf16(silu_gate2 * up_sum2);

                    const int token3 = token_ids[quad_idx * 4 + 3];
                    const int rank3 = ranks[quad_idx * 4 + 3];
                    const float silu_gate3 = gate_sum3 / (1.0f + sycl::native::exp(-gate_sum3));
                    const size_t out_pos3 = (static_cast<size_t>(token3) * top_k + rank3) * intermediate_size + row;
                    h[out_pos3] = bf16(silu_gate3 * up_sum3);
                }
            });
    });
}

template <bool UseNested, bool FixedNested256 = false, int ShareQuads = 2>
sycl::event launch_moe_expert_major_prefill_gate_up_4token_wgshare_nolut(
    Context& ctx,
    const MoeExpertSlotDev* slots,
    const int* token_ids,
    const int* ranks,
    const float* quant_map,
    const bf16* x,
    bf16* h,
    int total_quads,
    int top_k,
    int in_features,
    int intermediate_size,
    int blocksize,
    const sycl::event* dep_event = nullptr) {
    const int packed_bytes_per_row = in_features / 2;
    const int blocks_per_row = in_features / blocksize;
    constexpr size_t wg_size = 256;
    constexpr size_t sub_group_size = 16;
    constexpr size_t rows_per_wg = (wg_size / sub_group_size) / static_cast<size_t>(ShareQuads);
    static_assert(ShareQuads == 2 || ShareQuads == 4 || ShareQuads == 8,
                  "ShareQuads must be 2, 4 or 8");
    const int row_blocks = (intermediate_size + static_cast<int>(rows_per_wg) - 1) / static_cast<int>(rows_per_wg);
    const int quad_groups = (total_quads + ShareQuads - 1) / ShareQuads;
    const size_t num_groups = static_cast<size_t>(row_blocks) * static_cast<size_t>(quad_groups);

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
                const int row_block = static_cast<int>(item.get_group(0)) / quad_groups;
                const int quad_group = static_cast<int>(item.get_group(0)) % quad_groups;
                const int row = row_block * static_cast<int>(rows_per_wg) + sg_id / ShareQuads;
                const int quad_idx = quad_group * ShareQuads + sg_id % ShareQuads;
                const int stride = static_cast<int>(sub_group_size) * 4;

                if (lid < 16) {
                    qmap[lid] = quant_map ? quant_map[lid] : kDefaultNf4QuantMap[lid];
                }
                item.barrier(sycl::access::fence_space::local_space);

                float gate_acc0 = 0.0f;
                float up_acc0 = 0.0f;
                float gate_acc1 = 0.0f;
                float up_acc1 = 0.0f;
                float gate_acc2 = 0.0f;
                float up_acc2 = 0.0f;
                float gate_acc3 = 0.0f;
                float up_acc3 = 0.0f;

                if (row < intermediate_size && quad_idx < total_quads) {

                    const auto& slot = slots[quad_idx * 4];
                    const int token0 = token_ids[quad_idx * 4];
                    const int token1 = token_ids[quad_idx * 4 + 1];
                    const int token2 = token_ids[quad_idx * 4 + 2];
                    const int token3 = token_ids[quad_idx * 4 + 3];
                    const bf16* x_token0 = x + static_cast<size_t>(token0) * in_features;
                    const bf16* x_token1 = x + static_cast<size_t>(token1) * in_features;
                    const bf16* x_token2 = x + static_cast<size_t>(token2) * in_features;
                    const bf16* x_token3 = x + static_cast<size_t>(token3) * in_features;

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
                        const vec8 in_v0 = *reinterpret_cast<const vec8*>(x_token0 + byte_offset * 2);
                        const vec8 in_v1 = *reinterpret_cast<const vec8*>(x_token1 + byte_offset * 2);
                        const vec8 in_v2 = *reinterpret_cast<const vec8*>(x_token2 + byte_offset * 2);
                        const vec8 in_v3 = *reinterpret_cast<const vec8*>(x_token3 + byte_offset * 2);

                        const uint8_t gb0 = static_cast<uint8_t>(g4);
                        const uint8_t gb1 = static_cast<uint8_t>(g4 >> 8);
                        const uint8_t gb2 = static_cast<uint8_t>(g4 >> 16);
                        const uint8_t gb3 = static_cast<uint8_t>(g4 >> 24);
                        const uint8_t ub0 = static_cast<uint8_t>(u4);
                        const uint8_t ub1 = static_cast<uint8_t>(u4 >> 8);
                        const uint8_t ub2 = static_cast<uint8_t>(u4 >> 16);
                        const uint8_t ub3 = static_cast<uint8_t>(u4 >> 24);

                        const float gw0 = static_cast<float>(gb0 >> 4) *  ga;
                        const float gw1 = static_cast<float>(gb0 & 0xF) *  ga;
                        const float gw2 = static_cast<float>(gb1 >> 4) *  ga;
                        const float gw3 = static_cast<float>(gb1 & 0xF) *  ga;
                        const float gw4 = static_cast<float>(gb2 >> 4) *  ga;
                        const float gw5 = static_cast<float>(gb2 & 0xF) *  ga;
                        const float gw6 = static_cast<float>(gb3 >> 4) *  ga;
                        const float gw7 = static_cast<float>(gb3 & 0xF) *  ga;

                        gate_acc0 = sycl::fma(static_cast<float>(in_v0[0]), gw0, gate_acc0);
                        gate_acc1 = sycl::fma(static_cast<float>(in_v1[0]), gw0, gate_acc1);
                        gate_acc2 = sycl::fma(static_cast<float>(in_v2[0]), gw0, gate_acc2);
                        gate_acc3 = sycl::fma(static_cast<float>(in_v3[0]), gw0, gate_acc3);
                        gate_acc0 = sycl::fma(static_cast<float>(in_v0[1]), gw1, gate_acc0);
                        gate_acc1 = sycl::fma(static_cast<float>(in_v1[1]), gw1, gate_acc1);
                        gate_acc2 = sycl::fma(static_cast<float>(in_v2[1]), gw1, gate_acc2);
                        gate_acc3 = sycl::fma(static_cast<float>(in_v3[1]), gw1, gate_acc3);
                        gate_acc0 = sycl::fma(static_cast<float>(in_v0[2]), gw2, gate_acc0);
                        gate_acc1 = sycl::fma(static_cast<float>(in_v1[2]), gw2, gate_acc1);
                        gate_acc2 = sycl::fma(static_cast<float>(in_v2[2]), gw2, gate_acc2);
                        gate_acc3 = sycl::fma(static_cast<float>(in_v3[2]), gw2, gate_acc3);
                        gate_acc0 = sycl::fma(static_cast<float>(in_v0[3]), gw3, gate_acc0);
                        gate_acc1 = sycl::fma(static_cast<float>(in_v1[3]), gw3, gate_acc1);
                        gate_acc2 = sycl::fma(static_cast<float>(in_v2[3]), gw3, gate_acc2);
                        gate_acc3 = sycl::fma(static_cast<float>(in_v3[3]), gw3, gate_acc3);
                        gate_acc0 = sycl::fma(static_cast<float>(in_v0[4]), gw4, gate_acc0);
                        gate_acc1 = sycl::fma(static_cast<float>(in_v1[4]), gw4, gate_acc1);
                        gate_acc2 = sycl::fma(static_cast<float>(in_v2[4]), gw4, gate_acc2);
                        gate_acc3 = sycl::fma(static_cast<float>(in_v3[4]), gw4, gate_acc3);
                        gate_acc0 = sycl::fma(static_cast<float>(in_v0[5]), gw5, gate_acc0);
                        gate_acc1 = sycl::fma(static_cast<float>(in_v1[5]), gw5, gate_acc1);
                        gate_acc2 = sycl::fma(static_cast<float>(in_v2[5]), gw5, gate_acc2);
                        gate_acc3 = sycl::fma(static_cast<float>(in_v3[5]), gw5, gate_acc3);
                        gate_acc0 = sycl::fma(static_cast<float>(in_v0[6]), gw6, gate_acc0);
                        gate_acc1 = sycl::fma(static_cast<float>(in_v1[6]), gw6, gate_acc1);
                        gate_acc2 = sycl::fma(static_cast<float>(in_v2[6]), gw6, gate_acc2);
                        gate_acc3 = sycl::fma(static_cast<float>(in_v3[6]), gw6, gate_acc3);
                        gate_acc0 = sycl::fma(static_cast<float>(in_v0[7]), gw7, gate_acc0);
                        gate_acc1 = sycl::fma(static_cast<float>(in_v1[7]), gw7, gate_acc1);
                        gate_acc2 = sycl::fma(static_cast<float>(in_v2[7]), gw7, gate_acc2);
                        gate_acc3 = sycl::fma(static_cast<float>(in_v3[7]), gw7, gate_acc3);

                        const float uw0 = static_cast<float>(ub0 >> 4) *  ua;
                        const float uw1 = static_cast<float>(ub0 & 0xF) *  ua;
                        const float uw2 = static_cast<float>(ub1 >> 4) *  ua;
                        const float uw3 = static_cast<float>(ub1 & 0xF) *  ua;
                        const float uw4 = static_cast<float>(ub2 >> 4) *  ua;
                        const float uw5 = static_cast<float>(ub2 & 0xF) *  ua;
                        const float uw6 = static_cast<float>(ub3 >> 4) *  ua;
                        const float uw7 = static_cast<float>(ub3 & 0xF) *  ua;

                        up_acc0 = sycl::fma(static_cast<float>(in_v0[0]), uw0, up_acc0);
                        up_acc1 = sycl::fma(static_cast<float>(in_v1[0]), uw0, up_acc1);
                        up_acc2 = sycl::fma(static_cast<float>(in_v2[0]), uw0, up_acc2);
                        up_acc3 = sycl::fma(static_cast<float>(in_v3[0]), uw0, up_acc3);
                        up_acc0 = sycl::fma(static_cast<float>(in_v0[1]), uw1, up_acc0);
                        up_acc1 = sycl::fma(static_cast<float>(in_v1[1]), uw1, up_acc1);
                        up_acc2 = sycl::fma(static_cast<float>(in_v2[1]), uw1, up_acc2);
                        up_acc3 = sycl::fma(static_cast<float>(in_v3[1]), uw1, up_acc3);
                        up_acc0 = sycl::fma(static_cast<float>(in_v0[2]), uw2, up_acc0);
                        up_acc1 = sycl::fma(static_cast<float>(in_v1[2]), uw2, up_acc1);
                        up_acc2 = sycl::fma(static_cast<float>(in_v2[2]), uw2, up_acc2);
                        up_acc3 = sycl::fma(static_cast<float>(in_v3[2]), uw2, up_acc3);
                        up_acc0 = sycl::fma(static_cast<float>(in_v0[3]), uw3, up_acc0);
                        up_acc1 = sycl::fma(static_cast<float>(in_v1[3]), uw3, up_acc1);
                        up_acc2 = sycl::fma(static_cast<float>(in_v2[3]), uw3, up_acc2);
                        up_acc3 = sycl::fma(static_cast<float>(in_v3[3]), uw3, up_acc3);
                        up_acc0 = sycl::fma(static_cast<float>(in_v0[4]), uw4, up_acc0);
                        up_acc1 = sycl::fma(static_cast<float>(in_v1[4]), uw4, up_acc1);
                        up_acc2 = sycl::fma(static_cast<float>(in_v2[4]), uw4, up_acc2);
                        up_acc3 = sycl::fma(static_cast<float>(in_v3[4]), uw4, up_acc3);
                        up_acc0 = sycl::fma(static_cast<float>(in_v0[5]), uw5, up_acc0);
                        up_acc1 = sycl::fma(static_cast<float>(in_v1[5]), uw5, up_acc1);
                        up_acc2 = sycl::fma(static_cast<float>(in_v2[5]), uw5, up_acc2);
                        up_acc3 = sycl::fma(static_cast<float>(in_v3[5]), uw5, up_acc3);
                        up_acc0 = sycl::fma(static_cast<float>(in_v0[6]), uw6, up_acc0);
                        up_acc1 = sycl::fma(static_cast<float>(in_v1[6]), uw6, up_acc1);
                        up_acc2 = sycl::fma(static_cast<float>(in_v2[6]), uw6, up_acc2);
                        up_acc3 = sycl::fma(static_cast<float>(in_v3[6]), uw6, up_acc3);
                        up_acc0 = sycl::fma(static_cast<float>(in_v0[7]), uw7, up_acc0);
                        up_acc1 = sycl::fma(static_cast<float>(in_v1[7]), uw7, up_acc1);
                        up_acc2 = sycl::fma(static_cast<float>(in_v2[7]), uw7, up_acc2);
                        up_acc3 = sycl::fma(static_cast<float>(in_v3[7]), uw7, up_acc3);
                    }
                }

                float gate_sum0 = sycl::reduce_over_group(item.get_sub_group(), gate_acc0, sycl::plus<>());
                float up_sum0 = sycl::reduce_over_group(item.get_sub_group(), up_acc0, sycl::plus<>());
                float gate_sum1 = sycl::reduce_over_group(item.get_sub_group(), gate_acc1, sycl::plus<>());
                float up_sum1 = sycl::reduce_over_group(item.get_sub_group(), up_acc1, sycl::plus<>());
                float gate_sum2 = sycl::reduce_over_group(item.get_sub_group(), gate_acc2, sycl::plus<>());
                float up_sum2 = sycl::reduce_over_group(item.get_sub_group(), up_acc2, sycl::plus<>());
                float gate_sum3 = sycl::reduce_over_group(item.get_sub_group(), gate_acc3, sycl::plus<>());
                float up_sum3 = sycl::reduce_over_group(item.get_sub_group(), up_acc3, sycl::plus<>());

                if (sg_lane == 0 && row < intermediate_size && quad_idx < total_quads) {

                    const int token0 = token_ids[quad_idx * 4];
                    const int rank0 = ranks[quad_idx * 4];
                    const float silu_gate0 = gate_sum0 / (1.0f + sycl::native::exp(-gate_sum0));
                    const size_t out_pos0 = (static_cast<size_t>(token0) * top_k + rank0) * intermediate_size + row;
                    h[out_pos0] = bf16(silu_gate0 * up_sum0);

                    const int token1 = token_ids[quad_idx * 4 + 1];
                    const int rank1 = ranks[quad_idx * 4 + 1];
                    const float silu_gate1 = gate_sum1 / (1.0f + sycl::native::exp(-gate_sum1));
                    const size_t out_pos1 = (static_cast<size_t>(token1) * top_k + rank1) * intermediate_size + row;
                    h[out_pos1] = bf16(silu_gate1 * up_sum1);

                    const int token2 = token_ids[quad_idx * 4 + 2];
                    const int rank2 = ranks[quad_idx * 4 + 2];
                    const float silu_gate2 = gate_sum2 / (1.0f + sycl::native::exp(-gate_sum2));
                    const size_t out_pos2 = (static_cast<size_t>(token2) * top_k + rank2) * intermediate_size + row;
                    h[out_pos2] = bf16(silu_gate2 * up_sum2);

                    const int token3 = token_ids[quad_idx * 4 + 3];
                    const int rank3 = ranks[quad_idx * 4 + 3];
                    const float silu_gate3 = gate_sum3 / (1.0f + sycl::native::exp(-gate_sum3));
                    const size_t out_pos3 = (static_cast<size_t>(token3) * top_k + rank3) * intermediate_size + row;
                    h[out_pos3] = bf16(silu_gate3 * up_sum3);
                }
            });
    });
}


template <bool UseNested, bool FixedNested256 = false>
sycl::event launch_moe_expert_major_prefill_gate_up_4token_wgshare_slm(
    Context& ctx,
    const MoeExpertSlotDev* slots,
    const int* token_ids,
    const int* ranks,
    const float* quant_map,
    const bf16* x,
    bf16* h,
    int total_quads,
    int top_k,
    int in_features,
    int intermediate_size,
    int blocksize,
    const sycl::event* dep_event = nullptr) {
    constexpr int ShareQuads = 4;
    const int packed_bytes_per_row = in_features / 2;
    const int blocks_per_row = in_features / blocksize;
    constexpr size_t wg_size = 256;
    constexpr size_t sub_group_size = 16;
    constexpr size_t rows_per_wg = (wg_size / sub_group_size) / static_cast<size_t>(ShareQuads);
    const int row_blocks = (intermediate_size + static_cast<int>(rows_per_wg) - 1) / static_cast<int>(rows_per_wg);
    const int quad_groups = (total_quads + ShareQuads - 1) / ShareQuads;
    const size_t num_groups = static_cast<size_t>(row_blocks) * static_cast<size_t>(quad_groups);
    const int stride = static_cast<int>(sub_group_size) * 4;
    // Full 64-byte chunks are processed with a uniform trip count so the
    // producer/consumer barriers stay workgroup-uniform; only the per-lane
    // remainder uses the original per-lane loop bound.
    const int full_tiles = packed_bytes_per_row / 64;

    return ctx.queue().submit([&](sycl::handler& cgh) {
        if (dep_event && *dep_event != sycl::event{}) {
            cgh.depends_on(*dep_event);
        }
        sycl::local_accessor<float, 1> qmap(sycl::range<1>(16), cgh);
        // [row group][gate|up][16 lanes * 9-float padded tile] = 1152 floats.
        sycl::local_accessor<float, 1> weight_tile(
            sycl::range<1>(rows_per_wg * 2 * sub_group_size * 9), cgh);
        sycl::local_accessor<int, 1> expert_shared(sycl::range<1>(rows_per_wg), cgh);

        cgh.parallel_for(
            sycl::nd_range<1>(num_groups * wg_size, wg_size),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                using vec8 = sycl::vec<bf16, 8>;
                const int lid = static_cast<int>(item.get_local_id(0));
                const int sg_id = lid / static_cast<int>(sub_group_size);
                const int sg_lane = lid % static_cast<int>(sub_group_size);
                const int row_group = sg_id / ShareQuads;
                const int sg_in_group = sg_id % ShareQuads;
                const int row_block = static_cast<int>(item.get_group(0)) / quad_groups;
                const int quad_group = static_cast<int>(item.get_group(0)) % quad_groups;
                const int row = row_block * static_cast<int>(rows_per_wg) + row_group;
                const int quad_idx = quad_group * ShareQuads + sg_in_group;

                if (lid < 16) {
                    qmap[lid] = quant_map ? quant_map[lid] : kDefaultNf4QuantMap[lid];
                }
                if (lid < static_cast<int>(rows_per_wg)) {
                    int same = 0;
                    const int first_quad = quad_group * ShareQuads;
                    if (first_quad < total_quads) {
                        same = 1;
                        const uint8_t* base = slots[first_quad * 4].gate_up_packed;
                        for (int i = 1; i < ShareQuads; ++i) {
                            if (first_quad + i >= total_quads ||
                                slots[(first_quad + i) * 4].gate_up_packed != base) {
                                same = 0;
                                break;
                            }
                        }
                    }
                    expert_shared[lid] = same;
                }
                item.barrier(sycl::access::fence_space::local_space);

                float gate_acc0 = 0.0f;
                float up_acc0 = 0.0f;
                float gate_acc1 = 0.0f;
                float up_acc1 = 0.0f;
                float gate_acc2 = 0.0f;
                float up_acc2 = 0.0f;
                float gate_acc3 = 0.0f;
                float up_acc3 = 0.0f;

                const bool row_valid = row < intermediate_size;
                const bool consume = row_valid && quad_idx < total_quads;
                const bool shared_path =
                    row_valid && blocksize == 64 && expert_shared[row_group] != 0;
                const size_t gate_byte_base = static_cast<size_t>(row) * packed_bytes_per_row;
                const size_t gate_block_base = static_cast<size_t>(row) * blocks_per_row;
                const size_t up_byte_base =
                    static_cast<size_t>(row + intermediate_size) * packed_bytes_per_row;
                const size_t up_block_base =
                    static_cast<size_t>(row + intermediate_size) * blocks_per_row;
                float* gate_tile = &weight_tile[row_group * 2 * static_cast<int>(sub_group_size) * 9];
                float* up_tile = &weight_tile[(row_group * 2 + 1) * static_cast<int>(sub_group_size) * 9];
                const bf16* x_token0 = x;
                const bf16* x_token1 = x;
                const bf16* x_token2 = x;
                const bf16* x_token3 = x;
                if (consume) {
                    x_token0 = x + static_cast<size_t>(token_ids[quad_idx * 4]) * in_features;
                    x_token1 = x + static_cast<size_t>(token_ids[quad_idx * 4 + 1]) * in_features;
                    x_token2 = x + static_cast<size_t>(token_ids[quad_idx * 4 + 2]) * in_features;
                    x_token3 = x + static_cast<size_t>(token_ids[quad_idx * 4 + 3]) * in_features;
                }

                for (int t = 0; t < full_tiles; ++t) {
                    const int byte_offset = sg_lane * 4 + 64 * t;
                    if (shared_path) {
                        const auto& slot = slots[(quad_group * ShareQuads) * 4];
                        float ga_lo = 0.0f;
                        float ga_hi = 0.0f;
                        float ua_lo = 0.0f;
                        float ua_hi = 0.0f;
                        const size_t gate_scale = gate_block_base + 2 * t;
                        const size_t up_scale = up_block_base + 2 * t;
                        if (sg_lane == 0) {
                            ga_lo = load_expert_absmax<UseNested, FixedNested256>(
                                slot.gate_up_absmax, slot.gate_up_nested, gate_scale);
                        } else if (sg_lane == 1) {
                            ga_hi = load_expert_absmax<UseNested, FixedNested256>(
                                slot.gate_up_absmax, slot.gate_up_nested, gate_scale + 1);
                        } else if (sg_lane == 2) {
                            ua_lo = load_expert_absmax<UseNested, FixedNested256>(
                                slot.gate_up_absmax, slot.gate_up_nested, up_scale);
                        } else if (sg_lane == 3) {
                            ua_hi = load_expert_absmax<UseNested, FixedNested256>(
                                slot.gate_up_absmax, slot.gate_up_nested, up_scale + 1);
                        }
                        const auto prod_sg = item.get_sub_group();
                        ga_lo = sycl::group_broadcast(prod_sg, ga_lo, 0);
                        ga_hi = sycl::group_broadcast(prod_sg, ga_hi, 1);
                        ua_lo = sycl::group_broadcast(prod_sg, ua_lo, 2);
                        ua_hi = sycl::group_broadcast(prod_sg, ua_hi, 3);
                        const int producer_lane =
                            sg_in_group * static_cast<int>(sub_group_size) + sg_lane;
                        const float ga_prod = producer_lane < 32 ? ga_lo : ga_hi;
                        const float ua_prod = producer_lane < 32 ? ua_lo : ua_hi;
                        const uint8_t gate_byte = slot.gate_up_packed[
                            gate_byte_base + static_cast<size_t>(64 * t + producer_lane)];
                        const uint8_t up_byte = slot.gate_up_packed[
                            up_byte_base + static_cast<size_t>(64 * t + producer_lane)];
                        const int tile_slot = (producer_lane / 4) * 9 + 2 * (producer_lane % 4);
                        gate_tile[tile_slot] = qmap[gate_byte >> 4] * ga_prod;
                        gate_tile[tile_slot + 1] = qmap[gate_byte & 0xF] * ga_prod;
                        up_tile[tile_slot] = qmap[up_byte >> 4] * ua_prod;
                        up_tile[tile_slot + 1] = qmap[up_byte & 0xF] * ua_prod;
                    }
                    item.barrier(sycl::access::fence_space::local_space);

                    float gw0 = 0.0f;
                    float gw1 = 0.0f;
                    float gw2 = 0.0f;
                    float gw3 = 0.0f;
                    float gw4 = 0.0f;
                    float gw5 = 0.0f;
                    float gw6 = 0.0f;
                    float gw7 = 0.0f;
                    float uw0 = 0.0f;
                    float uw1 = 0.0f;
                    float uw2 = 0.0f;
                    float uw3 = 0.0f;
                    float uw4 = 0.0f;
                    float uw5 = 0.0f;
                    float uw6 = 0.0f;
                    float uw7 = 0.0f;
                    if (shared_path) {
                        if (consume) {
                            const int tile_base = sg_lane * 9;
                            gw0 = gate_tile[tile_base + 0];
                            gw1 = gate_tile[tile_base + 1];
                            gw2 = gate_tile[tile_base + 2];
                            gw3 = gate_tile[tile_base + 3];
                            gw4 = gate_tile[tile_base + 4];
                            gw5 = gate_tile[tile_base + 5];
                            gw6 = gate_tile[tile_base + 6];
                            gw7 = gate_tile[tile_base + 7];
                            uw0 = up_tile[tile_base + 0];
                            uw1 = up_tile[tile_base + 1];
                            uw2 = up_tile[tile_base + 2];
                            uw3 = up_tile[tile_base + 3];
                            uw4 = up_tile[tile_base + 4];
                            uw5 = up_tile[tile_base + 5];
                            uw6 = up_tile[tile_base + 6];
                            uw7 = up_tile[tile_base + 7];
                        }
                    } else if (consume) {
                        const auto& slot = slots[quad_idx * 4];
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

                        const uint8_t gb0 = static_cast<uint8_t>(g4);
                        const uint8_t gb1 = static_cast<uint8_t>(g4 >> 8);
                        const uint8_t gb2 = static_cast<uint8_t>(g4 >> 16);
                        const uint8_t gb3 = static_cast<uint8_t>(g4 >> 24);
                        const uint8_t ub0 = static_cast<uint8_t>(u4);
                        const uint8_t ub1 = static_cast<uint8_t>(u4 >> 8);
                        const uint8_t ub2 = static_cast<uint8_t>(u4 >> 16);
                        const uint8_t ub3 = static_cast<uint8_t>(u4 >> 24);

                        gw0 = qmap[gb0 >> 4] * ga;
                        gw1 = qmap[gb0 & 0xF] * ga;
                        gw2 = qmap[gb1 >> 4] * ga;
                        gw3 = qmap[gb1 & 0xF] * ga;
                        gw4 = qmap[gb2 >> 4] * ga;
                        gw5 = qmap[gb2 & 0xF] * ga;
                        gw6 = qmap[gb3 >> 4] * ga;
                        gw7 = qmap[gb3 & 0xF] * ga;

                        uw0 = qmap[ub0 >> 4] * ua;
                        uw1 = qmap[ub0 & 0xF] * ua;
                        uw2 = qmap[ub1 >> 4] * ua;
                        uw3 = qmap[ub1 & 0xF] * ua;
                        uw4 = qmap[ub2 >> 4] * ua;
                        uw5 = qmap[ub2 & 0xF] * ua;
                        uw6 = qmap[ub3 >> 4] * ua;
                        uw7 = qmap[ub3 & 0xF] * ua;
                    }
                    if (consume) {
                        const vec8 in_v0 = *reinterpret_cast<const vec8*>(x_token0 + byte_offset * 2);
                        const vec8 in_v1 = *reinterpret_cast<const vec8*>(x_token1 + byte_offset * 2);
                        const vec8 in_v2 = *reinterpret_cast<const vec8*>(x_token2 + byte_offset * 2);
                        const vec8 in_v3 = *reinterpret_cast<const vec8*>(x_token3 + byte_offset * 2);

                        gate_acc0 = sycl::fma(static_cast<float>(in_v0[0]), gw0, gate_acc0);
                        gate_acc1 = sycl::fma(static_cast<float>(in_v1[0]), gw0, gate_acc1);
                        gate_acc2 = sycl::fma(static_cast<float>(in_v2[0]), gw0, gate_acc2);
                        gate_acc3 = sycl::fma(static_cast<float>(in_v3[0]), gw0, gate_acc3);
                        gate_acc0 = sycl::fma(static_cast<float>(in_v0[1]), gw1, gate_acc0);
                        gate_acc1 = sycl::fma(static_cast<float>(in_v1[1]), gw1, gate_acc1);
                        gate_acc2 = sycl::fma(static_cast<float>(in_v2[1]), gw1, gate_acc2);
                        gate_acc3 = sycl::fma(static_cast<float>(in_v3[1]), gw1, gate_acc3);
                        gate_acc0 = sycl::fma(static_cast<float>(in_v0[2]), gw2, gate_acc0);
                        gate_acc1 = sycl::fma(static_cast<float>(in_v1[2]), gw2, gate_acc1);
                        gate_acc2 = sycl::fma(static_cast<float>(in_v2[2]), gw2, gate_acc2);
                        gate_acc3 = sycl::fma(static_cast<float>(in_v3[2]), gw2, gate_acc3);
                        gate_acc0 = sycl::fma(static_cast<float>(in_v0[3]), gw3, gate_acc0);
                        gate_acc1 = sycl::fma(static_cast<float>(in_v1[3]), gw3, gate_acc1);
                        gate_acc2 = sycl::fma(static_cast<float>(in_v2[3]), gw3, gate_acc2);
                        gate_acc3 = sycl::fma(static_cast<float>(in_v3[3]), gw3, gate_acc3);
                        gate_acc0 = sycl::fma(static_cast<float>(in_v0[4]), gw4, gate_acc0);
                        gate_acc1 = sycl::fma(static_cast<float>(in_v1[4]), gw4, gate_acc1);
                        gate_acc2 = sycl::fma(static_cast<float>(in_v2[4]), gw4, gate_acc2);
                        gate_acc3 = sycl::fma(static_cast<float>(in_v3[4]), gw4, gate_acc3);
                        gate_acc0 = sycl::fma(static_cast<float>(in_v0[5]), gw5, gate_acc0);
                        gate_acc1 = sycl::fma(static_cast<float>(in_v1[5]), gw5, gate_acc1);
                        gate_acc2 = sycl::fma(static_cast<float>(in_v2[5]), gw5, gate_acc2);
                        gate_acc3 = sycl::fma(static_cast<float>(in_v3[5]), gw5, gate_acc3);
                        gate_acc0 = sycl::fma(static_cast<float>(in_v0[6]), gw6, gate_acc0);
                        gate_acc1 = sycl::fma(static_cast<float>(in_v1[6]), gw6, gate_acc1);
                        gate_acc2 = sycl::fma(static_cast<float>(in_v2[6]), gw6, gate_acc2);
                        gate_acc3 = sycl::fma(static_cast<float>(in_v3[6]), gw6, gate_acc3);
                        gate_acc0 = sycl::fma(static_cast<float>(in_v0[7]), gw7, gate_acc0);
                        gate_acc1 = sycl::fma(static_cast<float>(in_v1[7]), gw7, gate_acc1);
                        gate_acc2 = sycl::fma(static_cast<float>(in_v2[7]), gw7, gate_acc2);
                        gate_acc3 = sycl::fma(static_cast<float>(in_v3[7]), gw7, gate_acc3);

                        up_acc0 = sycl::fma(static_cast<float>(in_v0[0]), uw0, up_acc0);
                        up_acc1 = sycl::fma(static_cast<float>(in_v1[0]), uw0, up_acc1);
                        up_acc2 = sycl::fma(static_cast<float>(in_v2[0]), uw0, up_acc2);
                        up_acc3 = sycl::fma(static_cast<float>(in_v3[0]), uw0, up_acc3);
                        up_acc0 = sycl::fma(static_cast<float>(in_v0[1]), uw1, up_acc0);
                        up_acc1 = sycl::fma(static_cast<float>(in_v1[1]), uw1, up_acc1);
                        up_acc2 = sycl::fma(static_cast<float>(in_v2[1]), uw1, up_acc2);
                        up_acc3 = sycl::fma(static_cast<float>(in_v3[1]), uw1, up_acc3);
                        up_acc0 = sycl::fma(static_cast<float>(in_v0[2]), uw2, up_acc0);
                        up_acc1 = sycl::fma(static_cast<float>(in_v1[2]), uw2, up_acc1);
                        up_acc2 = sycl::fma(static_cast<float>(in_v2[2]), uw2, up_acc2);
                        up_acc3 = sycl::fma(static_cast<float>(in_v3[2]), uw2, up_acc3);
                        up_acc0 = sycl::fma(static_cast<float>(in_v0[3]), uw3, up_acc0);
                        up_acc1 = sycl::fma(static_cast<float>(in_v1[3]), uw3, up_acc1);
                        up_acc2 = sycl::fma(static_cast<float>(in_v2[3]), uw3, up_acc2);
                        up_acc3 = sycl::fma(static_cast<float>(in_v3[3]), uw3, up_acc3);
                        up_acc0 = sycl::fma(static_cast<float>(in_v0[4]), uw4, up_acc0);
                        up_acc1 = sycl::fma(static_cast<float>(in_v1[4]), uw4, up_acc1);
                        up_acc2 = sycl::fma(static_cast<float>(in_v2[4]), uw4, up_acc2);
                        up_acc3 = sycl::fma(static_cast<float>(in_v3[4]), uw4, up_acc3);
                        up_acc0 = sycl::fma(static_cast<float>(in_v0[5]), uw5, up_acc0);
                        up_acc1 = sycl::fma(static_cast<float>(in_v1[5]), uw5, up_acc1);
                        up_acc2 = sycl::fma(static_cast<float>(in_v2[5]), uw5, up_acc2);
                        up_acc3 = sycl::fma(static_cast<float>(in_v3[5]), uw5, up_acc3);
                        up_acc0 = sycl::fma(static_cast<float>(in_v0[6]), uw6, up_acc0);
                        up_acc1 = sycl::fma(static_cast<float>(in_v1[6]), uw6, up_acc1);
                        up_acc2 = sycl::fma(static_cast<float>(in_v2[6]), uw6, up_acc2);
                        up_acc3 = sycl::fma(static_cast<float>(in_v3[6]), uw6, up_acc3);
                        up_acc0 = sycl::fma(static_cast<float>(in_v0[7]), uw7, up_acc0);
                        up_acc1 = sycl::fma(static_cast<float>(in_v1[7]), uw7, up_acc1);
                        up_acc2 = sycl::fma(static_cast<float>(in_v2[7]), uw7, up_acc2);
                        up_acc3 = sycl::fma(static_cast<float>(in_v3[7]), uw7, up_acc3);
                    }
                    item.barrier(sycl::access::fence_space::local_space);
                }

                if (consume) {
                    for (int byte_offset = sg_lane * 4 + 64 * full_tiles;
                         byte_offset + 3 < packed_bytes_per_row; byte_offset += stride) {
                        const auto& slot = slots[quad_idx * 4];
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
                        const vec8 in_v0 = *reinterpret_cast<const vec8*>(x_token0 + byte_offset * 2);
                        const vec8 in_v1 = *reinterpret_cast<const vec8*>(x_token1 + byte_offset * 2);
                        const vec8 in_v2 = *reinterpret_cast<const vec8*>(x_token2 + byte_offset * 2);
                        const vec8 in_v3 = *reinterpret_cast<const vec8*>(x_token3 + byte_offset * 2);

                        const uint8_t gb0 = static_cast<uint8_t>(g4);
                        const uint8_t gb1 = static_cast<uint8_t>(g4 >> 8);
                        const uint8_t gb2 = static_cast<uint8_t>(g4 >> 16);
                        const uint8_t gb3 = static_cast<uint8_t>(g4 >> 24);
                        const uint8_t ub0 = static_cast<uint8_t>(u4);
                        const uint8_t ub1 = static_cast<uint8_t>(u4 >> 8);
                        const uint8_t ub2 = static_cast<uint8_t>(u4 >> 16);
                        const uint8_t ub3 = static_cast<uint8_t>(u4 >> 24);

                        const float gw0 = qmap[gb0 >> 4] * ga;
                        const float gw1 = qmap[gb0 & 0xF] * ga;
                        const float gw2 = qmap[gb1 >> 4] * ga;
                        const float gw3 = qmap[gb1 & 0xF] * ga;
                        const float gw4 = qmap[gb2 >> 4] * ga;
                        const float gw5 = qmap[gb2 & 0xF] * ga;
                        const float gw6 = qmap[gb3 >> 4] * ga;
                        const float gw7 = qmap[gb3 & 0xF] * ga;

                        gate_acc0 = sycl::fma(static_cast<float>(in_v0[0]), gw0, gate_acc0);
                        gate_acc1 = sycl::fma(static_cast<float>(in_v1[0]), gw0, gate_acc1);
                        gate_acc2 = sycl::fma(static_cast<float>(in_v2[0]), gw0, gate_acc2);
                        gate_acc3 = sycl::fma(static_cast<float>(in_v3[0]), gw0, gate_acc3);
                        gate_acc0 = sycl::fma(static_cast<float>(in_v0[1]), gw1, gate_acc0);
                        gate_acc1 = sycl::fma(static_cast<float>(in_v1[1]), gw1, gate_acc1);
                        gate_acc2 = sycl::fma(static_cast<float>(in_v2[1]), gw1, gate_acc2);
                        gate_acc3 = sycl::fma(static_cast<float>(in_v3[1]), gw1, gate_acc3);
                        gate_acc0 = sycl::fma(static_cast<float>(in_v0[2]), gw2, gate_acc0);
                        gate_acc1 = sycl::fma(static_cast<float>(in_v1[2]), gw2, gate_acc1);
                        gate_acc2 = sycl::fma(static_cast<float>(in_v2[2]), gw2, gate_acc2);
                        gate_acc3 = sycl::fma(static_cast<float>(in_v3[2]), gw2, gate_acc3);
                        gate_acc0 = sycl::fma(static_cast<float>(in_v0[3]), gw3, gate_acc0);
                        gate_acc1 = sycl::fma(static_cast<float>(in_v1[3]), gw3, gate_acc1);
                        gate_acc2 = sycl::fma(static_cast<float>(in_v2[3]), gw3, gate_acc2);
                        gate_acc3 = sycl::fma(static_cast<float>(in_v3[3]), gw3, gate_acc3);
                        gate_acc0 = sycl::fma(static_cast<float>(in_v0[4]), gw4, gate_acc0);
                        gate_acc1 = sycl::fma(static_cast<float>(in_v1[4]), gw4, gate_acc1);
                        gate_acc2 = sycl::fma(static_cast<float>(in_v2[4]), gw4, gate_acc2);
                        gate_acc3 = sycl::fma(static_cast<float>(in_v3[4]), gw4, gate_acc3);
                        gate_acc0 = sycl::fma(static_cast<float>(in_v0[5]), gw5, gate_acc0);
                        gate_acc1 = sycl::fma(static_cast<float>(in_v1[5]), gw5, gate_acc1);
                        gate_acc2 = sycl::fma(static_cast<float>(in_v2[5]), gw5, gate_acc2);
                        gate_acc3 = sycl::fma(static_cast<float>(in_v3[5]), gw5, gate_acc3);
                        gate_acc0 = sycl::fma(static_cast<float>(in_v0[6]), gw6, gate_acc0);
                        gate_acc1 = sycl::fma(static_cast<float>(in_v1[6]), gw6, gate_acc1);
                        gate_acc2 = sycl::fma(static_cast<float>(in_v2[6]), gw6, gate_acc2);
                        gate_acc3 = sycl::fma(static_cast<float>(in_v3[6]), gw6, gate_acc3);
                        gate_acc0 = sycl::fma(static_cast<float>(in_v0[7]), gw7, gate_acc0);
                        gate_acc1 = sycl::fma(static_cast<float>(in_v1[7]), gw7, gate_acc1);
                        gate_acc2 = sycl::fma(static_cast<float>(in_v2[7]), gw7, gate_acc2);
                        gate_acc3 = sycl::fma(static_cast<float>(in_v3[7]), gw7, gate_acc3);

                        const float uw0 = qmap[ub0 >> 4] * ua;
                        const float uw1 = qmap[ub0 & 0xF] * ua;
                        const float uw2 = qmap[ub1 >> 4] * ua;
                        const float uw3 = qmap[ub1 & 0xF] * ua;
                        const float uw4 = qmap[ub2 >> 4] * ua;
                        const float uw5 = qmap[ub2 & 0xF] * ua;
                        const float uw6 = qmap[ub3 >> 4] * ua;
                        const float uw7 = qmap[ub3 & 0xF] * ua;

                        up_acc0 = sycl::fma(static_cast<float>(in_v0[0]), uw0, up_acc0);
                        up_acc1 = sycl::fma(static_cast<float>(in_v1[0]), uw0, up_acc1);
                        up_acc2 = sycl::fma(static_cast<float>(in_v2[0]), uw0, up_acc2);
                        up_acc3 = sycl::fma(static_cast<float>(in_v3[0]), uw0, up_acc3);
                        up_acc0 = sycl::fma(static_cast<float>(in_v0[1]), uw1, up_acc0);
                        up_acc1 = sycl::fma(static_cast<float>(in_v1[1]), uw1, up_acc1);
                        up_acc2 = sycl::fma(static_cast<float>(in_v2[1]), uw1, up_acc2);
                        up_acc3 = sycl::fma(static_cast<float>(in_v3[1]), uw1, up_acc3);
                        up_acc0 = sycl::fma(static_cast<float>(in_v0[2]), uw2, up_acc0);
                        up_acc1 = sycl::fma(static_cast<float>(in_v1[2]), uw2, up_acc1);
                        up_acc2 = sycl::fma(static_cast<float>(in_v2[2]), uw2, up_acc2);
                        up_acc3 = sycl::fma(static_cast<float>(in_v3[2]), uw2, up_acc3);
                        up_acc0 = sycl::fma(static_cast<float>(in_v0[3]), uw3, up_acc0);
                        up_acc1 = sycl::fma(static_cast<float>(in_v1[3]), uw3, up_acc1);
                        up_acc2 = sycl::fma(static_cast<float>(in_v2[3]), uw3, up_acc2);
                        up_acc3 = sycl::fma(static_cast<float>(in_v3[3]), uw3, up_acc3);
                        up_acc0 = sycl::fma(static_cast<float>(in_v0[4]), uw4, up_acc0);
                        up_acc1 = sycl::fma(static_cast<float>(in_v1[4]), uw4, up_acc1);
                        up_acc2 = sycl::fma(static_cast<float>(in_v2[4]), uw4, up_acc2);
                        up_acc3 = sycl::fma(static_cast<float>(in_v3[4]), uw4, up_acc3);
                        up_acc0 = sycl::fma(static_cast<float>(in_v0[5]), uw5, up_acc0);
                        up_acc1 = sycl::fma(static_cast<float>(in_v1[5]), uw5, up_acc1);
                        up_acc2 = sycl::fma(static_cast<float>(in_v2[5]), uw5, up_acc2);
                        up_acc3 = sycl::fma(static_cast<float>(in_v3[5]), uw5, up_acc3);
                        up_acc0 = sycl::fma(static_cast<float>(in_v0[6]), uw6, up_acc0);
                        up_acc1 = sycl::fma(static_cast<float>(in_v1[6]), uw6, up_acc1);
                        up_acc2 = sycl::fma(static_cast<float>(in_v2[6]), uw6, up_acc2);
                        up_acc3 = sycl::fma(static_cast<float>(in_v3[6]), uw6, up_acc3);
                        up_acc0 = sycl::fma(static_cast<float>(in_v0[7]), uw7, up_acc0);
                        up_acc1 = sycl::fma(static_cast<float>(in_v1[7]), uw7, up_acc1);
                        up_acc2 = sycl::fma(static_cast<float>(in_v2[7]), uw7, up_acc2);
                        up_acc3 = sycl::fma(static_cast<float>(in_v3[7]), uw7, up_acc3);
                    }
                }

                float gate_sum0 = sycl::reduce_over_group(item.get_sub_group(), gate_acc0, sycl::plus<>());
                float up_sum0 = sycl::reduce_over_group(item.get_sub_group(), up_acc0, sycl::plus<>());
                float gate_sum1 = sycl::reduce_over_group(item.get_sub_group(), gate_acc1, sycl::plus<>());
                float up_sum1 = sycl::reduce_over_group(item.get_sub_group(), up_acc1, sycl::plus<>());
                float gate_sum2 = sycl::reduce_over_group(item.get_sub_group(), gate_acc2, sycl::plus<>());
                float up_sum2 = sycl::reduce_over_group(item.get_sub_group(), up_acc2, sycl::plus<>());
                float gate_sum3 = sycl::reduce_over_group(item.get_sub_group(), gate_acc3, sycl::plus<>());
                float up_sum3 = sycl::reduce_over_group(item.get_sub_group(), up_acc3, sycl::plus<>());

                if (sg_lane == 0 && row < intermediate_size && quad_idx < total_quads) {

                    const int token0 = token_ids[quad_idx * 4];
                    const int rank0 = ranks[quad_idx * 4];
                    const float silu_gate0 = gate_sum0 / (1.0f + sycl::native::exp(-gate_sum0));
                    const size_t out_pos0 = (static_cast<size_t>(token0) * top_k + rank0) * intermediate_size + row;
                    h[out_pos0] = bf16(silu_gate0 * up_sum0);

                    const int token1 = token_ids[quad_idx * 4 + 1];
                    const int rank1 = ranks[quad_idx * 4 + 1];
                    const float silu_gate1 = gate_sum1 / (1.0f + sycl::native::exp(-gate_sum1));
                    const size_t out_pos1 = (static_cast<size_t>(token1) * top_k + rank1) * intermediate_size + row;
                    h[out_pos1] = bf16(silu_gate1 * up_sum1);

                    const int token2 = token_ids[quad_idx * 4 + 2];
                    const int rank2 = ranks[quad_idx * 4 + 2];
                    const float silu_gate2 = gate_sum2 / (1.0f + sycl::native::exp(-gate_sum2));
                    const size_t out_pos2 = (static_cast<size_t>(token2) * top_k + rank2) * intermediate_size + row;
                    h[out_pos2] = bf16(silu_gate2 * up_sum2);

                    const int token3 = token_ids[quad_idx * 4 + 3];
                    const int rank3 = ranks[quad_idx * 4 + 3];
                    const float silu_gate3 = gate_sum3 / (1.0f + sycl::native::exp(-gate_sum3));
                    const size_t out_pos3 = (static_cast<size_t>(token3) * top_k + rank3) * intermediate_size + row;
                    h[out_pos3] = bf16(silu_gate3 * up_sum3);
                }
            });
    });
}

template <bool UseNested, bool FixedNested256 = false, int ShareQuads = 2>
sycl::event launch_moe_expert_major_prefill_gate_up_4token_wgshare_nounpack(
    Context& ctx,
    const MoeExpertSlotDev* slots,
    const int* token_ids,
    const int* ranks,
    const float* quant_map,
    const bf16* x,
    bf16* h,
    int total_quads,
    int top_k,
    int in_features,
    int intermediate_size,
    int blocksize,
    const sycl::event* dep_event = nullptr) {
    const int packed_bytes_per_row = in_features / 2;
    const int blocks_per_row = in_features / blocksize;
    constexpr size_t wg_size = 256;
    constexpr size_t sub_group_size = 16;
    constexpr size_t rows_per_wg = (wg_size / sub_group_size) / static_cast<size_t>(ShareQuads);
    static_assert(ShareQuads == 2 || ShareQuads == 4 || ShareQuads == 8,
                  "ShareQuads must be 2, 4 or 8");
    const int row_blocks = (intermediate_size + static_cast<int>(rows_per_wg) - 1) / static_cast<int>(rows_per_wg);
    const int quad_groups = (total_quads + ShareQuads - 1) / ShareQuads;
    const size_t num_groups = static_cast<size_t>(row_blocks) * static_cast<size_t>(quad_groups);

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
                const int row_block = static_cast<int>(item.get_group(0)) / quad_groups;
                const int quad_group = static_cast<int>(item.get_group(0)) % quad_groups;
                const int row = row_block * static_cast<int>(rows_per_wg) + sg_id / ShareQuads;
                const int quad_idx = quad_group * ShareQuads + sg_id % ShareQuads;
                const int stride = static_cast<int>(sub_group_size) * 4;

                if (lid < 16) {
                    qmap[lid] = quant_map ? quant_map[lid] : kDefaultNf4QuantMap[lid];
                }
                item.barrier(sycl::access::fence_space::local_space);

                float gate_acc0 = 0.0f;
                float up_acc0 = 0.0f;
                float gate_acc1 = 0.0f;
                float up_acc1 = 0.0f;
                float gate_acc2 = 0.0f;
                float up_acc2 = 0.0f;
                float gate_acc3 = 0.0f;
                float up_acc3 = 0.0f;

                if (row < intermediate_size && quad_idx < total_quads) {

                    const auto& slot = slots[quad_idx * 4];
                    const int token0 = token_ids[quad_idx * 4];
                    const int token1 = token_ids[quad_idx * 4 + 1];
                    const int token2 = token_ids[quad_idx * 4 + 2];
                    const int token3 = token_ids[quad_idx * 4 + 3];
                    const bf16* x_token0 = x + static_cast<size_t>(token0) * in_features;
                    const bf16* x_token1 = x + static_cast<size_t>(token1) * in_features;
                    const bf16* x_token2 = x + static_cast<size_t>(token2) * in_features;
                    const bf16* x_token3 = x + static_cast<size_t>(token3) * in_features;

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
                        const vec8 in_v0 = *reinterpret_cast<const vec8*>(x_token0 + byte_offset * 2);
                        const vec8 in_v1 = *reinterpret_cast<const vec8*>(x_token1 + byte_offset * 2);
                        const vec8 in_v2 = *reinterpret_cast<const vec8*>(x_token2 + byte_offset * 2);
                        const vec8 in_v3 = *reinterpret_cast<const vec8*>(x_token3 + byte_offset * 2);

                        const uint8_t gb0 = static_cast<uint8_t>(g4);
                        const uint8_t gb1 = static_cast<uint8_t>(g4 >> 8);
                        const uint8_t gb2 = static_cast<uint8_t>(g4 >> 16);
                        const uint8_t gb3 = static_cast<uint8_t>(g4 >> 24);
                        const uint8_t ub0 = static_cast<uint8_t>(u4);
                        const uint8_t ub1 = static_cast<uint8_t>(u4 >> 8);
                        const uint8_t ub2 = static_cast<uint8_t>(u4 >> 16);
                        const uint8_t ub3 = static_cast<uint8_t>(u4 >> 24);

                        const float gw0 = ga;
                        const float gw1 = ga;
                        const float gw2 = ga;
                        const float gw3 = ga;
                        const float gw4 = ga;
                        const float gw5 = ga;
                        const float gw6 = ga;
                        const float gw7 = ga;

                        gate_acc0 = sycl::fma(static_cast<float>(in_v0[0]), gw0, gate_acc0);
                        gate_acc1 = sycl::fma(static_cast<float>(in_v1[0]), gw0, gate_acc1);
                        gate_acc2 = sycl::fma(static_cast<float>(in_v2[0]), gw0, gate_acc2);
                        gate_acc3 = sycl::fma(static_cast<float>(in_v3[0]), gw0, gate_acc3);
                        gate_acc0 = sycl::fma(static_cast<float>(in_v0[1]), gw1, gate_acc0);
                        gate_acc1 = sycl::fma(static_cast<float>(in_v1[1]), gw1, gate_acc1);
                        gate_acc2 = sycl::fma(static_cast<float>(in_v2[1]), gw1, gate_acc2);
                        gate_acc3 = sycl::fma(static_cast<float>(in_v3[1]), gw1, gate_acc3);
                        gate_acc0 = sycl::fma(static_cast<float>(in_v0[2]), gw2, gate_acc0);
                        gate_acc1 = sycl::fma(static_cast<float>(in_v1[2]), gw2, gate_acc1);
                        gate_acc2 = sycl::fma(static_cast<float>(in_v2[2]), gw2, gate_acc2);
                        gate_acc3 = sycl::fma(static_cast<float>(in_v3[2]), gw2, gate_acc3);
                        gate_acc0 = sycl::fma(static_cast<float>(in_v0[3]), gw3, gate_acc0);
                        gate_acc1 = sycl::fma(static_cast<float>(in_v1[3]), gw3, gate_acc1);
                        gate_acc2 = sycl::fma(static_cast<float>(in_v2[3]), gw3, gate_acc2);
                        gate_acc3 = sycl::fma(static_cast<float>(in_v3[3]), gw3, gate_acc3);
                        gate_acc0 = sycl::fma(static_cast<float>(in_v0[4]), gw4, gate_acc0);
                        gate_acc1 = sycl::fma(static_cast<float>(in_v1[4]), gw4, gate_acc1);
                        gate_acc2 = sycl::fma(static_cast<float>(in_v2[4]), gw4, gate_acc2);
                        gate_acc3 = sycl::fma(static_cast<float>(in_v3[4]), gw4, gate_acc3);
                        gate_acc0 = sycl::fma(static_cast<float>(in_v0[5]), gw5, gate_acc0);
                        gate_acc1 = sycl::fma(static_cast<float>(in_v1[5]), gw5, gate_acc1);
                        gate_acc2 = sycl::fma(static_cast<float>(in_v2[5]), gw5, gate_acc2);
                        gate_acc3 = sycl::fma(static_cast<float>(in_v3[5]), gw5, gate_acc3);
                        gate_acc0 = sycl::fma(static_cast<float>(in_v0[6]), gw6, gate_acc0);
                        gate_acc1 = sycl::fma(static_cast<float>(in_v1[6]), gw6, gate_acc1);
                        gate_acc2 = sycl::fma(static_cast<float>(in_v2[6]), gw6, gate_acc2);
                        gate_acc3 = sycl::fma(static_cast<float>(in_v3[6]), gw6, gate_acc3);
                        gate_acc0 = sycl::fma(static_cast<float>(in_v0[7]), gw7, gate_acc0);
                        gate_acc1 = sycl::fma(static_cast<float>(in_v1[7]), gw7, gate_acc1);
                        gate_acc2 = sycl::fma(static_cast<float>(in_v2[7]), gw7, gate_acc2);
                        gate_acc3 = sycl::fma(static_cast<float>(in_v3[7]), gw7, gate_acc3);

                        const float uw0 = ua;
                        const float uw1 = ua;
                        const float uw2 = ua;
                        const float uw3 = ua;
                        const float uw4 = ua;
                        const float uw5 = ua;
                        const float uw6 = ua;
                        const float uw7 = ua;

                        up_acc0 = sycl::fma(static_cast<float>(in_v0[0]), uw0, up_acc0);
                        up_acc1 = sycl::fma(static_cast<float>(in_v1[0]), uw0, up_acc1);
                        up_acc2 = sycl::fma(static_cast<float>(in_v2[0]), uw0, up_acc2);
                        up_acc3 = sycl::fma(static_cast<float>(in_v3[0]), uw0, up_acc3);
                        up_acc0 = sycl::fma(static_cast<float>(in_v0[1]), uw1, up_acc0);
                        up_acc1 = sycl::fma(static_cast<float>(in_v1[1]), uw1, up_acc1);
                        up_acc2 = sycl::fma(static_cast<float>(in_v2[1]), uw1, up_acc2);
                        up_acc3 = sycl::fma(static_cast<float>(in_v3[1]), uw1, up_acc3);
                        up_acc0 = sycl::fma(static_cast<float>(in_v0[2]), uw2, up_acc0);
                        up_acc1 = sycl::fma(static_cast<float>(in_v1[2]), uw2, up_acc1);
                        up_acc2 = sycl::fma(static_cast<float>(in_v2[2]), uw2, up_acc2);
                        up_acc3 = sycl::fma(static_cast<float>(in_v3[2]), uw2, up_acc3);
                        up_acc0 = sycl::fma(static_cast<float>(in_v0[3]), uw3, up_acc0);
                        up_acc1 = sycl::fma(static_cast<float>(in_v1[3]), uw3, up_acc1);
                        up_acc2 = sycl::fma(static_cast<float>(in_v2[3]), uw3, up_acc2);
                        up_acc3 = sycl::fma(static_cast<float>(in_v3[3]), uw3, up_acc3);
                        up_acc0 = sycl::fma(static_cast<float>(in_v0[4]), uw4, up_acc0);
                        up_acc1 = sycl::fma(static_cast<float>(in_v1[4]), uw4, up_acc1);
                        up_acc2 = sycl::fma(static_cast<float>(in_v2[4]), uw4, up_acc2);
                        up_acc3 = sycl::fma(static_cast<float>(in_v3[4]), uw4, up_acc3);
                        up_acc0 = sycl::fma(static_cast<float>(in_v0[5]), uw5, up_acc0);
                        up_acc1 = sycl::fma(static_cast<float>(in_v1[5]), uw5, up_acc1);
                        up_acc2 = sycl::fma(static_cast<float>(in_v2[5]), uw5, up_acc2);
                        up_acc3 = sycl::fma(static_cast<float>(in_v3[5]), uw5, up_acc3);
                        up_acc0 = sycl::fma(static_cast<float>(in_v0[6]), uw6, up_acc0);
                        up_acc1 = sycl::fma(static_cast<float>(in_v1[6]), uw6, up_acc1);
                        up_acc2 = sycl::fma(static_cast<float>(in_v2[6]), uw6, up_acc2);
                        up_acc3 = sycl::fma(static_cast<float>(in_v3[6]), uw6, up_acc3);
                        up_acc0 = sycl::fma(static_cast<float>(in_v0[7]), uw7, up_acc0);
                        up_acc1 = sycl::fma(static_cast<float>(in_v1[7]), uw7, up_acc1);
                        up_acc2 = sycl::fma(static_cast<float>(in_v2[7]), uw7, up_acc2);
                        up_acc3 = sycl::fma(static_cast<float>(in_v3[7]), uw7, up_acc3);
                    }
                }

                float gate_sum0 = sycl::reduce_over_group(item.get_sub_group(), gate_acc0, sycl::plus<>());
                float up_sum0 = sycl::reduce_over_group(item.get_sub_group(), up_acc0, sycl::plus<>());
                float gate_sum1 = sycl::reduce_over_group(item.get_sub_group(), gate_acc1, sycl::plus<>());
                float up_sum1 = sycl::reduce_over_group(item.get_sub_group(), up_acc1, sycl::plus<>());
                float gate_sum2 = sycl::reduce_over_group(item.get_sub_group(), gate_acc2, sycl::plus<>());
                float up_sum2 = sycl::reduce_over_group(item.get_sub_group(), up_acc2, sycl::plus<>());
                float gate_sum3 = sycl::reduce_over_group(item.get_sub_group(), gate_acc3, sycl::plus<>());
                float up_sum3 = sycl::reduce_over_group(item.get_sub_group(), up_acc3, sycl::plus<>());

                if (sg_lane == 0 && row < intermediate_size && quad_idx < total_quads) {

                    const int token0 = token_ids[quad_idx * 4];
                    const int rank0 = ranks[quad_idx * 4];
                    const float silu_gate0 = gate_sum0 / (1.0f + sycl::native::exp(-gate_sum0));
                    const size_t out_pos0 = (static_cast<size_t>(token0) * top_k + rank0) * intermediate_size + row;
                    h[out_pos0] = bf16(silu_gate0 * up_sum0);

                    const int token1 = token_ids[quad_idx * 4 + 1];
                    const int rank1 = ranks[quad_idx * 4 + 1];
                    const float silu_gate1 = gate_sum1 / (1.0f + sycl::native::exp(-gate_sum1));
                    const size_t out_pos1 = (static_cast<size_t>(token1) * top_k + rank1) * intermediate_size + row;
                    h[out_pos1] = bf16(silu_gate1 * up_sum1);

                    const int token2 = token_ids[quad_idx * 4 + 2];
                    const int rank2 = ranks[quad_idx * 4 + 2];
                    const float silu_gate2 = gate_sum2 / (1.0f + sycl::native::exp(-gate_sum2));
                    const size_t out_pos2 = (static_cast<size_t>(token2) * top_k + rank2) * intermediate_size + row;
                    h[out_pos2] = bf16(silu_gate2 * up_sum2);

                    const int token3 = token_ids[quad_idx * 4 + 3];
                    const int rank3 = ranks[quad_idx * 4 + 3];
                    const float silu_gate3 = gate_sum3 / (1.0f + sycl::native::exp(-gate_sum3));
                    const size_t out_pos3 = (static_cast<size_t>(token3) * top_k + rank3) * intermediate_size + row;
                    h[out_pos3] = bf16(silu_gate3 * up_sum3);
                }
            });
    });
}


template <bool UseNested, bool Compact = false, bool FixedNested256 = false, bool ActSlm = false>
sycl::event launch_moe_expert_major_prefill_down_4token(
    Context& ctx,
    const MoeExpertSlotDev* slots,
    const int* token_ids,
    const int* ranks,
    const float* quant_map,
    const bf16* h,
    float* down_acc,
    int total_quads,
    int top_k,
    int in_features,
    int out_features,
    int blocksize,
    const sycl::event* dep_event = nullptr) {
    const int packed_bytes_per_row = in_features / 2;
    const int blocks_per_row = in_features / blocksize;
    constexpr size_t wg_size = 256;
    constexpr size_t sub_group_size = 16;
    constexpr size_t rows_per_group = wg_size / sub_group_size;
    const size_t total_rows = static_cast<size_t>(total_quads) * out_features;
    const size_t num_groups = (total_rows + rows_per_group - 1) / rows_per_group;

    return ctx.queue().submit([&](sycl::handler& cgh) {
        if (dep_event && *dep_event != sycl::event{}) {
            cgh.depends_on(*dep_event);
        }
        sycl::local_accessor<float, 1> qmap(sycl::range<1>(16), cgh);
        // P9: the quad's four gate/up activation rows (h), staged once per WG.
        sycl::local_accessor<bf16, 1> x_slm(
            sycl::range<1>(ActSlm ? 4 * in_features : 1), cgh);

        cgh.parallel_for(
            sycl::nd_range<1>(num_groups * wg_size, wg_size),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                using vec8 = sycl::vec<bf16, 8>;
                const int lid = static_cast<int>(item.get_local_id(0));
                const int sg_id = lid / sub_group_size;
                const int sg_lane = lid % sub_group_size;
                const size_t global_row = item.get_group(0) * rows_per_group + sg_id;
                const size_t wg_base_row = item.get_group(0) * rows_per_group; // uniform
                const bool wg_active = wg_base_row < total_rows;               // uniform
                const int stride = static_cast<int>(sub_group_size) * 4;

                if (lid < 16) {
                    qmap[lid] = quant_map ? quant_map[lid] : kDefaultNf4QuantMap[lid];
                }
                bf16* const x_slm_ptr = x_slm.get_multi_ptr<sycl::access::decorated::no>().get();
                if constexpr (ActSlm) {
                    // quad_idx is work-group uniform: the dispatcher only enables
                    // this path when out_features % rows_per_group == 0.
                    if (wg_active) {
                        const int quad_idx = static_cast<int>(wg_base_row / out_features);
                        const int base = quad_idx * 4;
                        const bf16* src0 = h + (static_cast<size_t>(token_ids[base + 0]) * top_k +
                                                ranks[base + 0]) * in_features;
                        const bf16* src1 = h + (static_cast<size_t>(token_ids[base + 1]) * top_k +
                                                ranks[base + 1]) * in_features;
                        const bf16* src2 = h + (static_cast<size_t>(token_ids[base + 2]) * top_k +
                                                ranks[base + 2]) * in_features;
                        const bf16* src3 = h + (static_cast<size_t>(token_ids[base + 3]) * top_k +
                                                ranks[base + 3]) * in_features;
                        for (int e = lid * 8; e < in_features;
                             e += static_cast<int>(wg_size) * 8) {
                            *reinterpret_cast<vec8*>(x_slm_ptr + e) =
                                *reinterpret_cast<const vec8*>(src0 + e);
                            *reinterpret_cast<vec8*>(x_slm_ptr + in_features + e) =
                                *reinterpret_cast<const vec8*>(src1 + e);
                            *reinterpret_cast<vec8*>(x_slm_ptr + 2 * in_features + e) =
                                *reinterpret_cast<const vec8*>(src2 + e);
                            *reinterpret_cast<vec8*>(x_slm_ptr + 3 * in_features + e) =
                                *reinterpret_cast<const vec8*>(src3 + e);
                        }
                    }
                }
                item.barrier(sycl::access::fence_space::local_space);

                float expert_acc0 = 0.0f;
                float expert_acc1 = 0.0f;
                float expert_acc2 = 0.0f;
                float expert_acc3 = 0.0f;

                if (global_row < total_rows) {
                    const int quad_idx = static_cast<int>(global_row / out_features);
                    const int row = static_cast<int>(global_row % out_features);

                    const auto& slot = slots[quad_idx * 4];
                    const int token0 = token_ids[quad_idx * 4];
                    const int rank0 = ranks[quad_idx * 4];
                    const int token1 = token_ids[quad_idx * 4 + 1];
                    const int rank1 = ranks[quad_idx * 4 + 1];
                    const int token2 = token_ids[quad_idx * 4 + 2];
                    const int rank2 = ranks[quad_idx * 4 + 2];
                    const int token3 = token_ids[quad_idx * 4 + 3];
                    const int rank3 = ranks[quad_idx * 4 + 3];

                    const bf16* in_expert0 = h + (static_cast<size_t>(token0) * top_k + rank0) * in_features;
                    const bf16* in_expert1 = h + (static_cast<size_t>(token1) * top_k + rank1) * in_features;
                    const bf16* in_expert2 = h + (static_cast<size_t>(token2) * top_k + rank2) * in_features;
                    const bf16* in_expert3 = h + (static_cast<size_t>(token3) * top_k + rank3) * in_features;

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
                        vec8 in_v0;
                        vec8 in_v1;
                        vec8 in_v2;
                        vec8 in_v3;
                        if constexpr (ActSlm) {
                            const int elem_offset = byte_offset * 2;
                            in_v0 = *reinterpret_cast<const vec8*>(x_slm_ptr + elem_offset);
                            in_v1 = *reinterpret_cast<const vec8*>(x_slm_ptr + in_features + elem_offset);
                            in_v2 = *reinterpret_cast<const vec8*>(x_slm_ptr + 2 * in_features + elem_offset);
                            in_v3 = *reinterpret_cast<const vec8*>(x_slm_ptr + 3 * in_features + elem_offset);
                        } else {
                            in_v0 = *reinterpret_cast<const vec8*>(in_expert0 + byte_offset * 2);
                            in_v1 = *reinterpret_cast<const vec8*>(in_expert1 + byte_offset * 2);
                            in_v2 = *reinterpret_cast<const vec8*>(in_expert2 + byte_offset * 2);
                            in_v3 = *reinterpret_cast<const vec8*>(in_expert3 + byte_offset * 2);
                        }

                        const uint8_t db0 = static_cast<uint8_t>(d4);
                        const uint8_t db1 = static_cast<uint8_t>(d4 >> 8);
                        const uint8_t db2 = static_cast<uint8_t>(d4 >> 16);
                        const uint8_t db3 = static_cast<uint8_t>(d4 >> 24);

                        const float dw0 = qmap[db0 >> 4] * da;
                        const float dw1 = qmap[db0 & 0xF] * da;
                        const float dw2 = qmap[db1 >> 4] * da;
                        const float dw3 = qmap[db1 & 0xF] * da;
                        const float dw4 = qmap[db2 >> 4] * da;
                        const float dw5 = qmap[db2 & 0xF] * da;
                        const float dw6 = qmap[db3 >> 4] * da;
                        const float dw7 = qmap[db3 & 0xF] * da;

                        expert_acc0 = sycl::fma(static_cast<float>(in_v0[0]), dw0, expert_acc0);
                        expert_acc1 = sycl::fma(static_cast<float>(in_v1[0]), dw0, expert_acc1);
                        expert_acc2 = sycl::fma(static_cast<float>(in_v2[0]), dw0, expert_acc2);
                        expert_acc3 = sycl::fma(static_cast<float>(in_v3[0]), dw0, expert_acc3);
                        expert_acc0 = sycl::fma(static_cast<float>(in_v0[1]), dw1, expert_acc0);
                        expert_acc1 = sycl::fma(static_cast<float>(in_v1[1]), dw1, expert_acc1);
                        expert_acc2 = sycl::fma(static_cast<float>(in_v2[1]), dw1, expert_acc2);
                        expert_acc3 = sycl::fma(static_cast<float>(in_v3[1]), dw1, expert_acc3);
                        expert_acc0 = sycl::fma(static_cast<float>(in_v0[2]), dw2, expert_acc0);
                        expert_acc1 = sycl::fma(static_cast<float>(in_v1[2]), dw2, expert_acc1);
                        expert_acc2 = sycl::fma(static_cast<float>(in_v2[2]), dw2, expert_acc2);
                        expert_acc3 = sycl::fma(static_cast<float>(in_v3[2]), dw2, expert_acc3);
                        expert_acc0 = sycl::fma(static_cast<float>(in_v0[3]), dw3, expert_acc0);
                        expert_acc1 = sycl::fma(static_cast<float>(in_v1[3]), dw3, expert_acc1);
                        expert_acc2 = sycl::fma(static_cast<float>(in_v2[3]), dw3, expert_acc2);
                        expert_acc3 = sycl::fma(static_cast<float>(in_v3[3]), dw3, expert_acc3);
                        expert_acc0 = sycl::fma(static_cast<float>(in_v0[4]), dw4, expert_acc0);
                        expert_acc1 = sycl::fma(static_cast<float>(in_v1[4]), dw4, expert_acc1);
                        expert_acc2 = sycl::fma(static_cast<float>(in_v2[4]), dw4, expert_acc2);
                        expert_acc3 = sycl::fma(static_cast<float>(in_v3[4]), dw4, expert_acc3);
                        expert_acc0 = sycl::fma(static_cast<float>(in_v0[5]), dw5, expert_acc0);
                        expert_acc1 = sycl::fma(static_cast<float>(in_v1[5]), dw5, expert_acc1);
                        expert_acc2 = sycl::fma(static_cast<float>(in_v2[5]), dw5, expert_acc2);
                        expert_acc3 = sycl::fma(static_cast<float>(in_v3[5]), dw5, expert_acc3);
                        expert_acc0 = sycl::fma(static_cast<float>(in_v0[6]), dw6, expert_acc0);
                        expert_acc1 = sycl::fma(static_cast<float>(in_v1[6]), dw6, expert_acc1);
                        expert_acc2 = sycl::fma(static_cast<float>(in_v2[6]), dw6, expert_acc2);
                        expert_acc3 = sycl::fma(static_cast<float>(in_v3[6]), dw6, expert_acc3);
                        expert_acc0 = sycl::fma(static_cast<float>(in_v0[7]), dw7, expert_acc0);
                        expert_acc1 = sycl::fma(static_cast<float>(in_v1[7]), dw7, expert_acc1);
                        expert_acc2 = sycl::fma(static_cast<float>(in_v2[7]), dw7, expert_acc2);
                        expert_acc3 = sycl::fma(static_cast<float>(in_v3[7]), dw7, expert_acc3);
                    }
                }

                float expert_sum0 = sycl::reduce_over_group(item.get_sub_group(), expert_acc0, sycl::plus<>());
                float expert_sum1 = sycl::reduce_over_group(item.get_sub_group(), expert_acc1, sycl::plus<>());
                float expert_sum2 = sycl::reduce_over_group(item.get_sub_group(), expert_acc2, sycl::plus<>());
                float expert_sum3 = sycl::reduce_over_group(item.get_sub_group(), expert_acc3, sycl::plus<>());

                if (sg_lane == 0 && global_row < total_rows) {
                    const int quad_idx = static_cast<int>(global_row / out_features);
                    const int row = static_cast<int>(global_row % out_features);

                    const int token0 = token_ids[quad_idx * 4];
                    const int rank0 = ranks[quad_idx * 4];
                    const size_t out_pos0 = (Compact ? size_t(quad_idx * 4 + 0) : size_t(token0) * top_k + rank0) * out_features + row;
                    down_acc[out_pos0] = expert_sum0;

                    const int token1 = token_ids[quad_idx * 4 + 1];
                    const int rank1 = ranks[quad_idx * 4 + 1];
                    const size_t out_pos1 = (Compact ? size_t(quad_idx * 4 + 1) : size_t(token1) * top_k + rank1) * out_features + row;
                    down_acc[out_pos1] = expert_sum1;

                    const int token2 = token_ids[quad_idx * 4 + 2];
                    const int rank2 = ranks[quad_idx * 4 + 2];
                    const size_t out_pos2 = (Compact ? size_t(quad_idx * 4 + 2) : size_t(token2) * top_k + rank2) * out_features + row;
                    down_acc[out_pos2] = expert_sum2;

                    const int token3 = token_ids[quad_idx * 4 + 3];
                    const int rank3 = ranks[quad_idx * 4 + 3];
                    const size_t out_pos3 = (Compact ? size_t(quad_idx * 4 + 3) : size_t(token3) * top_k + rank3) * out_features + row;
                    down_acc[out_pos3] = expert_sum3;
                }
            });
    });
}

// Phase Q4E WG-share (down projection): see the gate/up wgshare kernel above.
template <bool UseNested, bool Compact = false, bool FixedNested256 = false, int ShareQuads = 2>
sycl::event launch_moe_expert_major_prefill_down_4token_wgshare(
    Context& ctx,
    const MoeExpertSlotDev* slots,
    const int* token_ids,
    const int* ranks,
    const float* quant_map,
    const bf16* h,
    float* down_acc,
    int total_quads,
    int top_k,
    int in_features,
    int out_features,
    int blocksize,
    const sycl::event* dep_event = nullptr) {
    const int packed_bytes_per_row = in_features / 2;
    const int blocks_per_row = in_features / blocksize;
    constexpr size_t wg_size = 256;
    constexpr size_t sub_group_size = 16;
    constexpr size_t rows_per_wg = (wg_size / sub_group_size) / static_cast<size_t>(ShareQuads);
    static_assert(ShareQuads == 2 || ShareQuads == 4 || ShareQuads == 8,
                  "ShareQuads must be 2, 4 or 8");
    const int row_blocks = (out_features + static_cast<int>(rows_per_wg) - 1) / static_cast<int>(rows_per_wg);
    const int quad_groups = (total_quads + ShareQuads - 1) / ShareQuads;
    const size_t num_groups = static_cast<size_t>(row_blocks) * static_cast<size_t>(quad_groups);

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
                const int row_block = static_cast<int>(item.get_group(0)) / quad_groups;
                const int quad_group = static_cast<int>(item.get_group(0)) % quad_groups;
                const int row = row_block * static_cast<int>(rows_per_wg) + sg_id / ShareQuads;
                const int quad_idx = quad_group * ShareQuads + sg_id % ShareQuads;
                const int stride = static_cast<int>(sub_group_size) * 4;

                if (lid < 16) {
                    qmap[lid] = quant_map ? quant_map[lid] : kDefaultNf4QuantMap[lid];
                }
                item.barrier(sycl::access::fence_space::local_space);

                float expert_acc0 = 0.0f;
                float expert_acc1 = 0.0f;
                float expert_acc2 = 0.0f;
                float expert_acc3 = 0.0f;

                if (row < out_features && quad_idx < total_quads) {

                    const auto& slot = slots[quad_idx * 4];
                    const int token0 = token_ids[quad_idx * 4];
                    const int rank0 = ranks[quad_idx * 4];
                    const int token1 = token_ids[quad_idx * 4 + 1];
                    const int rank1 = ranks[quad_idx * 4 + 1];
                    const int token2 = token_ids[quad_idx * 4 + 2];
                    const int rank2 = ranks[quad_idx * 4 + 2];
                    const int token3 = token_ids[quad_idx * 4 + 3];
                    const int rank3 = ranks[quad_idx * 4 + 3];

                    const bf16* in_expert0 = h + (static_cast<size_t>(token0) * top_k + rank0) * in_features;
                    const bf16* in_expert1 = h + (static_cast<size_t>(token1) * top_k + rank1) * in_features;
                    const bf16* in_expert2 = h + (static_cast<size_t>(token2) * top_k + rank2) * in_features;
                    const bf16* in_expert3 = h + (static_cast<size_t>(token3) * top_k + rank3) * in_features;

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
                        const vec8 in_v0 = *reinterpret_cast<const vec8*>(in_expert0 + byte_offset * 2);
                        const vec8 in_v1 = *reinterpret_cast<const vec8*>(in_expert1 + byte_offset * 2);
                        const vec8 in_v2 = *reinterpret_cast<const vec8*>(in_expert2 + byte_offset * 2);
                        const vec8 in_v3 = *reinterpret_cast<const vec8*>(in_expert3 + byte_offset * 2);

                        const uint8_t db0 = static_cast<uint8_t>(d4);
                        const uint8_t db1 = static_cast<uint8_t>(d4 >> 8);
                        const uint8_t db2 = static_cast<uint8_t>(d4 >> 16);
                        const uint8_t db3 = static_cast<uint8_t>(d4 >> 24);

                        const float dw0 = qmap[db0 >> 4] * da;
                        const float dw1 = qmap[db0 & 0xF] * da;
                        const float dw2 = qmap[db1 >> 4] * da;
                        const float dw3 = qmap[db1 & 0xF] * da;
                        const float dw4 = qmap[db2 >> 4] * da;
                        const float dw5 = qmap[db2 & 0xF] * da;
                        const float dw6 = qmap[db3 >> 4] * da;
                        const float dw7 = qmap[db3 & 0xF] * da;

                        expert_acc0 = sycl::fma(static_cast<float>(in_v0[0]), dw0, expert_acc0);
                        expert_acc1 = sycl::fma(static_cast<float>(in_v1[0]), dw0, expert_acc1);
                        expert_acc2 = sycl::fma(static_cast<float>(in_v2[0]), dw0, expert_acc2);
                        expert_acc3 = sycl::fma(static_cast<float>(in_v3[0]), dw0, expert_acc3);
                        expert_acc0 = sycl::fma(static_cast<float>(in_v0[1]), dw1, expert_acc0);
                        expert_acc1 = sycl::fma(static_cast<float>(in_v1[1]), dw1, expert_acc1);
                        expert_acc2 = sycl::fma(static_cast<float>(in_v2[1]), dw1, expert_acc2);
                        expert_acc3 = sycl::fma(static_cast<float>(in_v3[1]), dw1, expert_acc3);
                        expert_acc0 = sycl::fma(static_cast<float>(in_v0[2]), dw2, expert_acc0);
                        expert_acc1 = sycl::fma(static_cast<float>(in_v1[2]), dw2, expert_acc1);
                        expert_acc2 = sycl::fma(static_cast<float>(in_v2[2]), dw2, expert_acc2);
                        expert_acc3 = sycl::fma(static_cast<float>(in_v3[2]), dw2, expert_acc3);
                        expert_acc0 = sycl::fma(static_cast<float>(in_v0[3]), dw3, expert_acc0);
                        expert_acc1 = sycl::fma(static_cast<float>(in_v1[3]), dw3, expert_acc1);
                        expert_acc2 = sycl::fma(static_cast<float>(in_v2[3]), dw3, expert_acc2);
                        expert_acc3 = sycl::fma(static_cast<float>(in_v3[3]), dw3, expert_acc3);
                        expert_acc0 = sycl::fma(static_cast<float>(in_v0[4]), dw4, expert_acc0);
                        expert_acc1 = sycl::fma(static_cast<float>(in_v1[4]), dw4, expert_acc1);
                        expert_acc2 = sycl::fma(static_cast<float>(in_v2[4]), dw4, expert_acc2);
                        expert_acc3 = sycl::fma(static_cast<float>(in_v3[4]), dw4, expert_acc3);
                        expert_acc0 = sycl::fma(static_cast<float>(in_v0[5]), dw5, expert_acc0);
                        expert_acc1 = sycl::fma(static_cast<float>(in_v1[5]), dw5, expert_acc1);
                        expert_acc2 = sycl::fma(static_cast<float>(in_v2[5]), dw5, expert_acc2);
                        expert_acc3 = sycl::fma(static_cast<float>(in_v3[5]), dw5, expert_acc3);
                        expert_acc0 = sycl::fma(static_cast<float>(in_v0[6]), dw6, expert_acc0);
                        expert_acc1 = sycl::fma(static_cast<float>(in_v1[6]), dw6, expert_acc1);
                        expert_acc2 = sycl::fma(static_cast<float>(in_v2[6]), dw6, expert_acc2);
                        expert_acc3 = sycl::fma(static_cast<float>(in_v3[6]), dw6, expert_acc3);
                        expert_acc0 = sycl::fma(static_cast<float>(in_v0[7]), dw7, expert_acc0);
                        expert_acc1 = sycl::fma(static_cast<float>(in_v1[7]), dw7, expert_acc1);
                        expert_acc2 = sycl::fma(static_cast<float>(in_v2[7]), dw7, expert_acc2);
                        expert_acc3 = sycl::fma(static_cast<float>(in_v3[7]), dw7, expert_acc3);
                    }
                }

                float expert_sum0 = sycl::reduce_over_group(item.get_sub_group(), expert_acc0, sycl::plus<>());
                float expert_sum1 = sycl::reduce_over_group(item.get_sub_group(), expert_acc1, sycl::plus<>());
                float expert_sum2 = sycl::reduce_over_group(item.get_sub_group(), expert_acc2, sycl::plus<>());
                float expert_sum3 = sycl::reduce_over_group(item.get_sub_group(), expert_acc3, sycl::plus<>());

                if (sg_lane == 0 && row < out_features && quad_idx < total_quads) {

                    const int token0 = token_ids[quad_idx * 4];
                    const int rank0 = ranks[quad_idx * 4];
                    const size_t out_pos0 = (Compact ? size_t(quad_idx * 4 + 0) : size_t(token0) * top_k + rank0) * out_features + row;
                    down_acc[out_pos0] = expert_sum0;

                    const int token1 = token_ids[quad_idx * 4 + 1];
                    const int rank1 = ranks[quad_idx * 4 + 1];
                    const size_t out_pos1 = (Compact ? size_t(quad_idx * 4 + 1) : size_t(token1) * top_k + rank1) * out_features + row;
                    down_acc[out_pos1] = expert_sum1;

                    const int token2 = token_ids[quad_idx * 4 + 2];
                    const int rank2 = ranks[quad_idx * 4 + 2];
                    const size_t out_pos2 = (Compact ? size_t(quad_idx * 4 + 2) : size_t(token2) * top_k + rank2) * out_features + row;
                    down_acc[out_pos2] = expert_sum2;

                    const int token3 = token_ids[quad_idx * 4 + 3];
                    const int rank3 = ranks[quad_idx * 4 + 3];
                    const size_t out_pos3 = (Compact ? size_t(quad_idx * 4 + 3) : size_t(token3) * top_k + rank3) * out_features + row;
                    down_acc[out_pos3] = expert_sum3;
                }
            });
    });
}

// Phase G4: 8-token weight reuse. Identical arithmetic and reduction order to
// the 4-token triple, but eight token streams share one weight read. Each token
// keeps its own accumulator register, so every per-token FMA chain is unchanged
// (bit-exact against the single-token reference).
template <bool UseNested, bool FixedNested256 = false>
sycl::event launch_moe_expert_major_prefill_gate_up_8token(
    Context& ctx,
    const MoeExpertSlotDev* slots,
    const int* token_ids,
    const int* ranks,
    const float* quant_map,
    const bf16* x,
    bf16* h,
    int total_eights,
    int top_k,
    int in_features,
    int intermediate_size,
    int blocksize,
    const sycl::event* dep_event = nullptr) {
    const int packed_bytes_per_row = in_features / 2;
    const int blocks_per_row = in_features / blocksize;
    constexpr size_t wg_size = 256;
    constexpr size_t sub_group_size = 16;
    constexpr size_t rows_per_group = wg_size / sub_group_size;
    const size_t total_rows = static_cast<size_t>(total_eights) * intermediate_size;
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

                float gate_acc0 = 0.0f;
                float up_acc0 = 0.0f;
                float gate_acc1 = 0.0f;
                float up_acc1 = 0.0f;
                float gate_acc2 = 0.0f;
                float up_acc2 = 0.0f;
                float gate_acc3 = 0.0f;
                float up_acc3 = 0.0f;
                float gate_acc4 = 0.0f;
                float up_acc4 = 0.0f;
                float gate_acc5 = 0.0f;
                float up_acc5 = 0.0f;
                float gate_acc6 = 0.0f;
                float up_acc6 = 0.0f;
                float gate_acc7 = 0.0f;
                float up_acc7 = 0.0f;

                if (global_row < total_rows) {
                    const int oct_idx = static_cast<int>(global_row / intermediate_size);
                    const int row = static_cast<int>(global_row % intermediate_size);

                    const auto& slot = slots[oct_idx * 8];
                    const int token0 = token_ids[oct_idx * 8];
                    const int token1 = token_ids[oct_idx * 8 + 1];
                    const int token2 = token_ids[oct_idx * 8 + 2];
                    const int token3 = token_ids[oct_idx * 8 + 3];
                    const int token4 = token_ids[oct_idx * 8 + 4];
                    const int token5 = token_ids[oct_idx * 8 + 5];
                    const int token6 = token_ids[oct_idx * 8 + 6];
                    const int token7 = token_ids[oct_idx * 8 + 7];
                    const bf16* x_token0 = x + static_cast<size_t>(token0) * in_features;
                    const bf16* x_token1 = x + static_cast<size_t>(token1) * in_features;
                    const bf16* x_token2 = x + static_cast<size_t>(token2) * in_features;
                    const bf16* x_token3 = x + static_cast<size_t>(token3) * in_features;
                    const bf16* x_token4 = x + static_cast<size_t>(token4) * in_features;
                    const bf16* x_token5 = x + static_cast<size_t>(token5) * in_features;
                    const bf16* x_token6 = x + static_cast<size_t>(token6) * in_features;
                    const bf16* x_token7 = x + static_cast<size_t>(token7) * in_features;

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
                        const vec8 in_v0 = *reinterpret_cast<const vec8*>(x_token0 + byte_offset * 2);
                        const vec8 in_v1 = *reinterpret_cast<const vec8*>(x_token1 + byte_offset * 2);
                        const vec8 in_v2 = *reinterpret_cast<const vec8*>(x_token2 + byte_offset * 2);
                        const vec8 in_v3 = *reinterpret_cast<const vec8*>(x_token3 + byte_offset * 2);
                        const vec8 in_v4 = *reinterpret_cast<const vec8*>(x_token4 + byte_offset * 2);
                        const vec8 in_v5 = *reinterpret_cast<const vec8*>(x_token5 + byte_offset * 2);
                        const vec8 in_v6 = *reinterpret_cast<const vec8*>(x_token6 + byte_offset * 2);
                        const vec8 in_v7 = *reinterpret_cast<const vec8*>(x_token7 + byte_offset * 2);

                        const uint8_t gb0 = static_cast<uint8_t>(g4);
                        const uint8_t gb1 = static_cast<uint8_t>(g4 >> 8);
                        const uint8_t gb2 = static_cast<uint8_t>(g4 >> 16);
                        const uint8_t gb3 = static_cast<uint8_t>(g4 >> 24);
                        const uint8_t ub0 = static_cast<uint8_t>(u4);
                        const uint8_t ub1 = static_cast<uint8_t>(u4 >> 8);
                        const uint8_t ub2 = static_cast<uint8_t>(u4 >> 16);
                        const uint8_t ub3 = static_cast<uint8_t>(u4 >> 24);

                        const float gw0 = qmap[gb0 >> 4] * ga;
                        const float gw1 = qmap[gb0 & 0xF] * ga;
                        const float gw2 = qmap[gb1 >> 4] * ga;
                        const float gw3 = qmap[gb1 & 0xF] * ga;
                        const float gw4 = qmap[gb2 >> 4] * ga;
                        const float gw5 = qmap[gb2 & 0xF] * ga;
                        const float gw6 = qmap[gb3 >> 4] * ga;
                        const float gw7 = qmap[gb3 & 0xF] * ga;

                        gate_acc0 = sycl::fma(static_cast<float>(in_v0[0]), gw0, gate_acc0);
                        gate_acc1 = sycl::fma(static_cast<float>(in_v1[0]), gw0, gate_acc1);
                        gate_acc2 = sycl::fma(static_cast<float>(in_v2[0]), gw0, gate_acc2);
                        gate_acc3 = sycl::fma(static_cast<float>(in_v3[0]), gw0, gate_acc3);
                        gate_acc4 = sycl::fma(static_cast<float>(in_v4[0]), gw0, gate_acc4);
                        gate_acc5 = sycl::fma(static_cast<float>(in_v5[0]), gw0, gate_acc5);
                        gate_acc6 = sycl::fma(static_cast<float>(in_v6[0]), gw0, gate_acc6);
                        gate_acc7 = sycl::fma(static_cast<float>(in_v7[0]), gw0, gate_acc7);
                        gate_acc0 = sycl::fma(static_cast<float>(in_v0[1]), gw1, gate_acc0);
                        gate_acc1 = sycl::fma(static_cast<float>(in_v1[1]), gw1, gate_acc1);
                        gate_acc2 = sycl::fma(static_cast<float>(in_v2[1]), gw1, gate_acc2);
                        gate_acc3 = sycl::fma(static_cast<float>(in_v3[1]), gw1, gate_acc3);
                        gate_acc4 = sycl::fma(static_cast<float>(in_v4[1]), gw1, gate_acc4);
                        gate_acc5 = sycl::fma(static_cast<float>(in_v5[1]), gw1, gate_acc5);
                        gate_acc6 = sycl::fma(static_cast<float>(in_v6[1]), gw1, gate_acc6);
                        gate_acc7 = sycl::fma(static_cast<float>(in_v7[1]), gw1, gate_acc7);
                        gate_acc0 = sycl::fma(static_cast<float>(in_v0[2]), gw2, gate_acc0);
                        gate_acc1 = sycl::fma(static_cast<float>(in_v1[2]), gw2, gate_acc1);
                        gate_acc2 = sycl::fma(static_cast<float>(in_v2[2]), gw2, gate_acc2);
                        gate_acc3 = sycl::fma(static_cast<float>(in_v3[2]), gw2, gate_acc3);
                        gate_acc4 = sycl::fma(static_cast<float>(in_v4[2]), gw2, gate_acc4);
                        gate_acc5 = sycl::fma(static_cast<float>(in_v5[2]), gw2, gate_acc5);
                        gate_acc6 = sycl::fma(static_cast<float>(in_v6[2]), gw2, gate_acc6);
                        gate_acc7 = sycl::fma(static_cast<float>(in_v7[2]), gw2, gate_acc7);
                        gate_acc0 = sycl::fma(static_cast<float>(in_v0[3]), gw3, gate_acc0);
                        gate_acc1 = sycl::fma(static_cast<float>(in_v1[3]), gw3, gate_acc1);
                        gate_acc2 = sycl::fma(static_cast<float>(in_v2[3]), gw3, gate_acc2);
                        gate_acc3 = sycl::fma(static_cast<float>(in_v3[3]), gw3, gate_acc3);
                        gate_acc4 = sycl::fma(static_cast<float>(in_v4[3]), gw3, gate_acc4);
                        gate_acc5 = sycl::fma(static_cast<float>(in_v5[3]), gw3, gate_acc5);
                        gate_acc6 = sycl::fma(static_cast<float>(in_v6[3]), gw3, gate_acc6);
                        gate_acc7 = sycl::fma(static_cast<float>(in_v7[3]), gw3, gate_acc7);
                        gate_acc0 = sycl::fma(static_cast<float>(in_v0[4]), gw4, gate_acc0);
                        gate_acc1 = sycl::fma(static_cast<float>(in_v1[4]), gw4, gate_acc1);
                        gate_acc2 = sycl::fma(static_cast<float>(in_v2[4]), gw4, gate_acc2);
                        gate_acc3 = sycl::fma(static_cast<float>(in_v3[4]), gw4, gate_acc3);
                        gate_acc4 = sycl::fma(static_cast<float>(in_v4[4]), gw4, gate_acc4);
                        gate_acc5 = sycl::fma(static_cast<float>(in_v5[4]), gw4, gate_acc5);
                        gate_acc6 = sycl::fma(static_cast<float>(in_v6[4]), gw4, gate_acc6);
                        gate_acc7 = sycl::fma(static_cast<float>(in_v7[4]), gw4, gate_acc7);
                        gate_acc0 = sycl::fma(static_cast<float>(in_v0[5]), gw5, gate_acc0);
                        gate_acc1 = sycl::fma(static_cast<float>(in_v1[5]), gw5, gate_acc1);
                        gate_acc2 = sycl::fma(static_cast<float>(in_v2[5]), gw5, gate_acc2);
                        gate_acc3 = sycl::fma(static_cast<float>(in_v3[5]), gw5, gate_acc3);
                        gate_acc4 = sycl::fma(static_cast<float>(in_v4[5]), gw5, gate_acc4);
                        gate_acc5 = sycl::fma(static_cast<float>(in_v5[5]), gw5, gate_acc5);
                        gate_acc6 = sycl::fma(static_cast<float>(in_v6[5]), gw5, gate_acc6);
                        gate_acc7 = sycl::fma(static_cast<float>(in_v7[5]), gw5, gate_acc7);
                        gate_acc0 = sycl::fma(static_cast<float>(in_v0[6]), gw6, gate_acc0);
                        gate_acc1 = sycl::fma(static_cast<float>(in_v1[6]), gw6, gate_acc1);
                        gate_acc2 = sycl::fma(static_cast<float>(in_v2[6]), gw6, gate_acc2);
                        gate_acc3 = sycl::fma(static_cast<float>(in_v3[6]), gw6, gate_acc3);
                        gate_acc4 = sycl::fma(static_cast<float>(in_v4[6]), gw6, gate_acc4);
                        gate_acc5 = sycl::fma(static_cast<float>(in_v5[6]), gw6, gate_acc5);
                        gate_acc6 = sycl::fma(static_cast<float>(in_v6[6]), gw6, gate_acc6);
                        gate_acc7 = sycl::fma(static_cast<float>(in_v7[6]), gw6, gate_acc7);
                        gate_acc0 = sycl::fma(static_cast<float>(in_v0[7]), gw7, gate_acc0);
                        gate_acc1 = sycl::fma(static_cast<float>(in_v1[7]), gw7, gate_acc1);
                        gate_acc2 = sycl::fma(static_cast<float>(in_v2[7]), gw7, gate_acc2);
                        gate_acc3 = sycl::fma(static_cast<float>(in_v3[7]), gw7, gate_acc3);
                        gate_acc4 = sycl::fma(static_cast<float>(in_v4[7]), gw7, gate_acc4);
                        gate_acc5 = sycl::fma(static_cast<float>(in_v5[7]), gw7, gate_acc5);
                        gate_acc6 = sycl::fma(static_cast<float>(in_v6[7]), gw7, gate_acc6);
                        gate_acc7 = sycl::fma(static_cast<float>(in_v7[7]), gw7, gate_acc7);

                        const float uw0 = qmap[ub0 >> 4] * ua;
                        const float uw1 = qmap[ub0 & 0xF] * ua;
                        const float uw2 = qmap[ub1 >> 4] * ua;
                        const float uw3 = qmap[ub1 & 0xF] * ua;
                        const float uw4 = qmap[ub2 >> 4] * ua;
                        const float uw5 = qmap[ub2 & 0xF] * ua;
                        const float uw6 = qmap[ub3 >> 4] * ua;
                        const float uw7 = qmap[ub3 & 0xF] * ua;

                        up_acc0 = sycl::fma(static_cast<float>(in_v0[0]), uw0, up_acc0);
                        up_acc1 = sycl::fma(static_cast<float>(in_v1[0]), uw0, up_acc1);
                        up_acc2 = sycl::fma(static_cast<float>(in_v2[0]), uw0, up_acc2);
                        up_acc3 = sycl::fma(static_cast<float>(in_v3[0]), uw0, up_acc3);
                        up_acc4 = sycl::fma(static_cast<float>(in_v4[0]), uw0, up_acc4);
                        up_acc5 = sycl::fma(static_cast<float>(in_v5[0]), uw0, up_acc5);
                        up_acc6 = sycl::fma(static_cast<float>(in_v6[0]), uw0, up_acc6);
                        up_acc7 = sycl::fma(static_cast<float>(in_v7[0]), uw0, up_acc7);
                        up_acc0 = sycl::fma(static_cast<float>(in_v0[1]), uw1, up_acc0);
                        up_acc1 = sycl::fma(static_cast<float>(in_v1[1]), uw1, up_acc1);
                        up_acc2 = sycl::fma(static_cast<float>(in_v2[1]), uw1, up_acc2);
                        up_acc3 = sycl::fma(static_cast<float>(in_v3[1]), uw1, up_acc3);
                        up_acc4 = sycl::fma(static_cast<float>(in_v4[1]), uw1, up_acc4);
                        up_acc5 = sycl::fma(static_cast<float>(in_v5[1]), uw1, up_acc5);
                        up_acc6 = sycl::fma(static_cast<float>(in_v6[1]), uw1, up_acc6);
                        up_acc7 = sycl::fma(static_cast<float>(in_v7[1]), uw1, up_acc7);
                        up_acc0 = sycl::fma(static_cast<float>(in_v0[2]), uw2, up_acc0);
                        up_acc1 = sycl::fma(static_cast<float>(in_v1[2]), uw2, up_acc1);
                        up_acc2 = sycl::fma(static_cast<float>(in_v2[2]), uw2, up_acc2);
                        up_acc3 = sycl::fma(static_cast<float>(in_v3[2]), uw2, up_acc3);
                        up_acc4 = sycl::fma(static_cast<float>(in_v4[2]), uw2, up_acc4);
                        up_acc5 = sycl::fma(static_cast<float>(in_v5[2]), uw2, up_acc5);
                        up_acc6 = sycl::fma(static_cast<float>(in_v6[2]), uw2, up_acc6);
                        up_acc7 = sycl::fma(static_cast<float>(in_v7[2]), uw2, up_acc7);
                        up_acc0 = sycl::fma(static_cast<float>(in_v0[3]), uw3, up_acc0);
                        up_acc1 = sycl::fma(static_cast<float>(in_v1[3]), uw3, up_acc1);
                        up_acc2 = sycl::fma(static_cast<float>(in_v2[3]), uw3, up_acc2);
                        up_acc3 = sycl::fma(static_cast<float>(in_v3[3]), uw3, up_acc3);
                        up_acc4 = sycl::fma(static_cast<float>(in_v4[3]), uw3, up_acc4);
                        up_acc5 = sycl::fma(static_cast<float>(in_v5[3]), uw3, up_acc5);
                        up_acc6 = sycl::fma(static_cast<float>(in_v6[3]), uw3, up_acc6);
                        up_acc7 = sycl::fma(static_cast<float>(in_v7[3]), uw3, up_acc7);
                        up_acc0 = sycl::fma(static_cast<float>(in_v0[4]), uw4, up_acc0);
                        up_acc1 = sycl::fma(static_cast<float>(in_v1[4]), uw4, up_acc1);
                        up_acc2 = sycl::fma(static_cast<float>(in_v2[4]), uw4, up_acc2);
                        up_acc3 = sycl::fma(static_cast<float>(in_v3[4]), uw4, up_acc3);
                        up_acc4 = sycl::fma(static_cast<float>(in_v4[4]), uw4, up_acc4);
                        up_acc5 = sycl::fma(static_cast<float>(in_v5[4]), uw4, up_acc5);
                        up_acc6 = sycl::fma(static_cast<float>(in_v6[4]), uw4, up_acc6);
                        up_acc7 = sycl::fma(static_cast<float>(in_v7[4]), uw4, up_acc7);
                        up_acc0 = sycl::fma(static_cast<float>(in_v0[5]), uw5, up_acc0);
                        up_acc1 = sycl::fma(static_cast<float>(in_v1[5]), uw5, up_acc1);
                        up_acc2 = sycl::fma(static_cast<float>(in_v2[5]), uw5, up_acc2);
                        up_acc3 = sycl::fma(static_cast<float>(in_v3[5]), uw5, up_acc3);
                        up_acc4 = sycl::fma(static_cast<float>(in_v4[5]), uw5, up_acc4);
                        up_acc5 = sycl::fma(static_cast<float>(in_v5[5]), uw5, up_acc5);
                        up_acc6 = sycl::fma(static_cast<float>(in_v6[5]), uw5, up_acc6);
                        up_acc7 = sycl::fma(static_cast<float>(in_v7[5]), uw5, up_acc7);
                        up_acc0 = sycl::fma(static_cast<float>(in_v0[6]), uw6, up_acc0);
                        up_acc1 = sycl::fma(static_cast<float>(in_v1[6]), uw6, up_acc1);
                        up_acc2 = sycl::fma(static_cast<float>(in_v2[6]), uw6, up_acc2);
                        up_acc3 = sycl::fma(static_cast<float>(in_v3[6]), uw6, up_acc3);
                        up_acc4 = sycl::fma(static_cast<float>(in_v4[6]), uw6, up_acc4);
                        up_acc5 = sycl::fma(static_cast<float>(in_v5[6]), uw6, up_acc5);
                        up_acc6 = sycl::fma(static_cast<float>(in_v6[6]), uw6, up_acc6);
                        up_acc7 = sycl::fma(static_cast<float>(in_v7[6]), uw6, up_acc7);
                        up_acc0 = sycl::fma(static_cast<float>(in_v0[7]), uw7, up_acc0);
                        up_acc1 = sycl::fma(static_cast<float>(in_v1[7]), uw7, up_acc1);
                        up_acc2 = sycl::fma(static_cast<float>(in_v2[7]), uw7, up_acc2);
                        up_acc3 = sycl::fma(static_cast<float>(in_v3[7]), uw7, up_acc3);
                        up_acc4 = sycl::fma(static_cast<float>(in_v4[7]), uw7, up_acc4);
                        up_acc5 = sycl::fma(static_cast<float>(in_v5[7]), uw7, up_acc5);
                        up_acc6 = sycl::fma(static_cast<float>(in_v6[7]), uw7, up_acc6);
                        up_acc7 = sycl::fma(static_cast<float>(in_v7[7]), uw7, up_acc7);
                    }
                }

                float gate_sum0 = sycl::reduce_over_group(item.get_sub_group(), gate_acc0, sycl::plus<>());
                float up_sum0 = sycl::reduce_over_group(item.get_sub_group(), up_acc0, sycl::plus<>());
                float gate_sum1 = sycl::reduce_over_group(item.get_sub_group(), gate_acc1, sycl::plus<>());
                float up_sum1 = sycl::reduce_over_group(item.get_sub_group(), up_acc1, sycl::plus<>());
                float gate_sum2 = sycl::reduce_over_group(item.get_sub_group(), gate_acc2, sycl::plus<>());
                float up_sum2 = sycl::reduce_over_group(item.get_sub_group(), up_acc2, sycl::plus<>());
                float gate_sum3 = sycl::reduce_over_group(item.get_sub_group(), gate_acc3, sycl::plus<>());
                float up_sum3 = sycl::reduce_over_group(item.get_sub_group(), up_acc3, sycl::plus<>());
                float gate_sum4 = sycl::reduce_over_group(item.get_sub_group(), gate_acc4, sycl::plus<>());
                float up_sum4 = sycl::reduce_over_group(item.get_sub_group(), up_acc4, sycl::plus<>());
                float gate_sum5 = sycl::reduce_over_group(item.get_sub_group(), gate_acc5, sycl::plus<>());
                float up_sum5 = sycl::reduce_over_group(item.get_sub_group(), up_acc5, sycl::plus<>());
                float gate_sum6 = sycl::reduce_over_group(item.get_sub_group(), gate_acc6, sycl::plus<>());
                float up_sum6 = sycl::reduce_over_group(item.get_sub_group(), up_acc6, sycl::plus<>());
                float gate_sum7 = sycl::reduce_over_group(item.get_sub_group(), gate_acc7, sycl::plus<>());
                float up_sum7 = sycl::reduce_over_group(item.get_sub_group(), up_acc7, sycl::plus<>());

                if (sg_lane == 0 && global_row < total_rows) {
                    const int oct_idx = static_cast<int>(global_row / intermediate_size);
                    const int row = static_cast<int>(global_row % intermediate_size);

                    const int token0 = token_ids[oct_idx * 8];
                    const int rank0 = ranks[oct_idx * 8];
                    const float silu_gate0 = gate_sum0 / (1.0f + sycl::native::exp(-gate_sum0));
                    const size_t out_pos0 = (static_cast<size_t>(token0) * top_k + rank0) * intermediate_size + row;
                    h[out_pos0] = bf16(silu_gate0 * up_sum0);

                    const int token1 = token_ids[oct_idx * 8 + 1];
                    const int rank1 = ranks[oct_idx * 8 + 1];
                    const float silu_gate1 = gate_sum1 / (1.0f + sycl::native::exp(-gate_sum1));
                    const size_t out_pos1 = (static_cast<size_t>(token1) * top_k + rank1) * intermediate_size + row;
                    h[out_pos1] = bf16(silu_gate1 * up_sum1);

                    const int token2 = token_ids[oct_idx * 8 + 2];
                    const int rank2 = ranks[oct_idx * 8 + 2];
                    const float silu_gate2 = gate_sum2 / (1.0f + sycl::native::exp(-gate_sum2));
                    const size_t out_pos2 = (static_cast<size_t>(token2) * top_k + rank2) * intermediate_size + row;
                    h[out_pos2] = bf16(silu_gate2 * up_sum2);

                    const int token3 = token_ids[oct_idx * 8 + 3];
                    const int rank3 = ranks[oct_idx * 8 + 3];
                    const float silu_gate3 = gate_sum3 / (1.0f + sycl::native::exp(-gate_sum3));
                    const size_t out_pos3 = (static_cast<size_t>(token3) * top_k + rank3) * intermediate_size + row;
                    h[out_pos3] = bf16(silu_gate3 * up_sum3);

                    const int token4 = token_ids[oct_idx * 8 + 4];
                    const int rank4 = ranks[oct_idx * 8 + 4];
                    const float silu_gate4 = gate_sum4 / (1.0f + sycl::native::exp(-gate_sum4));
                    const size_t out_pos4 = (static_cast<size_t>(token4) * top_k + rank4) * intermediate_size + row;
                    h[out_pos4] = bf16(silu_gate4 * up_sum4);

                    const int token5 = token_ids[oct_idx * 8 + 5];
                    const int rank5 = ranks[oct_idx * 8 + 5];
                    const float silu_gate5 = gate_sum5 / (1.0f + sycl::native::exp(-gate_sum5));
                    const size_t out_pos5 = (static_cast<size_t>(token5) * top_k + rank5) * intermediate_size + row;
                    h[out_pos5] = bf16(silu_gate5 * up_sum5);

                    const int token6 = token_ids[oct_idx * 8 + 6];
                    const int rank6 = ranks[oct_idx * 8 + 6];
                    const float silu_gate6 = gate_sum6 / (1.0f + sycl::native::exp(-gate_sum6));
                    const size_t out_pos6 = (static_cast<size_t>(token6) * top_k + rank6) * intermediate_size + row;
                    h[out_pos6] = bf16(silu_gate6 * up_sum6);

                    const int token7 = token_ids[oct_idx * 8 + 7];
                    const int rank7 = ranks[oct_idx * 8 + 7];
                    const float silu_gate7 = gate_sum7 / (1.0f + sycl::native::exp(-gate_sum7));
                    const size_t out_pos7 = (static_cast<size_t>(token7) * top_k + rank7) * intermediate_size + row;
                    h[out_pos7] = bf16(silu_gate7 * up_sum7);
                }
            });
    });
}

template <bool UseNested, bool Compact = false, bool FixedNested256 = false>
sycl::event launch_moe_expert_major_prefill_down_8token(
    Context& ctx,
    const MoeExpertSlotDev* slots,
    const int* token_ids,
    const int* ranks,
    const float* quant_map,
    const bf16* h,
    float* down_acc,
    int total_eights,
    int top_k,
    int in_features,
    int out_features,
    int blocksize,
    const sycl::event* dep_event = nullptr) {
    const int packed_bytes_per_row = in_features / 2;
    const int blocks_per_row = in_features / blocksize;
    constexpr size_t wg_size = 256;
    constexpr size_t sub_group_size = 16;
    constexpr size_t rows_per_group = wg_size / sub_group_size;
    const size_t total_rows = static_cast<size_t>(total_eights) * out_features;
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

                float expert_acc0 = 0.0f;
                float expert_acc1 = 0.0f;
                float expert_acc2 = 0.0f;
                float expert_acc3 = 0.0f;
                float expert_acc4 = 0.0f;
                float expert_acc5 = 0.0f;
                float expert_acc6 = 0.0f;
                float expert_acc7 = 0.0f;

                if (global_row < total_rows) {
                    const int oct_idx = static_cast<int>(global_row / out_features);
                    const int row = static_cast<int>(global_row % out_features);

                    const auto& slot = slots[oct_idx * 8];
                    const int token0 = token_ids[oct_idx * 8];
                    const int rank0 = ranks[oct_idx * 8];
                    const int token1 = token_ids[oct_idx * 8 + 1];
                    const int rank1 = ranks[oct_idx * 8 + 1];
                    const int token2 = token_ids[oct_idx * 8 + 2];
                    const int rank2 = ranks[oct_idx * 8 + 2];
                    const int token3 = token_ids[oct_idx * 8 + 3];
                    const int rank3 = ranks[oct_idx * 8 + 3];
                    const int token4 = token_ids[oct_idx * 8 + 4];
                    const int rank4 = ranks[oct_idx * 8 + 4];
                    const int token5 = token_ids[oct_idx * 8 + 5];
                    const int rank5 = ranks[oct_idx * 8 + 5];
                    const int token6 = token_ids[oct_idx * 8 + 6];
                    const int rank6 = ranks[oct_idx * 8 + 6];
                    const int token7 = token_ids[oct_idx * 8 + 7];
                    const int rank7 = ranks[oct_idx * 8 + 7];

                    const bf16* in_expert0 = h + (static_cast<size_t>(token0) * top_k + rank0) * in_features;
                    const bf16* in_expert1 = h + (static_cast<size_t>(token1) * top_k + rank1) * in_features;
                    const bf16* in_expert2 = h + (static_cast<size_t>(token2) * top_k + rank2) * in_features;
                    const bf16* in_expert3 = h + (static_cast<size_t>(token3) * top_k + rank3) * in_features;
                    const bf16* in_expert4 = h + (static_cast<size_t>(token4) * top_k + rank4) * in_features;
                    const bf16* in_expert5 = h + (static_cast<size_t>(token5) * top_k + rank5) * in_features;
                    const bf16* in_expert6 = h + (static_cast<size_t>(token6) * top_k + rank6) * in_features;
                    const bf16* in_expert7 = h + (static_cast<size_t>(token7) * top_k + rank7) * in_features;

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
                        const vec8 in_v0 = *reinterpret_cast<const vec8*>(in_expert0 + byte_offset * 2);
                        const vec8 in_v1 = *reinterpret_cast<const vec8*>(in_expert1 + byte_offset * 2);
                        const vec8 in_v2 = *reinterpret_cast<const vec8*>(in_expert2 + byte_offset * 2);
                        const vec8 in_v3 = *reinterpret_cast<const vec8*>(in_expert3 + byte_offset * 2);
                        const vec8 in_v4 = *reinterpret_cast<const vec8*>(in_expert4 + byte_offset * 2);
                        const vec8 in_v5 = *reinterpret_cast<const vec8*>(in_expert5 + byte_offset * 2);
                        const vec8 in_v6 = *reinterpret_cast<const vec8*>(in_expert6 + byte_offset * 2);
                        const vec8 in_v7 = *reinterpret_cast<const vec8*>(in_expert7 + byte_offset * 2);

                        const uint8_t db0 = static_cast<uint8_t>(d4);
                        const uint8_t db1 = static_cast<uint8_t>(d4 >> 8);
                        const uint8_t db2 = static_cast<uint8_t>(d4 >> 16);
                        const uint8_t db3 = static_cast<uint8_t>(d4 >> 24);

                        const float dw0 = qmap[db0 >> 4] * da;
                        const float dw1 = qmap[db0 & 0xF] * da;
                        const float dw2 = qmap[db1 >> 4] * da;
                        const float dw3 = qmap[db1 & 0xF] * da;
                        const float dw4 = qmap[db2 >> 4] * da;
                        const float dw5 = qmap[db2 & 0xF] * da;
                        const float dw6 = qmap[db3 >> 4] * da;
                        const float dw7 = qmap[db3 & 0xF] * da;

                        expert_acc0 = sycl::fma(static_cast<float>(in_v0[0]), dw0, expert_acc0);
                        expert_acc1 = sycl::fma(static_cast<float>(in_v1[0]), dw0, expert_acc1);
                        expert_acc2 = sycl::fma(static_cast<float>(in_v2[0]), dw0, expert_acc2);
                        expert_acc3 = sycl::fma(static_cast<float>(in_v3[0]), dw0, expert_acc3);
                        expert_acc4 = sycl::fma(static_cast<float>(in_v4[0]), dw0, expert_acc4);
                        expert_acc5 = sycl::fma(static_cast<float>(in_v5[0]), dw0, expert_acc5);
                        expert_acc6 = sycl::fma(static_cast<float>(in_v6[0]), dw0, expert_acc6);
                        expert_acc7 = sycl::fma(static_cast<float>(in_v7[0]), dw0, expert_acc7);
                        expert_acc0 = sycl::fma(static_cast<float>(in_v0[1]), dw1, expert_acc0);
                        expert_acc1 = sycl::fma(static_cast<float>(in_v1[1]), dw1, expert_acc1);
                        expert_acc2 = sycl::fma(static_cast<float>(in_v2[1]), dw1, expert_acc2);
                        expert_acc3 = sycl::fma(static_cast<float>(in_v3[1]), dw1, expert_acc3);
                        expert_acc4 = sycl::fma(static_cast<float>(in_v4[1]), dw1, expert_acc4);
                        expert_acc5 = sycl::fma(static_cast<float>(in_v5[1]), dw1, expert_acc5);
                        expert_acc6 = sycl::fma(static_cast<float>(in_v6[1]), dw1, expert_acc6);
                        expert_acc7 = sycl::fma(static_cast<float>(in_v7[1]), dw1, expert_acc7);
                        expert_acc0 = sycl::fma(static_cast<float>(in_v0[2]), dw2, expert_acc0);
                        expert_acc1 = sycl::fma(static_cast<float>(in_v1[2]), dw2, expert_acc1);
                        expert_acc2 = sycl::fma(static_cast<float>(in_v2[2]), dw2, expert_acc2);
                        expert_acc3 = sycl::fma(static_cast<float>(in_v3[2]), dw2, expert_acc3);
                        expert_acc4 = sycl::fma(static_cast<float>(in_v4[2]), dw2, expert_acc4);
                        expert_acc5 = sycl::fma(static_cast<float>(in_v5[2]), dw2, expert_acc5);
                        expert_acc6 = sycl::fma(static_cast<float>(in_v6[2]), dw2, expert_acc6);
                        expert_acc7 = sycl::fma(static_cast<float>(in_v7[2]), dw2, expert_acc7);
                        expert_acc0 = sycl::fma(static_cast<float>(in_v0[3]), dw3, expert_acc0);
                        expert_acc1 = sycl::fma(static_cast<float>(in_v1[3]), dw3, expert_acc1);
                        expert_acc2 = sycl::fma(static_cast<float>(in_v2[3]), dw3, expert_acc2);
                        expert_acc3 = sycl::fma(static_cast<float>(in_v3[3]), dw3, expert_acc3);
                        expert_acc4 = sycl::fma(static_cast<float>(in_v4[3]), dw3, expert_acc4);
                        expert_acc5 = sycl::fma(static_cast<float>(in_v5[3]), dw3, expert_acc5);
                        expert_acc6 = sycl::fma(static_cast<float>(in_v6[3]), dw3, expert_acc6);
                        expert_acc7 = sycl::fma(static_cast<float>(in_v7[3]), dw3, expert_acc7);
                        expert_acc0 = sycl::fma(static_cast<float>(in_v0[4]), dw4, expert_acc0);
                        expert_acc1 = sycl::fma(static_cast<float>(in_v1[4]), dw4, expert_acc1);
                        expert_acc2 = sycl::fma(static_cast<float>(in_v2[4]), dw4, expert_acc2);
                        expert_acc3 = sycl::fma(static_cast<float>(in_v3[4]), dw4, expert_acc3);
                        expert_acc4 = sycl::fma(static_cast<float>(in_v4[4]), dw4, expert_acc4);
                        expert_acc5 = sycl::fma(static_cast<float>(in_v5[4]), dw4, expert_acc5);
                        expert_acc6 = sycl::fma(static_cast<float>(in_v6[4]), dw4, expert_acc6);
                        expert_acc7 = sycl::fma(static_cast<float>(in_v7[4]), dw4, expert_acc7);
                        expert_acc0 = sycl::fma(static_cast<float>(in_v0[5]), dw5, expert_acc0);
                        expert_acc1 = sycl::fma(static_cast<float>(in_v1[5]), dw5, expert_acc1);
                        expert_acc2 = sycl::fma(static_cast<float>(in_v2[5]), dw5, expert_acc2);
                        expert_acc3 = sycl::fma(static_cast<float>(in_v3[5]), dw5, expert_acc3);
                        expert_acc4 = sycl::fma(static_cast<float>(in_v4[5]), dw5, expert_acc4);
                        expert_acc5 = sycl::fma(static_cast<float>(in_v5[5]), dw5, expert_acc5);
                        expert_acc6 = sycl::fma(static_cast<float>(in_v6[5]), dw5, expert_acc6);
                        expert_acc7 = sycl::fma(static_cast<float>(in_v7[5]), dw5, expert_acc7);
                        expert_acc0 = sycl::fma(static_cast<float>(in_v0[6]), dw6, expert_acc0);
                        expert_acc1 = sycl::fma(static_cast<float>(in_v1[6]), dw6, expert_acc1);
                        expert_acc2 = sycl::fma(static_cast<float>(in_v2[6]), dw6, expert_acc2);
                        expert_acc3 = sycl::fma(static_cast<float>(in_v3[6]), dw6, expert_acc3);
                        expert_acc4 = sycl::fma(static_cast<float>(in_v4[6]), dw6, expert_acc4);
                        expert_acc5 = sycl::fma(static_cast<float>(in_v5[6]), dw6, expert_acc5);
                        expert_acc6 = sycl::fma(static_cast<float>(in_v6[6]), dw6, expert_acc6);
                        expert_acc7 = sycl::fma(static_cast<float>(in_v7[6]), dw6, expert_acc7);
                        expert_acc0 = sycl::fma(static_cast<float>(in_v0[7]), dw7, expert_acc0);
                        expert_acc1 = sycl::fma(static_cast<float>(in_v1[7]), dw7, expert_acc1);
                        expert_acc2 = sycl::fma(static_cast<float>(in_v2[7]), dw7, expert_acc2);
                        expert_acc3 = sycl::fma(static_cast<float>(in_v3[7]), dw7, expert_acc3);
                        expert_acc4 = sycl::fma(static_cast<float>(in_v4[7]), dw7, expert_acc4);
                        expert_acc5 = sycl::fma(static_cast<float>(in_v5[7]), dw7, expert_acc5);
                        expert_acc6 = sycl::fma(static_cast<float>(in_v6[7]), dw7, expert_acc6);
                        expert_acc7 = sycl::fma(static_cast<float>(in_v7[7]), dw7, expert_acc7);
                    }
                }

                float expert_sum0 = sycl::reduce_over_group(item.get_sub_group(), expert_acc0, sycl::plus<>());
                float expert_sum1 = sycl::reduce_over_group(item.get_sub_group(), expert_acc1, sycl::plus<>());
                float expert_sum2 = sycl::reduce_over_group(item.get_sub_group(), expert_acc2, sycl::plus<>());
                float expert_sum3 = sycl::reduce_over_group(item.get_sub_group(), expert_acc3, sycl::plus<>());
                float expert_sum4 = sycl::reduce_over_group(item.get_sub_group(), expert_acc4, sycl::plus<>());
                float expert_sum5 = sycl::reduce_over_group(item.get_sub_group(), expert_acc5, sycl::plus<>());
                float expert_sum6 = sycl::reduce_over_group(item.get_sub_group(), expert_acc6, sycl::plus<>());
                float expert_sum7 = sycl::reduce_over_group(item.get_sub_group(), expert_acc7, sycl::plus<>());

                if (sg_lane == 0 && global_row < total_rows) {
                    const int oct_idx = static_cast<int>(global_row / out_features);
                    const int row = static_cast<int>(global_row % out_features);

                    const int token0 = token_ids[oct_idx * 8];
                    const int rank0 = ranks[oct_idx * 8];
                    const size_t out_pos0 = (Compact ? size_t(oct_idx * 8 + 0) : size_t(token0) * top_k + rank0) * out_features + row;
                    down_acc[out_pos0] = expert_sum0;

                    const int token1 = token_ids[oct_idx * 8 + 1];
                    const int rank1 = ranks[oct_idx * 8 + 1];
                    const size_t out_pos1 = (Compact ? size_t(oct_idx * 8 + 1) : size_t(token1) * top_k + rank1) * out_features + row;
                    down_acc[out_pos1] = expert_sum1;

                    const int token2 = token_ids[oct_idx * 8 + 2];
                    const int rank2 = ranks[oct_idx * 8 + 2];
                    const size_t out_pos2 = (Compact ? size_t(oct_idx * 8 + 2) : size_t(token2) * top_k + rank2) * out_features + row;
                    down_acc[out_pos2] = expert_sum2;

                    const int token3 = token_ids[oct_idx * 8 + 3];
                    const int rank3 = ranks[oct_idx * 8 + 3];
                    const size_t out_pos3 = (Compact ? size_t(oct_idx * 8 + 3) : size_t(token3) * top_k + rank3) * out_features + row;
                    down_acc[out_pos3] = expert_sum3;

                    const int token4 = token_ids[oct_idx * 8 + 4];
                    const int rank4 = ranks[oct_idx * 8 + 4];
                    const size_t out_pos4 = (Compact ? size_t(oct_idx * 8 + 4) : size_t(token4) * top_k + rank4) * out_features + row;
                    down_acc[out_pos4] = expert_sum4;

                    const int token5 = token_ids[oct_idx * 8 + 5];
                    const int rank5 = ranks[oct_idx * 8 + 5];
                    const size_t out_pos5 = (Compact ? size_t(oct_idx * 8 + 5) : size_t(token5) * top_k + rank5) * out_features + row;
                    down_acc[out_pos5] = expert_sum5;

                    const int token6 = token_ids[oct_idx * 8 + 6];
                    const int rank6 = ranks[oct_idx * 8 + 6];
                    const size_t out_pos6 = (Compact ? size_t(oct_idx * 8 + 6) : size_t(token6) * top_k + rank6) * out_features + row;
                    down_acc[out_pos6] = expert_sum6;

                    const int token7 = token_ids[oct_idx * 8 + 7];
                    const int rank7 = ranks[oct_idx * 8 + 7];
                    const size_t out_pos7 = (Compact ? size_t(oct_idx * 8 + 7) : size_t(token7) * top_k + rank7) * out_features + row;
                    down_acc[out_pos7] = expert_sum7;
                }
            });
    });
}

} // namespace

sycl::event moe_prefill_gate_up_rows(
    Context& ctx,
    const MoeExpertSlotDev* slots,
    const float* quant_map,
    const bf16* x,
    bf16* h,
    int tokens,
    int num_active_experts,
    int in_features,
    int intermediate_size,
    int blocksize,
    const sycl::event* dep_event,
    bool use_nested,
    bool nested_fixed256) {
    if (tokens <= 0 || num_active_experts <= 0) return {};

    bool nested = use_nested;
    if (!nested) {
        auto alloc_type = sycl::get_pointer_type(slots, ctx.queue().get_context());
        if (alloc_type != sycl::usm::alloc::device) {
            if (slots[0].gate_up_nested.codes != nullptr) {
                nested = true;
            }
        }
    }

    if (nested) {
        if (nested_fixed256) return launch_moe_prefill_gate_up_rows<true, true>(
            ctx, slots, quant_map, x, h, tokens, num_active_experts,
            in_features, intermediate_size, blocksize, dep_event);
        return launch_moe_prefill_gate_up_rows<true, false>(
            ctx, slots, quant_map, x, h, tokens, num_active_experts,
            in_features, intermediate_size, blocksize, dep_event);
    }
    return launch_moe_prefill_gate_up_rows<false>(
        ctx, slots, quant_map, x, h, tokens, num_active_experts,
        in_features, intermediate_size, blocksize, dep_event);
}

sycl::event moe_prefill_down_rows(
    Context& ctx,
    const MoeExpertSlotDev* slots,
    const float* weights,
    const float* quant_map,
    const bf16* h,
    bf16* y,
    int tokens,
    int num_active_experts,
    int in_features,
    int out_features,
    int blocksize,
    const bf16* shared_out,
    const bf16* shared_gate,
    const sycl::event* dep_event,
    bool use_nested,
    bool nested_fixed256) {
    if (tokens <= 0 || num_active_experts <= 0) return {};

    bool nested = use_nested;
    if (!nested) {
        auto alloc_type = sycl::get_pointer_type(slots, ctx.queue().get_context());
        if (alloc_type != sycl::usm::alloc::device) {
            if (slots[0].down_nested.codes != nullptr) {
                nested = true;
            }
        }
    }

    if (nested) {
        if (nested_fixed256) return launch_moe_prefill_down_rows<true, true>(
            ctx, slots, weights, quant_map, h, y, tokens, num_active_experts,
            in_features, out_features, blocksize, shared_out, shared_gate, dep_event);
        return launch_moe_prefill_down_rows<true, false>(
            ctx, slots, weights, quant_map, h, y, tokens, num_active_experts,
            in_features, out_features, blocksize, shared_out, shared_gate, dep_event);
    }
    return launch_moe_prefill_down_rows<false>(
        ctx, slots, weights, quant_map, h, y, tokens, num_active_experts,
        in_features, out_features, blocksize, shared_out, shared_gate, dep_event);
}

void moe_silu_gate_up_mul_flat(
    Context& ctx,
    const bf16* gate_up,
    bf16* out,
    int total_tokens,
    int intermediate_size) {
    const size_t total_elements = static_cast<size_t>(total_tokens) * intermediate_size;
    constexpr size_t wg = 256;
    if ((intermediate_size % 8) == 0) {
        const size_t vecs_per_row = static_cast<size_t>(intermediate_size / 8);
        const size_t total_vecs = static_cast<size_t>(total_tokens) * vecs_per_row;
        const size_t num_wgs = (total_vecs + wg - 1) / wg;
        ctx.queue().submit([&](sycl::handler& cgh) {
            cgh.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(num_wgs * wg), sycl::range<1>(wg)),
                [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                    const size_t v_idx = item.get_global_id(0);
                    if (v_idx < total_vecs) {
                        const size_t t = v_idx / vecs_per_row;
                        const size_t c8 = (v_idx - t * vecs_per_row) * 8;
                        const size_t row_base = t * static_cast<size_t>(2 * intermediate_size);
                        const auto g8 = *reinterpret_cast<const sycl::vec<bf16, 8>*>(gate_up + row_base + c8);
                        const auto u8 = *reinterpret_cast<const sycl::vec<bf16, 8>*>(gate_up + row_base + intermediate_size + c8);
                        sycl::vec<bf16, 8> res;
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            const float g_f = static_cast<float>(g8[k]);
                            const float u_f = static_cast<float>(u8[k]);
                            const float silu_g = g_f / (1.0f + sycl::native::exp(-g_f));
                            res[k] = bf16(silu_g * u_f);
                        }
                        *reinterpret_cast<sycl::vec<bf16, 8>*>(out + v_idx * 8) = res;
                    }
                });
        });
        return;
    }
    const size_t num_wgs = (total_elements + wg - 1) / wg;

    ctx.queue().submit([&](sycl::handler& cgh) {
        cgh.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(num_wgs * wg), sycl::range<1>(wg)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const size_t idx = item.get_global_id(0);
                if (idx < total_elements) {
                    const size_t t = idx / intermediate_size;
                    const size_t i = idx % intermediate_size;
                    const size_t row_stride = static_cast<size_t>(2) * intermediate_size;
                    const bf16 g_val = gate_up[t * row_stride + i];
                    const bf16 u_val = gate_up[t * row_stride + intermediate_size + i];
                    const float g_f = static_cast<float>(g_val);
                    const float u_f = static_cast<float>(u_val);
                    const float silu_g = g_f / (1.0f + sycl::native::exp(-g_f));
                    out[idx] = bf16(silu_g * u_f);
                }
            });
    });
}

sycl::event moe_expert_major_prefill_gate_up_2token(
    Context& ctx,
    const MoeExpertSlotDev* slots,
    const int* token_ids,
    const int* ranks,
    const float* quant_map,
    const bf16* x,
    bf16* h,
    int total_pairs,
    int top_k,
    int in_features,
    int intermediate_size,
    int blocksize,
    const sycl::event* dep_event,
    bool use_nested,
    bool nested_fixed256) {
    if (total_pairs <= 0) return {};
    if (use_nested) {
        if (nested_fixed256) return launch_moe_expert_major_prefill_gate_up_2token<true, true>(
            ctx, slots, token_ids, ranks, quant_map, x, h, total_pairs, top_k,
            in_features, intermediate_size, blocksize, dep_event);
        return launch_moe_expert_major_prefill_gate_up_2token<true, false>(
            ctx, slots, token_ids, ranks, quant_map, x, h, total_pairs, top_k,
            in_features, intermediate_size, blocksize, dep_event);
    }
    return launch_moe_expert_major_prefill_gate_up_2token<false>(
        ctx, slots, token_ids, ranks, quant_map, x, h, total_pairs, top_k,
        in_features, intermediate_size, blocksize, dep_event);
}

sycl::event moe_expert_major_prefill_down_2token(
    Context& ctx,
    const MoeExpertSlotDev* slots,
    const int* token_ids,
    const int* ranks,
    const float* quant_map,
    const bf16* h,
    float* down_acc,
    int total_pairs,
    int top_k,
    int in_features,
    int out_features,
    int blocksize,
    const sycl::event* dep_event,
    bool use_nested,
    bool nested_fixed256) {
    if (total_pairs <= 0) return {};
    if (use_nested) {
        if (nested_fixed256) return launch_moe_expert_major_prefill_down_2token<true, false, true>(
            ctx, slots, token_ids, ranks, quant_map, h, down_acc, total_pairs, top_k,
            in_features, out_features, blocksize, dep_event);
        return launch_moe_expert_major_prefill_down_2token<true, false, false>(
            ctx, slots, token_ids, ranks, quant_map, h, down_acc, total_pairs, top_k,
            in_features, out_features, blocksize, dep_event);
    }
    return launch_moe_expert_major_prefill_down_2token<false>(
        ctx, slots, token_ids, ranks, quant_map, h, down_acc, total_pairs, top_k,
        in_features, out_features, blocksize, dep_event);
}

sycl::event moe_expert_major_prefill_gate_up_4token(
    Context& ctx,
    const MoeExpertSlotDev* slots,
    const int* token_ids,
    const int* ranks,
    const float* quant_map,
    const bf16* x,
    bf16* h,
    int total_quads,
    int top_k,
    int in_features,
    int intermediate_size,
    int blocksize,
    const sycl::event* dep_event,
    bool use_nested,
    bool nested_fixed256) {
    if (total_quads <= 0) return {};
    const bool act_slm = q4e_prefill_act_slm_enabled() &&
        q4e_act_slm_shape_ok(in_features, intermediate_size, 4);
    if (act_slm) {
        if (use_nested) {
            if (nested_fixed256) return launch_moe_expert_major_prefill_gate_up_4token<true, true, true>(
                ctx, slots, token_ids, ranks, quant_map, x, h, total_quads, top_k,
                in_features, intermediate_size, blocksize, dep_event);
            return launch_moe_expert_major_prefill_gate_up_4token<true, false, true>(
                ctx, slots, token_ids, ranks, quant_map, x, h, total_quads, top_k,
                in_features, intermediate_size, blocksize, dep_event);
        }
        return launch_moe_expert_major_prefill_gate_up_4token<false, false, true>(
            ctx, slots, token_ids, ranks, quant_map, x, h, total_quads, top_k,
            in_features, intermediate_size, blocksize, dep_event);
    }
    if (use_nested) {
        if (nested_fixed256) return launch_moe_expert_major_prefill_gate_up_4token<true, true>(
            ctx, slots, token_ids, ranks, quant_map, x, h, total_quads, top_k,
            in_features, intermediate_size, blocksize, dep_event);
        return launch_moe_expert_major_prefill_gate_up_4token<true, false>(
            ctx, slots, token_ids, ranks, quant_map, x, h, total_quads, top_k,
            in_features, intermediate_size, blocksize, dep_event);
    }
    return launch_moe_expert_major_prefill_gate_up_4token<false>(
        ctx, slots, token_ids, ranks, quant_map, x, h, total_quads, top_k,
        in_features, intermediate_size, blocksize, dep_event);
}

sycl::event moe_expert_major_prefill_down_4token(
    Context& ctx,
    const MoeExpertSlotDev* slots,
    const int* token_ids,
    const int* ranks,
    const float* quant_map,
    const bf16* h,
    float* down_acc,
    int total_quads,
    int top_k,
    int in_features,
    int out_features,
    int blocksize,
    const sycl::event* dep_event,
    bool use_nested,
    bool nested_fixed256) {
    if (total_quads <= 0) return {};
    const bool act_slm = q4e_prefill_act_slm_enabled() &&
        q4e_act_slm_shape_ok(in_features, out_features, 4);
    if (act_slm) {
        if (use_nested) {
            if (nested_fixed256) return launch_moe_expert_major_prefill_down_4token<true, false, true, true>(
                ctx, slots, token_ids, ranks, quant_map, h, down_acc, total_quads, top_k,
                in_features, out_features, blocksize, dep_event);
            return launch_moe_expert_major_prefill_down_4token<true, false, false, true>(
                ctx, slots, token_ids, ranks, quant_map, h, down_acc, total_quads, top_k,
                in_features, out_features, blocksize, dep_event);
        }
        return launch_moe_expert_major_prefill_down_4token<false, false, false, true>(
            ctx, slots, token_ids, ranks, quant_map, h, down_acc, total_quads, top_k,
            in_features, out_features, blocksize, dep_event);
    }
    if (use_nested) {
        if (nested_fixed256) return launch_moe_expert_major_prefill_down_4token<true, false, true>(
            ctx, slots, token_ids, ranks, quant_map, h, down_acc, total_quads, top_k,
            in_features, out_features, blocksize, dep_event);
        return launch_moe_expert_major_prefill_down_4token<true, false, false>(
            ctx, slots, token_ids, ranks, quant_map, h, down_acc, total_quads, top_k,
            in_features, out_features, blocksize, dep_event);
    }
    return launch_moe_expert_major_prefill_down_4token<false>(
        ctx, slots, token_ids, ranks, quant_map, h, down_acc, total_quads, top_k,
        in_features, out_features, blocksize, dep_event);
}

// Phase Q4E WG-share: opt-in regrouping of the 4-token quad section. share_quads
// selects how many of the 16 subgroups in a workgroup stream the same weight
// rows for different token quads. Results are bit-exact against the 4-token
// kernels above; invalid share_quads values fall back to the plain 4-token path.
sycl::event moe_expert_major_prefill_gate_up_4token_wgshare(
    Context& ctx,
    const MoeExpertSlotDev* slots,
    const int* token_ids,
    const int* ranks,
    const float* quant_map,
    const bf16* x,
    bf16* h,
    int total_quads,
    int top_k,
    int in_features,
    int intermediate_size,
    int blocksize,
    const sycl::event* dep_event,
    bool use_nested,
    int share_quads,
    bool nested_fixed256) {
    if (total_quads <= 0) return {};
    if (share_quads == 2) {
        if (use_nested) {
            if (nested_fixed256) return launch_moe_expert_major_prefill_gate_up_4token_wgshare<true, true, 2>(
                ctx, slots, token_ids, ranks, quant_map, x, h, total_quads, top_k,
                in_features, intermediate_size, blocksize, dep_event);
            return launch_moe_expert_major_prefill_gate_up_4token_wgshare<true, false, 2>(
                ctx, slots, token_ids, ranks, quant_map, x, h, total_quads, top_k,
                in_features, intermediate_size, blocksize, dep_event);
        }
        return launch_moe_expert_major_prefill_gate_up_4token_wgshare<false, false, 2>(
            ctx, slots, token_ids, ranks, quant_map, x, h, total_quads, top_k,
            in_features, intermediate_size, blocksize, dep_event);
    }
    if (share_quads == 4) {
        if (use_nested) {
            if (nested_fixed256) return launch_moe_expert_major_prefill_gate_up_4token_wgshare<true, true, 4>(
                ctx, slots, token_ids, ranks, quant_map, x, h, total_quads, top_k,
                in_features, intermediate_size, blocksize, dep_event);
            return launch_moe_expert_major_prefill_gate_up_4token_wgshare<true, false, 4>(
                ctx, slots, token_ids, ranks, quant_map, x, h, total_quads, top_k,
                in_features, intermediate_size, blocksize, dep_event);
        }
        return launch_moe_expert_major_prefill_gate_up_4token_wgshare<false, false, 4>(
            ctx, slots, token_ids, ranks, quant_map, x, h, total_quads, top_k,
            in_features, intermediate_size, blocksize, dep_event);
    }
    if (share_quads == 8) {
        if (use_nested) {
            if (nested_fixed256) return launch_moe_expert_major_prefill_gate_up_4token_wgshare<true, true, 8>(
                ctx, slots, token_ids, ranks, quant_map, x, h, total_quads, top_k,
                in_features, intermediate_size, blocksize, dep_event);
            return launch_moe_expert_major_prefill_gate_up_4token_wgshare<true, false, 8>(
                ctx, slots, token_ids, ranks, quant_map, x, h, total_quads, top_k,
                in_features, intermediate_size, blocksize, dep_event);
        }
        return launch_moe_expert_major_prefill_gate_up_4token_wgshare<false, false, 8>(
            ctx, slots, token_ids, ranks, quant_map, x, h, total_quads, top_k,
            in_features, intermediate_size, blocksize, dep_event);
    }
    if (use_nested) {
        if (nested_fixed256) return launch_moe_expert_major_prefill_gate_up_4token<true, true>(
            ctx, slots, token_ids, ranks, quant_map, x, h, total_quads, top_k,
            in_features, intermediate_size, blocksize, dep_event);
        return launch_moe_expert_major_prefill_gate_up_4token<true, false>(
            ctx, slots, token_ids, ranks, quant_map, x, h, total_quads, top_k,
            in_features, intermediate_size, blocksize, dep_event);
    }
    return launch_moe_expert_major_prefill_gate_up_4token<false>(
        ctx, slots, token_ids, ranks, quant_map, x, h, total_quads, top_k,
        in_features, intermediate_size, blocksize, dep_event);
}
sycl::event moe_expert_major_prefill_gate_up_4token_wgshare_nounpack(
    Context& ctx,
    const MoeExpertSlotDev* slots,
    const int* token_ids,
    const int* ranks,
    const float* quant_map,
    const bf16* x,
    bf16* h,
    int total_quads,
    int top_k,
    int in_features,
    int intermediate_size,
    int blocksize,
    const sycl::event* dep_event,
    bool use_nested,
    int share_quads,
    bool nested_fixed256) {
    if (total_quads <= 0) return {};
    if (share_quads == 2) {
        if (use_nested) {
            if (nested_fixed256) return launch_moe_expert_major_prefill_gate_up_4token_wgshare_nounpack<true, true, 2>(
                ctx, slots, token_ids, ranks, quant_map, x, h, total_quads, top_k,
                in_features, intermediate_size, blocksize, dep_event);
            return launch_moe_expert_major_prefill_gate_up_4token_wgshare_nounpack<true, false, 2>(
                ctx, slots, token_ids, ranks, quant_map, x, h, total_quads, top_k,
                in_features, intermediate_size, blocksize, dep_event);
        }
        return launch_moe_expert_major_prefill_gate_up_4token_wgshare_nounpack<false, false, 2>(
            ctx, slots, token_ids, ranks, quant_map, x, h, total_quads, top_k,
            in_features, intermediate_size, blocksize, dep_event);
    }
    if (share_quads == 4) {
        if (use_nested) {
            if (nested_fixed256) return launch_moe_expert_major_prefill_gate_up_4token_wgshare_nounpack<true, true, 4>(
                ctx, slots, token_ids, ranks, quant_map, x, h, total_quads, top_k,
                in_features, intermediate_size, blocksize, dep_event);
            return launch_moe_expert_major_prefill_gate_up_4token_wgshare_nounpack<true, false, 4>(
                ctx, slots, token_ids, ranks, quant_map, x, h, total_quads, top_k,
                in_features, intermediate_size, blocksize, dep_event);
        }
        return launch_moe_expert_major_prefill_gate_up_4token_wgshare_nounpack<false, false, 4>(
            ctx, slots, token_ids, ranks, quant_map, x, h, total_quads, top_k,
            in_features, intermediate_size, blocksize, dep_event);
    }
    if (share_quads == 8) {
        if (use_nested) {
            if (nested_fixed256) return launch_moe_expert_major_prefill_gate_up_4token_wgshare_nounpack<true, true, 8>(
                ctx, slots, token_ids, ranks, quant_map, x, h, total_quads, top_k,
                in_features, intermediate_size, blocksize, dep_event);
            return launch_moe_expert_major_prefill_gate_up_4token_wgshare_nounpack<true, false, 8>(
                ctx, slots, token_ids, ranks, quant_map, x, h, total_quads, top_k,
                in_features, intermediate_size, blocksize, dep_event);
        }
        return launch_moe_expert_major_prefill_gate_up_4token_wgshare_nounpack<false, false, 8>(
            ctx, slots, token_ids, ranks, quant_map, x, h, total_quads, top_k,
            in_features, intermediate_size, blocksize, dep_event);
    }
    if (use_nested) {
        if (nested_fixed256) return launch_moe_expert_major_prefill_gate_up_4token<true, true>(
            ctx, slots, token_ids, ranks, quant_map, x, h, total_quads, top_k,
            in_features, intermediate_size, blocksize, dep_event);
        return launch_moe_expert_major_prefill_gate_up_4token<true, false>(
            ctx, slots, token_ids, ranks, quant_map, x, h, total_quads, top_k,
            in_features, intermediate_size, blocksize, dep_event);
    }
    return launch_moe_expert_major_prefill_gate_up_4token<false>(
        ctx, slots, token_ids, ranks, quant_map, x, h, total_quads, top_k,
        in_features, intermediate_size, blocksize, dep_event);
}
sycl::event moe_expert_major_prefill_gate_up_4token_wgshare_slm(
    Context& ctx,
    const MoeExpertSlotDev* slots,
    const int* token_ids,
    const int* ranks,
    const float* quant_map,
    const bf16* x,
    bf16* h,
    int total_quads,
    int top_k,
    int in_features,
    int intermediate_size,
    int blocksize,
    const sycl::event* dep_event,
    bool use_nested,
    bool nested_fixed256) {
    if (total_quads <= 0) return {};
    if (use_nested) {
        if (nested_fixed256) return launch_moe_expert_major_prefill_gate_up_4token_wgshare_slm<true, true>(
            ctx, slots, token_ids, ranks, quant_map, x, h, total_quads, top_k,
            in_features, intermediate_size, blocksize, dep_event);
        return launch_moe_expert_major_prefill_gate_up_4token_wgshare_slm<true, false>(
            ctx, slots, token_ids, ranks, quant_map, x, h, total_quads, top_k,
            in_features, intermediate_size, blocksize, dep_event);
    }
    return launch_moe_expert_major_prefill_gate_up_4token_wgshare_slm<false, false>(
        ctx, slots, token_ids, ranks, quant_map, x, h, total_quads, top_k,
        in_features, intermediate_size, blocksize, dep_event);
}
sycl::event moe_expert_major_prefill_gate_up_4token_wgshare_nolut(
    Context& ctx,
    const MoeExpertSlotDev* slots,
    const int* token_ids,
    const int* ranks,
    const float* quant_map,
    const bf16* x,
    bf16* h,
    int total_quads,
    int top_k,
    int in_features,
    int intermediate_size,
    int blocksize,
    const sycl::event* dep_event,
    bool use_nested,
    int share_quads,
    bool nested_fixed256) {
    if (total_quads <= 0) return {};
    if (share_quads == 2) {
        if (use_nested) {
            if (nested_fixed256) return launch_moe_expert_major_prefill_gate_up_4token_wgshare_nolut<true, true, 2>(
                ctx, slots, token_ids, ranks, quant_map, x, h, total_quads, top_k,
                in_features, intermediate_size, blocksize, dep_event);
            return launch_moe_expert_major_prefill_gate_up_4token_wgshare_nolut<true, false, 2>(
                ctx, slots, token_ids, ranks, quant_map, x, h, total_quads, top_k,
                in_features, intermediate_size, blocksize, dep_event);
        }
        return launch_moe_expert_major_prefill_gate_up_4token_wgshare_nolut<false, false, 2>(
            ctx, slots, token_ids, ranks, quant_map, x, h, total_quads, top_k,
            in_features, intermediate_size, blocksize, dep_event);
    }
    if (share_quads == 4) {
        if (use_nested) {
            if (nested_fixed256) return launch_moe_expert_major_prefill_gate_up_4token_wgshare_nolut<true, true, 4>(
                ctx, slots, token_ids, ranks, quant_map, x, h, total_quads, top_k,
                in_features, intermediate_size, blocksize, dep_event);
            return launch_moe_expert_major_prefill_gate_up_4token_wgshare_nolut<true, false, 4>(
                ctx, slots, token_ids, ranks, quant_map, x, h, total_quads, top_k,
                in_features, intermediate_size, blocksize, dep_event);
        }
        return launch_moe_expert_major_prefill_gate_up_4token_wgshare_nolut<false, false, 4>(
            ctx, slots, token_ids, ranks, quant_map, x, h, total_quads, top_k,
            in_features, intermediate_size, blocksize, dep_event);
    }
    if (share_quads == 8) {
        if (use_nested) {
            if (nested_fixed256) return launch_moe_expert_major_prefill_gate_up_4token_wgshare_nolut<true, true, 8>(
                ctx, slots, token_ids, ranks, quant_map, x, h, total_quads, top_k,
                in_features, intermediate_size, blocksize, dep_event);
            return launch_moe_expert_major_prefill_gate_up_4token_wgshare_nolut<true, false, 8>(
                ctx, slots, token_ids, ranks, quant_map, x, h, total_quads, top_k,
                in_features, intermediate_size, blocksize, dep_event);
        }
        return launch_moe_expert_major_prefill_gate_up_4token_wgshare_nolut<false, false, 8>(
            ctx, slots, token_ids, ranks, quant_map, x, h, total_quads, top_k,
            in_features, intermediate_size, blocksize, dep_event);
    }
    if (use_nested) {
        if (nested_fixed256) return launch_moe_expert_major_prefill_gate_up_4token<true, true>(
            ctx, slots, token_ids, ranks, quant_map, x, h, total_quads, top_k,
            in_features, intermediate_size, blocksize, dep_event);
        return launch_moe_expert_major_prefill_gate_up_4token<true, false>(
            ctx, slots, token_ids, ranks, quant_map, x, h, total_quads, top_k,
            in_features, intermediate_size, blocksize, dep_event);
    }
    return launch_moe_expert_major_prefill_gate_up_4token<false>(
        ctx, slots, token_ids, ranks, quant_map, x, h, total_quads, top_k,
        in_features, intermediate_size, blocksize, dep_event);
}

sycl::event moe_expert_major_prefill_down_4token_wgshare(
    Context& ctx,
    const MoeExpertSlotDev* slots,
    const int* token_ids,
    const int* ranks,
    const float* quant_map,
    const bf16* h,
    float* down_acc,
    int total_quads,
    int top_k,
    int in_features,
    int out_features,
    int blocksize,
    const sycl::event* dep_event,
    bool use_nested,
    int share_quads,
    bool nested_fixed256) {
    if (total_quads <= 0) return {};
    if (share_quads == 2) {
        if (use_nested) {
            if (nested_fixed256) return launch_moe_expert_major_prefill_down_4token_wgshare<true, false, true, 2>(
                ctx, slots, token_ids, ranks, quant_map, h, down_acc, total_quads, top_k,
                in_features, out_features, blocksize, dep_event);
            return launch_moe_expert_major_prefill_down_4token_wgshare<true, false, false, 2>(
                ctx, slots, token_ids, ranks, quant_map, h, down_acc, total_quads, top_k,
                in_features, out_features, blocksize, dep_event);
        }
        return launch_moe_expert_major_prefill_down_4token_wgshare<false, false, false, 2>(
            ctx, slots, token_ids, ranks, quant_map, h, down_acc, total_quads, top_k,
            in_features, out_features, blocksize, dep_event);
    }
    if (share_quads == 4) {
        if (use_nested) {
            if (nested_fixed256) return launch_moe_expert_major_prefill_down_4token_wgshare<true, false, true, 4>(
                ctx, slots, token_ids, ranks, quant_map, h, down_acc, total_quads, top_k,
                in_features, out_features, blocksize, dep_event);
            return launch_moe_expert_major_prefill_down_4token_wgshare<true, false, false, 4>(
                ctx, slots, token_ids, ranks, quant_map, h, down_acc, total_quads, top_k,
                in_features, out_features, blocksize, dep_event);
        }
        return launch_moe_expert_major_prefill_down_4token_wgshare<false, false, false, 4>(
            ctx, slots, token_ids, ranks, quant_map, h, down_acc, total_quads, top_k,
            in_features, out_features, blocksize, dep_event);
    }
    if (share_quads == 8) {
        if (use_nested) {
            if (nested_fixed256) return launch_moe_expert_major_prefill_down_4token_wgshare<true, false, true, 8>(
                ctx, slots, token_ids, ranks, quant_map, h, down_acc, total_quads, top_k,
                in_features, out_features, blocksize, dep_event);
            return launch_moe_expert_major_prefill_down_4token_wgshare<true, false, false, 8>(
                ctx, slots, token_ids, ranks, quant_map, h, down_acc, total_quads, top_k,
                in_features, out_features, blocksize, dep_event);
        }
        return launch_moe_expert_major_prefill_down_4token_wgshare<false, false, false, 8>(
            ctx, slots, token_ids, ranks, quant_map, h, down_acc, total_quads, top_k,
            in_features, out_features, blocksize, dep_event);
    }
    if (use_nested) {
        if (nested_fixed256) return launch_moe_expert_major_prefill_down_4token<true, false, true>(
            ctx, slots, token_ids, ranks, quant_map, h, down_acc, total_quads, top_k,
            in_features, out_features, blocksize, dep_event);
        return launch_moe_expert_major_prefill_down_4token<true, false, false>(
            ctx, slots, token_ids, ranks, quant_map, h, down_acc, total_quads, top_k,
            in_features, out_features, blocksize, dep_event);
    }
    return launch_moe_expert_major_prefill_down_4token<false>(
        ctx, slots, token_ids, ranks, quant_map, h, down_acc, total_quads, top_k,
        in_features, out_features, blocksize, dep_event);
}

sycl::event moe_expert_major_prefill_gate_up_8token(
    Context& ctx,
    const MoeExpertSlotDev* slots,
    const int* token_ids,
    const int* ranks,
    const float* quant_map,
    const bf16* x,
    bf16* h,
    int total_eights,
    int top_k,
    int in_features,
    int intermediate_size,
    int blocksize,
    const sycl::event* dep_event,
    bool use_nested,
    bool nested_fixed256) {
    if (total_eights <= 0) return {};
    if (use_nested) {
        if (nested_fixed256) return launch_moe_expert_major_prefill_gate_up_8token<true, true>(
            ctx, slots, token_ids, ranks, quant_map, x, h, total_eights, top_k,
            in_features, intermediate_size, blocksize, dep_event);
        return launch_moe_expert_major_prefill_gate_up_8token<true, false>(
            ctx, slots, token_ids, ranks, quant_map, x, h, total_eights, top_k,
            in_features, intermediate_size, blocksize, dep_event);
    }
    return launch_moe_expert_major_prefill_gate_up_8token<false>(
        ctx, slots, token_ids, ranks, quant_map, x, h, total_eights, top_k,
        in_features, intermediate_size, blocksize, dep_event);
}

sycl::event moe_expert_major_prefill_down_8token(
    Context& ctx,
    const MoeExpertSlotDev* slots,
    const int* token_ids,
    const int* ranks,
    const float* quant_map,
    const bf16* h,
    float* down_acc,
    int total_eights,
    int top_k,
    int in_features,
    int out_features,
    int blocksize,
    const sycl::event* dep_event,
    bool use_nested,
    bool nested_fixed256) {
    if (total_eights <= 0) return {};
    if (use_nested) {
        if (nested_fixed256) return launch_moe_expert_major_prefill_down_8token<true, false, true>(
            ctx, slots, token_ids, ranks, quant_map, h, down_acc, total_eights, top_k,
            in_features, out_features, blocksize, dep_event);
        return launch_moe_expert_major_prefill_down_8token<true, false, false>(
            ctx, slots, token_ids, ranks, quant_map, h, down_acc, total_eights, top_k,
            in_features, out_features, blocksize, dep_event);
    }
    return launch_moe_expert_major_prefill_down_8token<false>(
        ctx, slots, token_ids, ranks, quant_map, h, down_acc, total_eights, top_k,
        in_features, out_features, blocksize, dep_event);
}

namespace {
// Opt-in WG-share regrouping of the 4-token expert-major quad section
// (AILA_Q4E_4TOKEN_WGSHARE = 0/2/4/8). 0 keeps the plain 4-token path, so the
// default behaviour is unchanged. Read once per process.
int q4e_4token_wgshare_shares() {
    static const int shares = [] {
        const int raw = aila::env::read_int("AILA_Q4E_4TOKEN_WGSHARE", 0);
        return (raw == 2 || raw == 4 || raw == 8) ? raw : 0;
    }();
    return shares;
}
} // namespace

sycl::event moe_expert_major_prefill_gate_up(
    Context& ctx,
    const MoeExpertSlotDev* slots,
    const int* token_ids,
    const int* ranks,
    const float* quant_map,
    const bf16* x,
    bf16* h,
    int total_acts,
    int top_k,
    int in_features,
    int intermediate_size,
    int blocksize,
    const sycl::event* dep_event,
    bool use_nested,
    int num_pairs,
    int num_quads,
    int num_eights,
    bool nested_fixed256) {
    if (total_acts <= 0) return {};
    if (num_eights <= 0 && num_quads <= 0 && num_pairs <= 0) {
        if (q4e_prefill_act_slm_enabled() &&
            q4e_act_slm_shape_ok(in_features, intermediate_size, 1)) {
            if (use_nested) {
                if (nested_fixed256) return launch_moe_expert_major_prefill_gate_up<true, true, true>(
                    ctx, slots, token_ids, ranks, quant_map, x, h, total_acts, top_k,
                    in_features, intermediate_size, blocksize, dep_event);
                return launch_moe_expert_major_prefill_gate_up<true, false, true>(
                    ctx, slots, token_ids, ranks, quant_map, x, h, total_acts, top_k,
                    in_features, intermediate_size, blocksize, dep_event);
            }
            return launch_moe_expert_major_prefill_gate_up<false, false, true>(
                ctx, slots, token_ids, ranks, quant_map, x, h, total_acts, top_k,
                in_features, intermediate_size, blocksize, dep_event);
        }
        auto ev = use_nested ? (nested_fixed256 ? launch_moe_expert_major_prefill_gate_up<true, true>(
                ctx, slots, token_ids, ranks, quant_map, x, h, total_acts, top_k,
                in_features, intermediate_size, blocksize, dep_event)
            : launch_moe_expert_major_prefill_gate_up<true, false>(
                ctx, slots, token_ids, ranks, quant_map, x, h, total_acts, top_k,
                in_features, intermediate_size, blocksize, dep_event))
            : launch_moe_expert_major_prefill_gate_up<false, false>(
            ctx, slots, token_ids, ranks, quant_map, x, h, total_acts, top_k,
            in_features, intermediate_size, blocksize, dep_event);
        return ev;
    }

    const bool act_slm_quad = q4e_prefill_act_slm_enabled() &&
        q4e_act_slm_shape_ok(in_features, intermediate_size, 4);
    const bool act_slm_single = q4e_prefill_act_slm_enabled() &&
        q4e_act_slm_shape_ok(in_features, intermediate_size, 1);
    int remaining_acts = total_acts;
    int cur_offset = 0;
    sycl::event eight_ev{};
    sycl::event quad_ev{};
    sycl::event pair_ev{};
    sycl::event single_ev{};
    // A default-constructed sycl::event compares unequal to another default
    // event on this toolchain, so the returned fence must be selected by an
    // explicit "was submitted" flag, never by an event comparison.
    bool eight_submitted = false;
    bool quad_submitted = false;
    bool pair_submitted = false;
    bool single_submitted = false;

    // Eights lead the layout (see RunGroupedExperts) so the descending-width
    // chain lets every down section depend on its own gate/up section.
    if (num_eights > 0) {
        const int clamped_eights = std::min(num_eights, remaining_acts / 8);
        if (clamped_eights > 0) {
            if (use_nested) {
                if (nested_fixed256) eight_ev = launch_moe_expert_major_prefill_gate_up_8token<true, true>(
                    ctx, slots + cur_offset, token_ids + cur_offset, ranks + cur_offset,
                    quant_map, x, h, clamped_eights, top_k,
                    in_features, intermediate_size, blocksize, dep_event);
                else eight_ev = launch_moe_expert_major_prefill_gate_up_8token<true, false>(
                    ctx, slots + cur_offset, token_ids + cur_offset, ranks + cur_offset,
                    quant_map, x, h, clamped_eights, top_k,
                    in_features, intermediate_size, blocksize, dep_event);
            } else {
                eight_ev = launch_moe_expert_major_prefill_gate_up_8token<false>(
                    ctx, slots + cur_offset, token_ids + cur_offset, ranks + cur_offset,
                    quant_map, x, h, clamped_eights, top_k,
                    in_features, intermediate_size, blocksize, dep_event);
            }
            eight_submitted = true;
            const int eight_acts = 8 * clamped_eights;
            cur_offset += eight_acts;
            remaining_acts -= eight_acts;
        }
    }

    if (num_quads > 0) {
        const int clamped_quads = std::min(num_quads, remaining_acts / 4);
        if (clamped_quads > 0) {
            const int wgshare = q4e_4token_wgshare_shares();
            if (wgshare) {
                quad_ev = moe_expert_major_prefill_gate_up_4token_wgshare(
                    ctx, slots + cur_offset, token_ids + cur_offset, ranks + cur_offset,
                    quant_map, x, h, clamped_quads, top_k,
                    in_features, intermediate_size, blocksize, dep_event,
                    use_nested, wgshare, nested_fixed256);
            } else if (act_slm_quad) {
                if (use_nested) {
                    if (nested_fixed256) quad_ev = launch_moe_expert_major_prefill_gate_up_4token<true, true, true>(
                        ctx, slots + cur_offset, token_ids + cur_offset, ranks + cur_offset,
                        quant_map, x, h, clamped_quads, top_k,
                        in_features, intermediate_size, blocksize, dep_event);
                    else quad_ev = launch_moe_expert_major_prefill_gate_up_4token<true, false, true>(
                        ctx, slots + cur_offset, token_ids + cur_offset, ranks + cur_offset,
                        quant_map, x, h, clamped_quads, top_k,
                        in_features, intermediate_size, blocksize, dep_event);
                } else {
                    quad_ev = launch_moe_expert_major_prefill_gate_up_4token<false, false, true>(
                        ctx, slots + cur_offset, token_ids + cur_offset, ranks + cur_offset,
                        quant_map, x, h, clamped_quads, top_k,
                        in_features, intermediate_size, blocksize, dep_event);
                }
            } else if (use_nested) {
                if (nested_fixed256) quad_ev = launch_moe_expert_major_prefill_gate_up_4token<true, true>(
                    ctx, slots + cur_offset, token_ids + cur_offset, ranks + cur_offset,
                    quant_map, x, h, clamped_quads, top_k,
                    in_features, intermediate_size, blocksize, dep_event);
                else quad_ev = launch_moe_expert_major_prefill_gate_up_4token<true, false>(
                    ctx, slots + cur_offset, token_ids + cur_offset, ranks + cur_offset,
                    quant_map, x, h, clamped_quads, top_k,
                    in_features, intermediate_size, blocksize, dep_event);
            } else {
                quad_ev = launch_moe_expert_major_prefill_gate_up_4token<false>(
                    ctx, slots + cur_offset, token_ids + cur_offset, ranks + cur_offset,
                    quant_map, x, h, clamped_quads, top_k,
                    in_features, intermediate_size, blocksize, dep_event);
            }
            quad_submitted = true;
            const int quad_acts = 4 * clamped_quads;
            cur_offset += quad_acts;
            remaining_acts -= quad_acts;
        }
    }

    if (num_pairs > 0 && remaining_acts >= 2) {
        const int clamped_pairs = std::min(num_pairs, remaining_acts / 2);
        if (clamped_pairs > 0) {
            if (use_nested) {
                if (nested_fixed256) pair_ev = launch_moe_expert_major_prefill_gate_up_2token<true, true>(
                    ctx, slots + cur_offset, token_ids + cur_offset, ranks + cur_offset,
                    quant_map, x, h, clamped_pairs, top_k,
                    in_features, intermediate_size, blocksize, dep_event);
                else pair_ev = launch_moe_expert_major_prefill_gate_up_2token<true, false>(
                    ctx, slots + cur_offset, token_ids + cur_offset, ranks + cur_offset,
                    quant_map, x, h, clamped_pairs, top_k,
                    in_features, intermediate_size, blocksize, dep_event);
            } else {
                pair_ev = launch_moe_expert_major_prefill_gate_up_2token<false>(
                    ctx, slots + cur_offset, token_ids + cur_offset, ranks + cur_offset,
                    quant_map, x, h, clamped_pairs, top_k,
                    in_features, intermediate_size, blocksize, dep_event);
            }
            pair_submitted = true;
            const int pair_acts = 2 * clamped_pairs;
            cur_offset += pair_acts;
            remaining_acts -= pair_acts;
        }
    }

    if (remaining_acts > 0) {
        if (act_slm_single) {
            if (use_nested) {
                if (nested_fixed256) single_ev = launch_moe_expert_major_prefill_gate_up<true, true, true>(
                    ctx, slots + cur_offset, token_ids + cur_offset, ranks + cur_offset,
                    quant_map, x, h, remaining_acts, top_k,
                    in_features, intermediate_size, blocksize, dep_event);
                else single_ev = launch_moe_expert_major_prefill_gate_up<true, false, true>(
                    ctx, slots + cur_offset, token_ids + cur_offset, ranks + cur_offset,
                    quant_map, x, h, remaining_acts, top_k,
                    in_features, intermediate_size, blocksize, dep_event);
            } else {
                single_ev = launch_moe_expert_major_prefill_gate_up<false, false, true>(
                    ctx, slots + cur_offset, token_ids + cur_offset, ranks + cur_offset,
                    quant_map, x, h, remaining_acts, top_k,
                    in_features, intermediate_size, blocksize, dep_event);
            }
        } else if (use_nested) {
            if (nested_fixed256) single_ev = launch_moe_expert_major_prefill_gate_up<true, true>(
                ctx, slots + cur_offset, token_ids + cur_offset, ranks + cur_offset,
                quant_map, x, h, remaining_acts, top_k,
                in_features, intermediate_size, blocksize, dep_event);
            else single_ev = launch_moe_expert_major_prefill_gate_up<true, false>(
                ctx, slots + cur_offset, token_ids + cur_offset, ranks + cur_offset,
                quant_map, x, h, remaining_acts, top_k,
                in_features, intermediate_size, blocksize, dep_event);
        } else {
            single_ev = launch_moe_expert_major_prefill_gate_up<false>(
                ctx, slots + cur_offset, token_ids + cur_offset, ranks + cur_offset,
                quant_map, x, h, remaining_acts, top_k,
                in_features, intermediate_size, blocksize, dep_event);
        }
        single_submitted = true;
    }

    if (single_submitted) return single_ev;
    if (pair_submitted) return pair_ev;
    if (quad_submitted) return quad_ev;
    if (eight_submitted) return eight_ev;
    return {};
}

template <bool Compact>
static sycl::event dispatch_moe_expert_major_prefill_down(
    Context& ctx,
    const MoeExpertSlotDev* slots,
    const int* token_ids,
    const int* ranks,
    const float* quant_map,
    const bf16* h,
    float* down_acc,
    int total_acts,
    int top_k,
    int in_features,
    int out_features,
    int blocksize,
    const sycl::event* dep_event,
    bool use_nested,
    int num_pairs,
    int num_quads,
    int num_eights,
    bool nested_fixed256) {
    if (total_acts <= 0) return {};
    if (num_eights <= 0 && num_quads <= 0 && num_pairs <= 0) {
        if (q4e_prefill_act_slm_enabled() &&
            q4e_act_slm_shape_ok(in_features, out_features, 1)) {
            if (use_nested) {
                if (nested_fixed256) return launch_moe_expert_major_prefill_down<true, Compact, true, true>(
                    ctx, slots, token_ids, ranks, quant_map, h, down_acc, total_acts, top_k,
                    in_features, out_features, blocksize, dep_event);
                return launch_moe_expert_major_prefill_down<true, Compact, false, true>(
                    ctx, slots, token_ids, ranks, quant_map, h, down_acc, total_acts, top_k,
                    in_features, out_features, blocksize, dep_event);
            }
            return launch_moe_expert_major_prefill_down<false, Compact, false, true>(
                ctx, slots, token_ids, ranks, quant_map, h, down_acc, total_acts, top_k,
                in_features, out_features, blocksize, dep_event);
        }
        if (use_nested) {
            if (nested_fixed256) return launch_moe_expert_major_prefill_down<true, Compact, true>(
                ctx, slots, token_ids, ranks, quant_map, h, down_acc, total_acts, top_k,
                in_features, out_features, blocksize, dep_event);
            return launch_moe_expert_major_prefill_down<true, Compact, false>(
                ctx, slots, token_ids, ranks, quant_map, h, down_acc, total_acts, top_k,
                in_features, out_features, blocksize, dep_event);
        }
        return launch_moe_expert_major_prefill_down<false, Compact>(
            ctx, slots, token_ids, ranks, quant_map, h, down_acc, total_acts, top_k,
            in_features, out_features, blocksize, dep_event);
    }

    const bool act_slm_quad = q4e_prefill_act_slm_enabled() &&
        q4e_act_slm_shape_ok(in_features, out_features, 4);
    const bool act_slm_single = q4e_prefill_act_slm_enabled() &&
        q4e_act_slm_shape_ok(in_features, out_features, 1);
    int remaining_acts = total_acts;
    int cur_offset = 0;
    sycl::event eight_ev{};
    sycl::event quad_ev{};
    sycl::event pair_ev{};
    sycl::event single_ev{};
    // A default-constructed sycl::event compares unequal to another default
    // event on this toolchain, so the returned fence must be selected by an
    // explicit "was submitted" flag, never by an event comparison.
    bool eight_submitted = false;
    bool quad_submitted = false;
    bool pair_submitted = false;
    bool single_submitted = false;

    // Eights lead the layout (see RunGroupedExperts); publishing them first
    // keeps every down section behind its matching gate/up section.
    if (num_eights > 0) {
        const int clamped_eights = std::min(num_eights, remaining_acts / 8);
        if (clamped_eights > 0) {
            if (use_nested) {
                if (nested_fixed256) eight_ev = launch_moe_expert_major_prefill_down_8token<true, Compact, true>(
                    ctx, slots + cur_offset, token_ids + cur_offset, ranks + cur_offset,
                    quant_map, h, down_acc + (Compact ? size_t(cur_offset)*out_features : 0), clamped_eights, top_k,
                    in_features, out_features, blocksize, dep_event);
                else eight_ev = launch_moe_expert_major_prefill_down_8token<true, Compact, false>(
                    ctx, slots + cur_offset, token_ids + cur_offset, ranks + cur_offset,
                    quant_map, h, down_acc + (Compact ? size_t(cur_offset)*out_features : 0), clamped_eights, top_k,
                    in_features, out_features, blocksize, dep_event);
            } else {
                eight_ev = launch_moe_expert_major_prefill_down_8token<false, Compact>(
                    ctx, slots + cur_offset, token_ids + cur_offset, ranks + cur_offset,
                    quant_map, h, down_acc + (Compact ? size_t(cur_offset)*out_features : 0), clamped_eights, top_k,
                    in_features, out_features, blocksize, dep_event);
            }
            eight_submitted = true;
            const int eight_acts = 8 * clamped_eights;
            cur_offset += eight_acts;
            remaining_acts -= eight_acts;
        }
    }

    if (num_quads > 0) {
        const int clamped_quads = std::min(num_quads, remaining_acts / 4);
        if (clamped_quads > 0) {
            const int wgshare = q4e_4token_wgshare_shares();
            if (wgshare) {
                quad_ev = moe_expert_major_prefill_down_4token_wgshare(
                    ctx, slots + cur_offset, token_ids + cur_offset, ranks + cur_offset,
                    quant_map, h, down_acc + (Compact ? size_t(cur_offset)*out_features : 0), clamped_quads, top_k,
                    in_features, out_features, blocksize, dep_event,
                    use_nested, wgshare, nested_fixed256);
            } else if (act_slm_quad) {
                if (use_nested) {
                    if (nested_fixed256) quad_ev = launch_moe_expert_major_prefill_down_4token<true, Compact, true, true>(
                        ctx, slots + cur_offset, token_ids + cur_offset, ranks + cur_offset,
                        quant_map, h, down_acc + (Compact ? size_t(cur_offset)*out_features : 0), clamped_quads, top_k,
                        in_features, out_features, blocksize, dep_event);
                    else quad_ev = launch_moe_expert_major_prefill_down_4token<true, Compact, false, true>(
                        ctx, slots + cur_offset, token_ids + cur_offset, ranks + cur_offset,
                        quant_map, h, down_acc + (Compact ? size_t(cur_offset)*out_features : 0), clamped_quads, top_k,
                        in_features, out_features, blocksize, dep_event);
                } else {
                    quad_ev = launch_moe_expert_major_prefill_down_4token<false, Compact, false, true>(
                        ctx, slots + cur_offset, token_ids + cur_offset, ranks + cur_offset,
                        quant_map, h, down_acc + (Compact ? size_t(cur_offset)*out_features : 0), clamped_quads, top_k,
                        in_features, out_features, blocksize, dep_event);
                }
            } else if (use_nested) {
                if (nested_fixed256) quad_ev = launch_moe_expert_major_prefill_down_4token<true, Compact, true>(
                    ctx, slots + cur_offset, token_ids + cur_offset, ranks + cur_offset,
                    quant_map, h, down_acc + (Compact ? size_t(cur_offset)*out_features : 0), clamped_quads, top_k,
                    in_features, out_features, blocksize, dep_event);
                else quad_ev = launch_moe_expert_major_prefill_down_4token<true, Compact, false>(
                    ctx, slots + cur_offset, token_ids + cur_offset, ranks + cur_offset,
                    quant_map, h, down_acc + (Compact ? size_t(cur_offset)*out_features : 0), clamped_quads, top_k,
                    in_features, out_features, blocksize, dep_event);
            } else {
                quad_ev = launch_moe_expert_major_prefill_down_4token<false, Compact>(
                    ctx, slots + cur_offset, token_ids + cur_offset, ranks + cur_offset,
                    quant_map, h, down_acc + (Compact ? size_t(cur_offset)*out_features : 0), clamped_quads, top_k,
                    in_features, out_features, blocksize, dep_event);
            }
            quad_submitted = true;
            const int quad_acts = 4 * clamped_quads;
            cur_offset += quad_acts;
            remaining_acts -= quad_acts;
        }
    }

    if (num_pairs > 0 && remaining_acts >= 2) {
        const int clamped_pairs = std::min(num_pairs, remaining_acts / 2);
        if (clamped_pairs > 0) {
            if (use_nested) {
                if (nested_fixed256) pair_ev = launch_moe_expert_major_prefill_down_2token<true, Compact, true>(
                    ctx, slots + cur_offset, token_ids + cur_offset, ranks + cur_offset,
                    quant_map, h, down_acc + (Compact ? size_t(cur_offset)*out_features : 0), clamped_pairs, top_k,
                    in_features, out_features, blocksize, dep_event);
                else pair_ev = launch_moe_expert_major_prefill_down_2token<true, Compact, false>(
                    ctx, slots + cur_offset, token_ids + cur_offset, ranks + cur_offset,
                    quant_map, h, down_acc + (Compact ? size_t(cur_offset)*out_features : 0), clamped_pairs, top_k,
                    in_features, out_features, blocksize, dep_event);
            } else {
                pair_ev = launch_moe_expert_major_prefill_down_2token<false, Compact>(
                    ctx, slots + cur_offset, token_ids + cur_offset, ranks + cur_offset,
                    quant_map, h, down_acc + (Compact ? size_t(cur_offset)*out_features : 0), clamped_pairs, top_k,
                    in_features, out_features, blocksize, dep_event);
            }
            pair_submitted = true;
            const int pair_acts = 2 * clamped_pairs;
            cur_offset += pair_acts;
            remaining_acts -= pair_acts;
        }
    }

    if (remaining_acts > 0) {
        if (act_slm_single) {
            if (use_nested) {
                if (nested_fixed256) single_ev = launch_moe_expert_major_prefill_down<true, Compact, true, true>(
                    ctx, slots + cur_offset, token_ids + cur_offset, ranks + cur_offset,
                    quant_map, h, down_acc + (Compact ? size_t(cur_offset)*out_features : 0), remaining_acts, top_k,
                    in_features, out_features, blocksize, dep_event);
                else single_ev = launch_moe_expert_major_prefill_down<true, Compact, false, true>(
                    ctx, slots + cur_offset, token_ids + cur_offset, ranks + cur_offset,
                    quant_map, h, down_acc + (Compact ? size_t(cur_offset)*out_features : 0), remaining_acts, top_k,
                    in_features, out_features, blocksize, dep_event);
            } else {
                single_ev = launch_moe_expert_major_prefill_down<false, Compact, false, true>(
                    ctx, slots + cur_offset, token_ids + cur_offset, ranks + cur_offset,
                    quant_map, h, down_acc + (Compact ? size_t(cur_offset)*out_features : 0), remaining_acts, top_k,
                    in_features, out_features, blocksize, dep_event);
            }
        } else if (use_nested) {
            if (nested_fixed256) single_ev = launch_moe_expert_major_prefill_down<true, Compact, true>(
                ctx, slots + cur_offset, token_ids + cur_offset, ranks + cur_offset,
                quant_map, h, down_acc + (Compact ? size_t(cur_offset)*out_features : 0), remaining_acts, top_k,
                in_features, out_features, blocksize, dep_event);
            else single_ev = launch_moe_expert_major_prefill_down<true, Compact, false>(
                ctx, slots + cur_offset, token_ids + cur_offset, ranks + cur_offset,
                quant_map, h, down_acc + (Compact ? size_t(cur_offset)*out_features : 0), remaining_acts, top_k,
                in_features, out_features, blocksize, dep_event);
        } else {
            single_ev = launch_moe_expert_major_prefill_down<false, Compact>(
                ctx, slots + cur_offset, token_ids + cur_offset, ranks + cur_offset,
                quant_map, h, down_acc + (Compact ? size_t(cur_offset)*out_features : 0), remaining_acts, top_k,
                in_features, out_features, blocksize, dep_event);
        }
        single_submitted = true;
    }

    if (single_submitted) return single_ev;
    if (pair_submitted) return pair_ev;
    if (quad_submitted) return quad_ev;
    if (eight_submitted) return eight_ev;
    return {};
}

sycl::event moe_expert_major_prefill_down(
    Context& ctx, const MoeExpertSlotDev* slots, const int* tokens, const int* ranks,
    const float* qmap, const bf16* h, float* down, int acts, int top_k,
    int in_features, int out_features, int blocksize, const sycl::event* dep,
    bool nested, int pairs, int quads, int eights, bool compact, bool nested_fixed256) {
    if (compact) return dispatch_moe_expert_major_prefill_down<true>(ctx,slots,tokens,ranks,
        qmap,h,down,acts,top_k,in_features,out_features,blocksize,dep,nested,pairs,quads,eights,nested_fixed256);
    return dispatch_moe_expert_major_prefill_down<false>(ctx,slots,tokens,ranks,
        qmap,h,down,acts,top_k,in_features,out_features,blocksize,dep,nested,pairs,quads,eights,nested_fixed256);
}

sycl::event moe_merge_compact_down(Context& ctx, const float* down, const int* tokens,
    const int* inverse, const float* weights, int64_t* sum, int* invalid, int first, int acts,
    int top_k, int H, const sycl::event* dep) {
    if(acts<=0)return {};
    if(first<0 || H<=0 || H%4 || top_k<1 || top_k>16)
        throw std::invalid_argument("Invalid compact MoE merge shape");
    // Each token is owned by its first activation in this tile. No float atomics
    // or races when several experts in the tile contribute to the same token.
    return ctx.queue().submit([&](sycl::handler& cgh) {
        if(dep && *dep!=sycl::event{})cgh.depends_on(*dep);
        cgh.parallel_for(sycl::nd_range<2>({size_t(acts),128},{1,128}),
            [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(16)]] {
                int a=int(item.get_group(0)), t=tokens[first+a], owner=first+acts;
                for(int k=0;k<top_k;++k){int p=inverse[t*top_k+k];if(p>=first && p<first+acts)owner=sycl::min(owner,p);}
                if(first+a!=owner)return;
                using V=sycl::vec<float,4>;
                using S=sycl::vec<int64_t,4>;
                for(int j=int(item.get_local_id(1))*4;j<H;j+=128*4){
                    S acc=*reinterpret_cast<S*>(sum+size_t(t)*H+j);
                    for(int k=0;k<top_k;++k){
                        int p=inverse[t*top_k+k];
                        if(p>=first && p<first+acts) {
                            const V v=weights[t*top_k+k] * *reinterpret_cast<const V*>(down+size_t(p-first)*H+j);
                            for(int lane=0;lane<4;++lane) {
                                // Q36: <=2^-37 absolute rounding per contribution.
                                // |term|<=2^20 and top_k<=16 keep |sum|<=2^60.
                                // Inspect bits: -ffast-math may remove isfinite checks.
                                const uint32_t magnitude=sycl::bit_cast<uint32_t>(float(v[lane]))&0x7fffffffU;
                                if(magnitude>0x49800000U) {
                                    sycl::atomic_ref<int,sycl::memory_order::relaxed,sycl::memory_scope::device,
                                        sycl::access::address_space::global_space>(*invalid).store(1);
                                } else acc[lane]+=int64_t(sycl::rint(v[lane]*68719476736.f));
                            }
                        }
                    }
                    *reinterpret_cast<S*>(sum+size_t(t)*H+j)=acc;
                }
            });
    });
}

} // namespace ops
