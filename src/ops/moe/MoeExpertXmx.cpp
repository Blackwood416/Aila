#include "MoeExpertXmx.hpp"
#include "core/AurexBridge.hpp"

#include <cstddef>
#include <cstdint>
#include <map>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#include "base/EnvUtils.hpp"
#include "base/Profiling.hpp"

namespace ops {
namespace {

constexpr int kMaxExpertsPerChunk = 16;
constexpr int kPlanBaseSlots = kMaxExpertsPerChunk + 1;
// Distinct (B, M) pairs held alive at once.  A layer needs 10-25 and a whole
// 14K prefill visits a few hundred across 48 layers, so the cap must be large
// enough that the eviction path - which drains the queue - never fires inside
// a run.  512 prims is tens of MB of JIT/handles, well inside the reserve.
constexpr size_t kMaxCachedShapes = 512;

// Verbatim copy of MoeGroupedXmx.cpp:13-22: nested NF4 scale decode.
template <bool Nested>
inline float expert_scale(const float* absmax, const MoeNestedScaleDev& nested, size_t i) {
    if constexpr (Nested) {
        const float product = sycl::fma(nested.nested_quant_map[nested.codes[i]],
            nested.nested_absmax[i / nested.blocksize], 0.f);
        return sycl::fma(product, 1.f, nested.offset);
    } else {
        return absmax[i];
    }
}

// The slot descriptor carries both the nested quantization and the flat absmax
// view; the device-side branch keeps every work-item arithmetic identical to
// expert_scale above.
inline float slot_scale(const MoeNestedScaleDev& nested, const float* absmax, size_t i) {
    return nested.codes != nullptr ? expert_scale<true>(absmax, nested, i)
                                   : expert_scale<false>(absmax, nested, i);
}

// Grouped/batched GEMM cache, keyed by (B, M). For BF16 mode (!w_f16), each
// entry owns the uniform prefix-sum offsets buffer [0, M, 2*M, ..., B*M] used
// by aurex::grouped_gemm_bf16.
struct XmxPrim {
    void* offsets_dev = nullptr;
    int num_experts = 0;
    int rows_per_band = 0;
    size_t scratchpad_bytes = 0;
};

struct XmxCache {
    std::map<uint64_t, XmxPrim> prims;
};

XmxCache& cache_of(MoeExpertXmxScratch& s) {
    return *static_cast<XmxCache*>(s.impl);
}

// NF4 -> bf16/fp16 dequant of a whole chunk: 1 work-item = 1 uint32 (8 codes)
// plus a vec8 store, wgu written [B][2I][H] and wdn [B][H][I] in the packed
// [N][K] linear order (no transpose; the GEMM takes the strided view).  w_t is
// bf16 by default and sycl::half under AILA_Q4E_PREFILL_EXPERT_XMX_W_F16; the
// f32 product takes one rounding into that storage type.
template <typename w_t>
sycl::event submit_dequant(Context& ctx, const MoeExpertXmxScratch& s,
                           const MoeExpertXmxChunk& chunk, int bank, int hidden,
                           int intermediate, int blocksize, const sycl::event* ready) {
    const MoeExpertSlotDev* slots = chunk.slots;
    w_t* wgu = static_cast<w_t*>(s.wgu_bf16[bank]);
    w_t* wdn = static_cast<w_t*>(s.wdn_bf16[bank]);
    const size_t gu_elems = size_t(2) * size_t(intermediate) * size_t(hidden);
    const size_t dn_elems = size_t(hidden) * size_t(intermediate);
    const size_t gu_words = gu_elems / 8;
    const size_t dn_words = dn_elems / 8;
    const size_t per_expert = gu_words + dn_words;
    const size_t block_size = size_t(blocksize);
    const int experts = chunk.num_experts;
    const bool w_kn = s.w_kn;
    const bool have_ready = ready != nullptr && *ready != sycl::event{};
    const sycl::event ready_event = have_ready ? *ready : sycl::event{};
    constexpr size_t kWg = 256;
    if (chunk.is_mlx4 && !w_kn && block_size == 64 && (gu_words % 4 == 0) && (dn_words % 4 == 0)) {
        const size_t gu_qwords = gu_words / 4;
        const size_t per_expert_q = per_expert / 4;
        const size_t per_expert_q_padded = ((per_expert_q + kWg - 1) / kWg) * kWg;
        return ctx.queue().submit([&](sycl::handler& cgh) {
            if (have_ready) cgh.depends_on(ready_event);
            cgh.parallel_for(
                sycl::nd_range<2>(sycl::range<2>(size_t(experts), per_expert_q_padded),
                                  sycl::range<2>(1, kWg)),
                [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(16)]] {
                    const int expert = static_cast<int>(item.get_global_id(0));
                    size_t qword = item.get_global_id(1);
                    if (qword >= per_expert_q) return;
                    const bool gate_up = qword < gu_qwords;
                    if (!gate_up) qword -= gu_qwords;
                    const size_t word_base = qword * 4;
                    const MoeExpertSlotDev& slot = slots[expert];
                    const uint8_t* packed = (gate_up ? slot.gate_up_packed : slot.down_packed) + word_base * 4;
                    const bf16* scales = gate_up ? slot.mlx4_gu_scales() : slot.mlx4_dn_scales();
                    const bf16* biases = gate_up ? slot.mlx4_gu_biases() : slot.mlx4_dn_biases();
                    const size_t grp = qword >> 1; // 32 elems/qword, 64 elems/group
                    const float sc = static_cast<float>(scales[grp]);
                    const float bi = static_cast<float>(biases[grp]);
                    const sycl::vec<uint32_t, 4> codes4 =
                        *reinterpret_cast<const sycl::vec<uint32_t, 4>*>(packed);
                    w_t* out = (gate_up ? wgu + size_t(expert) * gu_elems
                                        : wdn + size_t(expert) * dn_elems) + word_base * 8;
#pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        const uint32_t codes = codes4[w];
                        sycl::vec<w_t, 8> decoded;
#pragma unroll
                        for (int b = 0; b < 4; ++b) {
                            const uint32_t byte = (codes >> (8 * b)) & 0xFFu;
                            // MLX 4-bit is LSB-first: low nibble = even index, high nibble = odd index.
                            decoded[2 * b] = w_t(static_cast<float>(byte & 15u) * sc + bi);
                            decoded[2 * b + 1] = w_t(static_cast<float>(byte >> 4) * sc + bi);
                        }
                        *reinterpret_cast<sycl::vec<w_t, 8>*>(out + size_t(w) * 8) = decoded;
                    }
                });
        });
    }
    if (chunk.is_awq_g128 && !w_kn && block_size == 64 && (gu_words % 4 == 0) && (dn_words % 4 == 0)) {
        const size_t gu_qwords = gu_words / 4;
        const size_t per_expert_q = per_expert / 4;
        const size_t per_expert_q_padded = ((per_expert_q + kWg - 1) / kWg) * kWg;
        return ctx.queue().submit([&](sycl::handler& cgh) {
            if (have_ready) cgh.depends_on(ready_event);
            cgh.parallel_for(
                sycl::nd_range<2>(sycl::range<2>(size_t(experts), per_expert_q_padded),
                                  sycl::range<2>(1, kWg)),
                [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(16)]] {
                    const int expert = static_cast<int>(item.get_global_id(0));
                    size_t qword = item.get_global_id(1);
                    if (qword >= per_expert_q) return;
                    const bool gate_up = qword < gu_qwords;
                    if (!gate_up) qword -= gu_qwords;
                    const size_t word_base = qword * 4;
                    const MoeExpertSlotDev& slot = slots[expert];
                    const uint8_t* packed = (gate_up ? slot.gate_up_packed : slot.down_packed) + word_base * 4;
                    const bf16* scales = gate_up ? slot.awq_gu_scales() : slot.awq_dn_scales();
                    const size_t grp = qword >> 2; // 32 elems/qword, 128 elems/group
                    const float sc = static_cast<float>(scales[grp]);
                    const float bi = (-8.0f * sc);
                    const sycl::vec<uint32_t, 4> codes4 =
                        *reinterpret_cast<const sycl::vec<uint32_t, 4>*>(packed);
                    w_t* out = (gate_up ? wgu + size_t(expert) * gu_elems
                                        : wdn + size_t(expert) * dn_elems) + word_base * 8;
#pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        const uint32_t codes = codes4[w];
                        sycl::vec<w_t, 8> decoded;
#pragma unroll
                        for (int b = 0; b < 4; ++b) {
                            const uint32_t byte = (codes >> (8 * b)) & 0xFFu;
                            decoded[2 * b] = w_t(static_cast<float>(byte & 15u) * sc + bi);
                            decoded[2 * b + 1] = w_t(static_cast<float>(byte >> 4) * sc + bi);
                        }
                        *reinterpret_cast<sycl::vec<w_t, 8>*>(out + size_t(w) * 8) = decoded;
                    }
                });
        });
    }
    if (!w_kn && block_size == 64 && (gu_words % 4 == 0) && (dn_words % 4 == 0)) {
        const size_t gu_qwords = gu_words / 4;
        const size_t per_expert_q = per_expert / 4;
        const size_t per_expert_q_padded = ((per_expert_q + kWg - 1) / kWg) * kWg;
        return ctx.queue().submit([&](sycl::handler& cgh) {
            if (have_ready) cgh.depends_on(ready_event);
            sycl::local_accessor<float, 1> qm_slm(sycl::range<1>(16), cgh);
            cgh.parallel_for(
                sycl::nd_range<2>(sycl::range<2>(size_t(experts), per_expert_q_padded),
                                  sycl::range<2>(1, kWg)),
                [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(16)]] {
                    constexpr float qm[16] = {
                        -1.f, -.6961928009986877f, -.5250730514526367f, -.39491748809814453f,
                        -.28444138169288635f, -.18477343022823334f, -.09105003625154495f, 0.f,
                        .07958029955625534f, .16093020141124725f, .24611230194568634f, .33791524171829224f,
                        .44070982933044434f, .5626170039176941f, .7229568362236023f, 1.f};
                    const size_t lid = item.get_local_id(1);
                    if (lid < 16) qm_slm[lid] = qm[lid];
                    item.barrier(sycl::access::fence_space::local_space);

                    const int expert = static_cast<int>(item.get_global_id(0));
                    size_t qword = item.get_global_id(1);
                    if (qword >= per_expert_q) return;
                    const bool gate_up = qword < gu_qwords;
                    if (!gate_up) qword -= gu_qwords;
                    const size_t word_base = qword * 4;
                    const MoeExpertSlotDev& slot = slots[expert];
                    const MoeNestedScaleDev& nested = gate_up ? slot.gate_up_nested : slot.down_nested;
                    const float* absmax = gate_up ? slot.gate_up_absmax : slot.down_absmax;
                    const uint8_t* packed = (gate_up ? slot.gate_up_packed : slot.down_packed) + word_base * 4;
                    const sycl::vec<uint32_t, 4> codes4 =
                        *reinterpret_cast<const sycl::vec<uint32_t, 4>*>(packed);
                    const float scale = slot_scale(nested, absmax, qword >> 1);
                    w_t* out = (gate_up ? wgu + size_t(expert) * gu_elems
                                        : wdn + size_t(expert) * dn_elems) + word_base * 8;
#pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        const uint32_t codes = codes4[w];
                        sycl::vec<w_t, 8> decoded;
#pragma unroll
                        for (int b = 0; b < 4; ++b) {
                            const uint32_t byte = (codes >> (8 * b)) & 0xFFu;
                            decoded[2 * b] = w_t(qm_slm[byte >> 4] * scale);
                            decoded[2 * b + 1] = w_t(qm_slm[byte & 15u] * scale);
                        }
                        *reinterpret_cast<sycl::vec<w_t, 8>*>(out + size_t(w) * 8) = decoded;
                    }
                });
        });
    }
    const size_t per_expert_padded = ((per_expert + kWg - 1) / kWg) * kWg;
    return ctx.queue().submit([&](sycl::handler& cgh) {
        if (have_ready) cgh.depends_on(ready_event);
        sycl::local_accessor<float, 1> qm_slm(sycl::range<1>(16), cgh);
        cgh.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(size_t(experts), per_expert_padded),
                              sycl::range<2>(1, kWg)),
            [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(16)]] {
                constexpr float qm[16] = {
                    -1.f, -.6961928009986877f, -.5250730514526367f, -.39491748809814453f,
                    -.28444138169288635f, -.18477343022823334f, -.09105003625154495f, 0.f,
                    .07958029955625534f, .16093020141124725f, .24611230194568634f, .33791524171829224f,
                    .4407079219818115f, .5626170039176941f, .7229568362236023f, 1.f};
                const size_t lid = item.get_local_id(1);
                if (lid < 16) qm_slm[lid] = qm[lid];
                item.barrier(sycl::access::fence_space::local_space);

                const int expert = static_cast<int>(item.get_global_id(0));
                size_t word = item.get_global_id(1);
                if (word >= per_expert) return;
                const bool gate_up = word < gu_words;
                if (!gate_up) word -= gu_words;
                const MoeExpertSlotDev& slot = slots[expert];
                const MoeNestedScaleDev& nested = gate_up ? slot.gate_up_nested : slot.down_nested;
                const float* absmax = gate_up ? slot.gate_up_absmax : slot.down_absmax;
                const uint8_t* packed = (gate_up ? slot.gate_up_packed : slot.down_packed) + word * 4;
                const uint32_t codes = *reinterpret_cast<const uint32_t*>(packed);
                const size_t block_idx = (block_size == 64) ? (word >> 3) : ((word * 8) / block_size);
                const float scale = slot_scale(nested, absmax, block_idx);
                sycl::vec<w_t, 8> decoded;
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const uint32_t byte = (codes >> (8 * b)) & 0xFFu;
                    decoded[2 * b] = w_t(qm_slm[byte >> 4] * scale);
                    decoded[2 * b + 1] = w_t(qm_slm[byte & 15u] * scale);
                }
                w_t* out = gate_up ? wgu + size_t(expert) * gu_elems
                                   : wdn + size_t(expert) * dn_elems;
                if (w_kn) {
                    const int n_dim = gate_up ? 2 * intermediate : hidden;
                    const int k8_per_row = gate_up ? (hidden / 8) : (intermediate / 8);
                    const int n = static_cast<int>(word / size_t(k8_per_row));
                    const int k8 = static_cast<int>(word - size_t(n) * size_t(k8_per_row));
                    w_t* base = out + size_t(k8) * 8 * size_t(n_dim) + size_t(n);
#pragma unroll
                    for (int j = 0; j < 8; ++j) base[size_t(j) * size_t(n_dim)] = decoded[j];
                } else {
                    *reinterpret_cast<sycl::vec<w_t, 8>*>(out + word * 8) = decoded;
                }
            });
    });
}

// a1[b][m][h] = x[token(member b, row m)][h]; padded rows are zero filled.
// x_t is bf16 by default (verbatim vec8 row copy) and sycl::half under
// AILA_Q4E_PREFILL_EXPERT_XMX_W_F16, where the bf16 x row converts element-wise
// (8 lanes per vec8, the bf16 mantissa is exactly representable in fp16).
template <typename x_t>
sycl::event submit_gather(Context& ctx, const MoeExpertXmxScratch& s,
                          const MoeExpertXmxChunk& chunk, const bf16* x, int hidden,
                          const sycl::event& dep) {
    const int* bases = chunk.member_row_base;
    const int* tokens = chunk.member_token_ids;
    const int experts = chunk.num_experts;
    const int rows_per_band = chunk.rows_per_band;
    x_t* a1 = static_cast<x_t*>(s.a1);
    const size_t vecs_per_row = size_t(hidden) / 8;
    if (vecs_per_row % 32 == 0) {
        return ctx.queue().submit([&](sycl::handler& cgh) {
            if (dep != sycl::event{}) cgh.depends_on(dep);
            cgh.parallel_for(
                sycl::nd_range<3>(sycl::range<3>(size_t(experts), size_t(rows_per_band), vecs_per_row),
                                  sycl::range<3>(1, 1, 32)),
                [=](sycl::nd_item<3> item) [[sycl::reqd_sub_group_size(16)]] {
                    const int expert = static_cast<int>(item.get_global_id(0));
                    const int m = static_cast<int>(item.get_global_id(1));
                    const size_t k8 = item.get_global_id(2);
                    const size_t row = size_t(expert) * size_t(rows_per_band) + size_t(m);
                    const int begin = bases[expert];
                    using v8 = sycl::vec<x_t, 8>;
                    v8 value = v8(x_t(0.f));
                    if (m < bases[expert + 1] - begin) {
                        const int token = tokens[begin + m];
                        const sycl::vec<bf16, 8> xrow =
                            *reinterpret_cast<const sycl::vec<bf16, 8>*>(
                                x + size_t(token) * size_t(hidden) + k8 * 8);
                        if constexpr (std::is_same_v<x_t, bf16>) {
                            value = xrow;
                        } else {
#pragma unroll
                            for (int k = 0; k < 8; ++k) {
                                value[k] = x_t(static_cast<float>(xrow[k]));
                            }
                        }
                    }
                    *reinterpret_cast<v8*>(a1 + row * size_t(hidden) + k8 * 8) = value;
                });
        });
    }
    return ctx.queue().submit([&](sycl::handler& cgh) {
        cgh.depends_on(dep);
        cgh.parallel_for(
            sycl::range<1>(size_t(experts) * size_t(rows_per_band) * vecs_per_row),
            [=](sycl::id<1> idx) {
                const size_t row = idx[0] / vecs_per_row;
                const size_t k8 = idx[0] - row * vecs_per_row;
                const int expert = static_cast<int>(row / size_t(rows_per_band));
                const int m = static_cast<int>(row - size_t(expert) * size_t(rows_per_band));
                const int begin = bases[expert];
                using v8 = sycl::vec<x_t, 8>;
                v8 value = v8(x_t(0.f));
                if (m < bases[expert + 1] - begin) {
                    const int token = tokens[begin + m];
                    const sycl::vec<bf16, 8> xrow =
                        *reinterpret_cast<const sycl::vec<bf16, 8>*>(
                            x + size_t(token) * size_t(hidden) + k8 * 8);
                    if constexpr (std::is_same_v<x_t, bf16>) {
                        value = xrow;
                    } else {
#pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            value[k] = x_t(static_cast<float>(xrow[k]));
                        }
                    }
                }
                *reinterpret_cast<v8*>(a1 + row * size_t(hidden) + k8 * 8) = value;
            });
    });
}

// f32 counterpart of moe_silu_gate_up_mul_flat (MoeExpertOps.cpp:5303): same
// math, same launch shape and the same gate=[0, I) / up=[I, 2I) column split,
// but the gate_up tile is the f32 c1 buffer, so the SwiGLU input keeps the XMX
// accumulator's precision.  out_t is the down GEMM's A input type: bf16 by
// default and sycl::half under AILA_Q4E_PREFILL_EXPERT_XMX_W_F16.
template <typename out_t>
sycl::event submit_swiglu_f32(Context& ctx, const float* gate_up, out_t* out,
                              int total_rows, int intermediate) {
    constexpr aurex::DType dt = std::is_same_v<out_t, sycl::half>
        ? aurex::DType::F16 : aurex::DType::BF16;
    return aurex::fused_gate_up_swiglu_f32_to_16(
        ctx.aurex(), gate_up, out, dt, total_rows, intermediate);
}

// Compact zero-padding gather: a1[row][h] = x[tokens[row]][h] for row in [0, total_rows).
template <typename x_t>
sycl::event submit_gather_compact(Context& ctx, const MoeExpertXmxScratch& s,
                                  const MoeExpertXmxChunk& chunk, const bf16* x, int hidden,
                                  const sycl::event& dep) {
    const int* tokens = chunk.member_token_ids;
    const int total_rows = chunk.total_rows;
    x_t* a1 = static_cast<x_t*>(s.a1);
    const size_t vecs_per_row = size_t(hidden) / 8;
    if (vecs_per_row % 32 == 0) {
        return ctx.queue().submit([&](sycl::handler& cgh) {
            if (dep != sycl::event{}) cgh.depends_on(dep);
            cgh.parallel_for(
                sycl::nd_range<2>(sycl::range<2>(size_t(total_rows), vecs_per_row),
                                  sycl::range<2>(1, 32)),
                [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(16)]] {
                    const size_t row = item.get_global_id(0);
                    const size_t k8 = item.get_global_id(1);
                    const int token = tokens[row];
                    const sycl::vec<bf16, 8> xrow =
                        *reinterpret_cast<const sycl::vec<bf16, 8>*>(
                            x + size_t(token) * size_t(hidden) + k8 * 8);
                    using v8 = sycl::vec<x_t, 8>;
                    v8 value;
                    if constexpr (std::is_same_v<x_t, bf16>) {
                        value = xrow;
                    } else {
#pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            value[k] = x_t(static_cast<float>(xrow[k]));
                        }
                    }
                    *reinterpret_cast<v8*>(a1 + row * size_t(hidden) + k8 * 8) = value;
                });
        });
    }
    return ctx.queue().submit([&](sycl::handler& cgh) {
        if (dep != sycl::event{}) cgh.depends_on(dep);
        cgh.parallel_for(
            sycl::range<1>(size_t(total_rows) * vecs_per_row),
            [=](sycl::id<1> idx) {
                const size_t row = idx[0] / vecs_per_row;
                const size_t k8 = idx[0] - row * vecs_per_row;
                const int token = tokens[row];
                const sycl::vec<bf16, 8> xrow =
                    *reinterpret_cast<const sycl::vec<bf16, 8>*>(
                        x + size_t(token) * size_t(hidden) + k8 * 8);
                using v8 = sycl::vec<x_t, 8>;
                v8 value;
                if constexpr (std::is_same_v<x_t, bf16>) {
                    value = xrow;
                } else {
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        value[k] = x_t(static_cast<float>(xrow[k]));
                    }
                }
                *reinterpret_cast<v8*>(a1 + row * size_t(hidden) + k8 * 8) = value;
            });
    });
}

// Compact zero-padding scatter: c2[row][h] -> down_acc[(tokens[row]*top_k + ranks[row])][h].
sycl::event submit_scatter_compact(Context& ctx, const MoeExpertXmxScratch& s,
                                   const MoeExpertXmxChunk& chunk, float* down_acc, int hidden) {
    const int* tokens = chunk.member_token_ids;
    const int* ranks = chunk.member_ranks;
    const int total_rows = chunk.total_rows;
    const int top_k = chunk.top_k;
    const float* c2 = static_cast<const float*>(s.c2);
    const size_t vecs_per_row = size_t(hidden) / 4;
    if (vecs_per_row % 64 == 0) {
        return ctx.queue().submit([&](sycl::handler& cgh) {
            cgh.parallel_for(
                sycl::nd_range<2>(sycl::range<2>(size_t(total_rows), vecs_per_row),
                                  sycl::range<2>(1, 64)),
                [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(16)]] {
                    const size_t row = item.get_global_id(0);
                    const size_t k4 = item.get_global_id(1);
                    const size_t dst_row =
                        size_t(tokens[row]) * size_t(top_k) + size_t(ranks[row]);
                    using f4 = sycl::vec<float, 4>;
                    *reinterpret_cast<f4*>(down_acc + dst_row * size_t(hidden) + k4 * 4) =
                        *reinterpret_cast<const f4*>(c2 + row * size_t(hidden) + k4 * 4);
                });
        });
    }
    return ctx.queue().submit([&](sycl::handler& cgh) {
        cgh.parallel_for(
            sycl::range<1>(size_t(total_rows) * vecs_per_row),
            [=](sycl::id<1> idx) {
                const size_t row = idx[0] / vecs_per_row;
                const size_t k4 = idx[0] - row * vecs_per_row;
                const size_t dst_row =
                    size_t(tokens[row]) * size_t(top_k) + size_t(ranks[row]);
                using f4 = sycl::vec<float, 4>;
                *reinterpret_cast<f4*>(down_acc + dst_row * size_t(hidden) + k4 * 4) =
                    *reinterpret_cast<const f4*>(c2 + row * size_t(hidden) + k4 * 4);
            });
    });
}

// Row b * M + m -> down_acc[(token * top_k + rank) * hidden]; padding rows are
// skipped, every real row is written exactly once.
sycl::event submit_scatter(Context& ctx, const MoeExpertXmxScratch& s,
                           const MoeExpertXmxChunk& chunk, float* down_acc, int hidden) {
    const int* bases = chunk.member_row_base;
    const int* tokens = chunk.member_token_ids;
    const int* ranks = chunk.member_ranks;
    const int experts = chunk.num_experts;
    const int rows_per_band = chunk.rows_per_band;
    const int top_k = chunk.top_k;
    const float* c2 = static_cast<const float*>(s.c2);
    const size_t vecs_per_row = size_t(hidden) / 4;
    if (vecs_per_row % 64 == 0) {
        return ctx.queue().submit([&](sycl::handler& cgh) {
            cgh.parallel_for(
                sycl::nd_range<3>(sycl::range<3>(size_t(experts), size_t(rows_per_band), vecs_per_row),
                                  sycl::range<3>(1, 1, 64)),
                [=](sycl::nd_item<3> item) [[sycl::reqd_sub_group_size(16)]] {
                    const int expert = static_cast<int>(item.get_global_id(0));
                    const int m = static_cast<int>(item.get_global_id(1));
                    const size_t k4 = item.get_global_id(2);
                    const int begin = bases[expert];
                    if (m >= bases[expert + 1] - begin) return;
                    const size_t row = size_t(expert) * size_t(rows_per_band) + size_t(m);
                    const int act = begin + m;
                    const size_t dst_row =
                        size_t(tokens[act]) * size_t(top_k) + size_t(ranks[act]);
                    using f4 = sycl::vec<float, 4>;
                    *reinterpret_cast<f4*>(down_acc + dst_row * size_t(hidden) + k4 * 4) =
                        *reinterpret_cast<const f4*>(c2 + row * size_t(hidden) + k4 * 4);
                });
        });
    }
    return ctx.queue().submit([&](sycl::handler& cgh) {
        cgh.parallel_for(
            sycl::range<1>(size_t(experts) * size_t(rows_per_band) * vecs_per_row),
            [=](sycl::id<1> idx) {
                const size_t row = idx[0] / vecs_per_row;
                const size_t k4 = idx[0] - row * vecs_per_row;
                const int expert = static_cast<int>(row / size_t(rows_per_band));
                const int m = static_cast<int>(row - size_t(expert) * size_t(rows_per_band));
                const int begin = bases[expert];
                if (m >= bases[expert + 1] - begin) return;
                const int act = begin + m;
                const size_t dst_row =
                    size_t(tokens[act]) * size_t(top_k) + size_t(ranks[act]);
                using f4 = sycl::vec<float, 4>;
                *reinterpret_cast<f4*>(down_acc + dst_row * size_t(hidden) + k4 * 4) =
                    *reinterpret_cast<const f4*>(c2 + row * size_t(hidden) + k4 * 4);
            });
    });
}

template <typename xmx_t>
void submit_chunk_gemm(Context& ctx, const MoeExpertXmxScratch& s, const XmxPrim& prim,
                       int bank, int num_experts, int rows_per_band,
                       int k_dim, int n_dim, const void* a_ptr, const void* w_ptr,
                       void* c_ptr, bool c_f32) {
    const int64_t b = num_experts;
    const int64_t m = rows_per_band;
    const int64_t rows = b * m;
    (void)bank;
    if constexpr (std::is_same_v<xmx_t, sycl::half>) {
        const auto* a_base = static_cast<const sycl::half*>(a_ptr);
        const auto* w_base = static_cast<const sycl::half*>(w_ptr);
        auto* c_base = static_cast<float*>(c_ptr);
        const auto b_layout = s.w_kn ? aurex::BLayout::RowMajor : aurex::BLayout::ColMajorNT;
        const int64_t w_r = s.w_kn ? k_dim : n_dim;
        const int64_t w_c = s.w_kn ? n_dim : k_dim;
        (void)c_f32;
        for (int e = 0; e < num_experts; ++e) {
            const auto a_v = aurex::TensorView::make_2d(
                const_cast<sycl::half*>(a_base + size_t(e) * size_t(rows_per_band) * size_t(k_dim)),
                m, k_dim, aurex::DType::F16);
            const auto w_v = aurex::TensorView::make_2d(
                const_cast<sycl::half*>(w_base + size_t(e) * size_t(n_dim) * size_t(k_dim)),
                w_r, w_c, aurex::DType::F16, b_layout);
            const auto c_v = aurex::TensorView::make_2d(
                c_base + size_t(e) * size_t(rows_per_band) * size_t(n_dim),
                m, n_dim, aurex::DType::F32);
            aurex::gemm_f16(ctx.aurex(), a_v, w_v, c_v);
        }
    } else {
        const auto offsets_v = aurex::TensorView::make_1d(
            prim.offsets_dev, b + 1, aurex::DType::I32);
        const auto a_v = aurex::TensorView::make_2d(
            const_cast<void*>(a_ptr), rows, k_dim, aurex::DType::BF16);
        const auto w_v = aurex::TensorView::make_3d(
            const_cast<void*>(w_ptr), b,
            static_cast<int64_t>(s.w_kn ? k_dim : n_dim),
            static_cast<int64_t>(s.w_kn ? n_dim : k_dim),
            aurex::DType::BF16);
        const auto c_v = aurex::TensorView::make_2d(
            c_ptr, rows, n_dim, c_f32 ? aurex::DType::F32 : aurex::DType::BF16);
        aurex::grouped_gemm_bf16(ctx.aurex(), a_v, w_v, offsets_v, c_v, !s.w_kn);
    }
}

// The dtype-typed half of moe_expert_xmx_prefill_chunk: xmx_t is bf16 by
// default and sycl::half under AILA_Q4E_PREFILL_EXPERT_XMX_W_F16, which latches
// the f32 c1 alongside it.  The f16 mode therefore always takes the f32-input
// SwiGLU and both GEMMs are f16 x f16 -> f32.
template <typename xmx_t>
sycl::event run_prefill_chunk_typed(Context& ctx, MoeExpertXmxScratch& scratch,
                                    const MoeExpertXmxChunk& chunk, int bank, const bf16* x,
                                    float* down_acc, int hidden, int intermediate, int blocksize,
                                    const sycl::event* ready, const XmxPrim& prim,
                                    sycl::event* dequant_done) {
    const int B = chunk.num_experts;
    const int M = chunk.rows_per_band;
    const int rows = B * M;
    sycl::event last =
        submit_dequant<xmx_t>(ctx, scratch, chunk, bank, hidden, intermediate, blocksize, ready);
    if (dequant_done != nullptr) *dequant_done = last;
    (void)submit_gather<xmx_t>(ctx, scratch, chunk, x, hidden, last);

    if constexpr (std::is_same_v<xmx_t, bf16>) {
        if (!scratch.c1_f32) {
            const auto offsets_v = aurex::TensorView::make_1d(
                prim.offsets_dev, static_cast<int64_t>(B) + 1, aurex::DType::I32);
            const auto a_v = aurex::TensorView::make_2d(
                scratch.a1, static_cast<int64_t>(rows), static_cast<int64_t>(hidden),
                aurex::DType::BF16);
            const auto w_v = aurex::TensorView::make_3d(
                scratch.wgu_bf16[bank], static_cast<int64_t>(B),
                static_cast<int64_t>(scratch.w_kn ? hidden : 2 * intermediate),
                static_cast<int64_t>(scratch.w_kn ? 2 * intermediate : hidden),
                aurex::DType::BF16);
            const auto a2_v = aurex::TensorView::make_2d(
                scratch.a2, static_cast<int64_t>(rows), static_cast<int64_t>(intermediate),
                aurex::DType::BF16);
            aurex::grouped_swiglu_gemm_bf16(ctx.aurex(), a_v, w_v, offsets_v, a2_v, !scratch.w_kn);
        } else {
            submit_chunk_gemm<xmx_t>(ctx, scratch, prim, bank, B, M, hidden, 2 * intermediate,
                                     scratch.a1, scratch.wgu_bf16[bank], scratch.c1, true);
            (void)submit_swiglu_f32<xmx_t>(ctx, static_cast<const float*>(scratch.c1),
                                           static_cast<xmx_t*>(scratch.a2), rows, intermediate);
        }
    } else {
        submit_chunk_gemm<xmx_t>(ctx, scratch, prim, bank, B, M, hidden, 2 * intermediate,
                                 scratch.a1, scratch.wgu_bf16[bank], scratch.c1, true);
        (void)submit_swiglu_f32<xmx_t>(ctx, static_cast<const float*>(scratch.c1),
                                       static_cast<xmx_t*>(scratch.a2), rows, intermediate);
    }
    submit_chunk_gemm<xmx_t>(ctx, scratch, prim, bank, B, M, intermediate, hidden,
                             scratch.a2, scratch.wdn_bf16[bank], scratch.c2, true);
    return submit_scatter(ctx, scratch, chunk, down_acc, hidden);
}

XmxPrim& ensure_xmx_prim(Context& ctx, MoeExpertXmxScratch& s, int num_experts, int rows_per_band,
                         int /*hidden*/, int /*intermediate*/) {
    XmxCache& cache = cache_of(s);
    const uint64_t key = (uint64_t(static_cast<uint32_t>(num_experts)) << 32) |
                         uint64_t(static_cast<uint32_t>(rows_per_band));
    const auto found = cache.prims.find(key);
    if (found != cache.prims.end()) {
        if (!s.w_f16 && found->second.offsets_dev == nullptr) {
            // Unlikely if scratch flags are latched once, but guard cleanly.
        } else {
            return found->second;
        }
    }

    if (cache.prims.size() >= kMaxCachedShapes) {
        ctx.synchronize();
        auto evict_it = cache.prims.begin();
        if (evict_it->second.offsets_dev != nullptr) {
            ctx.free_device(evict_it->second.offsets_dev);
        }
        cache.prims.erase(evict_it);
    }

    XmxPrim prim;
    prim.num_experts = num_experts;
    prim.rows_per_band = rows_per_band;
    prim.scratchpad_bytes = 0;
    if (!s.w_f16) {
        std::vector<int32_t> host_offsets(static_cast<size_t>(num_experts) + 1);
        for (int e = 0; e <= num_experts; ++e) {
            host_offsets[static_cast<size_t>(e)] = e * rows_per_band;
        }
        void* dev_ptr = ctx.alloc_device(host_offsets.size() * sizeof(int32_t));
        try {
            ctx.memcpy_h2d(dev_ptr, host_offsets.data(), host_offsets.size() * sizeof(int32_t));
        } catch (...) {
            ctx.free_device(dev_ptr);
            throw;
        }
        prim.offsets_dev = dev_ptr;
    }
    if (found != cache.prims.end()) {
        found->second = prim;
        return found->second;
    }
    return cache.prims.emplace(key, prim).first->second;
}

void release_all(MoeExpertXmxScratch& s) {
    s.wgu_bf16[0] = nullptr;
    s.wgu_bf16[1] = nullptr;
    s.wdn_bf16[0] = nullptr;
    s.wdn_bf16[1] = nullptr;
    s.a1 = nullptr;
    s.c1 = nullptr;
    s.a2 = nullptr;
    s.c2 = nullptr;
    s.d_plan = nullptr;
    s.max_chunk_rows = 0;
    s.c1_f32 = false;
    s.w_f16 = false;
    s.hidden = 0;
    s.intermediate = 0;
}

}  // namespace

bool moe_expert_xmx_scratch_create(Context& ctx, MoeExpertXmxScratch& s, int max_chunk_rows,
                                   int hidden, int intermediate) {
    moe_expert_xmx_scratch_destroy(ctx, s);
    if (max_chunk_rows <= 0 || hidden <= 0 || intermediate <= 0) {
        throw std::invalid_argument(
            "moe_expert_xmx_scratch_create: rows and dimensions must be positive");
    }
    // AILA_Q4E_PREFILL_EXPERT_XMX_C1_F32 (int, default 0): non-zero keeps the
    // gate_up destination in f32.  AILA_Q4E_PREFILL_EXPERT_XMX_W_F16 (int,
    // default 0): non-zero stores the weight banks, a1 and a2 as fp16 (same 2
    // bytes/elem) and forces c1 to f32, so both GEMMs are f16 x f16 -> f32;
    // W_F16 wins when both flags are set.  Read per create and latched into the
    // scratch: the production backend creates the scratch once per model load,
    // so this is a once-per-process decision in practice, while tests and
    // scratch recreation can still select the mode per scratch.  The f32 c1
    // also selects the f32-input SwiGLU in moe_expert_xmx_prefill_chunk.
    const bool w_f16 = aila::env::read_int("AILA_Q4E_PREFILL_EXPERT_XMX_W_F16", 0) != 0;
    const bool c1_f32 =
        w_f16 || aila::env::read_int("AILA_Q4E_PREFILL_EXPERT_XMX_C1_F32", 0) != 0;
    const int rows = static_cast<int>((static_cast<int64_t>(max_chunk_rows) + 15) / 16 * 16);
    const size_t gu_bytes =
        size_t(kMaxExpertsPerChunk) * 2 * size_t(intermediate) * size_t(hidden) * sizeof(bf16);
    const size_t dn_bytes =
        size_t(kMaxExpertsPerChunk) * size_t(hidden) * size_t(intermediate) * sizeof(bf16);
    const size_t c1_bytes = c1_f32
        ? (size_t(rows) * 2 * size_t(intermediate) * sizeof(float))
        : 0u;
    // Locals are owned by the rollback lambda until the scratch commits.
    void* wgu0 = nullptr;
    void* wgu1 = nullptr;
    void* wdn0 = nullptr;
    void* wdn1 = nullptr;
    void* a1 = nullptr;
    void* c1 = nullptr;
    void* a2 = nullptr;
    void* c2 = nullptr;
    void* d_plan = nullptr;
    XmxCache* cache = nullptr;
    auto rollback = [&]() {
        if (cache != nullptr) delete cache;
        if (d_plan != nullptr) ctx.free_device(d_plan);
        if (c2 != nullptr) ctx.free_device(c2);
        if (a2 != nullptr) ctx.free_device(a2);
        if (c1 != nullptr) ctx.free_device(c1);
        if (a1 != nullptr) ctx.free_device(a1);
        if (wdn1 != nullptr) ctx.free_device(wdn1);
        if (wdn0 != nullptr) ctx.free_device(wdn0);
        if (wgu1 != nullptr) ctx.free_device(wgu1);
        if (wgu0 != nullptr) ctx.free_device(wgu0);
        release_all(s);
    };
    try {
        wgu0 = ctx.alloc_device(gu_bytes);
        wgu1 = ctx.alloc_device(gu_bytes);
        wdn0 = ctx.alloc_device(dn_bytes);
        wdn1 = ctx.alloc_device(dn_bytes);
        a1 = ctx.alloc_device(size_t(rows) * size_t(hidden) * sizeof(bf16));
        if (c1_bytes > 0) c1 = ctx.alloc_device(c1_bytes);
        a2 = ctx.alloc_device(size_t(rows) * size_t(intermediate) * sizeof(bf16));
        c2 = ctx.alloc_device(size_t(rows) * size_t(hidden) * sizeof(float));
        d_plan = ctx.alloc_device((size_t(kPlanBaseSlots) + 2 * size_t(rows)) * sizeof(int));
        ctx.queue().memset(wgu0, 0, gu_bytes);
        ctx.queue().memset(wgu1, 0, gu_bytes);
        ctx.queue().memset(wdn0, 0, dn_bytes);
        ctx.queue().memset(wdn1, 0, dn_bytes);
        ctx.queue().memset(a1, 0, size_t(rows) * size_t(hidden) * sizeof(bf16));
        if (c1 != nullptr) ctx.queue().memset(c1, 0, c1_bytes);
        ctx.queue().memset(a2, 0, size_t(rows) * size_t(intermediate) * sizeof(bf16));
        cache = new XmxCache();
    } catch (...) {
        rollback();
        return false;
    }
    s.wgu_bf16[0] = wgu0;
    s.wgu_bf16[1] = wgu1;
    s.wdn_bf16[0] = wdn0;
    s.wdn_bf16[1] = wdn1;
    s.a1 = a1;
    s.c1 = c1;
    s.a2 = a2;
    s.c2 = c2;
    s.d_plan = d_plan;
    s.impl = cache;
    s.max_chunk_rows = rows;
    s.c1_f32 = c1_f32;
    s.w_f16 = w_f16;
    s.w_kn = aila::env::read_int("AILA_Q4E_PREFILL_EXPERT_XMX_W_KN", 0) != 0;
    s.hidden = hidden;
    s.intermediate = intermediate;
    return true;
}

void moe_expert_xmx_scratch_destroy(Context& ctx, MoeExpertXmxScratch& s) {
    // oneDNN handles and USM blocks may still be referenced by queued work; the
    // project drains before freeing either (Context::~Context does the same and
    // also swallows a device fault here).
    try {
        ctx.synchronize();
    } catch (...) {
    }
    if (auto* cache = static_cast<XmxCache*>(s.impl)) {
        for (auto& kv : cache->prims) {
            if (kv.second.offsets_dev != nullptr) {
                ctx.free_device(kv.second.offsets_dev);
                kv.second.offsets_dev = nullptr;
            }
        }
        delete cache;
    }
    s.impl = nullptr;
    if (s.wgu_bf16[0] != nullptr) ctx.free_device(s.wgu_bf16[0]);
    if (s.wgu_bf16[1] != nullptr) ctx.free_device(s.wgu_bf16[1]);
    if (s.wdn_bf16[0] != nullptr) ctx.free_device(s.wdn_bf16[0]);
    if (s.wdn_bf16[1] != nullptr) ctx.free_device(s.wdn_bf16[1]);
    if (s.a1 != nullptr) ctx.free_device(s.a1);
    if (s.c1 != nullptr) ctx.free_device(s.c1);
    if (s.a2 != nullptr) ctx.free_device(s.a2);
    if (s.c2 != nullptr) ctx.free_device(s.c2);
    if (s.d_plan != nullptr) ctx.free_device(s.d_plan);
    release_all(s);
}

sycl::event moe_expert_xmx_prefill_chunk(Context& ctx, MoeExpertXmxScratch& scratch,
                                         const MoeExpertXmxChunk& chunk, int bank,
                                         const bf16* x, float* down_acc, int hidden,
                                         int intermediate, int blocksize,
                                         const sycl::event* ready,
                                         sycl::event* dequant_done) {
    if (scratch.impl == nullptr || scratch.wgu_bf16[0] == nullptr ||
        scratch.wdn_bf16[0] == nullptr) {
        throw std::runtime_error("moe_expert_xmx_prefill_chunk: scratch is not created");
    }
    if (chunk.num_experts <= 0 || chunk.num_experts > kMaxExpertsPerChunk) {
        throw std::invalid_argument("moe_expert_xmx_prefill_chunk: chunk.num_experts must be 1..16");
    }
    if (chunk.top_k <= 0) {
        throw std::invalid_argument(
            "moe_expert_xmx_prefill_chunk: chunk.top_k must be positive (down_acc row = "
            "token * top_k + rank)");
    }
    const bool compact = (chunk.total_rows > 0) && !scratch.w_f16;
    if (compact) {
        if (chunk.total_rows > scratch.max_chunk_rows) {
            throw std::invalid_argument(
                "moe_expert_xmx_prefill_chunk: chunk.total_rows exceeds scratch.max_chunk_rows");
        }
    } else {
        if (chunk.rows_per_band <= 0 || chunk.rows_per_band % 16 != 0) {
            throw std::invalid_argument(
                "moe_expert_xmx_prefill_chunk: chunk.rows_per_band must be a multiple of 16");
        }
        if (size_t(chunk.num_experts) * size_t(chunk.rows_per_band) > size_t(scratch.max_chunk_rows)) {
            throw std::invalid_argument(
                "moe_expert_xmx_prefill_chunk: B * rows_per_band exceeds scratch.max_chunk_rows");
        }
    }
    if (chunk.slots == nullptr || chunk.member_row_base == nullptr ||
        chunk.member_token_ids == nullptr || chunk.member_ranks == nullptr || x == nullptr ||
        down_acc == nullptr) {
        throw std::invalid_argument("moe_expert_xmx_prefill_chunk: null device pointer in chunk");
    }
    if (bank < 0 || bank > 1) {
        throw std::invalid_argument("moe_expert_xmx_prefill_chunk: bank must be 0 or 1");
    }
    if (hidden != scratch.hidden || intermediate != scratch.intermediate) {
        throw std::invalid_argument(
            "moe_expert_xmx_prefill_chunk: shape differs from the scratch's geometry");
    }
    if (hidden % 8 != 0 || intermediate % 8 != 0 || blocksize <= 0 || blocksize % 8 != 0 ||
        hidden % blocksize != 0 || intermediate % blocksize != 0) {
        throw std::invalid_argument(
            "moe_expert_xmx_prefill_chunk: hidden/intermediate must divide by 8 and by blocksize");
    }

    if (compact) {
        const int B = chunk.num_experts;
        const int rows = chunk.total_rows;
        if (chunk.is_mlx4 && chunk.mlx4_slots != nullptr && !scratch.c1_f32 && !scratch.w_kn &&
            blocksize == 64 && (intermediate % 64 == 0) && (hidden % 128 == 0)) {
            // Online-dequant MLX4 XMX path: eliminates submit_dequant and BF16 weight DRAM round-trip.
            // Gather runs immediately (independent of weight staging 'ready'); SwiGLU waits on 'ready'.
            (void)submit_gather_compact<bf16>(ctx, scratch, chunk, x, hidden, sycl::event{});
            const auto* mlx4_slots = static_cast<const aurex::MoeMlx4SlotDesc*>(chunk.mlx4_slots);
            const sycl::event* weight_dep = (ready != nullptr && *ready != sycl::event{}) ? ready : nullptr;
            (void)aurex::grouped_swiglu_gemm_mlx4_bf16(
                ctx.aurex(), static_cast<const bf16*>(scratch.a1), mlx4_slots,
                chunk.member_row_base, static_cast<bf16*>(scratch.a2),
                B, rows, intermediate, hidden, weight_dep);
            sycl::event ev_down = aurex::grouped_gemm_mlx4_down_f32(
                ctx.aurex(), static_cast<const bf16*>(scratch.a2), mlx4_slots,
                chunk.member_row_base, static_cast<float*>(scratch.c2),
                B, rows, hidden, intermediate);
            if (dequant_done != nullptr) *dequant_done = ev_down;
            return submit_scatter_compact(ctx, scratch, chunk, down_acc, hidden);
        }
        if (chunk.is_awq_g128 && chunk.awq_slots != nullptr && !scratch.c1_f32 && !scratch.w_kn &&
            blocksize == 64 && (intermediate % 64 == 0) && (hidden % 128 == 0) &&
            (intermediate % 128 == 0)) {
            (void)submit_gather_compact<bf16>(ctx, scratch, chunk, x, hidden, sycl::event{});
            const auto* awq_slots = static_cast<const aurex::MoeAwqG128SlotDesc*>(chunk.awq_slots);
            const sycl::event* weight_dep = (ready != nullptr && *ready != sycl::event{}) ? ready : nullptr;
            (void)aurex::grouped_swiglu_gemm_awq_g128_bf16(
                ctx.aurex(), static_cast<const bf16*>(scratch.a1), awq_slots,
                chunk.member_row_base, static_cast<bf16*>(scratch.a2),
                B, rows, intermediate, hidden, weight_dep);
            sycl::event ev_down = aurex::grouped_gemm_awq_g128_down_f32(
                ctx.aurex(), static_cast<const bf16*>(scratch.a2), awq_slots,
                chunk.member_row_base, static_cast<float*>(scratch.c2),
                B, rows, hidden, intermediate);
            if (dequant_done != nullptr) *dequant_done = ev_down;
            return submit_scatter_compact(ctx, scratch, chunk, down_acc, hidden);
        }
        sycl::event last =
            submit_dequant<bf16>(ctx, scratch, chunk, bank, hidden, intermediate, blocksize, ready);
        if (dequant_done != nullptr) *dequant_done = last;
        (void)submit_gather_compact<bf16>(ctx, scratch, chunk, x, hidden, last);

        const auto offsets_v = aurex::TensorView::make_1d(
            const_cast<int*>(chunk.member_row_base), static_cast<int64_t>(B) + 1, aurex::DType::I32);
        const auto a1_v = aurex::TensorView::make_2d(
            scratch.a1, static_cast<int64_t>(rows), static_cast<int64_t>(hidden), aurex::DType::BF16);
        const auto wgu_v = aurex::TensorView::make_3d(
            scratch.wgu_bf16[bank], static_cast<int64_t>(B),
            static_cast<int64_t>(scratch.w_kn ? hidden : 2 * intermediate),
            static_cast<int64_t>(scratch.w_kn ? 2 * intermediate : hidden),
            aurex::DType::BF16);
        const auto a2_v = aurex::TensorView::make_2d(
            scratch.a2, static_cast<int64_t>(rows), static_cast<int64_t>(intermediate),
            aurex::DType::BF16);
        if (!scratch.c1_f32) {
            aurex::grouped_swiglu_gemm_bf16(ctx.aurex(), a1_v, wgu_v, offsets_v, a2_v, !scratch.w_kn);
        } else {
            const auto c1_v = aurex::TensorView::make_2d(
                scratch.c1, static_cast<int64_t>(rows), static_cast<int64_t>(2 * intermediate),
                aurex::DType::F32);
            aurex::grouped_gemm_bf16(ctx.aurex(), a1_v, wgu_v, offsets_v, c1_v, !scratch.w_kn);
            (void)submit_swiglu_f32<bf16>(ctx, static_cast<const float*>(scratch.c1),
                                          static_cast<bf16*>(scratch.a2), rows, intermediate);
        }
        const auto wdn_v = aurex::TensorView::make_3d(
            scratch.wdn_bf16[bank], static_cast<int64_t>(B),
            static_cast<int64_t>(scratch.w_kn ? intermediate : hidden),
            static_cast<int64_t>(scratch.w_kn ? hidden : intermediate),
            aurex::DType::BF16);
        const auto c2_v = aurex::TensorView::make_2d(
            scratch.c2, static_cast<int64_t>(rows), static_cast<int64_t>(hidden), aurex::DType::F32);
        aurex::grouped_gemm_bf16(ctx.aurex(), a2_v, wdn_v, offsets_v, c2_v, !scratch.w_kn);
        return submit_scatter_compact(ctx, scratch, chunk, down_acc, hidden);
    }

    XmxPrim& prim =
        ensure_xmx_prim(ctx, scratch, chunk.num_experts, chunk.rows_per_band, hidden, intermediate);
    // The storage element type is latched per scratch, so dispatch once here.
    if (scratch.w_f16) {
        return run_prefill_chunk_typed<sycl::half>(ctx, scratch, chunk, bank, x, down_acc, hidden,
                                                   intermediate, blocksize, ready, prim, dequant_done);
    }
    return run_prefill_chunk_typed<bf16>(ctx, scratch, chunk, bank, x, down_acc, hidden,
                                         intermediate, blocksize, ready, prim, dequant_done);
}

void moe_expert_xmx_warmup_primitives(Context& ctx, MoeExpertXmxScratch& scratch, int hidden,
                                      int intermediate) {
    if (scratch.impl == nullptr) return;
    if (hidden <= 0 || intermediate <= 0) {
        throw std::invalid_argument(
            "moe_expert_xmx_warmup_primitives: dimensions must be positive");
    }
    if (hidden != scratch.hidden || intermediate != scratch.intermediate) {
        throw std::invalid_argument(
            "moe_expert_xmx_warmup_primitives: shape differs from the scratch's geometry");
    }
    // A long prefill now uses <=256-row bands packed up to 16 experts per chunk
    // (RunGroupedExpertsXmx canonicalizes M to a 64-row multiple), so this set
    // covers every full chunk it can produce; the small B values cover short
    // chunks that route to only a few experts.
    size_t scratchpad_max = 0;
    for (int rows_per_band : {64, 128, 192, 256}) {
        for (int num_experts : {1, 2, 4, 8, 12, 16}) {
            scratchpad_max = std::max(scratchpad_max,
                ensure_xmx_prim(ctx, scratch, num_experts, rows_per_band, hidden, intermediate)
                    .scratchpad_bytes);
        }
    }
    AILA_LOG_DEBUG("[Q4E PrefillExpertXmxWarmup] prewarmed_prims=%zu B_buckets=6 M_bands=4 "
                  "onednn_scratchpad_max_bytes=%zu hidden=%d intermediate=%d",
                  cache_of(scratch).prims.size(), scratchpad_max, hidden, intermediate);
}

}  // namespace ops
