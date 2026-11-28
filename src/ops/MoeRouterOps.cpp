#include "MoeExpertOps.hpp"
#include <sycl/ext/intel/math.hpp>
#include <type_traits>
#include "utils/EnvUtils.hpp"

namespace ops {

void router_softmax_topk_host(
    const bf16* router_scores_ptr,
    const bf16* per_expert_scale_ptr,
    int* expert_ids,
    float* expert_weights,
    int tokens,
    int num_experts,
    int top_k,
    bool norm_topk_prob) {
    for (int t = 0; t < tokens; ++t) {
        const bf16* row = router_scores_ptr + static_cast<size_t>(t) * num_experts;
        float max_s = -1.0e30f;
        for (int e = 0; e < num_experts; ++e) {
            max_s = std::max(max_s, static_cast<float>(row[e]));
        }
        std::vector<std::pair<float, int>> probs(static_cast<size_t>(num_experts));
        float sum_exp = 0.0f;
        for (int e = 0; e < num_experts; ++e) {
            float v = std::exp(static_cast<float>(row[e]) - max_s);
            probs[static_cast<size_t>(e)] = {v, e};
            sum_exp += v;
        }
        float inv_sum = 1.0f / sum_exp;
        for (int e = 0; e < num_experts; ++e) {
            probs[static_cast<size_t>(e)].first *= inv_sum;
        }
        std::partial_sort(
            probs.begin(), probs.begin() + top_k, probs.end(),
            [](const auto& a, const auto& b) {
                if (a.first != b.first) return a.first > b.first;
                return a.second < b.second;
            });
        float topk_sum = 0.0f;
        if (norm_topk_prob) {
            for (int k = 0; k < top_k; ++k) {
                topk_sum += probs[static_cast<size_t>(k)].first;
            }
        }
        float inv_topk_sum = (norm_topk_prob && topk_sum > 0.0f) ? (1.0f / topk_sum) : 1.0f;
        for (int k = 0; k < top_k; ++k) {
            const auto& item_pair = probs[static_cast<size_t>(k)];
            expert_ids[t * top_k + k] = item_pair.second;
            float w = item_pair.first * inv_topk_sum;
            if (per_expert_scale_ptr) {
                w *= static_cast<float>(per_expert_scale_ptr[item_pair.second]);
            }
            expert_weights[t * top_k + k] = w;
        }
    }
}

void router_topk_ids_host(
    const bf16* router_scores_ptr,
    int* expert_ids,
    int tokens,
    int num_experts,
    int top_k) {
    for (int t = 0; t < tokens; ++t) {
        const bf16* row = router_scores_ptr + static_cast<size_t>(t) * num_experts;
        std::vector<std::pair<float, int>> items(num_experts);
        for (int i = 0; i < num_experts; ++i) {
            items[static_cast<size_t>(i)] = {static_cast<float>(row[i]), i};
        }
        std::partial_sort(items.begin(), items.begin() + top_k, items.end(),
                          [](const auto& a, const auto& b) {
                              if (a.first != b.first) return a.first > b.first;
                              return a.second < b.second;
                          });
        for (int k = 0; k < top_k; ++k) {
            expert_ids[t * top_k + k] = items[static_cast<size_t>(k)].second;
        }
    }
}

template <bool Resident>
static sycl::event launch_router_softmax_topk(
    Context& ctx,
    const bf16* router_scores_ptr,
    const bf16* per_expert_scale_ptr,
    int* expert_ids_dev,
    float* expert_weights_dev,
    int tokens,
    int num_experts,
    int top_k,
    bool norm_topk_prob,
    const int* resident_table,
    int* resident_selected,
    int* host_ids,
    float* host_weights,
    int* host_selected) {
    if (num_experts != 512) {
        std::vector<bf16> scores_host(static_cast<size_t>(tokens) * num_experts);
        std::vector<bf16> scale_host(per_expert_scale_ptr ? num_experts : 0);
        ctx.memcpy_d2h(scores_host.data(), router_scores_ptr, scores_host.size() * sizeof(bf16));
        if (per_expert_scale_ptr) {
            ctx.memcpy_d2h(scale_host.data(), per_expert_scale_ptr, scale_host.size() * sizeof(bf16));
        }
        std::vector<int> ids_host(static_cast<size_t>(tokens) * top_k);
        std::vector<float> w_host(static_cast<size_t>(tokens) * top_k);
        router_softmax_topk_host(
            scores_host.data(), per_expert_scale_ptr ? scale_host.data() : nullptr,
            ids_host.data(), w_host.data(), tokens, num_experts, top_k, norm_topk_prob);
        ctx.memcpy_h2d(expert_ids_dev, ids_host.data(), ids_host.size() * sizeof(int));
        ctx.memcpy_h2d(expert_weights_dev, w_host.data(), w_host.size() * sizeof(float));
        return {};
    }

    constexpr int wg = 512;
    return ctx.queue().submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> scores_slm(sycl::range<1>(wg), cgh);
        sycl::local_accessor<int, 1> indices_slm(sycl::range<1>(wg), cgh);
        sycl::local_accessor<float, 1> red_slm(sycl::range<1>(wg), cgh);
        sycl::local_accessor<int, 1> red_idx_slm(sycl::range<1>(wg), cgh);

        cgh.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(tokens) * wg),
                              sycl::range<1>(wg)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const int token = static_cast<int>(item.get_group(0));
                const int tid = static_cast<int>(item.get_local_id(0));
                const bf16* row = router_scores_ptr + static_cast<size_t>(token) * num_experts;

                float s = static_cast<float>(row[tid]);
                scores_slm[tid] = s;
                indices_slm[tid] = tid;
                red_slm[tid] = s;
                item.barrier(sycl::access::fence_space::local_space);

                const int sg_id = tid / 16;
                const int sg_lane = tid % 16;
                auto sg = item.get_sub_group();

                // Max reduction
                float sg_max = sycl::reduce_over_group(sg, s, sycl::maximum<float>());
                if (sg_lane == 0) {
                    red_slm[sg_id] = sg_max;
                }
                item.barrier(sycl::access::fence_space::local_space);

                if (sg_id == 0) {
                    float m = sycl::max(red_slm[sg_lane], red_slm[sg_lane + 16]);
                    float final_max = sycl::reduce_over_group(sg, m, sycl::maximum<float>());
                    if (sg_lane == 0) {
                        red_slm[0] = final_max;
                    }
                }
                item.barrier(sycl::access::fence_space::local_space);
                const float max_score = red_slm[0];
                item.barrier(sycl::access::fence_space::local_space);

                // Softmax
                float exp_val = sycl::native::exp(s - max_score);
                scores_slm[tid] = exp_val;
                float sg_sum = sycl::reduce_over_group(sg, exp_val, sycl::plus<>());
                if (sg_lane == 0) {
                    red_slm[sg_id] = sg_sum;
                }
                item.barrier(sycl::access::fence_space::local_space);

                if (sg_id == 0) {
                    float s2 = red_slm[sg_lane] + red_slm[sg_lane + 16];
                    float final_sum = sycl::reduce_over_group(sg, s2, sycl::plus<>());
                    if (sg_lane == 0) {
                        red_slm[0] = final_sum;
                    }
                }
                item.barrier(sycl::access::fence_space::local_space);
                const float inv_sum = 1.0f / red_slm[0];
                scores_slm[tid] = exp_val * inv_sum;
                item.barrier(sycl::access::fence_space::local_space);

                // Top-K Selection
                for (int k = 0; k < top_k; ++k) {
                    float cand_val = (tid >= k) ? scores_slm[tid] : -1.0e30f;
                    int cand_idx = tid;

                    // Reduce within subgroup via XOR shuffles
#pragma unroll
                    for (int offset = 8; offset > 0; offset >>= 1) {
                        float other_val = sycl::permute_group_by_xor(sg, cand_val, offset);
                        int other_idx = sycl::permute_group_by_xor(sg, cand_idx, offset);
                        if (other_val > cand_val || (other_val == cand_val && other_idx < cand_idx)) {
                            cand_val = other_val;
                            cand_idx = other_idx;
                        }
                    }
                    if (sg_lane == 0) {
                        red_slm[sg_id] = cand_val;
                        red_idx_slm[sg_id] = cand_idx;
                    }
                    item.barrier(sycl::access::fence_space::local_space);

                    if (sg_id == 0) {
                        float v0 = red_slm[sg_lane];
                        int i0 = red_idx_slm[sg_lane];
                        float v1 = red_slm[sg_lane + 16];
                        int i1 = red_idx_slm[sg_lane + 16];
                        if (v1 > v0 || (v1 == v0 && i1 < i0)) {
                            v0 = v1;
                            i0 = i1;
                        }
#pragma unroll
                        for (int offset = 8; offset > 0; offset >>= 1) {
                            float other_val = sycl::permute_group_by_xor(sg, v0, offset);
                            int other_idx = sycl::permute_group_by_xor(sg, i0, offset);
                            if (other_val > v0 || (other_val == v0 && other_idx < i0)) {
                                v0 = other_val;
                                i0 = other_idx;
                            }
                        }
                        if (sg_lane == 0) {
                            red_idx_slm[0] = i0;
                        }
                    }
                    item.barrier(sycl::access::fence_space::local_space);

                    if (tid == 0) {
                        int best_pos = red_idx_slm[0];
                        if (best_pos != k) {
                            float tmp_v = scores_slm[k];
                            int tmp_i = indices_slm[k];
                            scores_slm[k] = scores_slm[best_pos];
                            indices_slm[k] = indices_slm[best_pos];
                            scores_slm[best_pos] = tmp_v;
                            indices_slm[best_pos] = tmp_i;
                        }
                    }
                    item.barrier(sycl::access::fence_space::local_space);
                }

                // Renormalization and Write
                if (tid == 0) {
                    float topk_sum = 0.0f;
                    if (norm_topk_prob) {
                        for (int k = 0; k < top_k; ++k) {
                            topk_sum += scores_slm[k];
                        }
                    }
                    float inv_topk_sum = (norm_topk_prob && topk_sum > 0.0f) ? (1.0f / topk_sum) : 1.0f;
                    for (int k = 0; k < top_k; ++k) {
                        int chosen_exp = indices_slm[k];
                        expert_ids_dev[token * top_k + k] = chosen_exp;
                        float w = scores_slm[k] * inv_topk_sum;
                        if (per_expert_scale_ptr) {
                            w *= static_cast<float>(per_expert_scale_ptr[chosen_exp]);
                        }
                        expert_weights_dev[token * top_k + k] = w;
                        if constexpr (Resident) {
                            // The complete top-k arithmetic above is shared with
                            // the original route. Classification only consumes
                            // its final ID/weight, without a second kernel.
                            const int slot = resident_table[chosen_exp];
                            resident_selected[k] = slot;
                            host_selected[k] = slot;
                            host_ids[k] = chosen_exp;
                            host_weights[k] = w;
                        }
                    }
                }
            });
    });
}

sycl::event router_softmax_topk_device(
    Context& ctx, const bf16* router_scores_ptr, const bf16* per_expert_scale_ptr,
    int* expert_ids_dev, float* expert_weights_dev, int tokens, int num_experts,
    int top_k, bool norm_topk_prob) {
    return launch_router_softmax_topk<false>(ctx, router_scores_ptr, per_expert_scale_ptr,
        expert_ids_dev, expert_weights_dev, tokens, num_experts, top_k, norm_topk_prob,
        nullptr, nullptr, nullptr, nullptr, nullptr);
}

sycl::event router_softmax_topk_resident(
    Context& ctx, const bf16* router_scores_ptr, const bf16* per_expert_scale_ptr,
    int* expert_ids_dev, float* expert_weights_dev, const int* resident_table,
    int* resident_selected, int* host_ids, float* host_weights, int* host_selected,
    int num_experts, int top_k, bool norm_topk_prob) {
    if (num_experts != 512 || top_k < 1 || top_k > 16)
        throw std::invalid_argument("Resident router requires one token, 512 experts and top-k 1..16");
    if (!router_scores_ptr || !expert_ids_dev || !expert_weights_dev || !resident_table ||
        !resident_selected || !host_ids || !host_weights || !host_selected)
        throw std::invalid_argument("Resident router requires all route/classification outputs");
    return launch_router_softmax_topk<true>(ctx, router_scores_ptr, per_expert_scale_ptr,
        expert_ids_dev, expert_weights_dev, 1, num_experts, top_k, norm_topk_prob,
        resident_table, resident_selected, host_ids, host_weights, host_selected);
}

sycl::event router_topk_ids_device(
    Context& ctx,
    const bf16* router_scores_ptr,
    int* expert_ids_dev,
    int tokens,
    int num_experts,
    int top_k) {
    if (num_experts != 512) {
        std::vector<bf16> scores_host(static_cast<size_t>(tokens) * num_experts);
        ctx.memcpy_d2h(scores_host.data(), router_scores_ptr, scores_host.size() * sizeof(bf16));
        std::vector<int> ids_host(static_cast<size_t>(tokens) * top_k);
        router_topk_ids_host(scores_host.data(), ids_host.data(), tokens, num_experts, top_k);
        ctx.memcpy_h2d(expert_ids_dev, ids_host.data(), ids_host.size() * sizeof(int));
        return {};
    }

    constexpr int wg = 512;
    return ctx.queue().submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> scores_slm(sycl::range<1>(wg), cgh);
        sycl::local_accessor<float, 1> red_slm(sycl::range<1>(32), cgh);
        sycl::local_accessor<int, 1> red_idx_slm(sycl::range<1>(32), cgh);
        sycl::local_accessor<int, 1> selected_ids(sycl::range<1>(64), cgh);

        cgh.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(tokens) * wg),
                              sycl::range<1>(wg)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const int token = static_cast<int>(item.get_group(0));
                const int tid = static_cast<int>(item.get_local_id(0));
                const bf16* row = router_scores_ptr + static_cast<size_t>(token) * num_experts;

                scores_slm[tid] = static_cast<float>(row[tid]);
                item.barrier(sycl::access::fence_space::local_space);

                const int sg_id = tid / 16;
                const int sg_lane = tid % 16;
                auto sg = item.get_sub_group();

                // Top-K selection directly on raw logits without softmax
                for (int k = 0; k < top_k; ++k) {
                    bool already_selected = false;
                    for (int prev = 0; prev < k; ++prev) {
                        if (selected_ids[prev] == tid) {
                            already_selected = true;
                            break;
                        }
                    }
                    float cand_val = already_selected ? -1.0e38f : scores_slm[tid];
                    int cand_idx = already_selected ? 999999 : tid;

                    // Reduce within subgroup via XOR shuffles
#pragma unroll
                    for (int offset = 8; offset > 0; offset >>= 1) {
                        float other_val = sycl::permute_group_by_xor(sg, cand_val, offset);
                        int other_idx = sycl::permute_group_by_xor(sg, cand_idx, offset);
                        if (other_val > cand_val || (other_val == cand_val && other_idx < cand_idx)) {
                            cand_val = other_val;
                            cand_idx = other_idx;
                        }
                    }
                    if (sg_lane == 0) {
                        red_slm[sg_id] = cand_val;
                        red_idx_slm[sg_id] = cand_idx;
                    }
                    item.barrier(sycl::access::fence_space::local_space);

                    if (sg_id == 0) {
                        float v0 = red_slm[sg_lane];
                        int i0 = red_idx_slm[sg_lane];
                        float v1 = red_slm[sg_lane + 16];
                        int i1 = red_idx_slm[sg_lane + 16];
                        if (v1 > v0 || (v1 == v0 && i1 < i0)) {
                            v0 = v1;
                            i0 = i1;
                        }
#pragma unroll
                        for (int offset = 8; offset > 0; offset >>= 1) {
                            float other_val = sycl::permute_group_by_xor(sg, v0, offset);
                            int other_idx = sycl::permute_group_by_xor(sg, i0, offset);
                            if (other_val > v0 || (other_val == v0 && other_idx < i0)) {
                                v0 = other_val;
                                i0 = other_idx;
                            }
                        }
                        if (sg_lane == 0) {
                            red_idx_slm[0] = i0;
                        }
                    }
                    item.barrier(sycl::access::fence_space::local_space);

                    if (tid == 0) {
                        int best_pos = red_idx_slm[0];
                        selected_ids[k] = best_pos;
                        expert_ids_dev[token * top_k + k] = best_pos;
                    }
                    item.barrier(sycl::access::fence_space::local_space);
                }
            });
    });
}

} // namespace ops
