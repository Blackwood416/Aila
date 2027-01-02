#include "models/dory2/Dory2Backend.hpp"
#include "models/dory2/Dory2L0Decode.hpp"

#include "base/EnvUtils.hpp"
#include "base/Profiling.hpp"
#include "ops/dory2/Dory2L0Ops.hpp"

#include <aurex/ops_hc_moe.hpp>
#include <aurex/ops_mlx_quant.hpp>
#include <aurex/ops_norm_tensor.hpp>

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

inline void l0_check(ze_result_t r, const char* what) {
    if (r != ZE_RESULT_SUCCESS) {
        throw std::runtime_error(std::string("Dory2 L0 error at ") + what +
                                 " (ze_result=" + std::to_string(static_cast<int>(r)) + ")");
    }
}

}  // namespace

void Dory2L0DecodePlan::destroy() noexcept {
    if (cl) {
        (void)zeCommandListDestroy(cl);
        cl = nullptr;
    }
    events.reset();
    auto free_usm = [this](void*& p) {
        if (p) {
            try {
                sycl::free(p, sycl_ctx);
            } catch (...) {
            }
            p = nullptr;
        }
    };
    free_usm(d_ctrl_alloc);
    free_usm(h_ctrl_alloc);
    free_usm(d_token_alloc);
    free_usm(h_token_alloc);
    d_ctrl = nullptr;
    h_ctrl = nullptr;
    d_token = nullptr;
    h_token = nullptr;
    actx = nullptr;
}

bool Dory2Backend::IsL0DecodeEligible(Context& ctx, const Session& session,
                                      const ForwardOptions& options) const {
    if (!ctx.has_aurex()) return false;
    if (options.decode_verification) return false;
    if (options.next_prefill_count > 0) return false;
    if (cfg_.hidden_size != hidden_ || cfg_.head_dim != 128) return false;
    if (hidden_ <= 0 || (hidden_ % 8) != 0) return false;
    if (m_ != 3 || hv_ != 96 || hk_ != 8 || dk_ != 64 || dv_ != 32) return false;
    if (cfg_.num_attention_heads % cfg_.num_key_value_heads != 0) return false;
    if (vd_ <= 0 || (vd_ % hk_) != 0) return false;
    const int K = cfg_.linear_conv_kernel_dim;
    if (K < 2 || K > 8) return false;
    if (n_virtual_ != n_input_ + loops_ * n_recurrent_ + n_output_) return false;
    if (static_cast<int>(vlayers_.size()) != n_virtual_) return false;
    if (static_cast<int>(session.vlayers_.size()) != n_virtual_) return false;
    if (static_cast<int>(layers_.size()) != n_phys_) return false;
    if (cfg_.vocab_size <= 0 || max_seq_len_ <= 0) return false;

    auto mlx_ok = [](const DLinear& p) {
        return p.valid() && p.proj.IsMlxAffine() && !p.proj.HasLora();
    };
    if (!mlx_ok(lm_head_) || lm_head_.has_bias) return false;
    if (!mlx_ok(state_proj_) || !state_proj_.has_bias || !state_proj_.bias.valid()) return false;
    if (!embed_w_.valid() || !final_norm_.valid() || !seam_entry_norm_.valid() ||
        !state_alpha_f32_.valid()) {
        return false;
    }
    if (loops_ <= 0 || seam_entry_gamma_.shape()[0] < loops_ ||
        seam_entry_beta_.shape()[0] < loops_ || seam_input_mix_.shape()[0] < loops_ ||
        seam_exit_gate_.shape()[0] < loops_) {
        return false;
    }

    const bool has_adapter = cfg_.loop_adapter_rank > 0;
    for (int p = 0; p < n_phys_; ++p) {
        const auto& lw = layers_[static_cast<size_t>(p)];
        if (p >= n_input_) {
            if (!lw.has_cond) return false;
            if (has_adapter) {
                if (!mlx_ok(lw.adapter_down) || lw.adapter_down.has_bias ||
                    !mlx_ok(lw.adapter_up) || lw.adapter_up.has_bias) {
                    return false;
                }
            }
        }
        if (lw.kind == 'M') {
            if (lw.fused_gdp) {
                if (!mlx_ok(lw.gdp_qkv) || lw.gdp_qkv.has_bias || !mlx_ok(lw.gdp_zab) ||
                    lw.gdp_zab.has_bias) {
                    return false;
                }
            } else {
                const DLinear* ps[6] = {&lw.v_proj, &lw.k_proj, &lw.q_proj,
                                        &lw.z_proj, &lw.a_proj, &lw.b_proj};
                for (const DLinear* q : ps) {
                    if (!mlx_ok(*q) || q->has_bias) return false;
                }
            }
            if (!mlx_ok(lw.out_proj) || lw.out_proj.has_bias) return false;
        } else if (lw.kind == '*') {
            if (lw.fused_attn) {
                if (!mlx_ok(lw.attn_qkv) || lw.attn_qkv.has_bias) return false;
            } else {
                const DLinear* ps[3] = {&lw.aq_proj, &lw.ak_proj, &lw.av_proj};
                for (const DLinear* q : ps) {
                    if (!mlx_ok(*q) || q->has_bias) return false;
                }
            }
            if (!mlx_ok(lw.ao_proj) || lw.ao_proj.has_bias) return false;
        } else if (lw.kind == '-') {
            if (!mlx_ok(lw.up_proj) || lw.up_proj.has_bias || !mlx_ok(lw.down_proj) ||
                lw.down_proj.has_bias) {
                return false;
            }
        } else {
            return false;
        }
    }

    for (int il = 0; il < n_virtual_; ++il) {
        const VLayer& vl = vlayers_[static_cast<size_t>(il)];
        const auto& lw = layers_[static_cast<size_t>(vl.phys)];
        if (vl.has_cond) {
            const size_t ci = static_cast<size_t>(vl.cond_slot);
            if (lw.vecs.gamma.size() <= ci || lw.vecs.beta.size() <= ci ||
                lw.vecs.gate.size() <= ci) {
                return false;
            }
            if (lw.adapter_down.valid() && lw.vecs.agate.size() <= ci) return false;
        }
        const auto& ls = session.vlayers_[static_cast<size_t>(il)];
        if (vl.kind == 'M') {
            if (!ls.is_gdp || !ls.conv_state.valid() || !ls.ssm_state.valid()) return false;
        } else if (vl.kind == '*') {
            if (vl.kv_alias < 0 || vl.kv_alias >= n_virtual_) return false;
            const auto& kvls = session.vlayers_[static_cast<size_t>(vl.kv_alias)];
            if (!kvls.is_attn || !kvls.k_cache.valid() || !kvls.v_cache.valid()) return false;
        }
    }
    return true;
}

std::vector<uint64_t> Dory2Backend::BuildL0Fingerprint(const Session& session) const {
    std::vector<uint64_t> fp;
    fp.reserve(512);
    auto pushp = [&](const void* p) { fp.push_back(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(p))); };
    auto pushi = [&](uint64_t v) { fp.push_back(v); };
    pushp(&session);
    pushi(static_cast<uint64_t>(loops_));
    pushi(last_loop_kv_ ? 1u : 0u);
    pushp(embed_w_.data());
    pushp(final_norm_.data());
    pushp(seam_entry_norm_.data());
    pushp(seam_entry_gamma_.data());
    pushp(seam_entry_beta_.data());
    pushp(seam_input_mix_.data());
    pushp(seam_exit_gate_.data());
    pushp(state_alpha_f32_.data());
    pushp(state_proj_.bias.data());
    pushp(logits_.data());
    pushp(last_h_norm_.data());
    // Scratch buffers.
    const Tensor* scratch[] = {
        &h_, &norm_, &mix_, &u_, &adapter_, &adapter_g_, &adapter_out_,
        &mlp_up_, &mlp_act_, &attn_qkv_, &q_, &k_, &v_, &attn_out_,
        &gdp_proj1_, &gdp_proj2_, &gdp_v_, &gdp_k_, &gdp_q_, &gdp_a_, &gdp_b_, &gdp_z_,
        &conv_out_, &qkn_, &gdp_o_, &gdp_n_, &input_h_, &state_, &loop_in_, &proj_out_,
        &beta_};
    for (const Tensor* t : scratch) pushp(t->data());

    auto push_linear = [&](const DLinear& p) {
        const auto* m = p.proj.AsMlxAffine();
        if (!m) {
            pushp(nullptr);
            return;
        }
        pushp(m->packed_weight_tensor()->data());
        pushp(m->scales_tensor()->data());
        pushp(m->biases_tensor()->data());
        pushi(static_cast<uint64_t>(m->bits()));
        pushi(static_cast<uint64_t>(m->out_features()));
        pushi(static_cast<uint64_t>(m->in_features()));
        pushp(p.bias.valid() ? p.bias.data() : nullptr);
    };
    push_linear(lm_head_);
    push_linear(state_proj_);
    for (int p = 0; p < n_phys_; ++p) {
        const auto& lw = layers_[static_cast<size_t>(p)];
        push_linear(lw.adapter_down);
        push_linear(lw.adapter_up);
        if (lw.kind == 'M') {
            push_linear(lw.gdp_qkv);
            push_linear(lw.gdp_zab);
            push_linear(lw.v_proj);
            push_linear(lw.k_proj);
            push_linear(lw.q_proj);
            push_linear(lw.z_proj);
            push_linear(lw.a_proj);
            push_linear(lw.b_proj);
            push_linear(lw.out_proj);
            pushp(lw.conv_w.data());
            pushp(lw.a_log.data());
            pushp(lw.dt_bias.data());
            pushp(lw.gdp_norm.data());
        } else if (lw.kind == '*') {
            push_linear(lw.attn_qkv);
            push_linear(lw.aq_proj);
            push_linear(lw.ak_proj);
            push_linear(lw.av_proj);
            push_linear(lw.ao_proj);
        } else {
            push_linear(lw.up_proj);
            push_linear(lw.down_proj);
        }
        pushp(lw.norm_w.data());
        for (const auto* vecs : {&lw.vecs.gamma, &lw.vecs.beta, &lw.vecs.gate, &lw.vecs.agate}) {
            for (const Tensor& t : *vecs) pushp(t.data());
            pushi(vecs->size());
        }
    }
    for (const auto& ls : session.vlayers_) {
        pushp(ls.conv_state.data());
        pushp(ls.ssm_state.data());
        pushp(ls.k_cache.data());
        pushp(ls.v_cache.data());
    }
    return fp;
}

std::unique_ptr<Dory2L0DecodePlan> Dory2Backend::BuildL0DecodePlan(
    Context& ctx, Session& session, bool token_host_mode, const void* token_src_device,
    std::vector<uint64_t> fingerprint) {
    using bf16 = Dory2Backend::bf16;
    auto& actx = ctx.aurex();
    auto plan = std::make_unique<Dory2L0DecodePlan>();
    plan->actx = &actx;
    plan->sycl_ctx = actx.sycl_context();
    plan->token_host_mode = token_host_mode;
    plan->fingerprint = std::move(fingerprint);

    const auto& q = actx.sycl_queue();
    plan->d_ctrl_alloc = sycl::aligned_alloc_device<aurex::GraphControl>(
        64, 1, actx.sycl_device(), plan->sycl_ctx);
    plan->d_ctrl = reinterpret_cast<aurex::GraphControl*>(plan->d_ctrl_alloc);
    plan->h_ctrl_alloc = sycl::aligned_alloc_host<aurex::GraphControl>(64, 1, q);
    plan->h_ctrl = reinterpret_cast<aurex::GraphControl*>(plan->h_ctrl_alloc);
    *plan->h_ctrl = aurex::GraphControl{};
    plan->d_token_alloc = sycl::aligned_alloc_device<int32_t>(
        64, 1, actx.sycl_device(), plan->sycl_ctx);
    plan->d_token = reinterpret_cast<int32_t*>(plan->d_token_alloc);
    plan->h_token_alloc = sycl::aligned_alloc_host<int32_t>(64, 1, q);
    plan->h_token = reinterpret_cast<int32_t*>(plan->h_token_alloc);
    *plan->h_token = 0;
    plan->token_src = token_host_mode ? static_cast<const void*>(plan->h_token) : token_src_device;

    plan->events = std::make_unique<aurex::EventPool>(actx, 1, /*host_visible=*/true,
                                                      /*kernel_timestamp=*/false);
    ze_command_list_desc_t cld{ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC, nullptr,
                               actx.compute_ordinal(), 0};
    l0_check(zeCommandListCreate(actx.ze_context(), actx.ze_device(), &cld, &plan->cl),
             "zeCommandListCreate");

    ze_command_list_handle_t cl = plan->cl;
    const int D = hidden_;
    const float eps = cfg_.rms_norm_eps;
    const int nh = cfg_.num_attention_heads;
    const int nkv = cfg_.num_key_value_heads;
    const int hd = cfg_.head_dim;
    const int q_dim = nh * hd;
    const int kv_dim = nkv * hd;
    const int K = cfg_.linear_conv_kernel_dim;
    const int gdp_v_dim = m_ * vd_;
    const int gdp_k_dim = m_ * kd_;
    const int group_dim = vd_ / hk_;
    const int rank = cfg_.loop_adapter_rank;

    auto count_kernel = [&]() { ++plan->num_kernels; };
    auto barrier = [&]() {
        l0_check(zeCommandListAppendBarrier(cl, nullptr, 0, nullptr), "zeCommandListAppendBarrier");
    };
    auto make_2d = [](const void* p, int r, int c) {
        return aurex::TensorView::make_2d(const_cast<void*>(p), r, c, aurex::DType::BF16);
    };
    auto make_1d = [](const void* p, int n) {
        return aurex::TensorView::make_1d(const_cast<void*>(p), n, aurex::DType::BF16);
    };
    auto make_3d = [](const void* p, int d0, int d1, int d2) {
        return aurex::TensorView::make_3d(const_cast<void*>(p), d0, d1, d2, aurex::DType::BF16);
    };
    auto append_mlx = [&](const DLinear& p, const bf16* x_ptr, bf16* y_ptr) {
        const auto* m = p.proj.AsMlxAffine();
        const int N = m->out_features();
        const int Ki = m->in_features();
        const int bits = m->bits();
        const int gs = m->group_size();
        const int packed_cols = static_cast<int>((static_cast<int64_t>(Ki) * bits) / 32);
        const aurex::DType sdt = (m->scales_tensor()->dtype() == aila::DType::bf16)
                                     ? aurex::DType::BF16
                                     : aurex::DType::F32;
        auto w_v = aurex::TensorView::make_2d(
            const_cast<void*>(m->packed_weight_tensor()->data()), N, packed_cols,
            aurex::DType::U32);
        auto s_v = aurex::TensorView::make_2d(
            const_cast<void*>(m->scales_tensor()->data()), N, Ki / gs, sdt);
        auto b_v = aurex::TensorView::make_2d(
            const_cast<void*>(m->biases_tensor()->data()), N, Ki / gs, sdt);
        auto x_v = make_2d(x_ptr, 1, Ki);
        auto y_v = make_2d(y_ptr, 1, N);
        aurex::l0::append_gemv_mlx_affine_bf16_l0(actx, cl, w_v, s_v, b_v, x_v, y_v,
                                                      bits, gs);
        count_kernel();
    };
    auto append_rms = [&](const bf16* x_ptr, const Tensor& w, bf16* out_ptr) {
        auto x_v = make_2d(x_ptr, 1, D);
        auto w_v = make_1d(w.data(), D);
        auto o_v = make_2d(out_ptr, 1, D);
        aurex::l0::append_rms_norm_unit_offset_bf16_l0(actx, cl, x_v, &w_v, o_v, eps,
                                                           /*unit_offset=*/false);
        count_kernel();
    };
    auto append_res_add = [&](const bf16* a_ptr, const bf16* b_ptr, bf16* out_ptr) {
        auto a_v = make_2d(a_ptr, 1, D);
        auto b_v = make_2d(b_ptr, 1, D);
        auto o_v = make_2d(out_ptr, 1, D);
        aurex::l0::append_residual_add_bf16_l0(actx, cl, a_v, b_v, o_v);
        count_kernel();
    };

    bf16* const h_p = h_.data_as<bf16>();
    bf16* const norm_p = norm_.data_as<bf16>();
    bf16* const mix_p = mix_.data_as<bf16>();
    bf16* const u_p = u_.data_as<bf16>();
    bf16* const input_h_p = input_h_.data_as<bf16>();
    bf16* const state_p = state_.data_as<bf16>();
    bf16* const loop_in_p = loop_in_.data_as<bf16>();
    bf16* const proj_out_p = proj_out_.data_as<bf16>();
    bf16* const beta_p = beta_.data_as<bf16>();

    // Prologue: GraphControl copy, then embedding lookup.
    // TryForwardL0Decode copies the 4-byte token id (from host or device) into
    // plan->d_token before executing `cl` so one graph serves both modes and
    // stays reusable across varying device token pointers.
    l0_check(zeCommandListAppendMemoryCopy(cl, plan->d_ctrl, plan->h_ctrl,
                                           sizeof(aurex::GraphControl), nullptr, 0, nullptr),
             "copy d_ctrl");
    barrier();
    ops::append_dory2_embed_l0(actx, cl, embed_w_.data_as<bf16>(), plan->d_token, h_p, D);
    count_kernel();
    barrier();

    auto append_layer = [&](int il) {
        const VLayer& vl = vlayers_[static_cast<size_t>(il)];
        const LayerWeights& lw = layers_[static_cast<size_t>(vl.phys)];
        auto& ls = session.vlayers_[static_cast<size_t>(il)];

        append_rms(h_p, lw.norm_w, norm_p);
        barrier();

        const bf16* mixer_in = norm_p;
        size_t ci = 0;
        if (vl.has_cond) {
            ci = static_cast<size_t>(vl.cond_slot);
            bf16* const adapter_p = adapter_.data_as<bf16>();
            bf16* const adapter_g_p = adapter_g_.data_as<bf16>();
            bf16* const adapter_out_p = adapter_out_.data_as<bf16>();
            ops::append_dory2_film_l0(actx, cl, norm_p, lw.vecs.gamma[ci].data_as<bf16>(),
                                      lw.vecs.beta[ci].data_as<bf16>(), mix_p, D);
            count_kernel();
            barrier();
            if (lw.adapter_down.valid()) {
                append_mlx(lw.adapter_down, mix_p, adapter_p);
                barrier();
                ops::append_dory2_mul_vec_l0(actx, cl, adapter_p,
                                             lw.vecs.agate[ci].data_as<bf16>(), adapter_g_p,
                                             rank);
                count_kernel();
                barrier();
                append_mlx(lw.adapter_up, adapter_g_p, adapter_out_p);
                barrier();
                append_res_add(mix_p, adapter_out_p, mix_p);
                barrier();
            }
            mixer_in = mix_p;
        }

        if (vl.kind == 'M') {
            const bf16* v_ptr = nullptr;
            const bf16* k_ptr = nullptr;
            const bf16* q_ptr = nullptr;
            const bf16* z_ptr = nullptr;
            const bf16* a_ptr = nullptr;
            const bf16* b_ptr = nullptr;
            if (lw.fused_gdp) {
                bf16* p1 = gdp_proj1_.data_as<bf16>();
                bf16* p2 = gdp_proj2_.data_as<bf16>();
                append_mlx(lw.gdp_qkv, mixer_in, p1);
                barrier();
                append_mlx(lw.gdp_zab, mixer_in, p2);
                barrier();
                v_ptr = p1;
                k_ptr = p1 + gdp_v_dim;
                q_ptr = p1 + gdp_v_dim + gdp_k_dim;
                z_ptr = p2;
                a_ptr = p2 + vd_;
                b_ptr = p2 + vd_ + hv_;
            } else {
                bf16* pv = gdp_v_.data_as<bf16>();
                bf16* pk = gdp_k_.data_as<bf16>();
                bf16* pq = gdp_q_.data_as<bf16>();
                bf16* pz = gdp_z_.data_as<bf16>();
                bf16* pa = gdp_a_.data_as<bf16>();
                bf16* pb = gdp_b_.data_as<bf16>();
                append_mlx(lw.v_proj, mixer_in, pv);
                barrier();
                append_mlx(lw.k_proj, mixer_in, pk);
                barrier();
                append_mlx(lw.q_proj, mixer_in, pq);
                barrier();
                append_mlx(lw.z_proj, mixer_in, pz);
                barrier();
                append_mlx(lw.a_proj, mixer_in, pa);
                barrier();
                append_mlx(lw.b_proj, mixer_in, pb);
                barrier();
                v_ptr = pv;
                k_ptr = pk;
                q_ptr = pq;
                z_ptr = pz;
                a_ptr = pa;
                b_ptr = pb;
            }
            bf16* const conv_out_p = conv_out_.data_as<bf16>();
            bf16* const qkn_p = qkn_.data_as<bf16>();
            bf16* const gdp_o_p = gdp_o_.data_as<bf16>();
            bf16* const gdp_n_p = gdp_n_.data_as<bf16>();
            ops::append_dory2_gdp_conv1d_silu_l0(
                actx, cl, v_ptr, k_ptr, q_ptr, lw.conv_w.data_as<bf16>(),
                ls.conv_state.data_as<bf16>(), conv_out_p, gdp_v_dim, gdp_k_dim, kd_, K);
            count_kernel();
            barrier();
            ops::append_dory2_gdp_norm_qk_l0(actx, cl, conv_out_p, qkn_p, m_, gdp_v_dim,
                                             gdp_k_dim, kd_, hk_, dk_);
            count_kernel();
            barrier();
            ops::append_dory2_gdp_scan_l0(
                actx, cl, qkn_p, conv_out_p, a_ptr, b_ptr, lw.a_log.data_as<bf16>(),
                lw.dt_bias.data_as<bf16>(), ls.ssm_state.data_as<float>(), gdp_o_p, 1);
            count_kernel();
            barrier();
            ops::append_dory2_gdp_gate_norm_l0(actx, cl, gdp_o_p, z_ptr,
                                               lw.gdp_norm.data_as<bf16>(), gdp_n_p, hk_,
                                               group_dim, eps);
            count_kernel();
            barrier();
            append_mlx(lw.out_proj, gdp_n_p, u_p);
            barrier();
        } else if (vl.kind == '*') {
            auto& kvls = session.vlayers_[static_cast<size_t>(vl.kv_alias)];
            bf16* q_ptr = q_.data_as<bf16>();
            bf16* k_ptr = k_.data_as<bf16>();
            bf16* v_ptr = v_.data_as<bf16>();
            if (lw.fused_attn) {
                bf16* ap = attn_qkv_.data_as<bf16>();
                append_mlx(lw.attn_qkv, mixer_in, ap);
                barrier();
                q_ptr = ap;
                k_ptr = ap + q_dim;
                v_ptr = ap + q_dim + kv_dim;
            } else {
                append_mlx(lw.aq_proj, mixer_in, q_ptr);
                barrier();
                append_mlx(lw.ak_proj, mixer_in, k_ptr);
                barrier();
                append_mlx(lw.av_proj, mixer_in, v_ptr);
                barrier();
            }
            ops::append_dory2_kv_write_l0(
                actx, cl, k_ptr, v_ptr, kvls.k_cache.data_as<bf16>(),
                kvls.v_cache.data_as<bf16>(), plan->d_ctrl, nkv, hd, max_seq_len_);
            count_kernel();
            barrier();
            bf16* const attn_out_p = attn_out_.data_as<bf16>();
            auto q_v = make_2d(q_ptr, 1, q_dim);
            auto k_v = make_3d(kvls.k_cache.data(), nkv, max_seq_len_, hd);
            auto v_v = make_3d(kvls.v_cache.data(), nkv, max_seq_len_, hd);
            auto o_v = make_2d(attn_out_p, 1, q_dim);
            aurex::l0::append_sdpa_decode_bf16_ctrl_l0(actx, cl, q_v, k_v, v_v, o_v,
                                                           plan->d_ctrl, nh, nkv,
                                                           max_seq_len_, 0.0f);
            count_kernel();
            barrier();
            append_mlx(lw.ao_proj, attn_out_p, u_p);
            barrier();
        } else {
            bf16* const mlp_up_p = mlp_up_.data_as<bf16>();
            bf16* const mlp_act_p = mlp_act_.data_as<bf16>();
            append_mlx(lw.up_proj, mixer_in, mlp_up_p);
            barrier();
            ops::append_dory2_relu2_l0(actx, cl, mlp_up_p, mlp_act_p,
                                       cfg_.intermediate_size);
            count_kernel();
            barrier();
            append_mlx(lw.down_proj, mlp_act_p, u_p);
            barrier();
        }

        if (vl.has_cond) {
            ops::append_dory2_gate_residual_l0(
                actx, cl, h_p, u_p, lw.vecs.gate[ci].data_as<bf16>(), D);
            count_kernel();
        } else {
            append_res_add(h_p, u_p, h_p);
        }
        barrier();
    };

    // 14 input layers.
    for (int il = 0; il < n_input_; ++il) append_layer(il);

    // Save input_h and initialize the looped state.
    ops::append_dory2_copy_l0(actx, cl, h_p, input_h_p, D);
    count_kernel();
    barrier();
    ops::append_dory2_copy_l0(actx, cl, h_p, state_p, D);
    count_kernel();
    barrier();

    // Looped recurrent block with loop seam conditioning.
    for (int k = 0; k < loops_; ++k) {
        ops::append_dory2_add_l0(actx, cl, state_p, input_h_p, loop_in_p, D);
        count_kernel();
        barrier();
        if (k > 0) {
            const size_t roff = static_cast<size_t>(k) * static_cast<size_t>(D);
            append_rms(loop_in_p, seam_entry_norm_, norm_p);
            barrier();
            ops::append_dory2_entry_mix_l0(
                actx, cl, norm_p, input_h_p,
                seam_entry_gamma_.data_as<bf16>() + roff,
                seam_entry_beta_.data_as<bf16>() + roff,
                seam_input_mix_.data_as<bf16>() + roff, h_p, D, cfg_.loop_input_mixing);
            count_kernel();
            barrier();
        } else {
            ops::append_dory2_copy_l0(actx, cl, loop_in_p, h_p, D);
            count_kernel();
            barrier();
        }
        for (int i = 0; i < n_recurrent_; ++i) {
            append_layer(n_input_ + k * n_recurrent_ + i);
        }
        append_mlx(state_proj_, loop_in_p, proj_out_p);
        barrier();
        ops::append_dory2_state_beta_bias_l0(actx, cl, proj_out_p,
                                             state_proj_.bias.data_as<bf16>(),
                                             state_alpha_f32_.data_as<float>(), beta_p, D);
        count_kernel();
        barrier();
        ops::append_dory2_state_update_l0(
            actx, cl, state_p, h_p, beta_p,
            seam_exit_gate_.data_as<bf16>() + static_cast<size_t>(k) * static_cast<size_t>(D),
            D);
        count_kernel();
        barrier();
    }
    ops::append_dory2_copy_l0(actx, cl, state_p, h_p, D);
    count_kernel();
    barrier();

    // 14 output layers.
    for (int i = 0; i < n_output_; ++i) {
        append_layer(n_input_ + loops_ * n_recurrent_ + i);
    }

    // Final norm + lm_head.
    append_rms(h_p, final_norm_, last_h_norm_.data_as<bf16>());
    barrier();
    append_mlx(lm_head_, last_h_norm_.data_as<bf16>(), logits_.data_as<bf16>());
    barrier();

    l0_check(zeCommandListAppendSignalEvent(cl, plan->events->event(0)), "append signal event");
    l0_check(zeCommandListClose(cl), "zeCommandListClose");
    return plan;
}

bool Dory2Backend::TryForwardL0Decode(Context& ctx, Session& session,
                                      const int* token_ids_device,
                                      const ForwardOptions& options, Tensor*& out_logits) {
    static const bool s_l0_enabled = aila::env::read_flag("AILA_DORY2_L0_GRAPH", true);
    if (!s_l0_enabled) return false;
    if (!options.need_logits) return false;
    if (session.l0_failed) return false;
    if (!IsL0DecodeEligible(ctx, session, options)) {
        session.l0_failed = true;
        return false;
    }
    const bool host_mode = options.host_token_ids != nullptr;
    const void* token_src_dev = host_mode ? nullptr : static_cast<const void*>(token_ids_device);
    if (!host_mode && !token_src_dev) return false;

    auto fp = BuildL0Fingerprint(session);
    Dory2L0DecodePlan* plan = session.l0_plan.get();
    const bool reuse = plan && plan->fingerprint == fp;
    if (!reuse) {
        ctx.synchronize();
        session.l0_plan.reset();
        try {
            auto built = BuildL0DecodePlan(ctx, session, host_mode, token_src_dev,
                                           std::move(fp));
            plan = built.get();
            session.l0_plan = std::move(built);
            AILA_LOG_INFO("[Dory2 L0] decode graph built: kernels=%d loops=%d kv=%s",
                          plan->num_kernels, loops_, last_loop_kv_ ? "last_loop" : "per_loop");
        } catch (const std::exception& e) {
            session.l0_failed = true;
            AILA_LOG_WARN("[Dory2 L0] decode graph disabled (%s); using eager path",
                             e.what());
            return false;
        }
    }

    // The SYCL queue may hold the caller's sampling kernel that produced the
    // token id; copy the 4-byte token id into plan->d_token and flush before
    // the native Level Zero compute queue runs.
    if (host_mode) {
        *plan->h_token = options.host_token_ids[0];
        ctx.queue().memcpy(plan->d_token, plan->h_token, sizeof(int32_t));
    } else {
        ctx.queue().memcpy(plan->d_token, token_src_dev, sizeof(int32_t));
    }
    ctx.synchronize();
    auto& actx = ctx.aurex();
    plan->h_ctrl->step = session.current_len_;
    plan->h_ctrl->seq_len = session.current_len_ + 1;
    plan->events->reset(0);
    ze_command_queue_handle_t cq = actx.ze_compute_queue();
    ze_command_list_handle_t cl = plan->cl;
    try {
        l0_check(zeCommandQueueExecuteCommandLists(cq, 1, &cl, nullptr), "execute decode graph");
        l0_check(zeEventHostSynchronize(plan->events->event(0), UINT64_MAX), "wait decode graph");
    } catch (const std::exception& e) {
        session.l0_failed = true;
        AILA_LOG_WARN("[Dory2 L0] replay failed (%s); using eager path", e.what());
        return false;
    }
    session.current_len_ += 1;
    if (ShouldCaptureBoundarySnapshot(options)) {
        CaptureSnapshot(ctx, session, session.current_len_);
    }
    out_logits = &logits_;
    return true;
}
