#pragma once

#include <aurex/context.hpp>
#include <aurex/types.hpp>
#include <level_zero/ze_api.h>
#include <sycl/sycl.hpp>

#include <cstdint>

namespace ops {

using bf16 = sycl::ext::oneapi::bfloat16;

// Native Level Zero Regular Command List emitters for the Dory 2.0 4B
// single-token decode path. Each helper appends exactly one kernel launch to
// `cl`; callers insert explicit barriers.

void append_dory2_embed_l0(aurex::Context& actx, ze_command_list_handle_t cl,
                           const bf16* table, const int32_t* token_id, bf16* out,
                           int hidden);

void append_dory2_film_l0(aurex::Context& actx, ze_command_list_handle_t cl,
                          const bf16* x, const bf16* gamma, const bf16* beta, bf16* out,
                          int dim);

void append_dory2_entry_mix_l0(aurex::Context& actx, ze_command_list_handle_t cl,
                               const bf16* normed, const bf16* input_h, const bf16* gamma,
                               const bf16* beta, const bf16* mix, bf16* out, int dim,
                               bool has_mix);

void append_dory2_mul_vec_l0(aurex::Context& actx, ze_command_list_handle_t cl,
                             const bf16* x, const bf16* vec, bf16* out, int dim);

void append_dory2_add_l0(aurex::Context& actx, ze_command_list_handle_t cl,
                         const bf16* a, const bf16* b, bf16* out, int n);

void append_dory2_copy_l0(aurex::Context& actx, ze_command_list_handle_t cl,
                          const bf16* src, bf16* dst, int n);

void append_dory2_state_beta_bias_l0(aurex::Context& actx, ze_command_list_handle_t cl,
                                     const bf16* proj, const bf16* bias,
                                     const float* alpha_f32, bf16* beta_out, int dim);

void append_dory2_state_update_l0(aurex::Context& actx, ze_command_list_handle_t cl,
                                  bf16* state, const bf16* h, const bf16* beta,
                                  const bf16* exit_gate, int dim);

void append_dory2_gate_residual_l0(aurex::Context& actx, ze_command_list_handle_t cl,
                                   bf16* h, const bf16* u, const bf16* gate, int dim);

void append_dory2_relu2_l0(aurex::Context& actx, ze_command_list_handle_t cl,
                           const bf16* x, bf16* out, int n);

void append_dory2_gdp_conv1d_silu_l0(aurex::Context& actx, ze_command_list_handle_t cl,
                                     const bf16* v, const bf16* k, const bf16* q,
                                     const bf16* conv_w, bf16* conv_state, bf16* conv_out,
                                     int vdim, int kdim, int qdim, int kernel);

void append_dory2_gdp_norm_qk_l0(aurex::Context& actx, ze_command_list_handle_t cl,
                                 const bf16* conv_out, bf16* qkn, int m, int vdim,
                                 int kdim, int qdim, int hk, int dk);

void append_dory2_gdp_scan_l0(aurex::Context& actx, ze_command_list_handle_t cl,
                              const bf16* qkn, const bf16* conv_out, const bf16* a_out,
                              const bf16* b_out, const bf16* a_log, const bf16* dt_bias,
                              float* state_f32, bf16* out, int tokens);

void append_dory2_gdp_gate_norm_l0(aurex::Context& actx, ze_command_list_handle_t cl,
                                   const bf16* scan_out, const bf16* z, const bf16* norm_w,
                                   bf16* out, int groups, int group_dim, float eps);

void append_dory2_kv_write_l0(aurex::Context& actx, ze_command_list_handle_t cl,
                              const bf16* k_src, const bf16* v_src, bf16* k_cache,
                              bf16* v_cache, const aurex::GraphControl* d_ctrl, int nkv,
                              int head_dim, int max_seq_len);

}  // namespace ops
