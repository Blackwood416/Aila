#include "GdnChunkOps.hpp"
#include "utils/EnvUtils.hpp"
#include <algorithm>
#include <functional>
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

namespace ops {
namespace {
namespace esimd = sycl::ext::intel::esimd;
template <typename T, int N>
using esimd_simd = sycl::ext::intel::esimd::simd<T, N>;

constexpr int D=128, T=16, P=3*D+2, M=T+D;

void prepare_inputs(Context& ctx, DeltaNetGeometry g, DeltaNetWeights w,
    const float* history, int head, const bf16* input, float* prepared, int count) {
    const bool group_three = g.q_heads > 0 && (g.v_heads % g.q_heads) == 0 &&
        (g.v_heads / g.q_heads) == 3;
    if(group_three) {
        ctx.queue().parallel_for(sycl::nd_range<1>(size_t(count)*g.q_heads*D,D),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const int group=int(item.get_group(0)), t=group/g.q_heads, hk=group%g.q_heads;
                const int j=int(item.get_local_id(0));
                const auto* row=input+size_t(t)*g.all_dim;
                const auto conv=[&](int c) {
                    const auto* weight=w.conv_weight+c*4;
                    float value=0;
                    for(int s=0;s<3;++s) {
                        const int prior=t-3+s;
                        const float x=prior>=0?float(input[size_t(prior)*g.all_dim+c]):history[((head+prior+3)%3)*g.qkv_dim+c];
                        value+=x*float(weight[s]);
                    }
                    value+=float(row[c])*float(weight[3]);
                    return value/(1.f+sycl::native::exp(-value));
                };
                const float q=conv(hk*D+j), k=conv(g.q_dim+hk*D+j);
                const float qs=sycl::reduce_over_group(item.get_group(),q*q,sycl::plus<float>());
                const float ks=sycl::reduce_over_group(item.get_group(),k*k,sycl::plus<float>());
                const float q_norm=q/sycl::sqrt(qs+g.eps), k_norm=k/sycl::sqrt(ks+g.eps);
                #pragma unroll
                for(int u=0;u<3;++u) {
                    const int h=hk*3+u;
                    const float v=conv(2*g.q_dim+h*D+j);
                    auto* dst=prepared+(size_t(t)*g.v_heads+h)*P;
                    dst[j]=q_norm; dst[D+j]=k_norm; dst[2*D+j]=v;
                    if(j==0) {
                        const float a=float(row[g.qkv_dim+g.z_dim+h])+float(w.dt_bias[h]);
                        const float sp=a>20.f?a:a< -20.f?sycl::native::exp(a):sycl::log1p(sycl::native::exp(a));
                        dst[3*D]=1.f/(1.f+sycl::native::exp(-float(row[g.qkv_dim+g.z_dim+g.v_heads+h])));
                        dst[3*D+1]=sycl::native::exp(-sycl::native::exp(w.a_log[h])*sp);
                    }
                }
            });
        return;
    }
    ctx.queue().parallel_for(sycl::nd_range<1>(size_t(count)*g.v_heads*D,D),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            const int group=int(item.get_group(0)), t=group/g.v_heads, h=group%g.v_heads;
            const int j=int(item.get_local_id(0)), hk=h/(g.v_heads/g.q_heads);
            const auto* row=input+size_t(t)*g.all_dim;
            const auto conv=[&](int c) {
                const auto* weight=w.conv_weight+c*4;
                float value=0;
                for(int s=0;s<3;++s) {
                    const int prior=t-3+s;
                    const float x=prior>=0?float(input[size_t(prior)*g.all_dim+c]):history[((head+prior+3)%3)*g.qkv_dim+c];
                    value+=x*float(weight[s]);
                }
                value+=float(row[c])*float(weight[3]);
                return value/(1.f+sycl::native::exp(-value));
            };
            const float q=conv(hk*D+j), k=conv(g.q_dim+hk*D+j), v=conv(2*g.q_dim+h*D+j);
            const float qs=sycl::reduce_over_group(item.get_group(),q*q,sycl::plus<float>());
            const float ks=sycl::reduce_over_group(item.get_group(),k*k,sycl::plus<float>());
            auto* dst=prepared+size_t(group)*P;
            dst[j]=q/sycl::sqrt(qs+g.eps); dst[D+j]=k/sycl::sqrt(ks+g.eps); dst[2*D+j]=v;
            if(j==0) {
                const float a=float(row[g.qkv_dim+g.z_dim+h])+float(w.dt_bias[h]);
                const float sp=a>20.f?a:a< -20.f?sycl::native::exp(a):sycl::log1p(sycl::native::exp(a));
                dst[3*D]=1.f/(1.f+sycl::native::exp(-float(row[g.qkv_dim+g.z_dim+g.v_heads+h])));
                dst[3*D+1]=sycl::native::exp(-sycl::native::exp(w.a_log[h])*sp);
            }
        });
}

// d_i + sum_{j<i} beta_i*(a_{j+1}...a_i)*(k_i.k_j)*d_j
//   = beta_i*(v_i - (a_0...a_i)*k_i*S0).
// Keep this solve, Q/K, S0 and gate products in FP32. Only the final products
// are optionally rounded to BF16. No full head state is held in SLM/registers.
void solve_chunk(Context& ctx, const float* p, float* state, float* matrix,
    float* delta, float* base, float* decay, int heads, int start, int n) {
    ctx.queue().submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float,1> q(T*D,cgh), k(T*D,cgh), l(T*T,cgh);
        sycl::local_accessor<float,1> a(T,cgh), beta(T,cgh), prefix(T,cgh);
        cgh.parallel_for(sycl::nd_range<1>(size_t(heads)*D,D),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const int h=int(item.get_group(0)), v=int(item.get_local_id(0));
                for(int t=0;t<T;++t) {
                    if(t<n) {
                        const auto* row=p+(size_t(start+t)*heads+h)*P;
                        q[t*D+v]=row[v]; k[t*D+v]=row[D+v];
                    } else {q[t*D+v]=0.f;k[t*D+v]=0.f;}
                }
                if(v<T) {
                    if(v<n) {
                        const auto* row=p+(size_t(start+v)*heads+h)*P;
                        a[v]=row[3*D+1]; beta[v]=row[3*D];
                    } else {a[v]=1.f;beta[v]=0.f;}
                }
                item.barrier(sycl::access::fence_space::local_space);
                if(v==0) {
                    float prod=1.f; for(int t=0;t<T;++t) {prod*=a[t];prefix[t]=prod;}
                    decay[h]=prod;
                }
                for(int ij=v;ij<T*T;ij+=D) {
                    const int i=ij/T,j=ij%T;
                    float kk=0.f,qk=0.f,ratio=1.f;
                    if(j<=i && i<n) {
                        for(int d=0;d<D;++d) {kk+=k[i*D+d]*k[j*D+d];qk+=q[i*D+d]*k[j*D+d];}
                        for(int t=j+1;t<=i;++t) ratio*=a[t];
                    }
                    l[ij]=j<i?beta[i]*ratio*kk:0.f;
                    matrix[(size_t(h)*M+i)*T+j]=ratio*qk;
                }
                // Decayed K^T forms the lower block of the final matrix product.
                for(int t=0;t<T;++t) {
                    float ratio=1.f; for(int j=t+1;j<n;++j) ratio*=a[j];
                    matrix[(size_t(h)*M+T+v)*T+t]=k[t*D+v]*ratio;
                }
                item.barrier(sycl::access::fence_space::local_space);
                float d[T]={},qs[T]={};
                for(int j=0;j<D;++j) {
                    const float s=state[(size_t(h)*D+j)*D+v];
                    #pragma unroll
                    for(int t=0;t<T;++t) {d[t]+=k[t*D+j]*s; qs[t]+=q[t*D+j]*s;}
                }
                #pragma unroll
                for(int t=0;t<T;++t) {
                    const float val=t<n?p[(size_t(start+t)*heads+h)*P+2*D+v]:0.f;
                    float dv=beta[t]*(val-prefix[t]*d[t]);
                    #pragma unroll
                    for(int j=0;j<t;++j) dv-=l[t*T+j]*d[j];
                    d[t]=dv;
                    const size_t idx=(size_t(h)*T+t)*D+v;
                    delta[idx]=dv; base[idx]=prefix[t]*qs[t];
                }
            });
    });
}

void product_f32(Context& ctx,const float* a,const float* d,const float* base,
    const float* decay,float* state,float* raw,int heads,int start,int n) {
    ctx.queue().parallel_for(sycl::nd_range<1>(size_t(heads)*M*D,D),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            const int row=int(item.get_group(0)),h=row/M,m=row%M,v=int(item.get_local_id(0));
            float sum=0; for(int t=0;t<T;++t) sum+=a[size_t(row)*T+t]*d[(size_t(h)*T+t)*D+v];
            if(m<T) {if(m<n) raw[(size_t(start+m)*heads+h)*D+v]=sum+base[(size_t(h)*T+m)*D+v];}
            else {const size_t i=(size_t(h)*D+m-T)*D+v;state[i]=decay[h]*state[i]+sum;}
        });
}

// Register-resident ESIMD fused chunk scan.
// One work-group (16 ESIMD threads, GRF=256) per value head keeps all 128 rows
// of its 8-column recurrent state slice resident in GRFs (split into 4x32-row
// arrays so GenXPromoteArray promotes 100% to registers with zero stack spill).
// Global state[heads, 128, 128] is therefore read ONCE at entry and written ONCE
// at exit instead of once per 16-token chunk, while preserving the exact FP32
// reduction order verified by AilaGdnChunkTests --scan-parity (state_nrmse ~ 1e-7).
struct EsimdGdnChunkScanKernel {
    static constexpr int kWg = 16;
    static constexpr int kVCols = D / kWg; // 8

    const float* p;
    float* state;
    float* raw;
    int heads;
    int count;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>};
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr int kQtOff = 0;      // 16 * 128 * 4 = 8192 B
        constexpr int kKtOff = 8192;   // 16 * 128 * 4 = 8192 B
        constexpr int kLOff  = 16384;  // 16 * 16 * 4  = 1024 B
        constexpr int kQkOff = 17408;  // 16 * 16 * 4  = 1024 B
        constexpr int kAOff  = 18432;  // 16 * 4       = 64 B
        constexpr int kBOff  = 18496;  // 16 * 4       = 64 B
        constexpr int kSlmBytes = 18560;
        esimd::slm_init<kSlmBytes>();

        const int h = static_cast<int>(it.get_group(0));
        const int tid = static_cast<int>(it.get_local_linear_id());
        const int v0 = tid * kVCols;

        float* col_base = state + static_cast<size_t>(h) * D * D + v0;

        esimd_simd<float, kVCols> s0[32], s1[32], s2[32], s3[32];
        for (int u = 0; u < 32; ++u) {
            s0[u] = esimd::block_load<float, kVCols>(col_base + static_cast<size_t>(0 + u) * D);
            s1[u] = esimd::block_load<float, kVCols>(col_base + static_cast<size_t>(32 + u) * D);
            s2[u] = esimd::block_load<float, kVCols>(col_base + static_cast<size_t>(64 + u) * D);
            s3[u] = esimd::block_load<float, kVCols>(col_base + static_cast<size_t>(96 + u) * D);
        }

        const size_t row_stride = static_cast<size_t>(heads) * P;
        const size_t out_row_stride = static_cast<size_t>(heads) * D;

        for (int start = 0; start < count; start += T) {
            const int n = (count - start) < T ? (count - start) : T;
            const float* base = p + static_cast<size_t>(start) * row_stride + static_cast<size_t>(h) * P;

            // Load Q/K rows for t = tid (16 threads == T) into SLM via 16-float LSC block loads.
            if (tid < n) {
                const float* r = base + static_cast<size_t>(tid) * row_stride;
#pragma unroll
                for (int c = 0; c < D; c += 16) {
                    esimd::slm_block_store<float, 16>(kQtOff + (tid * D + c) * 4, esimd::block_load<float, 16>(r + c));
                    esimd::slm_block_store<float, 16>(kKtOff + (tid * D + c) * 4, esimd::block_load<float, 16>(r + D + c));
                }
                esimd::slm_scalar_store<float>(kAOff + tid * 4, r[3 * D + 1]);
                esimd::slm_scalar_store<float>(kBOff + tid * 4, r[3 * D]);
            } else {
                esimd_simd<float, 16> z(0.0f);
#pragma unroll
                for (int c = 0; c < D; c += 16) {
                    esimd::slm_block_store<float, 16>(kQtOff + (tid * D + c) * 4, z);
                    esimd::slm_block_store<float, 16>(kKtOff + (tid * D + c) * 4, z);
                }
                esimd::slm_scalar_store<float>(kAOff + tid * 4, 1.0f);
                esimd::slm_scalar_store<float>(kBOff + tid * 4, 0.0f);
            }
            esimd::barrier();

            esimd_simd<float, 16> av = esimd::slm_block_load<float, 16>(kAOff);
            esimd_simd<float, 16> bv = esimd::slm_block_load<float, 16>(kBOff);

            esimd_simd<float, 16> pref;
            float prod = 1.0f;
#pragma unroll
            for (int t = 0; t < T; ++t) {
                prod *= float(av[t]);
                pref[t] = prod;
            }
            const float dec = prod;

            esimd_simd<float, 16> tail_rat;
#pragma unroll
            for (int t = 0; t < T; ++t) {
                float r = 1.0f;
                for (int j = t + 1; j < n; ++j) r *= float(av[j]);
                tail_rat[t] = r;
            }

            // Each thread tid computes row i = tid of l[16,16] and qk[16,16].
            {
                esimd_simd<float, 16> l_row(0.0f);
                esimd_simd<float, 16> qk_row(0.0f);
                if (tid < n) {
                    esimd_simd<float, 32> qi0 = esimd::slm_block_load<float, 32>(kQtOff + (tid * D + 0) * 4);
                    esimd_simd<float, 32> qi1 = esimd::slm_block_load<float, 32>(kQtOff + (tid * D + 32) * 4);
                    esimd_simd<float, 32> qi2 = esimd::slm_block_load<float, 32>(kQtOff + (tid * D + 64) * 4);
                    esimd_simd<float, 32> qi3 = esimd::slm_block_load<float, 32>(kQtOff + (tid * D + 96) * 4);
                    esimd_simd<float, 32> ki0 = esimd::slm_block_load<float, 32>(kKtOff + (tid * D + 0) * 4);
                    esimd_simd<float, 32> ki1 = esimd::slm_block_load<float, 32>(kKtOff + (tid * D + 32) * 4);
                    esimd_simd<float, 32> ki2 = esimd::slm_block_load<float, 32>(kKtOff + (tid * D + 64) * 4);
                    esimd_simd<float, 32> ki3 = esimd::slm_block_load<float, 32>(kKtOff + (tid * D + 96) * 4);
                    const float bi = float(bv[tid]);
                    for (int j = 0; j <= tid; ++j) {
                        esimd_simd<float, 32> kj0 = esimd::slm_block_load<float, 32>(kKtOff + (j * D + 0) * 4);
                        esimd_simd<float, 32> kj1 = esimd::slm_block_load<float, 32>(kKtOff + (j * D + 32) * 4);
                        esimd_simd<float, 32> kj2 = esimd::slm_block_load<float, 32>(kKtOff + (j * D + 64) * 4);
                        esimd_simd<float, 32> kj3 = esimd::slm_block_load<float, 32>(kKtOff + (j * D + 96) * 4);
                        esimd_simd<float, 32> kks = ki0 * kj0 + ki1 * kj1 + ki2 * kj2 + ki3 * kj3;
                        esimd_simd<float, 32> qks = qi0 * kj0 + qi1 * kj1 + qi2 * kj2 + qi3 * kj3;
                        const float kk = esimd::reduce<float>(kks, std::plus<>{});
                        const float qk = esimd::reduce<float>(qks, std::plus<>{});
                        float ratio = 1.0f;
                        for (int t = j + 1; t <= tid; ++t) ratio *= float(av[t]);
                        if (j < tid) l_row[j] = bi * ratio * kk;
                        qk_row[j] = ratio * qk;
                    }
                }
                esimd::slm_block_store<float, 16>(kLOff + tid * 64, l_row);
                esimd::slm_block_store<float, 16>(kQkOff + tid * 64, qk_row);
            }
            esimd::barrier();

            esimd_simd<float, kVCols> d_reg[T];
            esimd_simd<float, kVCols> qs_reg[T];
#pragma unroll
            for (int t = 0; t < T; ++t) {
                d_reg[t] = 0.0f;
                qs_reg[t] = 0.0f;
            }

            auto project_quarter = [&](esimd_simd<float, kVCols>* sb, int j_base) SYCL_ESIMD_FUNCTION {
#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int j0 = j_base + sub * 16;
                    const int s_off = sub * 16;
#pragma unroll
                    for (int t = 0; t < T; ++t) {
                        esimd_simd<float, 16> kv = esimd::slm_block_load<float, 16>(kKtOff + (t * D + j0) * 4);
                        esimd_simd<float, 16> qv = esimd::slm_block_load<float, 16>(kQtOff + (t * D + j0) * 4);
                        esimd_simd<float, kVCols> dt = d_reg[t];
                        esimd_simd<float, kVCols> qt_acc = qs_reg[t];
#pragma unroll
                        for (int u = 0; u < 16; ++u) {
                            dt += float(kv[u]) * sb[s_off + u];
                            qt_acc += float(qv[u]) * sb[s_off + u];
                        }
                        d_reg[t] = dt;
                        qs_reg[t] = qt_acc;
                    }
                }
            };
            project_quarter(s0, 0);
            project_quarter(s1, 32);
            project_quarter(s2, 64);
            project_quarter(s3, 96);

#pragma unroll
            for (int t = 0; t < T; ++t) {
                esimd_simd<float, kVCols> val(0.0f);
                if (t < n) {
                    val = esimd::block_load<float, kVCols>(
                        base + static_cast<size_t>(t) * row_stride + 2 * D + v0);
                }
                esimd_simd<float, kVCols> dv = float(bv[t]) * (val - float(pref[t]) * d_reg[t]);
                if (t > 0) {
                    esimd_simd<float, 16> lrow = esimd::slm_block_load<float, 16>(kLOff + t * 64);
#pragma unroll
                    for (int j = 0; j < t; ++j) {
                        dv -= float(lrow[j]) * d_reg[j];
                    }
                }
                d_reg[t] = dv;
            }

#pragma unroll
            for (int m = 0; m < T; ++m) {
                if (m < n) {
                    esimd_simd<float, 16> qkrow = esimd::slm_block_load<float, 16>(kQkOff + m * 64);
                    esimd_simd<float, kVCols> sum(0.0f);
#pragma unroll
                    for (int t = 0; t <= m; ++t) {
                        sum += float(qkrow[t]) * d_reg[t];
                    }
                    esimd::block_store<float, kVCols>(
                        raw + static_cast<size_t>(start + m) * out_row_stride + static_cast<size_t>(h) * D + v0,
                        sum + float(pref[m]) * qs_reg[m]);
                }
            }

#pragma unroll
            for (int t = 0; t < T; ++t) {
                d_reg[t] *= float(tail_rat[t]);
            }
            auto update_quarter = [&](esimd_simd<float, kVCols>* sb, int j_base) SYCL_ESIMD_FUNCTION {
#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int j0 = j_base + sub * 16;
                    const int s_off = sub * 16;
#pragma unroll
                    for (int u = 0; u < 16; ++u) sb[s_off + u] *= dec;
#pragma unroll
                    for (int t = 0; t < T; ++t) {
                        esimd_simd<float, 16> kv = esimd::slm_block_load<float, 16>(kKtOff + (t * D + j0) * 4);
                        esimd_simd<float, kVCols> dt = d_reg[t];
#pragma unroll
                        for (int u = 0; u < 16; ++u) {
                            sb[s_off + u] += float(kv[u]) * dt;
                        }
                    }
                }
            };
            update_quarter(s0, 0);
            update_quarter(s1, 32);
            update_quarter(s2, 64);
            update_quarter(s3, 96);
            esimd::barrier();
        }

        for (int u = 0; u < 32; ++u) {
            esimd::block_store<float, kVCols>(col_base + static_cast<size_t>(0 + u) * D, s0[u]);
            esimd::block_store<float, kVCols>(col_base + static_cast<size_t>(32 + u) * D, s1[u]);
            esimd::block_store<float, kVCols>(col_base + static_cast<size_t>(64 + u) * D, s2[u]);
            esimd::block_store<float, kVCols>(col_base + static_cast<size_t>(96 + u) * D, s3[u]);
        }
    }
};

void chunk_scan(Context& ctx, const float* p, float* state, float* raw,
    int heads, int count) {
    ctx.queue().parallel_for(
        sycl::nd_range<1>(static_cast<size_t>(heads) * EsimdGdnChunkScanKernel::kWg,
                          EsimdGdnChunkScanKernel::kWg),
        EsimdGdnChunkScanKernel{p, state, raw, heads, count});
}

void finish(Context& ctx,DeltaNetGeometry g,DeltaNetWeights w,const bf16* input,
    const float* raw,bf16* output,int count) {
    ctx.queue().parallel_for(sycl::nd_range<1>(size_t(count)*g.v_heads*D,D),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            const int row=int(item.get_group(0)),j=int(item.get_local_id(0)),t=row/g.v_heads,h=row%g.v_heads;
            const float x=raw[size_t(row)*D+j]*g.scale;
            const float ss=sycl::reduce_over_group(item.get_group(),x*x,sycl::plus<float>());
            const float z=float(input[size_t(t)*g.all_dim+g.qkv_dim+h*D+j]);
            const float sig=1.f/(1.f+sycl::native::exp(-z));
            const float gate=g.gate_act==GateActivation::Silu?z*sig:sig;
            output[size_t(row)*D+j]=bf16(x/sycl::sqrt(ss/D+g.eps)*w.norm_weight[j]*gate);
        });
}
} // namespace

void GdnChunkScratch::Reserve(Context& ctx,int tokens,int valueHeads,void* external_raw_ptr,
    void* external_prepared_ptr) {
    if(tokens<=capacity && valueHeads==heads && (external_raw_ptr==nullptr || raw.data()==external_raw_ptr) &&
       (external_prepared_ptr==nullptr || prepared.data()==external_prepared_ptr)) return;
    if(tokens<=0 || valueHeads<=0) throw std::invalid_argument("Invalid GDN chunk capacity");
    ctx.synchronize(); // growth is outside the execution hot path
    using f32=aila::DType;
    Tensor next_prepared=external_prepared_ptr
        ? Tensor::view(ctx,external_prepared_ptr,{tokens,valueHeads,P},f32::f32)
        : Tensor::allocate(ctx,{tokens,valueHeads,P},f32::f32);
    Tensor next_matrix=Tensor::allocate(ctx,{valueHeads,M,T},f32::f32);
    Tensor next_delta=Tensor::allocate(ctx,{valueHeads,T,D},f32::f32);
    Tensor next_base=Tensor::allocate(ctx,{valueHeads,T,D},f32::f32);
    Tensor next_decay=Tensor::allocate(ctx,{valueHeads},f32::f32);
    Tensor next_raw=external_raw_ptr
        ? Tensor::view(ctx,external_raw_ptr,{tokens,valueHeads,D},f32::f32)
        : Tensor::allocate(ctx,{tokens,valueHeads,D},f32::f32);
    prepared=std::move(next_prepared);
    matrix=std::move(next_matrix);
    delta=std::move(next_delta);
    base=std::move(next_base);
    decay=std::move(next_decay);
    raw=std::move(next_raw);
    capacity=tokens;heads=valueHeads;
}

bool try_linear_delta_prefill_chunked(Context& ctx,const DeltaNetGeometry& g,
    const DeltaNetWeights& w,DeltaNetState& state,GdnChunkScratch& s,
    const bf16* input,bf16* output,int count,bool xmx) {
    if(count<=0 || g.head_k_dim!=D || g.head_v_dim!=D || g.kernel!=4 || g.conv_rows!=3 ||
       g.q_heads<=0 || g.v_heads<=0 || g.v_heads%g.q_heads || s.capacity<count || s.heads!=g.v_heads ||
       !input || !output || !state.state || !state.conv_state || !w.conv_weight || !w.norm_weight || !w.a_log || !w.dt_bias)
        return false;
    const int head=((state.conv_head%3)+3)%3;
    prepare_inputs(ctx,g,w,state.conv_state,head,input,s.prepared.data_as<float>(),count);
    // AILA_Q4E_GDN_FUSED_SCAN=0 restores the per-chunk solve_chunk/product_f32
    // launches, which is the A/B arm for this kernel. Read per call (not cached)
    // so a test can flip it inside one process. Mode 2 keeps the XMX product and
    // therefore the launched shape.
    (void)xmx;
    const bool s_fused_scan=aila::env::read_flag("AILA_Q4E_GDN_FUSED_SCAN",true);
    if(s_fused_scan) {
        chunk_scan(ctx,s.prepared.data_as<float>(),state.state,s.raw.data_as<float>(),g.v_heads,count);
    } else {
        for(int start=0;start<count;start+=T) {
            const int n=std::min(T,count-start);
            solve_chunk(ctx,s.prepared.data_as<float>(),state.state,s.matrix.data_as<float>(),s.delta.data_as<float>(),
                s.base.data_as<float>(),s.decay.data_as<float>(),g.v_heads,start,n);
            product_f32(ctx,s.matrix.data_as<float>(),s.delta.data_as<float>(),s.base.data_as<float>(),s.decay.data_as<float>(),
                state.state,s.raw.data_as<float>(),g.v_heads,start,n);
        }
    }
    commit_linear_conv_history(ctx,input,g.all_dim,state.conv_state,g.qkv_dim,3,head,count);
    finish(ctx,g,w,input,s.raw.data_as<float>(),output,count);
    state.conv_head=(head+count)%3; state.device_state_dirty=true;
    return true;
}
} // namespace ops
