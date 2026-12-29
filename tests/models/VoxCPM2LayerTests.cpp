#include "core/Context.hpp"
#include "core/Tensor.hpp"
#include "ops/Ops.hpp"
#include "utils/SafeTensors.hpp"
#include "models/audio/voxcpm2/VoxCPM2DiT.hpp"
#include "models/audio/voxcpm2/VoxCPM2Layers.hpp"

#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

using bf16 = sycl::ext::oneapi::bfloat16;

namespace {

std::vector<float> read_f32(const std::string& path, size_t count) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open " + path);
  std::vector<float> out(count);
  f.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(count * sizeof(float)));
  if (!f) throw std::runtime_error("short read " + path);
  return out;
}

std::vector<float> to_host(Context& ctx, const Tensor& t, size_t count) {
  std::vector<bf16> raw(count);
  ctx.memcpy_d2h(raw.data(), t.data(), count * sizeof(bf16));
  std::vector<float> out(count);
  for (size_t i = 0; i < count; ++i) out[i] = static_cast<float>(raw[i]);
  return out;
}

struct Compare {
  double max_abs = 0;
  double rel_l2 = 0;
  double cosine = 0;
};

Compare compare(const std::vector<float>& a, const std::vector<float>& b) {
  Compare c;
  double dot = 0, aa = 0, bb = 0, err2 = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    const double d = static_cast<double>(a[i]) - b[i];
    c.max_abs = std::max(c.max_abs, std::abs(d));
    err2 += d * d;
    dot += static_cast<double>(a[i]) * b[i];
    aa += static_cast<double>(a[i]) * a[i];
    bb += static_cast<double>(b[i]) * b[i];
  }
  c.cosine = dot / std::sqrt(std::max(1e-30, aa * bb));
  c.rel_l2 = std::sqrt(err2 / std::max(1e-30, bb));
  return c;
}

} // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::cerr << "usage: VoxCPM2LayerTests <model_dir> <oracle_dir>\n";
    return 2;
  }
  const std::string model_dir = argv[1];
  const std::string oracle = argv[2];

  Context ctx;
  ModelWeights weights = LoadSafetensors(model_dir + "/model.safetensors", ctx);
  std::cerr << "loaded weights" << std::endl;

  std::vector<float> factors = {
      0.997799720026458f, 1.01465829599245f, 1.03496804049971f, 1.05942924605619f,
      1.08888150168135f, 1.12433013552115f, 1.16697710360607f, 1.21825680669273f,
      1.27987723542757f, 1.3538666751583f, 1.44262590399196f, 1.54898533585702f,
      1.67626582372206f, 1.82834076124929f, 2.00969560858762f, 2.22547892746976f,
      2.48153637965045f, 2.78441593455712f, 3.14132890963474f, 3.56004784477263f,
      4.04871938006638f, 4.61556954211513f, 5.26848194965498f, 6.0144385919704f,
      6.8588300492371f, 7.80466826350333f, 8.85176873151342f, 9.99600492938444f,
      11.2287661181816f, 12.5367575608348f, 13.9022577013878f, 15.303885189126f,
      16.7178376101158f, 18.1194650978539f, 19.4849652384069f, 20.7929566810601f,
      22.0257178698573f, 23.1699540677283f, 24.2170545357384f, 25.1628927500047f,
      26.0072842072713f, 26.7532408495868f, 27.4061532571266f, 27.9730034191754f,
      28.4616749544691f, 28.880393889607f, 29.2373068646846f, 29.5401864195913f,
      29.796243871772f, 30.0120271906541f, 30.1933820379925f, 30.3454569755197f,
      30.4727374633847f, 30.5790968952498f, 30.6678561240834f, 30.7418455638142f,
      30.803465992549f, 30.8547456956357f, 30.8973926637206f, 30.9328412975604f,
      30.9622935531856f, 30.986754758742f, 31.0070645032493f, 31.0239230792153f,
  };
  voxcpm2::MiniCPMConfig cfg;
  cfg.num_layers = 28;
  cfg.hidden_size = 2048;
  cfg.intermediate_size = 6144;
  cfg.num_heads = 16;
  cfg.num_kv_heads = 2;
  cfg.head_dim = 128;
  cfg.rms_eps = 1e-5f;
  cfg.rope_theta = 10000.0f;
  cfg.use_rope = true;
  cfg.use_mup = false;
  cfg.scale_depth = 1.4f;
  cfg.rope_factors = factors;

  voxcpm2::MiniCPM base;
  base.init(ctx, weights, "base_lm", cfg, true);
  voxcpm2::KVCaches caches;
  base.init_caches(ctx, caches, 8192);

  const std::vector<int> ids = {59320, 59496, 59495, 66, 101};
  Tensor ids_dev = Tensor::allocate(ctx, {static_cast<int64_t>(ids.size())}, aila::DType::s32);
  ctx.memcpy_h2d(ids_dev.data(), ids.data(), ids.size() * sizeof(int32_t));
  Tensor emb = Tensor::allocate(ctx, {static_cast<int64_t>(ids.size()), 2048});
  ops::embedding_lookup(ctx, *base.embed_weight(), ids_dev.data_as<int>(),
                        static_cast<int>(ids.size()), emb, 2048);
  ctx.synchronize();
  std::cerr << "embedding synced" << std::endl;

  auto expected_emb = read_f32(oracle + "/base_prefill.inputs_embeds_00.bin", ids.size() * 2048);
  auto got_emb = to_host(ctx, emb, ids.size() * 2048);
  auto c_emb = compare(got_emb, expected_emb);
  std::cout << "embedding: max_abs=" << c_emb.max_abs << " rel_l2=" << c_emb.rel_l2
            << " cosine=" << c_emb.cosine << std::endl;

  Tensor out = Tensor::allocate(ctx, {static_cast<int64_t>(ids.size()), 2048});
  base.prefill(ctx, emb, static_cast<int>(ids.size()), caches, out);
  ctx.synchronize();
  auto got = to_host(ctx, out, ids.size() * 2048);
  auto expected = read_f32(oracle + "/base_prefill.out0_00.bin", ids.size() * 2048);
  auto c = compare(got, expected);
  std::cout << "base_prefill: max_abs=" << c.max_abs << " rel_l2=" << c.rel_l2
            << " cosine=" << c.cosine << std::endl;

  voxcpm2::MiniCPMConfig dit_cfg = cfg;
  dit_cfg.num_layers = 12;
  dit_cfg.hidden_size = 1024;
  dit_cfg.intermediate_size = 4096;
  dit_cfg.num_heads = 16;
  dit_cfg.num_kv_heads = 2;
  dit_cfg.head_dim = 128;
  voxcpm2::VoxCPMLocDiT dit;
  dit.init(ctx, weights, dit_cfg);
  ctx.synchronize();
  std::cerr << "dit init" << std::endl;
  auto host_mu = read_f32(oracle + "/dit_euler.mu_00.bin", 2048);
  std::cerr << "read mu" << std::endl;
  auto host_cond = read_f32(oracle + "/dit.cond_00.bin", 64 * 4);
  std::cerr << "read cond" << std::endl;
  auto host_noise = read_f32(oracle + "/dit_euler.x_00.bin", 64 * 4);
  std::cerr << "read noise" << std::endl;
  std::vector<bf16> bf;
  auto upload = [&](const std::vector<float>& src, Tensor& dst) {
    bf.resize(src.size());
    for (size_t i = 0; i < src.size(); ++i) bf[i] = bf16(src[i]);
    ctx.memcpy_h2d(dst.data(), bf.data(), bf.size() * sizeof(bf16));
  };
  Tensor mu = Tensor::allocate(ctx, {2048});
  Tensor cond = Tensor::allocate(ctx, {64, 4});
  Tensor noise = Tensor::allocate(ctx, {64, 4});
  Tensor dit_out = Tensor::allocate(ctx, {64, 4});
  upload(host_mu, mu);
  std::cerr << "uploaded mu" << std::endl;
  upload(host_cond, cond);
  std::cerr << "uploaded cond" << std::endl;
  upload(host_noise, noise);
  std::cerr << "dit inputs uploaded" << std::endl;
  dit.sample(ctx, mu, cond, noise, dit_out);
  ctx.synchronize();
  std::cerr << "dit sampled" << std::endl;
  auto got_dit = to_host(ctx, dit_out, 64 * 4);
  auto exp_dit = read_f32(oracle + "/dit.out_00.bin", 64 * 4);
  auto cd = compare(got_dit, exp_dit);
  std::cout << "dit: max_abs=" << cd.max_abs << " rel_l2=" << cd.rel_l2
            << " cosine=" << cd.cosine << std::endl;
  auto host_tt = to_host(ctx, dit.time_table(), 11 * 1024);
  auto exp_tt = read_f32(oracle + "/../dit_debug/time_table_steps2_10.bin", 9 * 1024);
  std::vector<float> ours_tt(9 * 1024);
  std::copy(host_tt.begin() + 1 * 1024, host_tt.begin() + 10 * 1024, ours_tt.begin());
  auto ctt = compare(ours_tt, exp_tt);
  std::cout << "dit time table: max_abs=" << ctt.max_abs << " rel_l2=" << ctt.rel_l2
            << " cosine=" << ctt.cosine << std::endl;

  auto host_first_x = read_f32(oracle + "/../dit_debug/first_x.bin", 64 * 4);
  auto host_first_mu = read_f32(oracle + "/../dit_debug/first_mu.bin", 2048);
  auto host_first_cond = read_f32(oracle + "/../dit_debug/first_cond.bin", 64 * 4);
  auto host_first_out = read_f32(oracle + "/../dit_debug/first_out.bin", 64 * 4);
  Tensor f_x = Tensor::allocate(ctx, {64, 4});
  Tensor f_mu = Tensor::allocate(ctx, {2048});
  Tensor f_cond = Tensor::allocate(ctx, {64, 4});
  Tensor f_out = Tensor::allocate(ctx, {64, 4});
  upload(host_first_x, f_x);
  upload(host_first_mu, f_mu);
  upload(host_first_cond, f_cond);
  dit.estimate(ctx, f_mu, f_cond, f_x, 1, f_out);
  ctx.synchronize();
  auto got_est = to_host(ctx, f_out, 64 * 4);
  auto cest = compare(got_est, host_first_out);
  std::cout << "dit first estimate: max_abs=" << cest.max_abs
            << " rel_l2=" << cest.rel_l2 << " cosine=" << cest.cosine << std::endl;
  return (c.cosine > 0.995 && c.rel_l2 < 0.03 &&
          cd.cosine > 0.995 && cd.rel_l2 < 0.03 &&
          ctt.cosine > 0.99 && cest.cosine > 0.995) ? 0 : 1;
}
