#include "core/Context.hpp"
#include "models/audio/voxcpm2/VoxCPM2Engine.hpp"

#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace {

std::vector<float> read_f32(const std::string& path, size_t count) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open " + path);
  std::vector<float> out(count);
  f.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(count * sizeof(float)));
  if (!f) throw std::runtime_error("short read " + path);
  return out;
}

double print_compare(const char* name, const std::vector<float>& got,
                     const std::vector<float>& exp) {
  double dot = 0, aa = 0, bb = 0, err2 = 0, max_abs = 0;
  for (size_t i = 0; i < got.size(); ++i) {
    const double d = got[i] - exp[i];
    max_abs = std::max(max_abs, std::abs(d));
    err2 += d * d;
    dot += static_cast<double>(got[i]) * exp[i];
    aa += static_cast<double>(got[i]) * got[i];
    bb += static_cast<double>(exp[i]) * exp[i];
  }
  const double rel = std::sqrt(err2 / std::max(1e-30, bb));
  std::cout << name << ": max_abs=" << max_abs
            << " rel_l2=" << rel
            << " cosine=" << dot / std::sqrt(std::max(1e-30, aa * bb)) << std::endl;
  return rel;
}

} // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::cerr << "usage: VoxCPM2EngineTests <model_dir> <dump_dir>\n";
    return 2;
  }
  const std::string model_dir = argv[1];
  const std::string dump = argv[2];
  Context ctx;
  voxcpm2::Engine engine;
  std::string error;
  if (!engine.load(ctx, model_dir, &error)) {
    std::cerr << "load failed: " << error << std::endl;
    return 3;
  }
  std::cout << "dit_graph_ready=" << engine.dit_graph_ready() << std::endl;
  if (argc > 3) {
    const auto tokens = engine.encode_text(argv[3]);
    std::cout << "tokens:";
    for (int id : tokens) std::cout << " " << id;
    std::cout << std::endl;
    std::cout << "raw_tokens:";
    for (int id : tokens) std::cout << " [" << engine.tokenizer().raw_token(id) << "]";
    std::cout << std::endl;
    return 0;
  }
  const std::vector<int> ids = engine.encode_text("你好。");
  std::cout << "ids:";
  for (int id : ids) std::cout << " " << id;
  std::cout << std::endl;

  std::vector<std::vector<float>> noises;
  for (int i = 0; i < 4; ++i) {
    char name[128];
    std::snprintf(name, sizeof(name), "/dit_euler.x_%02d.bin", i);
    noises.push_back(read_f32(dump + name, 64 * 4));
  }
  std::vector<float> latent;
  int patches = 0;
  if (!engine.generate_zero_shot_latent(ctx, "你好。", 4, 2, noises, latent, patches, &error)) {
    std::cerr << "generation failed: " << error << std::endl;
    return 4;
  }
  std::cout << "patches=" << patches << " latent_floats=" << latent.size() << std::endl;
  auto expected = read_f32(dump + "/vae_decode.arg0_00.bin", 64 * 16);
  const double rel = print_compare("latent", latent, expected);
  std::vector<float> pcm;
  if (!engine.decode_latent(ctx, expected, 16, pcm, &error)) {
    std::cerr << "VAE decode failed: " << error << std::endl;
    return 5;
  }
  auto expected_pcm = read_f32(dump + "/final_wav.bin", 30720);
  const double rel_vae = print_compare("vae(oracle latent)", pcm, expected_pcm);
  std::vector<float> pcm2;
  if (!engine.decode_latent(ctx, latent, 16, pcm2, &error)) {
    std::cerr << "VAE decode generated failed: " << error << std::endl;
    return 6;
  }
  const double rel_full = print_compare("vae(engine latent)", pcm2, expected_pcm);
  const std::string enc_dir = std::string(argv[2]) + "/../vae_encode";
  std::cerr << "reading ref samples from " << enc_dir << std::endl;
  auto ref_samples = read_f32(enc_dir + "/ref_padded_16k.bin", 56320);
  std::cerr << "read ref samples" << std::endl;
  std::vector<float> ref_features;
  int ref_patches = 0;
  if (!engine.encode_reference(ctx, ref_samples, false, ref_features, ref_patches, &error)) {
    std::cerr << "reference encode failed: " << error << std::endl;
    return 7;
  }
  auto expected_ref_features = read_f32(enc_dir + "/ref_feat.bin", 22 * 4 * 64);
  const double rel_ref = print_compare("vae(reference encode)", ref_features, expected_ref_features);
  std::cout << "ref_patches=" << ref_patches << std::endl;

  std::vector<float> raw_reference(ref_samples.begin(), ref_samples.begin() + 56288);
  std::vector<std::vector<float>> ref_noises;
  for (int i = 0; i < 4; ++i) {
    char name[128];
    std::snprintf(name, sizeof(name), "/euler.x_%02d.bin", i);
    ref_noises.push_back(read_f32(std::string(argv[2]) + "/../ref_4patch" + name, 64 * 4));
  }
  std::vector<float> clone_latent;
  int clone_generated = 0, clone_context = 0;
  if (!engine.generate_clone_latent(
          ctx, "你好。", "好吧好吧……我会帮你的。", raw_reference, true, 4, 2,
          ref_noises, clone_latent, clone_generated, clone_context, &error)) {
    std::cerr << "reference generation failed: " << error << std::endl;
    return 8;
  }
  auto expected_clone_latent =
      read_f32(std::string(argv[2]) + "/../ref_4patch/vae_decode.arg0_00.bin", 64 * 28);
  const double rel_clone_latent =
      print_compare("clone latent", clone_latent, expected_clone_latent);
  std::cout << "clone generated=" << clone_generated << " context=" << clone_context << std::endl;
  std::vector<float> clone_pcm;
  if (!engine.decode_latent(ctx, clone_latent, 28, clone_pcm, &error)) {
    std::cerr << "reference VAE decode failed: " << error << std::endl;
    return 9;
  }
  std::vector<float> trimmed(clone_pcm.begin() + 3 * 7680, clone_pcm.end());
  auto expected_clone_pcm = read_f32(std::string(argv[2]) + "/../ref_4patch/final_wav.bin", 30720);
  const double rel_clone_pcm = print_compare("clone pcm", trimmed, expected_clone_pcm);
  voxcpm2::Engine::SynthesisOptions plain_options;
  plain_options.seed = 42;
  std::vector<float> plain_pcm, stream_pcm;
  int plain_patches = 0, stream_patches = 0;
  std::string stream_error;
  const bool plain_ok = engine.synthesize(ctx, "你好。", "", "", "",
                                          plain_options, plain_pcm,
                                          &plain_patches, &stream_error);
  auto stream_options = plain_options;
  std::vector<float> streamed_chunks;
  stream_options.on_audio = [&](const float* samples, int count) {
    if (count > 0) streamed_chunks.insert(streamed_chunks.end(), samples, samples + count);
  };
  const bool stream_ok = plain_ok && engine.synthesize(
      ctx, "你好。", "", "", "", stream_options, stream_pcm,
      &stream_patches, &stream_error);
  bool stream_match = stream_ok && plain_patches == stream_patches &&
                      !plain_pcm.empty() && streamed_chunks.size() == plain_pcm.size();
  float stream_max_abs = 0.0f;
  if (stream_match) {
    for (size_t i = 0; i < plain_pcm.size(); ++i) {
      stream_max_abs = std::max(stream_max_abs,
                                std::fabs(plain_pcm[i] - streamed_chunks[i]));
    }
    stream_match = stream_max_abs < 1e-3f;
  }
  std::cout << "stream: plain_patches=" << plain_patches
            << " stream_patches=" << stream_patches
            << " samples=" << streamed_chunks.size()
            << " max_abs=" << stream_max_abs
            << " match=" << (stream_match ? 1 : 0) << std::endl;
  const bool ok = latent.size() == expected.size() && rel < 0.05 &&
                  rel_vae < 0.05 && rel_full < 0.15 && ref_patches == 22 &&
                  rel_ref < 0.03 && clone_generated == 4 && clone_context == 3 &&
                  rel_clone_latent < 0.05 && rel_clone_pcm < 0.15 && stream_match;
  return ok ? 0 : 1;
}
