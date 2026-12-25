#include "core/Context.hpp"
#include "audio/AudioPreprocessor.hpp"
#include "ops/Bnb4BitLinear.hpp"
#include "voxcpm2/VoxCPM2Engine.hpp"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <shellapi.h>
#endif

namespace {

#ifdef _WIN32
std::string utf8_from_wide(const wchar_t* wide) {
  if (!wide) return {};
  const int n = WideCharToMultiByte(CP_UTF8, 0, wide, -1, nullptr, 0, nullptr, nullptr);
  if (n <= 1) return {};
  std::string out(static_cast<size_t>(n - 1), '\0');
  WideCharToMultiByte(CP_UTF8, 0, wide, -1, out.data(), n, nullptr, nullptr);
  return out;
}
#endif

std::string read_text_file(const std::filesystem::path& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) return {};
  std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  if (text.size() >= 3 && static_cast<unsigned char>(text[0]) == 0xEF &&
      static_cast<unsigned char>(text[1]) == 0xBB &&
      static_cast<unsigned char>(text[2]) == 0xBF) {
    text.erase(0, 3);
  }
  while (!text.empty() && (text.back() == '\r' || text.back() == '\n' || text.back() == ' ')) {
    text.pop_back();
  }
  return text;
}

} // namespace

int main(int argc, char** argv) {
  std::vector<std::string> args;
#ifdef _WIN32
  int wide_argc = 0;
  LPWSTR* wide_argv = CommandLineToArgvW(GetCommandLineW(), &wide_argc);
  if (!wide_argv) return 2;
  for (int i = 0; i < wide_argc; ++i) args.push_back(utf8_from_wide(wide_argv[i]));
  LocalFree(wide_argv);
#else
  for (int i = 0; i < argc; ++i) args.emplace_back(argv[i]);
#endif
  std::string model_dir, text, out_path, reference, ref_text, control;
  uint64_t seed = 42;
  int repeat = 1;
  for (size_t i = 1; i < args.size(); ++i) {
    const std::string arg = args[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= args.size()) throw std::runtime_error("missing value for " + arg);
      return args[++i];
    };
    if (arg == "--model-dir") model_dir = next();
    else if (arg == "--text") text = next();
    else if (arg == "--out") out_path = next();
    else if (arg == "--ref") reference = next();
    else if (arg == "--ref-text") ref_text = next();
    else if (arg == "--control") control = next();
    else if (arg == "--seed") seed = std::stoull(next());
    else if (arg == "--repeat") repeat = std::stoi(next());
    else {
      std::cerr << "unknown argument: " << arg << "\n";
      return 2;
    }
  }
  if (model_dir.empty() || text.empty() || out_path.empty()) {
    std::cerr << "usage: voxcpm2_tts --model-dir DIR --text TEXT --out FILE.wav "
                 "[--ref WAV] [--ref-text TEXT] [--control TEXT] [--seed N] [--repeat N]\n";
    return 2;
  }
  try {
    if (!reference.empty() && ref_text.empty()) {
      const std::filesystem::path rp = std::filesystem::u8path(reference);
      ref_text = read_text_file(rp.parent_path() / (rp.stem().wstring() + L".txt"));
    }
    const auto load_start = std::chrono::steady_clock::now();
    Context ctx;
    voxcpm2::Engine engine;
    std::string error;
    if (!engine.load(ctx, model_dir, &error)) {
      std::cerr << "load failed: " << error << "\n";
      return 3;
    }
    const double load_s = std::chrono::duration<double>(
                              std::chrono::steady_clock::now() - load_start)
                              .count();
    std::cerr << "loaded in " << load_s << "s\n";

    std::vector<float> pcm;
    int patches = 0;
    for (int run = 0; run < repeat; ++run) {
      const auto synth_start = std::chrono::steady_clock::now();
      if (!engine.synthesize(ctx, text, reference, ref_text, control, seed,
                             pcm, &patches, &error)) {
        std::cerr << "synthesis failed: " << error << "\n";
        return 4;
      }
      const double synth_s = std::chrono::duration<double>(
                                 std::chrono::steady_clock::now() - synth_start)
                                 .count();
      const double audio_s = static_cast<double>(pcm.size()) / 48000.0;
      std::cout << "run=" << run << " patches=" << patches
                << " audio_s=" << audio_s << " synth_s=" << synth_s
                << " rtf=" << (audio_s > 0 ? synth_s / audio_s : 0.0)
                << " peak_vram_bytes=" << ctx.peak_allocated_bytes() << std::endl;
    }
    if (!save_wav(out_path, pcm, 48000)) {
      std::cerr << "failed to write " << out_path << "\n";
      return 5;
    }
    const auto stats = Bnb4BitLinear::get_prefill_dispatch_stats();
    std::cout << "nf4_dispatch fused_gemm=" << stats.fused_gemm
              << " on_demand_dequant=" << stats.on_demand_dequant
              << " sync_wait=" << stats.sync_wait
              << " direct_io=" << stats.direct_io << std::endl;
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "fatal: " << e.what() << "\n";
    return 1;
  }
}
