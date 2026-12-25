#include "VoxCPM2Engine.hpp"

#include "audio/AudioPreprocessor.hpp"
#include "ops/Ops.hpp"
#include "utils/Sha256.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <random>
#include <chrono>
#include <cstdlib>
#include <stdexcept>

using bf16 = sycl::ext::oneapi::bfloat16;

namespace voxcpm2 {

namespace {

std::vector<float> voxcpm_rope_factors() {
  return {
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
}

} // namespace

namespace {

bool decode_utf8(const std::string& s, size_t pos, uint32_t& cp, size_t& len) {
  const unsigned char c = static_cast<unsigned char>(s[pos]);
  if (c < 0x80) { cp = c; len = 1; return true; }
  if ((c & 0xE0) == 0xC0) { len = 2; cp = c & 0x1F; }
  else if ((c & 0xF0) == 0xE0) { len = 3; cp = c & 0x0F; }
  else if ((c & 0xF8) == 0xF0) { len = 4; cp = c & 0x07; }
  else return false;
  if (pos + len > s.size()) return false;
  for (size_t i = 1; i < len; ++i) {
    const unsigned char d = static_cast<unsigned char>(s[pos + i]);
    if ((d & 0xC0) != 0x80) return false;
    cp = (cp << 6) | (d & 0x3F);
  }
  return true;
}

std::vector<std::string> utf8_characters(const std::string& s) {
  std::vector<std::string> out;
  size_t pos = 0;
  while (pos < s.size()) {
    uint32_t cp = 0;
    size_t n = 0;
    if (!decode_utf8(s, pos, cp, n)) return {};
    out.push_back(s.substr(pos, n));
    pos += n;
  }
  return out;
}

} // namespace

std::vector<int> Engine::encode_text(const std::string& text) const {
  // LlamaTokenizer's normalizer always prepends the SentencePiece marker.
  std::vector<int> base = tokenizer_.encode(" " + text);
  static const std::string kMarker = "\xE2\x96\x81";
  std::vector<int> out;
  out.reserve(base.size());
  for (int id : base) {
    std::string token = tokenizer_.raw_token(id);
    while (token.compare(0, kMarker.size(), kMarker) == 0) {
      token.erase(0, kMarker.size());
    }
    std::vector<std::string> chars = utf8_characters(token);
    bool split = chars.size() >= 2;
    for (const auto& ch : chars) {
      uint32_t cp = 0;
      size_t n = 0;
      if (!decode_utf8(ch, 0, cp, n) || cp < 0x4E00 || cp > 0x9FFF) {
        split = false;
        break;
      }
    }
    if (split) {
      std::vector<int> pieces;
      bool all_found = true;
      for (const auto& ch : chars) {
        const int piece = tokenizer_.token_id(ch);
        if (piece < 0) { all_found = false; break; }
        pieces.push_back(piece);
      }
      if (all_found) {
        out.insert(out.end(), pieces.begin(), pieces.end());
        continue;
      }
    }
    out.push_back(id);
  }
  return out;
}

bool Engine::load(Context& ctx, const std::string& model_dir, std::string* error) {
  try {
    weights_ = LoadSafetensors(model_dir + "/model.safetensors", ctx);
    rope_factors_ = voxcpm_rope_factors();
    if (!tokenizer_.load(model_dir)) {
      throw std::runtime_error("failed to load VoxCPM2 tokenizer");
    }

    MiniCPMConfig lm;
    lm.num_layers = 28;
    lm.hidden_size = 2048;
    lm.intermediate_size = 6144;
    lm.num_heads = 16;
    lm.num_kv_heads = 2;
    lm.head_dim = 128;
    lm.rms_eps = 1e-5f;
    lm.rope_theta = 10000.0f;
    lm.use_rope = true;
    lm.use_mup = false;
    lm.scale_depth = 1.4f;
    lm.rope_factors = rope_factors_;
    const std::string lm_nf4_path =
        (std::filesystem::path(model_dir).parent_path() / "VoxCPM2-aila" /
         "lm_nf4.safetensors").string();
    ModelWeights* lm_nf4_ptr = nullptr;
    const char* lm_nf4_env = std::getenv("AILA_VOXCPM2_LM_NF4");
    if (lm_nf4_env && std::string(lm_nf4_env) != "0" && std::filesystem::exists(lm_nf4_path)) {
      lm_nf4_weights_ = LoadSafetensors(lm_nf4_path, ctx);
      lm_nf4_ptr = &lm_nf4_weights_;
    }
    base_lm_.init(ctx, weights_, "base_lm", lm, true, lm_nf4_ptr);
    base_lm_.init_caches(ctx, base_cache_, max_seq_len_);

    MiniCPMConfig residual = lm;
    residual.num_layers = 8;
    residual.use_rope = false;
    residual_lm_.init(ctx, weights_, "residual_lm", residual, false, lm_nf4_ptr);
    residual_lm_.init_caches(ctx, residual_cache_, max_seq_len_);

    MiniCPMConfig enc;
    enc.num_layers = 12;
    enc.hidden_size = 1024;
    enc.intermediate_size = 4096;
    enc.num_heads = 16;
    enc.num_kv_heads = 2;
    enc.head_dim = 128;
    enc.rms_eps = 1e-5f;
    enc.rope_theta = 10000.0f;
    enc.use_rope = true;
    enc.use_mup = false;
    enc.scale_depth = 1.4f;
    enc.rope_factors = rope_factors_;
    feat_encoder_.init(ctx, weights_, enc);

    MiniCPMConfig dit_cfg = enc;
    const std::string nf4_path =
        (std::filesystem::path(model_dir).parent_path() / "VoxCPM2-aila" /
         "dit_nf4.safetensors").string();
    ModelWeights* nf4_ptr = nullptr;
    const char* nf4_env = std::getenv("AILA_VOXCPM2_DIT_NF4");
    if (nf4_env && std::string(nf4_env) != "0" && std::filesystem::exists(nf4_path)) {
      nf4_weights_ = LoadSafetensors(nf4_path, ctx);
      nf4_ptr = &nf4_weights_;
    }
    dit_.init(ctx, weights_, dit_cfg, nf4_ptr);
    fsq_.init(ctx, weights_);

    enc_to_lm_.init(ctx, weights_, "enc_to_lm_proj", 1024, 2048, true);
    lm_to_dit_.init(ctx, weights_, "lm_to_dit_proj", 2048, 1024, true);
    res_to_dit_.init(ctx, weights_, "res_to_dit_proj", 2048, 1024, true);
    fusion_concat_.init(ctx, weights_, "fusion_concat_proj", 4096, 2048, true);
    stop_proj_.init(ctx, weights_, "stop_proj", 2048, 2048, true);
    stop_head_.init(ctx, weights_, "stop_head", 2048, 2, false);
    const std::string vae_path =
        (std::filesystem::path(model_dir).parent_path() / "VoxCPM2-aila" /
         "vae_f32.safetensors").string();
    if (!vae_.load(ctx, vae_path, error)) {
      throw std::runtime_error("failed to load VoxCPM2 AudioVAE weights");
    }
    std::string graph_error;
    if (!dit_.enable_graph(ctx, &graph_error)) {
      std::cerr << "[voxcpm2] DIT graph capture unavailable, using eager path: "
                << graph_error << std::endl;
    }
    loaded_ = true;
    // JIT/AOT kernel bundles for the one-token LM step and the codec are
    // first-use compiled. Warm those paths once at load, not in user latency.
    if (std::getenv("AILA_VOXCPM2_DISABLE_WARMUP") == nullptr) {
      std::string warm_error;
      std::vector<std::vector<float>> noises(1, std::vector<float>(64 * 4, 0.0f));
      std::vector<float> warm_latent;
      int warm_patches = 0;
      if (generate_zero_shot_latent(ctx, "a", 1, 2, noises, warm_latent,
                                    warm_patches, &warm_error)) {
        std::vector<float> warm_pcm;
        decode_latent(ctx, warm_latent, 4, warm_pcm, &warm_error);
      }
      std::vector<float> silence(2560, 0.0f);
      std::vector<float> warm_features;
      int warm_ref_patches = 0;
      encode_reference(ctx, silence, false, warm_features, warm_ref_patches, &warm_error);
      encode_reference(ctx, silence, true, warm_features, warm_ref_patches, &warm_error);
      if (!warm_error.empty()) {
        std::cerr << "[voxcpm2] warmup warning: " << warm_error << std::endl;
      }
    }
    if (error) error->clear();
    return true;
  } catch (const std::exception& e) {
    if (error) *error = e.what();
    return false;
  }
}

bool Engine::generate_zero_shot_latent(Context& ctx, const std::string& text,
                                       int max_patches, int min_len,
                                       const std::vector<std::vector<float>>& noise_by_patch,
                                       std::vector<float>& latent_out,
                                       int& patches_out, std::string* error,
                                       int inference_timesteps, float cfg_value,
                                       const std::function<void(const std::vector<float>&, int)>& on_patch) {
  try {
    if (!loaded_) throw std::runtime_error("VoxCPM2 engine is not loaded");
    if (max_patches <= 0) throw std::runtime_error("max_patches must be positive");
    if (static_cast<int>(noise_by_patch.size()) < max_patches) {
      throw std::runtime_error("not enough injected noise patches for parity run");
    }

    std::vector<int> ids = encode_text(text);
    ids.push_back(101);  // <|audio_start|>
    const int T = static_cast<int>(ids.size());
    if (T >= max_seq_len_) throw std::runtime_error("text prompt exceeds VoxCPM2 context");

    Tensor ids_dev = Tensor::allocate(ctx, {T}, aila::DType::s32);
    ctx.memcpy_h2d(ids_dev.data(), ids.data(), ids.size() * sizeof(int32_t));
    Tensor text_embed = Tensor::allocate(ctx, {T, 2048});
    ops::embedding_lookup(ctx, *base_lm_.embed_weight(), ids_dev.data_as<int>(),
                          T, text_embed, 2048);

    Tensor base_hidden = Tensor::allocate(ctx, {T, 2048});
    base_lm_.prefill(ctx, text_embed, T, base_cache_, base_hidden);

    Tensor zero_feat = Tensor::allocate(ctx, {T, 2048});
    fill_zero_bf16(ctx, zero_feat, T * 2048);
    Tensor fusion_in = Tensor::allocate(ctx, {T, 4096});
    concat_columns_bf16(ctx, fusion_in, base_hidden, zero_feat, T, 2048, 2048);
    Tensor residual_in = Tensor::allocate(ctx, {T, 2048});
    fusion_concat_.forward(ctx, fusion_in, residual_in, T);
    Tensor residual_all = Tensor::allocate(ctx, {T, 2048});
    residual_lm_.prefill(ctx, residual_in, T, residual_cache_, residual_all);
    Tensor lm_hidden = Tensor::allocate(ctx, {1, 2048});
    Tensor residual_hidden = Tensor::allocate(ctx, {1, 2048});
    {
      auto src = Tensor::view(ctx, base_hidden.data_as<bf16>() +
                                      static_cast<size_t>(T - 1) * 2048, {1, 2048});
      ops::copy_tensor(ctx, src, lm_hidden, 2048);
      auto rsrc = Tensor::view(ctx, residual_all.data_as<bf16>() +
                                       static_cast<size_t>(T - 1) * 2048, {1, 2048});
      ops::copy_tensor(ctx, rsrc, residual_hidden, 2048);
    }

    Tensor latent = Tensor::allocate(ctx, {64, static_cast<int64_t>(max_patches) * 4});
    auto export_latent = [&](int used_cols) {
      std::vector<float> out(static_cast<size_t>(64) * used_cols);
      if (used_cols <= 0) return out;
      std::vector<bf16> raw(static_cast<size_t>(64) * max_patches * 4);
      ctx.memcpy_d2h(raw.data(), latent.data(), raw.size() * sizeof(bf16));
      const int stride = max_patches * 4;
      for (int c = 0; c < 64; ++c) {
        for (int t = 0; t < used_cols; ++t) {
          out[static_cast<size_t>(c) * used_cols + t] =
              static_cast<float>(raw[static_cast<size_t>(c) * stride + t]);
        }
      }
      return out;
    };
    Tensor prefix = Tensor::allocate(ctx, {64, 4});
    fill_zero_bf16(ctx, prefix, 64 * 4);

    Tensor lm_dit = Tensor::allocate(ctx, {1, 1024});
    Tensor res_dit = Tensor::allocate(ctx, {1, 1024});
    Tensor mu = Tensor::allocate(ctx, {2048});
    Tensor noise = Tensor::allocate(ctx, {64, 4});
    Tensor cf_out = Tensor::allocate(ctx, {64, 4});
    Tensor pred_feat = Tensor::allocate(ctx, {4, 64});
    Tensor feat_out = Tensor::allocate(ctx, {1, 1024});
    Tensor curr_embed = Tensor::allocate(ctx, {1, 2048});
    Tensor stop_mid = Tensor::allocate(ctx, {1, 2048});
    Tensor stop_logits = Tensor::allocate(ctx, {1, 2});
    Tensor base_step_out = Tensor::allocate(ctx, {1, 2048});
    Tensor lm_hidden_next = Tensor::allocate(ctx, {1, 2048});
    Tensor fusion_step = Tensor::allocate(ctx, {1, 4096});
    Tensor fusion_step_out = Tensor::allocate(ctx, {1, 2048});
    Tensor residual_step_out = Tensor::allocate(ctx, {1, 2048});
    std::vector<bf16> noise_host(64 * 4);
    std::vector<bf16> stop_host(2);

    int pos = T;
    int produced = 0;
    for (int i = 0; i < max_patches; ++i) {
      for (size_t k = 0; k < noise_host.size(); ++k) {
        noise_host[k] = bf16(noise_by_patch[static_cast<size_t>(i)][k]);
      }
      ctx.memcpy_h2d(noise.data(), noise_host.data(), noise_host.size() * sizeof(bf16));
      lm_to_dit_.forward(ctx, lm_hidden, lm_dit, 1);
      res_to_dit_.forward(ctx, residual_hidden, res_dit, 1);
      concat_columns_bf16(ctx, mu, lm_dit, res_dit, 1, 1024, 1024);
      dit_.sample(ctx, mu, prefix, noise, cf_out, inference_timesteps, cfg_value);

      // Copy by channel to preserve the [64, 4*patches] layout.
      {
        const bf16* src = cf_out.data_as<bf16>();
        bf16* dst = latent.data_as<bf16>();
        const int total = 64 * 4;
        const int stride = max_patches * 4;
        ctx.queue().parallel_for(sycl::range<1>(static_cast<size_t>(total)), [=](sycl::id<1> id) {
          const int c = static_cast<int>(id[0] / 4);
          const int p = static_cast<int>(id[0] % 4);
          dst[static_cast<size_t>(c) * stride + i * 4 + p] = src[id[0]];
        });
      }
      ops::copy_tensor(ctx, cf_out, prefix, 64 * 4);
      transpose_2d_bf16(ctx, cf_out, pred_feat, 64, 4);
      feat_encoder_.forward(ctx, pred_feat, 1, feat_out);
      enc_to_lm_.forward(ctx, feat_out, curr_embed, 1);
      produced = i + 1;
      if (on_patch) on_patch(export_latent(produced * 4), 0);

      stop_proj_.forward(ctx, lm_hidden, stop_mid, 1);
      silu_bf16_inplace(ctx, stop_mid, 2048);
      stop_head_.forward(ctx, stop_mid, stop_logits, 1);
      ctx.memcpy_d2h(stop_host.data(), stop_logits.data(), 2 * sizeof(bf16));
      const int stop = static_cast<float>(stop_host[0]) >= static_cast<float>(stop_host[1]) ? 0 : 1;
      if (i > min_len && stop == 1) break;

      base_lm_.step(ctx, curr_embed, pos, base_cache_, base_step_out);
      fsq_.forward(ctx, base_step_out, lm_hidden_next, 1);
      ops::copy_tensor(ctx, lm_hidden_next, lm_hidden, 2048);
      concat_columns_bf16(ctx, fusion_step, lm_hidden, curr_embed, 1, 2048, 2048);
      fusion_concat_.forward(ctx, fusion_step, fusion_step_out, 1);
      residual_lm_.step(ctx, fusion_step_out, pos, residual_cache_, residual_step_out);
      ops::copy_tensor(ctx, residual_step_out, residual_hidden, 2048);
      ++pos;
    }

    latent_out = export_latent(produced * 4);
    patches_out = produced;
    if (error) error->clear();
    return true;
  } catch (const std::exception& e) {
    if (error) *error = e.what();
    return false;
  }
}

bool Engine::decode_latent(Context& ctx, const std::vector<float>& latent,
                           int latent_frames, std::vector<float>& pcm,
                           std::string* error) {
  try {
    if (latent.size() != static_cast<size_t>(64) * latent_frames) {
      throw std::runtime_error("VoxCPM2 latent size mismatch");
    }
    Tensor z = Tensor::allocate(ctx, {64, latent_frames}, aila::DType::f32);
    ctx.memcpy_h2d(z.data(), latent.data(), latent.size() * sizeof(float));
    Tensor audio;
    vae_.decode(ctx, z, latent_frames, audio);
    pcm.resize(static_cast<size_t>(vae_.out_length(latent_frames)));
    ctx.memcpy_d2h(pcm.data(), audio.data(), pcm.size() * sizeof(float));
    if (error) error->clear();
    return true;
  } catch (const std::exception& e) {
    if (error) *error = e.what();
    return false;
  }
}

bool Engine::get_reference_encoding(Context& ctx,
                                    const std::vector<float>& samples_16k,
                                    bool pad_left,
                                    std::vector<float>& features,
                                    std::vector<float>& embeddings,
                                    int& patches,
                                    std::string* error) {
  try {
    std::string material = pad_left ? "L|" : "R|";
    material += std::to_string(samples_16k.size());
    material.push_back('|');
    material.append(reinterpret_cast<const char*>(samples_16k.data()),
                    samples_16k.size() * sizeof(float));
    const std::string key = aila::crypto::Sha256Hex(material);
    for (auto it = ref_cache_.begin(); it != ref_cache_.end(); ++it) {
      if (it->key == key) {
        features = it->features;
        embeddings = it->embeddings;
        patches = it->patches;
        RefCacheEntry entry = std::move(*it);
        ref_cache_.erase(it);
        ref_cache_.push_back(std::move(entry));
        if (error) error->clear();
        return true;
      }
    }
    if (!encode_reference(ctx, samples_16k, pad_left, features, patches, error)) {
      return false;
    }
    std::vector<bf16> feature_bf16(features.size());
    for (size_t i = 0; i < features.size(); ++i) feature_bf16[i] = bf16(features[i]);
    Tensor feature_in = Tensor::allocate(ctx, {patches, 4, 64});
    ctx.memcpy_h2d(feature_in.data(), feature_bf16.data(),
                   feature_bf16.size() * sizeof(bf16));
    Tensor locenc_out = Tensor::allocate(ctx, {patches, 1024});
    feat_encoder_.forward(ctx, feature_in, patches, locenc_out);
    Tensor embed = Tensor::allocate(ctx, {patches, 2048});
    enc_to_lm_.forward(ctx, locenc_out, embed, patches);
    std::vector<bf16> host_embed(static_cast<size_t>(patches) * 2048);
    ctx.memcpy_d2h(host_embed.data(), embed.data(), host_embed.size() * sizeof(bf16));
    embeddings.resize(host_embed.size());
    for (size_t i = 0; i < host_embed.size(); ++i) embeddings[i] = static_cast<float>(host_embed[i]);
    RefCacheEntry entry;
    entry.key = key;
    entry.patches = patches;
    entry.features = features;
    entry.embeddings = embeddings;
    if (ref_cache_.size() >= 8) ref_cache_.erase(ref_cache_.begin());
    ref_cache_.push_back(std::move(entry));
    if (error) error->clear();
    return true;
  } catch (const std::exception& e) {
    if (error) *error = e.what();
    return false;
  }
}

bool Engine::generate_clone_latent(Context& ctx, const std::string& target_text,
                                   const std::string& prompt_text,
                                   const std::vector<float>& reference_16k,
                                   bool use_prompt_text,
                                   int max_patches, int min_len,
                                   const std::vector<std::vector<float>>& noise_by_patch,
                                   std::vector<float>& latent_out,
                                   int& generated_patches, int& context_patches,
                                   std::string* error,
                                   int inference_timesteps, float cfg_value,
                                   const std::function<void(const std::vector<float>&, int)>& on_patch) {
  try {
    if (!loaded_) throw std::runtime_error("VoxCPM2 engine is not loaded");
    if (reference_16k.empty()) throw std::runtime_error("reference audio is required");
    if (static_cast<int>(noise_by_patch.size()) < max_patches) {
      throw std::runtime_error("not enough injected noise patches for parity run");
    }
    std::vector<float> ref_feat, ref_emb, prompt_feat, prompt_emb;
    int ref_patches = 0, prompt_patches = 0;
    if (!get_reference_encoding(ctx, reference_16k, false, ref_feat, ref_emb,
                                ref_patches, error)) {
      return false;
    }
    if (use_prompt_text &&
        !get_reference_encoding(ctx, reference_16k, true, prompt_feat, prompt_emb,
                                prompt_patches, error)) {
      return false;
    }
    if (use_prompt_text && (prompt_text.empty() || prompt_patches <= 0)) {
      throw std::runtime_error("ultimate cloning requires prompt text and audio");
    }

    std::vector<int> target_ids = encode_text(use_prompt_text ? (prompt_text + target_text)
                                                              : target_text);
    target_ids.push_back(101);
    const int text_len = static_cast<int>(target_ids.size());
    const int ref_prefix_len = ref_patches + 2;
    const int prompt_len = use_prompt_text ? prompt_patches : 0;
    const int total = ref_prefix_len + text_len + prompt_len;
    if (total >= max_seq_len_) throw std::runtime_error("prompt exceeds VoxCPM2 context");

    std::vector<int32_t> tokens(static_cast<size_t>(total), 0);
    std::vector<int32_t> text_mask(static_cast<size_t>(total), 0);
    std::vector<int32_t> audio_mask(static_cast<size_t>(total), 0);
    tokens[0] = 103;
    tokens[ref_patches + 1] = 104;
    text_mask[0] = 1;
    text_mask[ref_patches + 1] = 1;
    for (int p = 0; p < ref_patches; ++p) audio_mask[1 + p] = 1;
    for (int j = 0; j < text_len; ++j) {
      tokens[ref_prefix_len + j] = target_ids[static_cast<size_t>(j)];
      text_mask[ref_prefix_len + j] = 1;
    }
    for (int p = 0; p < prompt_len; ++p) {
      audio_mask[ref_prefix_len + text_len + p] = 1;
    }

    std::vector<bf16> audio_host(static_cast<size_t>(total) * 4 * 64, bf16(0.0f));
    auto scatter_feat = [&](const std::vector<float>& feat, int patches, int start_token) {
      for (int p = 0; p < patches; ++p) {
        for (int t = 0; t < 4; ++t) {
          for (int c = 0; c < 64; ++c) {
            const size_t src = (static_cast<size_t>(p) * 4 + t) * 64 + c;
            const size_t dst =
                (static_cast<size_t>(start_token + p) * 4 + t) * 64 + c;
            audio_host[dst] = bf16(feat[src]);
          }
        }
      }
    };
    scatter_feat(ref_feat, ref_patches, 1);
    if (use_prompt_text) scatter_feat(prompt_feat, prompt_patches, ref_prefix_len + text_len);

    std::vector<bf16> feat_embed_host(static_cast<size_t>(total) * 2048, bf16(0.0f));
    auto scatter_embed = [&](const std::vector<float>& emb, int patches, int start_token) {
      for (int p = 0; p < patches; ++p) {
        for (int j = 0; j < 2048; ++j) {
          feat_embed_host[static_cast<size_t>(start_token + p) * 2048 + j] =
              bf16(emb[static_cast<size_t>(p) * 2048 + j]);
        }
      }
    };
    scatter_embed(ref_emb, ref_patches, 1);
    if (use_prompt_text) scatter_embed(prompt_emb, prompt_patches, ref_prefix_len + text_len);

    Tensor ids_dev = Tensor::allocate(ctx, {total}, aila::DType::s32);
    Tensor text_mask_dev = Tensor::allocate(ctx, {total}, aila::DType::s32);
    Tensor audio_mask_dev = Tensor::allocate(ctx, {total}, aila::DType::s32);
    ctx.memcpy_h2d(ids_dev.data(), tokens.data(), tokens.size() * sizeof(int32_t));
    ctx.memcpy_h2d(text_mask_dev.data(), text_mask.data(), text_mask.size() * sizeof(int32_t));
    ctx.memcpy_h2d(audio_mask_dev.data(), audio_mask.data(), audio_mask.size() * sizeof(int32_t));
    Tensor text_embed = Tensor::allocate(ctx, {total, 2048});
    ops::embedding_lookup(ctx, *base_lm_.embed_weight(), ids_dev.data_as<int>(),
                          total, text_embed, 2048);
    Tensor audio_feat_gpu = Tensor::allocate(ctx, {total, 4, 64});
    ctx.memcpy_h2d(audio_feat_gpu.data(), audio_host.data(), audio_host.size() * sizeof(bf16));

    Tensor feat_embed = Tensor::allocate(ctx, {total, 2048});
    ctx.memcpy_h2d(feat_embed.data(), feat_embed_host.data(),
                   feat_embed_host.size() * sizeof(bf16));
    Tensor combined = Tensor::allocate(ctx, {total, 2048});
    combine_by_row_mask_bf16(ctx, combined, text_embed, feat_embed,
                             text_mask_dev, audio_mask_dev, total, 2048);

    Tensor base_hidden = Tensor::allocate(ctx, {total, 2048});
    base_lm_.prefill(ctx, combined, total, base_cache_, base_hidden);
    Tensor fsq_out = Tensor::allocate(ctx, {total, 2048});
    fsq_.forward(ctx, base_hidden, fsq_out, total);
    Tensor enc_outputs = Tensor::allocate(ctx, {total, 2048});
    combine_by_row_mask_bf16(ctx, enc_outputs, fsq_out, base_hidden,
                             audio_mask_dev, text_mask_dev, total, 2048);
    Tensor feat_masked = Tensor::allocate(ctx, {total, 2048});
    multiply_by_row_mask_bf16(ctx, feat_masked, feat_embed, audio_mask_dev, total, 2048);
    Tensor fusion_in = Tensor::allocate(ctx, {total, 4096});
    concat_columns_bf16(ctx, fusion_in, enc_outputs, feat_masked, total, 2048, 2048);
    Tensor residual_in = Tensor::allocate(ctx, {total, 2048});
    fusion_concat_.forward(ctx, fusion_in, residual_in, total);
    Tensor residual_all = Tensor::allocate(ctx, {total, 2048});
    residual_lm_.prefill(ctx, residual_in, total, residual_cache_, residual_all);

    Tensor lm_hidden = Tensor::allocate(ctx, {1, 2048});
    Tensor residual_hidden = Tensor::allocate(ctx, {1, 2048});
    auto last_enc = Tensor::view(ctx, enc_outputs.data_as<bf16>() +
                                          static_cast<size_t>(total - 1) * 2048, {1, 2048});
    auto last_residual = Tensor::view(ctx, residual_all.data_as<bf16>() +
                                               static_cast<size_t>(total - 1) * 2048, {1, 2048});
    ops::copy_tensor(ctx, last_enc, lm_hidden, 2048);
    ops::copy_tensor(ctx, last_residual, residual_hidden, 2048);

    context_patches = use_prompt_text ? std::min(3, prompt_patches) : 0;
    const int max_frames = (context_patches + max_patches) * 4;
    Tensor latent = Tensor::allocate(ctx, {64, max_frames});
    auto export_latent = [&](int used_frames) {
      std::vector<float> out(static_cast<size_t>(64) * used_frames);
      if (used_frames <= 0) return out;
      std::vector<bf16> raw(static_cast<size_t>(64) * max_frames);
      ctx.memcpy_d2h(raw.data(), latent.data(), raw.size() * sizeof(bf16));
      for (int c = 0; c < 64; ++c) {
        for (int t = 0; t < used_frames; ++t) {
          out[static_cast<size_t>(c) * used_frames + t] =
              static_cast<float>(raw[static_cast<size_t>(c) * max_frames + t]);
        }
      }
      return out;
    };
    Tensor prefix = Tensor::allocate(ctx, {64, 4});
    {
      auto last_feat = Tensor::view(ctx, audio_feat_gpu.data_as<bf16>() +
                                            static_cast<size_t>(total - 1) * 4 * 64, {4, 64});
      transpose_2d_bf16(ctx, last_feat, prefix, 4, 64);
    }
    if (context_patches > 0) {
      const bf16* af = audio_feat_gpu.data_as<bf16>();
      bf16* dst = latent.data_as<bf16>();
      const int first_token = total - context_patches;
      const int total_elems = context_patches * 4 * 64;
      ctx.queue().parallel_for(
          sycl::range<1>(static_cast<size_t>(total_elems)), [=](sycl::id<1> id) {
            const int c = static_cast<int>(id[0] % 64);
            const int frame = static_cast<int>((id[0] / 64) % 4);
            const int q = static_cast<int>(id[0] / 256);
            const int token = first_token + q;
            dst[static_cast<size_t>(c) * max_frames + q * 4 + frame] =
                af[static_cast<size_t>(token) * 256 + frame * 64 + c];
          });
    }

    Tensor lm_dit = Tensor::allocate(ctx, {1, 1024});
    Tensor res_dit = Tensor::allocate(ctx, {1, 1024});
    Tensor mu = Tensor::allocate(ctx, {2048});
    Tensor noise = Tensor::allocate(ctx, {64, 4});
    Tensor cf_out = Tensor::allocate(ctx, {64, 4});
    Tensor pred_feat = Tensor::allocate(ctx, {4, 64});
    Tensor feat_out = Tensor::allocate(ctx, {1, 1024});
    Tensor curr_embed = Tensor::allocate(ctx, {1, 2048});
    Tensor stop_mid = Tensor::allocate(ctx, {1, 2048});
    Tensor stop_logits = Tensor::allocate(ctx, {1, 2});
    Tensor base_step_out = Tensor::allocate(ctx, {1, 2048});
    Tensor lm_hidden_next = Tensor::allocate(ctx, {1, 2048});
    Tensor fusion_step = Tensor::allocate(ctx, {1, 4096});
    Tensor fusion_step_out = Tensor::allocate(ctx, {1, 2048});
    Tensor residual_step_out = Tensor::allocate(ctx, {1, 2048});
    std::vector<bf16> noise_host(64 * 4);
    std::vector<bf16> stop_host(2);

    int pos = total;
    int produced = 0;
    for (int i = 0; i < max_patches; ++i) {
      for (size_t k = 0; k < noise_host.size(); ++k) {
        noise_host[k] = bf16(noise_by_patch[static_cast<size_t>(i)][k]);
      }
      ctx.memcpy_h2d(noise.data(), noise_host.data(), noise_host.size() * sizeof(bf16));
      lm_to_dit_.forward(ctx, lm_hidden, lm_dit, 1);
      res_to_dit_.forward(ctx, residual_hidden, res_dit, 1);
      concat_columns_bf16(ctx, mu, lm_dit, res_dit, 1, 1024, 1024);
      dit_.sample(ctx, mu, prefix, noise, cf_out, inference_timesteps, cfg_value);

      {
        const bf16* src = cf_out.data_as<bf16>();
        bf16* dst = latent.data_as<bf16>();
        const int stride = max_frames;
        const int col = (context_patches + i) * 4;
        const int n = 64 * 4;
        ctx.queue().parallel_for(sycl::range<1>(static_cast<size_t>(n)), [=](sycl::id<1> id) {
          const int c = static_cast<int>(id[0] / 4);
          const int p = static_cast<int>(id[0] % 4);
          dst[static_cast<size_t>(c) * stride + col + p] = src[id[0]];
        });
      }
      ops::copy_tensor(ctx, cf_out, prefix, 64 * 4);
      transpose_2d_bf16(ctx, cf_out, pred_feat, 64, 4);
      feat_encoder_.forward(ctx, pred_feat, 1, feat_out);
      enc_to_lm_.forward(ctx, feat_out, curr_embed, 1);
      produced = i + 1;
      if (on_patch) on_patch(export_latent((context_patches + produced) * 4), context_patches);

      stop_proj_.forward(ctx, lm_hidden, stop_mid, 1);
      silu_bf16_inplace(ctx, stop_mid, 2048);
      stop_head_.forward(ctx, stop_mid, stop_logits, 1);
      ctx.memcpy_d2h(stop_host.data(), stop_logits.data(), 2 * sizeof(bf16));
      const int stop = static_cast<float>(stop_host[0]) >= static_cast<float>(stop_host[1]) ? 0 : 1;
      if (i > min_len && stop == 1) break;

      base_lm_.step(ctx, curr_embed, pos, base_cache_, base_step_out);
      fsq_.forward(ctx, base_step_out, lm_hidden_next, 1);
      ops::copy_tensor(ctx, lm_hidden_next, lm_hidden, 2048);
      concat_columns_bf16(ctx, fusion_step, lm_hidden, curr_embed, 1, 2048, 2048);
      fusion_concat_.forward(ctx, fusion_step, fusion_step_out, 1);
      residual_lm_.step(ctx, fusion_step_out, pos, residual_cache_, residual_step_out);
      ops::copy_tensor(ctx, residual_step_out, residual_hidden, 2048);
      ++pos;
    }

    latent_out = export_latent((context_patches + produced) * 4);
    generated_patches = produced;
    if (error) error->clear();
    return true;
  } catch (const std::exception& e) {
    if (error) *error = e.what();
    return false;
  }
}

bool Engine::encode_reference(Context& ctx, const std::vector<float>& samples_16k,
                              bool pad_left, std::vector<float>& features,
                              int& patches, std::string* error) {
  try {
    if (samples_16k.empty()) throw std::runtime_error("empty reference audio");
    constexpr int kPatchLen = 2560;
    constexpr int kHop = 640;
    const int original = static_cast<int>(samples_16k.size());
    const int padded_len = ((original + kPatchLen - 1) / kPatchLen) * kPatchLen;
    const int right = padded_len - original;
    std::vector<float> padded(static_cast<size_t>(padded_len), 0.0f);
    const int offset = pad_left ? right : 0;
    std::copy(samples_16k.begin(), samples_16k.end(), padded.begin() + offset);
    Tensor input = Tensor::allocate(ctx, {1, padded_len}, aila::DType::f32);
    ctx.memcpy_h2d(input.data(), padded.data(), padded.size() * sizeof(float));
    Tensor mu;
    vae_.encode(ctx, input, padded_len, mu);
    const int frames = padded_len / kHop;
    std::vector<float> host_mu(static_cast<size_t>(64) * frames);
    ctx.memcpy_d2h(host_mu.data(), mu.data(), host_mu.size() * sizeof(float));
    patches = frames / 4;
    features.resize(static_cast<size_t>(patches) * 4 * 64);
    for (int t = 0; t < frames; ++t) {
      for (int c = 0; c < 64; ++c) {
        features[static_cast<size_t>(t) * 64 + c] = host_mu[static_cast<size_t>(c) * frames + t];
      }
    }
    if (error) error->clear();
    return true;
  } catch (const std::exception& e) {
    if (error) *error = e.what();
    return false;
  }
}

bool Engine::synthesize(Context& ctx, const std::string& text,
                        const std::string& reference_wav,
                        const std::string& ref_text,
                        const std::string& control,
                        uint64_t seed,
                        std::vector<float>& pcm,
                        int* out_patches,
                        std::string* error) {
  SynthesisOptions options;
  options.seed = seed;
  return synthesize(ctx, text, reference_wav, ref_text, control, options,
                    pcm, out_patches, error);
}

bool Engine::synthesize(Context& ctx, const std::string& text,
                        const std::string& reference_wav,
                        const std::string& ref_text,
                        const std::string& control,
                        const SynthesisOptions& options,
                        std::vector<float>& pcm,
                        int* out_patches,
                        std::string* error) {
  try {
    if (!loaded_) throw std::runtime_error("VoxCPM2 engine is not loaded");
    if (options.inference_timesteps < 1 || options.inference_timesteps > 100) {
      throw std::runtime_error("inference_timesteps must be in 1..100");
    }
    if (!(options.cfg_value >= 0.0f && options.cfg_value <= 10.0f)) {
      throw std::runtime_error("cfg_value must be in 0..10");
    }
    std::string raw = text;
    if (raw.find_first_not_of(" \t\r\n") == std::string::npos) {
      throw std::runtime_error("target text must not be empty");
    }
    // VoxCPM's wrapper normalizes target whitespace before synthesis.
    std::string target;
    bool pending_space = false;
    for (char ch : raw) {
      if (ch == '\n' || ch == '\r' || ch == '\t') ch = ' ';
      if (ch == ' ') {
        pending_space = !target.empty();
      } else {
        if (pending_space) target.push_back(' ');
        target.push_back(ch);
        pending_space = false;
      }
    }
    std::string trimmed_control = control;
    const size_t first = trimmed_control.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) {
      trimmed_control.clear();
    } else {
      trimmed_control.erase(0, first);
      while (!trimmed_control.empty() &&
             std::isspace(static_cast<unsigned char>(trimmed_control.back()))) {
        trimmed_control.pop_back();
      }
    }
    if (!trimmed_control.empty()) {
      if (!(trimmed_control.front() == '(' && trimmed_control.back() == ')')) {
        trimmed_control = "(" + trimmed_control + ")";
      }
      target = trimmed_control + target;
    }

    std::vector<float> ref_samples;
    if (!reference_wav.empty()) {
      AudioBuffer audio;
      std::string audio_error;
      if (!load_audio(reference_wav, audio, &audio_error)) {
        throw std::runtime_error("cannot load reference audio: " + audio_error);
      }
      std::vector<float> mono;
      if (audio.channels > 1) {
        mono.resize(audio.samples.size() / static_cast<size_t>(audio.channels));
        for (size_t i = 0; i < mono.size(); ++i) {
          float sum = 0.0f;
          for (int c = 0; c < audio.channels; ++c) {
            sum += audio.samples[i * static_cast<size_t>(audio.channels) + c];
          }
          mono[i] = sum / static_cast<float>(audio.channels);
        }
      } else {
        mono = std::move(audio.samples);
      }
      if (audio.sample_rate != 16000) {
        resample_to_16k(mono, audio.sample_rate, ref_samples);
      } else {
        ref_samples = std::move(mono);
      }
    }

    const int target_tokens = static_cast<int>(encode_text(target).size());
    int max_patches = options.max_patches > 0
                          ? std::min(2000, options.max_patches)
                          : std::min(2000, target_tokens * 6 + 10);
    if (max_patches < 2) max_patches = 2;
    const int min_len = std::max(0, std::min(options.min_len, max_patches - 1));
    std::mt19937_64 rng(options.seed);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<std::vector<float>> noises(static_cast<size_t>(max_patches),
                                           std::vector<float>(64 * 4));
    for (auto& row : noises) {
      for (float& v : row) v = dist(rng);
    }

    std::vector<float> latent;
    int generated = 0, context = 0;
    std::vector<float> decoded;
    std::string stream_error;
    int emitted = 0;
    auto on_patch = [&](const std::vector<float>& prefix, int context_patches) {
      if (!options.on_audio) return;
      std::vector<float> prefix_pcm;
      if (!decode_latent(ctx, prefix, static_cast<int>(prefix.size() / 64), prefix_pcm,
                         &stream_error)) {
        return;
      }
      const int trim = context_patches * 7680;
      if (static_cast<int>(prefix_pcm.size()) <= trim) return;
      const int available = static_cast<int>(prefix_pcm.size()) - trim;
      if (available > emitted) {
        options.on_audio(prefix_pcm.data() + trim + emitted, available - emitted);
        emitted = available;
      }
      decoded = std::move(prefix_pcm);
    };
    if (reference_wav.empty()) {
      if (!generate_zero_shot_latent(ctx, target, max_patches, min_len, noises,
                                     latent, generated, error,
                                     options.inference_timesteps, options.cfg_value, on_patch)) {
        return false;
      }
      context = 0;
    } else {
      // VoxCPM2 2.0.3 applies inline style control in reference-only cloning.
      // Ultimate cloning (prompt continuation) ignores the style prefix and
      // would read it as target text, so control selects controllable clone.
      const bool ultimate = !ref_text.empty() && trimmed_control.empty();
      if (!generate_clone_latent(ctx, target, ultimate ? ref_text : "", ref_samples,
                                 ultimate, max_patches, min_len, noises, latent,
                                 generated, context, error,
                                 options.inference_timesteps, options.cfg_value, on_patch)) {
        return false;
      }
    }
    if (!stream_error.empty()) {
      throw std::runtime_error("VoxCPM2 streaming decode failed: " + stream_error);
    }
    const int latent_frames = (context + generated) * 4;
    if (!options.on_audio || decoded.empty()) {
      if (!decode_latent(ctx, latent, latent_frames, decoded, error)) return false;
    }
    const int trim = context * 7680;
    if (static_cast<int>(decoded.size()) <= trim) {
      throw std::runtime_error("VoxCPM2 produced no audio");
    }
    pcm.assign(decoded.begin() + trim, decoded.end());
    if (out_patches) *out_patches = generated;
    if (error) error->clear();
    return true;
  } catch (const std::exception& e) {
    if (error) *error = e.what();
    return false;
  }
}

} // namespace voxcpm2
