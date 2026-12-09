#include "DFlash2DraftModel.hpp"
#include "../ops/DFlash2Ops.hpp"
#include "profile/Profiling.hpp"
#include "simdjson.h"
#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace fs = std::filesystem;

namespace aila {

namespace {

bool read_int_field(simdjson::dom::object obj, const char* key, int& out) {
    simdjson::dom::element el;
    if (obj.at_key(key).get(el) != simdjson::SUCCESS) return false;
    if (el.is_null()) return false;
    int64_t v = 0;
    if (el.get_int64().get(v) == simdjson::SUCCESS) {
        out = static_cast<int>(v);
        return true;
    }
    double dv = 0.0;
    if (el.get_double().get(dv) == simdjson::SUCCESS) {
        out = static_cast<int>(dv);
        return true;
    }
    return false;
}

bool read_float_field(simdjson::dom::object obj, const char* key, float& out) {
    simdjson::dom::element el;
    if (obj.at_key(key).get(el) != simdjson::SUCCESS) return false;
    if (el.is_null()) return false;
    double dv = 0.0;
    if (el.get_double().get(dv) == simdjson::SUCCESS) {
        out = static_cast<float>(dv);
        return true;
    }
    int64_t iv = 0;
    if (el.get_int64().get(iv) == simdjson::SUCCESS) {
        out = static_cast<float>(iv);
        return true;
    }
    return false;
}

bool read_bool_field(simdjson::dom::object obj, const char* key, bool& out) {
    simdjson::dom::element el;
    if (obj.at_key(key).get(el) != simdjson::SUCCESS) return false;
    if (el.is_null()) return false;
    bool bv = false;
    if (el.get_bool().get(bv) == simdjson::SUCCESS) {
        out = bv;
        return true;
    }
    return false;
}

bool read_int_array_field(simdjson::dom::object obj, const char* key, std::vector<int>& out) {
    simdjson::dom::element el;
    if (obj.at_key(key).get(el) != simdjson::SUCCESS) return false;
    simdjson::dom::array arr;
    if (el.get_array().get(arr) != simdjson::SUCCESS) return false;
    out.clear();
    for (simdjson::dom::element item : arr) {
        int64_t v = 0;
        if (item.get_int64().get(v) != simdjson::SUCCESS) return false;
        out.push_back(static_cast<int>(v));
    }
    return true;
}

bool read_string_array_field(simdjson::dom::object obj, const char* key, std::vector<std::string>& out) {
    simdjson::dom::element el;
    if (obj.at_key(key).get(el) != simdjson::SUCCESS) return false;
    simdjson::dom::array arr;
    if (el.get_array().get(arr) != simdjson::SUCCESS) return false;
    out.clear();
    for (simdjson::dom::element item : arr) {
        std::string_view sv;
        if (item.get_string().get(sv) != simdjson::SUCCESS) return false;
        out.emplace_back(sv);
    }
    return true;
}

bool validate_config_internal(const DFlash2Config& cfg, std::string* err) {
    auto fail = [&](const std::string& msg) {
        if (err) *err = msg;
        return false;
    };
    if (cfg.hidden_size <= 0 || cfg.intermediate_size <= 0 || cfg.num_hidden_layers <= 0) {
        return fail("DFlash2Config: invalid hidden/intermediate/num_hidden_layers");
    }
    if (cfg.num_attention_heads <= 0 || cfg.num_key_value_heads <= 0 ||
        (cfg.num_attention_heads % cfg.num_key_value_heads) != 0) {
        return fail("DFlash2Config: invalid GQA head configuration");
    }
    if (cfg.head_dim <= 0 || (cfg.head_dim % 2) != 0 || cfg.head_dim > 256) {
        return fail("DFlash2Config: unsupported head_dim=" + std::to_string(cfg.head_dim));
    }
    if (cfg.vocab_size <= 0) {
        return fail("DFlash2Config: invalid vocab_size");
    }
    if (cfg.block_size < 2 || cfg.block_size > 32) {
        return fail("DFlash2Config: unsupported block_size=" + std::to_string(cfg.block_size));
    }
    if (cfg.mask_token_id < 0 || cfg.mask_token_id >= cfg.vocab_size) {
        return fail("DFlash2Config: invalid mask_token_id=" + std::to_string(cfg.mask_token_id));
    }
    if (cfg.conv_kernel_size <= 0 || cfg.conv_group_size <= 0 ||
        (cfg.hidden_size % cfg.conv_group_size) != 0) {
        return fail("DFlash2Config: invalid conv_kernel_size/conv_group_size");
    }
    if (cfg.selector_rank <= 0 || cfg.selector_rank > 512 ||
        cfg.selector_top_k <= 0 || cfg.selector_top_k > 32) {
        return fail("DFlash2Config: unsupported selector_rank/selector_top_k");
    }
    if (cfg.capture_layer_indices.empty()) {
        return fail("DFlash2Config: empty capture_layer_indices");
    }
    for (size_t i = 0; i < cfg.capture_layer_indices.size(); ++i) {
        if (cfg.capture_layer_indices[i] <= 0) {
            return fail("DFlash2Config: capture_layer_indices must be >= 1");
        }
        if (i > 0 && cfg.capture_layer_indices[i] <= cfg.capture_layer_indices[i - 1]) {
            return fail("DFlash2Config: capture_layer_indices must be strictly increasing");
        }
    }
    return true;
}

std::string normalize_dflash2_tensor_name(const std::string& raw) {
    static constexpr const char* kPrefix = "backbone.";
    if (raw.rfind(kPrefix, 0) == 0) {
        return raw.substr(std::strlen(kPrefix));
    }
    return raw;
}

} // namespace

bool LoadDFlash2Config(const std::string& model_dir,
                       DFlash2Config& out_cfg,
                       std::string* error_message) {
    auto fail = [&](const std::string& msg) {
        if (error_message) *error_message = msg;
        return false;
    };
    const fs::path cfg_path = fs::path(model_dir) / "config.json";
    if (!fs::exists(cfg_path)) {
        return fail("DFlash2 config.json not found: " + cfg_path.string());
    }
    std::ifstream ifs(cfg_path, std::ios::binary);
    if (!ifs) {
        return fail("Failed to open DFlash2 config.json: " + cfg_path.string());
    }
    std::stringstream ss;
    ss << ifs.rdbuf();
    const std::string content = ss.str();

    simdjson::dom::parser parser;
    simdjson::dom::element root_el;
    if (parser.parse(content).get(root_el) != simdjson::SUCCESS) {
        return fail("Failed to parse DFlash2 config.json");
    }
    simdjson::dom::object root;
    if (root_el.get_object().get(root) != simdjson::SUCCESS) {
        return fail("DFlash2 config.json root is not an object");
    }

    // Verify architecture is DFlash2DraftModel
    std::vector<std::string> archs;
    if (!read_string_array_field(root, "architectures", archs) || archs.empty() ||
        archs[0] != "DFlash2DraftModel") {
        return fail("Unsupported DFlash2 architecture (expected DFlash2DraftModel)");
    }

    DFlash2Config cfg{};
    simdjson::dom::element tl_el;
    if (root.at_key("transformer_layer_config").get(tl_el) == simdjson::SUCCESS &&
        tl_el.is_object()) {
        // speculators format (e.g. vllm/Qwen3.5-4B-DFlash2)
        cfg.format = DFlash2Format::Speculators;
        simdjson::dom::object tl;
        if (tl_el.get_object().get(tl) != simdjson::SUCCESS) {
            return fail("Invalid transformer_layer_config");
        }
        if (!read_int_field(tl, "hidden_size", cfg.hidden_size) ||
            !read_int_field(tl, "intermediate_size", cfg.intermediate_size) ||
            !read_int_field(tl, "num_hidden_layers", cfg.num_hidden_layers) ||
            !read_int_field(tl, "num_attention_heads", cfg.num_attention_heads) ||
            !read_int_field(tl, "num_key_value_heads", cfg.num_key_value_heads)) {
            return fail("Missing required transformer_layer_config fields");
        }
        if (!read_int_field(tl, "head_dim", cfg.head_dim)) {
            cfg.head_dim = cfg.hidden_size / cfg.num_attention_heads;
        }
        if (!read_int_field(root, "draft_vocab_size", cfg.vocab_size)) {
            read_int_field(tl, "vocab_size", cfg.vocab_size);
        }
        read_float_field(tl, "rms_norm_eps", cfg.rms_norm_eps);

        cfg.rope_theta = 10000.0f;
        simdjson::dom::element rp_el;
        if (tl.at_key("rope_parameters").get(rp_el) == simdjson::SUCCESS && rp_el.is_object()) {
            simdjson::dom::object rp;
            if (rp_el.get_object().get(rp) == simdjson::SUCCESS) {
                read_float_field(rp, "rope_theta", cfg.rope_theta);
            }
        } else {
            read_float_field(tl, "rope_theta", cfg.rope_theta);
        }

        if (!read_int_field(root, "block_size", cfg.block_size) ||
            !read_int_field(root, "mask_token_id", cfg.mask_token_id) ||
            !read_int_field(root, "conv_kernel_size", cfg.conv_kernel_size) ||
            !read_int_field(root, "conv_group_size", cfg.conv_group_size) ||
            !read_int_field(root, "selector_rank", cfg.selector_rank) ||
            !read_int_field(root, "selector_top_k", cfg.selector_top_k)) {
            return fail("Missing required speculators DFlash2 fields");
        }
        if (!read_int_array_field(root, "aux_hidden_state_layer_ids", cfg.capture_layer_indices)) {
            return fail("Missing aux_hidden_state_layer_ids in speculators DFlash2 config");
        }

        bool use_sw = false;
        read_bool_field(tl, "use_sliding_window", use_sw);
        int sw = 0;
        if (use_sw && read_int_field(tl, "sliding_window", sw) && sw > 0) {
            cfg.sliding_window = sw;
        }
        std::vector<std::string> layer_types;
        read_string_array_field(tl, "layer_types", layer_types);
        bool all_full = !layer_types.empty() &&
                        std::all_of(layer_types.begin(), layer_types.end(),
                                    [](const std::string& s) { return s == "full_attention"; });
        bool explicit_causal = false;
        if (read_bool_field(tl, "is_causal", explicit_causal)) {
            cfg.is_causal = explicit_causal;
        } else if (all_full) {
            cfg.is_causal = false;
        } else {
            bool sw_non_causal = true;
            read_bool_field(root, "sliding_window_non_causal", sw_non_causal);
            cfg.is_causal = !sw_non_causal;
        }
    } else {
        // sglang / specforge format (e.g. RadixArk/Qwen4-35B-A3B-Dflash2)
        cfg.format = DFlash2Format::Sglang;
        simdjson::dom::element dc_el;
        if (root.at_key("dflash_config").get(dc_el) != simdjson::SUCCESS || !dc_el.is_object()) {
            return fail("Missing dflash_config object in sglang DFlash2 config.json");
        }
        simdjson::dom::object dc;
        if (dc_el.get_object().get(dc) != simdjson::SUCCESS) {
            return fail("Invalid dflash_config object");
        }
        if (!read_int_field(root, "hidden_size", cfg.hidden_size) ||
            !read_int_field(root, "intermediate_size", cfg.intermediate_size) ||
            !read_int_field(root, "num_hidden_layers", cfg.num_hidden_layers) ||
            !read_int_field(root, "num_attention_heads", cfg.num_attention_heads) ||
            !read_int_field(root, "num_key_value_heads", cfg.num_key_value_heads)) {
            return fail("Missing required sglang DFlash2 geometry fields");
        }
        if (!read_int_field(root, "head_dim", cfg.head_dim)) {
            cfg.head_dim = cfg.hidden_size / cfg.num_attention_heads;
        }
        if (!read_int_field(root, "draft_vocab_size", cfg.vocab_size)) {
            read_int_field(root, "vocab_size", cfg.vocab_size);
        }
        read_float_field(root, "rms_norm_eps", cfg.rms_norm_eps);

        bool use_gemma_norm = false;
        if (read_bool_field(root, "use_gemma_norm", use_gemma_norm) && use_gemma_norm) {
            return fail("DFlash2Config: use_gemma_norm=true is not supported yet");
        }

        cfg.rope_theta = 10000.0f;
        read_float_field(root, "rope_theta", cfg.rope_theta);
        simdjson::dom::element rp_el;
        if (root.at_key("rope_parameters").get(rp_el) == simdjson::SUCCESS && rp_el.is_object()) {
            simdjson::dom::object rp;
            if (rp_el.get_object().get(rp) == simdjson::SUCCESS) {
                read_float_field(rp, "rope_theta", cfg.rope_theta);
            }
        }

        if (!read_int_field(dc, "block_size", cfg.block_size)) {
            read_int_field(root, "block_size", cfg.block_size);
        }
        if (!read_int_field(dc, "mask_token_id", cfg.mask_token_id) ||
            !read_int_field(dc, "conv_kernel_size", cfg.conv_kernel_size) ||
            !read_int_field(dc, "conv_group_size", cfg.conv_group_size) ||
            !read_int_field(dc, "selector_rank", cfg.selector_rank) ||
            !read_int_field(dc, "selector_top_k", cfg.selector_top_k)) {
            return fail("Missing required dflash_config fields");
        }
        read_float_field(dc, "output_multiplier", cfg.output_multiplier);
        read_float_field(dc, "final_logit_softcapping", cfg.final_logit_softcapping);

        std::vector<int> target_layer_ids;
        if (!read_int_array_field(dc, "target_layer_ids", target_layer_ids) ||
            target_layer_ids.empty()) {
            return fail("Missing dflash_config.target_layer_ids");
        }
        // sglang target_layer_ids are 0-based finished layers -> capture at entry of layer_id + 1
        cfg.capture_layer_indices.reserve(target_layer_ids.size());
        for (int lid : target_layer_ids) {
            cfg.capture_layer_indices.push_back(lid + 1);
        }

        bool use_sw = false;
        read_bool_field(root, "use_sliding_window", use_sw);
        int sw = 0;
        if (use_sw && read_int_field(root, "sliding_window", sw) && sw > 0) {
            cfg.sliding_window = sw;
        }
        bool is_causal = true;
        read_bool_field(root, "is_causal", is_causal);
        cfg.is_causal = is_causal;
    }

    if (!validate_config_internal(cfg, error_message)) {
        return false;
    }
    out_cfg = std::move(cfg);
    return true;
}

bool ValidateDFlash2AgainstTarget(const DFlash2Config& cfg,
                                  int target_hidden_size,
                                  int target_vocab_size,
                                  int target_num_layers,
                                  std::string* error_message) {
    auto fail = [&](const std::string& msg) {
        if (error_message) *error_message = msg;
        return false;
    };
    if (cfg.hidden_size != target_hidden_size) {
        return fail("DFlash2 hidden_size (" + std::to_string(cfg.hidden_size) +
                    ") != target hidden_size (" + std::to_string(target_hidden_size) + ")");
    }
    if (cfg.vocab_size != target_vocab_size) {
        return fail("DFlash2 vocab_size (" + std::to_string(cfg.vocab_size) +
                    ") != target vocab_size (" + std::to_string(target_vocab_size) + ")");
    }
    for (int cap_idx : cfg.capture_layer_indices) {
        if (cap_idx <= 0 || cap_idx >= target_num_layers) {
            return fail("DFlash2 capture layer index " + std::to_string(cap_idx) +
                        " out of target range [1, " + std::to_string(target_num_layers - 1) + "]");
        }
    }
    return true;
}

DFlash2DraftModel::~DFlash2DraftModel() {
    if (ctx_) {
        try { ctx_->synchronize(); } catch (...) {}
    }
}

bool DFlash2DraftModel::Load(Context& ctx,
                             const std::string& model_dir,
                             const DFlash2LoadOptions& options,
                             std::string* error_message) {
    auto fail = [&](const std::string& msg) {
        if (error_message) *error_message = msg;
        return false;
    };

    DFlash2Config cfg{};
    if (!LoadDFlash2Config(model_dir, cfg, error_message)) {
        return false;
    }

    ModelWeights lazy_weights;
    try {
        lazy_weights = LoadModelWeightsLazy(model_dir, &ctx, /*include_visual=*/false);
    } catch (const std::exception& e) {
        return fail(std::string("Failed to load DFlash2 safetensors: ") + e.what());
    }

    // Build normalized_name -> raw_name map and reject duplicates
    std::unordered_map<std::string, std::string> norm_to_raw;
    for (const auto& raw_name : lazy_weights.host_names()) {
        const std::string norm = normalize_dflash2_tensor_name(raw_name);
        if (!norm_to_raw.emplace(norm, raw_name).second) {
            return fail("Duplicate normalized DFlash2 tensor name: " + norm);
        }
    }

    // Build exact expected tensor spec table (strict: zero missing, zero unexpected)
    const int H = cfg.hidden_size;
    const int I = cfg.intermediate_size;
    const int q_dim = cfg.num_attention_heads * cfg.head_dim;
    const int kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    const int conv_proj_out = cfg.conv_proj_out_dim();
    const int fc_in = cfg.num_taps() * H;

    struct ExpectedSpec {
        std::string name;
        std::vector<int64_t> shape;
    };
    std::vector<ExpectedSpec> expected = {
        {"fc.weight", {H, fc_in}},
        {"hidden_norm.weight", {H}},
        {"norm.weight", {H}},
        {"candidate_selector.hidden_projection.weight", {cfg.selector_rank, H}},
        {"candidate_selector.predecessor_codebook", {cfg.vocab_size, cfg.selector_rank}},
        {"candidate_selector.successor_codebook", {cfg.vocab_size, cfg.selector_rank}},
    };
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        expected.push_back({p + "input_layernorm.weight", {H}});
        expected.push_back({p + "post_attention_layernorm.weight", {H}});
        expected.push_back({p + "attention_conv.base_kernel", {2, cfg.conv_kernel_size, H}});
        expected.push_back({p + "attention_conv.kernel_projection.weight", {conv_proj_out, H}});
        expected.push_back({p + "mlp_conv.base_kernel", {2, cfg.conv_kernel_size, H}});
        expected.push_back({p + "mlp_conv.kernel_projection.weight", {conv_proj_out, H}});
        expected.push_back({p + "self_attn.q_proj.weight", {q_dim, H}});
        expected.push_back({p + "self_attn.k_proj.weight", {kv_dim, H}});
        expected.push_back({p + "self_attn.v_proj.weight", {kv_dim, H}});
        expected.push_back({p + "self_attn.o_proj.weight", {H, q_dim}});
        expected.push_back({p + "self_attn.q_norm.weight", {cfg.head_dim}});
        expected.push_back({p + "self_attn.k_norm.weight", {cfg.head_dim}});
        expected.push_back({p + "mlp.gate_proj.weight", {I, H}});
        expected.push_back({p + "mlp.up_proj.weight", {I, H}});
        expected.push_back({p + "mlp.down_proj.weight", {H, I}});
    }

    std::unordered_set<std::string> expected_set;
    expected_set.reserve(expected.size());
    for (const auto& spec : expected) {
        expected_set.insert(spec.name);
        auto it = norm_to_raw.find(spec.name);
        if (it == norm_to_raw.end()) {
            return fail("Missing required DFlash2 tensor: " + spec.name);
        }
        const HostTensorView hv = lazy_weights.host_view(it->second);
        if (!hv.valid()) {
            return fail("Invalid host view for DFlash2 tensor: " + it->second);
        }
        if (hv.dtype != DT_BF16) {
            return fail("DFlash2 tensor " + spec.name + " must be BF16");
        }
        if (hv.shape != spec.shape) {
            std::ostringstream oss;
            oss << "DFlash2 tensor shape mismatch for " << spec.name << ": expected [";
            for (size_t i = 0; i < spec.shape.size(); ++i) {
                if (i) oss << ",";
                oss << spec.shape[i];
            }
            oss << "], got [";
            for (size_t i = 0; i < hv.shape.size(); ++i) {
                if (i) oss << ",";
                oss << hv.shape[i];
            }
            oss << "]";
            return fail(oss.str());
        }
    }

    // Strict: reject any unexpected/unrecognized tensor in the checkpoint!
    for (const auto& kv : norm_to_raw) {
        if (expected_set.find(kv.first) == expected_set.end()) {
            return fail("Unrecognized DFlash2 checkpoint tensor (strict mode rejects silent ignore): " + kv.second);
        }
    }

    // All checks passed! Upload weights to GPU (keeping codebooks on host if requested).
    size_t dev_bytes = 0;
    size_t host_bytes = 0;
    auto upload_tensor = [&](const std::string& norm_name) -> Tensor {
        const std::string& raw_name = norm_to_raw.at(norm_name);
        const HostTensorView hv = lazy_weights.host_view(raw_name);
        Tensor t = Tensor::allocate(ctx, hv.shape, aila::DType::bf16);
        ctx.memcpy_h2d(t.data(), hv.ptr, hv.bytes);
        dev_bytes += hv.bytes;
        return t;
    };

    ctx_ = &ctx;
    cfg_ = cfg;
    codebooks_on_host_ = options.codebooks_on_host;

    fc_w_ = upload_tensor("fc.weight");
    fc_.init(ctx, fc_w_, fc_in, H, /*preprocessed=*/false, /*prepare_gemv=*/false);
    hidden_norm_w_ = upload_tensor("hidden_norm.weight");
    final_norm_w_ = upload_tensor("norm.weight");

    layers_.clear();
    layers_.resize(static_cast<size_t>(cfg.num_hidden_layers));
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        auto& lw = layers_[static_cast<size_t>(l)];
        lw.input_ln_w = upload_tensor(p + "input_layernorm.weight");
        lw.post_attn_ln_w = upload_tensor(p + "post_attention_layernorm.weight");

        lw.attn_conv.base_kernel = upload_tensor(p + "attention_conv.base_kernel");
        lw.attn_conv.kernel_proj_w = upload_tensor(p + "attention_conv.kernel_projection.weight");
        lw.attn_conv.kernel_proj.init(ctx, lw.attn_conv.kernel_proj_w, H, conv_proj_out, false, false);

        lw.mlp_conv.base_kernel = upload_tensor(p + "mlp_conv.base_kernel");
        lw.mlp_conv.kernel_proj_w = upload_tensor(p + "mlp_conv.kernel_projection.weight");
        lw.mlp_conv.kernel_proj.init(ctx, lw.mlp_conv.kernel_proj_w, H, conv_proj_out, false, false);

        lw.q_proj_w = upload_tensor(p + "self_attn.q_proj.weight");
        lw.k_proj_w = upload_tensor(p + "self_attn.k_proj.weight");
        lw.v_proj_w = upload_tensor(p + "self_attn.v_proj.weight");
        lw.o_proj_w = upload_tensor(p + "self_attn.o_proj.weight");
        lw.q_proj.init(ctx, lw.q_proj_w, H, q_dim, false, false);
        lw.k_proj.init(ctx, lw.k_proj_w, H, kv_dim, false, false);
        lw.v_proj.init(ctx, lw.v_proj_w, H, kv_dim, false, false);
        lw.o_proj.init(ctx, lw.o_proj_w, q_dim, H, false, false);
        lw.q_norm_w = upload_tensor(p + "self_attn.q_norm.weight");
        lw.k_norm_w = upload_tensor(p + "self_attn.k_norm.weight");

        lw.gate_proj_w = upload_tensor(p + "mlp.gate_proj.weight");
        lw.up_proj_w = upload_tensor(p + "mlp.up_proj.weight");
        lw.down_proj_w = upload_tensor(p + "mlp.down_proj.weight");
        lw.gate_proj.init(ctx, lw.gate_proj_w, H, I, false, false);
        lw.up_proj.init(ctx, lw.up_proj_w, H, I, false, false);
        lw.down_proj.init(ctx, lw.down_proj_w, I, H, false, false);
    }

    selector_hidden_proj_w_ = upload_tensor("candidate_selector.hidden_projection.weight");
    selector_hidden_proj_.init(ctx, selector_hidden_proj_w_, H, cfg.selector_rank, false, false);

    const HostTensorView pred_hv = lazy_weights.host_view(norm_to_raw.at("candidate_selector.predecessor_codebook"));
    const HostTensorView succ_hv = lazy_weights.host_view(norm_to_raw.at("candidate_selector.successor_codebook"));
    if (codebooks_on_host_) {
        pred_codebook_host_ = reinterpret_cast<const bf16*>(pred_hv.ptr);
        succ_codebook_host_ = reinterpret_cast<const bf16*>(succ_hv.ptr);
        host_bytes += pred_hv.bytes + succ_hv.bytes;
        backing_weights_ = std::move(lazy_weights);
    } else {
        pred_codebook_dev_ = upload_tensor("candidate_selector.predecessor_codebook");
        succ_codebook_dev_ = upload_tensor("candidate_selector.successor_codebook");
        pred_codebook_host_ = nullptr;
        succ_codebook_host_ = nullptr;
    }

    weight_device_bytes_ = dev_bytes;
    weight_host_bytes_ = host_bytes;
    EnsureScratch(ctx, std::max(cfg.block_size, 64));
    ctx.synchronize();
    loaded_ = true;

    AILA_LOG_INFO("[DFlash2] Loaded %zu tensors: layers=%d hidden=%d inter=%d heads=%d/%d head_dim=%d "
                  "block=%d causal=%d sw=%d taps=%d selector=(rank=%d,topk=%d) vram=%.1fMB host=%.1fMB",
                  expected.size(), cfg.num_hidden_layers, H, I,
                  cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim,
                  cfg.block_size, cfg.is_causal ? 1 : 0, cfg.sliding_window, cfg.num_taps(),
                  cfg.selector_rank, cfg.selector_top_k,
                  static_cast<double>(dev_bytes) / (1024.0 * 1024.0),
                  static_cast<double>(host_bytes) / (1024.0 * 1024.0));
    return true;
}

void DFlash2DraftModel::EnsureScratch(Context& ctx, int max_ctx_chunk) {
    const int B = cfg_.block_size;
    const int H = cfg_.hidden_size;
    const int I = cfg_.intermediate_size;
    const int q_dim = cfg_.num_attention_heads * cfg_.head_dim;
    const int kv_dim = cfg_.num_key_value_heads * cfg_.head_dim;
    const int conv_out = cfg_.conv_proj_out_dim();
    const int proposals = cfg_.num_proposals();

    if (!h_buf_.valid()) {
        h_buf_ = Tensor::allocate(ctx, {B, H}, aila::DType::bf16);
        normed_buf_ = Tensor::allocate(ctx, {B, H}, aila::DType::bf16);
        conv_delta_buf_ = Tensor::allocate(ctx, {B, conv_out}, aila::DType::bf16);
        conv_out_buf_ = Tensor::allocate(ctx, {B, H}, aila::DType::bf16);
        q_buf_ = Tensor::allocate(ctx, {B, q_dim}, aila::DType::bf16);
        k_cur_buf_ = Tensor::allocate(ctx, {B, kv_dim}, aila::DType::bf16);
        v_cur_buf_ = Tensor::allocate(ctx, {B, kv_dim}, aila::DType::bf16);
        attn_out_buf_ = Tensor::allocate(ctx, {B, q_dim}, aila::DType::bf16);
        o_out_buf_ = Tensor::allocate(ctx, {B, H}, aila::DType::bf16);
        gate_buf_ = Tensor::allocate(ctx, {B, I}, aila::DType::bf16);
        up_buf_ = Tensor::allocate(ctx, {B, I}, aila::DType::bf16);
        mlp_out_buf_ = Tensor::allocate(ctx, {B, H}, aila::DType::bf16);
        draft_hidden_out_ = Tensor::allocate(ctx, {B, H}, aila::DType::bf16);

        selector_proj_h_ = Tensor::allocate(ctx, {proposals, cfg_.selector_rank}, aila::DType::bf16);
        const int chunks = ::ops::dflash2_topk_num_chunks(cfg_.vocab_size);
        topk_scratch_vals_ = Tensor::allocate(ctx, {proposals * chunks * cfg_.selector_top_k}, aila::DType::f32);
        topk_scratch_ids_ = Tensor::allocate(ctx, {proposals * chunks * cfg_.selector_top_k}, aila::DType::s32);
        topk_ids_dev_ = Tensor::allocate(ctx, {proposals, cfg_.selector_top_k}, aila::DType::s32);
        topk_vals_dev_ = Tensor::allocate(ctx, {proposals, cfg_.selector_top_k}, aila::DType::f32);
        selected_toks_dev_ = Tensor::allocate(ctx, {proposals}, aila::DType::s32);
    }
    if (max_ctx_chunk > scratch_ctx_cap_) {
        scratch_ctx_cap_ = max_ctx_chunk;
        ctx_proj_buf_ = Tensor::allocate(ctx, {scratch_ctx_cap_, H}, aila::DType::bf16);
        ctx_norm_buf_ = Tensor::allocate(ctx, {scratch_ctx_cap_, H}, aila::DType::bf16);
        ctx_k_buf_ = Tensor::allocate(ctx, {scratch_ctx_cap_, kv_dim}, aila::DType::bf16);
        ctx_v_buf_ = Tensor::allocate(ctx, {scratch_ctx_cap_, kv_dim}, aila::DType::bf16);
    }
}

void DFlash2DraftModel::RunLinear(Context& ctx, Linear& lin, const Tensor&,
                                  Tensor& in, Tensor& out, int rows, int, int) {
    lin.forward(ctx, in, out, rows);
}

std::unique_ptr<DFlash2DraftModel::State> DFlash2DraftModel::CreateState(
    Context& ctx, int max_seq_len) const {
    if (!loaded_) {
        throw std::runtime_error("DFlash2DraftModel::CreateState called before Load");
    }
    int kv_cap = std::max(max_seq_len, cfg_.block_size);
    if (cfg_.sliding_window > 0) {
        // Ring capacity only needs sliding_window + block_size (bounded VRAM for long contexts!)
        kv_cap = std::min(kv_cap, cfg_.sliding_window + cfg_.block_size);
    }
    auto state = std::make_unique<State>();
    state->kv_capacity = kv_cap;
    state->prefix_len = 0;
    state->layers.resize(static_cast<size_t>(cfg_.num_hidden_layers));
    size_t total_bytes = 0;
    for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
        state->layers[static_cast<size_t>(l)].k =
            Tensor::allocate(ctx, {kv_cap, cfg_.num_key_value_heads, cfg_.head_dim}, aila::DType::bf16);
        state->layers[static_cast<size_t>(l)].v =
            Tensor::allocate(ctx, {kv_cap, cfg_.num_key_value_heads, cfg_.head_dim}, aila::DType::bf16);
        total_bytes += state->layers[static_cast<size_t>(l)].k.size_bytes() +
                       state->layers[static_cast<size_t>(l)].v.size_bytes();
    }
    state->device_bytes = total_bytes;
    return state;
}

void DFlash2DraftModel::AppendTargetContext(Context& ctx,
                                            State& state,
                                            const bf16* target_hidden_concat_dev,
                                            int start_pos,
                                            int count) {
    if (!loaded_ || count <= 0) return;
    if (cfg_.sliding_window <= 0 && start_pos + count > state.kv_capacity) {
        throw std::runtime_error("DFlash2DraftModel::AppendTargetContext exceeded KV capacity");
    }
    const int H = cfg_.hidden_size;
    const int fc_in = cfg_.num_taps() * H;
    const int kv_dim = cfg_.num_key_value_heads * cfg_.head_dim;

    // If sliding_window > 0 and count exceeds kv_capacity, only the tail window is visible.
    int offset = 0;
    if (cfg_.sliding_window > 0 && count > state.kv_capacity) {
        offset = count - state.kv_capacity;
    }

    int remaining = count - offset;
    int cur_pos = start_pos + offset;
    const bf16* cur_src = target_hidden_concat_dev + static_cast<size_t>(offset) * static_cast<size_t>(fc_in);

    while (remaining > 0) {
        const int chunk = std::min(remaining, scratch_ctx_cap_);
        auto in_view = Tensor::view(ctx, const_cast<bf16*>(cur_src), {chunk, fc_in}, aila::DType::bf16);
        auto proj_view = Tensor::view(ctx, ctx_proj_buf_.data(), {chunk, H}, aila::DType::bf16);
        auto norm_view = Tensor::view(ctx, ctx_norm_buf_.data(), {chunk, H}, aila::DType::bf16);
        auto k_view = Tensor::view(ctx, ctx_k_buf_.data(), {chunk, kv_dim}, aila::DType::bf16);
        auto v_view = Tensor::view(ctx, ctx_v_buf_.data(), {chunk, kv_dim}, aila::DType::bf16);

        RunLinear(ctx, fc_, fc_w_, in_view, proj_view, chunk, H, fc_in);
        ::ops::rms_norm(ctx, proj_view, hidden_norm_w_, cfg_.rms_norm_eps, norm_view, chunk, H);

        for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
            auto& lw = layers_[static_cast<size_t>(l)];
            auto& kv = state.layers[static_cast<size_t>(l)];
            RunLinear(ctx, lw.k_proj, lw.k_proj_w, norm_view, k_view, chunk, kv_dim, H);
            RunLinear(ctx, lw.v_proj, lw.v_proj_w, norm_view, v_view, chunk, kv_dim, H);
            ::ops::dflash2_write_ctx_kv_bf16(
                ctx,
                ctx_k_buf_.data_as<bf16>(),
                ctx_v_buf_.data_as<bf16>(),
                lw.k_norm_w.data_as<bf16>(),
                kv.k.data_as<bf16>(),
                kv.v.data_as<bf16>(),
                chunk,
                cfg_.num_key_value_heads,
                cfg_.head_dim,
                cur_pos,
                state.kv_capacity,
                cfg_.rope_theta,
                cfg_.rms_norm_eps);
        }

        remaining -= chunk;
        cur_pos += chunk;
        cur_src += static_cast<size_t>(chunk) * static_cast<size_t>(fc_in);
    }
    state.prefix_len = start_pos + count;
}

Tensor& DFlash2DraftModel::ForwardBlock(Context& ctx,
                                        const State& state,
                                        const bf16* block_embeds_dev,
                                        int start_pos) {
    if (!loaded_) {
        throw std::runtime_error("DFlash2DraftModel::ForwardBlock called before Load");
    }
    const int B = cfg_.block_size;
    const int H = cfg_.hidden_size;
    const int I = cfg_.intermediate_size;
    const int q_dim = cfg_.num_attention_heads * cfg_.head_dim;
    const int kv_dim = cfg_.num_key_value_heads * cfg_.head_dim;
    const int conv_out = cfg_.conv_proj_out_dim();
    const size_t bh = static_cast<size_t>(B) * static_cast<size_t>(H);

    ctx.queue().memcpy(h_buf_.data(), block_embeds_dev, bh * sizeof(bf16));

    for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
        auto& lw = layers_[static_cast<size_t>(l)];
        const auto& kv = state.layers[static_cast<size_t>(l)];

        // 1. Input RMSNorm -> Attention Grouped Conv prepare
        ::ops::rms_norm(ctx, h_buf_, lw.input_ln_w, cfg_.rms_norm_eps, normed_buf_, B, H);
        RunLinear(ctx, lw.attn_conv.kernel_proj, lw.attn_conv.kernel_proj_w,
                  normed_buf_, conv_delta_buf_, B, conv_out, H);
        ::ops::dflash2_grouped_conv_bf16(
            ctx,
            normed_buf_.data_as<bf16>(),
            conv_delta_buf_.data_as<bf16>(),
            lw.attn_conv.base_kernel.data_as<bf16>(),
            conv_out_buf_.data_as<bf16>(),
            B, H, B, cfg_.conv_kernel_size, cfg_.conv_group_size, /*side=*/0);

        // 2. QKV projections + Q/K RMSNorm + 1D RoPE
        RunLinear(ctx, lw.q_proj, lw.q_proj_w, conv_out_buf_, q_buf_, B, q_dim, H);
        RunLinear(ctx, lw.k_proj, lw.k_proj_w, conv_out_buf_, k_cur_buf_, B, kv_dim, H);
        RunLinear(ctx, lw.v_proj, lw.v_proj_w, conv_out_buf_, v_cur_buf_, B, kv_dim, H);

        ::ops::dflash2_head_rmsnorm_rope_bf16(
            ctx, q_buf_.data_as<bf16>(), lw.q_norm_w.data_as<bf16>(), q_buf_.data_as<bf16>(),
            B, cfg_.num_attention_heads, cfg_.head_dim, start_pos, cfg_.rope_theta, cfg_.rms_norm_eps);
        ::ops::dflash2_head_rmsnorm_rope_bf16(
            ctx, k_cur_buf_.data_as<bf16>(), lw.k_norm_w.data_as<bf16>(), k_cur_buf_.data_as<bf16>(),
            B, cfg_.num_key_value_heads, cfg_.head_dim, start_pos, cfg_.rope_theta, cfg_.rms_norm_eps);

        // 3. GQA Block Attention over [Draft KV Cache (0..start_pos) | cur block]
        ::ops::dflash2_block_attention_bf16(
            ctx,
            q_buf_.data_as<bf16>(),
            k_cur_buf_.data_as<bf16>(),
            v_cur_buf_.data_as<bf16>(),
            kv.k.data_as<bf16>(),
            kv.v.data_as<bf16>(),
            attn_out_buf_.data_as<bf16>(),
            B,
            start_pos,
            state.kv_capacity,
            cfg_.num_attention_heads,
            cfg_.num_key_value_heads,
            cfg_.head_dim,
            cfg_.is_causal,
            cfg_.sliding_window);

        // 4. O projection -> Attention Grouped Conv finish -> Residual Add
        RunLinear(ctx, lw.o_proj, lw.o_proj_w, attn_out_buf_, o_out_buf_, B, H, q_dim);
        ::ops::dflash2_grouped_conv_bf16(
            ctx,
            o_out_buf_.data_as<bf16>(),
            conv_delta_buf_.data_as<bf16>(),
            lw.attn_conv.base_kernel.data_as<bf16>(),
            conv_out_buf_.data_as<bf16>(),
            B, H, B, cfg_.conv_kernel_size, cfg_.conv_group_size, /*side=*/1);
        ::ops::dflash2_add_bf16(ctx, h_buf_.data_as<bf16>(), conv_out_buf_.data_as<bf16>(),
                              h_buf_.data_as<bf16>(), bh);

        // 5. Post-Attention RMSNorm -> MLP Grouped Conv prepare
        ::ops::rms_norm(ctx, h_buf_, lw.post_attn_ln_w, cfg_.rms_norm_eps, normed_buf_, B, H);
        RunLinear(ctx, lw.mlp_conv.kernel_proj, lw.mlp_conv.kernel_proj_w,
                  normed_buf_, conv_delta_buf_, B, conv_out, H);
        ::ops::dflash2_grouped_conv_bf16(
            ctx,
            normed_buf_.data_as<bf16>(),
            conv_delta_buf_.data_as<bf16>(),
            lw.mlp_conv.base_kernel.data_as<bf16>(),
            conv_out_buf_.data_as<bf16>(),
            B, H, B, cfg_.conv_kernel_size, cfg_.conv_group_size, /*side=*/0);

        // 6. SwiGLU MLP -> MLP Grouped Conv finish -> Residual Add
        RunLinear(ctx, lw.gate_proj, lw.gate_proj_w, conv_out_buf_, gate_buf_, B, I, H);
        RunLinear(ctx, lw.up_proj, lw.up_proj_w, conv_out_buf_, up_buf_, B, I, H);
        ::ops::swiglu(ctx, gate_buf_, up_buf_, gate_buf_, B * I);
        RunLinear(ctx, lw.down_proj, lw.down_proj_w, gate_buf_, mlp_out_buf_, B, H, I);

        ::ops::dflash2_grouped_conv_bf16(
            ctx,
            mlp_out_buf_.data_as<bf16>(),
            conv_delta_buf_.data_as<bf16>(),
            lw.mlp_conv.base_kernel.data_as<bf16>(),
            conv_out_buf_.data_as<bf16>(),
            B, H, B, cfg_.conv_kernel_size, cfg_.conv_group_size, /*side=*/1);
        ::ops::dflash2_add_bf16(ctx, h_buf_.data_as<bf16>(), conv_out_buf_.data_as<bf16>(),
                              h_buf_.data_as<bf16>(), bh);
    }

    ::ops::rms_norm(ctx, h_buf_, final_norm_w_, cfg_.rms_norm_eps, draft_hidden_out_, B, H);
    return draft_hidden_out_;
}

void DFlash2DraftModel::SelectTokensFromTopK(Context& ctx,
                                             const bf16* pred_hidden_dev,
                                             const int32_t* cand_ids_dev,
                                             const float* unary_vals_dev,
                                             int anchor_token_id,
                                             std::vector<int32_t>& out_tokens) {
    const int proposals = cfg_.num_proposals();
    const int K = cfg_.selector_top_k;
    const int R = cfg_.selector_rank;
    auto pred_view = Tensor::view(ctx, const_cast<bf16*>(pred_hidden_dev),
                                  {proposals, cfg_.hidden_size}, aila::DType::bf16);
    RunLinear(ctx, selector_hidden_proj_, selector_hidden_proj_w_,
              pred_view, selector_proj_h_, proposals, R, cfg_.hidden_size);

    out_tokens.resize(static_cast<size_t>(proposals));
    if (codebooks_on_host_) {
        std::vector<bf16> proj_h_host(static_cast<size_t>(proposals) * static_cast<size_t>(R));
        std::vector<int32_t> cand_ids_host(static_cast<size_t>(proposals) * static_cast<size_t>(K));
        std::vector<float> unary_vals_host(static_cast<size_t>(proposals) * static_cast<size_t>(K));
        ctx.memcpy_d2h(proj_h_host.data(), selector_proj_h_.data(), proj_h_host.size() * sizeof(bf16));
        ctx.memcpy_d2h(cand_ids_host.data(), cand_ids_dev, cand_ids_host.size() * sizeof(int32_t));
        ctx.memcpy_d2h(unary_vals_host.data(), unary_vals_dev, unary_vals_host.size() * sizeof(float));
        ::ops::dflash2_selector_greedy_host(
            proj_h_host.data(),
            cand_ids_host.data(),
            unary_vals_host.data(),
            pred_codebook_host_,
            succ_codebook_host_,
            proposals, K, R, cfg_.vocab_size, anchor_token_id,
            out_tokens.data());
    } else {
        ::ops::dflash2_selector_greedy_device(
            ctx,
            selector_proj_h_.data_as<bf16>(),
            cand_ids_dev,
            unary_vals_dev,
            pred_codebook_dev_.data_as<bf16>(),
            succ_codebook_dev_.data_as<bf16>(),
            proposals, K, R, cfg_.vocab_size, anchor_token_id,
            selected_toks_dev_.data_as<int32_t>());
        ctx.memcpy_d2h(out_tokens.data(), selected_toks_dev_.data(),
                       static_cast<size_t>(proposals) * sizeof(int32_t));
    }
}

void DFlash2DraftModel::SelectTokensFromLogits(Context& ctx,
                                               const bf16* pred_hidden_dev,
                                               const bf16* unary_logits_dev,
                                               int anchor_token_id,
                                               std::vector<int32_t>& out_tokens) {
    const int proposals = cfg_.num_proposals();
    ::ops::dflash2_row_topk_bf16(
        ctx,
        unary_logits_dev,
        proposals,
        cfg_.vocab_size,
        cfg_.selector_top_k,
        cfg_.output_multiplier,
        cfg_.final_logit_softcapping,
        topk_scratch_vals_.data_as<float>(),
        topk_scratch_ids_.data_as<int32_t>(),
        topk_ids_dev_.data_as<int32_t>(),
        topk_vals_dev_.data_as<float>());
    SelectTokensFromTopK(
        ctx,
        pred_hidden_dev,
        topk_ids_dev_.data_as<int32_t>(),
        topk_vals_dev_.data_as<float>(),
        anchor_token_id,
        out_tokens);
}

} // namespace aila
