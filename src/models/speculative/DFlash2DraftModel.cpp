#include "DFlash2DraftModel.hpp"
#include "ops/speculative/DFlash2L0Ops.hpp"
#include "ops/speculative/DFlash2Ops.hpp"
#include "base/EnvUtils.hpp"
#include <aurex/aurex.hpp>
#include <aurex/ops.hpp>
#include <aurex/ops_gemm_ext.hpp>
#include <aurex/ops_hc_moe.hpp>
#include <aurex/ops_mlx_quant.hpp>
#include <aurex/ops_moe_quant.hpp>
#include <level_zero/ze_api.h>
#include <thread>
#include "base/Profiling.hpp"
#include "simdjson.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <limits>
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
    const fs::path cfg_path = fs::u8path(model_dir) / "config.json";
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

    // Optional native quantization metadata (e.g. fractional_q4 packed INT4 drafter)
    simdjson::dom::element qc_el;
    if (root.at_key("quantization_config").get(qc_el) == simdjson::SUCCESS && qc_el.is_object()) {
        simdjson::dom::object qc;
        if (qc_el.get_object().get(qc) == simdjson::SUCCESS) {
            simdjson::dom::element qm_el;
            if (qc.at_key("quant_method").get(qm_el) == simdjson::SUCCESS) {
                std::string_view qm;
                if (qm_el.get_string().get(qm) == simdjson::SUCCESS && qm == "fractional_q4") {
                    int bits = 0, gs = 0;
                    read_int_field(qc, "bits", bits);
                    read_int_field(qc, "group_size", gs);
                    if (bits != 4 || gs != 256) {
                        return fail("DFlash2Config: fractional_q4 requires bits=4 and group_size=256");
                    }
                    cfg.is_fractional_q4 = true;
                    cfg.quant_bits = bits;
                    cfg.quant_group_size = gs;
                }
            }
        }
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

struct DFlash2DraftModel::DraftL0Plan {
    static constexpr int kMaxEntries = 8;
    struct Entry {
        ze_command_list_handle_t cl = nullptr;
        uint64_t last_used = 0;
        uint64_t state_id = 0;
        uint64_t alloc_gen = 0;
        const void* state_k0 = nullptr;
        const void* state_v0 = nullptr;
        int kv_capacity = 0;
        DFlash2LmHeadL0Desc lm_head{};
        const void* logits_dev = nullptr;
        bool use_host_anchor = false;
        const void* mask_embeds_dev = nullptr;
        const void* block_embeds_dev_fallback = nullptr;
        bool codebooks_on_host = false;
    };
    aurex::Context* actx = nullptr;
    std::array<Entry, kMaxEntries> entries{};
    uint64_t use_clock = 0;
    std::unique_ptr<aurex::EventPool> events;

    int32_t* d_prefix_len = nullptr;
    int32_t* h_prefix_len = nullptr;
    bf16* h_anchor_embed = nullptr;
    bf16* h_selector_proj = nullptr;
    int32_t* h_topk_ids = nullptr;
    float* h_topk_vals = nullptr;
    float* attn_partial_o = nullptr;
    float* attn_partial_m = nullptr;
    float* attn_partial_l = nullptr;
    uint64_t* h_prof_ts = nullptr;
    double prof_tick_ns = 0.0;
    double prof_backbone_ms = 0.0;
    double prof_lmhead_ms = 0.0;
    double prof_topk_ms = 0.0;
    double prof_sel_ms = 0.0;
    double prof_total_ms = 0.0;
    double prof_l0_attn_ms = 0.0;
    double prof_l0_mlp_ms = 0.0;
    double prof_l0_other_ms = 0.0;
    int prof_steps = 0;

    void DestroyEntry(Entry& e) {
        if (e.cl) {
            if (actx) {
                (void)zeCommandQueueSynchronize(actx->ze_compute_queue(), UINT64_MAX);
            }
            (void)zeCommandListDestroy(e.cl);
            e.cl = nullptr;
        }
        e.state_id = 0;
        e.last_used = 0;
    }

    void DestroyCommandList() {
        bool any = false;
        for (const auto& e : entries) { if (e.cl) { any = true; break; } }
        if (any && actx) {
            (void)zeCommandQueueSynchronize(actx->ze_compute_queue(), UINT64_MAX);
        }
        for (auto& e : entries) {
            if (e.cl) {
                (void)zeCommandListDestroy(e.cl);
                e.cl = nullptr;
            }
            e.state_id = 0;
            e.last_used = 0;
        }
    }

    ~DraftL0Plan() {
        DestroyCommandList();
        events.reset();
        if (actx) {
            auto& q = actx->sycl_queue();
            if (d_prefix_len) { sycl::free(d_prefix_len, q); d_prefix_len = nullptr; }
            if (h_prefix_len) { sycl::free(h_prefix_len, q); h_prefix_len = nullptr; }
            if (h_anchor_embed) { sycl::free(h_anchor_embed, q); h_anchor_embed = nullptr; }
            if (h_selector_proj) { sycl::free(h_selector_proj, q); h_selector_proj = nullptr; }
            if (h_topk_ids) { sycl::free(h_topk_ids, q); h_topk_ids = nullptr; }
            if (h_topk_vals) { sycl::free(h_topk_vals, q); h_topk_vals = nullptr; }
            if (attn_partial_o) { sycl::free(attn_partial_o, q); attn_partial_o = nullptr; }
            if (attn_partial_m) { sycl::free(attn_partial_m, q); attn_partial_m = nullptr; }
            if (attn_partial_l) { sycl::free(attn_partial_l, q); attn_partial_l = nullptr; }
            if (h_prof_ts) { sycl::free(h_prof_ts, q); h_prof_ts = nullptr; }
        }
    }
};

DFlash2DraftModel::DFlash2DraftModel() = default;

struct DFlash2DraftModel::CtxL0Plan {
    static constexpr int kMaxEntries = 8;
    struct Entry {
        ze_command_list_handle_t cls[16]{};
        uint64_t last_used = 0;
        uint64_t state_id = 0;
        uint64_t alloc_gen = 0;
        const void* state_k0 = nullptr;
        const void* state_v0 = nullptr;
        int kv_capacity = 0;
        const void* src_dev = nullptr;
    };
    aurex::Context* actx = nullptr;
    std::array<Entry, kMaxEntries> entries{};
    uint64_t use_clock = 0;
    std::unique_ptr<aurex::EventPool> events;
    int32_t* d_start_pos = nullptr;
    int32_t* h_start_pos = nullptr;
    bool pending = false;

    void WaitPending() {
        if (pending && events) {
            (void)zeEventHostSynchronize(events->event(0), UINT64_MAX);
            pending = false;
        }
    }

    void DestroyEntry(Entry& e) {
        WaitPending();
        bool any = false;
        for (int i = 0; i < 16; ++i) { if (e.cls[i]) { any = true; break; } }
        if (any && actx) {
            (void)zeCommandQueueSynchronize(actx->ze_compute_queue(), UINT64_MAX);
        }
        for (int i = 0; i < 16; ++i) {
            if (e.cls[i]) {
                (void)zeCommandListDestroy(e.cls[i]);
                e.cls[i] = nullptr;
            }
        }
        e.state_id = 0;
        e.last_used = 0;
    }

    void DestroyCommandLists() {
        WaitPending();
        if (actx) {
            (void)zeCommandQueueSynchronize(actx->ze_compute_queue(), UINT64_MAX);
        }
        for (auto& e : entries) {
            for (int i = 0; i < 16; ++i) {
                if (e.cls[i]) {
                    (void)zeCommandListDestroy(e.cls[i]);
                    e.cls[i] = nullptr;
                }
            }
            e.state_id = 0;
            e.last_used = 0;
        }
    }

    ~CtxL0Plan() {
        DestroyCommandLists();
        events.reset();
        if (actx) {
            auto& q = actx->sycl_queue();
            if (d_start_pos) { sycl::free(d_start_pos, q); d_start_pos = nullptr; }
            if (h_start_pos) { sycl::free(h_start_pos, q); h_start_pos = nullptr; }
        }
    }
};

DFlash2DraftModel::~DFlash2DraftModel() {
    WaitPendingContextSync();
    WaitPendingL0ContextSync();
    ctx_l0_plan_.reset();
    l0_plan_.reset();
    if (ctx_) {
        try { ctx_->synchronize(); } catch (...) {}
    }
}

void DFlash2DraftModel::WaitPendingL0ContextSync() {
    if (ctx_l0_plan_) {
        ctx_l0_plan_->WaitPending();
    }
}

namespace {
void pack_draft_kv_range_d2h(Context& ctx,
                              const DFlash2DraftModel::State& state,
                              int kv_dim,
                              int start_pos,
                              int count,
                              std::vector<bf16>& out) {
    if (count <= 0 || state.kv_capacity <= 0 || state.layers.empty()) {
        out.clear();
        return;
    }
    const int num_layers = static_cast<int>(state.layers.size());
    const size_t row_elems = static_cast<size_t>(kv_dim);
    const size_t layer_elems = 2u * static_cast<size_t>(count) * row_elems;
    out.resize(static_cast<size_t>(num_layers) * layer_elems);
    const int cap = state.kv_capacity;
    const int ring0 = start_pos % cap;
    const int first = std::min(count, cap - ring0);
    const int second = count - first;
    sycl::event last_ev{};
    for (int l = 0; l < num_layers; ++l) {
        const auto& lk = state.layers[static_cast<size_t>(l)];
        bf16* dst_k = out.data() + static_cast<size_t>(l) * layer_elems;
        bf16* dst_v = dst_k + static_cast<size_t>(count) * row_elems;
        const bf16* src_k = lk.k.data_as<bf16>();
        const bf16* src_v = lk.v.data_as<bf16>();
        last_ev = ctx.memcpy_d2h_async(dst_k, src_k + static_cast<size_t>(ring0) * row_elems,
                                     static_cast<size_t>(first) * row_elems * sizeof(bf16));
        last_ev = ctx.memcpy_d2h_async(dst_v, src_v + static_cast<size_t>(ring0) * row_elems,
                                     static_cast<size_t>(first) * row_elems * sizeof(bf16));
        if (second > 0) {
            last_ev = ctx.memcpy_d2h_async(dst_k + static_cast<size_t>(first) * row_elems, src_k,
                                         static_cast<size_t>(second) * row_elems * sizeof(bf16));
            last_ev = ctx.memcpy_d2h_async(dst_v + static_cast<size_t>(first) * row_elems, src_v,
                                         static_cast<size_t>(second) * row_elems * sizeof(bf16));
        }
    }
    last_ev.wait_and_throw();
}

sycl::event unpack_draft_kv_range_h2d(Context& ctx,
                                      DFlash2DraftModel::State& state,
                                      int kv_dim,
                                      int start_pos,
                                      int count,
                                      const std::vector<bf16>& src) {
    if (count <= 0 || state.kv_capacity <= 0 || state.layers.empty()) return {};
    const int num_layers = static_cast<int>(state.layers.size());
    const size_t row_elems = static_cast<size_t>(kv_dim);
    const size_t layer_elems = 2u * static_cast<size_t>(count) * row_elems;
    const int cap = state.kv_capacity;
    const int ring0 = start_pos % cap;
    const int first = std::min(count, cap - ring0);
    const int second = count - first;
    sycl::event last_ev{};
    for (int l = 0; l < num_layers; ++l) {
        auto& lk = state.layers[static_cast<size_t>(l)];
        const bf16* src_k = src.data() + static_cast<size_t>(l) * layer_elems;
        const bf16* src_v = src_k + static_cast<size_t>(count) * row_elems;
        bf16* dst_k = lk.k.data_as<bf16>();
        bf16* dst_v = lk.v.data_as<bf16>();
        last_ev = ctx.memcpy_h2d_async(dst_k + static_cast<size_t>(ring0) * row_elems, src_k,
                                     static_cast<size_t>(first) * row_elems * sizeof(bf16));
        last_ev = ctx.memcpy_h2d_async(dst_v + static_cast<size_t>(ring0) * row_elems, src_v,
                                     static_cast<size_t>(first) * row_elems * sizeof(bf16));
        if (second > 0) {
            last_ev = ctx.memcpy_h2d_async(dst_k, src_k + static_cast<size_t>(first) * row_elems,
                                         static_cast<size_t>(second) * row_elems * sizeof(bf16));
            last_ev = ctx.memcpy_h2d_async(dst_v, src_v + static_cast<size_t>(first) * row_elems,
                                         static_cast<size_t>(second) * row_elems * sizeof(bf16));
        }
    }
    return last_ev;
}
} // namespace


namespace {

struct PdDFlash2DraftHeader {
    char magic[8];
    uint32_t version;
    int32_t prefix_len;
    int32_t start_pos;
    int32_t count;
    int32_t num_layers;
    int32_t num_kv_heads;
    int32_t head_dim;
    int32_t sliding_window;
    uint64_t payload_bytes;
};
static_assert(sizeof(PdDFlash2DraftHeader) == 48, "PdDFlash2DraftHeader layout must stay stable");
constexpr char kPdDFlash2Magic[8] = {'A', 'I', 'L', 'A', 'D', 'F', '2', '1'};
constexpr uint32_t kPdDFlash2Version = 1;

} // namespace

size_t DFlash2DraftModel::EstimatePdDraftBytes(const State& state) const {
    if (!loaded_ || state.gpu_suspended || state.prefix_len <= 0 ||
        state.layers.size() != layers_.size() || state.kv_capacity <= 0) {
        return 0;
    }
    const int keep = std::min(state.prefix_len, state.kv_capacity);
    const size_t kv_dim = static_cast<size_t>(cfg_.num_key_value_heads) * static_cast<size_t>(cfg_.head_dim);
    const size_t data_bytes = static_cast<size_t>(cfg_.num_hidden_layers) * 2u *
                              static_cast<size_t>(keep) * kv_dim * sizeof(bf16);
    if (data_bytes > (std::numeric_limits<size_t>::max)() - sizeof(PdDFlash2DraftHeader)) {
        throw std::overflow_error("PD DFlash2 draft transfer byte size overflow");
    }
    return sizeof(PdDFlash2DraftHeader) + data_bytes;
}

size_t DFlash2DraftModel::ExportPdDraftState(
    Context& ctx, State& state, void* dst, size_t capacity) {
    if (!loaded_ || state.gpu_suspended || state.prefix_len <= 0 ||
        state.layers.size() != layers_.size() || state.kv_capacity <= 0 || !dst) {
        return 0;
    }
    const auto t0 = std::chrono::steady_clock::now();
    WaitPendingContextSync();
    WaitPendingL0ContextSync();
    ctx.synchronize();

    const size_t required = EstimatePdDraftBytes(state);
    if (required == 0 || capacity < required) {
        return 0;
    }
    const int keep = std::min(state.prefix_len, state.kv_capacity);
    const int start_pos = state.prefix_len - keep;

    PdDFlash2DraftHeader hdr{};
    std::memcpy(hdr.magic, kPdDFlash2Magic, sizeof(kPdDFlash2Magic));
    hdr.version = kPdDFlash2Version;
    hdr.prefix_len = state.prefix_len;
    hdr.start_pos = start_pos;
    hdr.count = keep;
    hdr.num_layers = cfg_.num_hidden_layers;
    hdr.num_kv_heads = cfg_.num_key_value_heads;
    hdr.head_dim = cfg_.head_dim;
    hdr.sliding_window = cfg_.sliding_window;
    hdr.payload_bytes = static_cast<uint64_t>(required);

    uint8_t* out = static_cast<uint8_t*>(dst);
    std::memcpy(out, &hdr, sizeof(hdr));
    bf16* dataOut = reinterpret_cast<bf16*>(out + sizeof(hdr));

    const int kv_dim = cfg_.num_key_value_heads * cfg_.head_dim;
    const size_t row_elems = static_cast<size_t>(kv_dim);
    const size_t layer_elems = 2u * static_cast<size_t>(keep) * row_elems;
    const int cap = state.kv_capacity;
    const int ring0 = start_pos % cap;
    const int first = std::min(keep, cap - ring0);
    const int second = keep - first;
    sycl::event last_ev{};
    bool have_ev = false;
    for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
        const auto& lk = state.layers[static_cast<size_t>(l)];
        bf16* dst_k = dataOut + static_cast<size_t>(l) * layer_elems;
        bf16* dst_v = dst_k + static_cast<size_t>(keep) * row_elems;
        const bf16* src_k = lk.k.data_as<bf16>();
        const bf16* src_v = lk.v.data_as<bf16>();
        last_ev = ctx.memcpy_d2h_async(dst_k, src_k + static_cast<size_t>(ring0) * row_elems,
                                       static_cast<size_t>(first) * row_elems * sizeof(bf16));
        last_ev = ctx.memcpy_d2h_async(dst_v, src_v + static_cast<size_t>(ring0) * row_elems,
                                       static_cast<size_t>(first) * row_elems * sizeof(bf16));
        have_ev = true;
        if (second > 0) {
            last_ev = ctx.memcpy_d2h_async(dst_k + static_cast<size_t>(first) * row_elems, src_k,
                                           static_cast<size_t>(second) * row_elems * sizeof(bf16));
            last_ev = ctx.memcpy_d2h_async(dst_v + static_cast<size_t>(first) * row_elems, src_v,
                                           static_cast<size_t>(second) * row_elems * sizeof(bf16));
        }
    }
    if (have_ev) last_ev.wait_and_throw();

    const double ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();
    AILA_LOG_INFO("[Q4E PDTransfer] export_dflash2 len=%d range=[%d,%d) mb=%.2f ms=%.2f",
                  hdr.prefix_len, start_pos, hdr.prefix_len,
                  static_cast<double>(required) / (1024.0 * 1024.0), ms);
    return required;
}

bool DFlash2DraftModel::ImportPdDraftState(
    Context& ctx, State& state, const void* src, size_t size, int expectedTargetLength) {
    if (!loaded_ || state.gpu_suspended || state.layers.size() != layers_.size() ||
        state.kv_capacity <= 0 || !src || size < sizeof(PdDFlash2DraftHeader)) {
        return false;
    }
    const auto t0 = std::chrono::steady_clock::now();
    WaitPendingContextSync();
    WaitPendingL0ContextSync();
    ctx.synchronize();

    PdDFlash2DraftHeader hdr{};
    std::memcpy(&hdr, src, sizeof(hdr));
    if (std::memcmp(hdr.magic, kPdDFlash2Magic, sizeof(kPdDFlash2Magic)) != 0 ||
        hdr.version != kPdDFlash2Version) {
        AILA_LOG_WARN("[Q4E PDTransfer] import_dflash2 rejected: magic/version mismatch");
        return false;
    }
    if (hdr.prefix_len != expectedTargetLength || hdr.prefix_len <= 0 ||
        hdr.num_layers != cfg_.num_hidden_layers ||
        hdr.num_kv_heads != cfg_.num_key_value_heads ||
        hdr.head_dim != cfg_.head_dim ||
        hdr.count < 0 || hdr.count > state.kv_capacity ||
        hdr.start_pos < 0 || hdr.start_pos + hdr.count != hdr.prefix_len ||
        hdr.payload_bytes < sizeof(PdDFlash2DraftHeader) || hdr.payload_bytes > size) {
        AILA_LOG_WARN("[Q4E PDTransfer] import_dflash2 rejected: geometry mismatch (len=%d expected=%d range=[%d,+%d) cap=%d)",
                      hdr.prefix_len, expectedTargetLength, hdr.start_pos, hdr.count, state.kv_capacity);
        return false;
    }
    if (hdr.count < hdr.prefix_len &&
        !(cfg_.sliding_window > 0 && hdr.count >= cfg_.sliding_window)) {
        AILA_LOG_WARN("[Q4E PDTransfer] import_dflash2 rejected: incomplete prefix without sliding window (count=%d len=%d sw=%d)",
                      hdr.count, hdr.prefix_len, cfg_.sliding_window);
        return false;
    }

    const int kv_dim = cfg_.num_key_value_heads * cfg_.head_dim;
    const size_t row_elems = static_cast<size_t>(kv_dim);
    const size_t layer_elems = 2u * static_cast<size_t>(hdr.count) * row_elems;
    const size_t data_bytes = static_cast<size_t>(cfg_.num_hidden_layers) * layer_elems * sizeof(bf16);
    if (sizeof(PdDFlash2DraftHeader) + data_bytes > hdr.payload_bytes ||
        sizeof(PdDFlash2DraftHeader) + data_bytes > size) {
        AILA_LOG_WARN("[Q4E PDTransfer] import_dflash2 rejected: truncated payload");
        return false;
    }

    const bf16* dataIn = reinterpret_cast<const bf16*>(static_cast<const uint8_t*>(src) + sizeof(PdDFlash2DraftHeader));
    if (hdr.count > 0) {
        const int cap = state.kv_capacity;
        const int ring0 = hdr.start_pos % cap;
        const int first = std::min(hdr.count, cap - ring0);
        const int second = hdr.count - first;
        sycl::event last_ev{};
        bool have_ev = false;
        for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
            auto& lk = state.layers[static_cast<size_t>(l)];
            const bf16* src_k = dataIn + static_cast<size_t>(l) * layer_elems;
            const bf16* src_v = src_k + static_cast<size_t>(hdr.count) * row_elems;
            bf16* dst_k = lk.k.data_as<bf16>();
            bf16* dst_v = lk.v.data_as<bf16>();
            last_ev = ctx.memcpy_h2d_async(dst_k + static_cast<size_t>(ring0) * row_elems, src_k,
                                           static_cast<size_t>(first) * row_elems * sizeof(bf16));
            last_ev = ctx.memcpy_h2d_async(dst_v + static_cast<size_t>(ring0) * row_elems, src_v,
                                           static_cast<size_t>(first) * row_elems * sizeof(bf16));
            have_ev = true;
            if (second > 0) {
                last_ev = ctx.memcpy_h2d_async(dst_k, src_k + static_cast<size_t>(first) * row_elems,
                                               static_cast<size_t>(second) * row_elems * sizeof(bf16));
                last_ev = ctx.memcpy_h2d_async(dst_v, src_v + static_cast<size_t>(first) * row_elems,
                                               static_cast<size_t>(second) * row_elems * sizeof(bf16));
            }
        }
        if (have_ev) last_ev.wait_and_throw();
    }

    state.prefix_len = hdr.prefix_len;
    state.snapshots.clear();
    state.suspended_kv.clear();
    state.suspended_start_pos = 0;
    state.suspended_count = 0;
    ++state.alloc_gen;
    SaveSnapshot(ctx, state);

    const double ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();
    AILA_LOG_INFO("[Q4E PDTransfer] import_dflash2 len=%d range=[%d,%d) mb=%.2f ms=%.2f ok=1",
                  hdr.prefix_len, hdr.start_pos, hdr.prefix_len,
                  static_cast<double>(sizeof(PdDFlash2DraftHeader) + data_bytes) / (1024.0 * 1024.0), ms);
    return true;
}

void DFlash2DraftModel::SaveSnapshot(Context& ctx, State& state) {
    if (!loaded_ || state.gpu_suspended || state.prefix_len <= 0 ||
        state.layers.size() != layers_.size() || state.kv_capacity <= 0) {
        return;
    }
    WaitPendingContextSync();
    WaitPendingL0ContextSync();
    constexpr size_t kMaxSnapshots = 8;
    State::Snapshot* slot = nullptr;
    for (auto& snap : state.snapshots) {
        if (snap.length == state.prefix_len) {
            slot = &snap;
            break;
        }
    }
    if (!slot) {
        if (state.snapshots.size() < kMaxSnapshots) {
            state.snapshots.emplace_back();
            slot = &state.snapshots.back();
        } else {
            slot = &(*std::min_element(state.snapshots.begin(), state.snapshots.end(),
                [](const State::Snapshot& a, const State::Snapshot& b) { return a.length < b.length; }));
        }
    }
    const int keep = std::min(state.prefix_len, state.kv_capacity);
    slot->length = state.prefix_len;
    slot->count = keep;
    slot->start_pos = state.prefix_len - keep;
    const int kv_dim = cfg_.num_key_value_heads * cfg_.head_dim;
    pack_draft_kv_range_d2h(ctx, state, kv_dim, slot->start_pos, keep, slot->kv_host);
}

bool DFlash2DraftModel::RestoreSnapshot(Context& ctx, State& state, int target_len, bool was_valid) {
    WaitPendingContextSync();
    WaitPendingL0ContextSync();
    if (target_len <= 0) {
        state.prefix_len = 0;
        state.snapshots.clear();
        state.suspended_kv.clear();
        state.suspended_start_pos = 0;
        state.suspended_count = 0;
        return true;
    }
    auto prune_snapshots = [&](int len) {
        state.snapshots.erase(
            std::remove_if(state.snapshots.begin(), state.snapshots.end(),
                           [len](const State::Snapshot& s) { return s.length > len; }),
            state.snapshots.end());
    };
    if (!loaded_ || state.gpu_suspended || state.layers.size() != layers_.size() || state.kv_capacity <= 0) {
        state.prefix_len = target_len;
        prune_snapshots(target_len);
        return false;
    }
    for (const auto& snap : state.snapshots) {
        if (snap.length == target_len && snap.count > 0 && !snap.kv_host.empty()) {
            const int kv_dim = cfg_.num_key_value_heads * cfg_.head_dim;
            last_ctx_ev_ = unpack_draft_kv_range_h2d(ctx, state, kv_dim, snap.start_pos, snap.count, snap.kv_host);
            has_pending_ctx_ev_ = true;
            last_ctx_ev_.wait_and_throw();
            has_pending_ctx_ev_ = false;
            state.prefix_len = target_len;
            prune_snapshots(target_len);
            return true;
        }
    }
    const bool ring_intact = was_valid && target_len <= state.prefix_len &&
        (state.prefix_len <= state.kv_capacity ||
         (cfg_.sliding_window > 0 && target_len >= cfg_.sliding_window &&
          (state.prefix_len - target_len) <= (state.kv_capacity - cfg_.sliding_window)));
    state.prefix_len = target_len;
    prune_snapshots(target_len);
    return ring_intact;
}

void DFlash2DraftModel::SuspendState(Context& ctx, State& state) {
    if (!loaded_ || state.gpu_suspended || state.layers.empty()) return;
    WaitPendingContextSync();
    WaitPendingL0ContextSync();
    if (state.prefix_len > 0 && state.kv_capacity > 0) {
        const int keep = std::min(state.prefix_len, state.kv_capacity);
        state.suspended_count = keep;
        state.suspended_start_pos = state.prefix_len - keep;
        const int kv_dim = cfg_.num_key_value_heads * cfg_.head_dim;
        pack_draft_kv_range_d2h(ctx, state, kv_dim, state.suspended_start_pos, keep, state.suspended_kv);
    } else {
        state.suspended_kv.clear();
        state.suspended_start_pos = 0;
        state.suspended_count = 0;
    }
    for (auto& lk : state.layers) {
        lk.k = Tensor();
        lk.v = Tensor();
    }
    state.device_bytes = 0;
    state.gpu_suspended = true;
}

void DFlash2DraftModel::ResumeState(Context& ctx, State& state) {
    if (!loaded_ || !state.gpu_suspended || state.layers.size() != layers_.size() || state.kv_capacity <= 0) return;
    size_t total_bytes = 0;
    for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
        state.layers[static_cast<size_t>(l)].k =
            Tensor::allocate(ctx, {state.kv_capacity, cfg_.num_key_value_heads, cfg_.head_dim}, aila::DType::bf16);
        state.layers[static_cast<size_t>(l)].v =
            Tensor::allocate(ctx, {state.kv_capacity, cfg_.num_key_value_heads, cfg_.head_dim}, aila::DType::bf16);
        total_bytes += state.layers[static_cast<size_t>(l)].k.size_bytes() +
                       state.layers[static_cast<size_t>(l)].v.size_bytes();
    }
    if (state.suspended_count > 0 && !state.suspended_kv.empty()) {
        const int kv_dim = cfg_.num_key_value_heads * cfg_.head_dim;
        sycl::event ev = unpack_draft_kv_range_h2d(ctx, state, kv_dim, state.suspended_start_pos, state.suspended_count, state.suspended_kv);
        ev.wait_and_throw();
    }
    std::vector<bf16>().swap(state.suspended_kv);
    state.suspended_start_pos = 0;
    state.suspended_count = 0;
    state.device_bytes = total_bytes;
    ++state.alloc_gen;
    state.gpu_suspended = false;
}

void DFlash2DraftModel::WaitPendingContextSync() {
    if (has_pending_ctx_ev_) {
        try { last_ctx_ev_.wait_and_throw(); } catch (...) {}
        last_ctx_ev_ = sycl::event{};
        has_pending_ctx_ev_ = false;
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
        DataType dtype = DT_BF16;
    };
    const bool frac_q4 = cfg.is_fractional_q4;
    auto push_linear_spec = [&](std::vector<ExpectedSpec>& list, const std::string& base,
                                int64_t N, int64_t K, bool is_quant) {
        if (is_quant) {
            list.push_back({base + ".weight_packed", {N, K / 2}, DT_U8});
            list.push_back({base + ".weight_scale",  {N, K / cfg.quant_group_size}, DT_F16});
            list.push_back({base + ".weight_offset", {N, K / cfg.quant_group_size}, DT_F16});
        } else {
            list.push_back({base + ".weight", {N, K}, DT_BF16});
        }
    };
    std::vector<ExpectedSpec> expected;
    push_linear_spec(expected, "fc", H, fc_in, frac_q4);
    expected.push_back({"hidden_norm.weight", {H}, DT_BF16});
    expected.push_back({"norm.weight", {H}, DT_BF16});
    expected.push_back({"candidate_selector.hidden_projection.weight", {cfg.selector_rank, H}, DT_BF16});
    expected.push_back({"candidate_selector.predecessor_codebook", {cfg.vocab_size, cfg.selector_rank}, DT_BF16});
    expected.push_back({"candidate_selector.successor_codebook", {cfg.vocab_size, cfg.selector_rank}, DT_BF16});
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        expected.push_back({p + "input_layernorm.weight", {H}, DT_BF16});
        expected.push_back({p + "post_attention_layernorm.weight", {H}, DT_BF16});
        expected.push_back({p + "attention_conv.base_kernel", {2, cfg.conv_kernel_size, H}, DT_BF16});
        expected.push_back({p + "attention_conv.kernel_projection.weight", {conv_proj_out, H}, DT_BF16});
        expected.push_back({p + "mlp_conv.base_kernel", {2, cfg.conv_kernel_size, H}, DT_BF16});
        expected.push_back({p + "mlp_conv.kernel_projection.weight", {conv_proj_out, H}, DT_BF16});
        push_linear_spec(expected, p + "self_attn.q_proj", q_dim, H, frac_q4);
        push_linear_spec(expected, p + "self_attn.k_proj", kv_dim, H, frac_q4);
        push_linear_spec(expected, p + "self_attn.v_proj", kv_dim, H, frac_q4);
        push_linear_spec(expected, p + "self_attn.o_proj", H, q_dim, frac_q4);
        expected.push_back({p + "self_attn.q_norm.weight", {cfg.head_dim}, DT_BF16});
        expected.push_back({p + "self_attn.k_norm.weight", {cfg.head_dim}, DT_BF16});
        push_linear_spec(expected, p + "mlp.gate_proj", I, H, frac_q4);
        push_linear_spec(expected, p + "mlp.up_proj", I, H, frac_q4);
        push_linear_spec(expected, p + "mlp.down_proj", H, I, frac_q4);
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
        if (hv.dtype != spec.dtype) {
            return fail("DFlash2 tensor " + spec.name + " has unexpected dtype");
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

    // Multi-threaded host BF16 -> standard NF4 (group_size=64) quantizer matching Aurex kDevNf4Map.
    static constexpr float kNf4Map[16] = {
        -1.0f, -0.6961928009986877f, -0.5250730514526367f, -0.39491748809814453f,
        -0.28444138169288635f, -0.18477343022823334f, -0.09105003625154495f, 0.0f,
         0.07958029955625534f,  0.16093020141124725f,  0.24611230194568634f,  0.33791524171829224f,
         0.44070982933044434f,  0.5626170039176941f,   0.7229568362236023f,   1.0f,
    };
    static constexpr float kNf4Mid[15] = {
        0.5f * (kNf4Map[0]  + kNf4Map[1]),  0.5f * (kNf4Map[1]  + kNf4Map[2]),
        0.5f * (kNf4Map[2]  + kNf4Map[3]),  0.5f * (kNf4Map[3]  + kNf4Map[4]),
        0.5f * (kNf4Map[4]  + kNf4Map[5]),  0.5f * (kNf4Map[5]  + kNf4Map[6]),
        0.5f * (kNf4Map[6]  + kNf4Map[7]),  0.5f * (kNf4Map[7]  + kNf4Map[8]),
        0.5f * (kNf4Map[8]  + kNf4Map[9]),  0.5f * (kNf4Map[9]  + kNf4Map[10]),
        0.5f * (kNf4Map[10] + kNf4Map[11]), 0.5f * (kNf4Map[11] + kNf4Map[12]),
        0.5f * (kNf4Map[12] + kNf4Map[13]), 0.5f * (kNf4Map[13] + kNf4Map[14]),
        0.5f * (kNf4Map[14] + kNf4Map[15]),
    };
    auto bf16_to_f32 = [](uint16_t h) -> float {
        uint32_t u = static_cast<uint32_t>(h) << 16;
        float f;
        std::memcpy(&f, &u, sizeof(float));
        return f;
    };
    auto quant_nf4_code = [](float v) -> uint8_t {
        // Binary search on 15 midpoints -> exact nearest code in kNf4Map[0..15]
        uint8_t lo = 0, hi = 15;
        while (lo < hi) {
            uint8_t mid = static_cast<uint8_t>((lo + hi) >> 1);
            if (v > kNf4Mid[mid]) lo = static_cast<uint8_t>(mid + 1);
            else hi = mid;
        }
        return lo;
    };
    auto quantize_rows_nf4 = [&](const uint16_t* src, int N, int K,
                                 std::vector<uint8_t>& packed,
                                 std::vector<float>& absmax) {
        constexpr int kGs = 64;
        const int half_k = K / 2;
        const int ng = K / kGs;
        packed.resize(static_cast<size_t>(N) * static_cast<size_t>(half_k));
        absmax.resize(static_cast<size_t>(N) * static_cast<size_t>(ng));
        const int hw = std::max(1, std::min(8, static_cast<int>(std::thread::hardware_concurrency())));
        const int n_threads = (static_cast<int64_t>(N) * K >= 1048576) ? std::min(hw, N) : 1;
        auto worker = [&](int row0, int row1) {
            for (int n = row0; n < row1; ++n) {
                const uint16_t* row = src + static_cast<size_t>(n) * static_cast<size_t>(K);
                uint8_t* p_row = packed.data() + static_cast<size_t>(n) * static_cast<size_t>(half_k);
                float* s_row = absmax.data() + static_cast<size_t>(n) * static_cast<size_t>(ng);
                for (int g = 0; g < ng; ++g) {
                    const int k0 = g * kGs;
                    float amax = 0.0f;
                    for (int i = 0; i < kGs; ++i) {
                        const float v = std::abs(bf16_to_f32(row[k0 + i]));
                        if (v > amax) amax = v;
                    }
                    s_row[g] = amax;
                    const float inv = (amax > 0.0f) ? (1.0f / amax) : 0.0f;
                    uint8_t* pg = p_row + g * (kGs / 2);
                    for (int b = 0; b < kGs / 2; ++b) {
                        const uint8_t c0 = (amax > 0.0f) ? quant_nf4_code(bf16_to_f32(row[k0 + 2 * b]) * inv) : 7u;
                        const uint8_t c1 = (amax > 0.0f) ? quant_nf4_code(bf16_to_f32(row[k0 + 2 * b + 1]) * inv) : 7u;
                        pg[b] = static_cast<uint8_t>((c0 << 4) | (c1 & 0xFu));
                    }
                }
            }
        };
        if (n_threads <= 1) {
            worker(0, N);
        } else {
            std::vector<std::thread> ts;
            ts.reserve(static_cast<size_t>(n_threads));
            const int chunk = (N + n_threads - 1) / n_threads;
            for (int t = 0; t < n_threads; ++t) {
                int r0 = t * chunk;
                int r1 = std::min(N, r0 + chunk);
                if (r0 < r1) ts.emplace_back(worker, r0, r1);
            }
            for (auto& th : ts) th.join();
        }
    };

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

    const bool q_mlx_any = DFlash2QuantModeIsMlx(options.quant_mode);
    const int mlx_bits = DFlash2QuantModeMlxBits(options.quant_mode);
    const bool q_mlx_backbone = q_mlx_any;
    const bool q_mlx_fc = q_mlx_any;
    const bool q_mlx_aux = (options.quant_mode == DFlash2QuantMode::Mlx4AllLinear);

    const bool q_backbone = !q_mlx_any && (options.quant_mode != DFlash2QuantMode::BF16);
    const bool q_fc = !q_mlx_any && (options.quant_mode == DFlash2QuantMode::NF4BackboneFc ||
                                     options.quant_mode == DFlash2QuantMode::NF4AllLinear);
    const bool q_aux = !q_mlx_any && (options.quant_mode == DFlash2QuantMode::NF4AllLinear);

    auto quantize_rows_mlx = [&](const uint16_t* src, int N, int K, int bits,
                                 std::vector<uint32_t>& packed,
                                 std::vector<float>& scales_f32,
                                 std::vector<float>& biases_f32) {
        constexpr int kGs = 64;
        const int packed_cols = static_cast<int>((static_cast<int64_t>(K) * bits) / 32);
        const int ng = K / kGs;
        const float qmax = static_cast<float>((1u << bits) - 1u);
        packed.assign(static_cast<size_t>(N) * static_cast<size_t>(packed_cols), 0u);
        scales_f32.assign(static_cast<size_t>(N) * static_cast<size_t>(ng), 0.0f);
        biases_f32.assign(static_cast<size_t>(N) * static_cast<size_t>(ng), 0.0f);
        const int hw = std::max(1, std::min(8, static_cast<int>(std::thread::hardware_concurrency())));
        const int n_threads = (static_cast<int64_t>(N) * K >= 1048576) ? std::min(hw, N) : 1;
        auto worker = [&](int row0, int row1) {
            for (int n = row0; n < row1; ++n) {
                const uint16_t* row = src + static_cast<size_t>(n) * static_cast<size_t>(K);
                uint32_t* p_row = packed.data() + static_cast<size_t>(n) * static_cast<size_t>(packed_cols);
                float* s_row = scales_f32.data() + static_cast<size_t>(n) * static_cast<size_t>(ng);
                float* b_row = biases_f32.data() + static_cast<size_t>(n) * static_cast<size_t>(ng);
                for (int g = 0; g < ng; ++g) {
                    const int k0 = g * kGs;
                    float wmin = bf16_to_f32(row[k0]);
                    float wmax = wmin;
                    for (int i = 1; i < kGs; ++i) {
                        const float v = bf16_to_f32(row[k0 + i]);
                        if (v < wmin) wmin = v;
                        if (v > wmax) wmax = v;
                    }
                    const float span = wmax - wmin;
                    const float scale_raw = (span > 0.0f) ? (span / qmax) : 1.0f;
                    const float bias_raw = wmin;
                    float sc_eff = scale_raw;
                    float bi_eff = bias_raw;
                    if (options.nf4_bf16_scales) {
                        const float sc_b = static_cast<float>(bf16(scale_raw));
                        const float bi_b = static_cast<float>(bf16(bias_raw));
                        sc_eff = (span > 0.0f && sc_b == 0.0f) ? scale_raw : sc_b;
                        bi_eff = bi_b;
                    }
                    s_row[g] = sc_eff;
                    b_row[g] = bi_eff;
                    const float inv_s = (sc_eff > 0.0f) ? (1.0f / sc_eff) : 0.0f;
                    for (int i = 0; i < kGs; ++i) {
                        const int k = k0 + i;
                        int q = (sc_eff > 0.0f)
                            ? static_cast<int>(std::lround((bf16_to_f32(row[k]) - bi_eff) * inv_s))
                            : 0;
                        if (q < 0) q = 0;
                        if (q > static_cast<int>(qmax)) q = static_cast<int>(qmax);
                        const uint32_t uq = static_cast<uint32_t>(q);
                        const size_t bit_pos = static_cast<size_t>(k) * static_cast<size_t>(bits);
                        const size_t w_idx = bit_pos >> 5;
                        const uint32_t b_off = static_cast<uint32_t>(bit_pos & 31u);
                        p_row[w_idx] |= (uq << b_off);
                        if (b_off + static_cast<uint32_t>(bits) > 32u) {
                            p_row[w_idx + 1] |= (uq >> (32u - b_off));
                        }
                    }
                }
            }
        };
        if (n_threads <= 1) {
            worker(0, N);
        } else {
            std::vector<std::thread> ts;
            ts.reserve(static_cast<size_t>(n_threads));
            const int chunk = (N + n_threads - 1) / n_threads;
            for (int t = 0; t < n_threads; ++t) {
                int r0 = t * chunk;
                int r1 = std::min(N, r0 + chunk);
                if (r0 < r1) ts.emplace_back(worker, r0, r1);
            }
            for (auto& th : ts) th.join();
        }
    };

    auto upload_mlx_params = [&](MlxLinearWeight& out, int N, int K,
                                 const std::vector<float>& scales_f32,
                                 const std::vector<float>& biases_f32) {
        if (options.nf4_bf16_scales) {
            std::vector<bf16> s_b(scales_f32.size()), b_b(biases_f32.size());
            for (size_t i = 0; i < scales_f32.size(); ++i) {
                s_b[i] = bf16(scales_f32[i]);
                b_b[i] = bf16(biases_f32[i]);
            }
            out.scales = Tensor::allocate(ctx, {N, K / 64}, aila::DType::bf16);
            out.biases = Tensor::allocate(ctx, {N, K / 64}, aila::DType::bf16);
            ctx.memcpy_h2d(out.scales.data(), s_b.data(), s_b.size() * sizeof(bf16));
            ctx.memcpy_h2d(out.biases.data(), b_b.data(), b_b.size() * sizeof(bf16));
            dev_bytes += (s_b.size() + b_b.size()) * sizeof(bf16);
        } else {
            out.scales = Tensor::allocate(ctx, {N, K / 64}, aila::DType::f32);
            out.biases = Tensor::allocate(ctx, {N, K / 64}, aila::DType::f32);
            ctx.memcpy_h2d(out.scales.data(), scales_f32.data(), scales_f32.size() * sizeof(float));
            ctx.memcpy_h2d(out.biases.data(), biases_f32.data(), biases_f32.size() * sizeof(float));
            dev_bytes += (scales_f32.size() + biases_f32.size()) * sizeof(float);
        }
    };

    auto upload_mlx = [&](const std::string& norm_name, int N, int K, int bits) -> MlxLinearWeight {
        const HostTensorView hv = lazy_weights.host_view(norm_to_raw.at(norm_name));
        std::vector<uint32_t> packed;
        std::vector<float> scales_f32, biases_f32;
        quantize_rows_mlx(reinterpret_cast<const uint16_t*>(hv.ptr), N, K, bits, packed, scales_f32, biases_f32);
        const int packed_cols = static_cast<int>((static_cast<int64_t>(K) * bits) / 32);
        MlxLinearWeight out;
        out.out_features = N;
        out.in_features = K;
        out.bits = bits;
        out.group_size = 64;
        out.packed = Tensor::allocate(ctx, {N, packed_cols}, aila::DType::u32);
        ctx.memcpy_h2d(out.packed.data(), packed.data(), packed.size() * sizeof(uint32_t));
        dev_bytes += packed.size() * sizeof(uint32_t);
        upload_mlx_params(out, N, K, scales_f32, biases_f32);
        return out;
    };

    auto upload_gate_up_mlx = [&](const std::string& gate_name, const std::string& up_name,
                                  int inter, int hidden, int bits) -> MlxLinearWeight {
        const HostTensorView g_hv = lazy_weights.host_view(norm_to_raw.at(gate_name));
        const HostTensorView u_hv = lazy_weights.host_view(norm_to_raw.at(up_name));
        std::vector<uint32_t> g_p, u_p;
        std::vector<float> g_s, g_b, u_s, u_b;
        quantize_rows_mlx(reinterpret_cast<const uint16_t*>(g_hv.ptr), inter, hidden, bits, g_p, g_s, g_b);
        quantize_rows_mlx(reinterpret_cast<const uint16_t*>(u_hv.ptr), inter, hidden, bits, u_p, u_s, u_b);
        const int packed_cols = static_cast<int>((static_cast<int64_t>(hidden) * bits) / 32);
        MlxLinearWeight out;
        out.out_features = 2 * inter;
        out.in_features = hidden;
        out.bits = bits;
        out.group_size = 64;
        out.packed = Tensor::allocate(ctx, {2 * inter, packed_cols}, aila::DType::u32);
        const size_t half_p_bytes = g_p.size() * sizeof(uint32_t);
        ctx.memcpy_h2d(out.packed.data(), g_p.data(), half_p_bytes);
        ctx.memcpy_h2d(static_cast<uint8_t*>(out.packed.data()) + half_p_bytes, u_p.data(), half_p_bytes);
        dev_bytes += 2 * half_p_bytes;
        std::vector<float> s_all(g_s.size() + u_s.size());
        std::vector<float> b_all(g_b.size() + u_b.size());
        std::copy(g_s.begin(), g_s.end(), s_all.begin());
        std::copy(u_s.begin(), u_s.end(), s_all.begin() + static_cast<std::ptrdiff_t>(g_s.size()));
        std::copy(g_b.begin(), g_b.end(), b_all.begin());
        std::copy(u_b.begin(), u_b.end(), b_all.begin() + static_cast<std::ptrdiff_t>(g_b.size()));
        upload_mlx_params(out, 2 * inter, hidden, s_all, b_all);
        return out;
    };

    auto upload_nf4 = [&](const std::string& norm_name, int N, int K) -> Nf4LinearWeight {
        const HostTensorView hv = lazy_weights.host_view(norm_to_raw.at(norm_name));
        std::vector<uint8_t> packed;
        std::vector<float> absmax_f32;
        quantize_rows_nf4(reinterpret_cast<const uint16_t*>(hv.ptr), N, K, packed, absmax_f32);
        Nf4LinearWeight out;
        out.out_features = N;
        out.in_features = K;
        out.packed = Tensor::allocate(ctx, {N, K / 2}, aila::DType::u8);
        ctx.memcpy_h2d(out.packed.data(), packed.data(), packed.size());
        dev_bytes += packed.size();
        if (options.nf4_bf16_scales) {
            std::vector<bf16> absmax_bf16(absmax_f32.size());
            for (size_t i = 0; i < absmax_f32.size(); ++i) absmax_bf16[i] = bf16(absmax_f32[i]);
            out.absmax = Tensor::allocate(ctx, {N, K / 64}, aila::DType::bf16);
            ctx.memcpy_h2d(out.absmax.data(), absmax_bf16.data(), absmax_bf16.size() * sizeof(bf16));
            dev_bytes += absmax_bf16.size() * sizeof(bf16);
        } else {
            out.absmax = Tensor::allocate(ctx, {N, K / 64}, aila::DType::f32);
            ctx.memcpy_h2d(out.absmax.data(), absmax_f32.data(), absmax_f32.size() * sizeof(float));
            dev_bytes += absmax_f32.size() * sizeof(float);
        }
        return out;
    };

    auto upload_gate_up_nf4 = [&](const std::string& gate_name, const std::string& up_name,
                                  int inter, int hidden) -> Nf4LinearWeight {
        const HostTensorView g_hv = lazy_weights.host_view(norm_to_raw.at(gate_name));
        const HostTensorView u_hv = lazy_weights.host_view(norm_to_raw.at(up_name));
        std::vector<uint8_t> g_p, u_p;
        std::vector<float> g_s, u_s;
        quantize_rows_nf4(reinterpret_cast<const uint16_t*>(g_hv.ptr), inter, hidden, g_p, g_s);
        quantize_rows_nf4(reinterpret_cast<const uint16_t*>(u_hv.ptr), inter, hidden, u_p, u_s);
        const size_t half_p = g_p.size();
        const size_t half_s = g_s.size();
        Nf4LinearWeight out;
        out.out_features = 2 * inter;
        out.in_features = hidden;
        out.packed = Tensor::allocate(ctx, {2 * inter, hidden / 2}, aila::DType::u8);
        ctx.memcpy_h2d(out.packed.data(), g_p.data(), half_p);
        ctx.memcpy_h2d(static_cast<uint8_t*>(out.packed.data()) + half_p, u_p.data(), half_p);
        dev_bytes += 2 * half_p;
        if (options.nf4_bf16_scales) {
            std::vector<bf16> s_bf16(2 * half_s);
            for (size_t i = 0; i < half_s; ++i) s_bf16[i] = bf16(g_s[i]);
            for (size_t i = 0; i < half_s; ++i) s_bf16[half_s + i] = bf16(u_s[i]);
            out.absmax = Tensor::allocate(ctx, {2 * inter, hidden / 64}, aila::DType::bf16);
            ctx.memcpy_h2d(out.absmax.data(), s_bf16.data(), s_bf16.size() * sizeof(bf16));
            dev_bytes += s_bf16.size() * sizeof(bf16);
        } else {
            out.absmax = Tensor::allocate(ctx, {2 * inter, hidden / 64}, aila::DType::f32);
            ctx.memcpy_h2d(out.absmax.data(), g_s.data(), half_s * sizeof(float));
            ctx.memcpy_h2d(out.absmax.data_as<float>() + half_s, u_s.data(), half_s * sizeof(float));
            dev_bytes += 2 * half_s * sizeof(float);
        }
        return out;
    };

    auto fp16_to_f32 = [](uint16_t h) -> float {
        const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
        uint32_t exp = (h >> 10) & 0x1Fu;
        uint32_t mant = h & 0x03FFu;
        uint32_t bits = 0;
        if (exp == 0) {
            if (mant == 0) {
                bits = sign;
            } else {
                exp = 1;
                while ((mant & 0x0400u) == 0) {
                    mant <<= 1;
                    --exp;
                }
                mant &= 0x03FFu;
                bits = sign | ((exp + 112u) << 23) | (mant << 13);
            }
        } else if (exp == 31) {
            bits = sign | 0x7F800000u | (mant << 13);
        } else {
            bits = sign | ((exp + 112u) << 23) | (mant << 13);
        }
        float f;
        std::memcpy(&f, &bits, sizeof(float));
        return f;
    };

    const bool fracq4_bf16_scales = aila::env::read_flag("AILA_DFLASH2_FRACQ4_BF16_SCALES", true);
    const int fracq4_conv_bits = frac_q4 ? 4 : 0;
    auto build_fracq4_params = [&](const HostTensorView& sc_hv, const HostTensorView& off_hv,
                                   int N, int K,
                                   std::vector<float>& out_sc, std::vector<float>& out_bi) {
        const int ng = K / cfg.quant_group_size; // native group_size=256 (zero 4x expansion!)
        const uint16_t* sc_ptr = reinterpret_cast<const uint16_t*>(sc_hv.ptr);
        const uint16_t* off_ptr = reinterpret_cast<const uint16_t*>(off_hv.ptr);
        const size_t total_g = static_cast<size_t>(N) * static_cast<size_t>(ng);
        out_sc.resize(total_g);
        out_bi.resize(total_g);
        for (size_t i = 0; i < total_g; ++i) {
            const float s = fp16_to_f32(sc_ptr[i]);
            out_sc[i] = s;
            out_bi[i] = fp16_to_f32(off_ptr[i]) * s;
        }
    };
    auto upload_fracq4_params = [&](MlxLinearWeight& out, int N, int K,
                                    const std::vector<float>& sc_f32,
                                    const std::vector<float>& bi_f32) {
        const int ng = K / cfg.quant_group_size;
        if (fracq4_bf16_scales) {
            std::vector<bf16> s_b(sc_f32.size()), b_b(bi_f32.size());
            for (size_t i = 0; i < sc_f32.size(); ++i) {
                s_b[i] = bf16(sc_f32[i]);
                b_b[i] = bf16(bi_f32[i]);
            }
            out.scales = Tensor::allocate(ctx, {N, ng}, aila::DType::bf16);
            out.biases = Tensor::allocate(ctx, {N, ng}, aila::DType::bf16);
            ctx.memcpy_h2d(out.scales.data(), s_b.data(), s_b.size() * sizeof(bf16));
            ctx.memcpy_h2d(out.biases.data(), b_b.data(), b_b.size() * sizeof(bf16));
            dev_bytes += (s_b.size() + b_b.size()) * sizeof(bf16);
        } else {
            out.scales = Tensor::allocate(ctx, {N, ng}, aila::DType::f32);
            out.biases = Tensor::allocate(ctx, {N, ng}, aila::DType::f32);
            ctx.memcpy_h2d(out.scales.data(), sc_f32.data(), sc_f32.size() * sizeof(float));
            ctx.memcpy_h2d(out.biases.data(), bi_f32.data(), bi_f32.size() * sizeof(float));
            dev_bytes += (sc_f32.size() + bi_f32.size()) * sizeof(float);
        }
    };
    auto upload_fracq4_as_mlx = [&](const std::string& base, int N, int K) -> MlxLinearWeight {
        const HostTensorView p_hv = lazy_weights.host_view(norm_to_raw.at(base + ".weight_packed"));
        const HostTensorView s_hv = lazy_weights.host_view(norm_to_raw.at(base + ".weight_scale"));
        const HostTensorView o_hv = lazy_weights.host_view(norm_to_raw.at(base + ".weight_offset"));
        MlxLinearWeight out;
        out.out_features = N;
        out.in_features = K;
        out.bits = 4;
        out.group_size = cfg.quant_group_size; // native 256 (saves 114.3 MB VRAM)
        out.packed = Tensor::allocate(ctx, {N, K / 8}, aila::DType::u32);
        // U8 low_nibble_even_col matches little-endian U32 LSB-first 4-bit layout verbatim.
        ctx.memcpy_h2d(out.packed.data(), p_hv.ptr, p_hv.bytes);
        dev_bytes += p_hv.bytes;
        std::vector<float> sc_f32, bi_f32;
        build_fracq4_params(s_hv, o_hv, N, K, sc_f32, bi_f32);
        upload_fracq4_params(out, N, K, sc_f32, bi_f32);
        return out;
    };
    auto upload_gate_up_fracq4_as_mlx = [&](const std::string& g_base, const std::string& u_base,
                                            int inter, int hidden) -> MlxLinearWeight {
        const HostTensorView gp_hv = lazy_weights.host_view(norm_to_raw.at(g_base + ".weight_packed"));
        const HostTensorView gs_hv = lazy_weights.host_view(norm_to_raw.at(g_base + ".weight_scale"));
        const HostTensorView go_hv = lazy_weights.host_view(norm_to_raw.at(g_base + ".weight_offset"));
        const HostTensorView up_hv = lazy_weights.host_view(norm_to_raw.at(u_base + ".weight_packed"));
        const HostTensorView us_hv = lazy_weights.host_view(norm_to_raw.at(u_base + ".weight_scale"));
        const HostTensorView uo_hv = lazy_weights.host_view(norm_to_raw.at(u_base + ".weight_offset"));
        MlxLinearWeight out;
        out.out_features = 2 * inter;
        out.in_features = hidden;
        out.bits = 4;
        out.group_size = cfg.quant_group_size; // native 256
        out.packed = Tensor::allocate(ctx, {2 * inter, hidden / 8}, aila::DType::u32);
        ctx.memcpy_h2d(out.packed.data(), gp_hv.ptr, gp_hv.bytes);
        ctx.memcpy_h2d(static_cast<uint8_t*>(out.packed.data()) + gp_hv.bytes, up_hv.ptr, up_hv.bytes);
        dev_bytes += gp_hv.bytes + up_hv.bytes;
        std::vector<float> gs_f32, gb_f32, us_f32, ub_f32;
        build_fracq4_params(gs_hv, go_hv, inter, hidden, gs_f32, gb_f32);
        build_fracq4_params(us_hv, uo_hv, inter, hidden, us_f32, ub_f32);
        std::vector<float> s_all(gs_f32.size() + us_f32.size());
        std::vector<float> b_all(gb_f32.size() + ub_f32.size());
        std::copy(gs_f32.begin(), gs_f32.end(), s_all.begin());
        std::copy(us_f32.begin(), us_f32.end(), s_all.begin() + static_cast<std::ptrdiff_t>(gs_f32.size()));
        std::copy(gb_f32.begin(), gb_f32.end(), b_all.begin());
        std::copy(ub_f32.begin(), ub_f32.end(), b_all.begin() + static_cast<std::ptrdiff_t>(gb_f32.size()));
        upload_fracq4_params(out, 2 * inter, hidden, s_all, b_all);
        return out;
    };

    ctx_ = &ctx;
    cfg_ = cfg;
    codebooks_on_host_ = options.codebooks_on_host;
    quant_mode_ = frac_q4 ? DFlash2QuantMode::Mlx4BackboneFc : options.quant_mode;

    fc_w_ = Tensor{};
    fc_nf4_ = Nf4LinearWeight{};
    fc_mlx_ = MlxLinearWeight{};
    if (frac_q4) {
        fc_mlx_ = upload_fracq4_as_mlx("fc", H, fc_in);
    } else if (q_mlx_fc && (fc_in % 64 == 0) && (((static_cast<int64_t>(fc_in) * mlx_bits) % 32) == 0)) {
        fc_mlx_ = upload_mlx("fc.weight", H, fc_in, mlx_bits);
    } else if (q_fc && (fc_in % 64 == 0)) {
        fc_nf4_ = upload_nf4("fc.weight", H, fc_in);
    } else {
        fc_w_ = upload_tensor("fc.weight");
        fc_.init(ctx, fc_w_, fc_in, H, /*preprocessed=*/false, /*prepare_gemv=*/false);
    }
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
        if (fracq4_conv_bits == 4 && (H % 64 == 0)) {
            lw.attn_conv.kernel_proj_mlx = upload_mlx(p + "attention_conv.kernel_projection.weight", conv_proj_out, H, fracq4_conv_bits);
        } else if (q_mlx_aux && (H % 64 == 0) && (((static_cast<int64_t>(H) * mlx_bits) % 32) == 0)) {
            lw.attn_conv.kernel_proj_mlx = upload_mlx(p + "attention_conv.kernel_projection.weight", conv_proj_out, H, mlx_bits);
        } else if (q_aux && (H % 64 == 0)) {
            lw.attn_conv.kernel_proj_nf4 = upload_nf4(p + "attention_conv.kernel_projection.weight", conv_proj_out, H);
        } else {
            lw.attn_conv.kernel_proj_w = upload_tensor(p + "attention_conv.kernel_projection.weight");
            lw.attn_conv.kernel_proj.init(ctx, lw.attn_conv.kernel_proj_w, H, conv_proj_out, false, false);
        }

        lw.mlp_conv.base_kernel = upload_tensor(p + "mlp_conv.base_kernel");
        if (fracq4_conv_bits == 4 && (H % 64 == 0)) {
            lw.mlp_conv.kernel_proj_mlx = upload_mlx(p + "mlp_conv.kernel_projection.weight", conv_proj_out, H, fracq4_conv_bits);
        } else if (q_mlx_aux && (H % 64 == 0) && (((static_cast<int64_t>(H) * mlx_bits) % 32) == 0)) {
            lw.mlp_conv.kernel_proj_mlx = upload_mlx(p + "mlp_conv.kernel_projection.weight", conv_proj_out, H, mlx_bits);
        } else if (q_aux && (H % 64 == 0)) {
            lw.mlp_conv.kernel_proj_nf4 = upload_nf4(p + "mlp_conv.kernel_projection.weight", conv_proj_out, H);
        } else {
            lw.mlp_conv.kernel_proj_w = upload_tensor(p + "mlp_conv.kernel_projection.weight");
            lw.mlp_conv.kernel_proj.init(ctx, lw.mlp_conv.kernel_proj_w, H, conv_proj_out, false, false);
        }

        if (frac_q4) {
            lw.q_proj_mlx = upload_fracq4_as_mlx(p + "self_attn.q_proj", q_dim, H);
            lw.k_proj_mlx = upload_fracq4_as_mlx(p + "self_attn.k_proj", kv_dim, H);
            lw.v_proj_mlx = upload_fracq4_as_mlx(p + "self_attn.v_proj", kv_dim, H);
            lw.o_proj_mlx = upload_fracq4_as_mlx(p + "self_attn.o_proj", H, q_dim);
        } else if (q_mlx_backbone && (H % 64 == 0) && (q_dim % 64 == 0)) {
            lw.q_proj_mlx = upload_mlx(p + "self_attn.q_proj.weight", q_dim, H, mlx_bits);
            lw.k_proj_mlx = upload_mlx(p + "self_attn.k_proj.weight", kv_dim, H, mlx_bits);
            lw.v_proj_mlx = upload_mlx(p + "self_attn.v_proj.weight", kv_dim, H, mlx_bits);
            lw.o_proj_mlx = upload_mlx(p + "self_attn.o_proj.weight", H, q_dim, mlx_bits);
        } else if (q_backbone && (H % 64 == 0) && (q_dim % 64 == 0)) {
            lw.q_proj_nf4 = upload_nf4(p + "self_attn.q_proj.weight", q_dim, H);
            lw.k_proj_nf4 = upload_nf4(p + "self_attn.k_proj.weight", kv_dim, H);
            lw.v_proj_nf4 = upload_nf4(p + "self_attn.v_proj.weight", kv_dim, H);
            lw.o_proj_nf4 = upload_nf4(p + "self_attn.o_proj.weight", H, q_dim);
        } else {
            lw.q_proj_w = upload_tensor(p + "self_attn.q_proj.weight");
            lw.k_proj_w = upload_tensor(p + "self_attn.k_proj.weight");
            lw.v_proj_w = upload_tensor(p + "self_attn.v_proj.weight");
            lw.o_proj_w = upload_tensor(p + "self_attn.o_proj.weight");
            lw.q_proj.init(ctx, lw.q_proj_w, H, q_dim, false, false);
            lw.k_proj.init(ctx, lw.k_proj_w, H, kv_dim, false, false);
            lw.v_proj.init(ctx, lw.v_proj_w, H, kv_dim, false, false);
            lw.o_proj.init(ctx, lw.o_proj_w, q_dim, H, false, false);
        }
        lw.q_norm_w = upload_tensor(p + "self_attn.q_norm.weight");
        lw.k_norm_w = upload_tensor(p + "self_attn.k_norm.weight");

        if (frac_q4) {
            lw.gate_up_mlx = upload_gate_up_fracq4_as_mlx(p + "mlp.gate_proj", p + "mlp.up_proj", I, H);
            lw.down_proj_mlx = upload_fracq4_as_mlx(p + "mlp.down_proj", H, I);
        } else if (q_mlx_backbone && (H % 64 == 0) && (I % 128 == 0)) {
            lw.gate_up_mlx = upload_gate_up_mlx(p + "mlp.gate_proj.weight", p + "mlp.up_proj.weight", I, H, mlx_bits);
            lw.down_proj_mlx = upload_mlx(p + "mlp.down_proj.weight", H, I, mlx_bits);
        } else if (q_backbone && (H % 64 == 0) && (I % 128 == 0)) {
            lw.gate_up_nf4 = upload_gate_up_nf4(p + "mlp.gate_proj.weight", p + "mlp.up_proj.weight", I, H);
            lw.down_proj_nf4 = upload_nf4(p + "mlp.down_proj.weight", H, I);
        } else {
            lw.gate_proj_w = upload_tensor(p + "mlp.gate_proj.weight");
            lw.up_proj_w = upload_tensor(p + "mlp.up_proj.weight");
            lw.down_proj_w = upload_tensor(p + "mlp.down_proj.weight");
            lw.gate_proj.init(ctx, lw.gate_proj_w, H, I, false, false);
            lw.up_proj.init(ctx, lw.up_proj_w, H, I, false, false);
            lw.down_proj.init(ctx, lw.down_proj_w, I, H, false, false);
        }
    }

    selector_hidden_proj_w_ = Tensor{};
    selector_hidden_proj_nf4_ = Nf4LinearWeight{};
    selector_hidden_proj_mlx_ = MlxLinearWeight{};
    if (q_mlx_aux && (H % 64 == 0)) {
        selector_hidden_proj_mlx_ = upload_mlx("candidate_selector.hidden_projection.weight", cfg.selector_rank, H, mlx_bits);
    } else if (q_aux && (H % 64 == 0)) {
        selector_hidden_proj_nf4_ = upload_nf4("candidate_selector.hidden_projection.weight", cfg.selector_rank, H);
    } else {
        selector_hidden_proj_w_ = upload_tensor("candidate_selector.hidden_projection.weight");
        selector_hidden_proj_.init(ctx, selector_hidden_proj_w_, H, cfg.selector_rank, false, false);
    }

    const HostTensorView pred_hv = lazy_weights.host_view(norm_to_raw.at("candidate_selector.predecessor_codebook"));
    const HostTensorView succ_hv = lazy_weights.host_view(norm_to_raw.at("candidate_selector.successor_codebook"));
    // Materialize codebooks into resident anonymous RAM so host selector lookups
    // never incur Windows mmap page faults (197 MB), then release the file mapping.
    pred_codebook_owned_.resize(pred_hv.bytes / sizeof(bf16));
    succ_codebook_owned_.resize(succ_hv.bytes / sizeof(bf16));
    std::memcpy(pred_codebook_owned_.data(), pred_hv.ptr, pred_hv.bytes);
    std::memcpy(succ_codebook_owned_.data(), succ_hv.ptr, succ_hv.bytes);
    pred_codebook_host_ = pred_codebook_owned_.data();
    succ_codebook_host_ = succ_codebook_owned_.data();
    if (codebooks_on_host_) {
        host_bytes += pred_hv.bytes + succ_hv.bytes;
    } else {
        pred_codebook_dev_ = upload_tensor("candidate_selector.predecessor_codebook");
        succ_codebook_dev_ = upload_tensor("candidate_selector.successor_codebook");
    }
    backing_weights_ = {};

    weight_device_bytes_ = dev_bytes;
    weight_host_bytes_ = host_bytes;
    EnsureScratch(ctx, std::max(cfg.block_size, 256));
    ctx.synchronize();
    loaded_ = true;

    AILA_LOG_INFO("[DFlash2] Loaded %zu tensors (quant=%s, scales=%s): layers=%d hidden=%d inter=%d heads=%d/%d head_dim=%d "
                  "block=%d causal=%d sw=%d taps=%d selector=(rank=%d,topk=%d) vram=%.1fMB host=%.1fMB",
                  expected.size(),
                  frac_q4 ? "fractional_q4->mlx4" : DFlash2QuantModeName(quant_mode_),
                  frac_q4 ? (fracq4_bf16_scales ? "bf16" : "f32") : (options.nf4_bf16_scales ? "bf16" : "f32"),
                  cfg.num_hidden_layers, H, I,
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
                                  const Nf4LinearWeight& nf4_w,
                                  const MlxLinearWeight& mlx_w,
                                  Tensor& in, Tensor& out, int rows, int out_dim, int in_dim) {
    if (mlx_w.valid()) {
        static const bool s_force_gemm = aila::env::read_flag("AILA_DFLASH2_NF4_GEMM", false);
        const aurex::DType sc_dt = (mlx_w.scales.dtype() == aila::DType::bf16)
            ? aurex::DType::BF16 : aurex::DType::F32;
        const int packed_cols = static_cast<int>((static_cast<int64_t>(in_dim) * mlx_w.bits) / 32);
        const auto w_v = aurex::TensorView::make_2d(
            const_cast<void*>(mlx_w.packed.data()), out_dim, packed_cols, aurex::DType::U32);
        const auto s_v = aurex::TensorView::make_2d(
            const_cast<void*>(mlx_w.scales.data()), out_dim, in_dim / mlx_w.group_size, sc_dt);
        const auto b_v = aurex::TensorView::make_2d(
            const_cast<void*>(mlx_w.biases.data()), out_dim, in_dim / mlx_w.group_size, sc_dt);
        const bool single_pass_row = (rows >= 1 && rows <= 4) || rows == 7 || rows == 8;
        if (!s_force_gemm && single_pass_row && (in_dim % 256 == 0)) {
            const auto x_v = (rows == 1)
                ? aurex::TensorView::make_1d(in.data_as<bf16>(), in_dim, aurex::DType::BF16)
                : aurex::TensorView::make_2d(in.data_as<bf16>(), rows, in_dim, aurex::DType::BF16);
            const auto y_v = (rows == 1)
                ? aurex::TensorView::make_1d(out.data_as<bf16>(), out_dim, aurex::DType::BF16)
                : aurex::TensorView::make_2d(out.data_as<bf16>(), rows, out_dim, aurex::DType::BF16);
            aurex::gemv_mlx_affine_bf16(ctx.aurex(), w_v, s_v, b_v, x_v, y_v, mlx_w.bits, mlx_w.group_size);
        } else if (!s_force_gemm && rows < 8 && (in_dim % 256 == 0)) {
            for (int off = 0; off < rows; off += 4) {
                const int chunk = std::min(4, rows - off);
                const auto x_v = (chunk == 1)
                    ? aurex::TensorView::make_1d(
                          in.data_as<bf16>() + static_cast<size_t>(off) * static_cast<size_t>(in_dim),
                          in_dim, aurex::DType::BF16)
                    : aurex::TensorView::make_2d(
                          in.data_as<bf16>() + static_cast<size_t>(off) * static_cast<size_t>(in_dim),
                          chunk, in_dim, aurex::DType::BF16);
                const auto y_v = (chunk == 1)
                    ? aurex::TensorView::make_1d(
                          out.data_as<bf16>() + static_cast<size_t>(off) * static_cast<size_t>(out_dim),
                          out_dim, aurex::DType::BF16)
                    : aurex::TensorView::make_2d(
                          out.data_as<bf16>() + static_cast<size_t>(off) * static_cast<size_t>(out_dim),
                          chunk, out_dim, aurex::DType::BF16);
                aurex::gemv_mlx_affine_bf16(ctx.aurex(), w_v, s_v, b_v, x_v, y_v, mlx_w.bits, mlx_w.group_size);
            }
        } else {
            const auto x_v = aurex::TensorView::make_2d(in.data(), rows, in_dim, aurex::DType::BF16);
            const auto y_v = aurex::TensorView::make_2d(out.data(), rows, out_dim, aurex::DType::BF16);
            aurex::gemm_mlx_affine_bf16(ctx.aurex(), x_v, w_v, s_v, b_v, y_v, mlx_w.bits, mlx_w.group_size);
        }
        return;
    }
    if (nf4_w.valid()) {
        static const bool s_force_gemm = aila::env::read_flag("AILA_DFLASH2_NF4_GEMM", false);
        const aurex::DType sc_dt = (nf4_w.absmax.dtype() == aila::DType::bf16)
            ? aurex::DType::BF16 : aurex::DType::F32;
        const auto w_v = aurex::TensorView::make_2d(
            const_cast<void*>(nf4_w.packed.data()), out_dim, in_dim / 2, aurex::DType::U8);
        const auto s_v = aurex::TensorView::make_2d(
            const_cast<void*>(nf4_w.absmax.data()), out_dim, in_dim / 64, sc_dt);
        if (!s_force_gemm && rows <= 8 && (in_dim % 256 == 0)) {
            for (int off = 0; off < rows; off += 4) {
                const int chunk = std::min(4, rows - off);
                const auto x_v = (chunk == 1)
                    ? aurex::TensorView::make_1d(
                          in.data_as<bf16>() + static_cast<size_t>(off) * static_cast<size_t>(in_dim),
                          in_dim, aurex::DType::BF16)
                    : aurex::TensorView::make_2d(
                          in.data_as<bf16>() + static_cast<size_t>(off) * static_cast<size_t>(in_dim),
                          chunk, in_dim, aurex::DType::BF16);
                const auto y_v = (chunk == 1)
                    ? aurex::TensorView::make_1d(
                          out.data_as<bf16>() + static_cast<size_t>(off) * static_cast<size_t>(out_dim),
                          out_dim, aurex::DType::BF16)
                    : aurex::TensorView::make_2d(
                          out.data_as<bf16>() + static_cast<size_t>(off) * static_cast<size_t>(out_dim),
                          chunk, out_dim, aurex::DType::BF16);
                aurex::gemv_nf4_bf16(ctx.aurex(), w_v, s_v, x_v, y_v, 64, nullptr);
            }
        } else {
            const auto x_v = aurex::TensorView::make_2d(in.data(), rows, in_dim, aurex::DType::BF16);
            const auto y_v = aurex::TensorView::make_2d(out.data(), rows, out_dim, aurex::DType::BF16);
            aurex::gemm_nf4_bf16(ctx.aurex(), x_v, w_v, s_v, y_v, 64, nullptr);
        }
        return;
    }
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
    static std::atomic<uint64_t> s_next_state_id{1};
    auto state = std::make_unique<State>();
    state->state_id = s_next_state_id.fetch_add(1, std::memory_order_relaxed);
    state->alloc_gen = 1;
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

bool DFlash2DraftModel::TryAppendTargetContextL0(Context& ctx,
                                                 State& state,
                                                 const bf16* target_hidden_concat_dev,
                                                 int start_pos,
                                                 int count) {
    static const bool s_l0_ctx = aila::env::read_flag("AILA_DFLASH2_L0_CTX", true);
    if (!s_l0_ctx || !loaded_ || count < 1 || count > 16) return false;
    if (count > scratch_ctx_cap_ || !target_hidden_concat_dev) return false;
    if (cfg_.sliding_window <= 0 && start_pos + count > state.kv_capacity) return false;
    if (state.layers.size() != layers_.size() || layers_.empty()) return false;

    const int H = cfg_.hidden_size;
    const int fc_in = cfg_.num_taps() * H;
    const int kv_dim = cfg_.num_key_value_heads * cfg_.head_dim;
    if (((fc_nf4_.valid() || fc_mlx_.valid()) && ((fc_in % 256) != 0 || (H % 256) != 0)) ||
        ((layers_[0].k_proj_nf4.valid() || layers_[0].k_proj_mlx.valid()) && ((H % 256) != 0))) {
        return false;
    }

    auto& actx = ctx.aurex();
    if (!ctx_l0_plan_) {
        ctx_l0_plan_ = std::make_unique<CtxL0Plan>();
        ctx_l0_plan_->actx = &actx;
        auto& q = actx.sycl_queue();
        ctx_l0_plan_->d_start_pos = sycl::malloc_device<int32_t>(1, q);
        ctx_l0_plan_->h_start_pos = sycl::malloc_host<int32_t>(1, q);
        ctx_l0_plan_->events = std::make_unique<aurex::EventPool>(actx, 2, true, false);
        if (!ctx_l0_plan_->d_start_pos || !ctx_l0_plan_->h_start_pos) {
            ctx_l0_plan_.reset();
            return false;
        }
    }
    if (state.gpu_suspended || !state.layers[0].k.valid()) return false;
    auto& plan = *ctx_l0_plan_;
    const void* k0 = state.layers[0].k.data();
    const void* v0 = state.layers[0].v.data();
    int slot = -1;
    int empty_slot = -1;
    int lru_slot = 0;
    uint64_t lru_clock = UINT64_MAX;
    for (int i = 0; i < CtxL0Plan::kMaxEntries; ++i) {
        const auto& e = plan.entries[static_cast<size_t>(i)];
        if (e.state_id == state.state_id &&
            e.alloc_gen == state.alloc_gen &&
            e.state_k0 == k0 &&
            e.state_v0 == v0 &&
            e.kv_capacity == state.kv_capacity &&
            e.src_dev == static_cast<const void*>(target_hidden_concat_dev)) {
            slot = i;
            break;
        }
        if (e.state_id == 0 && empty_slot < 0) empty_slot = i;
        if (e.last_used < lru_clock) { lru_clock = e.last_used; lru_slot = i; }
    }
    if (slot < 0) {
        slot = (empty_slot >= 0) ? empty_slot : lru_slot;
        auto& e = plan.entries[static_cast<size_t>(slot)];
        plan.DestroyEntry(e);
        e.state_id = state.state_id;
        e.alloc_gen = state.alloc_gen;
        e.state_k0 = k0;
        e.state_v0 = v0;
        e.kv_capacity = state.kv_capacity;
        e.src_dev = static_cast<const void*>(target_hidden_concat_dev);
    }
    auto& entry = plan.entries[static_cast<size_t>(slot)];
    entry.last_used = ++plan.use_clock;
    ze_command_list_handle_t& cl = entry.cls[count - 1];
    if (!cl) {
        ze_command_list_desc_t cld{ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC, nullptr, actx.compute_ordinal(), 0};
        if (zeCommandListCreate(actx.ze_context(), actx.ze_device(), &cld, &cl) != ZE_RESULT_SUCCESS) {
            cl = nullptr;
            return false;
        }
        auto barrier = [&]() {
            if (zeCommandListAppendBarrier(cl, nullptr, 0, nullptr) != ZE_RESULT_SUCCESS) {
                throw std::runtime_error("DFlash2CtxL0: barrier failed");
            }
        };
        auto append_linear = [&](const Tensor& raw_w,
                                 const Nf4LinearWeight& nf4_w,
                                 const MlxLinearWeight& mlx_w,
                                 const bf16* in_ptr,
                                 bf16* out_ptr,
                                 int rows,
                                 int out_dim,
                                 int in_dim) {
            if (mlx_w.valid()) {
                const aurex::DType sc_dt = (mlx_w.scales.dtype() == aila::DType::bf16)
                    ? aurex::DType::BF16 : aurex::DType::F32;
                const int packed_cols = static_cast<int>((static_cast<int64_t>(in_dim) * mlx_w.bits) / 32);
                const auto w_v = aurex::TensorView::make_2d(
                    const_cast<void*>(mlx_w.packed.data()), out_dim, packed_cols, aurex::DType::U32);
                const auto s_v = aurex::TensorView::make_2d(
                    const_cast<void*>(mlx_w.scales.data()), out_dim, in_dim / mlx_w.group_size, sc_dt);
                const auto b_v = aurex::TensorView::make_2d(
                    const_cast<void*>(mlx_w.biases.data()), out_dim, in_dim / mlx_w.group_size, sc_dt);
                const bool gs_ok = (mlx_w.group_size == 64) ||
                                   (mlx_w.bits == 4 && mlx_w.group_size == 256);
                const bool single_pass_gemv = (rows <= 4) || (rows == 7) || (rows == 8);
                if (single_pass_gemv && (in_dim % 256 == 0) && gs_ok) {
                    const auto x_v = (rows == 1)
                        ? aurex::TensorView::make_1d(const_cast<bf16*>(in_ptr), in_dim, aurex::DType::BF16)
                        : aurex::TensorView::make_2d(const_cast<bf16*>(in_ptr), rows, in_dim, aurex::DType::BF16);
                    const auto y_v = (rows == 1)
                        ? aurex::TensorView::make_1d(out_ptr, out_dim, aurex::DType::BF16)
                        : aurex::TensorView::make_2d(out_ptr, rows, out_dim, aurex::DType::BF16);
                    aurex::detail::append_gemv_mlx_affine_bf16_l0(
                        actx, cl, w_v, s_v, b_v, x_v, y_v, mlx_w.bits, mlx_w.group_size);
                } else if (gs_ok && (in_dim % 64 == 0)) {
                    const auto x_v = aurex::TensorView::make_2d(
                        const_cast<bf16*>(in_ptr), rows, in_dim, aurex::DType::BF16);
                    const auto y_v = aurex::TensorView::make_2d(
                        out_ptr, rows, out_dim, aurex::DType::BF16);
                    aurex::detail::append_gemm_mlx_affine_bf16_l0(
                        actx, cl, x_v, w_v, s_v, b_v, y_v, mlx_w.bits, mlx_w.group_size);
                } else {
                    for (int off = 0; off < rows; off += 4) {
                        const int chunk = std::min(4, rows - off);
                        const auto x_v = (chunk == 1)
                            ? aurex::TensorView::make_1d(const_cast<bf16*>(in_ptr) + static_cast<size_t>(off) * in_dim, in_dim, aurex::DType::BF16)
                            : aurex::TensorView::make_2d(const_cast<bf16*>(in_ptr) + static_cast<size_t>(off) * in_dim, chunk, in_dim, aurex::DType::BF16);
                        const auto y_v = (chunk == 1)
                            ? aurex::TensorView::make_1d(out_ptr + static_cast<size_t>(off) * out_dim, out_dim, aurex::DType::BF16)
                            : aurex::TensorView::make_2d(out_ptr + static_cast<size_t>(off) * out_dim, chunk, out_dim, aurex::DType::BF16);
                        aurex::detail::append_gemv_mlx_affine_bf16_l0(
                            actx, cl, w_v, s_v, b_v, x_v, y_v, mlx_w.bits, mlx_w.group_size);
                    }
                }
            } else if (nf4_w.valid()) {
                const aurex::DType sc_dt = (nf4_w.absmax.dtype() == aila::DType::bf16)
                    ? aurex::DType::BF16 : aurex::DType::F32;
                const auto w_v = aurex::TensorView::make_2d(
                    const_cast<void*>(nf4_w.packed.data()), out_dim, in_dim / 2, aurex::DType::U8);
                const auto s_v = aurex::TensorView::make_2d(
                    const_cast<void*>(nf4_w.absmax.data()), out_dim, in_dim / 64, sc_dt);
                for (int off = 0; off < rows; off += 4) {
                    const int chunk = std::min(4, rows - off);
                    const auto x_v = (chunk == 1)
                        ? aurex::TensorView::make_1d(const_cast<bf16*>(in_ptr) + static_cast<size_t>(off) * in_dim, in_dim, aurex::DType::BF16)
                        : aurex::TensorView::make_2d(const_cast<bf16*>(in_ptr) + static_cast<size_t>(off) * in_dim, chunk, in_dim, aurex::DType::BF16);
                    const auto y_v = (chunk == 1)
                        ? aurex::TensorView::make_1d(out_ptr + static_cast<size_t>(off) * out_dim, out_dim, aurex::DType::BF16)
                        : aurex::TensorView::make_2d(out_ptr + static_cast<size_t>(off) * out_dim, chunk, out_dim, aurex::DType::BF16);
                    aurex::detail::append_gemv_nf4_bf16_l0(actx, cl, w_v, s_v, x_v, y_v, 64, nullptr);
                }
            } else {
                const auto w_v = aurex::TensorView::make_2d(
                    const_cast<void*>(raw_w.data()), out_dim, in_dim, aurex::DType::BF16);
                for (int off = 0; off < rows; off += 4) {
                    const int chunk = std::min(4, rows - off);
                    const auto x_v = (chunk == 1)
                        ? aurex::TensorView::make_1d(const_cast<bf16*>(in_ptr) + static_cast<size_t>(off) * in_dim, in_dim, aurex::DType::BF16)
                        : aurex::TensorView::make_2d(const_cast<bf16*>(in_ptr) + static_cast<size_t>(off) * in_dim, chunk, in_dim, aurex::DType::BF16);
                    const auto y_v = (chunk == 1)
                        ? aurex::TensorView::make_1d(out_ptr + static_cast<size_t>(off) * out_dim, out_dim, aurex::DType::BF16)
                        : aurex::TensorView::make_2d(out_ptr + static_cast<size_t>(off) * out_dim, chunk, out_dim, aurex::DType::BF16);
                    aurex::detail::append_gemv_bf16_l0(actx, cl, w_v, x_v, y_v);
                }
            }
        };

        try {
            if (zeCommandListAppendMemoryCopy(cl, plan.d_start_pos, plan.h_start_pos, sizeof(int32_t),
                                              nullptr, 0, nullptr) != ZE_RESULT_SUCCESS) {
                throw std::runtime_error("DFlash2CtxL0: start_pos copy failed");
            }
            append_linear(fc_w_, fc_nf4_, fc_mlx_, target_hidden_concat_dev, ctx_proj_buf_.data_as<bf16>(),
                          count, H, fc_in);
            barrier();
            ::ops::append_dflash2_rmsnorm_bf16_l0(
                actx, cl, ctx_proj_buf_.data_as<bf16>(), hidden_norm_w_.data_as<bf16>(),
                ctx_norm_buf_.data_as<bf16>(), count, H, cfg_.rms_norm_eps);
            barrier();
            for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
                auto& lw = layers_[static_cast<size_t>(l)];
                auto& kv = state.layers[static_cast<size_t>(l)];
                append_linear(lw.k_proj_w, lw.k_proj_nf4, lw.k_proj_mlx, ctx_norm_buf_.data_as<bf16>(),
                              ctx_k_buf_.data_as<bf16>(), count, kv_dim, H);
                append_linear(lw.v_proj_w, lw.v_proj_nf4, lw.v_proj_mlx, ctx_norm_buf_.data_as<bf16>(),
                              ctx_v_buf_.data_as<bf16>(), count, kv_dim, H);
                barrier();
                ::ops::append_dflash2_write_ctx_kv_ctrl_bf16_l0(
                    actx, cl,
                    ctx_k_buf_.data_as<bf16>(), ctx_v_buf_.data_as<bf16>(),
                    lw.k_norm_w.data_as<bf16>(),
                    kv.k.data_as<bf16>(), kv.v.data_as<bf16>(),
                    plan.d_start_pos,
                    count, cfg_.num_key_value_heads, cfg_.head_dim, state.kv_capacity,
                    cfg_.rope_theta, cfg_.rms_norm_eps);
                if (l + 1 < cfg_.num_hidden_layers) barrier();
            }
            if (zeCommandListAppendBarrier(cl, plan.events->event(0), 0, nullptr) != ZE_RESULT_SUCCESS ||
                zeCommandListClose(cl) != ZE_RESULT_SUCCESS) {
                throw std::runtime_error("DFlash2CtxL0: close failed");
            }
        } catch (const std::exception& ex) {
            AILA_LOG_WARN("[DFlash2] Context L0 graph build failed, falling back to SYCL: %s", ex.what());
            (void)zeCommandListDestroy(cl);
            cl = nullptr;
            return false;
        }
    }

    // Ensure any previous SYCL context append finished and previous L0 start_pos copy completed.
    WaitPendingContextSync();
    plan.WaitPending();
    *plan.h_start_pos = start_pos;
    plan.events->reset(0);
    if (zeCommandQueueExecuteCommandLists(actx.ze_compute_queue(), 1, &cl, nullptr) != ZE_RESULT_SUCCESS) {
        return false;
    }
    plan.pending = true;
    state.prefix_len = start_pos + count;
    return true;
}

void DFlash2DraftModel::AppendTargetContext(Context& ctx,
                                            State& state,
                                            const bf16* target_hidden_concat_dev,
                                            int start_pos,
                                            int count) {
    if (!loaded_ || count <= 0) return;
    WaitPendingL0ContextSync();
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

        RunLinear(ctx, fc_, fc_w_, fc_nf4_, fc_mlx_, in_view, proj_view, chunk, H, fc_in);
        ::ops::rms_norm(ctx, proj_view, hidden_norm_w_, cfg_.rms_norm_eps, norm_view, chunk, H);

        for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
            auto& lw = layers_[static_cast<size_t>(l)];
            auto& kv = state.layers[static_cast<size_t>(l)];
            RunLinear(ctx, lw.k_proj, lw.k_proj_w, lw.k_proj_nf4, lw.k_proj_mlx, norm_view, k_view, chunk, kv_dim, H);
            RunLinear(ctx, lw.v_proj, lw.v_proj_w, lw.v_proj_nf4, lw.v_proj_mlx, norm_view, v_view, chunk, kv_dim, H);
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
    last_ctx_ev_ = ctx.queue().ext_oneapi_submit_barrier();
    has_pending_ctx_ev_ = true;
}

Tensor& DFlash2DraftModel::ForwardBlock(Context& ctx,
                                        const State& state,
                                        const bf16* block_embeds_dev,
                                        int start_pos) {
    WaitPendingL0ContextSync();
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
                  lw.attn_conv.kernel_proj_nf4, lw.attn_conv.kernel_proj_mlx,
                  normed_buf_, conv_delta_buf_, B, conv_out, H);
        ::ops::dflash2_grouped_conv_bf16(
            ctx,
            normed_buf_.data_as<bf16>(),
            conv_delta_buf_.data_as<bf16>(),
            lw.attn_conv.base_kernel.data_as<bf16>(),
            conv_out_buf_.data_as<bf16>(),
            B, H, B, cfg_.conv_kernel_size, cfg_.conv_group_size, /*side=*/0);

        // 2. QKV projections + Q/K RMSNorm + 1D RoPE
        RunLinear(ctx, lw.q_proj, lw.q_proj_w, lw.q_proj_nf4, lw.q_proj_mlx, conv_out_buf_, q_buf_, B, q_dim, H);
        RunLinear(ctx, lw.k_proj, lw.k_proj_w, lw.k_proj_nf4, lw.k_proj_mlx, conv_out_buf_, k_cur_buf_, B, kv_dim, H);
        RunLinear(ctx, lw.v_proj, lw.v_proj_w, lw.v_proj_nf4, lw.v_proj_mlx, conv_out_buf_, v_cur_buf_, B, kv_dim, H);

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
        RunLinear(ctx, lw.o_proj, lw.o_proj_w, lw.o_proj_nf4, lw.o_proj_mlx, attn_out_buf_, o_out_buf_, B, H, q_dim);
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
                  lw.mlp_conv.kernel_proj_nf4, lw.mlp_conv.kernel_proj_mlx,
                  normed_buf_, conv_delta_buf_, B, conv_out, H);
        ::ops::dflash2_grouped_conv_bf16(
            ctx,
            normed_buf_.data_as<bf16>(),
            conv_delta_buf_.data_as<bf16>(),
            lw.mlp_conv.base_kernel.data_as<bf16>(),
            conv_out_buf_.data_as<bf16>(),
            B, H, B, cfg_.conv_kernel_size, cfg_.conv_group_size, /*side=*/0);

        // 6. SwiGLU MLP -> MLP Grouped Conv finish -> Residual Add
        if (lw.gate_up_mlx.valid()) {
            const aurex::DType sc_dt = (lw.gate_up_mlx.scales.dtype() == aila::DType::bf16)
                ? aurex::DType::BF16 : aurex::DType::F32;
            const int packed_cols = static_cast<int>((static_cast<int64_t>(H) * lw.gate_up_mlx.bits) / 32);
            const auto w_v = aurex::TensorView::make_2d(
                const_cast<void*>(lw.gate_up_mlx.packed.data()), 2 * I, packed_cols, aurex::DType::U32);
            const auto s_v = aurex::TensorView::make_2d(
                const_cast<void*>(lw.gate_up_mlx.scales.data()), 2 * I, H / lw.gate_up_mlx.group_size, sc_dt);
            const auto b_v = aurex::TensorView::make_2d(
                const_cast<void*>(lw.gate_up_mlx.biases.data()), 2 * I, H / lw.gate_up_mlx.group_size, sc_dt);
            const bool gs_ok = (lw.gate_up_mlx.group_size == 64) ||
                               (lw.gate_up_mlx.bits == 4 && lw.gate_up_mlx.group_size == 256);
            const bool single_pass_row = (B >= 1 && B <= 4) || B == 7 || B == 8;
            if (single_pass_row && (H % 256 == 0) && gs_ok) {
                const auto x_v = aurex::TensorView::make_2d(conv_out_buf_.data_as<bf16>(), B, H, aurex::DType::BF16);
                const auto y_v = aurex::TensorView::make_2d(gate_buf_.data_as<bf16>(), B, I, aurex::DType::BF16);
                aurex::gemv_mlx_affine_gate_up_swiglu_bf16(
                    ctx.aurex(), w_v, s_v, b_v, x_v, y_v, lw.gate_up_mlx.bits, lw.gate_up_mlx.group_size);
            } else if (B >= 5 && B <= 16 && gs_ok && (H % 64 == 0) && (I % 64 == 0)) {
                const auto x_v = aurex::TensorView::make_2d(conv_out_buf_.data_as<bf16>(), B, H, aurex::DType::BF16);
                const auto y_v = aurex::TensorView::make_2d(gate_buf_.data_as<bf16>(), B, I, aurex::DType::BF16);
                aurex::gemm_mlx_affine_gate_up_swiglu_bf16(
                    ctx.aurex(), x_v, w_v, s_v, b_v, y_v, lw.gate_up_mlx.bits, lw.gate_up_mlx.group_size);
            } else {
                for (int off = 0; off < B; off += 4) {
                    const int chunk = std::min(4, B - off);
                    const auto x_v = aurex::TensorView::make_2d(
                        conv_out_buf_.data_as<bf16>() + static_cast<size_t>(off) * static_cast<size_t>(H),
                        chunk, H, aurex::DType::BF16);
                    const auto y_v = aurex::TensorView::make_2d(
                        gate_buf_.data_as<bf16>() + static_cast<size_t>(off) * static_cast<size_t>(I),
                        chunk, I, aurex::DType::BF16);
                    aurex::gemv_mlx_affine_gate_up_swiglu_bf16(
                        ctx.aurex(), w_v, s_v, b_v, x_v, y_v, lw.gate_up_mlx.bits, lw.gate_up_mlx.group_size);
                }
            }
        } else if (lw.gate_up_nf4.valid()) {
            static const bool s_force_gemm = aila::env::read_flag("AILA_DFLASH2_NF4_GEMM", false);
            const aurex::DType sc_dt = (lw.gate_up_nf4.absmax.dtype() == aila::DType::bf16)
                ? aurex::DType::BF16 : aurex::DType::F32;
            const auto w_v = aurex::TensorView::make_2d(
                const_cast<void*>(lw.gate_up_nf4.packed.data()), 2 * I, H / 2, aurex::DType::U8);
            const auto s_v = aurex::TensorView::make_2d(
                const_cast<void*>(lw.gate_up_nf4.absmax.data()), 2 * I, H / 64, sc_dt);
            if (!s_force_gemm && B <= 8 && (H % 256 == 0)) {
                for (int off = 0; off < B; off += 4) {
                    const int chunk = std::min(4, B - off);
                    const auto x_v = aurex::TensorView::make_2d(
                        conv_out_buf_.data_as<bf16>() + static_cast<size_t>(off) * static_cast<size_t>(H),
                        chunk, H, aurex::DType::BF16);
                    const auto y_v = aurex::TensorView::make_2d(
                        gate_buf_.data_as<bf16>() + static_cast<size_t>(off) * static_cast<size_t>(I),
                        chunk, I, aurex::DType::BF16);
                    aurex::gemv_nf4_gate_up_swiglu_bf16(ctx.aurex(), w_v, s_v, x_v, y_v, 64, nullptr);
                }
            } else {
                const auto x_v = aurex::TensorView::make_2d(conv_out_buf_.data(), B, H, aurex::DType::BF16);
                const auto y_v = aurex::TensorView::make_2d(gate_buf_.data(), B, I, aurex::DType::BF16);
                aurex::gemm_nf4_gate_up_swiglu_bf16(ctx.aurex(), x_v, w_v, s_v, y_v, 64);
            }
        } else {
            RunLinear(ctx, lw.gate_proj, lw.gate_proj_w, lw.gate_up_nf4, lw.gate_up_mlx, conv_out_buf_, gate_buf_, B, I, H);
            RunLinear(ctx, lw.up_proj, lw.up_proj_w, lw.gate_up_nf4, lw.gate_up_mlx, conv_out_buf_, up_buf_, B, I, H);
            ::ops::swiglu(ctx, gate_buf_, up_buf_, gate_buf_, B * I);
        }
        RunLinear(ctx, lw.down_proj, lw.down_proj_w, lw.down_proj_nf4, lw.down_proj_mlx, gate_buf_, mlp_out_buf_, B, H, I);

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
                                             std::vector<int32_t>& out_tokens,
                                             const DFlash2DraftSamplingParams* sample_params,
                                             DFlash2DraftDist* out_dist,
                                             std::vector<float>* out_margins) {
    const int proposals = cfg_.num_proposals();
    const int K = cfg_.selector_top_k;
    const int R = cfg_.selector_rank;
    auto pred_view = Tensor::view(ctx, const_cast<bf16*>(pred_hidden_dev),
                                  {proposals, cfg_.hidden_size}, aila::DType::bf16);
    RunLinear(ctx, selector_hidden_proj_, selector_hidden_proj_w_,
              selector_hidden_proj_nf4_, selector_hidden_proj_mlx_,
              pred_view, selector_proj_h_, proposals, R, cfg_.hidden_size);

    out_tokens.resize(static_cast<size_t>(proposals));
    const bool do_sample = (sample_params != nullptr && sample_params->do_sample && sample_params->rng != nullptr);
    const bool has_banned = (sample_params != nullptr && sample_params->banned_tokens != nullptr && !sample_params->banned_tokens->empty());
    const bool use_host = (codebooks_on_host_ || do_sample || has_banned) && (pred_codebook_host_ != nullptr);
    if (use_host) {
        std::vector<bf16> proj_h_host(static_cast<size_t>(proposals) * static_cast<size_t>(R));
        std::vector<int32_t> cand_ids_host(static_cast<size_t>(proposals) * static_cast<size_t>(K));
        std::vector<float> unary_vals_host(static_cast<size_t>(proposals) * static_cast<size_t>(K));
        ctx.memcpy_d2h(proj_h_host.data(), selector_proj_h_.data(), proj_h_host.size() * sizeof(bf16));
        ctx.memcpy_d2h(cand_ids_host.data(), cand_ids_dev, cand_ids_host.size() * sizeof(int32_t));
        ctx.memcpy_d2h(unary_vals_host.data(), unary_vals_dev, unary_vals_host.size() * sizeof(float));
        if (do_sample) {
            if (out_dist) {
                out_dist->top_k = K;
                out_dist->ids.assign(static_cast<size_t>(proposals) * static_cast<size_t>(K), -1);
                out_dist->probs.assign(static_cast<size_t>(proposals) * static_cast<size_t>(K), 0.0f);
                out_dist->counts.assign(static_cast<size_t>(proposals), 0);
                out_dist->confidences.assign(static_cast<size_t>(proposals), 0.0f);
            }
            ::ops::dflash2_selector_sample_host(
                proj_h_host.data(),
                cand_ids_host.data(),
                unary_vals_host.data(),
                pred_codebook_host_,
                succ_codebook_host_,
                proposals, K, R, cfg_.vocab_size, anchor_token_id,
                sample_params->inv_temperature,
                sample_params->top_k,
                sample_params->top_p,
                sample_params->banned_tokens,
                *sample_params->rng,
                out_tokens.data(),
                out_dist ? out_dist->ids.data() : nullptr,
                out_dist ? out_dist->probs.data() : nullptr,
                out_dist ? out_dist->counts.data() : nullptr,
                out_dist ? out_dist->confidences.data() : nullptr);
            if (out_margins) {
                if (out_dist) *out_margins = out_dist->confidences;
                else out_margins->clear();
            }
        } else {
            if (out_margins) out_margins->resize(static_cast<size_t>(proposals));
            ::ops::dflash2_selector_greedy_host(
                proj_h_host.data(),
                cand_ids_host.data(),
                unary_vals_host.data(),
                pred_codebook_host_,
                succ_codebook_host_,
                proposals, K, R, cfg_.vocab_size, anchor_token_id,
                out_tokens.data(),
                out_margins ? out_margins->data() : nullptr,
                sample_params ? sample_params->banned_tokens : nullptr);
        }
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
        if (out_margins) out_margins->clear();
    }
}

void DFlash2DraftModel::SelectTokensFromLogits(Context& ctx,
                                               const bf16* pred_hidden_dev,
                                               const bf16* unary_logits_dev,
                                               int anchor_token_id,
                                               std::vector<int32_t>& out_tokens,
                                               const DFlash2DraftSamplingParams* sample_params,
                                               DFlash2DraftDist* out_dist,
                                               std::vector<float>* out_margins) {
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
        out_tokens,
        sample_params,
        out_dist,
        out_margins);
}


bool DFlash2DraftModel::TryRunDraftAndSelectL0(Context& ctx,
                                               const State& state,
                                               const bf16* anchor_embed_host_src,
                                               const bf16* mask_embeds_dev,
                                               const bf16* block_embeds_dev_fallback,
                                               int start_pos,
                                               int anchor_token_id,
                                               const DFlash2LmHeadL0Desc& lm_head,
                                               bf16* logits_dev,
                                               std::vector<int32_t>& out_tokens,
                                               std::vector<float>* out_margins,
                                               const DFlash2DraftSamplingParams* sample_params,
                                               DFlash2DraftDist* out_dist) {
    static const bool s_l0_draft = aila::env::read_flag("AILA_DFLASH2_L0_DRAFT", true);
    if (!s_l0_draft || !loaded_) return false;
    if (lm_head.kind == DFlash2LmHeadL0Desc::Kind::None || !lm_head.weight_ptr || !logits_dev) return false;
    if (state.layers.size() != layers_.size() || layers_.empty()) return false;

    const int B = cfg_.block_size;
    const int H = cfg_.hidden_size;
    const int I = cfg_.intermediate_size;
    const int V = cfg_.vocab_size;
    const int q_dim = cfg_.num_attention_heads * cfg_.head_dim;
    const int kv_dim = cfg_.num_key_value_heads * cfg_.head_dim;
    const int conv_out = cfg_.conv_proj_out_dim();
    const int proposals = cfg_.num_proposals();
    const int K = cfg_.selector_top_k;
    const int R = cfg_.selector_rank;
    if (B < 2 || proposals < 1) return false;

    const bool use_host_anchor = (anchor_embed_host_src != nullptr && mask_embeds_dev != nullptr);
    if (!use_host_anchor && !block_embeds_dev_fallback) return false;

    // NF4 L0 GEMV requires in_dim % 256 == 0 when using BF16 scales (always true for Qwen4/Qwen3.5).
    if (quant_mode_ != DFlash2QuantMode::BF16 && ((H % 256) != 0 || (q_dim % 256) != 0 || (I % 256) != 0)) {
        return false;
    }

    auto& actx = ctx.aurex();
    if (!l0_plan_) {
        l0_plan_ = std::make_unique<DraftL0Plan>();
        l0_plan_->actx = &actx;
        auto& q = actx.sycl_queue();
        l0_plan_->d_prefix_len = sycl::malloc_device<int32_t>(1, q);
        l0_plan_->h_prefix_len = sycl::malloc_host<int32_t>(1, q);
        l0_plan_->h_anchor_embed = sycl::malloc_host<bf16>(static_cast<size_t>(H), q);
        l0_plan_->h_selector_proj = sycl::malloc_host<bf16>(static_cast<size_t>(proposals) * static_cast<size_t>(R), q);
        l0_plan_->h_topk_ids = sycl::malloc_host<int32_t>(static_cast<size_t>(proposals) * static_cast<size_t>(K), q);
        l0_plan_->h_topk_vals = sycl::malloc_host<float>(static_cast<size_t>(proposals) * static_cast<size_t>(K), q);
        const size_t sk_ml = static_cast<size_t>(B) * static_cast<size_t>(cfg_.num_attention_heads) * ::ops::kDFlash2AttnSplitK;
        l0_plan_->attn_partial_o = sycl::malloc_device<float>(sk_ml * static_cast<size_t>(cfg_.head_dim), q);
        l0_plan_->attn_partial_m = sycl::malloc_device<float>(sk_ml, q);
        l0_plan_->attn_partial_l = sycl::malloc_device<float>(sk_ml, q);
        if (aila::env::read_flag("AILA_DFLASH2_PROFILE_L0", false)) {
            l0_plan_->h_prof_ts = sycl::malloc_host<uint64_t>(8, q);
            ze_device_properties_t dp{ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES, nullptr};
            if (zeDeviceGetProperties(actx.ze_device(), &dp) == ZE_RESULT_SUCCESS && dp.timerResolution > 0) {
                l0_plan_->prof_tick_ns = (dp.timerResolution > 1000000ULL)
                    ? (1e9 / static_cast<double>(dp.timerResolution))
                    : static_cast<double>(dp.timerResolution);
            }
        }
        l0_plan_->events = std::make_unique<aurex::EventPool>(actx, 2, true, false);
        if (!l0_plan_->d_prefix_len || !l0_plan_->h_prefix_len || !l0_plan_->h_anchor_embed ||
            !l0_plan_->h_selector_proj || !l0_plan_->h_topk_ids || !l0_plan_->h_topk_vals ||
            !l0_plan_->attn_partial_o || !l0_plan_->attn_partial_m || !l0_plan_->attn_partial_l) {
            l0_plan_.reset();
            return false;
        }
    }

    if (state.gpu_suspended || !state.layers[0].k.valid()) return false;
    auto& plan = *l0_plan_;
    const void* k0 = state.layers[0].k.data();
    const void* v0 = state.layers[0].v.data();
    const bool do_sample = (sample_params != nullptr && sample_params->do_sample && sample_params->rng != nullptr);
    const bool has_banned = (sample_params != nullptr && sample_params->banned_tokens != nullptr && !sample_params->banned_tokens->empty());
    const bool need_host_selector = (codebooks_on_host_ || do_sample || has_banned) && (pred_codebook_host_ != nullptr);
    const void* exp_mask = use_host_anchor ? static_cast<const void*>(mask_embeds_dev) : nullptr;
    const void* exp_fallback = !use_host_anchor ? static_cast<const void*>(block_embeds_dev_fallback) : nullptr;
    int slot = -1;
    int empty_slot = -1;
    int lru_slot = 0;
    uint64_t lru_clock = UINT64_MAX;
    for (int i = 0; i < DraftL0Plan::kMaxEntries; ++i) {
        const auto& e = plan.entries[static_cast<size_t>(i)];
        if (e.cl != nullptr &&
            e.state_id == state.state_id &&
            e.alloc_gen == state.alloc_gen &&
            e.state_k0 == k0 &&
            e.state_v0 == v0 &&
            e.kv_capacity == state.kv_capacity &&
            e.lm_head.kind == lm_head.kind &&
            e.lm_head.weight_ptr == lm_head.weight_ptr &&
            e.lm_head.scale_ptr == lm_head.scale_ptr &&
            e.lm_head.bias_ptr == lm_head.bias_ptr &&
            e.lm_head.weight_is_u8 == lm_head.weight_is_u8 &&
            e.lm_head.scale_is_bf16 == lm_head.scale_is_bf16 &&
            e.lm_head.group_size == lm_head.group_size &&
            e.lm_head.bits == lm_head.bits &&
            e.logits_dev == logits_dev &&
            e.use_host_anchor == use_host_anchor &&
            e.mask_embeds_dev == exp_mask &&
            e.block_embeds_dev_fallback == exp_fallback &&
            e.codebooks_on_host == need_host_selector) {
            slot = i;
            break;
        }
        if (e.cl == nullptr && empty_slot < 0) empty_slot = i;
        if (e.last_used < lru_clock) { lru_clock = e.last_used; lru_slot = i; }
    }
    const bool cache_hit = (slot >= 0);
    if (!cache_hit) {
        slot = (empty_slot >= 0) ? empty_slot : lru_slot;
        auto& entry = plan.entries[static_cast<size_t>(slot)];
        plan.DestroyEntry(entry);
        ze_command_list_desc_t cld{ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC, nullptr, actx.compute_ordinal(), 0};
        if (zeCommandListCreate(actx.ze_context(), actx.ze_device(), &cld, &entry.cl) != ZE_RESULT_SUCCESS) {
            return false;
        }
        ze_command_list_handle_t cl = entry.cl;

        auto barrier = [&]() {
            if (zeCommandListAppendBarrier(cl, nullptr, 0, nullptr) != ZE_RESULT_SUCCESS) {
                throw std::runtime_error("DFlash2DraftL0: zeCommandListAppendBarrier failed");
            }
        };

        static const bool s_l0_nf4_r8 = aila::env::read_flag("AILA_DFLASH2_L0_NF4_R8", true);
        auto append_linear = [&](const Tensor& raw_w,
                                 const Nf4LinearWeight& nf4_w,
                                 const MlxLinearWeight& mlx_w,
                                 bf16* in_ptr,
                                 bf16* out_ptr,
                                 int rows,
                                 int out_dim,
                                 int in_dim) {
            if (mlx_w.valid()) {
                const bool sc_bf16 = (mlx_w.scales.dtype() == aila::DType::bf16);
                const aurex::DType sc_dt = sc_bf16 ? aurex::DType::BF16 : aurex::DType::F32;
                const int packed_cols = static_cast<int>((static_cast<int64_t>(in_dim) * mlx_w.bits) / 32);
                const auto w_v = aurex::TensorView::make_2d(
                    const_cast<void*>(mlx_w.packed.data()), out_dim, packed_cols, aurex::DType::U32);
                const auto s_v = aurex::TensorView::make_2d(
                    const_cast<void*>(mlx_w.scales.data()), out_dim, in_dim / mlx_w.group_size, sc_dt);
                const auto b_v = aurex::TensorView::make_2d(
                    const_cast<void*>(mlx_w.biases.data()), out_dim, in_dim / mlx_w.group_size, sc_dt);
                const bool gs_ok = (mlx_w.group_size == 64) ||
                                   (mlx_w.bits == 4 && mlx_w.group_size == 256);
                const bool single_pass_row = (rows >= 1 && rows <= 4) || rows == 7 || rows == 8;
                if (single_pass_row && (in_dim % 256 == 0) && gs_ok) {
                    const auto x_v = (rows == 1)
                        ? aurex::TensorView::make_1d(in_ptr, in_dim, aurex::DType::BF16)
                        : aurex::TensorView::make_2d(in_ptr, rows, in_dim, aurex::DType::BF16);
                    const auto y_v = (rows == 1)
                        ? aurex::TensorView::make_1d(out_ptr, out_dim, aurex::DType::BF16)
                        : aurex::TensorView::make_2d(out_ptr, rows, out_dim, aurex::DType::BF16);
                    aurex::detail::append_gemv_mlx_affine_bf16_l0(
                        actx, cl, w_v, s_v, b_v, x_v, y_v, mlx_w.bits, mlx_w.group_size);
                } else if (rows >= 5 && gs_ok && (in_dim % 64 == 0)) {
                    const auto x_v = aurex::TensorView::make_2d(in_ptr, rows, in_dim, aurex::DType::BF16);
                    const auto y_v = aurex::TensorView::make_2d(out_ptr, rows, out_dim, aurex::DType::BF16);
                    aurex::detail::append_gemm_mlx_affine_bf16_l0(
                        actx, cl, x_v, w_v, s_v, b_v, y_v, mlx_w.bits, mlx_w.group_size);
                } else {
                    for (int off = 0; off < rows; off += 4) {
                        const int chunk = std::min(4, rows - off);
                        const auto x_v = (chunk == 1)
                            ? aurex::TensorView::make_1d(in_ptr + static_cast<size_t>(off) * in_dim, in_dim, aurex::DType::BF16)
                            : aurex::TensorView::make_2d(in_ptr + static_cast<size_t>(off) * in_dim, chunk, in_dim, aurex::DType::BF16);
                        const auto y_v = (chunk == 1)
                            ? aurex::TensorView::make_1d(out_ptr + static_cast<size_t>(off) * out_dim, out_dim, aurex::DType::BF16)
                            : aurex::TensorView::make_2d(out_ptr + static_cast<size_t>(off) * out_dim, chunk, out_dim, aurex::DType::BF16);
                        aurex::detail::append_gemv_mlx_affine_bf16_l0(
                            actx, cl, w_v, s_v, b_v, x_v, y_v, mlx_w.bits, mlx_w.group_size);
                    }
                }
            } else if (nf4_w.valid()) {
                const bool sc_bf16 = (nf4_w.absmax.dtype() == aila::DType::bf16);
                if (s_l0_nf4_r8 && rows == 8 &&
                    ::ops::append_dflash2_nf4_gemv_r8_l0(
                        actx, cl, nf4_w.packed.data_as<uint8_t>(), nf4_w.absmax.data(), sc_bf16,
                        in_ptr, out_ptr, rows, out_dim, in_dim, 64)) {
                    return;
                }
                const aurex::DType sc_dt = sc_bf16 ? aurex::DType::BF16 : aurex::DType::F32;
                const auto w_v = aurex::TensorView::make_2d(
                    const_cast<void*>(nf4_w.packed.data()), out_dim, in_dim / 2, aurex::DType::U8);
                const auto s_v = aurex::TensorView::make_2d(
                    const_cast<void*>(nf4_w.absmax.data()), out_dim, in_dim / 64, sc_dt);
                // Launch 4-row chunks back-to-back WITHOUT an inter-chunk barrier for L3 weight reuse!
                for (int off = 0; off < rows; off += 4) {
                    const int chunk = std::min(4, rows - off);
                    const auto x_v = (chunk == 1)
                        ? aurex::TensorView::make_1d(in_ptr + static_cast<size_t>(off) * in_dim, in_dim, aurex::DType::BF16)
                        : aurex::TensorView::make_2d(in_ptr + static_cast<size_t>(off) * in_dim, chunk, in_dim, aurex::DType::BF16);
                    const auto y_v = (chunk == 1)
                        ? aurex::TensorView::make_1d(out_ptr + static_cast<size_t>(off) * out_dim, out_dim, aurex::DType::BF16)
                        : aurex::TensorView::make_2d(out_ptr + static_cast<size_t>(off) * out_dim, chunk, out_dim, aurex::DType::BF16);
                    aurex::detail::append_gemv_nf4_bf16_l0(actx, cl, w_v, s_v, x_v, y_v, 64, nullptr);
                }
            } else {
                const auto w_v = aurex::TensorView::make_2d(
                    const_cast<void*>(raw_w.data()), out_dim, in_dim, aurex::DType::BF16);
                for (int off = 0; off < rows; off += 4) {
                    const int chunk = std::min(4, rows - off);
                    const auto x_v = (chunk == 1)
                        ? aurex::TensorView::make_1d(in_ptr + static_cast<size_t>(off) * in_dim, in_dim, aurex::DType::BF16)
                        : aurex::TensorView::make_2d(in_ptr + static_cast<size_t>(off) * in_dim, chunk, in_dim, aurex::DType::BF16);
                    const auto y_v = (chunk == 1)
                        ? aurex::TensorView::make_1d(out_ptr + static_cast<size_t>(off) * out_dim, out_dim, aurex::DType::BF16)
                        : aurex::TensorView::make_2d(out_ptr + static_cast<size_t>(off) * out_dim, chunk, out_dim, aurex::DType::BF16);
                    aurex::detail::append_gemv_bf16_l0(actx, cl, w_v, x_v, y_v);
                }
            }
        };

        try {
            if (plan.h_prof_ts) {
                (void)zeCommandListAppendWriteGlobalTimestamp(cl, plan.h_prof_ts + 0, nullptr, 0, nullptr);
            }
            // Step 0: Upload prefix_len (4 B) + anchor/block embeddings into h_buf_ in parallel
            if (zeCommandListAppendMemoryCopy(cl, plan.d_prefix_len, plan.h_prefix_len, sizeof(int32_t),
                                              nullptr, 0, nullptr) != ZE_RESULT_SUCCESS) {
                throw std::runtime_error("DFlash2DraftL0: prefix_len copy failed");
            }
            if (use_host_anchor) {
                const size_t row_bytes = static_cast<size_t>(H) * sizeof(bf16);
                if (zeCommandListAppendMemoryCopy(cl, h_buf_.data(), plan.h_anchor_embed, row_bytes,
                                                  nullptr, 0, nullptr) != ZE_RESULT_SUCCESS ||
                    zeCommandListAppendMemoryCopy(cl, h_buf_.data_as<bf16>() + H, mask_embeds_dev,
                                                  static_cast<size_t>(B - 1) * row_bytes,
                                                  nullptr, 0, nullptr) != ZE_RESULT_SUCCESS) {
                    throw std::runtime_error("DFlash2DraftL0: host anchor + mask copy failed");
                }
            } else {
                const size_t bh_bytes = static_cast<size_t>(B) * static_cast<size_t>(H) * sizeof(bf16);
                if (zeCommandListAppendMemoryCopy(cl, h_buf_.data(), block_embeds_dev_fallback, bh_bytes,
                                                  nullptr, 0, nullptr) != ZE_RESULT_SUCCESS) {
                    throw std::runtime_error("DFlash2DraftL0: block_embeds copy failed");
                }
            }
            barrier();

            // Layer 0 input RMSNorm (subsequent layers fuse residual add + input RMSNorm!)
            ::ops::append_dflash2_rmsnorm_bf16_l0(
                actx, cl, h_buf_.data_as<bf16>(), layers_[0].input_ln_w.data_as<bf16>(),
                normed_buf_.data_as<bf16>(), B, H, cfg_.rms_norm_eps);
            barrier();

            for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
                const auto& lw = layers_[static_cast<size_t>(l)];
                const auto& kv = state.layers[static_cast<size_t>(l)];

                // 1. Attention grouped conv prepare
                append_linear(lw.attn_conv.kernel_proj_w, lw.attn_conv.kernel_proj_nf4, lw.attn_conv.kernel_proj_mlx,
                              normed_buf_.data_as<bf16>(), conv_delta_buf_.data_as<bf16>(), B, conv_out, H);
                barrier();
                ::ops::append_dflash2_grouped_conv_bf16_l0(
                    actx, cl, normed_buf_.data_as<bf16>(), conv_delta_buf_.data_as<bf16>(),
                    lw.attn_conv.base_kernel.data_as<bf16>(), conv_out_buf_.data_as<bf16>(),
                    B, H, B, cfg_.conv_kernel_size, cfg_.conv_group_size, /*side=*/0);
                barrier();

                // 2. Q, K, V projections in PARALLEL (all read conv_out_buf_, disjoint outputs)
                append_linear(lw.q_proj_w, lw.q_proj_nf4, lw.q_proj_mlx, conv_out_buf_.data_as<bf16>(), q_buf_.data_as<bf16>(), B, q_dim, H);
                append_linear(lw.k_proj_w, lw.k_proj_nf4, lw.k_proj_mlx, conv_out_buf_.data_as<bf16>(), k_cur_buf_.data_as<bf16>(), B, kv_dim, H);
                append_linear(lw.v_proj_w, lw.v_proj_nf4, lw.v_proj_mlx, conv_out_buf_.data_as<bf16>(), v_cur_buf_.data_as<bf16>(), B, kv_dim, H);
                barrier();

                // 3. Q and K head RMSNorm + RoPE in PARALLEL
                ::ops::append_dflash2_head_rmsnorm_rope_ctrl_bf16_l0(
                    actx, cl, q_buf_.data_as<bf16>(), lw.q_norm_w.data_as<bf16>(), q_buf_.data_as<bf16>(),
                    plan.d_prefix_len, B, cfg_.num_attention_heads, cfg_.head_dim, cfg_.rope_theta, cfg_.rms_norm_eps);
                ::ops::append_dflash2_head_rmsnorm_rope_ctrl_bf16_l0(
                    actx, cl, k_cur_buf_.data_as<bf16>(), lw.k_norm_w.data_as<bf16>(), k_cur_buf_.data_as<bf16>(),
                    plan.d_prefix_len, B, cfg_.num_key_value_heads, cfg_.head_dim, cfg_.rope_theta, cfg_.rms_norm_eps);
                barrier();

                if (plan.h_prof_ts && l == 0) {
                    (void)zeCommandListAppendWriteGlobalTimestamp(cl, plan.h_prof_ts + 4, nullptr, 0, nullptr);
                }
                // 4. Zero-Barrier Subgroup-16 Split-K FlashDecoding Block Attention
                ::ops::append_dflash2_block_attention_splitk_ctrl_bf16_l0(
                    actx, cl, q_buf_.data_as<bf16>(), k_cur_buf_.data_as<bf16>(), v_cur_buf_.data_as<bf16>(),
                    kv.k.data_as<bf16>(), kv.v.data_as<bf16>(), attn_out_buf_.data_as<bf16>(),
                    plan.d_prefix_len,
                    plan.attn_partial_o, plan.attn_partial_m, plan.attn_partial_l,
                    B, state.kv_capacity,
                    cfg_.num_attention_heads, cfg_.num_key_value_heads, cfg_.head_dim,
                    cfg_.is_causal ? 1 : 0, cfg_.sliding_window);
                barrier();

                if (plan.h_prof_ts && l == 0) {
                    (void)zeCommandListAppendWriteGlobalTimestamp(cl, plan.h_prof_ts + 5, nullptr, 0, nullptr);
                }
                // 5. Output projection + side=1 conv + FUSED residual add & post_attn_ln
                append_linear(lw.o_proj_w, lw.o_proj_nf4, lw.o_proj_mlx, attn_out_buf_.data_as<bf16>(), o_out_buf_.data_as<bf16>(), B, H, q_dim);
                barrier();
                ::ops::append_dflash2_grouped_conv_bf16_l0(
                    actx, cl, o_out_buf_.data_as<bf16>(), conv_delta_buf_.data_as<bf16>(),
                    lw.attn_conv.base_kernel.data_as<bf16>(), conv_out_buf_.data_as<bf16>(),
                    B, H, B, cfg_.conv_kernel_size, cfg_.conv_group_size, /*side=*/1);
                barrier();
                ::ops::append_dflash2_add_rmsnorm_bf16_l0(
                    actx, cl, h_buf_.data_as<bf16>(), conv_out_buf_.data_as<bf16>(),
                    lw.post_attn_ln_w.data_as<bf16>(), normed_buf_.data_as<bf16>(),
                    B, H, cfg_.rms_norm_eps);
                barrier();

                // 6. MLP grouped conv prepare
                append_linear(lw.mlp_conv.kernel_proj_w, lw.mlp_conv.kernel_proj_nf4, lw.mlp_conv.kernel_proj_mlx,
                              normed_buf_.data_as<bf16>(), conv_delta_buf_.data_as<bf16>(), B, conv_out, H);
                barrier();
                ::ops::append_dflash2_grouped_conv_bf16_l0(
                    actx, cl, normed_buf_.data_as<bf16>(), conv_delta_buf_.data_as<bf16>(),
                    lw.mlp_conv.base_kernel.data_as<bf16>(), conv_out_buf_.data_as<bf16>(),
                    B, H, B, cfg_.conv_kernel_size, cfg_.conv_group_size, /*side=*/0);
                barrier();

                if (plan.h_prof_ts && l == 0) {
                    (void)zeCommandListAppendWriteGlobalTimestamp(cl, plan.h_prof_ts + 6, nullptr, 0, nullptr);
                }
                // 7. Gate/Up + SwiGLU -> Down
                if (lw.gate_up_mlx.valid()) {
                    const aurex::DType sc_dt = (lw.gate_up_mlx.scales.dtype() == aila::DType::bf16)
                        ? aurex::DType::BF16 : aurex::DType::F32;
                    const int packed_cols = static_cast<int>((static_cast<int64_t>(H) * lw.gate_up_mlx.bits) / 32);
                    const auto w_v = aurex::TensorView::make_2d(
                        const_cast<void*>(lw.gate_up_mlx.packed.data()), 2 * I, packed_cols, aurex::DType::U32);
                    const auto s_v = aurex::TensorView::make_2d(
                        const_cast<void*>(lw.gate_up_mlx.scales.data()), 2 * I, H / lw.gate_up_mlx.group_size, sc_dt);
                    const auto b_v = aurex::TensorView::make_2d(
                        const_cast<void*>(lw.gate_up_mlx.biases.data()), 2 * I, H / lw.gate_up_mlx.group_size, sc_dt);
                    const bool gs_ok = (lw.gate_up_mlx.group_size == 64) ||
                                       (lw.gate_up_mlx.bits == 4 && lw.gate_up_mlx.group_size == 256);
                    const bool single_pass_row = (B >= 1 && B <= 4) || B == 7 || B == 8;
                    if (single_pass_row && (H % 256 == 0) && gs_ok) {
                        const auto x_v = aurex::TensorView::make_2d(conv_out_buf_.data_as<bf16>(), B, H, aurex::DType::BF16);
                        const auto y_v = aurex::TensorView::make_2d(gate_buf_.data_as<bf16>(), B, I, aurex::DType::BF16);
                        aurex::detail::append_gemv_mlx_affine_gate_up_swiglu_bf16_l0(
                            actx, cl, w_v, s_v, b_v, x_v, y_v, lw.gate_up_mlx.bits, lw.gate_up_mlx.group_size);
                    } else if (B >= 5 && B <= 16 && gs_ok && (H % 64 == 0) && (I % 64 == 0)) {
                        const auto x_v = aurex::TensorView::make_2d(conv_out_buf_.data_as<bf16>(), B, H, aurex::DType::BF16);
                        const auto y_v = aurex::TensorView::make_2d(gate_buf_.data_as<bf16>(), B, I, aurex::DType::BF16);
                        aurex::detail::append_gemm_mlx_affine_gate_up_swiglu_bf16_l0(
                            actx, cl, x_v, w_v, s_v, b_v, y_v, lw.gate_up_mlx.bits, lw.gate_up_mlx.group_size);
                    } else {
                        for (int off = 0; off < B; off += 4) {
                            const int chunk = std::min(4, B - off);
                            const auto x_v = aurex::TensorView::make_2d(
                                conv_out_buf_.data_as<bf16>() + static_cast<size_t>(off) * H, chunk, H, aurex::DType::BF16);
                            const auto y_v = aurex::TensorView::make_2d(
                                gate_buf_.data_as<bf16>() + static_cast<size_t>(off) * I, chunk, I, aurex::DType::BF16);
                            aurex::detail::append_gemv_mlx_affine_gate_up_swiglu_bf16_l0(
                                actx, cl, w_v, s_v, b_v, x_v, y_v, lw.gate_up_mlx.bits, lw.gate_up_mlx.group_size);
                        }
                    }
                    barrier();
                } else if (lw.gate_up_nf4.valid()) {
                    const aurex::DType sc_dt = (lw.gate_up_nf4.absmax.dtype() == aila::DType::bf16)
                        ? aurex::DType::BF16 : aurex::DType::F32;
                    const auto w_v = aurex::TensorView::make_2d(
                        const_cast<void*>(lw.gate_up_nf4.packed.data()), 2 * I, H / 2, aurex::DType::U8);
                    const auto s_v = aurex::TensorView::make_2d(
                        const_cast<void*>(lw.gate_up_nf4.absmax.data()), 2 * I, H / 64, sc_dt);
                    if (s_l0_nf4_r8 && B == 8 &&
                        ::ops::append_dflash2_nf4_gate_up_swiglu_r8_l0(
                            actx, cl, lw.gate_up_nf4.packed.data_as<uint8_t>(), lw.gate_up_nf4.absmax.data(),
                            lw.gate_up_nf4.absmax.dtype() == aila::DType::bf16,
                            conv_out_buf_.data_as<bf16>(), gate_buf_.data_as<bf16>(), B, I, H, 64)) {
                    } else {
                        for (int off = 0; off < B; off += 4) {
                            const int chunk = std::min(4, B - off);
                            const auto x_v = (chunk == 1)
                                ? aurex::TensorView::make_1d(conv_out_buf_.data_as<bf16>() + static_cast<size_t>(off) * H, H, aurex::DType::BF16)
                                : aurex::TensorView::make_2d(conv_out_buf_.data_as<bf16>() + static_cast<size_t>(off) * H, chunk, H, aurex::DType::BF16);
                            const auto y_v = (chunk == 1)
                                ? aurex::TensorView::make_1d(gate_buf_.data_as<bf16>() + static_cast<size_t>(off) * I, I, aurex::DType::BF16)
                                : aurex::TensorView::make_2d(gate_buf_.data_as<bf16>() + static_cast<size_t>(off) * I, chunk, I, aurex::DType::BF16);
                            aurex::detail::append_gemv_nf4_gate_up_swiglu_bf16_l0(actx, cl, w_v, s_v, x_v, y_v, 64, nullptr);
                        }
                    }
                    barrier();
                } else {
                    append_linear(lw.gate_proj_w, lw.gate_up_nf4, lw.gate_up_mlx, conv_out_buf_.data_as<bf16>(), gate_buf_.data_as<bf16>(), B, I, H);
                    append_linear(lw.up_proj_w, lw.gate_up_nf4, lw.gate_up_mlx, conv_out_buf_.data_as<bf16>(), up_buf_.data_as<bf16>(), B, I, H);
                    barrier();
                    ::ops::append_dflash2_swiglu_bf16_l0(
                        actx, cl, gate_buf_.data_as<bf16>(), up_buf_.data_as<bf16>(), gate_buf_.data_as<bf16>(), B * I);
                    barrier();
                }

                append_linear(lw.down_proj_w, lw.down_proj_nf4, lw.down_proj_mlx, gate_buf_.data_as<bf16>(), mlp_out_buf_.data_as<bf16>(), B, H, I);
                barrier();
                ::ops::append_dflash2_grouped_conv_bf16_l0(
                    actx, cl, mlp_out_buf_.data_as<bf16>(), conv_delta_buf_.data_as<bf16>(),
                    lw.mlp_conv.base_kernel.data_as<bf16>(), conv_out_buf_.data_as<bf16>(),
                    B, H, B, cfg_.conv_kernel_size, cfg_.conv_group_size, /*side=*/1);
                barrier();

                if (plan.h_prof_ts && l == 0) {
                    (void)zeCommandListAppendWriteGlobalTimestamp(cl, plan.h_prof_ts + 7, nullptr, 0, nullptr);
                }
                // 8. FUSED residual add + next layer input_ln (or final_norm_w_ on last layer)
                if (l + 1 < cfg_.num_hidden_layers) {
                    ::ops::append_dflash2_add_rmsnorm_bf16_l0(
                        actx, cl, h_buf_.data_as<bf16>(), conv_out_buf_.data_as<bf16>(),
                        layers_[static_cast<size_t>(l + 1)].input_ln_w.data_as<bf16>(),
                        normed_buf_.data_as<bf16>(), B, H, cfg_.rms_norm_eps);
                } else {
                    ::ops::append_dflash2_add_rmsnorm_bf16_l0(
                        actx, cl, h_buf_.data_as<bf16>(), conv_out_buf_.data_as<bf16>(),
                        final_norm_w_.data_as<bf16>(),
                        draft_hidden_out_.data_as<bf16>(), B, H, cfg_.rms_norm_eps);
                }
                barrier();
            }

            if (plan.h_prof_ts) {
                (void)zeCommandListAppendWriteGlobalTimestamp(cl, plan.h_prof_ts + 1, nullptr, 0, nullptr);
            }
            // 9. LM Head + Selector hidden projection in PARALLEL!
            bf16* pred_hidden = draft_hidden_out_.data_as<bf16>() + H;
            append_linear(selector_hidden_proj_w_, selector_hidden_proj_nf4_, selector_hidden_proj_mlx_,
                          pred_hidden, selector_proj_h_.data_as<bf16>(), proposals, R, H);

            if (lm_head.kind == DFlash2LmHeadL0Desc::Kind::MLX) {
                if (!lm_head.bias_ptr) {
                    throw std::runtime_error("DFlash2DraftL0: MLX LM head missing bias_ptr");
                }
                const int packed_cols = static_cast<int>((static_cast<int64_t>(H) * lm_head.bits) / 32);
                const aurex::DType sc_dt = lm_head.scale_is_bf16 ? aurex::DType::BF16 : aurex::DType::F32;
                const auto w_v = aurex::TensorView::make_2d(
                    const_cast<void*>(lm_head.weight_ptr), V, packed_cols, aurex::DType::U32);
                const auto s_v = aurex::TensorView::make_2d(
                    const_cast<void*>(lm_head.scale_ptr), V, H / lm_head.group_size, sc_dt);
                const auto b_v = aurex::TensorView::make_2d(
                    const_cast<void*>(lm_head.bias_ptr), V, H / lm_head.group_size, sc_dt);
                const bool single_pass_row = (proposals >= 1 && proposals <= 4) || proposals == 7 || proposals == 8;
                if (single_pass_row && (H % 256 == 0) && lm_head.group_size == 64) {
                    const auto x_v = (proposals == 1)
                        ? aurex::TensorView::make_1d(pred_hidden, H, aurex::DType::BF16)
                        : aurex::TensorView::make_2d(pred_hidden, proposals, H, aurex::DType::BF16);
                    const auto y_v = (proposals == 1)
                        ? aurex::TensorView::make_1d(logits_dev, V, aurex::DType::BF16)
                        : aurex::TensorView::make_2d(logits_dev, proposals, V, aurex::DType::BF16);
                    aurex::detail::append_gemv_mlx_affine_bf16_l0(
                        actx, cl, w_v, s_v, b_v, x_v, y_v, lm_head.bits, lm_head.group_size);
                } else if (proposals >= 5 && lm_head.group_size == 64 && (H % 64 == 0)) {
                    const auto x_v = aurex::TensorView::make_2d(pred_hidden, proposals, H, aurex::DType::BF16);
                    const auto y_v = aurex::TensorView::make_2d(logits_dev, proposals, V, aurex::DType::BF16);
                    aurex::detail::append_gemm_mlx_affine_bf16_l0(
                        actx, cl, x_v, w_v, s_v, b_v, y_v, lm_head.bits, lm_head.group_size);
                } else {
                    for (int off = 0; off < proposals; off += 4) {
                        const int chunk = std::min(4, proposals - off);
                        const auto x_v = (chunk == 1)
                            ? aurex::TensorView::make_1d(pred_hidden + static_cast<size_t>(off) * H, H, aurex::DType::BF16)
                            : aurex::TensorView::make_2d(pred_hidden + static_cast<size_t>(off) * H, chunk, H, aurex::DType::BF16);
                        const auto y_v = (chunk == 1)
                            ? aurex::TensorView::make_1d(logits_dev + static_cast<size_t>(off) * V, V, aurex::DType::BF16)
                            : aurex::TensorView::make_2d(logits_dev + static_cast<size_t>(off) * V, chunk, V, aurex::DType::BF16);
                        aurex::detail::append_gemv_mlx_affine_bf16_l0(
                            actx, cl, w_v, s_v, b_v, x_v, y_v, lm_head.bits, lm_head.group_size);
                    }
                }
            } else if (lm_head.kind == DFlash2LmHeadL0Desc::Kind::W8A16) {
                const bool used_fast_multi = (!lm_head.weight_is_u8) &&
                    ::ops::append_dflash2_lmhead_w8a16_fast_l0(
                        actx, cl, lm_head.weight_ptr, lm_head.scale_ptr, lm_head.scale_is_bf16,
                        pred_hidden, logits_dev, proposals, V, H, lm_head.group_size);
                if (!used_fast_multi) {
                    const auto w_v = aurex::TensorView::make_2d(
                        const_cast<void*>(lm_head.weight_ptr), V, H,
                        lm_head.weight_is_u8 ? aurex::DType::U8 : aurex::DType::I8);
                    const auto s_v = aurex::TensorView::make_2d(
                        const_cast<void*>(lm_head.scale_ptr), V, H / lm_head.group_size,
                        lm_head.scale_is_bf16 ? aurex::DType::BF16 : aurex::DType::F32);
                    for (int off = 0; off < proposals; off += 4) {
                        const int chunk = std::min(4, proposals - off);
                        const auto x_v = aurex::TensorView::make_2d(
                            pred_hidden + static_cast<size_t>(off) * H, chunk, H, aurex::DType::BF16);
                        const auto y_v = aurex::TensorView::make_2d(
                            logits_dev + static_cast<size_t>(off) * V, chunk, V, aurex::DType::BF16);
                        aurex::detail::append_gemv_w8a16_bf16_l0(actx, cl, w_v, s_v, x_v, y_v, lm_head.group_size);
                    }
                }
            } else if (lm_head.kind == DFlash2LmHeadL0Desc::Kind::NF4) {
                const auto w_v = aurex::TensorView::make_2d(
                    const_cast<void*>(lm_head.weight_ptr), V, H / 2, aurex::DType::U8);
                const auto s_v = aurex::TensorView::make_2d(
                    const_cast<void*>(lm_head.scale_ptr), V, H / lm_head.group_size,
                    lm_head.scale_is_bf16 ? aurex::DType::BF16 : aurex::DType::F32);
                for (int off = 0; off < proposals; off += 4) {
                    const int chunk = std::min(4, proposals - off);
                    const auto x_v = (chunk == 1)
                        ? aurex::TensorView::make_1d(pred_hidden + static_cast<size_t>(off) * H, H, aurex::DType::BF16)
                        : aurex::TensorView::make_2d(pred_hidden + static_cast<size_t>(off) * H, chunk, H, aurex::DType::BF16);
                    const auto y_v = (chunk == 1)
                        ? aurex::TensorView::make_1d(logits_dev + static_cast<size_t>(off) * V, V, aurex::DType::BF16)
                        : aurex::TensorView::make_2d(logits_dev + static_cast<size_t>(off) * V, chunk, V, aurex::DType::BF16);
                    aurex::detail::append_gemv_nf4_bf16_l0(actx, cl, w_v, s_v, x_v, y_v, lm_head.group_size, nullptr);
                }
            } else if (lm_head.kind == DFlash2LmHeadL0Desc::Kind::BF16_NT) {
                const auto a_v = aurex::TensorView::make_2d(pred_hidden, proposals, H, aurex::DType::BF16);
                const auto b_v = aurex::TensorView::make_2d(const_cast<void*>(lm_head.weight_ptr), V, H, aurex::DType::BF16);
                const auto c_v = aurex::TensorView::make_2d(logits_dev, proposals, V, aurex::DType::BF16);
                aurex::detail::append_gemm_bf16_nt_l0(actx, cl, a_v, b_v, c_v);
            }
            barrier();

            if (plan.h_prof_ts) {
                (void)zeCommandListAppendWriteGlobalTimestamp(cl, plan.h_prof_ts + 2, nullptr, 0, nullptr);
            }
            // 10. Row-wise Top-K
            ::ops::append_dflash2_row_topk_bf16_l0(
                actx, cl, logits_dev, proposals, V, K,
                cfg_.output_multiplier, cfg_.final_logit_softcapping,
                topk_scratch_vals_.data_as<float>(),
                topk_scratch_ids_.data_as<int32_t>(),
                topk_ids_dev_.data_as<int32_t>(),
                topk_vals_dev_.data_as<float>());
            barrier();

            // 11. D2H small selector tensors (~5 KB total) when selector runs on host
            if (need_host_selector) {
                const size_t proj_bytes = static_cast<size_t>(proposals) * static_cast<size_t>(R) * sizeof(bf16);
                const size_t ids_bytes = static_cast<size_t>(proposals) * static_cast<size_t>(K) * sizeof(int32_t);
                const size_t vals_bytes = static_cast<size_t>(proposals) * static_cast<size_t>(K) * sizeof(float);
                if (zeCommandListAppendMemoryCopy(cl, plan.h_selector_proj, selector_proj_h_.data(), proj_bytes,
                                                  nullptr, 0, nullptr) != ZE_RESULT_SUCCESS ||
                    zeCommandListAppendMemoryCopy(cl, plan.h_topk_ids, topk_ids_dev_.data(), ids_bytes,
                                                  nullptr, 0, nullptr) != ZE_RESULT_SUCCESS ||
                    zeCommandListAppendMemoryCopy(cl, plan.h_topk_vals, topk_vals_dev_.data(), vals_bytes,
                                                  nullptr, 0, nullptr) != ZE_RESULT_SUCCESS) {
                    throw std::runtime_error("DFlash2DraftL0: D2H selector copy failed");
                }
            }

            if (plan.h_prof_ts) {
                barrier();
                (void)zeCommandListAppendWriteGlobalTimestamp(cl, plan.h_prof_ts + 3, nullptr, 0, nullptr);
            }
            if (zeCommandListAppendBarrier(cl, plan.events->event(0), 0, nullptr) != ZE_RESULT_SUCCESS ||
                zeCommandListClose(cl) != ZE_RESULT_SUCCESS) {
                throw std::runtime_error("DFlash2DraftL0: close command list failed");
            }
        } catch (const std::exception& ex) {
            AILA_LOG_WARN("[DFlash2] Draft L0 graph build failed, falling back to eager SYCL: %s", ex.what());
            plan.DestroyEntry(entry);
            return false;
        }

        entry.state_id = state.state_id;
        entry.alloc_gen = state.alloc_gen;
        entry.state_k0 = k0;
        entry.state_v0 = v0;
        entry.kv_capacity = state.kv_capacity;
        entry.lm_head = lm_head;
        entry.logits_dev = logits_dev;
        entry.use_host_anchor = use_host_anchor;
        entry.mask_embeds_dev = exp_mask;
        entry.block_embeds_dev_fallback = exp_fallback;
        entry.codebooks_on_host = need_host_selector;
    }
    auto& active_entry = plan.entries[static_cast<size_t>(slot)];
    active_entry.last_used = ++plan.use_clock;

    // Ensure any prior SYCL AppendTargetContext writes to draft KV cache are visible to ze_compute_queue().
    WaitPendingContextSync();

    *plan.h_prefix_len = start_pos;
    if (use_host_anchor) {
        std::memcpy(plan.h_anchor_embed, anchor_embed_host_src, static_cast<size_t>(H) * sizeof(bf16));
    }

    plan.events->reset(0);
    if (zeCommandQueueExecuteCommandLists(actx.ze_compute_queue(), 1, &active_entry.cl, nullptr) != ZE_RESULT_SUCCESS) {
        return false;
    }
    if (zeEventHostSynchronize(plan.events->event(0), UINT64_MAX) != ZE_RESULT_SUCCESS) {
        return false;
    }

    // After zeEventHostSynchronize(plan.events->event(0)), any earlier L0 context append on the same
    // in-order ze_compute_queue() is guaranteed complete as well.
    if (ctx_l0_plan_) ctx_l0_plan_->pending = false;
    const auto t_sel0 = plan.h_prof_ts ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

    out_tokens.resize(static_cast<size_t>(proposals));
    if (need_host_selector) {
        if (do_sample) {
            if (out_dist) {
                out_dist->top_k = K;
                out_dist->ids.assign(static_cast<size_t>(proposals) * static_cast<size_t>(K), -1);
                out_dist->probs.assign(static_cast<size_t>(proposals) * static_cast<size_t>(K), 0.0f);
                out_dist->counts.assign(static_cast<size_t>(proposals), 0);
                out_dist->confidences.assign(static_cast<size_t>(proposals), 0.0f);
            }
            ::ops::dflash2_selector_sample_host(
                plan.h_selector_proj,
                plan.h_topk_ids,
                plan.h_topk_vals,
                pred_codebook_host_,
                succ_codebook_host_,
                proposals, K, R, V, anchor_token_id,
                sample_params->inv_temperature,
                sample_params->top_k,
                sample_params->top_p,
                sample_params->banned_tokens,
                *sample_params->rng,
                out_tokens.data(),
                out_dist ? out_dist->ids.data() : nullptr,
                out_dist ? out_dist->probs.data() : nullptr,
                out_dist ? out_dist->counts.data() : nullptr,
                out_dist ? out_dist->confidences.data() : nullptr);
            if (out_margins) {
                if (out_dist) *out_margins = out_dist->confidences;
                else out_margins->clear();
            }
        } else {
            if (out_margins) out_margins->resize(static_cast<size_t>(proposals));
            ::ops::dflash2_selector_greedy_host(
                plan.h_selector_proj,
                plan.h_topk_ids,
                plan.h_topk_vals,
                pred_codebook_host_,
                succ_codebook_host_,
                proposals, K, R, V, anchor_token_id,
                out_tokens.data(),
                out_margins ? out_margins->data() : nullptr,
                sample_params ? sample_params->banned_tokens : nullptr);
        }
    } else {
        ::ops::dflash2_selector_greedy_device(
            ctx,
            selector_proj_h_.data_as<bf16>(),
            topk_ids_dev_.data_as<int32_t>(),
            topk_vals_dev_.data_as<float>(),
            pred_codebook_dev_.data_as<bf16>(),
            succ_codebook_dev_.data_as<bf16>(),
            proposals, K, R, V, anchor_token_id,
            selected_toks_dev_.data_as<int32_t>());
        ctx.memcpy_d2h(out_tokens.data(), selected_toks_dev_.data(),
                       static_cast<size_t>(proposals) * sizeof(int32_t));
        if (out_margins) out_margins->clear();
    }
    if (plan.h_prof_ts && plan.prof_tick_ns > 0.0) {
        const double sel_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_sel0).count();
        const double scale_ms = plan.prof_tick_ns * 1e-6;
        const double bb_ms = static_cast<double>(plan.h_prof_ts[1] - plan.h_prof_ts[0]) * scale_ms;
        const double lm_ms = static_cast<double>(plan.h_prof_ts[2] - plan.h_prof_ts[1]) * scale_ms;
        const double tk_ms = static_cast<double>(plan.h_prof_ts[3] - plan.h_prof_ts[2]) * scale_ms;
        plan.prof_backbone_ms += bb_ms;
        plan.prof_lmhead_ms += lm_ms;
        plan.prof_topk_ms += tk_ms;
        plan.prof_sel_ms += sel_ms;
        const double l0_attn = static_cast<double>(plan.h_prof_ts[5] - plan.h_prof_ts[4]) * scale_ms;
        const double l0_mlp  = static_cast<double>(plan.h_prof_ts[7] - plan.h_prof_ts[6]) * scale_ms;
        const double l0_tot  = static_cast<double>(plan.h_prof_ts[7] - plan.h_prof_ts[0]) * scale_ms;
        plan.prof_l0_attn_ms += l0_attn;
        plan.prof_l0_mlp_ms += l0_mlp;
        plan.prof_l0_other_ms += (l0_tot - l0_attn - l0_mlp);
        plan.prof_total_ms += bb_ms + lm_ms + tk_ms + sel_ms;
        plan.prof_steps += 1;
        if (plan.prof_steps % 20 == 0 || plan.prof_steps == 5) {
            const double inv = 1.0 / static_cast<double>(plan.prof_steps);
            AILA_LOG_INFO("[DFlash2 L0Prof] steps=%d avg_ms(backbone=%.3f [L0:attn=%.3f,mlp=%.3f,oth=%.3f] lmhead=%.3f topk_d2h=%.3f host_sel=%.3f sum=%.3f)",
                          plan.prof_steps, plan.prof_backbone_ms * inv,
                          plan.prof_l0_attn_ms * inv, plan.prof_l0_mlp_ms * inv, plan.prof_l0_other_ms * inv,
                          plan.prof_lmhead_ms * inv, plan.prof_topk_ms * inv, plan.prof_sel_ms * inv, plan.prof_total_ms * inv);
        }
    }
    return true;
}

} // namespace aila
