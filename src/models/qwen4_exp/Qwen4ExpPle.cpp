#include "Qwen4ExpPle.hpp"
#include "base/ResourceConfig.hpp"
#include "ops/CpuTilePool.hpp"
#include "ops/MlxAffineHostDequant.hpp"
#include "base/EnvUtils.hpp"
#include "base/Profiling.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#elif defined(__linux__)
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <unistd.h>
#endif

static constexpr float kDefaultNf4QuantMap[16] = {
    -1.0f, -0.6961928009986877f, -0.5250730514526367f, -0.39491748809814453f,
    -0.28444138169288635f, -0.18477343022823334f, -0.09105003625154495f, 0.0f,
    0.07958029955625534f, 0.16093020141124725f, 0.24611230194568634f, 0.33791524171829224f,
    0.4407079219818115f, 0.5626170039176941f, 0.7229568362236023f, 1.0f
};

Qwen4ExpPle::~Qwen4ExpPle() {
    cleanup();
}

Qwen4ExpPle::Qwen4ExpPle(Qwen4ExpPle&& other) noexcept {
    *this = std::move(other);
}

Qwen4ExpPle& Qwen4ExpPle::operator=(Qwen4ExpPle&& other) noexcept {
    if (this == &other) return *this;
    cleanup();

    const uint64_t previous_workspace_generation = workspace_generation_;
    ctx_ = other.ctx_;
    ple_layer_id_ = other.ple_layer_id_;
    max_tokens_ = other.max_tokens_;
    compute_capacity_ = other.compute_capacity_;
    eps_ = other.eps_;
    embed_dim_ = other.embed_dim_;
    head_dim_ = other.head_dim_;
    hc_hidden_size_ = other.hc_hidden_size_;
    row_packed_bytes_ = other.row_packed_bytes_;
    row_scales_count_ = other.row_scales_count_;

    layer_multipliers_ = other.layer_multipliers_;
    ngram_heads_vocab_sizes_ = other.ngram_heads_vocab_sizes_;
    ngram_heads_offsets_ = other.ngram_heads_offsets_;

    shards_ = std::move(other.shards_);
    mlx_tables_ = std::move(other.mlx_tables_);
    mlx_shards_ = std::move(other.mlx_shards_);
    is_mlx_ = other.is_mlx_;
    mlx_shard_mode_ = other.mlx_shard_mode_;
    norm_plus_one_ = other.norm_plus_one_;
    rows_per_shard_ = other.rows_per_shard_;
    host_shard_arena_ = other.host_shard_arena_;
    host_shard_arena_bytes_ = other.host_shard_arena_bytes_;
    host_shard_shm_handle_ = other.host_shard_shm_handle_;
    host_shard_is_shm_ = other.host_shard_is_shm_;
    resident_host_shards_ = other.resident_host_shards_;
    other.host_shard_arena_ = nullptr;
    other.host_shard_arena_bytes_ = 0;
    other.host_shard_shm_handle_ = nullptr;
    other.host_shard_is_shm_ = false;
    other.resident_host_shards_ = false;

    key_proj_ = std::move(other.key_proj_);
    value_proj_ = std::move(other.value_proj_);
    norm_key_w_ = std::move(other.norm_key_w_);
    norm_query_w_ = std::move(other.norm_query_w_);
    norm_conv_w_ = std::move(other.norm_conv_w_);
    owned_conv1d_w_ = std::move(other.owned_conv1d_w_);
    conv1d_w_ptr_ = other.conv1d_w_ptr_;

    scratch_key_ = std::move(other.scratch_key_);
    scratch_val_ = std::move(other.scratch_val_);

    key_buf_ = std::move(other.key_buf_);
    value_buf_ = std::move(other.value_buf_);
    key_normed_ = std::move(other.key_normed_);
    query_normed_ = std::move(other.query_normed_);
    gv_buf_ = std::move(other.gv_buf_);
    gv_normed_ = std::move(other.gv_normed_);
    const uint64_t generation_max =
        (std::numeric_limits<uint64_t>::max)();
    workspace_generation_ =
        std::max(previous_workspace_generation, other.workspace_generation_);
    if (workspace_generation_ != generation_max) ++workspace_generation_;
    initialized_ = other.initialized_;

    other.cleanup();
    return *this;
}

void Qwen4ExpPle::release_host_shard_arena() {
#ifdef _WIN32
    if (host_shard_arena_) {
        if (host_shard_is_shm_) {
            UnmapViewOfFile(host_shard_arena_);
        } else {
            VirtualFree(host_shard_arena_, 0, MEM_RELEASE);
        }
    }
    if (host_shard_shm_handle_) {
        CloseHandle(static_cast<HANDLE>(host_shard_shm_handle_));
    }
#else
    if (host_shard_arena_) {
        // Non-Windows keeps the existing private malloc arena (no shm_open path here).
        std::free(host_shard_arena_);
    }
#endif
    host_shard_arena_ = nullptr;
    host_shard_shm_handle_ = nullptr;
    host_shard_is_shm_ = false;
    host_shard_arena_bytes_ = 0;
    resident_host_shards_ = false;
}

void Qwen4ExpPle::cleanup() {
    if ((compute_capacity_ > 0 || key_buf_.valid() || value_buf_.valid() ||
         key_normed_.valid() || query_normed_.valid() || gv_buf_.valid() ||
         gv_normed_.valid()) &&
        workspace_generation_ !=
            (std::numeric_limits<uint64_t>::max)()) {
        ++workspace_generation_;
    }
    if (worker_thread_.joinable()) {
        {
            std::lock_guard<std::mutex> lock(worker_mutex_);
            stop_worker_ = true;
            worker_cv_.notify_all();
        }
        worker_thread_.join();
    }
    task_queue_.clear();
    stop_worker_ = false;
    current_task_id_ = 0;
    completed_task_id_ = 0;
    next_staging_slot_ = 0;
    slot_task_ids_.fill(0);

    if (copy_q_) {
        try { copy_q_->wait_and_throw(); } catch (...) {}
        copy_q_.reset();
    }
    if (ctx_) {
        try {
            ctx_->synchronize();
        } catch (...) {}
        for (int s = 0; s < kNumStagingSlots; ++s) {
            if (pinned_staging_embed_slots_[s]) {
                ctx_->free_host(pinned_staging_embed_slots_[s]);
                pinned_staging_embed_slots_[s] = nullptr;
            }
            dev_embed_slots_[s] = Tensor();
            slot_ngram_ids_[s].clear();
            slot_input_ids_[s].clear();
            slot_history_[s].clear();
            slot_h2d_events_[s] = sycl::event{};
        }
    }
    pinned_staging_embed_ = nullptr;
    ctx_ = nullptr;
    conv1d_w_ptr_ = nullptr;
    staging_embed_bytes_ = 0;
    shards_.clear();
    mlx_tables_.clear();
    mlx_shards_.clear();
    is_mlx_ = false;
    mlx_shard_mode_ = false;
    norm_plus_one_ = true;
    rows_per_shard_ = 0;
    release_host_shard_arena();
    dev_embed_ = Tensor();
    key_buf_ = Tensor();
    value_buf_ = Tensor();
    key_normed_ = Tensor();
    query_normed_ = Tensor();
    gv_buf_ = Tensor();
    gv_normed_ = Tensor();
    norm_key_w_ = Tensor();
    norm_query_w_ = Tensor();
    norm_conv_w_ = Tensor();
    owned_conv1d_w_ = Tensor();
    initialized_ = false;
    compute_capacity_ = 0;
}

namespace {

bool upload_and_load_bnb(Context& ctx, ModelWeights& weights, const std::string& name,
                         Bnb4BitWeightRef& ref, std::string* err, int64_t in_hint) {
    if (weights.has_host(name)) {
        weights.upload(name, ctx);
        if (weights.has_host(name + ".absmax")) weights.upload(name + ".absmax", ctx);
        if (weights.has_host(name + ".quant_map")) weights.upload(name + ".quant_map", ctx);
        if (weights.has_host(name + ".nested_absmax")) weights.upload(name + ".nested_absmax", ctx);
        if (weights.has_host(name + ".nested_quant_map")) weights.upload(name + ".nested_quant_map", ctx);
        if (weights.has_host(name + ".quant_state.bitsandbytes__nf4")) weights.upload(name + ".quant_state.bitsandbytes__nf4", ctx);
    }
    return LoadBnb4BitWeightRef(ctx, weights, name, ref, err, in_hint);
}

void load_norm_as_f32(Context& ctx, ModelWeights& weights, const std::string& name, Tensor& out_tensor, int hc_hidden_size) {
    out_tensor = Tensor::allocate(ctx, {hc_hidden_size}, aila::DType::f32);
    if (weights.has_host(name)) {
        auto view = weights.host_view(name);
        const bf16* src = reinterpret_cast<const bf16*>(view.ptr);
        std::vector<float> f32_vals(static_cast<size_t>(hc_hidden_size));
        for (int i = 0; i < hc_hidden_size; ++i) {
            f32_vals[i] = static_cast<float>(src[i]);
        }
        ctx.memcpy_h2d(out_tensor.data(), f32_vals.data(), f32_vals.size() * sizeof(float));
    } else if (weights.has(name)) {
        Tensor& t = weights.get(name);
        std::vector<bf16> src(static_cast<size_t>(hc_hidden_size));
        ctx.memcpy_d2h(src.data(), t.data(), src.size() * sizeof(bf16));
        std::vector<float> f32_vals(static_cast<size_t>(hc_hidden_size));
        for (int i = 0; i < hc_hidden_size; ++i) {
            f32_vals[i] = static_cast<float>(src[i]);
        }
        ctx.memcpy_h2d(out_tensor.data(), f32_vals.data(), f32_vals.size() * sizeof(float));
    } else {
        ctx.queue().memset(out_tensor.data(), 0, out_tensor.size_bytes()).wait_and_throw();
    }
}

} // namespace

bool Qwen4ExpPle::init(Context& ctx,
                       ModelWeights& weights,
                       int ple_layer_id,
                       int max_tokens,
                       float eps,
                       std::string* error_message,
                       int embed_dim,
                       bool defer_host_ram_offload,
                       bool raw_hf_norms,
                       const QuantizationConfig* quant_cfg) {
    cleanup();

    const int eff_embed_dim = embed_dim > 0 ? embed_dim : EMBED_DIM;
    if ((eff_embed_dim % NUM_HEADS) != 0 || ((eff_embed_dim / NUM_HEADS) % 32) != 0) {
        if (error_message) {
            *error_message = "Qwen4ExpPle: invalid embed_dim=" + std::to_string(eff_embed_dim);
        }
        return false;
    }

    ctx_ = &ctx;
    ple_layer_id_ = ple_layer_id;
    max_tokens_ = max_tokens > 0 ? max_tokens : 2048;
    eps_ = eps;
    embed_dim_ = eff_embed_dim;
    head_dim_ = embed_dim_ / NUM_HEADS;
    hc_hidden_size_ = HC_COUNT * embed_dim_;
    row_packed_bytes_ = head_dim_ / 2;
    row_scales_count_ = head_dim_ / 32;

    const std::string layer_tag = "layers." + std::to_string(ple_layer_id_) + ".ple.";
    const std::string candidate_prefixes[4] = {
        "model." + layer_tag,
        "language_model.model." + layer_tag,
        "model.language_model." + layer_tag,
        "language_model." + layer_tag,
    };
    std::string prefix = candidate_prefixes[2];
    bool matched_prefix = false;
    for (const auto& cand : candidate_prefixes) {
        if (weights.has_host(cand + "key_proj.weight") ||
            weights.has_host(cand + "ple_embedding.ngram_embedding.0.weight") ||
            weights.has_host(cand + "ple_embedding.ngram_embedding.shards.0.weight") ||
            weights.has_host(cand + "ple_embedding.ngram_embedding.shard_0.weight")) {
            prefix = cand;
            matched_prefix = true;
            break;
        }
    }
    if (!matched_prefix) {
        prefix = candidate_prefixes[2];
    }
    const bool mlx_per_head =
        weights.has_host(prefix + "ple_embedding.ngram_embedding.0.weight") &&
        weights.has_host(prefix + "ple_embedding.ngram_embedding.0.scales") &&
        weights.has_host(prefix + "ple_embedding.ngram_embedding.0.biases");
    const bool mlx_shard =
        weights.has_host(prefix + "ple_embedding.ngram_embedding.shards.0.weight") &&
        weights.has_host(prefix + "ple_embedding.ngram_embedding.shards.0.scales") &&
        weights.has_host(prefix + "ple_embedding.ngram_embedding.shards.0.biases");
    is_mlx_ = mlx_per_head || mlx_shard;
    mlx_shard_mode_ = mlx_shard;
    norm_plus_one_ = !raw_hf_norms;
    auto resolve_quant_hints = [&](const std::string& base, int* bits_hint, int* gs_hint) {
        *bits_hint = 0;
        *gs_hint = 0;
        if (quant_cfg) quant_cfg->resolve_tensor_affine(base, bits_hint, gs_hint);
    };

    // 1. Layer multipliers
    std::string mult_key = prefix + "ple_embedding.layer_multipliers";
    if (weights.has_host(mult_key)) {
        auto view = weights.host_view(mult_key);
        std::memcpy(layer_multipliers_.data(), view.ptr, 3 * sizeof(int64_t));
    } else if (weights.has(mult_key)) {
        ctx.memcpy_d2h(layer_multipliers_.data(), weights.get(mult_key).data(), 3 * sizeof(int64_t));
    } else {
        layer_multipliers_ = {23703573157769LL, 20109073645365LL, 8052911324071LL};
    }

    shards_.clear();
    mlx_tables_.clear();
    mlx_shards_.clear();
    auto load_ngram_vocab_and_offsets = [&]() {
        // 2. Ngram heads vocab sizes
        std::string vocab_key = prefix + "ple_embedding.ngram_heads_vocab_sizes";
        if (weights.has_host(vocab_key)) {
            auto view = weights.host_view(vocab_key);
            std::memcpy(ngram_heads_vocab_sizes_.data(), view.ptr, 16 * sizeof(int64_t));
        } else if (weights.has(vocab_key)) {
            ctx.memcpy_d2h(ngram_heads_vocab_sizes_.data(), weights.get(vocab_key).data(), 16 * sizeof(int64_t));
        } else {
            ngram_heads_vocab_sizes_ = {
                20000003LL, 20000023LL, 20000033LL, 20000047LL, 20000059LL, 20000063LL, 20000069LL, 20000077LL,
                20000081LL, 20000093LL, 20000107LL, 20000147LL, 20000153LL, 20000159LL, 20000161LL, 20000171LL
            };
        }

        // 3. Ngram heads offsets
        std::string offset_key = prefix + "ple_embedding.ngram_heads_offsets";
        if (weights.has_host(offset_key)) {
            auto view = weights.host_view(offset_key);
            std::memcpy(ngram_heads_offsets_.data(), view.ptr, 16 * sizeof(int64_t));
        } else if (weights.has(offset_key)) {
            ctx.memcpy_d2h(ngram_heads_offsets_.data(), weights.get(offset_key).data(), 16 * sizeof(int64_t));
        } else {
            int64_t cur = 0;
            for (int h = 0; h < 16; ++h) {
                ngram_heads_offsets_[h] = cur;
                cur += ngram_heads_vocab_sizes_[h];
            }
        }
    };
    if (mlx_per_head) {
        mlx_tables_.resize(NUM_HEADS);
        for (int h = 0; h < NUM_HEADS; ++h) {
            const std::string base = prefix + "ple_embedding.ngram_embedding." + std::to_string(h);
            auto w_view = weights.host_view(base + ".weight");
            auto s_view = weights.host_view(base + ".scales");
            auto b_view = weights.host_view(base + ".biases");
            int table_bits = 0;
            int table_gs = 0;
            int table_bits_hint = 0;
            int table_gs_hint = 0;
            int64_t table_in = 0;
            resolve_quant_hints(base, &table_bits_hint, &table_gs_hint);
            if (!w_view.valid() || !s_view.valid() || !b_view.valid() ||
                w_view.dtype != DT_U32 || s_view.dtype != DT_BF16 || b_view.dtype != DT_BF16 ||
                w_view.shape.size() != 2 || s_view.shape.size() != 2 || b_view.shape.size() != 2 ||
                w_view.shape[0] != s_view.shape[0] || s_view.shape[0] != b_view.shape[0] ||
                s_view.shape[1] != b_view.shape[1] ||
                !aila::mlx_host::resolve_affine_layout(
                    w_view.shape[1], s_view.shape[1], &table_bits, &table_gs, &table_in,
                    table_bits_hint, table_gs_hint) ||
                table_in != head_dim_) {
                if (error_message) *error_message = "Qwen4ExpPle: invalid MLX ngram_embedding table " + base;
                return false;
            }
            PleMlxTableRef ref{};
            ref.packed_weight = reinterpret_cast<const uint32_t*>(w_view.ptr);
            ref.scales = reinterpret_cast<const bf16*>(s_view.ptr);
            ref.biases = reinterpret_cast<const bf16*>(b_view.ptr);
            ref.rows = w_view.shape[0];
            ref.bits = table_bits;
            ref.group_size = table_gs;
            mlx_tables_[static_cast<size_t>(h)] = ref;
            ngram_heads_vocab_sizes_[static_cast<size_t>(h)] = ref.rows;
            ngram_heads_offsets_[static_cast<size_t>(h)] = 0; // direct per-table row index
        }
    } else if (mlx_shard) {
        load_ngram_vocab_and_offsets();
        mlx_shards_.reserve(NUM_SHARDS);
        for (int s = 0; s < NUM_SHARDS; ++s) {
            const std::string base = prefix + "ple_embedding.ngram_embedding.shards." +
                                     std::to_string(s);
            auto w_view = weights.host_view(base + ".weight");
            auto s_view = weights.host_view(base + ".scales");
            auto b_view = weights.host_view(base + ".biases");
            if (!w_view.valid()) break;
            int shard_bits = 0;
            int shard_gs = 0;
            int shard_bits_hint = 0;
            int shard_gs_hint = 0;
            int64_t shard_in = 0;
            resolve_quant_hints(base, &shard_bits_hint, &shard_gs_hint);
            if (!s_view.valid() || !b_view.valid() || w_view.dtype != DT_U32 ||
                s_view.dtype != DT_BF16 || b_view.dtype != DT_BF16 ||
                w_view.shape.size() != 2 || s_view.shape.size() != 2 || b_view.shape.size() != 2 ||
                w_view.shape[0] != s_view.shape[0] || s_view.shape[0] != b_view.shape[0] ||
                s_view.shape[1] != b_view.shape[1] ||
                !aila::mlx_host::resolve_affine_layout(
                    w_view.shape[1], s_view.shape[1], &shard_bits, &shard_gs, &shard_in,
                    shard_bits_hint, shard_gs_hint) ||
                shard_in != head_dim_) {
                if (error_message) *error_message = "Qwen4ExpPle: invalid MLX ngram shard " + base;
                cleanup();
                return false;
            }
            PleMlxShardRef ref{};
            ref.packed_weight = reinterpret_cast<const uint32_t*>(w_view.ptr);
            ref.scales = reinterpret_cast<const bf16*>(s_view.ptr);
            ref.biases = reinterpret_cast<const bf16*>(b_view.ptr);
            ref.rows = w_view.shape[0];
            ref.bits = shard_bits;
            ref.group_size = shard_gs;
            mlx_shards_.push_back(ref);
        }
        if (mlx_shards_.empty()) {
            if (error_message) *error_message = "Qwen4ExpPle: empty MLX ngram shard table";
            cleanup();
            return false;
        }
        rows_per_shard_ = mlx_shards_[0].rows;
    } else {
        load_ngram_vocab_and_offsets();

        // 4. Index embedding shards from host_view (NF4 packed or BF16 dense).
        // First scan and validate BF16 shard headers so mixed or malformed BF16
        // shards never partially mutate dimensions or shard state.
        struct PleShardScan {
            HostTensorView view;
            bool is_bf16 = false;
        };
        std::vector<PleShardScan> shard_scans;
        shard_scans.reserve(NUM_SHARDS);
        bool saw_bf16 = false;
        bool saw_nf4 = false;
        int derived_head_dim = head_dim_;
        bool have_bf16_head_dim = false;
        for (int s = 0; s < NUM_SHARDS; ++s) {
            std::string shard_w = prefix + "ple_embedding.ngram_embedding.shard_" + std::to_string(s) + ".weight";
            if (!weights.has_host(shard_w)) break;

            auto w_view = weights.host_view(shard_w);
            PleShardScan scan;
            scan.view = w_view;
            if (w_view.dtype == DT_BF16) {
                // BF16 dense shard: 2-D [rows, head_dim] row-major embeddings.
                if (!w_view.valid() || w_view.shape.size() != 2 ||
                    w_view.shape[0] <= 0 || w_view.shape[1] <= 0) {
                    if (error_message) {
                        *error_message = "Qwen4ExpPle: invalid BF16 n-gram shard shape: " + shard_w;
                    }
                    cleanup();
                    return false;
                }
                const int64_t row_dim64 = w_view.shape[1];
                if (row_dim64 > std::numeric_limits<int>::max() / NUM_HEADS) {
                    if (error_message) {
                        *error_message = "Qwen4ExpPle: BF16 n-gram shard width overflows: " + shard_w;
                    }
                    cleanup();
                    return false;
                }
                const int row_dim = static_cast<int>(row_dim64);
                if ((row_dim % 32) != 0) {
                    if (error_message) {
                        *error_message = "Qwen4ExpPle: BF16 n-gram head_dim must be a multiple of 32: " +
                                         std::to_string(row_dim);
                    }
                    cleanup();
                    return false;
                }
                if (!have_bf16_head_dim) {
                    derived_head_dim = row_dim;
                    have_bf16_head_dim = true;
                } else if (row_dim != derived_head_dim) {
                    if (error_message) {
                        *error_message = "Qwen4ExpPle: inconsistent BF16 n-gram shard width: " + shard_w;
                    }
                    cleanup();
                    return false;
                }
                if ((w_view.numel() % row_dim) != 0) {
                    if (error_message) {
                        *error_message = "Qwen4ExpPle: BF16 n-gram shard size is not row-aligned: " + shard_w;
                    }
                    cleanup();
                    return false;
                }
                scan.is_bf16 = true;
                saw_bf16 = true;
            } else {
                saw_nf4 = true;
            }
            shard_scans.push_back(std::move(scan));
        }
        if (saw_bf16 && saw_nf4) {
            if (error_message) {
                *error_message = "Qwen4ExpPle: mixed BF16/NF4 n-gram shards are not supported";
            }
            cleanup();
            return false;
        }
        if (saw_bf16) {
            // The BF16 dense checkpoint can carry a head width different from
            // the config default (e.g. 128 instead of 160). Adopt it before
            // sizing projections, norms, staging buffers and prefetch metadata.
            head_dim_ = derived_head_dim;
            embed_dim_ = NUM_HEADS * head_dim_;
            hc_hidden_size_ = HC_COUNT * embed_dim_;
            row_packed_bytes_ = head_dim_ / 2;
            row_scales_count_ = head_dim_ / 32;
        }
        shards_.reserve(shard_scans.size());
        for (size_t s = 0; s < shard_scans.size(); ++s) {
            const auto& scan = shard_scans[s];
            const auto& w_view = scan.view;
            const std::string shard_w =
                prefix + "ple_embedding.ngram_embedding.shard_" + std::to_string(s) + ".weight";
            PleShardRef ref;
            if (scan.is_bf16) {
                ref.bf16_weight = reinterpret_cast<const bf16*>(w_view.ptr);
                ref.is_bf16 = true;
                ref.rows = w_view.numel() / head_dim_;
            } else {
                auto a_view = weights.host_view(shard_w + ".absmax");
                auto q_view = weights.host_view(shard_w + ".quant_map");
                ref.packed_weight = w_view.ptr;
                ref.absmax = reinterpret_cast<const float*>(a_view.ptr);
                ref.quant_map = reinterpret_cast<const float*>(q_view.ptr);
                ref.rows = w_view.shape.size() > 0 ? (w_view.shape[0] / row_packed_bytes_) : 0;
            }
            shards_.push_back(ref);
        }
        if (!shards_.empty()) {
            rows_per_shard_ = shards_[0].rows;
        }
    }
    if (!defer_host_ram_offload) {
        maybe_offload_shards_to_host_ram();
    }

    // 5. Linear projections key_proj & value_proj
    static const bool s_q4e_async_dequant = aila::env::read_flag("AILA_Q4E_ASYNC_DEQUANT", true);
    static const bool s_q4e_prefill_xmx =
        aila::env::read_flag("AILA_Q4E_PREFILL_XMX", true);
    static const bool s_direct_prefill_io =
        aila::env::read_flag("AILA_Q4E_DIRECT_PREFILL_IO", true);
    std::string key_name = prefix + "key_proj.weight";
    std::string val_name = prefix + "value_proj.weight";
    auto init_ple_proj = [&](const std::string& w_name, Projection& proj) -> bool {
        if (is_mlx_) {
            MlxAffineWeightRef ref;
            int proj_bits_hint = 0;
            int proj_gs_hint = 0;
            resolve_quant_hints(w_name, &proj_bits_hint, &proj_gs_hint);
            if (!LoadMlxAffineWeightRef(ctx, weights, w_name, ref,
                                        proj_bits_hint, proj_gs_hint, error_message)) {
                return false;
            }
            return proj.InitMlxAffine(ctx, ref, error_message);
        }
        const bool has_bf16_raw = weights.has_host(w_name) &&
            !weights.has_host(w_name + ".absmax") &&
            !weights.has_host(w_name + ".scales") &&
            !weights.has_host(w_name + ".quant_map") &&
            !weights.has_host(w_name + ".nested_absmax");
        if (has_bf16_raw) {
            HostTensorView v = weights.host_view(w_name);
            if (!v.valid() || v.dtype != DT_BF16 || v.shape.size() != 2 ||
                v.shape[0] <= 0 || v.shape[1] <= 0) {
                if (error_message) *error_message = "Qwen4ExpPle: invalid BF16 projection " + w_name;
                return false;
            }
            Tensor& tw = weights.upload(w_name, ctx);
            return proj.InitBf16(ctx, tw, static_cast<int>(v.shape[1]),
                                 static_cast<int>(v.shape[0]),
                                 /*preprocessed=*/false, /*prepare_gemv=*/false);
        }
        Bnb4BitWeightRef ref;
        if (!upload_and_load_bnb(ctx, weights, w_name, ref, error_message, embed_dim_)) {
            return false;
        }
        if (!proj.InitNf4(ctx, ref, error_message)) {
            return false;
        }
        if (s_q4e_async_dequant) proj.SetAllowAsyncDequant(true);
        proj.SetDirectPrefillIo(s_direct_prefill_io);
        if (s_q4e_prefill_xmx) proj.SetAllowDenseXmx(true);
        return true;
    };
    if (weights.has_host(key_name) || weights.has(key_name)) {
        if (!init_ple_proj(key_name, key_proj_)) return false;
    }
    if (weights.has_host(val_name) || weights.has(val_name)) {
        if (!init_ple_proj(val_name, value_proj_)) return false;
    }

    // 6. Layer norms
    load_norm_as_f32(ctx, weights, prefix + "norm_key.weight", norm_key_w_, hc_hidden_size_);
    load_norm_as_f32(ctx, weights, prefix + "norm_query.weight", norm_query_w_, hc_hidden_size_);
    load_norm_as_f32(ctx, weights, prefix + "norm_conv.weight", norm_conv_w_, hc_hidden_size_);

    // 7. Conv1d weight [hc_hidden_size, 1, 4] bf16
    std::string conv_name = prefix + "conv1d.weight";
    if (weights.has_host(conv_name)) {
        weights.upload(conv_name, ctx);
    }
    if (weights.has(conv_name)) {
        conv1d_w_ptr_ = static_cast<const bf16*>(weights.get(conv_name).data());
    } else {
        owned_conv1d_w_ = Tensor::allocate(ctx, {hc_hidden_size_, CONV_KERNEL_SIZE}, aila::DType::bf16);
        ctx.queue().memset(owned_conv1d_w_.data(), 0, owned_conv1d_w_.size_bytes()).wait_and_throw();
        conv1d_w_ptr_ = static_cast<const bf16*>(owned_conv1d_w_.data());
    }

    // 8. Staging host buffers (double-buffered) and device tensors for DDR3 -> PCIe DMA
    staging_embed_bytes_ = static_cast<size_t>(max_tokens_) * embed_dim_ * sizeof(bf16);
    try {
        for (int s = 0; s < kNumStagingSlots; ++s) {
            pinned_staging_embed_slots_[s] = ctx.alloc_host(staging_embed_bytes_);
            dev_embed_slots_[s] = Tensor::allocate(ctx, {max_tokens_, embed_dim_}, aila::DType::bf16);
            slot_ngram_ids_[s].resize(static_cast<size_t>(max_tokens_) * NUM_HEADS);
            slot_input_ids_[s].resize(static_cast<size_t>(max_tokens_));
            slot_history_[s].resize(static_cast<size_t>(max_tokens_) + Qwen4ExpPleState::NGRAM_CONTEXT_LEN);
            slot_h2d_events_[s] = sycl::event{};
        }
        pinned_staging_embed_ = pinned_staging_embed_slots_[0];
        dev_embed_ = Tensor::view(ctx, dev_embed_slots_[0].data(), {max_tokens_, embed_dim_});
    } catch (const std::exception& e) {
        if (error_message) *error_message = std::string("Qwen4ExpPle pinned staging alloc failed: ") + e.what();
        cleanup();
        return false;
    }

    // PLE intermediates hold one forward's rows, not the retained context.
    // Reserve decode up front and grow only when a larger prefill arrives.
    ensure_compute_capacity(ctx, std::min(max_tokens_, 64));

    try {
        copy_q_ = std::make_unique<sycl::queue>(
            ctx.queue().get_context(), ctx.queue().get_device(),
            sycl::property_list{sycl::property::queue::in_order()});
    } catch (...) {
        copy_q_.reset();
    }

    stop_worker_ = false;
    task_queue_.clear();
    current_task_id_ = 0;
    completed_task_id_ = 0;
    next_staging_slot_ = 0;
    slot_task_ids_.fill(0);
    static const bool s_ple_async = aila::env::read_flag("AILA_Q4E_PLE_ASYNC", true);
    if (s_ple_async) {
        worker_thread_ = std::thread([this] { worker_loop(); });
    }

    initialized_ = true;
    return true;
}

bool Qwen4ExpPle::maybe_offload_shards_to_host_ram() {
    if (resident_host_shards_) return true;
    if (shards_.empty()) return false;
    // BF16 n-gram tables stay file-backed (SSD mmap) by design: the ~3x larger
    // dense table must not be copied into RAM. Host-RAM offload / SHM sharing is
    // an NF4-only optimization; --ple-host-ram is silently ignored for BF16.
    if (std::any_of(shards_.begin(), shards_.end(),
                    [](const PleShardRef& shard) { return shard.is_bf16; })) {
        return false;
    }
    if (!aila::env::read_flag("AILA_Q4E_PLE_HOST_RAM", false)) return false;

    auto align64 = [](size_t n) -> size_t { return (n + 63u) & ~size_t(63u); };
    struct ShardLayout {
        size_t packed_off = 0, packed_bytes = 0;
        size_t absmax_off = 0, absmax_bytes = 0;
        size_t qmap_off = 0, qmap_bytes = 0;
    };
    std::vector<ShardLayout> layouts(shards_.size());
    size_t total_bytes = 0;
    for (size_t s = 0; s < shards_.size(); ++s) {
        const auto& sh = shards_[s];
        auto& lay = layouts[s];
        lay.packed_bytes = static_cast<size_t>(std::max<int64_t>(0, sh.rows)) *
                           static_cast<size_t>(row_packed_bytes_);
        lay.absmax_bytes = sh.absmax
            ? (static_cast<size_t>(std::max<int64_t>(0, sh.rows)) *
               static_cast<size_t>(row_scales_count_) * sizeof(float))
            : 0u;
        lay.qmap_bytes = sh.quant_map ? (16u * sizeof(float)) : 0u;
        lay.packed_off = total_bytes;
        total_bytes = align64(total_bytes + lay.packed_bytes);
        lay.absmax_off = total_bytes;
        total_bytes = align64(total_bytes + lay.absmax_bytes);
        lay.qmap_off = total_bytes;
        total_bytes = align64(total_bytes + lay.qmap_bytes);
    }
    if (total_bytes == 0) return false;

    auto point_shards_to = [&](uint8_t* base) {
        for (size_t s = 0; s < shards_.size(); ++s) {
            const auto& lay = layouts[s];
            if (lay.packed_bytes) shards_[s].packed_weight = base + lay.packed_off;
            if (lay.absmax_bytes) shards_[s].absmax = reinterpret_cast<const float*>(base + lay.absmax_off);
            if (lay.qmap_bytes) shards_[s].quant_map = reinterpret_cast<const float*>(base + lay.qmap_off);
        }
    };
    auto copy_shards = [&](uint8_t* base) {
        const auto t0 = std::chrono::steady_clock::now();
        std::atomic<size_t> next_shard{0};
        const int copy_threads = std::clamp(ops::cpu::PhysicalCoreCount() / 4, 1, 4);
        auto copy_worker = [&]() {
            while (true) {
                const size_t s = next_shard.fetch_add(1, std::memory_order_relaxed);
                if (s >= shards_.size()) break;
                const auto& src = shards_[s];
                const auto& lay = layouts[s];
                if (lay.packed_bytes && src.packed_weight) {
                    std::memcpy(base + lay.packed_off, src.packed_weight, lay.packed_bytes);
                }
                if (lay.absmax_bytes && src.absmax) {
                    std::memcpy(base + lay.absmax_off, src.absmax, lay.absmax_bytes);
                }
                if (lay.qmap_bytes && src.quant_map) {
                    std::memcpy(base + lay.qmap_off, src.quant_map, lay.qmap_bytes);
                }
            }
        };
        std::vector<std::thread> threads;
        threads.reserve(static_cast<size_t>(std::max(0, copy_threads - 1)));
        for (int t = 1; t < copy_threads; ++t) threads.emplace_back(copy_worker);
        copy_worker();
        for (auto& th : threads) th.join();
        return std::chrono::steady_clock::now() - t0;
    };

#ifdef _WIN32
    constexpr size_t kMinHeadroomBytes = size_t(4) << 30; // Keep >= 4 GiB physical RAM free
    if (aila::env::read_flag("AILA_Q4E_PLE_SHM", true)) {
        struct alignas(64) PleShmHeader {
            uint64_t magic;
            uint32_t version;
            LONG ready;
            uint64_t payload_bytes;
            uint64_t shard_count;
            int64_t rows_per_shard;
            int64_t row_packed_bytes;
            int64_t row_scales_count;
        };
        static_assert(sizeof(PleShmHeader) == 64, "PleShmHeader must be 64 bytes");
        constexpr uint64_t kPleShmMagic = 0x41494C5045314C41ULL;
        constexpr uint32_t kPleShmVersion = 1;

        // FNV-1a 64-bit fingerprint: layout + model byte samples + optional user key.
        uint64_t fp = 14695981039346656037ULL;
        auto fnv = [&](const void* data, size_t len) {
            const auto* bytes = static_cast<const uint8_t*>(data);
            for (size_t i = 0; i < len; ++i) {
                fp ^= bytes[i];
                fp *= 1099511628211ULL;
            }
        };
        auto fnv_u64 = [&](uint64_t v) { fnv(&v, sizeof(v)); };
        const std::string user_key = aila::env::read_string("AILA_Q4E_PLE_SHM_KEY");
        if (!user_key.empty()) fnv(user_key.data(), user_key.size());
        fnv_u64(static_cast<uint64_t>(total_bytes));
        fnv_u64(static_cast<uint64_t>(shards_.size()));
        fnv_u64(static_cast<uint64_t>(rows_per_shard_));
        fnv_u64(static_cast<uint64_t>(row_packed_bytes_));
        fnv_u64(static_cast<uint64_t>(row_scales_count_));
        auto sample = [&](const void* ptr, size_t len) {
            if (!ptr || len == 0) return;
            const auto* bytes = static_cast<const uint8_t*>(ptr);
            const size_t head = std::min<size_t>(64, len);
            fnv(bytes, head);
            if (len > head) {
                const size_t tail = std::min<size_t>(64, len - head);
                fnv(bytes + len - tail, tail);
            }
        };
        const size_t sample_shards[3] = {0, shards_.size() / 2, shards_.size() - 1};
        for (size_t si = 0; si < 3; ++si) {
            const size_t s = sample_shards[si];
            if (si > 0 && s == sample_shards[si - 1]) continue;
            const auto& sh = shards_[s];
            const auto& lay = layouts[s];
            fnv_u64(static_cast<uint64_t>(s));
            sample(sh.packed_weight, lay.packed_bytes);
            sample(sh.absmax, lay.absmax_bytes);
            sample(sh.quant_map, lay.qmap_bytes);
        }

        wchar_t key_hex[17];
        static const wchar_t* kHex = L"0123456789abcdef";
        for (int i = 0; i < 16; ++i) {
            key_hex[15 - i] = kHex[(fp >> (i * 4)) & 0xFULL];
        }
        key_hex[16] = L'\0';
        const std::wstring arena_name = std::wstring(L"Local\\AilaPleArena_") + key_hex;
        const std::wstring mutex_name = std::wstring(L"Local\\AilaPleInit_") + key_hex;
        const size_t map_bytes = sizeof(PleShmHeader) + total_bytes;

        struct MutexGuard {
            HANDLE handle = nullptr;
            bool owned = false;
            ~MutexGuard() {
                if (owned) ReleaseMutex(handle);
                if (handle) CloseHandle(handle);
            }
        };
        MutexGuard mtx;
        mtx.handle = CreateMutexW(nullptr, FALSE, mutex_name.c_str());
        if (!mtx.handle) {
            AILA_LOG_WARN("[Qwen4ExpPle] CreateMutexW failed (err=%lu); falling back to private host RAM", GetLastError());
        } else {
            const DWORD wait = WaitForSingleObject(mtx.handle, 120000);
            if (wait == WAIT_OBJECT_0 || wait == WAIT_ABANDONED) {
                mtx.owned = true;
            } else {
                AILA_LOG_WARN("[Qwen4ExpPle] Timed out waiting for PLE shared arena init mutex (wait=%lu); falling back to private host RAM", wait);
            }
        }

        if (mtx.owned) {
            auto header_matches = [&](const PleShmHeader* hdr) -> bool {
                return hdr->magic == kPleShmMagic &&
                       hdr->version == kPleShmVersion &&
                       hdr->payload_bytes == static_cast<uint64_t>(total_bytes) &&
                       hdr->shard_count == static_cast<uint64_t>(shards_.size()) &&
                       hdr->rows_per_shard == rows_per_shard_ &&
                       hdr->row_packed_bytes == row_packed_bytes_ &&
                       hdr->row_scales_count == row_scales_count_;
            };
            auto read_ready = [](const PleShmHeader* hdr) -> LONG {
                MemoryBarrier();
                const LONG ready = *reinterpret_cast<const volatile LONG*>(&hdr->ready);
                MemoryBarrier();
                return ready;
            };
            auto attach_view = [&](void* view, HANDLE hMap) -> bool {
                point_shards_to(static_cast<uint8_t*>(view) + sizeof(PleShmHeader));
                host_shard_arena_ = view;
                host_shard_arena_bytes_ = map_bytes;
                host_shard_shm_handle_ = hMap;
                host_shard_is_shm_ = true;
                resident_host_shards_ = true;
                return true;
            };

            bool skip_shm = false;
            bool need_recover = false;
            HANDLE hMapRw = nullptr;

            HANDLE existing_ro = OpenFileMappingW(FILE_MAP_READ, FALSE, arena_name.c_str());
            if (existing_ro) {
                void* ro_view = MapViewOfFile(existing_ro, FILE_MAP_READ, 0, 0, map_bytes);
                if (ro_view) {
                    const auto* hdr = static_cast<const PleShmHeader*>(ro_view);
                    const LONG ready = read_ready(hdr);
                    const bool matches = header_matches(hdr);
                    if (matches && ready == 1) {
                        attach_view(ro_view, existing_ro);
                        ro_view = nullptr;
                        existing_ro = nullptr;
                        AILA_LOG_INFO("[Qwen4ExpPle] Attached shared host RAM N-gram arena (%.2f GiB, 0 B duplicated, key=%016llx)",
                                      double(total_bytes) / double(1ULL << 30), static_cast<unsigned long long>(fp));
                        return true;
                    }
                    if (!matches) {
                        AILA_LOG_WARN("[Qwen4ExpPle] Existing PLE shared arena header mismatch (key=%016llx); falling back to private host RAM",
                                      static_cast<unsigned long long>(fp));
                        skip_shm = true;
                    } else {
                        AILA_LOG_WARN("[Qwen4ExpPle] Existing PLE shared arena incomplete (ready=%ld, key=%016llx); reinitializing",
                                      static_cast<long>(ready), static_cast<unsigned long long>(fp));
                        need_recover = true;
                    }
                    UnmapViewOfFile(ro_view);
                } else {
                    AILA_LOG_WARN("[Qwen4ExpPle] MapViewOfFile(FILE_MAP_READ) failed (err=%lu); falling back to private host RAM", GetLastError());
                    skip_shm = true;
                }
                CloseHandle(existing_ro);
                existing_ro = nullptr;
            }

            if (!skip_shm) {
                if (need_recover) {
                    hMapRw = OpenFileMappingW(FILE_MAP_ALL_ACCESS, FALSE, arena_name.c_str());
                    if (!hMapRw) {
                        AILA_LOG_WARN("[Qwen4ExpPle] OpenFileMappingW(FILE_MAP_ALL_ACCESS) failed (err=%lu); falling back to private host RAM", GetLastError());
                        skip_shm = true;
                    }
                } else {
                    MEMORYSTATUSEX mem{};
                    mem.dwLength = sizeof(mem);
                    if (GlobalMemoryStatusEx(&mem) && mem.ullAvailPhys < map_bytes + kMinHeadroomBytes) {
                        AILA_LOG_WARN(
                            "[Qwen4ExpPle] AILA_Q4E_PLE_HOST_RAM=1 needs %.2f GiB (+4.0 GiB headroom), "
                            "only %.2f GiB physical RAM available; keeping file-backed mmap",
                            double(map_bytes) / double(1ULL << 30),
                            double(mem.ullAvailPhys) / double(1ULL << 30));
                        return false;
                    }
                    const uint64_t map_bytes64 = static_cast<uint64_t>(map_bytes);
                    SetLastError(0);
                    hMapRw = CreateFileMappingW(
                        INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE,
                        static_cast<DWORD>(map_bytes64 >> 32),
                        static_cast<DWORD>(map_bytes64 & 0xFFFFFFFFULL),
                        arena_name.c_str());
                    if (!hMapRw) {
                        AILA_LOG_WARN("[Qwen4ExpPle] CreateFileMappingW failed (err=%lu); falling back to private host RAM", GetLastError());
                        skip_shm = true;
                    } else if (GetLastError() == ERROR_ALREADY_EXISTS) {
                        CloseHandle(hMapRw);
                        hMapRw = nullptr;
                        HANDLE hRo = OpenFileMappingW(FILE_MAP_READ, FALSE, arena_name.c_str());
                        bool attached = false;
                        bool match = false;
                        if (hRo) {
                            void* v = MapViewOfFile(hRo, FILE_MAP_READ, 0, 0, map_bytes);
                            if (v) {
                                const auto* hdr = static_cast<const PleShmHeader*>(v);
                                const LONG ready = read_ready(hdr);
                                match = header_matches(hdr);
                                if (match && ready == 1) {
                                    attach_view(v, hRo);
                                    hRo = nullptr;
                                    v = nullptr;
                                    attached = true;
                                } else {
                                    UnmapViewOfFile(v);
                                }
                            }
                            if (!attached && hRo) CloseHandle(hRo);
                        }
                        if (attached) {
                            AILA_LOG_INFO("[Qwen4ExpPle] Attached shared host RAM N-gram arena (%.2f GiB, 0 B duplicated, key=%016llx)",
                                          double(total_bytes) / double(1ULL << 30), static_cast<unsigned long long>(fp));
                            return true;
                        }
                        if (!match) {
                            AILA_LOG_WARN("[Qwen4ExpPle] Existing PLE shared arena header mismatch on create race (key=%016llx); falling back to private host RAM",
                                          static_cast<unsigned long long>(fp));
                            skip_shm = true;
                        } else {
                            hMapRw = OpenFileMappingW(FILE_MAP_ALL_ACCESS, FALSE, arena_name.c_str());
                            if (!hMapRw) {
                                AILA_LOG_WARN("[Qwen4ExpPle] OpenFileMappingW(FILE_MAP_ALL_ACCESS) failed after race (err=%lu); falling back to private host RAM", GetLastError());
                                skip_shm = true;
                            }
                        }
                    }
                }
            }

            if (!skip_shm && hMapRw) {
                void* rw_view = MapViewOfFile(hMapRw, FILE_MAP_ALL_ACCESS, 0, 0, map_bytes);
                if (!rw_view) {
                    AILA_LOG_WARN("[Qwen4ExpPle] MapViewOfFile(FILE_MAP_ALL_ACCESS) failed (err=%lu); falling back to private host RAM", GetLastError());
                    CloseHandle(hMapRw);
                    hMapRw = nullptr;
                } else {
                    auto* hdr = static_cast<PleShmHeader*>(rw_view);
                    std::memset(hdr, 0, sizeof(PleShmHeader));
                    hdr->magic = kPleShmMagic;
                    hdr->version = kPleShmVersion;
                    hdr->payload_bytes = static_cast<uint64_t>(total_bytes);
                    hdr->shard_count = static_cast<uint64_t>(shards_.size());
                    hdr->rows_per_shard = rows_per_shard_;
                    hdr->row_packed_bytes = row_packed_bytes_;
                    hdr->row_scales_count = row_scales_count_;
                    MemoryBarrier();
                    InterlockedExchange(&hdr->ready, 0L);

                    auto* payload = static_cast<uint8_t*>(rw_view) + sizeof(PleShmHeader);
                    const auto elapsed = copy_shards(payload);
                    MemoryBarrier();
                    InterlockedExchange(&hdr->ready, 1L);

                    UnmapViewOfFile(rw_view);
                    rw_view = nullptr;
                    void* ro_view = MapViewOfFile(hMapRw, FILE_MAP_READ, 0, 0, map_bytes);
                    if (!ro_view) {
                        AILA_LOG_WARN("[Qwen4ExpPle] Remap shared PLE arena read-only failed (err=%lu); falling back to private host RAM", GetLastError());
                        CloseHandle(hMapRw);
                        hMapRw = nullptr;
                    } else {
                        attach_view(ro_view, hMapRw);
                        hMapRw = nullptr;
                        const double sec = std::chrono::duration<double>(elapsed).count();
                        AILA_LOG_INFO("[Qwen4ExpPle] Created shared host RAM N-gram arena (%zu shards, %.2f GiB in %.2f s, key=%016llx)",
                                      shards_.size(), double(total_bytes) / double(1ULL << 30), sec,
                                      static_cast<unsigned long long>(fp));
                        return true;
                    }
                }
            }
        }
    }

    MEMORYSTATUSEX mem{};
    mem.dwLength = sizeof(mem);
    if (GlobalMemoryStatusEx(&mem)) {
        if (mem.ullAvailPhys < total_bytes + kMinHeadroomBytes) {
            AILA_LOG_WARN(
                "[Qwen4ExpPle] AILA_Q4E_PLE_HOST_RAM=1 needs %.2f GiB (+4.0 GiB headroom), "
                "only %.2f GiB physical RAM available; keeping file-backed mmap",
                double(total_bytes) / double(1ULL << 30),
                double(mem.ullAvailPhys) / double(1ULL << 30));
            return false;
        }
    }
    void* arena = VirtualAlloc(nullptr, total_bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
#else
    // Non-Windows keeps the existing private malloc arena (no shm_open path here).
    void* arena = std::malloc(total_bytes);
#endif
    if (!arena) {
        AILA_LOG_WARN("[Qwen4ExpPle] Failed to allocate %.2f GiB host RAM for N-gram table; keeping mmap",
                      double(total_bytes) / double(1ULL << 30));
        return false;
    }

    const auto elapsed = copy_shards(static_cast<uint8_t*>(arena));
    point_shards_to(static_cast<uint8_t*>(arena));
    host_shard_arena_ = arena;
    host_shard_arena_bytes_ = total_bytes;
    host_shard_shm_handle_ = nullptr;
    host_shard_is_shm_ = false;
    resident_host_shards_ = true;
    const double sec = std::chrono::duration<double>(elapsed).count();
    AILA_LOG_INFO("[Qwen4ExpPle] Offloaded %zu N-gram shards into host RAM (%.2f GiB in %.2f s)",
                  shards_.size(), double(total_bytes) / double(1ULL << 30), sec);
    return true;
}

void Qwen4ExpPle::set_shards(const std::vector<PleShardRef>& shards, int64_t rows_per_shard) {
    release_host_shard_arena();
    shards_ = shards;
    rows_per_shard_ = rows_per_shard;
}

void Qwen4ExpPle::set_multipliers_and_vocab(
    const std::array<int64_t, 3>& multipliers,
    const std::array<int64_t, 16>& vocab_sizes,
    const std::array<int64_t, 16>& offsets) {
    layer_multipliers_ = multipliers;
    ngram_heads_vocab_sizes_ = vocab_sizes;
    ngram_heads_offsets_ = offsets;
}

void Qwen4ExpPle::compute_ngram_ids(
    const int* token_history,
    int total_tokens,
    int num_tokens,
    const int64_t* layer_multipliers,
    const int64_t* vocab_sizes,
    const int64_t* offsets,
    int64_t* out_ids,
    int eos_token_id) {

    if (total_tokens <= 0 || num_tokens <= 0) return;

    int last_eos = -1;
    const int start_t = total_tokens - num_tokens;

    for (int i = 0; i < total_tokens; ++i) {
        const int prev_eos = last_eos;
        if (token_history[i] == eos_token_id) {
            last_eos = i;
        }
        if (i < start_t) continue;

        const int t = i - start_t;
        const int segment_start = prev_eos + 1;
        const int pos_in_segment = i - segment_start;

        const int64_t s0 = token_history[i];
        const int64_t s1 = (pos_in_segment >= 1 && i >= 1) ? token_history[i - 1] : eos_token_id;
        const int64_t s2 = (pos_in_segment >= 2 && i >= 2) ? token_history[i - 2] : eos_token_id;

        const uint64_t m0_u = static_cast<uint64_t>(s0) * static_cast<uint64_t>(layer_multipliers[0]);
        const uint64_t m1_u = static_cast<uint64_t>(s1) * static_cast<uint64_t>(layer_multipliers[1]);
        const uint64_t m2_u = static_cast<uint64_t>(s2) * static_cast<uint64_t>(layer_multipliers[2]);

        const int64_t m0 = static_cast<int64_t>(m0_u);
        const int64_t m1 = static_cast<int64_t>(m1_u);
        const int64_t m2 = static_cast<int64_t>(m2_u);

        const int64_t mixed2 = m0 ^ m1;
        const int64_t mixed3 = m0 ^ m1 ^ m2;

        int64_t* row = out_ids + t * NUM_HEADS;

        for (int h = 0; h < HEADS_PER_NGRAM; ++h) {
            int64_t rem = mixed2 % vocab_sizes[h];
            if (rem < 0) rem += vocab_sizes[h];
            row[h] = rem + offsets[h];
        }
        for (int h = HEADS_PER_NGRAM; h < NUM_HEADS; ++h) {
            int64_t rem = mixed3 % vocab_sizes[h];
            if (rem < 0) rem += vocab_sizes[h];
            row[h] = rem + offsets[h];
        }
    }
}

void Qwen4ExpPle::compute_ngram_ids_pure(
    const Qwen4ExpPleState& state,
    const int* input_ids,
    int num_tokens,
    int64_t* out_ids,
    std::array<int, 2>& candidate_prev_tokens) const {
    if (num_tokens <= 0) return;

    if (num_tokens >= 2) {
        candidate_prev_tokens[0] = input_ids[num_tokens - 2];
        candidate_prev_tokens[1] = input_ids[num_tokens - 1];
    } else if (num_tokens == 1) {
        candidate_prev_tokens[0] = state.prev_tokens[1];
        candidate_prev_tokens[1] = input_ids[0];
    } else {
        candidate_prev_tokens = state.prev_tokens;
    }

    constexpr int kSmallStack = 16;
    if (num_tokens + 2 <= kSmallStack) {
        std::array<int, kSmallStack> stack_history;
        stack_history[0] = state.prev_tokens[0];
        stack_history[1] = state.prev_tokens[1];
        for (int i = 0; i < num_tokens; ++i) {
            stack_history[2 + i] = input_ids[i];
        }
        compute_ngram_ids(stack_history.data(), num_tokens + 2, num_tokens,
                          layer_multipliers_.data(), ngram_heads_vocab_sizes_.data(),
                          ngram_heads_offsets_.data(), out_ids, EOS_TOKEN_ID);
    } else {
        std::vector<int> history(num_tokens + 2);
        history[0] = state.prev_tokens[0];
        history[1] = state.prev_tokens[1];
        for (int i = 0; i < num_tokens; ++i) {
            history[2 + i] = input_ids[i];
        }
        compute_ngram_ids(history.data(), static_cast<int>(history.size()), num_tokens,
                          layer_multipliers_.data(), ngram_heads_vocab_sizes_.data(),
                          ngram_heads_offsets_.data(), out_ids, EOS_TOKEN_ID);
    }
}

void Qwen4ExpPle::compute_ngram_ids(
    Qwen4ExpPleState& state,
    const int* input_ids,
    int num_tokens,
    int64_t* out_ids) const {
    std::array<int, 2> candidate_next;
    compute_ngram_ids_pure(state, input_ids, num_tokens, out_ids, candidate_next);
    state.prev_tokens = candidate_next;
}

void Qwen4ExpPle::dequant_to_staging(const int64_t* ids, int num_tokens, int slot) {
    if (num_tokens <= 0 || slot < 0 || slot >= kNumStagingSlots) return;

    bf16* staging = static_cast<bf16*>(pinned_staging_embed_slots_[slot]);

    if (is_mlx_) {
        if (mlx_shard_mode_) {
            for (int t = 0; t < num_tokens; ++t) {
                bf16* tok_embed = staging + static_cast<size_t>(t) * embed_dim_;
                const int64_t* head_ids = ids + static_cast<size_t>(t) * NUM_HEADS;
                for (int h = 0; h < NUM_HEADS; ++h) {
                    bf16* h_out = tok_embed + static_cast<size_t>(h) * head_dim_;
                    const int64_t id = head_ids[h];
                    if (id < 0 || rows_per_shard_ <= 0 || mlx_shards_.empty()) {
                        std::fill(h_out, h_out + head_dim_, bf16(0.0f));
                        continue;
                    }
                    int64_t shard_idx = id / rows_per_shard_;
                    const int64_t row_in_shard = id % rows_per_shard_;
                    if (shard_idx >= static_cast<int64_t>(mlx_shards_.size())) {
                        shard_idx = static_cast<int64_t>(mlx_shards_.size()) - 1;
                    }
                    const auto& shard = mlx_shards_[static_cast<size_t>(shard_idx)];
                    if (!shard.valid() || row_in_shard < 0 || row_in_shard >= shard.rows) {
                        std::fill(h_out, h_out + head_dim_, bf16(0.0f));
                        continue;
                    }
                    const int words_per_row = head_dim_ * shard.bits / 32;
                    const int groups_per_row = head_dim_ / shard.group_size;
                    const uint8_t* w_row = reinterpret_cast<const uint8_t*>(
                        shard.packed_weight + static_cast<size_t>(row_in_shard) * words_per_row);
                    const bf16* s_row = shard.scales + static_cast<size_t>(row_in_shard) * groups_per_row;
                    const bf16* b_row = shard.biases + static_cast<size_t>(row_in_shard) * groups_per_row;
                    aila::mlx_host::dequant_row<bf16, bf16>(
                        w_row, s_row, b_row, head_dim_, shard.bits, shard.group_size, h_out);
                }
            }
            return;
        }
        for (int t = 0; t < num_tokens; ++t) {
            bf16* tok_embed = staging + static_cast<size_t>(t) * embed_dim_;
            const int64_t* head_ids = ids + static_cast<size_t>(t) * NUM_HEADS;
            for (int h = 0; h < NUM_HEADS; ++h) {
                bf16* h_out = tok_embed + static_cast<size_t>(h) * head_dim_;
                const auto& tbl = mlx_tables_[static_cast<size_t>(h)];
                const int64_t row = head_ids[h];
                if (!tbl.packed_weight || row < 0 || row >= tbl.rows) {
                    std::fill(h_out, h_out + head_dim_, bf16(0.0f));
                    continue;
                }
                const int words_per_row = head_dim_ * tbl.bits / 32;
                const int groups_per_row = head_dim_ / tbl.group_size;
                const uint8_t* w_row = reinterpret_cast<const uint8_t*>(
                    tbl.packed_weight + static_cast<size_t>(row) * words_per_row);
                const bf16* s_row = tbl.scales + static_cast<size_t>(row) * groups_per_row;
                const bf16* b_row = tbl.biases + static_cast<size_t>(row) * groups_per_row;
                aila::mlx_host::dequant_row<bf16, bf16>(
                    w_row, s_row, b_row, head_dim_, tbl.bits, tbl.group_size, h_out);
            }
        }
        return;
    }

    for (int t = 0; t < num_tokens; ++t) {
        bf16* tok_embed = staging + t * embed_dim_;
        const int64_t* head_ids = ids + t * NUM_HEADS;

        for (int h = 0; h < NUM_HEADS; ++h) {
            int64_t id = head_ids[h];
            bf16* h_out = tok_embed + h * head_dim_;

            if (id < 0 || shards_.empty()) {
                std::fill(h_out, h_out + head_dim_, bf16(0.0f));
                continue;
            }

            int shard_idx = 0;
            int64_t row_in_shard = 0;
            if (rows_per_shard_ > 0) {
                shard_idx = static_cast<int>(id / rows_per_shard_);
                row_in_shard = id % rows_per_shard_;
                if (shard_idx >= static_cast<int>(shards_.size())) {
                    shard_idx = static_cast<int>(shards_.size()) - 1;
                }
            }

            const auto& shard = shards_[shard_idx];
            if (shard.is_bf16) {
                // BF16 dense shard: straight row copy, no nibble unpack / dequant.
                if (!shard.bf16_weight || row_in_shard < 0 || row_in_shard >= shard.rows) {
                    std::fill(h_out, h_out + head_dim_, bf16(0.0f));
                    continue;
                }
                const bf16* src_row = shard.bf16_weight + row_in_shard * head_dim_;
                std::copy_n(src_row, head_dim_, h_out);
                continue;
            }

            if (!shard.packed_weight) {
                std::fill(h_out, h_out + head_dim_, bf16(0.0f));
                continue;
            }

            const uint8_t* packed_row = shard.packed_weight + row_in_shard * row_packed_bytes_;
            const float* absmax_row = shard.absmax + row_in_shard * row_scales_count_;
            const float* qmap = shard.quant_map ? shard.quant_map : kDefaultNf4QuantMap;

            for (int b = 0; b < row_packed_bytes_; ++b) {
                uint8_t byte = packed_row[b];
                uint8_t hi = (byte >> 4) & 0x0F;
                uint8_t lo = byte & 0x0F;

                int elem0 = 2 * b;
                int scale0 = elem0 / 32;
                h_out[elem0] = bf16(qmap[hi] * absmax_row[scale0]);

                int elem1 = 2 * b + 1;
                int scale1 = elem1 / 32;
                h_out[elem1] = bf16(qmap[lo] * absmax_row[scale1]);
            }
        }
    }
}

void Qwen4ExpPle::prefetch_gather_pages(const int64_t* ids, int num_tokens) const {
    if (resident_host_shards_ || !ids || num_tokens <= 0 || row_packed_bytes_ <= 0) return;
#if defined(_WIN32) || defined(__linux__)
    // File-backed SafeTensors pages are demand-paged; one 4096-token chunk
    // faults ~131k random pages serially. Prefetching them in batches lets the
    // OS cache manager use real NVMe queue depth (measured 12.2x on Windows).
    static const bool s_enabled = aila::env::read_flag("AILA_Q4E_PLE_PREFETCH", true);
    // Decode gathers one token at a time; the historical 64-token floor left
    // 16-32 demand faults per layer on the critical path. Default 1 eliminates
    // per-token demand-fault stalls during decode.
    static const int s_min_tokens =
        std::max(1, aila::env::read_int_raw("AILA_Q4E_PLE_PREFETCH_MIN", 1));
    if (!s_enabled || num_tokens < s_min_tokens ||
        (!is_mlx_ && (shards_.empty() || rows_per_shard_ <= 0)) ||
        (is_mlx_ && !mlx_shard_mode_ && mlx_tables_.empty()) ||
        (mlx_shard_mode_ && mlx_shards_.empty())) return;
#endif
#ifdef _WIN32
    std::vector<WIN32_MEMORY_RANGE_ENTRY> ranges;
    ranges.reserve(static_cast<size_t>(num_tokens) * NUM_HEADS * (is_mlx_ ? 3 : 2));
    if (is_mlx_ && mlx_shard_mode_) {
        for (int t = 0; t < num_tokens; ++t) {
            const int64_t* head_ids = ids + static_cast<size_t>(t) * NUM_HEADS;
            for (int h = 0; h < NUM_HEADS; ++h) {
                const int64_t id = head_ids[h];
                if (id < 0 || rows_per_shard_ <= 0) continue;
                int64_t shard_idx = id / rows_per_shard_;
                const int64_t row = id % rows_per_shard_;
                if (shard_idx >= static_cast<int64_t>(mlx_shards_.size()))
                    shard_idx = static_cast<int64_t>(mlx_shards_.size()) - 1;
                const auto& shard = mlx_shards_[static_cast<size_t>(shard_idx)];
                if (!shard.valid() || row < 0 || row >= shard.rows) continue;
                const size_t w_row_bytes = static_cast<size_t>(head_dim_) * shard.bits / 8;
                const size_t sb_row_bytes = static_cast<size_t>(head_dim_ / shard.group_size) * sizeof(bf16);
                ranges.push_back({const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(shard.packed_weight)) + static_cast<size_t>(row) * w_row_bytes, w_row_bytes});
                ranges.push_back({const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(shard.scales)) + static_cast<size_t>(row) * sb_row_bytes, sb_row_bytes});
                ranges.push_back({const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(shard.biases)) + static_cast<size_t>(row) * sb_row_bytes, sb_row_bytes});
            }
        }
    } else if (is_mlx_) {
        for (int t = 0; t < num_tokens; ++t) {
            const int64_t* head_ids = ids + static_cast<size_t>(t) * NUM_HEADS;
            for (int h = 0; h < NUM_HEADS; ++h) {
                const int64_t row = head_ids[h];
                const auto& tbl = mlx_tables_[static_cast<size_t>(h)];
                if (!tbl.packed_weight || row < 0 || row >= tbl.rows) continue;
                const size_t w_row_bytes = static_cast<size_t>(head_dim_) * tbl.bits / 8;
                const size_t sb_row_bytes = static_cast<size_t>(head_dim_ / tbl.group_size) * sizeof(bf16);
                ranges.push_back({const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(tbl.packed_weight)) + static_cast<size_t>(row) * w_row_bytes, w_row_bytes});
                ranges.push_back({const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(tbl.scales)) + static_cast<size_t>(row) * sb_row_bytes, sb_row_bytes});
                ranges.push_back({const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(tbl.biases)) + static_cast<size_t>(row) * sb_row_bytes, sb_row_bytes});
            }
        }
    } else {
        for (int t = 0; t < num_tokens; ++t) {
            const int64_t* head_ids = ids + static_cast<size_t>(t) * NUM_HEADS;
            for (int h = 0; h < NUM_HEADS; ++h) {
                if (head_ids[h] < 0) continue;
                int64_t shard_idx64 = head_ids[h] / rows_per_shard_;
                const int64_t row_in_shard = head_ids[h] % rows_per_shard_;
                if (shard_idx64 >= static_cast<int64_t>(shards_.size()))
                    shard_idx64 = static_cast<int64_t>(shards_.size()) - 1;
                const auto& shard = shards_[static_cast<size_t>(shard_idx64)];
                if (shard.rows > 0 && row_in_shard >= shard.rows) continue;
                if (shard.is_bf16) {
                    if (shard.bf16_weight)
                        ranges.push_back({const_cast<bf16*>(shard.bf16_weight) + row_in_shard * head_dim_,
                                          static_cast<SIZE_T>(head_dim_ * sizeof(bf16))});
                    continue;
                }
                if (!shard.packed_weight) continue;
                ranges.push_back({const_cast<uint8_t*>(shard.packed_weight) + row_in_shard * row_packed_bytes_,
                                  static_cast<SIZE_T>(row_packed_bytes_)});
                if (shard.absmax && row_scales_count_ > 0)
                    ranges.push_back({const_cast<float*>(shard.absmax) + row_in_shard * row_scales_count_,
                                      static_cast<SIZE_T>(row_scales_count_) * sizeof(float)});
            }
        }
    }
    const HANDLE process = GetCurrentProcess();
    constexpr size_t kBatch = 64; // PrefetchVirtualMemory accepts at most 64 entries.
    for (size_t i = 0; i < ranges.size(); i += kBatch) {
        const size_t count = std::min(kBatch, ranges.size() - i);
        PrefetchVirtualMemory(process, count, ranges.data() + i, 0);
    }
#elif defined(__linux__)
    static const size_t s_page_size = []() -> size_t {
        const long p = ::sysconf(_SC_PAGESIZE);
        return (p > 0 && (p & (p - 1)) == 0) ? static_cast<size_t>(p) : size_t{4096};
    }();
    const std::uintptr_t page_mask = static_cast<std::uintptr_t>(s_page_size - 1);

    thread_local std::vector<std::pair<std::uintptr_t, std::uintptr_t>> ranges;
    ranges.clear();
    const size_t expected = static_cast<size_t>(num_tokens) * NUM_HEADS * 2;
    if (ranges.capacity() < expected) ranges.reserve(expected);

    const auto add_range = [&](const void* ptr, size_t len) {
        if (!ptr || len == 0) return;
        const auto addr = reinterpret_cast<std::uintptr_t>(ptr);
        const auto start = addr & ~page_mask;
        const auto end = (addr + len + page_mask) & ~page_mask;
        if (end > start) ranges.emplace_back(start, end);
    };

    for (int t = 0; t < num_tokens; ++t) {
        const int64_t* head_ids = ids + static_cast<size_t>(t) * NUM_HEADS;
        for (int h = 0; h < NUM_HEADS; ++h) {
            if (head_ids[h] < 0) continue;
            if (mlx_shard_mode_) {
                if (rows_per_shard_ <= 0 || mlx_shards_.empty()) continue;
                int64_t shard_idx64 = head_ids[h] / rows_per_shard_;
                const int64_t row_in_shard = head_ids[h] % rows_per_shard_;
                if (shard_idx64 >= static_cast<int64_t>(mlx_shards_.size()))
                    shard_idx64 = static_cast<int64_t>(mlx_shards_.size()) - 1;
                const auto& shard = mlx_shards_[static_cast<size_t>(shard_idx64)];
                if (!shard.valid() || row_in_shard < 0 || row_in_shard >= shard.rows) continue;
                const size_t w_row_bytes = static_cast<size_t>(head_dim_) * shard.bits / 8;
                const size_t sb_row_bytes = static_cast<size_t>(head_dim_ / shard.group_size) * sizeof(bf16);
                add_range(reinterpret_cast<const uint8_t*>(shard.packed_weight) +
                              static_cast<size_t>(row_in_shard) * w_row_bytes, w_row_bytes);
                add_range(reinterpret_cast<const uint8_t*>(shard.scales) +
                              static_cast<size_t>(row_in_shard) * sb_row_bytes, sb_row_bytes);
                add_range(reinterpret_cast<const uint8_t*>(shard.biases) +
                              static_cast<size_t>(row_in_shard) * sb_row_bytes, sb_row_bytes);
                continue;
            }
            if (shards_.empty() || rows_per_shard_ <= 0) continue;
            int64_t shard_idx64 = head_ids[h] / rows_per_shard_;
            const int64_t row_in_shard = head_ids[h] % rows_per_shard_;
            if (shard_idx64 >= static_cast<int64_t>(shards_.size()))
                shard_idx64 = static_cast<int64_t>(shards_.size()) - 1;
            const auto& shard = shards_[static_cast<size_t>(shard_idx64)];
            if (shard.rows > 0 && row_in_shard >= shard.rows) continue;
            if (shard.is_bf16) {
                if (shard.bf16_weight)
                    add_range(shard.bf16_weight + row_in_shard * head_dim_,
                              static_cast<size_t>(head_dim_ * sizeof(bf16)));
                continue;
            }
            if (!shard.packed_weight) continue;
            add_range(shard.packed_weight + row_in_shard * row_packed_bytes_,
                      static_cast<size_t>(row_packed_bytes_));
            if (shard.absmax && row_scales_count_ > 0) {
                add_range(shard.absmax + row_in_shard * row_scales_count_,
                          static_cast<size_t>(row_scales_count_) * sizeof(float));
            }
        }
    }
    if (ranges.empty()) return;

    std::sort(ranges.begin(), ranges.end());

#if defined(SYS_pidfd_open) && defined(SYS_process_madvise)
    static const int s_self_pidfd = static_cast<int>(::syscall(SYS_pidfd_open, ::getpid(), 0u));
    static std::atomic<bool> s_use_process_madvise{s_self_pidfd >= 0};
    constexpr size_t kIovBatch = 512;
    struct iovec iovs[kIovBatch];
    size_t iov_count = 0;
    const auto flush_batch = [&]() {
        if (iov_count == 0) return;
        size_t start_idx = 0;
        if (s_use_process_madvise.load(std::memory_order_relaxed)) {
            while (start_idx < iov_count) {
                const long rc = ::syscall(SYS_process_madvise, s_self_pidfd,
                                          iovs + start_idx, iov_count - start_idx,
                                          MADV_WILLNEED, 0u);
                if (rc <= 0) {
                    s_use_process_madvise.store(false, std::memory_order_relaxed);
                    break;
                }
                size_t advised = static_cast<size_t>(rc);
                while (start_idx < iov_count && advised >= iovs[start_idx].iov_len) {
                    advised -= iovs[start_idx].iov_len;
                    ++start_idx;
                }
                if (start_idx < iov_count && advised > 0) {
                    iovs[start_idx].iov_base =
                        static_cast<uint8_t*>(iovs[start_idx].iov_base) + advised;
                    iovs[start_idx].iov_len -= advised;
                }
            }
            if (start_idx >= iov_count) {
                iov_count = 0;
                return;
            }
        }
        for (size_t k = start_idx; k < iov_count; ++k) {
            ::madvise(iovs[k].iov_base, iovs[k].iov_len, MADV_WILLNEED);
        }
        iov_count = 0;
    };
    const auto emit_range = [&](std::uintptr_t start, std::uintptr_t end) {
        iovs[iov_count].iov_base = reinterpret_cast<void*>(start);
        iovs[iov_count].iov_len = static_cast<size_t>(end - start);
        if (++iov_count == kIovBatch) flush_batch();
    };
#else
    const auto flush_batch = []() {};
    const auto emit_range = [](std::uintptr_t start, std::uintptr_t end) {
        ::madvise(reinterpret_cast<void*>(start), static_cast<size_t>(end - start), MADV_WILLNEED);
    };
#endif

    std::uintptr_t cur_start = ranges[0].first;
    std::uintptr_t cur_end = ranges[0].second;
    for (size_t i = 1; i < ranges.size(); ++i) {
        if (ranges[i].first <= cur_end) {
            if (ranges[i].second > cur_end) cur_end = ranges[i].second;
        } else {
            emit_range(cur_start, cur_end);
            cur_start = ranges[i].first;
            cur_end = ranges[i].second;
        }
    }
    emit_range(cur_start, cur_end);
    flush_batch();
#else
    (void)ids;
    (void)num_tokens;
#endif
}

void Qwen4ExpPle::execute_prepare_slot(int slot, int num_tokens, const std::array<int, 2>& prev_tokens, bool skip_h2d) {
    if (num_tokens <= 0 || !ctx_ || slot < 0 || slot >= kNumStagingSlots) return;

    auto& hist = slot_history_[slot];
    if (hist.size() < static_cast<size_t>(num_tokens + 2)) {
        hist.resize(num_tokens + 2);
    }
    hist[0] = prev_tokens[0];
    hist[1] = prev_tokens[1];
    std::memcpy(hist.data() + 2, slot_input_ids_[slot].data(), static_cast<size_t>(num_tokens) * sizeof(int));

    if (slot_ngram_ids_[slot].size() < static_cast<size_t>(num_tokens * NUM_HEADS)) {
        slot_ngram_ids_[slot].resize(static_cast<size_t>(num_tokens * NUM_HEADS));
    }

    compute_ngram_ids(hist.data(), num_tokens + 2, num_tokens,
                      layer_multipliers_.data(), ngram_heads_vocab_sizes_.data(),
                      ngram_heads_offsets_.data(), slot_ngram_ids_[slot].data(), EOS_TOKEN_ID);

    prefetch_gather_pages(slot_ngram_ids_[slot].data(), num_tokens);
    dequant_to_staging(slot_ngram_ids_[slot].data(), num_tokens, slot);

    if (skip_h2d) {
        slot_h2d_events_[slot] = sycl::event{};
        return;
    }

    const size_t bytes = static_cast<size_t>(num_tokens) * embed_dim_ * sizeof(bf16);
    sycl::event evt = copy_q_
        ? copy_q_->memcpy(dev_embed_slots_[slot].data(), pinned_staging_embed_slots_[slot], bytes)
        : ctx_->memcpy_h2d_async(dev_embed_slots_[slot].data(), pinned_staging_embed_slots_[slot], bytes);
    slot_h2d_events_[slot] = evt;
}

void Qwen4ExpPle::execute_prepare_slot_batch(
    int slot, int rows, const std::array<std::array<int, 2>, 4>& prev_tokens_per_row) {
    if (rows <= 0 || rows > 4 || !ctx_ || slot < 0 || slot >= kNumStagingSlots) return;
    if (slot_ngram_ids_[slot].size() < static_cast<size_t>(rows * NUM_HEADS)) {
        slot_ngram_ids_[slot].resize(static_cast<size_t>(rows * NUM_HEADS));
    }
    for (int r = 0; r < rows; ++r) {
        int hist3[3] = {
            prev_tokens_per_row[static_cast<size_t>(r)][0],
            prev_tokens_per_row[static_cast<size_t>(r)][1],
            slot_input_ids_[slot][static_cast<size_t>(r)]
        };
        compute_ngram_ids(hist3, 3, 1,
                          layer_multipliers_.data(), ngram_heads_vocab_sizes_.data(),
                          ngram_heads_offsets_.data(),
                          slot_ngram_ids_[slot].data() + static_cast<size_t>(r) * NUM_HEADS,
                          EOS_TOKEN_ID);
    }
    prefetch_gather_pages(slot_ngram_ids_[slot].data(), rows);
    dequant_to_staging(slot_ngram_ids_[slot].data(), rows, slot);
    slot_h2d_events_[slot] = sycl::event{};
}

void Qwen4ExpPle::worker_loop() {
    if (ops::cpu::TilePoolPinningEnabled() &&
        (ops::cpu::CpuCorePartitionInfo().partitioned || ops::cpu::PhysicalCoreCount() >= 6)) {
        ops::cpu::PinCurrentThreadToNonWorkerCores();
    }
    while (true) {
        WorkerTask task;
        {
            std::unique_lock<std::mutex> lock(worker_mutex_);
            worker_cv_.wait(lock, [this] { return stop_worker_ || !task_queue_.empty(); });
            if (stop_worker_ && task_queue_.empty()) break;
            task = task_queue_.front();
            task_queue_.pop_front();
        }

        try {
            if (task.cross_session_batch) {
                execute_prepare_slot_batch(task.slot, task.num_tokens, task.batch_prev_tokens);
            } else {
                execute_prepare_slot(task.slot, task.num_tokens, task.prev_tokens_in, task.skip_h2d);
            }
        } catch (...) {
            // Guard against unhandled exception terminating the worker thread
        }

        {
            std::lock_guard<std::mutex> lock(done_mutex_);
            completed_task_id_ = std::max(completed_task_id_, task.task_id);
            done_cv_.notify_all();
        }
    }
}

void Qwen4ExpPle::ensure_compute_capacity(Context& ctx, int rows) {
    if (rows <= 0 || rows > max_tokens_)
        throw std::invalid_argument("Qwen4ExpPle: forward exceeds PLE capacity");
    if (rows <= compute_capacity_) return;
    if (workspace_generation_ ==
        (std::numeric_limits<uint64_t>::max)()) {
        throw std::overflow_error("Qwen4ExpPle workspace generation overflow");
    }
    ++workspace_generation_;
    // These tensors are read only by the compute queue. The background
    // gather/DMA worker owns separate staging banks which never move here.
    ctx.synchronize();
    key_buf_ = Tensor::allocate(ctx, {rows, hc_hidden_size_}, aila::DType::bf16);
    value_buf_ = Tensor::allocate(ctx, {rows, embed_dim_}, aila::DType::bf16);
    key_normed_ = Tensor::allocate(ctx, {rows, hc_hidden_size_}, aila::DType::bf16);
    query_normed_ = Tensor::allocate(ctx, {rows, hc_hidden_size_}, aila::DType::bf16);
    gv_buf_ = Tensor::allocate(ctx, {rows, hc_hidden_size_}, aila::DType::bf16);
    gv_normed_ = Tensor::allocate(ctx, {rows, hc_hidden_size_}, aila::DType::bf16);
    if (!is_mlx_) {
        static const bool s_direct_prefill_io =
            aila::env::read_flag("AILA_Q4E_DIRECT_PREFILL_IO", true);
        scratch_key_.bnb4.ensure(ctx, s_direct_prefill_io ? 0 : rows, embed_dim_, hc_hidden_size_, false);
        scratch_val_.bnb4.ensure(ctx, s_direct_prefill_io ? 0 : rows, embed_dim_, embed_dim_, false);
    }
    compute_capacity_ = rows;
}

void Qwen4ExpPle::wait_task(uint64_t task_id) {
    if (task_id == 0) return;
    std::unique_lock<std::mutex> lock(done_mutex_);
    done_cv_.wait(lock, [this, task_id] {
        return completed_task_id_ >= task_id || stop_worker_;
    });
}

void Qwen4ExpPle::lookup_and_dequant(
    Context& ctx,
    const int64_t* ids,
    int num_tokens,
    bf16* out_embed_dev) {
    if (num_tokens <= 0) return;
    dequant_to_staging(ids, num_tokens, 0);
    ctx.memcpy_h2d_async(out_embed_dev, pinned_staging_embed_slots_[0], static_cast<size_t>(num_tokens) * embed_dim_ * sizeof(bf16));
}

PleTicket Qwen4ExpPle::prepare(
    Context& ctx,
    const Qwen4ExpPleState& state,
    const int* input_ids,
    int num_tokens,
    const void* session_ptr,
    uint64_t generation,
    int start_pos,
    uint64_t ticket_epoch) {
    if (num_tokens <= 0) return PleTicket{};
    if (num_tokens > max_tokens_)
        throw std::invalid_argument("Qwen4ExpPle: prepare exceeds PLE capacity");

    int slot = (next_staging_slot_++) % kNumStagingSlots;
    return prepare_slot(ctx, state, input_ids, num_tokens, session_ptr,
                        generation, start_pos, slot, ticket_epoch);
}

PleTicket Qwen4ExpPle::prepare_fixed_slot(
    Context& ctx,
    const Qwen4ExpPleState& state,
    const int* input_ids,
    int num_tokens,
    const void* session_ptr,
    uint64_t generation,
    int start_pos,
    uint64_t ticket_epoch) {
    if (num_tokens <= 0) return PleTicket{};
    if (num_tokens > max_tokens_)
        throw std::invalid_argument("Qwen4ExpPle: fixed prepare exceeds PLE capacity");
    static constexpr int kGraphStagingSlot = 0;
    return prepare_slot(ctx, state, input_ids, num_tokens, session_ptr,
                        generation, start_pos, kGraphStagingSlot, ticket_epoch, false);
}

PleTicket Qwen4ExpPle::prepare_host_fixed_slot(
    Context& ctx,
    const Qwen4ExpPleState& state,
    const int* input_ids,
    int num_tokens,
    const void* session_ptr,
    uint64_t generation,
    int start_pos,
    uint64_t ticket_epoch) {
    if (num_tokens <= 0) return PleTicket{};
    if (num_tokens > max_tokens_)
        throw std::invalid_argument("Qwen4ExpPle: host fixed prepare exceeds PLE capacity");
    static constexpr int kGraphStagingSlot = 0;
    return prepare_slot(ctx, state, input_ids, num_tokens, session_ptr,
                        generation, start_pos, kGraphStagingSlot, ticket_epoch, true);
}

PleTicket Qwen4ExpPle::prepare_host_fixed_slot_batch(
    Context& ctx,
    const std::array<std::array<int, 2>, 4>& prev_tokens_per_row,
    const int* input_ids,
    int rows) {
    (void)ctx;
    PleTicket ticket;
    if (rows <= 0 || rows > 4 || !input_ids) return ticket;
    if (rows > max_tokens_) throw std::invalid_argument("Qwen4ExpPle: batch prepare exceeds PLE capacity");
    static constexpr int slot = 0;
    uint64_t prior_slot_task = slot_task_ids_[slot];
    if (prior_slot_task > 0) wait_task(prior_slot_task);
    if (slot_h2d_events_[slot] != sycl::event{}) {
        try { slot_h2d_events_[slot].wait_and_throw(); } catch (...) {}
        slot_h2d_events_[slot] = sycl::event{};
    }
    if (slot_input_ids_[slot].size() < static_cast<size_t>(rows)) {
        slot_input_ids_[slot].resize(static_cast<size_t>(rows));
    }
    std::memcpy(slot_input_ids_[slot].data(), input_ids, static_cast<size_t>(rows) * sizeof(int));
    ticket.staging_slot = slot;
    ticket.num_tokens = rows;
    static const bool s_ple_async = aila::env::read_flag("AILA_Q4E_PLE_ASYNC", true);
    if (s_ple_async && worker_thread_.joinable()) {
        uint64_t tid = 0;
        {
            std::lock_guard<std::mutex> lock(worker_mutex_);
            tid = ++current_task_id_;
            WorkerTask task;
            task.task_id = tid;
            task.slot = slot;
            task.num_tokens = rows;
            task.skip_h2d = true;
            task.cross_session_batch = true;
            task.batch_prev_tokens = prev_tokens_per_row;
            task_queue_.push_back(task);
            worker_cv_.notify_one();
        }
        ticket.task_id = tid;
        slot_task_ids_[slot] = tid;
    } else {
        execute_prepare_slot_batch(slot, rows, prev_tokens_per_row);
        ticket.task_id = 0;
        slot_task_ids_[slot] = 0;
    }
    ticket.valid = true;
    return ticket;
}

PleTicket Qwen4ExpPle::prepare_slot(
    Context& ctx,
    const Qwen4ExpPleState& state,
    const int* input_ids,
    int num_tokens,
    const void* session_ptr,
    uint64_t generation,
    int start_pos,
    int slot,
    uint64_t ticket_epoch,
    bool skip_h2d) {
    PleTicket ticket;
    if (num_tokens <= 0) return ticket;
    if (num_tokens > max_tokens_)
        throw std::invalid_argument("Qwen4ExpPle: prepare exceeds PLE capacity");
    if (!input_ids)
        throw std::invalid_argument("Qwen4ExpPle: prepare requires input_ids");
    if (slot < 0 || slot >= kNumStagingSlots)
        throw std::invalid_argument("Qwen4ExpPle: prepare slot is out of range");

    ticket.staging_slot = slot;
    ticket.session_ptr = session_ptr;
    ticket.generation = generation;
    ticket.ticket_epoch = ticket_epoch;
    ticket.start_pos = start_pos;
    ticket.num_tokens = num_tokens;
    ticket.prev_tokens_in = state.prev_tokens;

    if (num_tokens >= 2) {
        ticket.prev_tokens_next[0] = input_ids[num_tokens - 2];
        ticket.prev_tokens_next[1] = input_ids[num_tokens - 1];
    } else if (num_tokens == 1) {
        ticket.prev_tokens_next[0] = state.prev_tokens[1];
        ticket.prev_tokens_next[1] = input_ids[0];
    } else {
        ticket.prev_tokens_next = state.prev_tokens;
    }

    // 1. If a prior task targeted this slot, wait for its CPU execution to complete
    uint64_t prior_slot_task = slot_task_ids_[slot];
    if (prior_slot_task > 0) {
        wait_task(prior_slot_task);
    }

    // 2. Retain H2D source-reader completion: ensure any previous transfer from this slot is done
    if (slot_h2d_events_[slot] != sycl::event{}) {
        try { slot_h2d_events_[slot].wait_and_throw(); } catch (...) {}
        slot_h2d_events_[slot] = sycl::event{};
    }

    if (slot_input_ids_[slot].size() < static_cast<size_t>(num_tokens)) {
        slot_input_ids_[slot].resize(static_cast<size_t>(num_tokens));
    }
    std::memcpy(slot_input_ids_[slot].data(), input_ids, static_cast<size_t>(num_tokens) * sizeof(int));

    static const bool s_ple_async = aila::env::read_flag("AILA_Q4E_PLE_ASYNC", true);
    if (s_ple_async && worker_thread_.joinable()) {
        uint64_t tid = 0;
        {
            std::lock_guard<std::mutex> lock(worker_mutex_);
            tid = ++current_task_id_;
            WorkerTask task;
            task.task_id = tid;
            task.slot = slot;
            task.num_tokens = num_tokens;
            task.prev_tokens_in = ticket.prev_tokens_in;
            task.skip_h2d = skip_h2d;
            task_queue_.push_back(task);
            worker_cv_.notify_one();
        }
        ticket.task_id = tid;
        slot_task_ids_[slot] = tid;
    } else {
        execute_prepare_slot(slot, num_tokens, ticket.prev_tokens_in, skip_h2d);
        ticket.h2d_event = slot_h2d_events_[slot];
        ticket.task_id = 0;
        slot_task_ids_[slot] = 0;
    }

    ticket.valid = true;
    return ticket;
}

void Qwen4ExpPle::wait_prepared(Context& ctx, PleTicket& ticket) {
    if (!ticket.valid) return;
    if (!ctx_ || ctx_ != &ctx)
        throw std::invalid_argument("Qwen4ExpPle: wait_prepared context mismatch");
    const int slot = ticket.staging_slot;
    if (slot < 0 || slot >= kNumStagingSlots)
        throw std::invalid_argument("Qwen4ExpPle: ticket slot is out of range");

    if (ticket.task_id > 0) {
        if (slot_task_ids_[slot] != ticket.task_id)
            throw std::logic_error("Qwen4ExpPle: ticket was replaced before wait_prepared");
        wait_task(ticket.task_id);
        ticket.h2d_event = slot_h2d_events_[slot];
    }
    if (ticket.h2d_event != sycl::event{}) {
        ticket.h2d_event.wait_and_throw();
    }
}

void Qwen4ExpPle::wait_host_prepared(PleTicket& ticket) {
    if (!ticket.valid) return;
    if (ticket.task_id > 0) {
        wait_task(ticket.task_id);
    }
}

bool Qwen4ExpPle::MatchesInput(const PleTicket& ticket, const int* tokens, int count) const {
    const int slot = ticket.staging_slot;
    return ticket.valid && tokens && count > 0 && ticket.num_tokens == count &&
        slot >= 0 && slot < kNumStagingSlots && slot_task_ids_[slot] == ticket.task_id &&
        slot_input_ids_[slot].size() >= size_t(count) &&
        std::equal(tokens, tokens + count, slot_input_ids_[slot].begin());
}

void Qwen4ExpPle::consume(
    Context& ctx,
    PleTicket& ticket,
    Qwen4ExpPleState& state,
    const bf16* hidden_states,
    bf16* out,
    bf16* residual,
    int checkpoint_after,
    Qwen4ExpPleSnapshot* checkpoint,
    void* external_scratch,
    size_t external_scratch_bytes) {
    if (!ticket.valid || ticket.num_tokens <= 0) return;
    if (state.conv_head_dev.valid()) {
        throw std::logic_error(
            "Qwen4ExpPle: host consume cannot follow graph-managed PLE state");
    }
    if (checkpoint_after < 0 || checkpoint_after >= ticket.num_tokens ||
        (checkpoint_after > 0 && !checkpoint)) {
        throw std::invalid_argument("Qwen4ExpPle: invalid interior checkpoint");
    }

    if (ticket.task_id > 0) {
        wait_task(ticket.task_id);
        ticket.h2d_event = slot_h2d_events_[ticket.staging_slot];
    }

    if (ticket.h2d_event != sycl::event{}) {
        try { ticket.h2d_event.wait_and_throw(); } catch (...) {}
    }

    const int num_tokens = ticket.num_tokens;
    const size_t h_bytes = (static_cast<size_t>(num_tokens) * hc_hidden_size_ * sizeof(bf16) + 255u) & ~size_t(255u);
    const size_t v_bytes = (static_cast<size_t>(num_tokens) * embed_dim_ * sizeof(bf16) + 255u) & ~size_t(255u);
    const size_t need_ext_bytes = 5 * h_bytes + v_bytes;
    const bool use_ext = (external_scratch != nullptr) && (num_tokens > compute_capacity_) &&
                         (external_scratch_bytes >= need_ext_bytes);
    if (!use_ext) {
        ensure_compute_capacity(ctx, num_tokens);
    } else if (!is_mlx_) {
        static const bool s_direct_prefill_io =
            aila::env::read_flag("AILA_Q4E_DIRECT_PREFILL_IO", true);
        scratch_key_.bnb4.ensure(ctx, s_direct_prefill_io ? 0 : num_tokens, embed_dim_, hc_hidden_size_, false);
        scratch_val_.bnb4.ensure(ctx, s_direct_prefill_io ? 0 : num_tokens, embed_dim_, embed_dim_, false);
    }
    uint8_t* ext_base = static_cast<uint8_t*>(external_scratch);
    Tensor key_buf = use_ext
        ? Tensor::view(ctx, ext_base, {num_tokens, hc_hidden_size_}, aila::DType::bf16)
        : Tensor::view(ctx, key_buf_.data(), {num_tokens, hc_hidden_size_}, aila::DType::bf16);
    Tensor value_buf = use_ext
        ? Tensor::view(ctx, ext_base + h_bytes, {num_tokens, embed_dim_}, aila::DType::bf16)
        : Tensor::view(ctx, value_buf_.data(), {num_tokens, embed_dim_}, aila::DType::bf16);
    Tensor key_normed = use_ext
        ? Tensor::view(ctx, ext_base + h_bytes + v_bytes, {num_tokens, hc_hidden_size_}, aila::DType::bf16)
        : Tensor::view(ctx, key_normed_.data(), {num_tokens, hc_hidden_size_}, aila::DType::bf16);
    Tensor query_normed = use_ext
        ? Tensor::view(ctx, ext_base + 2 * h_bytes + v_bytes, {num_tokens, hc_hidden_size_}, aila::DType::bf16)
        : Tensor::view(ctx, query_normed_.data(), {num_tokens, hc_hidden_size_}, aila::DType::bf16);
    Tensor gv_buf = use_ext
        ? Tensor::view(ctx, ext_base + 3 * h_bytes + v_bytes, {num_tokens, hc_hidden_size_}, aila::DType::bf16)
        : Tensor::view(ctx, gv_buf_.data(), {num_tokens, hc_hidden_size_}, aila::DType::bf16);
    Tensor gv_normed = use_ext
        ? Tensor::view(ctx, ext_base + 4 * h_bytes + v_bytes, {num_tokens, hc_hidden_size_}, aila::DType::bf16)
        : Tensor::view(ctx, gv_normed_.data(), {num_tokens, hc_hidden_size_}, aila::DType::bf16);
    Tensor& dev_embed = dev_embed_slots_[ticket.staging_slot];

    // 3. Projections
    if (num_tokens == 1 || rows_decode_) {
        key_proj_.ForwardDecodeRows(ctx, scratch_key_, dev_embed, key_buf, num_tokens);
        value_proj_.ForwardDecodeRows(ctx, scratch_val_, dev_embed, value_buf, num_tokens);
    } else {
        key_proj_.Forward(ctx, scratch_key_, dev_embed, key_buf, num_tokens);
        value_proj_.Forward(ctx, scratch_val_, dev_embed, value_buf, num_tokens);
    }

    // 4. Grouped RMSNorm
    const bool plus_one = norm_plus_one_;
    ops::grouped_rms_norm(ctx, static_cast<const bf16*>(key_buf.data()),
                          static_cast<const float*>(norm_key_w_.data()), eps_,
                          static_cast<bf16*>(key_normed.data()),
                          num_tokens, HC_COUNT, embed_dim_, plus_one);

    ops::grouped_rms_norm(ctx, hidden_states,
                          static_cast<const float*>(norm_query_w_.data()), eps_,
                          static_cast<bf16*>(query_normed.data()),
                          num_tokens, HC_COUNT, embed_dim_, plus_one);

    // 5. PLE gate-value computation
    ops::ple_gate_value(ctx, static_cast<const bf16*>(key_normed.data()),
                        static_cast<const bf16*>(query_normed.data()),
                        static_cast<const bf16*>(value_buf.data()),
                        static_cast<bf16*>(gv_buf.data()),
                        num_tokens, HC_COUNT, embed_dim_);

    // 6. Norm conv
    ops::grouped_rms_norm(ctx, static_cast<const bf16*>(gv_buf.data()),
                          static_cast<const float*>(norm_conv_w_.data()), eps_,
                          static_cast<bf16*>(gv_normed.data()),
                          num_tokens, HC_COUNT, embed_dim_, plus_one);

    // 7. Dilated Conv1D + SiLU + Residual Add
    if (checkpoint_after > 0) {
        ops::ple_dilated_conv_silu_add(ctx, gv_normed.data_as<bf16>(), gv_buf.data_as<bf16>(),
                                      state.conv_state.data_as<float>(), state.conv_head, conv1d_w_ptr_, out,
                                      checkpoint_after, hc_hidden_size_, CONV_KERNEL_SIZE, CONV_DILATION, residual);
        capture_snapshot(ctx, state, *checkpoint);
        const auto& ids = slot_input_ids_[ticket.staging_slot];
        checkpoint->prev_tokens = {checkpoint_after == 1 ? ticket.prev_tokens_in[1] : ids[checkpoint_after - 2],
                                   ids[checkpoint_after - 1]};
        const size_t offset = static_cast<size_t>(checkpoint_after) * hc_hidden_size_;
        ops::ple_dilated_conv_silu_add(ctx, gv_normed.data_as<bf16>() + offset, gv_buf.data_as<bf16>() + offset,
                                      state.conv_state.data_as<float>(), state.conv_head, conv1d_w_ptr_,
                                      out ? out + offset : nullptr, num_tokens - checkpoint_after,
                                      hc_hidden_size_, CONV_KERNEL_SIZE, CONV_DILATION,
                                      residual ? residual + offset : nullptr);
        return;
    }
    ops::ple_dilated_conv_silu_add(ctx, static_cast<const bf16*>(gv_normed.data()),
                                  static_cast<const bf16*>(gv_buf.data()),
                                  static_cast<float*>(state.conv_state.data()),
                                  state.conv_head,
                                  conv1d_w_ptr_,
                                  out,
                                  num_tokens, hc_hidden_size_, CONV_KERNEL_SIZE, CONV_DILATION,
                                  residual);
}

Qwen4ExpPleGraphView Qwen4ExpPle::create_graph_view(
    Context& ctx,
    Qwen4ExpPleState& state,
    const bf16* hidden_states,
    bf16* out,
    bf16* residual) {
    if (!initialized_ || ctx_ != &ctx)
        throw std::invalid_argument("Qwen4ExpPle: graph view requires an initialized context");
    if (!hidden_states)
        throw std::invalid_argument("Qwen4ExpPle: graph view requires hidden_states");
    if (!state.conv_state.valid())
        throw std::invalid_argument("Qwen4ExpPle: graph view requires initialized conv_state");
    const bool key_graph_ok = (key_proj_.IsNf4() && key_proj_.AsNf4()->supports_decode_graph()) ||
                              key_proj_.IsMlxAffine() ||
                              (key_proj_.IsBf16() && key_proj_.AsBf16() &&
                               key_proj_.AsBf16()->supports_decode_graph());
    const bool val_graph_ok = (value_proj_.IsNf4() && value_proj_.AsNf4()->supports_decode_graph()) ||
                              value_proj_.IsMlxAffine() ||
                              (value_proj_.IsBf16() && value_proj_.AsBf16() &&
                               value_proj_.AsBf16()->supports_decode_graph());
    if (!key_graph_ok || !val_graph_ok) {
        throw std::invalid_argument(
            "Qwen4ExpPle: graph view requires packed NF4, MLX, or BF16 decode without LoRA");
    }

    // Workspace growth and head initialization are host-side preparation and
    // must complete before the returned addresses are captured.
    ensure_compute_capacity(ctx, 1);
    if (!state.conv_head_dev.valid()) {
        if (state.conv_head < 0 || state.conv_head >= CONV_STATE_LEN)
            throw std::invalid_argument("Qwen4ExpPle: conv_head is out of range");
        state.conv_head_dev = Tensor::allocate(ctx, {1}, aila::DType::s32);
        ctx.memcpy_h2d(state.conv_head_dev.data(), &state.conv_head, sizeof(int));
    }
    if (state.conv_head_dev.dtype() != aila::DType::s32 ||
        state.conv_head_dev.numel() < 1) {
        throw std::invalid_argument("Qwen4ExpPle: graph conv_head_dev must be s32");
    }
    if (state.graph_view_generation ==
        (std::numeric_limits<uint64_t>::max)()) {
        throw std::overflow_error("Qwen4ExpPle graph view generation overflow");
    }
    ++state.graph_view_generation;

    Qwen4ExpPleGraphView view;
    view.dev_embed = dev_embed_slots_[0].data_as<bf16>();
    view.hidden_states = hidden_states;
    view.out = out;
    view.residual = residual;
    view.key_buf = key_buf_.data_as<bf16>();
    view.value_buf = value_buf_.data_as<bf16>();
    view.key_normed = key_normed_.data_as<bf16>();
    view.query_normed = query_normed_.data_as<bf16>();
    view.gv_buf = gv_buf_.data_as<bf16>();
    view.gv_normed = gv_normed_.data_as<bf16>();
    view.conv_state = state.conv_state.data_as<float>();
    view.conv_head_dev = state.conv_head_dev.data_as<int>();
    view.norm_key_weight = norm_key_w_.data_as<float>();
    view.norm_query_weight = norm_query_w_.data_as<float>();
    view.norm_conv_weight = norm_conv_w_.data_as<float>();
    view.conv_weight = conv1d_w_ptr_;
    view.view_generation = state.graph_view_generation;
    view.workspace_generation = workspace_generation_;
    return view;
}

void Qwen4ExpPle::detach_graph_view(
    Context& ctx, Qwen4ExpPleState& state) {
    if (!state.conv_head_dev.valid()) return;
    int head = 0;
    ctx.memcpy_d2h(
        &head, state.conv_head_dev.data(), sizeof(head));
    if (head < 0 || head >= CONV_STATE_LEN) {
        throw std::runtime_error(
            "Qwen4ExpPle: graph conv-head is out of range");
    }
    state.conv_head = head;
    state.conv_head_dev = Tensor{};
    ++state.graph_view_generation;
}

void Qwen4ExpPle::consume_graph(Context& ctx, const Qwen4ExpPleGraphView& view) {
    if (!initialized_ || ctx_ != &ctx)
        throw std::invalid_argument("Qwen4ExpPle: consume_graph context mismatch");
    if (!view.dev_embed || !view.hidden_states || !view.key_buf || !view.value_buf ||
        !view.key_normed || !view.query_normed || !view.gv_buf || !view.gv_normed ||
        !view.conv_state || !view.conv_head_dev || !view.norm_key_weight ||
        !view.norm_query_weight || !view.norm_conv_weight || !view.conv_weight) {
        throw std::invalid_argument("Qwen4ExpPle: graph view has a null device pointer");
    }

    Tensor dev_embed = Tensor::view(
        ctx, view.dev_embed, {1, embed_dim_}, aila::DType::bf16);
    Tensor key_buf = Tensor::view(
        ctx, view.key_buf, {1, hc_hidden_size_}, aila::DType::bf16);
    Tensor value_buf = Tensor::view(
        ctx, view.value_buf, {1, embed_dim_}, aila::DType::bf16);

    key_proj_.ForwardDecodeRows(ctx, scratch_key_, dev_embed, key_buf, 1);
    value_proj_.ForwardDecodeRows(ctx, scratch_val_, dev_embed, value_buf, 1);

    const bool plus_one = norm_plus_one_;
    ops::grouped_rms_norm(ctx, view.key_buf, view.norm_key_weight, eps_,
                          view.key_normed, 1, HC_COUNT, embed_dim_, plus_one);
    ops::grouped_rms_norm(ctx, view.hidden_states, view.norm_query_weight, eps_,
                          view.query_normed, 1, HC_COUNT, embed_dim_, plus_one);
    ops::ple_gate_value(ctx, view.key_normed, view.query_normed, view.value_buf,
                        view.gv_buf, 1, HC_COUNT, embed_dim_);
    ops::grouped_rms_norm(ctx, view.gv_buf, view.norm_conv_weight, eps_,
                          view.gv_normed, 1, HC_COUNT, embed_dim_, plus_one);
    ops::ple_dilated_conv_silu_add_device_head(
        ctx, view.gv_normed, view.gv_buf, view.conv_state, view.conv_head_dev,
        view.conv_weight, view.out, 1, hc_hidden_size_, CONV_KERNEL_SIZE,
        CONV_DILATION, view.residual);
}

void Qwen4ExpPle::commit(
    PleTicket& ticket,
    Qwen4ExpPleState& state) {
    if (!ticket.valid) return;
    state.prev_tokens = ticket.prev_tokens_next;
    ticket.valid = false;
}

void Qwen4ExpPle::forward(
    Context& ctx,
    Qwen4ExpPleState& state,
    const int* input_ids,
    int num_tokens,
    const bf16* hidden_states,
    bf16* out,
    bf16* residual) {
    PleTicket ticket = prepare(ctx, state, input_ids, num_tokens);
    consume(ctx, ticket, state, hidden_states, out, residual);
    commit(ticket, state);
}

void Qwen4ExpPle::init_state(Context& ctx, Qwen4ExpPleState& state) const {
    state.prev_tokens = {EOS_TOKEN_ID, EOS_TOKEN_ID};
    state.conv_head = 0;
    if (!state.conv_state.valid() || state.conv_state.numel() != static_cast<int64_t>(CONV_STATE_LEN) * hc_hidden_size_) {
        state.conv_state = Tensor::allocate(ctx, {CONV_STATE_LEN, hc_hidden_size_}, aila::DType::f32);
    }
    ctx.queue().memset(state.conv_state.data(), 0, state.conv_state.size_bytes()).wait_and_throw();
    if (state.conv_head_dev.valid()) {
        ctx.memcpy_h2d(state.conv_head_dev.data(), &state.conv_head, sizeof(int));
    }
}

void Qwen4ExpPle::capture_snapshot(Context& ctx, const Qwen4ExpPleState& state, Qwen4ExpPleSnapshot& snapshot) const {
    const size_t expected = static_cast<size_t>(CONV_STATE_LEN) * static_cast<size_t>(hc_hidden_size_);
    if (snapshot.conv_state.size() != expected) {
        if (snapshot.conv_state.size() == static_cast<size_t>(CONV_STATE_LEN) * static_cast<size_t>(HC_HIDDEN_SIZE)) {
            snapshot.conv_state.resize(expected, 0.0f);
        } else {
            throw std::invalid_argument("Qwen4ExpPle: snapshot storage is not initialized");
        }
    }
    snapshot.prev_tokens = state.prev_tokens;
    if (state.conv_head_dev.valid()) {
        ctx.memcpy_d2h(&snapshot.conv_head, state.conv_head_dev.data(), sizeof(int));
    } else {
        snapshot.conv_head = state.conv_head;
    }
    if (state.conv_state.valid()) {
        ctx.memcpy_d2h(snapshot.conv_state.data(), state.conv_state.data(), expected * sizeof(float));
    } else {
        std::fill(snapshot.conv_state.begin(), snapshot.conv_state.end(), 0.0f);
    }
}

void Qwen4ExpPle::restore_snapshot(Context& ctx, Qwen4ExpPleState& state, const Qwen4ExpPleSnapshot& snapshot) const {
    state.prev_tokens = snapshot.prev_tokens;
    state.conv_head = snapshot.conv_head;
    const size_t expected = static_cast<size_t>(CONV_STATE_LEN) * static_cast<size_t>(hc_hidden_size_);
    if (!state.conv_state.valid() || state.conv_state.numel() != static_cast<int64_t>(expected)) {
        state.conv_state = Tensor::allocate(ctx, {CONV_STATE_LEN, hc_hidden_size_}, aila::DType::f32);
    }
    if (!snapshot.conv_state.empty()) {
        const size_t copy_elems = std::min(expected, snapshot.conv_state.size());
        ctx.memcpy_h2d(state.conv_state.data(), snapshot.conv_state.data(), copy_elems * sizeof(float));
    } else {
        ctx.queue().memset(state.conv_state.data(), 0, state.conv_state.size_bytes()).wait_and_throw();
    }
    if (state.conv_head_dev.valid()) {
        ctx.memcpy_h2d(state.conv_head_dev.data(), &state.conv_head, sizeof(int));
    }
}
