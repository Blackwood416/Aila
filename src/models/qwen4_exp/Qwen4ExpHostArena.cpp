#include "models/qwen4_exp/Qwen4ExpHostArena.hpp"
#include "memory/moe_cache/HostMemoryOps.hpp"
#include "base/ResourceConfig.hpp"
#include "base/EnvUtils.hpp"
#include "base/Profiling.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <thread>
#include <utility>

namespace aila {
namespace moe_cache = aila::memory::moe_cache;

Qwen4ExpHostArena::~Qwen4ExpHostArena() { Release(); }
Qwen4ExpHostArena::Qwen4ExpHostArena(Qwen4ExpHostArena&& other) noexcept { *this = std::move(other); }
Qwen4ExpHostArena& Qwen4ExpHostArena::operator=(Qwen4ExpHostArena&& other) noexcept {
    if (this == &other) return *this;
    Release();
    config_ = other.config_;
    geom_ = other.geom_;
    total_experts_ = std::exchange(other.total_experts_, 0);
    ctx_ = std::exchange(other.ctx_, nullptr);
    standalone_queue_ = std::move(other.standalone_queue_);
    arena_ = std::move(other.arena_);
    initial_gpu_owners_ = std::move(other.initial_gpu_owners_);
    layer_nested_ = std::move(other.layer_nested_);
    layer_nested_dev_allocs_ = std::move(other.layer_nested_dev_allocs_);
    return *this;
}

bool Qwen4ExpHostArena::Allocate(Context& ctx, const HostArenaConfig& cfg, std::string* error,
                                 const std::vector<uint8_t*>& gpu_owners) {
    Release();
    ctx_ = &ctx;
    return AllocateStorage(cfg, gpu_owners, error);
}

bool Qwen4ExpHostArena::Allocate(sycl::queue& q, const HostArenaConfig& cfg, std::string* error,
                                 const std::vector<uint8_t*>& gpu_owners) {
    Release();
    standalone_queue_ = std::make_unique<sycl::queue>(q);
    return AllocateStorage(cfg, gpu_owners, error);
}

bool Qwen4ExpHostArena::AllocateStorage(const HostArenaConfig& cfg,
                                        const std::vector<uint8_t*>& gpu_owners, std::string* error) {
    try {
        config_ = cfg;
        if (cfg.num_layers <= 0 || cfg.num_experts_per_layer <= 0 || cfg.hidden_size <= 0 ||
            cfg.moe_intermediate_size <= 0 || cfg.blocksize != 64 || (!cfg.compact_nested && !cfg.is_mlx_affine) ||
            cfg.hidden_size % 64 || cfg.moe_intermediate_size % 64 ||
            (cfg.is_ct_int4_awq && (!cfg.is_mlx_affine || (cfg.hidden_size % 128) != 0 ||
                                    (cfg.moe_intermediate_size % 128) != 0))) {
            throw std::invalid_argument("Qwen4Exp arena requires block-64 compact NF4 or MLX4 geometry");
        }
        const int scale_groups = cfg.is_ct_int4_awq ? 128 : 64;
        geom_.gu_packed_bytes = size_t(2 * cfg.moe_intermediate_size) * cfg.hidden_size / 2;
        geom_.gu_absmax_count = size_t(2 * cfg.moe_intermediate_size) * cfg.hidden_size / scale_groups;
        geom_.dn_packed_bytes = size_t(cfg.hidden_size) * cfg.moe_intermediate_size / 2;
        geom_.dn_absmax_count = size_t(cfg.hidden_size) * cfg.moe_intermediate_size / scale_groups;
        geom_.is_mlx_affine = cfg.is_mlx_affine;
        geom_.is_awq_g128 = cfg.is_ct_int4_awq;
        if (cfg.is_ct_int4_awq) {
            geom_.compact_nested = false;
            geom_.gu_absmax_bytes = geom_.gu_absmax_count * sizeof(bf16);
            geom_.gu_biases_bytes = 0;
            geom_.dn_absmax_bytes = geom_.dn_absmax_count * sizeof(bf16);
            geom_.dn_biases_bytes = 0;
            geom_.gu_packed_offset = 0;
            geom_.gu_absmax_offset = geom_.gu_packed_offset + geom_.gu_packed_bytes;
            geom_.gu_biases_offset = geom_.gu_absmax_offset + geom_.gu_absmax_bytes;
            geom_.dn_packed_offset = geom_.gu_biases_offset;
            geom_.dn_absmax_offset = geom_.dn_packed_offset + geom_.dn_packed_bytes;
            geom_.dn_biases_offset = geom_.dn_absmax_offset + geom_.dn_absmax_bytes;
            geom_.slot_bytes = geom_.dn_biases_offset;
        } else if (cfg.is_mlx_affine) {
            geom_.compact_nested = false;
            geom_.gu_absmax_bytes = geom_.gu_absmax_count * sizeof(bf16);
            geom_.gu_biases_bytes = geom_.gu_absmax_count * sizeof(bf16);
            geom_.dn_absmax_bytes = geom_.dn_absmax_count * sizeof(bf16);
            geom_.dn_biases_bytes = geom_.dn_absmax_count * sizeof(bf16);
            geom_.gu_packed_offset = 0;
            geom_.gu_absmax_offset = geom_.gu_packed_offset + geom_.gu_packed_bytes;
            geom_.gu_biases_offset = geom_.gu_absmax_offset + geom_.gu_absmax_bytes;
            geom_.dn_packed_offset = geom_.gu_biases_offset + geom_.gu_biases_bytes;
            geom_.dn_absmax_offset = geom_.dn_packed_offset + geom_.dn_packed_bytes;
            geom_.dn_biases_offset = geom_.dn_absmax_offset + geom_.dn_absmax_bytes;
            geom_.slot_bytes = geom_.dn_biases_offset + geom_.dn_biases_bytes;
        } else {
            geom_.gu_absmax_bytes = geom_.gu_absmax_count;
            geom_.gu_biases_bytes = 0;
            geom_.dn_absmax_bytes = geom_.dn_absmax_count;
            geom_.dn_biases_bytes = 0;
            geom_.compact_nested = true;
            geom_.gu_packed_offset = 0;
            geom_.gu_absmax_offset = geom_.gu_packed_bytes;
            geom_.gu_biases_offset = geom_.gu_absmax_offset + geom_.gu_absmax_bytes;
            geom_.dn_packed_offset = geom_.gu_absmax_offset + geom_.gu_absmax_bytes;
            geom_.dn_absmax_offset = geom_.dn_packed_offset + geom_.dn_packed_bytes;
            geom_.dn_biases_offset = geom_.dn_absmax_offset + geom_.dn_absmax_bytes;
            geom_.slot_bytes = geom_.dn_absmax_offset + geom_.dn_absmax_bytes;
        }

        total_experts_ = size_t(cfg.num_layers) * cfg.num_experts_per_layer;
        if (!gpu_owners.empty() && gpu_owners.size() != total_experts_) {
            throw std::invalid_argument("Qwen4Exp arena GPU ownership table size mismatch");
        }
        initial_gpu_owners_ = gpu_owners;

        std::vector<uint8_t> gpu_mask;
        if (!gpu_owners.empty()) {
            gpu_mask.resize(total_experts_, 0);
            for (size_t i = 0; i < total_experts_; ++i) {
                gpu_mask[i] = (gpu_owners[i] != nullptr) ? 1 : 0;
            }
        }

#ifdef __linux__
        constexpr bool default_pinned = true;
#else
        constexpr bool default_pinned = false;
#endif
        const bool pinned_arena = aila::env::read_flag("AILA_Q4E_HOST_ARENA_PINNED", default_pinned);

        moe_cache::HostSlotArena::Config hcfg{};
        hcfg.num_layers = cfg.num_layers;
        hcfg.num_experts_per_layer = cfg.num_experts_per_layer;
        hcfg.layer_begin = cfg.eff_layer_begin();
        hcfg.layer_end = cfg.eff_layer_end();
        hcfg.slot_bytes = geom_.slot_bytes;
        hcfg.max_chunk_bytes = std::min(cfg.chunk_bytes, size_t(256ULL << 20));
        hcfg.alloc_policy = pinned_arena
            ? moe_cache::HostAllocPolicy::PinnedHostUsm
            : moe_cache::HostAllocPolicy::LargePagesStrict;
        hcfg.allocate_load_staging = true;
        hcfg.log_tag = "Q4E Arena";

        const bool ok = ctx_
            ? arena_.Allocate(*ctx_, hcfg, gpu_mask, error)
            : arena_.Allocate(*standalone_queue_, hcfg, gpu_mask, error);
        if (!ok) {
            Release();
            return false;
        }
        layer_nested_.resize(cfg.num_layers);
        return true;
    } catch (const std::exception& e) {
        if (error) *error = e.what();
        Release();
        return false;
    }
}

void Qwen4ExpHostArena::Release() noexcept {
    try { arena_.WaitPendingDma(); } catch (...) {}
    if (ctx_ || standalone_queue_) {
        try { Queue().wait_and_throw(); } catch (...) {}
    }
    for (void* p : layer_nested_dev_allocs_) {
        try {
            if (ctx_) ctx_->free_device(p);
            else if (standalone_queue_) sycl::free(p, *standalone_queue_);
        } catch (...) {}
    }
    arena_.Release();
    initial_gpu_owners_.clear();
    layer_nested_.clear();
    layer_nested_dev_allocs_.clear();
    total_experts_ = 0;
    ctx_ = nullptr;
    standalone_queue_.reset();
}

sycl::event Qwen4ExpHostArena::DmaTransferToGpu(sycl::queue& q, void* dst, int layer, int expert) const {
    return arena_.DmaTransferToGpu(q, dst, layer, expert);
}

void Qwen4ExpHostArena::LoadLayerDirect(int layer, const Bnb4BitHostWeightRef& gu,
                                        const Bnb4BitHostWeightRef& dn,
                                        HostArenaLayerTiming* timing) {
    if (!IsAllocated() || layer < 0 || layer >= config_.num_layers) {
        throw std::invalid_argument("Qwen4Exp arena layer is not allocated");
    }
#ifdef _WIN32
    static const bool s_working_set_trim =
        aila::env::read_flag("AILA_Q4E_ARENA_WORKING_SET_TRIM", true);
    static const bool s_trim_audit = aila::env::read_flag("AILA_Q4E_LOAD_TIMING", false);
    moe_cache::ProcessMemorySample layer_entry_sample;
    if (s_trim_audit) layer_entry_sample = moe_cache::SampleProcessMemory();
#endif
    const size_t experts = config_.num_experts_per_layer;
    auto check = [&](const Bnb4BitHostWeightRef& r, size_t packed, size_t codes) {
        if (!r.packed_weight.valid() || r.packed_weight.bytes != experts * packed ||
            !r.absmax.valid() || r.absmax.bytes != experts * codes || !r.quant_state.nested ||
            r.quant_state.blocksize != 64 || r.quant_state.nested_blocksize != 256 || codes % 256 ||
            !r.nested_absmax.valid() || r.nested_absmax.bytes < experts * codes / 256 * sizeof(float) ||
            !r.nested_quant_map.valid() || r.nested_quant_map.bytes != 256 * sizeof(float)) {
            throw std::invalid_argument("Invalid Qwen4Exp compact nested expert weight: " + r.name);
        }
    };
    check(gu, geom_.gu_packed_bytes, geom_.gu_absmax_count);
    check(dn, geom_.dn_packed_bytes, geom_.dn_absmax_count);
    if (layer_nested_[layer].valid) throw std::logic_error("Qwen4Exp arena layer already loaded");
    const auto copy_t0 = std::chrono::steady_clock::now();
    static const int s_fill_threads =
        aila::config::ResolveArenaFillThreads(4, "AILA_Q4E_ARENA_FILL_THREADS");
    auto fill_range = [&](size_t begin, size_t end) {
        for (size_t e = begin; e < end; ++e) {
            auto* dst = GetExpertPointer(layer, int(e));
            if (!dst) continue;
            std::memcpy(dst + geom_.gu_packed_offset, gu.packed_weight.ptr + e * geom_.gu_packed_bytes, geom_.gu_packed_bytes);
            std::memcpy(dst + geom_.gu_absmax_offset, gu.absmax.ptr + e * geom_.gu_absmax_count, geom_.gu_absmax_bytes);
            std::memcpy(dst + geom_.dn_packed_offset, dn.packed_weight.ptr + e * geom_.dn_packed_bytes, geom_.dn_packed_bytes);
            std::memcpy(dst + geom_.dn_absmax_offset, dn.absmax.ptr + e * geom_.dn_absmax_count, geom_.dn_absmax_bytes);
        }
    };
    if (s_fill_threads > 1) {
        std::vector<std::thread> pool;
        pool.reserve(static_cast<size_t>(s_fill_threads));
        const size_t per = (experts + static_cast<size_t>(s_fill_threads) - 1) / static_cast<size_t>(s_fill_threads);
        for (int t = 0; t < s_fill_threads; ++t) {
            const size_t begin = static_cast<size_t>(t) * per;
            const size_t end = std::min(experts, begin + per);
            if (begin < end) pool.emplace_back(fill_range, begin, end);
        }
        for (auto& th : pool) th.join();
    } else {
        fill_range(0, experts);
    }
    const auto ram_copy_done = std::chrono::steady_clock::now();
    if (timing && aila::env::read_flag("AILA_Q4E_LOAD_TIMING", false)) {
        const double fill_ms =
            std::chrono::duration<double, std::milli>(ram_copy_done - copy_t0).count();
        timing->ram_copy_ms += fill_ms;
        timing->fill_ms_by_layer.push_back(fill_ms);
        timing->fill_layers.push_back(layer);
        ++timing->layers;
        if (layer + 1 == timing->layer_end) {
            AILA_LOG_WARN("[Q4E LoadTiming] arena RAM copies layers=[%d,%d): %.1f s total (%.1f ms/layer)",
                          timing->layer_begin, timing->layer_end,
                          timing->ram_copy_ms / 1000.0,
                          timing->ram_copy_ms / std::max<size_t>(1, timing->layers));
            std::string per_layer;
            per_layer.reserve(size_t(config_.num_layers) * 12);
            for (size_t i = 0; i < timing->fill_ms_by_layer.size(); ++i) {
                char cell[32];
                std::snprintf(cell, sizeof(cell), "%s%d=%.0f", i ? " " : "",
                              timing->fill_layers[i], timing->fill_ms_by_layer[i]);
                per_layer += cell;
            }
            AILA_LOG_WARN("[Q4E LoadTiming] fill ms/layer: %s", per_layer.c_str());
        }
    }
    static const bool s_residual_timing = aila::env::read_flag("AILA_Q4E_LOAD_TIMING", false);
    auto mark = [&]() {
        return s_residual_timing ? std::chrono::steady_clock::now()
                                 : std::chrono::steady_clock::time_point{};
    };
    double stage_wait_ms = 0.0, stage_memcpy_ms = 0.0, stage_enqueue_ms = 0.0;
    double nested_ms = 0.0, drain_ms = 0.0, trim_ms = 0.0;
    size_t stage_experts = 0;
    arena_.WaitPendingDma();
    uint8_t* staging = arena_.LoadStagingPtr();
    sycl::event stage_ev{};
    bool stage_pending = false;
    for (size_t e = 0; e < experts; ++e) {
        auto* dst = GetExpertPointer(layer, int(e));
        if (dst) continue;
        if (initial_gpu_owners_.empty()) throw std::logic_error("Missing Qwen4Exp expert owner while loading");
        uint8_t* gpu = initial_gpu_owners_[size_t(layer) * experts + e];
        if (!gpu) throw std::logic_error("Missing Qwen4Exp initial GPU owner");
        const auto stage_t0 = mark();
        if (stage_pending) stage_ev.wait_and_throw();
        const auto stage_t1 = mark();
        std::memcpy(staging + geom_.gu_packed_offset, gu.packed_weight.ptr + e * geom_.gu_packed_bytes, geom_.gu_packed_bytes);
        std::memcpy(staging + geom_.gu_absmax_offset, gu.absmax.ptr + e * geom_.gu_absmax_count, geom_.gu_absmax_bytes);
        std::memcpy(staging + geom_.dn_packed_offset, dn.packed_weight.ptr + e * geom_.dn_packed_bytes, geom_.dn_packed_bytes);
        std::memcpy(staging + geom_.dn_absmax_offset, dn.absmax.ptr + e * geom_.dn_absmax_count, geom_.dn_absmax_bytes);
        const auto stage_t2 = mark();
        stage_ev = Queue().memcpy(gpu, staging, geom_.slot_bytes);
        stage_pending = true;
        if (s_residual_timing) {
            stage_wait_ms += std::chrono::duration<double, std::milli>(stage_t1 - stage_t0).count();
            stage_memcpy_ms += std::chrono::duration<double, std::milli>(stage_t2 - stage_t1).count();
            stage_enqueue_ms += std::chrono::duration<double, std::milli>(mark() - stage_t2).count();
            ++stage_experts;
        }
    }
    const auto nested_t0 = mark();
    auto& m = layer_nested_[layer];
    m.gu_nested_absmax.assign(gu.nested_absmax_ptr(), gu.nested_absmax_ptr() + gu.nested_absmax.bytes / sizeof(float));
    m.dn_nested_absmax.assign(dn.nested_absmax_ptr(), dn.nested_absmax_ptr() + dn.nested_absmax.bytes / sizeof(float));
    m.gu_nested_quant_map.assign(gu.nested_quant_map_ptr(), gu.nested_quant_map_ptr() + 256);
    m.dn_nested_quant_map.assign(dn.nested_quant_map_ptr(), dn.nested_quant_map_ptr() + 256);
    m.gu_nested_offset = gu.quant_state.nested_offset;
    m.dn_nested_offset = dn.quant_state.nested_offset;
    const size_t gu_bytes = m.gu_nested_absmax.size() * sizeof(float);
    const size_t dn_bytes = m.dn_nested_absmax.size() * sizeof(float);
    const size_t map_bytes = 256 * sizeof(float);
    const size_t total = gu_bytes + dn_bytes + 2 * map_bytes;
    auto* dev = static_cast<uint8_t*>(ctx_ ? ctx_->alloc_device(total) : sycl::malloc_device(total, Queue()));
    if (!dev) throw std::bad_alloc();
    layer_nested_dev_allocs_.push_back(dev);
    m.gu_nested_absmax_dev = reinterpret_cast<float*>(dev);
    m.dn_nested_absmax_dev = reinterpret_cast<float*>(dev + gu_bytes);
    m.gu_nested_quant_map_dev = reinterpret_cast<float*>(dev + gu_bytes + dn_bytes);
    m.dn_nested_quant_map_dev = reinterpret_cast<float*>(dev + gu_bytes + dn_bytes + map_bytes);
    Queue().memcpy(dev, m.gu_nested_absmax.data(), gu_bytes);
    Queue().memcpy(dev + gu_bytes, m.dn_nested_absmax.data(), dn_bytes);
    Queue().memcpy(dev + gu_bytes + dn_bytes, m.gu_nested_quant_map.data(), map_bytes);
    Queue().memcpy(dev + gu_bytes + dn_bytes + map_bytes, m.dn_nested_quant_map.data(), map_bytes);
    const auto drain_t0 = mark();
    Queue().wait_and_throw();
    const auto drain_t1 = mark();
    m.valid = true;
    if (s_residual_timing) {
        nested_ms += std::chrono::duration<double, std::milli>(drain_t0 - nested_t0).count();
        drain_ms += std::chrono::duration<double, std::milli>(drain_t1 - drain_t0).count();
    }
#ifdef _WIN32
    moe_cache::ProcessMemorySample trim_before, trim_after;
    if (s_trim_audit) trim_before = moe_cache::SampleProcessMemory();
    const auto trim_t0 = mark();
    if (s_working_set_trim) {
        moe_cache::TrimProcessWorkingSet();
    }
    if (s_residual_timing) {
        trim_ms += std::chrono::duration<double, std::milli>(mark() - trim_t0).count();
        trim_after = moe_cache::SampleProcessMemory();
    }
#endif
    if (s_residual_timing && timing) {
        timing->stage_wait_ms += stage_wait_ms;
        timing->stage_memcpy_ms += stage_memcpy_ms;
        timing->stage_enqueue_ms += stage_enqueue_ms;
        timing->nested_ms += nested_ms;
        timing->drain_ms += drain_ms;
        timing->trim_ms += trim_ms;
        timing->stage_experts += stage_experts;
#ifdef _WIN32
        timing->ws_before_mib += trim_before.working_set_mib;
        timing->ws_after_mib += trim_after.working_set_mib;
        timing->private_after_mib += trim_after.private_mib;
        const double ws_drop_mib = trim_before.working_set_mib - trim_after.working_set_mib;
        timing->ws_drop_min_mib = std::min(timing->ws_drop_min_mib, ws_drop_mib);
        timing->ws_drop_max_mib = std::max(timing->ws_drop_max_mib, ws_drop_mib);
        timing->layer_faults += double(trim_after.page_faults - layer_entry_sample.page_faults);
#endif
        if (layer + 1 == timing->layer_end) {
            const size_t timing_layers = std::max<size_t>(1, timing->layers);
            AILA_LOG_WARN("[Q4E LoadTiming] arena residual split layers=[%d,%d): stage memcpy %.1f s, stage wait %.1f s, stage enqueue %.1f s (%zu experts), nested+device %.1f s, device drain %.1f s, working-set trim %.1f s",
                          timing->layer_begin, timing->layer_end,
                          timing->stage_memcpy_ms / 1000.0, timing->stage_wait_ms / 1000.0,
                          timing->stage_enqueue_ms / 1000.0, timing->stage_experts,
                          timing->nested_ms / 1000.0, timing->drain_ms / 1000.0,
                          timing->trim_ms / 1000.0);
#ifdef _WIN32
            AILA_LOG_WARN("[Q4E LoadTiming] trim audit layers=[%d,%d): trim_on=%d layers=%zu ws_before_avg=%.0f MiB ws_after_avg=%.0f MiB ws_drop_avg=%.0f MiB drop_min=%.0f MiB drop_max=%.0f MiB private_after_avg=%.0f MiB faults_avg=%.0f",
                          timing->layer_begin, timing->layer_end,
                          s_working_set_trim ? 1 : 0, timing_layers,
                          timing->ws_before_mib / double(timing_layers),
                          timing->ws_after_mib / double(timing_layers),
                          (timing->ws_before_mib - timing->ws_after_mib) / double(timing_layers),
                          timing->ws_drop_min_mib, timing->ws_drop_max_mib,
                          timing->private_after_mib / double(timing_layers),
                          timing->layer_faults / double(timing_layers));
#endif
        }
    }
}

bool Qwen4ExpHostArena::LoadFromModelWeights(const ModelWeights& weights, std::string* error) {
    try {
        if (config_.is_ct_int4_awq) {
            // Native compressed-tensors W4A16 pack-quantized INT4 (group 128,
            // symmetric, offset-binary nibbles) slot layout: packed nibbles are
            // copied verbatim and each g128 BF16 scale is copied once (no g64
            // expansion / duplicated bias).
            const int H = config_.hidden_size;
            const int I = config_.moe_intermediate_size;
            const int src_groups_h = H / 128;
            const int src_groups_i = I / 128;
            const size_t experts = static_cast<size_t>(config_.num_experts_per_layer);
            const size_t gate_packed_bytes = geom_.gu_packed_bytes / 2;
            const size_t gate_scale_bytes = static_cast<size_t>(I) * src_groups_h * sizeof(bf16);
            const size_t dn_scale_bytes = static_cast<size_t>(H) * src_groups_i * sizeof(bf16);
            if (gate_scale_bytes * 2 != geom_.gu_absmax_bytes ||
                geom_.gu_biases_bytes != 0 ||
                dn_scale_bytes != geom_.dn_absmax_bytes ||
                geom_.dn_biases_bytes != 0) {
                throw std::logic_error("Qwen4Exp compressed-tensors AWQ g128 slot geometry mismatch");
            }
            const std::string base_prefix =
                weights.has_host("model.layers.0.mlp.experts.0.gate_proj.weight_packed")
                    ? "model."
                    : weights.has_host("language_model.model.layers.0.mlp.experts.0.gate_proj.weight_packed")
                        ? "language_model.model."
                        : weights.has_host("language_model.layers.0.mlp.experts.0.gate_proj.weight_packed")
                            ? "language_model."
                            : "model.language_model.";
            static const int s_fill_threads =
                aila::config::ResolveArenaFillThreads(4, "AILA_Q4E_ARENA_FILL_THREADS");
#ifdef _WIN32
            static const bool s_working_set_trim =
                aila::env::read_flag("AILA_Q4E_ARENA_WORKING_SET_TRIM", true);
#endif
            arena_.WaitPendingDma();
            uint8_t* staging = arena_.LoadStagingPtr();
            const int eff_begin = config_.eff_layer_begin();
            const int eff_end = config_.eff_layer_end();
            for (int layer = eff_begin; layer < eff_end; ++layer) {
                const std::string lp = base_prefix + "layers." + std::to_string(layer) + ".mlp.experts.";
                auto req = [&](const std::string& key, size_t expected_bytes) -> HostTensorView {
                    if (!weights.has_host(key)) {
                        throw std::runtime_error("Missing compressed-tensors expert tensor: " + key);
                    }
                    HostTensorView v = weights.host_view(key);
                    if (!v.valid() || v.bytes != expected_bytes) {
                        throw std::runtime_error("Invalid compressed-tensors expert tensor: " + key +
                            " (expected " + std::to_string(expected_bytes) + " B, got " +
                            std::to_string(v.bytes) + " B)");
                    }
                    return v;
                };
                auto copy_expert = [&](uint8_t* dst, size_t e) {
                    const std::string ep = lp + std::to_string(e) + ".";
                    const HostTensorView gw = req(ep + "gate_proj.weight_packed", gate_packed_bytes);
                    const HostTensorView gs = req(ep + "gate_proj.weight_scale", gate_scale_bytes);
                    const HostTensorView uw = req(ep + "up_proj.weight_packed", gate_packed_bytes);
                    const HostTensorView us = req(ep + "up_proj.weight_scale", gate_scale_bytes);
                    const HostTensorView dw = req(ep + "down_proj.weight_packed", geom_.dn_packed_bytes);
                    const HostTensorView ds = req(ep + "down_proj.weight_scale", dn_scale_bytes);
                    std::memcpy(dst + geom_.gu_packed_offset, gw.ptr, gate_packed_bytes);
                    std::memcpy(dst + geom_.gu_packed_offset + gate_packed_bytes, uw.ptr, gate_packed_bytes);
                    std::memcpy(dst + geom_.gu_absmax_offset, gs.ptr, gate_scale_bytes);
                    std::memcpy(dst + geom_.gu_absmax_offset + gate_scale_bytes, us.ptr, gate_scale_bytes);
                    std::memcpy(dst + geom_.dn_packed_offset, dw.ptr, geom_.dn_packed_bytes);
                    std::memcpy(dst + geom_.dn_absmax_offset, ds.ptr, dn_scale_bytes);
                };
                auto fill_ram = [&](size_t begin, size_t end) {
                    for (size_t e = begin; e < end; ++e) {
                        if (auto* dst = GetExpertPointer(layer, static_cast<int>(e))) {
                            copy_expert(dst, e);
                        }
                    }
                };
                if (s_fill_threads > 1) {
                    std::vector<std::thread> pool;
                    pool.reserve(static_cast<size_t>(s_fill_threads));
                    const size_t per = (experts + static_cast<size_t>(s_fill_threads) - 1) /
                                       static_cast<size_t>(s_fill_threads);
                    for (int t = 0; t < s_fill_threads; ++t) {
                        const size_t b = static_cast<size_t>(t) * per;
                        const size_t e = std::min(experts, b + per);
                        if (b < e) pool.emplace_back(fill_ram, b, e);
                    }
                    for (auto& th : pool) th.join();
                } else {
                    fill_ram(0, experts);
                }

                sycl::event stage_ev{};
                bool stage_pending = false;
                for (size_t e = 0; e < experts; ++e) {
                    if (GetExpertPointer(layer, static_cast<int>(e))) continue;
                    if (initial_gpu_owners_.empty()) throw std::logic_error("Missing Qwen4Exp compressed-tensors expert owner");
                    uint8_t* gpu = initial_gpu_owners_[static_cast<size_t>(layer) * experts + e];
                    if (!gpu) throw std::logic_error("Missing Qwen4Exp compressed-tensors initial GPU owner");
                    if (stage_pending) stage_ev.wait_and_throw();
                    copy_expert(staging, e);
                    stage_ev = Queue().memcpy(gpu, staging, geom_.slot_bytes);
                    stage_pending = true;
                }
                Queue().wait_and_throw();
                layer_nested_[layer].valid = true;
#ifdef _WIN32
                if (s_working_set_trim) {
                    moe_cache::TrimProcessWorkingSet();
                }
#endif
            }
            initial_gpu_owners_.clear();
            return true;
        }
        if (config_.is_mlx_affine) {
            const int eff_begin = config_.eff_layer_begin();
            const int eff_end = config_.eff_layer_end();
            const size_t experts = static_cast<size_t>(config_.num_experts_per_layer);
            const size_t gate_packed_bytes = geom_.gu_packed_bytes / 2;
            const size_t gate_scale_bytes = geom_.gu_absmax_bytes / 2;
            const size_t gate_bias_bytes = geom_.gu_biases_bytes / 2;
            const std::string base_prefix =
                weights.has_host("model.layers.0.mlp.switch_mlp.gate_proj.weight")
                    ? "model."
                    : weights.has_host("language_model.model.layers.0.mlp.switch_mlp.gate_proj.weight")
                        ? "language_model.model."
                        : weights.has_host("language_model.layers.0.mlp.switch_mlp.gate_proj.weight")
                            ? "language_model."
                            : "model.language_model.";
            static const bool s_mlx_prefetch = aila::env::read_flag("AILA_Q4E_HOST_ARENA_PREFETCH", true);
            static const size_t s_mlx_pf_chunk = static_cast<size_t>(std::clamp(
                aila::env::read_int("AILA_Q4E_HOST_ARENA_PREFETCH_CHUNK_KB", 1024), 64, 16384)) * 1024;
            static const int s_fill_threads =
                aila::config::ResolveArenaFillThreads(4, "AILA_Q4E_ARENA_FILL_THREADS");
#ifdef _WIN32
            static const bool s_working_set_trim =
                aila::env::read_flag("AILA_Q4E_ARENA_WORKING_SET_TRIM", true);
#endif
            arena_.WaitPendingDma();
            uint8_t* staging = arena_.LoadStagingPtr();
            for (int layer = eff_begin; layer < eff_end; ++layer) {
                const std::string p = base_prefix + "layers." + std::to_string(layer) + ".mlp.switch_mlp.";
                auto req = [&](const std::string& k, size_t expected_bytes) -> HostTensorView {
                    HostTensorView v = weights.host_view(k);
                    if (!v.valid() || v.bytes != expected_bytes) {
                        throw std::runtime_error("Invalid MLX switch_mlp tensor: " + k +
                            " (expected " + std::to_string(expected_bytes) + " B, got " +
                            std::to_string(v.bytes) + " B)");
                    }
                    return v;
                };
                const auto gw = req(p + "gate_proj.weight", experts * gate_packed_bytes);
                const auto gs = req(p + "gate_proj.scales", experts * gate_scale_bytes);
                const auto gb = req(p + "gate_proj.biases", experts * gate_bias_bytes);
                const auto uw = req(p + "up_proj.weight",   experts * gate_packed_bytes);
                const auto us = req(p + "up_proj.scales",   experts * gate_scale_bytes);
                const auto ub = req(p + "up_proj.biases",   experts * gate_bias_bytes);
                const auto dw = req(p + "down_proj.weight", experts * geom_.dn_packed_bytes);
                const auto ds = req(p + "down_proj.scales", experts * geom_.dn_absmax_bytes);
                const auto db = req(p + "down_proj.biases", experts * geom_.dn_biases_bytes);

                if (s_mlx_prefetch) {
                    moe_cache::PrefetchSourceRange(gw.ptr, gw.bytes, s_mlx_pf_chunk);
                    moe_cache::PrefetchSourceRange(gs.ptr, gs.bytes, s_mlx_pf_chunk);
                    moe_cache::PrefetchSourceRange(gb.ptr, gb.bytes, s_mlx_pf_chunk);
                    moe_cache::PrefetchSourceRange(uw.ptr, uw.bytes, s_mlx_pf_chunk);
                    moe_cache::PrefetchSourceRange(us.ptr, us.bytes, s_mlx_pf_chunk);
                    moe_cache::PrefetchSourceRange(ub.ptr, ub.bytes, s_mlx_pf_chunk);
                    moe_cache::PrefetchSourceRange(dw.ptr, dw.bytes, s_mlx_pf_chunk);
                    moe_cache::PrefetchSourceRange(ds.ptr, ds.bytes, s_mlx_pf_chunk);
                    moe_cache::PrefetchSourceRange(db.ptr, db.bytes, s_mlx_pf_chunk);
                }

                auto copy_expert = [&](uint8_t* dst, size_t e) {
                    std::memcpy(dst + geom_.gu_packed_offset,                     gw.ptr + e * gate_packed_bytes, gate_packed_bytes);
                    std::memcpy(dst + geom_.gu_packed_offset + gate_packed_bytes, uw.ptr + e * gate_packed_bytes, gate_packed_bytes);
                    std::memcpy(dst + geom_.gu_absmax_offset,                     gs.ptr + e * gate_scale_bytes,  gate_scale_bytes);
                    std::memcpy(dst + geom_.gu_absmax_offset + gate_scale_bytes,  us.ptr + e * gate_scale_bytes,  gate_scale_bytes);
                    std::memcpy(dst + geom_.gu_biases_offset,                     gb.ptr + e * gate_bias_bytes,   gate_bias_bytes);
                    std::memcpy(dst + geom_.gu_biases_offset + gate_bias_bytes,   ub.ptr + e * gate_bias_bytes,   gate_bias_bytes);
                    std::memcpy(dst + geom_.dn_packed_offset,                     dw.ptr + e * geom_.dn_packed_bytes, geom_.dn_packed_bytes);
                    std::memcpy(dst + geom_.dn_absmax_offset,                     ds.ptr + e * geom_.dn_absmax_bytes, geom_.dn_absmax_bytes);
                    std::memcpy(dst + geom_.dn_biases_offset,                     db.ptr + e * geom_.dn_biases_bytes, geom_.dn_biases_bytes);
                };

                auto fill_ram = [&](size_t begin, size_t end) {
                    for (size_t e = begin; e < end; ++e) {
                        if (auto* dst = GetExpertPointer(layer, static_cast<int>(e))) {
                            copy_expert(dst, e);
                        }
                    }
                };
                if (s_fill_threads > 1) {
                    std::vector<std::thread> pool;
                    pool.reserve(static_cast<size_t>(s_fill_threads));
                    const size_t per = (experts + static_cast<size_t>(s_fill_threads) - 1) / static_cast<size_t>(s_fill_threads);
                    for (int t = 0; t < s_fill_threads; ++t) {
                        const size_t b = static_cast<size_t>(t) * per;
                        const size_t e = std::min(experts, b + per);
                        if (b < e) pool.emplace_back(fill_ram, b, e);
                    }
                    for (auto& th : pool) th.join();
                } else {
                    fill_ram(0, experts);
                }

                sycl::event stage_ev{};
                bool stage_pending = false;
                for (size_t e = 0; e < experts; ++e) {
                    if (GetExpertPointer(layer, static_cast<int>(e))) continue;
                    if (initial_gpu_owners_.empty()) throw std::logic_error("Missing Qwen4Exp MLX expert owner");
                    uint8_t* gpu = initial_gpu_owners_[static_cast<size_t>(layer) * experts + e];
                    if (!gpu) throw std::logic_error("Missing Qwen4Exp MLX initial GPU owner");
                    if (stage_pending) stage_ev.wait_and_throw();
                    copy_expert(staging, e);
                    stage_ev = Queue().memcpy(gpu, staging, geom_.slot_bytes);
                    stage_pending = true;
                }
                Queue().wait_and_throw();
                layer_nested_[layer].valid = true;
#ifdef _WIN32
                if (s_working_set_trim) {
                    moe_cache::TrimProcessWorkingSet();
                }
#endif
            }
            initial_gpu_owners_.clear();
            return true;
        }
        const bool load_timing = aila::env::read_flag("AILA_Q4E_LOAD_TIMING", false);
        static const int s_read_threads = std::clamp(
            aila::env::read_int("AILA_Q4E_ARENA_READ_THREADS", 0), 0, 32);
        static const bool s_host_arena_prefetch =
            aila::env::read_flag("AILA_Q4E_HOST_ARENA_PREFETCH", true);
        static const bool s_prefetch_async =
            aila::env::read_flag("AILA_Q4E_HOST_ARENA_PREFETCH_ASYNC", true);
        static const size_t s_prefetch_chunk_bytes = static_cast<size_t>(std::clamp(
            aila::env::read_int("AILA_Q4E_HOST_ARENA_PREFETCH_CHUNK_KB", 1024), 64, 16384)) * 1024;
        static const int s_prefetch_lookahead = std::clamp(
            aila::env::read_int("AILA_Q4E_HOST_ARENA_PREFETCH_LOOKAHEAD", 1), 1, 2);
        const bool async_prefetch =
            s_prefetch_async && s_host_arena_prefetch && s_read_threads == 0;
        const auto& shard_paths = weights.shard_paths();
        std::unique_ptr<uint8_t[]> bounce;
        size_t bounce_bytes = 0;
        bool read_fallback_logged = false;
        auto read_range = [](const std::string& path, uint64_t offset, uint8_t* dst,
                             size_t bytes, int threads) -> bool {
            const auto filename = std::filesystem::u8path(path);
            std::vector<std::thread> pool;
            std::atomic<bool> ok{true};
            pool.reserve(static_cast<size_t>(threads));
            for (int t = 0; t < threads; ++t) {
                pool.emplace_back([&, t] {
                    const size_t per = (bytes + static_cast<size_t>(threads) - 1) /
                                       static_cast<size_t>(threads);
                    const size_t begin = std::min(bytes, per * static_cast<size_t>(t));
                    const size_t end = std::min(bytes, begin + per);
                    if (begin >= end) return;
                    std::ifstream input(filename, std::ios::binary);
                    input.seekg(static_cast<std::streamoff>(offset + begin));
                    if (!input.read(reinterpret_cast<char*>(dst + begin),
                                    static_cast<std::streamsize>(end - begin))) {
                        ok = false;
                    }
                });
            }
            for (auto& th : pool) th.join();
            return ok.load();
        };
        auto resolve_layer_refs = [&](int target, Bnb4BitHostWeightRef& gu,
                                      Bnb4BitHostWeightRef& dn) {
            const std::string bnb_prefix =
                weights.has_host("model.language_model.layers." + std::to_string(target) + ".mlp.experts.gate_up_proj.weight")
                    ? "model.language_model."
                    : (weights.has_host("model.layers." + std::to_string(target) + ".mlp.experts.gate_up_proj.weight")
                           ? "model."
                           : (weights.has_host("language_model.model.layers." + std::to_string(target) + ".mlp.experts.gate_up_proj.weight")
                                  ? "language_model.model."
                                  : "model.language_model."));
            const auto prefix = bnb_prefix + "layers." + std::to_string(target) + ".mlp.experts.";
            auto load = [&](const std::string& base, Bnb4BitHostWeightRef& ref, int hint) {
                const std::string name = weights.has_host(base) ? base : base + ".weight";
                std::string detail;
                if (!LoadBnb4BitHostRef(weights, name, ref, &detail, hint)) throw std::runtime_error(detail);
            };
            load(prefix + "gate_up_proj", gu, config_.hidden_size);
            load(prefix + "down_proj", dn, config_.moe_intermediate_size);
        };
        const int eff_begin = config_.eff_layer_begin();
        const int eff_end = config_.eff_layer_end();
        HostArenaLayerTiming load_timing_state{};
        load_timing_state.layer_begin = eff_begin;
        load_timing_state.layer_end = eff_end;
        std::thread pf_thread, pf_thread2;
        Bnb4BitHostWeightRef pf_gu{}, pf_dn{};
        int pf_target = -1, pf_target2 = -1;
        int pf_next_target = Qwen4ExpArenaInitialPrefetchTarget(eff_begin);
        struct PfThreadGuard {
            std::thread& thread;
            std::thread& thread2;
            ~PfThreadGuard() {
                if (thread.joinable()) thread.join();
                if (thread2.joinable()) thread2.join();
            }
        } pf_guard{pf_thread, pf_thread2};
        double pf_inline_ms = 0.0, pf_issue_ms = 0.0, pf_join_ms = 0.0;
        auto pf_join_thread = [&](std::thread& thread) {
            if (!thread.joinable()) return;
            const auto join_t0 = load_timing ? std::chrono::steady_clock::now()
                                             : std::chrono::steady_clock::time_point{};
            thread.join();
            if (load_timing) {
                pf_join_ms += std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - join_t0).count();
            }
        };
        auto pf_launch = [&](std::thread& thread, const Bnb4BitHostWeightRef& gu_ref,
                             const Bnb4BitHostWeightRef& dn_ref) {
            const uint8_t* p0 = gu_ref.packed_weight.ptr; const size_t n0 = gu_ref.packed_weight.bytes;
            const uint8_t* p1 = gu_ref.absmax.ptr;        const size_t n1 = gu_ref.absmax.bytes;
            const uint8_t* p2 = dn_ref.packed_weight.ptr; const size_t n2 = dn_ref.packed_weight.bytes;
            const uint8_t* p3 = dn_ref.absmax.ptr;        const size_t n3 = dn_ref.absmax.bytes;
            const size_t chunk = s_prefetch_chunk_bytes;
            const auto issue_t0 = load_timing ? std::chrono::steady_clock::now()
                                              : std::chrono::steady_clock::time_point{};
            thread = std::thread([p0, n0, p1, n1, p2, n2, p3, n3, chunk] {
                moe_cache::PrefetchSourceRange(p0, n0, chunk);
                moe_cache::PrefetchSourceRange(p1, n1, chunk);
                moe_cache::PrefetchSourceRange(p2, n2, chunk);
                moe_cache::PrefetchSourceRange(p3, n3, chunk);
            });
            if (load_timing) {
                pf_issue_ms += std::chrono::duration<double, std::milli>(
                                   std::chrono::steady_clock::now() - issue_t0).count();
            }
        };
        for (int layer = eff_begin; layer < eff_end; ++layer) {
            const auto layer_t0 = std::chrono::steady_clock::now();
            Bnb4BitHostWeightRef gu, dn;
            resolve_layer_refs(layer, gu, dn);
            const auto ref_done = std::chrono::steady_clock::now();
            if (pf_target == layer) { pf_join_thread(pf_thread); pf_target = -1; }
            if (pf_target2 == layer) { pf_join_thread(pf_thread2); pf_target2 = -1; }
            Bnb4BitHostWeightRef gu_src = gu;
            Bnb4BitHostWeightRef dn_src = dn;
            bool mmap_sources = true;
            if (s_read_threads > 0) {
                const size_t need = gu.packed_weight.bytes + gu.absmax.bytes +
                                    dn.packed_weight.bytes + dn.absmax.bytes;
                if (!bounce || bounce_bytes < need) {
                    bounce.reset(new uint8_t[need]);
                    bounce_bytes = need;
                }
                std::array<HostTensorView*, 4> views{
                    {&gu_src.packed_weight, &gu_src.absmax,
                     &dn_src.packed_weight, &dn_src.absmax}};
                size_t cursor = 0;
                bool read_ok = true;
                for (auto* view : views) {
                    const FileSpan& span = view->file_span;
                    if (!span.valid() ||
                        span.shard_id >= static_cast<int>(shard_paths.size()) ||
                        span.bytes < view->bytes ||
                        !read_range(shard_paths[static_cast<size_t>(span.shard_id)],
                                    span.absolute_offset, bounce.get() + cursor, view->bytes,
                                    s_read_threads)) {
                        read_ok = false;
                        break;
                    }
                    view->ptr = bounce.get() + cursor;
                    cursor += view->bytes;
                }
                if (!read_ok) {
                    gu_src = gu;
                    dn_src = dn;
                    if (!read_fallback_logged) {
                        AILA_LOG_WARN("[Q4E ArenaRead] explicit read failed; falling back to mmap path");
                        read_fallback_logged = true;
                    }
                } else {
                    mmap_sources = false;
                    if (load_timing) {
                        load_timing_state.read_ms += std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - ref_done).count();
                        if (layer + 1 == eff_end) {
                            AILA_LOG_WARN("[Q4E LoadTiming] explicit reads layers=[%d,%d): %.1f s total",
                                          eff_begin, eff_end,
                                          load_timing_state.read_ms / 1000.0);
                        }
                    }
                }
            }
            if (s_host_arena_prefetch && mmap_sources && !async_prefetch) {
                const auto pfv_t0 = std::chrono::steady_clock::now();
                moe_cache::PrefetchSourceRange(gu_src.packed_weight.ptr, gu_src.packed_weight.bytes,
                                               s_prefetch_chunk_bytes);
                moe_cache::PrefetchSourceRange(gu_src.absmax.ptr, gu_src.absmax.bytes,
                                               s_prefetch_chunk_bytes);
                moe_cache::PrefetchSourceRange(dn_src.packed_weight.ptr, dn_src.packed_weight.bytes,
                                               s_prefetch_chunk_bytes);
                moe_cache::PrefetchSourceRange(dn_src.absmax.ptr, dn_src.absmax.bytes,
                                               s_prefetch_chunk_bytes);
                if (load_timing) {
                    load_timing_state.pfv_ms += std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - pfv_t0).count();
                    if (layer + 1 == eff_end) {
                        AILA_LOG_WARN("[Q4E LoadTiming] host arena prefetch (PFV) layers=[%d,%d): %.1f s total",
                                      eff_begin, eff_end,
                                      load_timing_state.pfv_ms / 1000.0);
                    }
                }
            }
            if (async_prefetch) {
                if (layer == eff_begin && mmap_sources) {
                    const auto pfv_t0 = std::chrono::steady_clock::now();
                    moe_cache::PrefetchSourceRange(gu_src.packed_weight.ptr, gu_src.packed_weight.bytes,
                                                   s_prefetch_chunk_bytes);
                    moe_cache::PrefetchSourceRange(gu_src.absmax.ptr, gu_src.absmax.bytes,
                                                   s_prefetch_chunk_bytes);
                    moe_cache::PrefetchSourceRange(dn_src.packed_weight.ptr, dn_src.packed_weight.bytes,
                                                   s_prefetch_chunk_bytes);
                    moe_cache::PrefetchSourceRange(dn_src.absmax.ptr, dn_src.absmax.bytes,
                                                   s_prefetch_chunk_bytes);
                    if (load_timing) {
                        pf_inline_ms += std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - pfv_t0).count();
                    }
                }
                if (mmap_sources) {
                    const int window_end = std::min(eff_end - 1,
                                                    layer + s_prefetch_lookahead);
                    while (pf_next_target <= window_end) {
                        if (pf_target < 0) {
                            resolve_layer_refs(pf_next_target, pf_gu, pf_dn);
                            pf_launch(pf_thread, pf_gu, pf_dn);
                            pf_target = pf_next_target;
                        } else if (pf_target2 < 0) {
                            resolve_layer_refs(pf_next_target, pf_gu, pf_dn);
                            pf_launch(pf_thread2, pf_gu, pf_dn);
                            pf_target2 = pf_next_target;
                        } else {
                            break;
                        }
                        ++pf_next_target;
                    }
                }
            }
            static const int s_prefetch_threads = std::clamp(
                aila::env::read_int("AILA_Q4E_ARENA_FILL_PREFETCH", 0), 0, 16);
            const auto prefetch_t0 = std::chrono::steady_clock::now();
            if (s_prefetch_threads > 0 && s_read_threads == 0) {
                auto touch_range = [](const uint8_t* p, size_t bytes) {
                    volatile uint8_t sink = 0;
                    for (size_t off = 0; off < bytes; off += 4096) {
                        sink ^= p[off];
                    }
                    (void)sink;
                };
                const std::array<std::pair<const uint8_t*, size_t>, 4> ranges{{
                    {gu.packed_weight.ptr, gu.packed_weight.bytes},
                    {gu.absmax.ptr, gu.absmax.bytes},
                    {dn.packed_weight.ptr, dn.packed_weight.bytes},
                    {dn.absmax.ptr, dn.absmax.bytes}}};
                std::vector<std::thread> warm;
                warm.reserve(static_cast<size_t>(s_prefetch_threads));
                for (int t = 0; t < s_prefetch_threads; ++t) {
                    warm.emplace_back([&, t] {
                        for (const auto& range : ranges) {
                            const size_t per =
                                (range.second + s_prefetch_threads - 1) / s_prefetch_threads;
                            const size_t begin = std::min(range.second, per * t);
                            const size_t end = std::min(range.second, begin + per);
                            if (begin < end) touch_range(range.first + begin, end - begin);
                        }
                    });
                }
                for (auto& th : warm) th.join();
            }
            if (load_timing && s_prefetch_threads > 0) {
                load_timing_state.prefetch_ms += std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - prefetch_t0).count();
                if (layer + 1 == eff_end) {
                    AILA_LOG_WARN("[Q4E LoadTiming] source prefetch (%d threads) layers=[%d,%d): %.1f s total",
                                  s_prefetch_threads, eff_begin, eff_end,
                                  load_timing_state.prefetch_ms / 1000.0);
                }
            }
            LoadLayerDirect(layer, gu_src, dn_src, load_timing ? &load_timing_state : nullptr);
            if (load_timing && (layer % 8 == 0 || layer + 1 == eff_end)) {
                const auto now = std::chrono::steady_clock::now();
                AILA_LOG_WARN("[Q4E LoadTiming] arena layer %d: total %.3f s (weight refs %.3f s, copy+upload %.3f s)",
                              layer,
                              std::chrono::duration<double>(now - layer_t0).count(),
                              std::chrono::duration<double>(ref_done - layer_t0).count(),
                              std::chrono::duration<double>(now - ref_done).count());
            }
        }
        pf_join_thread(pf_thread);
        pf_join_thread(pf_thread2);
        if (load_timing && async_prefetch) {
            AILA_LOG_WARN("[Q4E LoadTiming] host arena prefetch (PFV async chunk %zu KiB) layers=[%d,%d): inline %.1f s, issue %.1f s, join %.1f s total, lookahead %d",
                          s_prefetch_chunk_bytes / 1024, eff_begin, eff_end,
                          pf_inline_ms / 1000.0, pf_issue_ms / 1000.0,
                          pf_join_ms / 1000.0, s_prefetch_lookahead);
        }
        Queue().wait_and_throw();
        initial_gpu_owners_.clear();
        return true;
    } catch (const std::exception& e) {
        if (error) *error = e.what();
        return false;
    }
}

void Qwen4ExpHostArena::ExchangeOwner(int layer, int incoming, int outgoing) {
    arena_.ExchangeOwner(layer, incoming, outgoing);
}

ops::MoeExpertSlotHost Qwen4ExpHostArena::GetExpertSlotHost(int layer, int expert) const noexcept {
    ops::MoeExpertSlotHost s{};
    const auto* p = GetExpertPointer(layer, expert);
    if (!p) return s;
    if (geom_.is_awq_g128) {
        s.gate_up_packed = p + geom_.gu_packed_offset;
        s.down_packed = p + geom_.dn_packed_offset;
        s.gate_up_nested.codes = p + geom_.gu_absmax_offset;
        s.gate_up_nested.blocksize = ops::kMoeAwqG128SentinelBlocksize;
        s.down_nested.codes = p + geom_.dn_absmax_offset;
        s.down_nested.blocksize = ops::kMoeAwqG128SentinelBlocksize;
        return s;
    }
    if (geom_.is_mlx_affine) {
        s.gate_up_packed = p + geom_.gu_packed_offset;
        s.down_packed = p + geom_.dn_packed_offset;
        s.gate_up_nested.codes = p + geom_.gu_absmax_offset;
        s.gate_up_nested.nested_absmax = reinterpret_cast<const float*>(p + geom_.gu_biases_offset);
        s.gate_up_nested.blocksize = ops::kMoeMlx4SentinelBlocksize;
        s.down_nested.codes = p + geom_.dn_absmax_offset;
        s.down_nested.nested_absmax = reinterpret_cast<const float*>(p + geom_.dn_biases_offset);
        s.down_nested.blocksize = ops::kMoeMlx4SentinelBlocksize;
        return s;
    }
    const auto& m = layer_nested_[layer];
    if (!m.valid) return s;
    s.gate_up_packed = p + geom_.gu_packed_offset;
    s.down_packed = p + geom_.dn_packed_offset;
    s.gate_up_nested.codes = p + geom_.gu_absmax_offset;
    s.down_nested.codes = p + geom_.dn_absmax_offset;
    s.gate_up_nested.nested_absmax = m.gu_nested_absmax.data() + size_t(expert) * geom_.gu_absmax_count / 256;
    s.down_nested.nested_absmax = m.dn_nested_absmax.data() + size_t(expert) * geom_.dn_absmax_count / 256;
    s.gate_up_nested.nested_quant_map = m.gu_nested_quant_map.data();
    s.down_nested.nested_quant_map = m.dn_nested_quant_map.data();
    s.gate_up_nested.offset = m.gu_nested_offset;
    s.down_nested.offset = m.dn_nested_offset;
    s.gate_up_nested.blocksize = s.down_nested.blocksize = 256;
    return s;
}
} // namespace aila
