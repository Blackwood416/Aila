#include "models/qwen4_exp/Qwen4ExpAdaptiveCache.hpp"
#include "models/qwen4_exp/Qwen4ExpExpertExecutor.hpp"
#include "base/EnvUtils.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <stdexcept>
#include <utility>

namespace aila {
namespace moe_cache = aila::memory::moe_cache;

namespace {
uint64_t work_time_ns() {
    static const bool enabled = env::read_flag("AILA_Q4E_WORK_SUMMARY", false);
    return enabled ? uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count()) : 0;
}

ops::MoeExpertSlotDev make_slot(const uint8_t* base, const ExpertSlotGeometry& g,
                                int expert, const LayerNestedMetadata* m) {
    ops::MoeExpertSlotDev d{};
    if (!base) return d;
    if (g.is_awq_g128) {
        d.gate_up_packed = base + g.gu_packed_offset;
        d.down_packed = base + g.dn_packed_offset;
        d.gate_up_nested.codes = base + g.gu_absmax_offset;
        d.gate_up_nested.blocksize = ops::kMoeAwqG128SentinelBlocksize;
        d.down_nested.codes = base + g.dn_absmax_offset;
        d.down_nested.blocksize = ops::kMoeAwqG128SentinelBlocksize;
        return d;
    }
    if (g.is_mlx_affine) {
        d.gate_up_packed = base + g.gu_packed_offset;
        d.down_packed = base + g.dn_packed_offset;
        d.gate_up_nested.codes = base + g.gu_absmax_offset;
        d.gate_up_nested.nested_absmax = reinterpret_cast<const float*>(base + g.gu_biases_offset);
        d.gate_up_nested.blocksize = ops::kMoeMlx4SentinelBlocksize;
        d.down_nested.codes = base + g.dn_absmax_offset;
        d.down_nested.nested_absmax = reinterpret_cast<const float*>(base + g.dn_biases_offset);
        d.down_nested.blocksize = ops::kMoeMlx4SentinelBlocksize;
        return d;
    }
    d.gate_up_packed = base + g.gu_packed_offset;
    d.down_packed = base + g.dn_packed_offset;
    d.gate_up_nested.codes = base + g.gu_absmax_offset;
    d.down_nested.codes = base + g.dn_absmax_offset;
    if (!m) return d;
    if (!m->valid || expert < 0 || !m->gu_nested_absmax_dev || !m->dn_nested_absmax_dev ||
        !m->gu_nested_quant_map_dev || !m->dn_nested_quant_map_dev ||
        m->gu_nested_blocksize != 256 || m->dn_nested_blocksize != 256 ||
        (size_t(expert) + 1) * g.gu_absmax_count / 256 > m->gu_nested_absmax.size() ||
        (size_t(expert) + 1) * g.dn_absmax_count / 256 > m->dn_nested_absmax.size()) {
        throw std::logic_error("Qwen4Exp GPU descriptor requires this expert's device nested metadata");
    }
    d.gate_up_nested.nested_absmax = m->gu_nested_absmax_dev + size_t(expert) * g.gu_absmax_count / 256;
    d.down_nested.nested_absmax = m->dn_nested_absmax_dev + size_t(expert) * g.dn_absmax_count / 256;
    d.gate_up_nested.nested_quant_map = m->gu_nested_quant_map_dev;
    d.down_nested.nested_quant_map = m->dn_nested_quant_map_dev;
    d.gate_up_nested.offset = m->gu_nested_offset;
    d.down_nested.offset = m->dn_nested_offset;
    d.gate_up_nested.blocksize = d.down_nested.blocksize = 256;
    return d;
}

aurex::MoeMlx4SlotDesc make_mlx4_slot(const uint8_t* base, const ExpertSlotGeometry& g) noexcept {
    aurex::MoeMlx4SlotDesc d{};
    if (!base || !g.is_mlx_affine) return d;
    d.gate_up_weight = reinterpret_cast<const uint32_t*>(base + g.gu_packed_offset);
    d.gate_up_scales = reinterpret_cast<const bf16*>(base + g.gu_absmax_offset);
    d.gate_up_biases = reinterpret_cast<const bf16*>(base + g.gu_biases_offset);
    d.down_weight    = reinterpret_cast<const uint32_t*>(base + g.dn_packed_offset);
    d.down_scales    = reinterpret_cast<const bf16*>(base + g.dn_absmax_offset);
    d.down_biases    = reinterpret_cast<const bf16*>(base + g.dn_biases_offset);
    return d;
}

aurex::MoeAwqG128SlotDesc make_awq_slot(const uint8_t* base, const ExpertSlotGeometry& g) noexcept {
    aurex::MoeAwqG128SlotDesc d{};
    if (!base || !g.is_awq_g128) return d;
    d.gate_up_weight = reinterpret_cast<const uint32_t*>(base + g.gu_packed_offset);
    d.gate_up_scales = reinterpret_cast<const bf16*>(base + g.gu_absmax_offset);
    d.down_weight    = reinterpret_cast<const uint32_t*>(base + g.dn_packed_offset);
    d.down_scales    = reinterpret_cast<const bf16*>(base + g.dn_absmax_offset);
    return d;
}
} // namespace

Qwen4ExpAdaptiveCache::~Qwen4ExpAdaptiveCache() {
    Release();
}

Qwen4ExpAdaptiveCache::Qwen4ExpAdaptiveCache(Qwen4ExpAdaptiveCache&& other) noexcept
    : config_(other.config_),
      geom_(other.geom_),
      num_slots_(std::exchange(other.num_slots_, 0)),
      total_experts_(std::exchange(other.total_experts_, 0)),
      ctx_(std::exchange(other.ctx_, nullptr)),
      standalone_queue_(std::move(other.standalone_queue_)),
      dev_pool_(std::move(other.dev_pool_)),
      residency_(std::move(other.residency_)),
      stats_(other.stats_) {
    for (int i = 0; i < AdaptiveCacheConfig::kMaxStagingBanks; ++i) {
        staging_dev_[i] = std::exchange(other.staging_dev_[i], nullptr);
        staging_host_[i] = std::exchange(other.staging_host_[i], nullptr);
        staging_experts_[i] = other.staging_experts_[i];
        staging_copy_[i] = other.staging_copy_[i];
        staging_reader_[i] = other.staging_reader_[i];
        staging_pending_[i] = std::exchange(other.staging_pending_[i], false);
        staging_read_[i] = std::exchange(other.staging_read_[i], false);
    }
    resident_ready_ = other.resident_ready_;
    resident_reader_ = other.resident_reader_;
    resident_pending_ = std::exchange(other.resident_pending_, false);
    resident_read_ = std::exchange(other.resident_read_, false);
    swap_in_flight_ = std::exchange(other.swap_in_flight_, false);
    swap_d2h_count_ = std::exchange(other.swap_d2h_count_, 0);
    swap_d2h_ev_ = other.swap_d2h_ev_;
    swap_d2h_dsts_ = other.swap_d2h_dsts_;
    swap_pending_arena_ = std::exchange(other.swap_pending_arena_, nullptr);
    swap_pending_plans_ = std::move(other.swap_pending_plans_);
}

Qwen4ExpAdaptiveCache& Qwen4ExpAdaptiveCache::operator=(Qwen4ExpAdaptiveCache&& other) noexcept {
    if (this != &other) {
        Release();
        config_ = other.config_;
        geom_ = other.geom_;
        num_slots_ = std::exchange(other.num_slots_, 0);
        total_experts_ = std::exchange(other.total_experts_, 0);
        ctx_ = std::exchange(other.ctx_, nullptr);
        standalone_queue_ = std::move(other.standalone_queue_);
        dev_pool_ = std::move(other.dev_pool_);
        residency_ = std::move(other.residency_);
        for (int i = 0; i < AdaptiveCacheConfig::kMaxStagingBanks; ++i) {
            staging_dev_[i] = std::exchange(other.staging_dev_[i], nullptr);
            staging_host_[i] = std::exchange(other.staging_host_[i], nullptr);
            staging_experts_[i] = other.staging_experts_[i];
            staging_copy_[i] = other.staging_copy_[i];
            staging_reader_[i] = other.staging_reader_[i];
            staging_pending_[i] = std::exchange(other.staging_pending_[i], false);
            staging_read_[i] = std::exchange(other.staging_read_[i], false);
        }
        resident_ready_ = other.resident_ready_;
        resident_reader_ = other.resident_reader_;
        resident_pending_ = std::exchange(other.resident_pending_, false);
        resident_read_ = std::exchange(other.resident_read_, false);
        swap_in_flight_ = std::exchange(other.swap_in_flight_, false);
        swap_d2h_count_ = std::exchange(other.swap_d2h_count_, 0);
        swap_d2h_ev_ = other.swap_d2h_ev_;
        swap_d2h_dsts_ = other.swap_d2h_dsts_;
        swap_pending_arena_ = std::exchange(other.swap_pending_arena_, nullptr);
        swap_pending_plans_ = std::move(other.swap_pending_plans_);
        stats_ = other.stats_;
    }
    return *this;
}

void Qwen4ExpAdaptiveCache::InitGeometry() {
    const int gu_rows = 2 * config_.moe_intermediate_size;
    const int scale_groups = config_.is_awq_g128 ? 128 : config_.blocksize;
    geom_.gu_packed_bytes = static_cast<size_t>(gu_rows) * (config_.hidden_size / 2);
    geom_.gu_absmax_count = static_cast<size_t>(gu_rows) * (config_.hidden_size / scale_groups);

    const int dn_rows = config_.hidden_size;
    geom_.dn_packed_bytes = static_cast<size_t>(dn_rows) * (config_.moe_intermediate_size / 2);
    geom_.dn_absmax_count = static_cast<size_t>(dn_rows) * (config_.moe_intermediate_size / scale_groups);

    geom_.is_mlx_affine = config_.is_mlx_affine;
    geom_.is_awq_g128 = config_.is_awq_g128;
    if (config_.is_awq_g128) {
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
    } else if (config_.is_mlx_affine) {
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
        geom_.gu_absmax_bytes = geom_.gu_absmax_count * (config_.compact_nested ? sizeof(uint8_t) : sizeof(float));
        geom_.gu_biases_bytes = 0;
        geom_.dn_absmax_bytes = geom_.dn_absmax_count * (config_.compact_nested ? sizeof(uint8_t) : sizeof(float));
        geom_.dn_biases_bytes = 0;
        geom_.compact_nested = config_.compact_nested;

        geom_.gu_packed_offset = 0;
        geom_.gu_absmax_offset = geom_.gu_packed_bytes;
        geom_.gu_biases_offset = geom_.gu_absmax_offset + geom_.gu_absmax_bytes;
        geom_.dn_packed_offset = geom_.gu_absmax_offset + geom_.gu_absmax_bytes;
        geom_.dn_absmax_offset = geom_.dn_packed_offset + geom_.dn_packed_bytes;
        geom_.dn_biases_offset = geom_.dn_absmax_offset + geom_.dn_absmax_bytes;
        geom_.slot_bytes = geom_.dn_absmax_offset + geom_.dn_absmax_bytes;
    }
}

bool Qwen4ExpAdaptiveCache::Allocate(Context& ctx, const AdaptiveCacheConfig& cfg,
                                     std::string* error_message) {
    return AllocateImpl(&ctx, nullptr, cfg, error_message);
}

bool Qwen4ExpAdaptiveCache::Allocate(sycl::queue& q, const AdaptiveCacheConfig& cfg,
                                     std::string* error_message) {
    return AllocateImpl(nullptr, &q, cfg, error_message);
}

bool Qwen4ExpAdaptiveCache::AllocateImpl(Context* ctx, sycl::queue* standalone_q,
                                         const AdaptiveCacheConfig& cfg,
                                         std::string* error_message) {
    Release();
    ctx_ = ctx;
    if (!ctx_ && standalone_q) {
        standalone_queue_ = std::make_unique<sycl::queue>(*standalone_q);
    }
    config_ = cfg;
    config_.staging_banks = std::clamp(
        env::read_int("AILA_Q4E_PREFILL_STAGING_BANKS", config_.staging_banks),
        2, AdaptiveCacheConfig::kMaxStagingBanks);
    if (cfg.num_layers <= 0 || cfg.num_experts_per_layer <= 0 || cfg.hidden_size <= 0 ||
        cfg.moe_intermediate_size <= 0 || cfg.blocksize != 64 || (!cfg.compact_nested && !cfg.is_mlx_affine) ||
        (cfg.is_awq_g128 && (!cfg.is_mlx_affine || (cfg.hidden_size % 128) != 0 ||
                             (cfg.moe_intermediate_size % 128) != 0)) ||
        cfg.hidden_size % 64 || cfg.moe_intermediate_size % 64 || cfg.staging_slots_per_buffer < 1 ||
        cfg.staging_slots_per_buffer > AdaptiveCacheConfig::kMaxStagingSlots ||
        cfg.num_gpu_slots > cfg.num_layers * cfg.num_experts_per_layer) {
        if (error_message) *error_message = "Invalid Qwen4Exp adaptive cache geometry";
        Release();
        return false;
    }
    InitGeometry();

    const int stage_layers = std::max(1, config_.eff_layer_end() - config_.eff_layer_begin());
    num_slots_ = std::min(config_.num_gpu_slots, stage_layers * config_.num_experts_per_layer);
    total_experts_ = static_cast<size_t>(config_.num_layers) * static_cast<size_t>(config_.num_experts_per_layer);

    if (num_slots_ <= 0 || total_experts_ == 0 || geom_.slot_bytes == 0) {
        if (error_message) *error_message = "Qwen4ExpAdaptiveCache: invalid slot count or geometry configuration";
        Release();
        return false;
    }

    moe_cache::DeviceSlotPool::Config pcfg{};
    pcfg.num_slots = num_slots_;
    pcfg.slot_bytes = geom_.slot_bytes;
    pcfg.total_experts = total_experts_;
    pcfg.max_chunk_bytes = 1024ULL * 1024 * 1024;
    const bool pool_ok = ctx_
        ? dev_pool_.Allocate(*ctx_, pcfg, error_message)
        : dev_pool_.Allocate(*standalone_queue_, pcfg, error_message);
    if (!pool_ok) {
        Release();
        return false;
    }

    const size_t staging_bytes = static_cast<size_t>(config_.staging_slots_per_buffer) * geom_.slot_bytes;
    try {
        for (int b = 0; b < config_.staging_banks; ++b) {
            staging_dev_[b] = ctx_
                ? static_cast<uint8_t*>(ctx_->alloc_device(staging_bytes))
                : sycl::malloc_device<uint8_t>(staging_bytes, *standalone_queue_);
            staging_host_[b] = ctx_
                ? static_cast<uint8_t*>(ctx_->alloc_host(staging_bytes))
                : sycl::malloc_host<uint8_t>(staging_bytes, *standalone_queue_);
            if (!staging_dev_[b] || !staging_host_[b]) {
                if (error_message) *error_message = "Qwen4ExpAdaptiveCache: staging allocation returned nullptr";
                Release();
                return false;
            }
            if (ctx_) {
                std::memset(staging_host_[b], 0, staging_bytes);
            }
        }
    } catch (const std::exception& e) {
        if (error_message) {
            *error_message = std::string("Qwen4ExpAdaptiveCache: staging allocation failed: ") + e.what();
        }
        Release();
        return false;
    }

    moe_cache::ResidencyTable::Config rcfg{};
    rcfg.num_layers = config_.num_layers;
    rcfg.num_experts_per_layer = config_.num_experts_per_layer;
    rcfg.layer_begin = config_.layer_begin;
    rcfg.layer_end = config_.layer_end;
    rcfg.num_gpu_slots = num_slots_;
    rcfg.policy.hysteresis_threshold = config_.hysteresis_threshold;
    rcfg.policy.candidate_min_usage = config_.candidate_min_usage;
    rcfg.policy.decay_factor = config_.decay_factor;
    residency_.Reset(rcfg);
    return true;
}

void Qwen4ExpAdaptiveCache::Release() noexcept {
    residency_.BumpGenerations();
    for (int i = 0; i < AdaptiveCacheConfig::kMaxStagingBanks; ++i) {
        if (staging_pending_[i]) { try { staging_copy_[i].wait_and_throw(); } catch (...) {} }
        if (staging_read_[i]) { try { staging_reader_[i].wait_and_throw(); } catch (...) {} }
        staging_pending_[i] = staging_read_[i] = false;
    }
    try { CompletePendingSwaps(); } catch (...) {}
    if (resident_pending_) { try { resident_ready_.wait_and_throw(); } catch (...) {} }
    if (resident_read_) { try { resident_reader_.wait_and_throw(); } catch (...) {} }
    resident_pending_ = resident_read_ = swap_in_flight_ = false;
    swap_d2h_count_ = 0;
    swap_d2h_ev_ = {};
    swap_pending_arena_ = nullptr;
    swap_pending_plans_.clear();

    for (int i = 0; i < AdaptiveCacheConfig::kMaxStagingBanks; ++i) {
        if (staging_host_[i]) {
            try {
                if (ctx_) ctx_->free_host(staging_host_[i]);
                else if (standalone_queue_) sycl::free(staging_host_[i], *standalone_queue_);
            } catch (...) {}
            staging_host_[i] = nullptr;
        }
    }
    if (ctx_) {
        try { ctx_->synchronize(); } catch (...) {}
        for (int i = 0; i < AdaptiveCacheConfig::kMaxStagingBanks; ++i) {
            if (staging_dev_[i]) {
                try { ctx_->free_device(staging_dev_[i]); } catch (...) {}
                staging_dev_[i] = nullptr;
            }
        }
    } else if (standalone_queue_) {
        try { standalone_queue_->wait(); } catch (...) {}
        for (int i = 0; i < AdaptiveCacheConfig::kMaxStagingBanks; ++i) {
            if (staging_dev_[i]) {
                try { sycl::free(staging_dev_[i], *standalone_queue_); } catch (...) {}
                staging_dev_[i] = nullptr;
            }
        }
    }

    dev_pool_.Release();
    residency_.Clear();
    ctx_ = nullptr;
    standalone_queue_.reset();
    num_slots_ = 0;
    total_experts_ = 0;
}

ops::MoeExpertSlotDev Qwen4ExpAdaptiveCache::GetResidentSlotDev(
    int slot, const LayerNestedMetadata* nested) const {
    return make_slot(GetSlotDevicePtr(slot), geom_, GetResidentEntry(slot).expert_id, nested);
}

ops::MoeExpertSlotDev Qwen4ExpAdaptiveCache::GetStagingSlotDev(
    int pp, int slot, const LayerNestedMetadata* nested) const {
    if (slot < 0 || slot >= config_.staging_slots_per_buffer) return {};
    const int bank = (pp % config_.staging_banks + config_.staging_banks) % config_.staging_banks;
    return make_slot(GetStagingSlotDevicePtr(bank, slot), geom_, staging_experts_[bank][slot], nested);
}

aurex::MoeMlx4SlotDesc Qwen4ExpAdaptiveCache::GetResidentMlx4SlotDesc(int slot_id) const noexcept {
    return make_mlx4_slot(GetSlotDevicePtr(slot_id), geom_);
}

aurex::MoeMlx4SlotDesc Qwen4ExpAdaptiveCache::GetStagingMlx4SlotDesc(int pp, int slot) const noexcept {
    if (slot < 0 || slot >= config_.staging_slots_per_buffer) return {};
    const int bank = (pp % config_.staging_banks + config_.staging_banks) % config_.staging_banks;
    return make_mlx4_slot(GetStagingSlotDevicePtr(bank, slot), geom_);
}

aurex::MoeAwqG128SlotDesc Qwen4ExpAdaptiveCache::GetResidentAwqSlotDesc(int slot_id) const noexcept {
    return make_awq_slot(GetSlotDevicePtr(slot_id), geom_);
}

aurex::MoeAwqG128SlotDesc Qwen4ExpAdaptiveCache::GetStagingAwqSlotDesc(int pp, int slot) const noexcept {
    if (slot < 0 || slot >= config_.staging_slots_per_buffer) return {};
    const int bank = (pp % config_.staging_banks + config_.staging_banks) % config_.staging_banks;
    return make_awq_slot(GetStagingSlotDevicePtr(bank, slot), geom_);
}

std::vector<uint8_t*> Qwen4ExpAdaptiveCache::InitializeResidency(
    const std::vector<std::pair<int, int>>* profile) {
    if (!IsAllocated()) throw std::logic_error("Adaptive cache is not allocated");

    std::vector<moe_cache::ResidencyTable::RankedKey> ranked;
    bool strict = false;
    if (profile) {
        strict = true;
        ranked.reserve(profile->size());
        for (const auto& key : *profile) {
            ranked.push_back(moe_cache::ResidencyTable::RankedKey{key.first, key.second, 0.0f});
        }
    } else if (config_.num_layers == 48 && config_.num_experts_per_layer == 512) {
        ranked.reserve(static_cast<size_t>(kDefaultHotExpertsPerLayer) * 48 +
                       static_cast<size_t>(kDefaultHotExperts512OverflowCount));
        for (int r = 0; r < kDefaultHotExpertsPerLayer; ++r) {
            const float rank_prior = static_cast<float>(kDefaultHotExpertsPerLayer - r) * 0.001f;
            for (int l = 0; l < 48; ++l) {
                ranked.push_back(moe_cache::ResidencyTable::RankedKey{
                    l, kQwen4ExpDefaultHotExperts[l][r], rank_prior});
            }
        }
        for (int idx = 0; idx < kDefaultHotExperts512OverflowCount; ++idx) {
            const uint16_t key = kQwen4Exp512OverflowHotKeys[idx];
            const float rank_prior = 0.0009f -
                0.0008f * (static_cast<float>(idx) /
                           static_cast<float>(std::max(1, kDefaultHotExperts512OverflowCount - 1)));
            ranked.push_back(moe_cache::ResidencyTable::RankedKey{key / 512, key % 512, rank_prior});
        }
    } else if (config_.num_layers == 40 && config_.num_experts_per_layer == 256) {
        ranked.reserve(static_cast<size_t>(kDefaultHotExperts35BGlobalCount));
        for (int idx = 0; idx < kDefaultHotExperts35BGlobalCount; ++idx) {
            const uint16_t key = kQwen4Exp35BDefaultHotKeys[idx];
            const float rank_prior =
                static_cast<float>(kDefaultHotExperts35BGlobalCount - idx) *
                (0.072f / static_cast<float>(kDefaultHotExperts35BGlobalCount));
            ranked.push_back(moe_cache::ResidencyTable::RankedKey{key / 256, key % 256, rank_prior});
        }
    }

    residency_.InitializeRanked(ranked.empty() ? nullptr : ranked.data(), ranked.size(),
                                strict, /*fill_remaining=*/true);

    std::vector<uint8_t*> owners(total_experts_, nullptr);
    const int E = config_.num_experts_per_layer;
    for (int s = 0; s < num_slots_; ++s) {
        const auto entry = residency_.GetResidentEntry(s);
        if (entry.layer >= 0 && entry.expert_id >= 0) {
            owners[static_cast<size_t>(entry.layer) * static_cast<size_t>(E) +
                   static_cast<size_t>(entry.expert_id)] = dev_pool_.GetSlotPtr(s);
        }
    }
    return owners;
}

void Qwen4ExpAdaptiveCache::FinishInitialLoad(sycl::queue& q) {
    SyncSlotTableToDevice(q).wait_and_throw();
    stats_.warm_bytes_transferred += TotalResidentBytes();
}

bool Qwen4ExpAdaptiveCache::Warmup(const Qwen4ExpHostArena& arena, sycl::queue& q,
                                   const std::vector<std::pair<int, int>>* profile,
                                   std::string* error) {
    try {
        InitializeResidency(profile);
        for (int s = 0; s < num_slots_; ++s) {
            const auto key = GetResidentEntry(s);
            arena.DmaTransferToGpu(q, GetSlotDevicePtr(s), key.layer, key.expert_id).wait_and_throw();
        }
        FinishInitialLoad(q);
        return true;
    } catch (const std::exception& e) {
        if (error) *error = e.what();
        return false;
    }
}

sycl::event Qwen4ExpAdaptiveCache::SyncSlotTableToDevice(sycl::queue& q) {
    if (!dev_pool_.DeviceSlotTable() || residency_.TotalExperts() == 0) return sycl::event{};
    residency_.BumpDescriptorGeneration();
    return dev_pool_.SyncSlotTableAsync(q, residency_.HostSlotTable(), residency_.TotalExperts());
}

RouteResolution Qwen4ExpAdaptiveCache::ResolveRoute(int layer, const int* expert_ids, int count) const {
    RouteResolution res;
    if (!expert_ids || count <= 0) return res;

    res.hit_expert_ids.reserve(count);
    res.hit_slots.reserve(count);
    res.miss_expert_ids.reserve(count);

    for (int i = 0; i < count; ++i) {
        const int e = expert_ids[i];
        const int slot = GetSlot(layer, e);
        if (slot >= 0) {
            res.num_hits++;
            res.hit_expert_ids.push_back(e);
            res.hit_slots.push_back(slot);
        } else {
            res.num_misses++;
            res.miss_expert_ids.push_back(e);
        }
    }
    return res;
}

void Qwen4ExpAdaptiveCache::ObserveRouting(int layer, const int* expert_ids, int count, float weight) {
    if (!expert_ids || count <= 0 || layer < 0 || layer >= config_.num_layers) return;
    moe_cache::MoeCacheStats delta{};
    residency_.ObserveRouting(layer, expert_ids, count, weight, &delta);
    stats_.route_queries += static_cast<uint64_t>(count);
    stats_.cache_hits += delta.cache_hits;
    stats_.cache_misses += delta.cache_misses;
}

void Qwen4ExpAdaptiveCache::RecordAccess(int layer, int expert_id, float weight) {
    moe_cache::MoeCacheStats delta{};
    residency_.RecordAccess(layer, expert_id, weight, &delta);
    stats_.route_queries += delta.route_queries;
    stats_.cache_hits += delta.cache_hits;
    stats_.cache_misses += delta.cache_misses;
}

void Qwen4ExpAdaptiveCache::Decay(float factor) {
    residency_.Decay(factor);
}

float Qwen4ExpAdaptiveCache::GetUsage(int layer, int expert_id) const {
    return residency_.GetUsage(layer, expert_id);
}

std::vector<AdaptiveSwapPlan> Qwen4ExpAdaptiveCache::PlanSwaps(
    int max_swaps_per_layer, int max_total_swaps) const {
    if (!IsAllocated()) return {};
    return residency_.PlanSwaps(max_swaps_per_layer, max_total_swaps);
}

void Qwen4ExpAdaptiveCache::CompletePendingSwaps() {
    if (!swap_in_flight_ && !resident_pending_) return;
    const auto begin = work_time_ns();
    if (resident_pending_) {
        resident_ready_.wait_and_throw();
        resident_pending_ = false;
        resident_ready_ = sycl::event{};
    }
    if (swap_in_flight_) {
        if (swap_pending_arena_) {
            for (const auto& p : swap_pending_plans_) {
                if (!swap_pending_arena_->GetExpertPointer(p.layer, p.victim_expert)) {
                    swap_pending_arena_->ExchangeOwner(p.layer, p.candidate_expert, p.victim_expert);
                }
            }
            swap_pending_plans_.clear();
            swap_pending_arena_ = nullptr;
        }
        if (swap_d2h_count_ > 0) {
            swap_d2h_ev_.wait_and_throw();
            for (int j = 0; j < swap_d2h_count_; ++j) {
                std::memcpy(swap_d2h_dsts_[static_cast<size_t>(j)],
                            staging_host_[1] + static_cast<size_t>(j) * geom_.slot_bytes,
                            geom_.slot_bytes);
            }
            swap_d2h_count_ = 0;
            swap_d2h_ev_ = sycl::event{};
        }
        swap_in_flight_ = false;
    }
    stats_.swap_host_ns += work_time_ns() - begin;
}

void Qwen4ExpAdaptiveCache::BeginSwapsAsync(
    Qwen4ExpHostArena& arena, sycl::queue& q, const std::vector<AdaptiveSwapPlan>& plans, bool direct_arena) {
    if (plans.empty()) return;
    if (swap_in_flight_ || resident_pending_) CompletePendingSwaps();
    if (!IsAllocated()) return;
    const auto begin = work_time_ns();
    if (!q.has_property<sycl::property::queue::in_order>()) {
        throw std::invalid_argument("Qwen4Exp copy queue must be in order");
    }
    for (int i = 0; i < AdaptiveCacheConfig::kMaxStagingBanks; ++i) {
        if (staging_pending_[i]) staging_copy_[i].wait_and_throw();
        staging_pending_[i] = false;
    }
    std::vector<sycl::event> swap_deps;
    if (resident_read_) {
        try {
            (void)resident_reader_.get_info<sycl::info::event::command_execution_status>();
        } catch (...) {}
        swap_deps.push_back(resident_reader_);
        resident_read_ = false;
    }
    residency_.BumpGenerations();
    const int max_batch = std::max(1, std::min<int>(config_.staging_slots_per_buffer,
                                                    AdaptiveCacheConfig::kMaxStagingSlots));
    const size_t b_end = std::min(plans.size(), static_cast<size_t>(max_batch));
    if (direct_arena && staging_dev_[0] != nullptr) {
        if (staging_read_[0]) {
            try {
                (void)staging_reader_[0].get_info<sycl::info::event::command_execution_status>();
            } catch (...) {}
            swap_deps.push_back(staging_reader_[0]);
            staging_read_[0] = false;
        }
        for (auto& ev : swap_deps) ev.wait_and_throw();
        swap_deps.clear();
        swap_pending_plans_.assign(plans.begin(), plans.begin() + static_cast<std::ptrdiff_t>(b_end));
        swap_pending_arena_ = &arena;
        for (size_t i = 0; i < b_end; ++i) {
            const auto& p = plans[i];
            if (!residency_.ValidateSwapPlan(p)) {
                throw std::logic_error("Stale adaptive swap plan");
            }
            auto* source = arena.GetExpertPointer(p.layer, p.candidate_expert);
            auto* target = GetSlotDevicePtr(p.victim_slot);
            if (!source || !target) throw std::logic_error("Adaptive swap has no source/destination owner");
            uint8_t* stage_slot = staging_dev_[0] + i * geom_.slot_bytes;
            if (!arena.GetExpertPointer(p.layer, p.victim_expert)) {
                q.memcpy(stage_slot, target, geom_.slot_bytes);
                q.memcpy(target, source, geom_.slot_bytes);
                resident_ready_ = q.memcpy(source, stage_slot, geom_.slot_bytes);
            } else {
                resident_ready_ = q.memcpy(target, source, geom_.slot_bytes);
            }
            resident_pending_ = true;
            residency_.ApplySwap(p, /*bump_generations=*/false);
            stats_.swap_bytes_transferred += geom_.slot_bytes;
            ++stats_.swaps_executed;
        }
        resident_ready_ = SyncSlotTableToDevice(q);
        resident_pending_ = true;
        swap_in_flight_ = true;
        try {
            (void)resident_ready_.get_info<sycl::info::event::command_execution_status>();
        } catch (...) {}
        stats_.swap_host_ns += work_time_ns() - begin;
        return;
    }
    for (auto& ev : swap_deps) ev.wait_and_throw();
    swap_deps.clear();
    if (staging_host_[0] == nullptr || staging_host_[1] == nullptr) {
        ExecuteSwapsAsync(arena, q, plans, false);
        return;
    }
    swap_d2h_count_ = 0;
    swap_d2h_ev_ = sycl::event{};
    for (size_t i = 0; i < b_end; ++i) {
        const auto& p = plans[i];
        if (!residency_.ValidateSwapPlan(p)) {
            throw std::logic_error("Stale adaptive swap plan");
        }
        auto* source = arena.GetExpertPointer(p.layer, p.candidate_expert);
        auto* target = GetSlotDevicePtr(p.victim_slot);
        if (!source || !target) throw std::logic_error("Adaptive swap has no source/destination owner");
        if (!arena.GetExpertPointer(p.layer, p.victim_expert)) {
            const size_t off = static_cast<size_t>(swap_d2h_count_) * geom_.slot_bytes;
            swap_d2h_ev_ = q.memcpy(staging_host_[1] + off, target, geom_.slot_bytes);
            swap_d2h_dsts_[static_cast<size_t>(swap_d2h_count_)] = source;
            ++swap_d2h_count_;
        }
    }
    if (swap_d2h_count_ > 0) {
        try {
            (void)swap_d2h_ev_.get_info<sycl::info::event::command_execution_status>();
        } catch (...) {}
    }
    for (size_t i = 0; i < b_end; ++i) {
        const auto& p = plans[i];
        auto* source = arena.GetExpertPointer(p.layer, p.candidate_expert);
        const size_t off = i * geom_.slot_bytes;
        std::memcpy(staging_host_[0] + off, source, geom_.slot_bytes);
        if (!arena.GetExpertPointer(p.layer, p.victim_expert)) {
            arena.ExchangeOwner(p.layer, p.candidate_expert, p.victim_expert);
        }
    }
    for (size_t i = 0; i < b_end; ++i) {
        const auto& p = plans[i];
        auto* target = GetSlotDevicePtr(p.victim_slot);
        const size_t off = i * geom_.slot_bytes;
        resident_ready_ = q.memcpy(target, staging_host_[0] + off, geom_.slot_bytes);
        resident_pending_ = true;
        residency_.ApplySwap(p, /*bump_generations=*/false);
        stats_.swap_bytes_transferred += geom_.slot_bytes;
        ++stats_.swaps_executed;
    }
    resident_ready_ = SyncSlotTableToDevice(q);
    resident_pending_ = true;
    swap_in_flight_ = true;
    try {
        (void)resident_ready_.get_info<sycl::info::event::command_execution_status>();
    } catch (...) {}
    stats_.swap_host_ns += work_time_ns() - begin;
}

sycl::event Qwen4ExpAdaptiveCache::ExecuteSwapsAsync(
    Qwen4ExpHostArena& arena, sycl::queue& q, const std::vector<AdaptiveSwapPlan>& plans, bool direct_arena) {
    if (plans.empty()) return {};
    if (swap_in_flight_) CompletePendingSwaps();
    const auto begin = work_time_ns();
    if (!q.has_property<sycl::property::queue::in_order>()) {
        throw std::invalid_argument("Qwen4Exp copy queue must be in order");
    }
    for (int i = 0; i < AdaptiveCacheConfig::kMaxStagingBanks; ++i) {
        if (staging_pending_[i]) staging_copy_[i].wait_and_throw();
        staging_pending_[i] = false;
    }
    if (resident_pending_) resident_ready_.wait_and_throw();
    std::vector<sycl::event> swap_deps;
    if (resident_read_) {
        try {
            (void)resident_reader_.get_info<sycl::info::event::command_execution_status>();
        } catch (...) {}
        swap_deps.push_back(resident_reader_);
        resident_read_ = false;
    }
    residency_.BumpGenerations();
    const int max_batch = std::max(1, config_.staging_slots_per_buffer);
    if (direct_arena && staging_dev_[0] != nullptr) {
        if (staging_read_[0]) {
            try {
                (void)staging_reader_[0].get_info<sycl::info::event::command_execution_status>();
            } catch (...) {}
            swap_deps.push_back(staging_reader_[0]);
            staging_read_[0] = false;
        }
        for (auto& ev : swap_deps) ev.wait_and_throw();
        swap_deps.clear();
        for (size_t b0 = 0; b0 < plans.size(); b0 += static_cast<size_t>(max_batch)) {
            const size_t b_end = std::min(plans.size(), b0 + static_cast<size_t>(max_batch));
            for (size_t i = b0; i < b_end; ++i) {
                const auto& p = plans[i];
                if (!residency_.ValidateSwapPlan(p)) {
                    throw std::logic_error("Stale adaptive swap plan");
                }
                auto* source = arena.GetExpertPointer(p.layer, p.candidate_expert);
                auto* target = GetSlotDevicePtr(p.victim_slot);
                if (!source || !target) throw std::logic_error("Adaptive swap has no source/destination owner");
                uint8_t* stage_slot = staging_dev_[0] + (i - b0) * geom_.slot_bytes;
                if (!arena.GetExpertPointer(p.layer, p.victim_expert)) {
                    q.memcpy(stage_slot, target, geom_.slot_bytes);
                    q.memcpy(target, source, geom_.slot_bytes);
                    resident_ready_ = q.memcpy(source, stage_slot, geom_.slot_bytes);
                } else {
                    resident_ready_ = q.memcpy(target, source, geom_.slot_bytes);
                }
                resident_pending_ = true;
                residency_.ApplySwap(p, /*bump_generations=*/false);
                stats_.swap_bytes_transferred += geom_.slot_bytes;
                ++stats_.swaps_executed;
            }
            resident_ready_.wait_and_throw();
            for (size_t i = b0; i < b_end; ++i) {
                const auto& p = plans[i];
                if (!arena.GetExpertPointer(p.layer, p.victim_expert)) {
                    arena.ExchangeOwner(p.layer, p.candidate_expert, p.victim_expert);
                }
            }
        }
    } else if (staging_host_[0] != nullptr && staging_host_[1] != nullptr) {
        for (auto& ev : swap_deps) ev.wait_and_throw();
        for (size_t b0 = 0; b0 < plans.size(); b0 += static_cast<size_t>(max_batch)) {
            const size_t b_end = std::min(plans.size(), b0 + static_cast<size_t>(max_batch));
            sycl::event d2h_ev{};
            bool any_d2h = false;
            for (size_t i = b0; i < b_end; ++i) {
                const auto& p = plans[i];
                if (!residency_.ValidateSwapPlan(p)) {
                    throw std::logic_error("Stale adaptive swap plan");
                }
                auto* source = arena.GetExpertPointer(p.layer, p.candidate_expert);
                auto* target = GetSlotDevicePtr(p.victim_slot);
                if (!source || !target) throw std::logic_error("Adaptive swap has no source/destination owner");
                const size_t off = (i - b0) * geom_.slot_bytes;
                if (!arena.GetExpertPointer(p.layer, p.victim_expert)) {
                    d2h_ev = q.memcpy(staging_host_[1] + off, target, geom_.slot_bytes);
                    any_d2h = true;
                }
            }
            if (any_d2h) {
                try {
                    (void)d2h_ev.get_info<sycl::info::event::command_execution_status>();
                } catch (...) {}
            }
            for (size_t i = b0; i < b_end; ++i) {
                const auto& p = plans[i];
                auto* source = arena.GetExpertPointer(p.layer, p.candidate_expert);
                const size_t off = (i - b0) * geom_.slot_bytes;
                std::memcpy(staging_host_[0] + off, source, geom_.slot_bytes);
            }
            for (size_t i = b0; i < b_end; ++i) {
                const auto& p = plans[i];
                auto* target = GetSlotDevicePtr(p.victim_slot);
                const size_t off = (i - b0) * geom_.slot_bytes;
                resident_ready_ = q.memcpy(target, staging_host_[0] + off, geom_.slot_bytes);
                resident_pending_ = true;
                residency_.ApplySwap(p, /*bump_generations=*/false);
                stats_.swap_bytes_transferred += geom_.slot_bytes;
                ++stats_.swaps_executed;
            }
            try {
                (void)resident_ready_.get_info<sycl::info::event::command_execution_status>();
            } catch (...) {}
            if (any_d2h) {
                d2h_ev.wait_and_throw();
                for (size_t i = b0; i < b_end; ++i) {
                    const auto& p = plans[i];
                    if (!arena.GetExpertPointer(p.layer, p.victim_expert)) {
                        auto* source = arena.GetExpertPointer(p.layer, p.candidate_expert);
                        const size_t off = (i - b0) * geom_.slot_bytes;
                        std::memcpy(source, staging_host_[1] + off, geom_.slot_bytes);
                        arena.ExchangeOwner(p.layer, p.candidate_expert, p.victim_expert);
                    }
                }
            }
            resident_ready_.wait_and_throw();
        }
    } else {
        for (auto& ev : swap_deps) ev.wait_and_throw();
        for (const auto& p : plans) {
            if (!residency_.ValidateSwapPlan(p)) {
                throw std::logic_error("Stale adaptive swap plan");
            }
            auto* source = arena.GetExpertPointer(p.layer, p.candidate_expert);
            auto* target = GetSlotDevicePtr(p.victim_slot);
            if (!source || !target) throw std::logic_error("Adaptive swap has no source/destination owner");
            if (!arena.GetExpertPointer(p.layer, p.victim_expert) && staging_dev_[0] != nullptr) {
                if (staging_read_[0]) {
                    q.memcpy(staging_dev_[0], target, geom_.slot_bytes,
                             std::vector<sycl::event>{staging_reader_[0]});
                } else {
                    q.memcpy(staging_dev_[0], target, geom_.slot_bytes);
                }
                std::memcpy(staging_host_[0], source, geom_.slot_bytes);
                q.memcpy(target, staging_host_[0], geom_.slot_bytes);
                resident_ready_ = q.memcpy(staging_host_[1], staging_dev_[0], geom_.slot_bytes);
                resident_pending_ = true;
                resident_ready_.wait_and_throw();
                std::memcpy(source, staging_host_[1], geom_.slot_bytes);
                arena.ExchangeOwner(p.layer, p.candidate_expert, p.victim_expert);
            } else {
                std::memcpy(staging_host_[0], source, geom_.slot_bytes);
                if (!arena.GetExpertPointer(p.layer, p.victim_expert)) {
                    q.memcpy(staging_host_[1], target, geom_.slot_bytes).wait_and_throw();
                    std::memcpy(source, staging_host_[1], geom_.slot_bytes);
                    arena.ExchangeOwner(p.layer, p.candidate_expert, p.victim_expert);
                }
                resident_ready_ = q.memcpy(target, staging_host_[0], geom_.slot_bytes);
                resident_pending_ = true;
                resident_ready_.wait_and_throw();
            }
            residency_.ApplySwap(p, /*bump_generations=*/false);
            stats_.swap_bytes_transferred += geom_.slot_bytes;
            ++stats_.swaps_executed;
        }
    }
    resident_ready_ = SyncSlotTableToDevice(q);
    resident_pending_ = true;
    stats_.swap_host_ns += work_time_ns() - begin;
    return resident_ready_;
}

StagingBatch Qwen4ExpAdaptiveCache::StageColdExpertsAsync(
    const Qwen4ExpHostArena& arena, sycl::queue& q, int layer, const int* experts, int count, int index,
    Qwen4ExpExpertExecutor* copy_executor, bool direct_arena) {
    if (swap_in_flight_) CompletePendingSwaps();
    if (!IsAllocated() || !experts || count < 1 || count > config_.staging_slots_per_buffer ||
        layer < 0 || layer >= config_.num_layers || arena.SlotBytes() != geom_.slot_bytes ||
        !q.has_property<sycl::property::queue::in_order>()) {
        throw std::invalid_argument("Invalid Qwen4Exp cold staging batch");
    }
    const int pp = (index % config_.staging_banks + config_.staging_banks) % config_.staging_banks;
    const auto wait_begin = work_time_ns();
    static const bool s_direct_skip_host_wait =
        aila::env::read_flag("AILA_Q4E_DIRECT_STAGE_NO_HOST_WAIT", true);
    if ((!direct_arena || !s_direct_skip_host_wait) && staging_pending_[pp]) {
        staging_copy_[pp].wait_and_throw();
    }
    const auto fill_begin = work_time_ns();
    stats_.staging_wait_ns += fill_begin - wait_begin;
    StagingBatch batch{};
    batch.ping_pong_index = pp;
    batch.layer = layer;
    batch.count = count;
    std::array<const uint8_t*, AdaptiveCacheConfig::kMaxStagingSlots> sources{};
    for (int i = 0; i < count; ++i) {
        sources[i] = arena.GetExpertPointer(layer, experts[i]);
        if (!sources[i]) throw std::logic_error("Cold expert is missing its RAM owner");
    }
    static const bool parallel_host_copy =
        aila::env::read_flag("AILA_Q4E_STAGE_COPY_PARALLEL", true);
    if (!direct_arena) {
        if (parallel_host_copy && count > 1 && copy_executor) {
            constexpr int kMaxHostCopySlots = 16;
            for (int offset = 0; offset < count; offset += kMaxHostCopySlots) {
                const int n = std::min(kMaxHostCopySlots, count - offset);
                copy_executor->CopyColdStagingHostSlots(
                    sources.data() + offset, staging_host_[pp] + size_t(offset) * geom_.slot_bytes,
                    geom_.slot_bytes, n, true);
            }
        } else {
            for (int i = 0; i < count; ++i) {
                std::memcpy(staging_host_[pp] + size_t(i) * geom_.slot_bytes,
                            sources[i], geom_.slot_bytes);
            }
        }
    }
    for (int i = 0; i < count; ++i) {
        staging_experts_[pp][i] = batch.expert_ids[i] = experts[i];
        batch.staging_slots[i] = i;
    }
    residency_.BumpDescriptorGeneration();
    stats_.staging_fill_ns += work_time_ns() - fill_begin;
    if (direct_arena) {
        sycl::event last{};
        int merged_copies = 0;
        for (int i = 0; i < count;) {
            int run = 1;
            while (i + run < count &&
                   sources[i + run] == sources[i] + size_t(run) * geom_.slot_bytes) {
                ++run;
            }
            const size_t run_bytes = size_t(run) * geom_.slot_bytes;
            if (i == 0 && staging_read_[pp]) {
                last = q.memcpy(staging_dev_[pp], sources[0], run_bytes,
                                std::vector<sycl::event>{staging_reader_[pp]});
            } else {
                last = q.memcpy(staging_dev_[pp] + size_t(i) * geom_.slot_bytes,
                                sources[i], run_bytes);
            }
            ++merged_copies;
            i += run;
        }
        stats_.staging_copies_merged += static_cast<uint64_t>(merged_copies);
        batch.ready_event = last;
    } else {
        batch.ready_event = q.submit([&](sycl::handler& cgh) {
            if (staging_read_[pp]) cgh.depends_on(staging_reader_[pp]);
            cgh.memcpy(staging_dev_[pp], staging_host_[pp], size_t(count) * geom_.slot_bytes);
        });
    }
    staging_copy_[pp] = batch.ready_event;
    staging_pending_[pp] = true;
    stats_.cold_bytes_transferred += size_t(count) * geom_.slot_bytes;
    stats_.cold_experts_staged += count;
    return batch;
}
} // namespace aila
