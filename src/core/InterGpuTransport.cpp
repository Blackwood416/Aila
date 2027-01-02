#include "core/InterGpuTransport.hpp"

#include "core/Context.hpp"
#include "base/EnvUtils.hpp"
#include <aurex/context.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstring>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <sycl/sycl.hpp>

namespace aila::multigpu {
namespace {

constexpr size_t kSlotAlign = 256;
constexpr size_t kPipelineChunkBytes = 2ull * 1024ull * 1024ull;

size_t align_up(size_t n, size_t align) noexcept {
    return (n + align - 1) & ~(align - 1);
}

// G2: Opt-in dedicated Level Zero Main Copy Engine (ordinal 1) for pinned-host
// PP=2 transfers instead of SYCL queue().memcpy(). Default OFF (0) because
// cross-context chunked prefill (micro=7) requires an explicit cross-engine
// barrier between ordinal 0 compute and ordinal 1 DMA (otherwise max_abs_diff=0.276).
bool pp_copy_engine_enabled() {
    static const bool on = aila::env::read_flag("AILA_PP_COPY_ENGINE", false);
    return on;
}

aurex::Context* try_copy_engine(Context& ctx) {
    if (!pp_copy_engine_enabled()) return nullptr;
    if (!ctx.has_aurex()) return nullptr;
    auto ac = ctx.aurex_shared();
    if (!ac || !ac->ze_copy_imm_list()) return nullptr;
    if (ac->copy_ordinal() == ac->compute_ordinal()) return nullptr;
    return ac.get();
}

class HostPinnedTransport final : public InterGpuTransport {
public:
    HostPinnedTransport(const std::vector<Context*>& stage_contexts, size_t initial_slot_bytes) {
        if (stage_contexts.size() < 2) {
            throw std::invalid_argument("HostPinnedTransport requires at least 2 stage contexts");
        }
        const size_t num_boundaries = stage_contexts.size() - 1;
        boundaries_.reserve(num_boundaries);
        for (size_t b = 0; b < num_boundaries; ++b) {
            if (!stage_contexts[b] || !stage_contexts[b + 1]) {
                throw std::invalid_argument("HostPinnedTransport received null stage context");
            }
            auto bnd = std::make_unique<Boundary>(
                stage_contexts[b]->queue().get_context(),
                stage_contexts[b + 1]->queue().get_context());
            boundaries_.push_back(std::move(bnd));
            if (initial_slot_bytes > 0) {
                EnsureSlotCapacity(static_cast<int>(b), initial_slot_bytes);
            }
        }
    }

    ~HostPinnedTransport() override {
        Abort("HostPinnedTransport destroyed");
        for (auto& bnd : boundaries_) {
            for (auto& slot : bnd->slots) {
                free_slot_buffers(*bnd, slot);
            }
        }
        free_scratch_pair();
    }

    void EnsureSlotCapacity(int boundary_idx, size_t min_bytes) override {
        auto& bnd = get_boundary(boundary_idx);
        const size_t want = align_up(std::max<size_t>(min_bytes, 4096), 4096);
        for (uint32_t s = 0; s < kNumSlots; ++s) {
            auto& slot = bnd.slots[s];
            std::lock_guard<std::mutex> lock(slot.mu);
            ensure_slot_locked(bnd, slot, want);
        }
    }

    void DiscardSlot(int boundary_idx, uint32_t slot_id) noexcept override {
        if (boundary_idx < 0 || boundary_idx >= static_cast<int>(boundaries_.size())) return;
        if (slot_id >= kNumSlots) return;
        auto& slot = boundaries_[static_cast<size_t>(boundary_idx)]->slots[slot_id];
        bool changed = false;
        {
            std::lock_guard<std::mutex> lock(slot.mu);
            if (slot.state == SlotState::Ready) {
                slot.state = SlotState::Empty;
                slot.meta = {};
                changed = true;
            }
        }
        if (changed) {
            slot.cv.notify_all();
        }
    }

    void Send(int boundary_idx, uint32_t slot_id,
              Context& src_ctx,
              const void* src_hidden_dev, size_t hidden_bytes,
              const void* src_aux_dev, size_t aux_bytes,
              const TransferMeta& meta) override {
        auto& bnd = get_boundary(boundary_idx);
        auto& slot = get_slot(bnd, slot_id);
        if (hidden_bytes > 0 && !src_hidden_dev) {
            throw std::invalid_argument("HostPinnedTransport::Send: null src_hidden_dev");
        }
        if (aux_bytes > 0 && !src_aux_dev) {
            throw std::invalid_argument("HostPinnedTransport::Send: null src_aux_dev");
        }

        const size_t aux_offset = align_up(hidden_bytes, kSlotAlign);
        const size_t total_bytes = aux_offset + aux_bytes;

        void* dst_host = nullptr;
        {
            std::unique_lock<std::mutex> lock(slot.mu);
            slot.cv.wait(lock, [&] {
                return slot.state == SlotState::Empty || aborted_.load(std::memory_order_acquire);
            });
            check_aborted();
            ensure_slot_locked(bnd, slot, total_bytes);
            slot.state = SlotState::Writing;
            dst_host = slot.src_host;
        }

        try {
            if (auto* ce = try_copy_engine(src_ctx)) {
                // Drain pending SYCL compute on ordinal 0 before ordinal 1 DMA reads src.
                src_ctx.synchronize();
                bool submitted = false;
                if (hidden_bytes > 0) {
                    ce->copy_async(dst_host, src_hidden_dev, hidden_bytes);
                    submitted = true;
                }
                if (aux_bytes > 0) {
                    ce->copy_async(
                        static_cast<uint8_t*>(dst_host) + aux_offset, src_aux_dev, aux_bytes);
                    submitted = true;
                }
                if (submitted) {
                    ce->sync_copy();
                }
            } else {
                sycl::event last_ev;
                bool submitted = false;
                if (hidden_bytes > 0) {
                    last_ev = src_ctx.queue().memcpy(dst_host, src_hidden_dev, hidden_bytes);
                    submitted = true;
                }
                if (aux_bytes > 0) {
                    last_ev = src_ctx.queue().memcpy(
                        static_cast<uint8_t*>(dst_host) + aux_offset, src_aux_dev, aux_bytes);
                    submitted = true;
                }
                if (submitted) {
                    last_ev.wait_and_throw();
                }
            }
        } catch (...) {
            {
                std::lock_guard<std::mutex> lock(slot.mu);
                slot.state = SlotState::Empty;
            }
            slot.cv.notify_all();
            throw;
        }

        {
            std::lock_guard<std::mutex> lock(slot.mu);
            slot.meta = meta;
            slot.meta.hidden_bytes = hidden_bytes;
            slot.meta.aux_bytes = aux_bytes;
            slot.aux_offset = aux_offset;
            slot.state = SlotState::Ready;
        }
        slot.cv.notify_all();
    }

    TransferMeta Recv(int boundary_idx, uint32_t slot_id,
                      Context& dst_ctx,
                      void* dst_hidden_dev, size_t dst_hidden_cap,
                      void* dst_aux_dev, size_t dst_aux_cap) override {
        auto& bnd = get_boundary(boundary_idx);
        auto& slot = get_slot(bnd, slot_id);

        TransferMeta meta{};
        size_t aux_offset = 0;
        void* src_host = nullptr;
        void* dst_host = nullptr;
        {
            std::unique_lock<std::mutex> lock(slot.mu);
            slot.cv.wait(lock, [&] {
                return slot.state == SlotState::Ready || aborted_.load(std::memory_order_acquire);
            });
            check_aborted();
            meta = slot.meta;
            aux_offset = slot.aux_offset;
            src_host = slot.src_host;
            dst_host = bnd.shared_ctx ? slot.src_host : slot.dst_host;
            slot.state = SlotState::Reading;
        }

        auto release_slot = [&]() {
            {
                std::lock_guard<std::mutex> lock(slot.mu);
                slot.state = SlotState::Empty;
            }
            slot.cv.notify_all();
        };

        try {
            if (meta.hidden_bytes > dst_hidden_cap ||
                (meta.hidden_bytes > 0 && !dst_hidden_dev)) {
                throw std::invalid_argument("HostPinnedTransport::Recv: dst_hidden buffer too small or null");
            }
            if (meta.aux_bytes > dst_aux_cap ||
                (meta.aux_bytes > 0 && !dst_aux_dev)) {
                throw std::invalid_argument("HostPinnedTransport::Recv: dst_aux buffer too small or null");
            }

            if (!bnd.shared_ctx) {
                if (meta.hidden_bytes > 0) {
                    std::memcpy(dst_host, src_host, meta.hidden_bytes);
                }
                if (meta.aux_bytes > 0) {
                    std::memcpy(static_cast<uint8_t*>(dst_host) + aux_offset,
                                static_cast<const uint8_t*>(src_host) + aux_offset,
                                meta.aux_bytes);
                }
            }

            if (auto* ce = try_copy_engine(dst_ctx)) {
                bool submitted = false;
                if (meta.hidden_bytes > 0) {
                    ce->copy_async(dst_hidden_dev, dst_host, meta.hidden_bytes);
                    submitted = true;
                }
                if (meta.aux_bytes > 0) {
                    ce->copy_async(
                        dst_aux_dev, static_cast<const uint8_t*>(dst_host) + aux_offset, meta.aux_bytes);
                    submitted = true;
                }
                if (submitted) {
                    ce->sync_copy();
                }
            } else {
                sycl::event last_ev;
                bool submitted = false;
                if (meta.hidden_bytes > 0) {
                    last_ev = dst_ctx.queue().memcpy(dst_hidden_dev, dst_host, meta.hidden_bytes);
                    submitted = true;
                }
                if (meta.aux_bytes > 0) {
                    last_ev = dst_ctx.queue().memcpy(
                        dst_aux_dev, static_cast<const uint8_t*>(dst_host) + aux_offset, meta.aux_bytes);
                    submitted = true;
                }
                if (submitted) {
                    last_ev.wait_and_throw();
                }
            }
        } catch (...) {
            release_slot();
            throw;
        }

        release_slot();
        return meta;
    }

    void CopyDeviceToDevice(Context& src_ctx, const void* src_dev,
                            Context& dst_ctx, void* dst_dev,
                            size_t bytes) override {
        if (bytes == 0) return;
        if (!src_dev || !dst_dev) {
            throw std::invalid_argument("HostPinnedTransport::CopyDeviceToDevice: null pointer");
        }
        check_aborted();

        std::lock_guard<std::mutex> lock(scratch_mu_);
        const auto sctx = src_ctx.queue().get_context();
        const auto dctx = dst_ctx.queue().get_context();
        const bool same_ctx = (sctx == dctx);

        // For large transfers (>= 4 MiB) sharing one context, overlap D2H and H2D
        // across 2 host-pinned chunks (proven +50% faster on dual-A770 Windows WDDM).
        if (same_ctx && bytes >= 2 * kPipelineChunkBytes) {
            ensure_scratch_locked(sctx, dctx, kPipelineChunkBytes);
            const size_t n_chunks = (bytes + kPipelineChunkBytes - 1) / kPipelineChunkBytes;
            std::array<sycl::event, 2> d2h_ev{};
            std::array<sycl::event, 2> h2d_ev{};
            std::array<bool, 2> h2d_active{false, false};

            for (size_t c = 0; c < n_chunks; ++c) {
                const size_t cur = c & 1;
                const size_t off = c * kPipelineChunkBytes;
                const size_t len = std::min(kPipelineChunkBytes, bytes - off);

                if (h2d_active[cur]) {
                    h2d_ev[cur].wait_and_throw();
                    h2d_active[cur] = false;
                }
                d2h_ev[cur] = src_ctx.queue().memcpy(
                    scratch_src_[cur], static_cast<const uint8_t*>(src_dev) + off, len);

                if (c >= 1) {
                    const size_t prev = (c - 1) & 1;
                    const size_t poff = (c - 1) * kPipelineChunkBytes;
                    const size_t plen = std::min(kPipelineChunkBytes, bytes - poff);
                    d2h_ev[prev].wait_and_throw();
                    h2d_ev[prev] = dst_ctx.queue().memcpy(
                        static_cast<uint8_t*>(dst_dev) + poff, scratch_src_[prev], plen);
                    h2d_active[prev] = true;
                }
            }
            const size_t last = (n_chunks - 1) & 1;
            const size_t loff = (n_chunks - 1) * kPipelineChunkBytes;
            const size_t llen = std::min(kPipelineChunkBytes, bytes - loff);
            d2h_ev[last].wait_and_throw();
            h2d_ev[last] = dst_ctx.queue().memcpy(
                static_cast<uint8_t*>(dst_dev) + loff, scratch_src_[last], llen);
            h2d_ev[last].wait_and_throw();
            if (h2d_active[last ^ 1]) {
                h2d_ev[last ^ 1].wait_and_throw();
            }
            return;
        }

        // Single-shot path (minimum latency for small transfers <= 4 MiB or cross-platform)
        ensure_scratch_locked(sctx, dctx, bytes);
        if (auto* src_ce = try_copy_engine(src_ctx)) {
            src_ctx.synchronize();
            src_ce->copy_sync(scratch_src_[0], src_dev, bytes);
        } else {
            src_ctx.queue().memcpy(scratch_src_[0], src_dev, bytes).wait_and_throw();
        }
        void* h2d_src = same_ctx ? scratch_src_[0] : scratch_dst_[0];
        if (!same_ctx) {
            std::memcpy(scratch_dst_[0], scratch_src_[0], bytes);
        }
        if (auto* dst_ce = try_copy_engine(dst_ctx)) {
            dst_ce->copy_sync(dst_dev, h2d_src, bytes);
        } else {
            dst_ctx.queue().memcpy(dst_dev, h2d_src, bytes).wait_and_throw();
        }
    }

    void Abort(const std::string& reason) noexcept override {
        {
            std::lock_guard<std::mutex> lock(abort_mu_);
            if (!aborted_.load(std::memory_order_acquire)) {
                abort_reason_ = reason.empty() ? "InterGpuTransport aborted" : reason;
                aborted_.store(true, std::memory_order_release);
            }
        }
        for (auto& bnd : boundaries_) {
            for (auto& slot : bnd->slots) {
                {
                    std::lock_guard<std::mutex> lock(slot.mu);
                }
                slot.cv.notify_all();
            }
        }
    }

    void ResetAbort() noexcept override {
        {
            std::lock_guard<std::mutex> lock(abort_mu_);
            aborted_.store(false, std::memory_order_release);
            abort_reason_.clear();
        }
        for (auto& bnd : boundaries_) {
            for (auto& slot : bnd->slots) {
                std::lock_guard<std::mutex> lock(slot.mu);
                slot.state = SlotState::Empty;
            }
        }
    }

    const char* Name() const noexcept override { return "HostPinnedTransport"; }

    bool UsesSharedContext(int boundary_idx) const noexcept override {
        if (boundary_idx < 0 || boundary_idx >= static_cast<int>(boundaries_.size())) return false;
        return boundaries_[static_cast<size_t>(boundary_idx)]->shared_ctx;
    }

    int BoundaryCount() const noexcept override {
        return static_cast<int>(boundaries_.size());
    }

private:
    enum class SlotState : uint8_t { Empty, Writing, Ready, Reading };

    struct Slot {
        std::mutex mu;
        std::condition_variable cv;
        SlotState state = SlotState::Empty;
        void* src_host = nullptr;
        void* dst_host = nullptr; // Non-null only when !shared_ctx
        size_t capacity = 0;
        size_t aux_offset = 0;
        TransferMeta meta{};
    };

    struct Boundary {
        Boundary(sycl::context sctx, sycl::context dctx)
            : src_sycl_ctx(std::move(sctx)),
              dst_sycl_ctx(std::move(dctx)),
              shared_ctx(src_sycl_ctx == dst_sycl_ctx) {}
        sycl::context src_sycl_ctx;
        sycl::context dst_sycl_ctx;
        bool shared_ctx = false;
        std::array<Slot, kNumSlots> slots;
    };

    Boundary& get_boundary(int idx) {
        if (idx < 0 || idx >= static_cast<int>(boundaries_.size())) {
            throw std::out_of_range("InterGpuTransport: invalid boundary index");
        }
        return *boundaries_[static_cast<size_t>(idx)];
    }

    static Slot& get_slot(Boundary& bnd, uint32_t slot_id) {
        if (slot_id >= kNumSlots) {
            throw std::out_of_range("InterGpuTransport: invalid slot_id");
        }
        return bnd.slots[slot_id];
    }

    void check_aborted() const {
        if (aborted_.load(std::memory_order_acquire)) {
            std::lock_guard<std::mutex> lock(abort_mu_);
            throw std::runtime_error(abort_reason_.empty() ? "InterGpuTransport aborted" : abort_reason_);
        }
    }

    static void free_slot_buffers(Boundary& bnd, Slot& slot) noexcept {
        if (slot.src_host) {
            try { sycl::free(slot.src_host, bnd.src_sycl_ctx); } catch (...) {}
            slot.src_host = nullptr;
        }
        if (slot.dst_host) {
            try { sycl::free(slot.dst_host, bnd.dst_sycl_ctx); } catch (...) {}
            slot.dst_host = nullptr;
        }
        slot.capacity = 0;
    }

    static void ensure_slot_locked(Boundary& bnd, Slot& slot, size_t need_bytes) {
        const size_t want = align_up(std::max<size_t>(need_bytes, 4096), 4096);
        if (slot.capacity >= want && slot.src_host != nullptr &&
            (bnd.shared_ctx || slot.dst_host != nullptr)) {
            return;
        }
        free_slot_buffers(bnd, slot);
        void* p_src = sycl::malloc_host(want, bnd.src_sycl_ctx);
        if (!p_src) {
            throw std::runtime_error("HostPinnedTransport: sycl::malloc_host failed for src slot");
        }
        void* p_dst = nullptr;
        if (!bnd.shared_ctx) {
            p_dst = sycl::malloc_host(want, bnd.dst_sycl_ctx);
            if (!p_dst) {
                sycl::free(p_src, bnd.src_sycl_ctx);
                throw std::runtime_error("HostPinnedTransport: sycl::malloc_host failed for dst slot");
            }
        }
        slot.src_host = p_src;
        slot.dst_host = p_dst;
        slot.capacity = want;
    }

    void free_scratch_pair() noexcept {
        for (int i = 0; i < 2; ++i) {
            if (scratch_src_[i] && scratch_src_ctx_.has_value()) {
                try { sycl::free(scratch_src_[i], *scratch_src_ctx_); } catch (...) {}
                scratch_src_[i] = nullptr;
            }
            if (scratch_dst_[i] && scratch_dst_ctx_.has_value()) {
                try { sycl::free(scratch_dst_[i], *scratch_dst_ctx_); } catch (...) {}
                scratch_dst_[i] = nullptr;
            }
        }
        scratch_cap_ = 0;
        scratch_src_ctx_.reset();
        scratch_dst_ctx_.reset();
    }

    void ensure_scratch_locked(const sycl::context& sctx, const sycl::context& dctx, size_t need_bytes) {
        const size_t want = align_up(std::max<size_t>(need_bytes, 4096), 4096);
        const bool same_ctx = (sctx == dctx);
        if (scratch_src_ctx_.has_value() && scratch_dst_ctx_.has_value() &&
            *scratch_src_ctx_ == sctx && *scratch_dst_ctx_ == dctx &&
            scratch_cap_ >= want && scratch_src_[0] && scratch_src_[1] &&
            (same_ctx || (scratch_dst_[0] && scratch_dst_[1]))) {
            return;
        }
        free_scratch_pair();
        scratch_src_ctx_.emplace(sctx);
        scratch_dst_ctx_.emplace(dctx);
        for (int i = 0; i < 2; ++i) {
            scratch_src_[i] = sycl::malloc_host(want, sctx);
            if (!scratch_src_[i]) {
                free_scratch_pair();
                throw std::runtime_error("HostPinnedTransport: scratch malloc_host failed");
            }
            if (!same_ctx) {
                scratch_dst_[i] = sycl::malloc_host(want, dctx);
                if (!scratch_dst_[i]) {
                    free_scratch_pair();
                    throw std::runtime_error("HostPinnedTransport: dst scratch malloc_host failed");
                }
            }
        }
        scratch_cap_ = want;
    }

    std::vector<std::unique_ptr<Boundary>> boundaries_;
    mutable std::mutex abort_mu_;
    std::atomic<bool> aborted_{false};
    std::string abort_reason_;

    std::mutex scratch_mu_;
    std::optional<sycl::context> scratch_src_ctx_;
    std::optional<sycl::context> scratch_dst_ctx_;
    std::array<void*, 2> scratch_src_{nullptr, nullptr};
    std::array<void*, 2> scratch_dst_{nullptr, nullptr};
    size_t scratch_cap_ = 0;
};

} // namespace

std::unique_ptr<InterGpuTransport> CreateHostPinnedTransport(
    const std::vector<Context*>& stage_contexts,
    size_t initial_slot_bytes) {
    return std::make_unique<HostPinnedTransport>(stage_contexts, initial_slot_bytes);
}

} // namespace aila::multigpu
