#pragma once

#include "BackendCapabilities.hpp"
#include "../core/Context.hpp"
#include "../core/ExecutionPolicy.hpp"
#include "../core/Tensor.hpp"
#include "../utils/SafeTensors.hpp"
#include "../lora/LoraLoader.hpp"
#include "types/Types.hpp"
#include <memory>
#include <string>
#include <vector>
#include <sycl/sycl.hpp>

// ForwardOptions is defined in include/types/Types.hpp.

class IModelBackend {
public:
    virtual ~IModelBackend() = default;

    // Immutable model-scoped execution policy resolved once before load().
    virtual void SetExecutionPolicy(const aila::ExecutionPolicy& policy) {
        (void)policy;
    }

    // Typed, non-owning opt-in capability accessors (return nullptr when unsupported).
    virtual ISessionCapability* AsSessionCapability() noexcept { return nullptr; }
    virtual const ISessionCapability* AsSessionCapability() const noexcept { return nullptr; }

    virtual IBatchDecodeCapability* AsBatchDecodeCapability() noexcept { return nullptr; }
    virtual const IBatchDecodeCapability* AsBatchDecodeCapability() const noexcept { return nullptr; }

    virtual ISpeculativeCapability* AsSpeculativeCapability() noexcept {
        return attached_speculative_.get();
    }
    virtual const ISpeculativeCapability* AsSpeculativeCapability() const noexcept {
        return attached_speculative_.get();
    }

    virtual IResidencyCapability* AsResidencyCapability() noexcept { return nullptr; }
    virtual const IResidencyCapability* AsResidencyCapability() const noexcept { return nullptr; }

    virtual IStateSnapshotCapability* AsStateSnapshotCapability() noexcept { return nullptr; }
    virtual const IStateSnapshotCapability* AsStateSnapshotCapability() const noexcept { return nullptr; }

    virtual IVisionCapability* AsVisionCapability() noexcept { return nullptr; }
    virtual const IVisionCapability* AsVisionCapability() const noexcept { return nullptr; }

    virtual IAuxiliaryModelCapability* AsAuxiliaryModelCapability() noexcept { return nullptr; }
    virtual const IAuxiliaryModelCapability* AsAuxiliaryModelCapability() const noexcept { return nullptr; }

    virtual IDiffusionCapability* AsDiffusionCapability() noexcept { return nullptr; }
    virtual const IDiffusionCapability* AsDiffusionCapability() const noexcept { return nullptr; }

    virtual IPipelineParallelCapability* AsPipelineParallelCapability() noexcept { return nullptr; }
    virtual const IPipelineParallelCapability* AsPipelineParallelCapability() const noexcept { return nullptr; }

    // Attaches a factory-created speculative capability adapter (DFlash2 / MTP / PP ping-pong).
    void AttachSpeculativeCapability(std::unique_ptr<ISpeculativeCapability> spec) noexcept {
        if (attached_speculative_) {
            attached_speculative_->Shutdown();
        }
        attached_speculative_ = std::move(spec);
    }

    // Releases attached auxiliary runtimes (speculative drafters, vision encoders)
    // in strict reverse order before backend weights/buffers are destroyed.
    virtual void ReleaseAttachedCapabilities() noexcept {
        if (attached_speculative_) {
            attached_speculative_->Shutdown();
            attached_speculative_.reset();
        }
        if (auto* vision = AsVisionCapability()) {
            vision->ReleaseVisionEncoder();
        }
    }

    virtual bool load(Context& ctx,
                      ModelWeights& weights,
                      const ModelSpec& spec,
                      int max_seq_len,
                      std::string* error_message) = 0;

    virtual bool apply_lora(Context&, const aila::lora::LoraAdapter&,
                            std::string* error_message = nullptr) {
        if (error_message) {
            *error_message = "LoRA is not supported by this model backend";
        }
        return false;
    }

    virtual Tensor& forward(Context& ctx, const int* token_ids_device, int seq_len) = 0;
    virtual bool supports_interior_checkpoint(int, int) const { return false; }
    // Backends may skip the output head when logits are not consumed.
    virtual Tensor& forward(Context& ctx, const int* token_ids_device, int seq_len,
                            const ForwardOptions&) {
        return forward(ctx, token_ids_device, seq_len);
    }
    virtual void reset() = 0;
    // Truncate cached state to new_len positions.  Returns true if the
    // truncation was clean (state is consistent at new_len so incremental
    // prefill can continue).  Returns false if a full reset was necessary
    // (caller must do a full prefill of all prompt tokens).
    virtual bool truncate_kv_cache(int new_len) = 0;
    virtual int get_current_context_len() const { return 0; }
    virtual int max_seq_len() const = 0;
    virtual int vocab_size() const = 0;
    virtual ModelFamily family() const = 0;

    virtual bool supports_vision_embedding_override() const { return false; }
    virtual void set_embedding_overrides(
        const std::vector<int>& positions,
        const std::vector<sycl::ext::oneapi::bfloat16>& embeddings,
        int hidden_size) {
        (void)positions;
        (void)embeddings;
        (void)hidden_size;
    }
    virtual void clear_embedding_overrides() {}
    virtual void set_mrope_positions(Context& ctx,
                                     const std::vector<int>& pos_t,
                                     const std::vector<int>& pos_h,
                                     const std::vector<int>& pos_w,
                                     int text_pos_delta) {
        (void)ctx;
        (void)pos_t;
        (void)pos_h;
        (void)pos_w;
        (void)text_pos_delta;
    }
    virtual void clear_mrope_positions() {}

protected:
    std::unique_ptr<ISpeculativeCapability> attached_speculative_;
};

