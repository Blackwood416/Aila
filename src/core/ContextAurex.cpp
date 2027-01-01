#include "core/Context.hpp"

#include <aurex/context.hpp>

namespace {

void* aila_aurex_scratch_alloc(size_t bytes, void* user_data) {
    return static_cast<Context*>(user_data)->alloc_device(bytes);
}

void aila_aurex_scratch_free(void* ptr, void* user_data) {
    static_cast<Context*>(user_data)->free_device(ptr);
}

} // namespace

std::shared_ptr<aurex::Context> Context::aurex_shared() {
    async_errors_->Rethrow();
    CheckTrace();
    if (!aurex_ctx_) {
        aurex_ctx_ = std::make_shared<aurex::Context>(
            q_, &aila_aurex_scratch_alloc, &aila_aurex_scratch_free, this);
    }
    return aurex_ctx_;
}

aurex::Context& Context::aurex() {
    return *aurex_shared();
}

void Context::detach_aurex_context() noexcept {
    if (!aurex_ctx_) {
        return;
    }
    try {
        aurex_ctx_->detach_external_scratch();
    } catch (...) {
    }
    aurex_ctx_.reset();
}
