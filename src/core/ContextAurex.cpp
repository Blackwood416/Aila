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
    std::lock_guard<std::mutex> lock(aurex_mu_);
    if (!aurex_ctx_) {
        aurex_ctx_ = std::make_shared<aurex::Context>(
            q_, &aila_aurex_scratch_alloc, &aila_aurex_scratch_free, this);
    }
    return aurex_ctx_;
}

aurex::Context& Context::aurex() {
    return *aurex_shared();
}

size_t Context::trim_aurex_scratch() noexcept {
    std::shared_ptr<aurex::Context> ctxCopy;
    {
        std::lock_guard<std::mutex> lock(aurex_mu_);
        ctxCopy = aurex_ctx_;
    }
    if (!ctxCopy) return 0;
    try {
        return ctxCopy->trim_scratch();
    } catch (...) {
        return 0;
    }
}

void Context::detach_aurex_context() noexcept {
    std::shared_ptr<aurex::Context> doomed_aurex;
    {
        std::lock_guard<std::mutex> lock(aurex_mu_);
        doomed_aurex = std::move(aurex_ctx_);
    }
    if (!doomed_aurex) {
        return;
    }
    try {
        doomed_aurex->detach_external_scratch();
    } catch (...) {
    }
    doomed_aurex.reset();
}
