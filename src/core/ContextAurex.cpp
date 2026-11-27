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

aurex::Context& Context::aurex() {
    async_errors_->Rethrow();
    CheckTrace();
    if (!aurex_ctx_) {
        aurex_ctx_ = std::make_shared<aurex::Context>(
            q_, &aila_aurex_scratch_alloc, &aila_aurex_scratch_free, this);
    }
    return *aurex_ctx_;
}
