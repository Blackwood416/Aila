#include "utils/EnvUtils.hpp"

#ifdef _WIN32
// Execute during C runtime initialization (.CRT$XIU), before C++ static
// constructors (.CRT$XCU, including __sycl_register_lib) trigger delay-load
// of sycl*.dll. Under oneAPI 2026.2 (sycl9.dll), loading sycl9.dll eagerly
// loads ur_adapter_level_zero.dll whose DllMain static initializer caches
// UR_L0_BATCH_SIZE once via getenv(); configuring defaults in main() runs
// after that static initializer and falls back to dynamic batching (4..16).
#pragma section(".CRT$XIU", read)
extern "C" {
int __cdecl aila_early_sycl_env_init() {
    aila::env::configure_sycl_runtime_defaults();
    return 0;
}

__declspec(allocate(".CRT$XIU"))
extern int (__cdecl * const aila_early_sycl_env_init_ptr)() = aila_early_sycl_env_init;
}
#endif
