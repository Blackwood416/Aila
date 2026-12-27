#include "Device.hpp"
#include "base/Profiling.hpp"
#ifdef __linux__
#include "base/DxgiMemory.hpp"
#include "base/EnvUtils.hpp"
#endif
#include <string>

int CheckDevice()
{
#ifdef __linux__
    aila::env::ensure_sycl_runtime_initialized();
    aila::EnsureLocalVramMonitorInitialized();
#endif
    sycl::queue q(sycl::default_selector_v);
    auto dev = q.get_device();
    AILA_LOG_INFO("[Context] Device: %s",
                  dev.get_info<sycl::info::device::name>().c_str());
    AILA_LOG_INFO("[Context] Global memory: %llu MB",
                  (unsigned long long)(dev.get_info<sycl::info::device::global_mem_size>() / (1024*1024)));
    return 0;
}
