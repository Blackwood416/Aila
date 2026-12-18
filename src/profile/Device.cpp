#include "Device.hpp"
#include "Profiling.hpp"
#include "../utils/DxgiMemory.hpp"
#include "../utils/EnvUtils.hpp"
#include <string>

int CheckDevice()
{
    aila::env::ensure_sycl_runtime_initialized();
    aila::EnsureLocalVramMonitorInitialized();
    sycl::queue q(sycl::default_selector_v);
    auto dev = q.get_device();
    AILA_LOG_INFO("[Context] Device: %s",
                  dev.get_info<sycl::info::device::name>().c_str());
    AILA_LOG_INFO("[Context] Global memory: %llu MB",
                  (unsigned long long)(dev.get_info<sycl::info::device::global_mem_size>() / (1024*1024)));
    return 0;
}
