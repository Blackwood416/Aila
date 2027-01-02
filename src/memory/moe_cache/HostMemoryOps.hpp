#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#include <malloc.h>
#elif defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace aila::memory::moe_cache {

// Advisory prefetch for file-backed mmap ranges in bounded chunks so the OS
// queues asynchronous I/O instead of serializing demand faults.
inline void PrefetchSourceRange(const uint8_t* base, size_t bytes,
                                size_t chunk_bytes = (size_t(1) << 20)) noexcept {
    if (!base || bytes == 0) return;
    if (chunk_bytes == 0) chunk_bytes = size_t(1) << 20;
#ifdef _WIN32
    constexpr size_t kBatch = 64;
    WIN32_MEMORY_RANGE_ENTRY ranges[kBatch];
    const HANDLE process = GetCurrentProcess();
    size_t count = 0;
    for (size_t off = 0; off < bytes; off += chunk_bytes) {
        ranges[count].VirtualAddress = const_cast<uint8_t*>(base + off);
        ranges[count].NumberOfBytes = std::min(chunk_bytes, bytes - off);
        if (++count == kBatch) {
            PrefetchVirtualMemory(process, count, ranges, 0);
            count = 0;
        }
    }
    if (count > 0) {
        PrefetchVirtualMemory(process, count, ranges, 0);
    }
#elif defined(__linux__)
    static const long page = sysconf(_SC_PAGESIZE);
    if (page <= 0) return;
    const auto address = reinterpret_cast<uintptr_t>(base);
    const size_t prefix = address % static_cast<size_t>(page);
    const auto start = address - prefix;
    const size_t chunk = std::max<size_t>(1, chunk_bytes / static_cast<size_t>(page)) *
                         static_cast<size_t>(page);
    for (size_t off = 0; off < bytes + prefix; off += chunk) {
        madvise(reinterpret_cast<void*>(start + off),
                std::min(chunk, bytes + prefix - off), MADV_WILLNEED);
    }
#else
    (void)base;
    (void)bytes;
    (void)chunk_bytes;
#endif
}

inline void TrimProcessWorkingSet() noexcept {
#ifdef _WIN32
    SetProcessWorkingSetSize(GetCurrentProcess(), SIZE_T(-1), SIZE_T(-1));
#endif
}

inline uint64_t QueryHostAvailableRamBytes() noexcept {
#ifdef _WIN32
    MEMORYSTATUSEX st{};
    st.dwLength = sizeof(st);
    if (GlobalMemoryStatusEx(&st)) {
        return static_cast<uint64_t>(st.ullAvailPhys);
    }
#endif
    return 0;
}

struct ProcessMemorySample {
    double working_set_mib = 0.0;
    double private_mib = 0.0;
    unsigned long page_faults = 0;
    bool valid = false;
};

inline ProcessMemorySample SampleProcessMemory() noexcept {
    ProcessMemorySample sample{};
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS_EX counters{};
    if (GetProcessMemoryInfo(GetCurrentProcess(),
                             reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&counters),
                             sizeof(counters))) {
        sample.working_set_mib = static_cast<double>(counters.WorkingSetSize) / 1048576.0;
        sample.private_mib = static_cast<double>(counters.PrivateUsage) / 1048576.0;
        sample.page_faults = counters.PageFaultCount;
        sample.valid = true;
    }
#endif
    return sample;
}

inline void* PlatformAlignedAlloc(size_t alignment, size_t bytes) noexcept {
    if (bytes == 0) return nullptr;
    if (alignment < sizeof(void*)) alignment = sizeof(void*);
#ifdef _WIN32
    return _aligned_malloc(bytes, alignment);
#else
    const size_t padded = ((bytes + alignment - 1) / alignment) * alignment;
    return std::aligned_alloc(alignment, padded);
#endif
}

inline void PlatformAlignedFree(void* ptr) noexcept {
    if (!ptr) return;
#ifdef _WIN32
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}

// Non-temporal AVX2 streaming copy into pinned DMA staging buffers to avoid
// polluting CPU L3 cache with cold-expert weights. Caller calls StreamCopyFence()
// once after a batch of copies before submitting H2D DMA.
inline void StreamCopyToPinned(uint8_t* dst, const uint8_t* src, size_t bytes) noexcept {
    if (!dst || !src || bytes == 0) return;
#if defined(__AVX2__)
    if ((reinterpret_cast<uintptr_t>(dst) & 31u) == 0 && bytes >= 256) {
        size_t i = 0;
        for (; i + 128 <= bytes; i += 128) {
            __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
            __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 32));
            __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 64));
            __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 96));
            _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i), v0);
            _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i + 32), v1);
            _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i + 64), v2);
            _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i + 96), v3);
        }
        for (; i + 32 <= bytes; i += 32) {
            __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
            _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i), v);
        }
        if (i < bytes) {
            std::memcpy(dst + i, src + i, bytes - i);
        }
        return;
    }
#endif
    std::memcpy(dst, src, bytes);
}

inline void StreamCopyFence() noexcept {
#if defined(__AVX2__)
    _mm_sfence();
#endif
}

} // namespace aila::memory::moe_cache
