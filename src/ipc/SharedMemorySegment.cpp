#include "ipc/SharedMemorySegment.hpp"

#include <algorithm>
#include <cctype>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include "base/CpuCorePartition.hpp"

namespace aila::ipc {

namespace {

constexpr size_t kMaxShmKeyLen = 96;

#ifdef _WIN32
std::wstring Win32MappingName(std::string_view key) {
    std::wstring name = L"Local\\";
    name.reserve(name.size() + key.size());
    for (unsigned char ch : key) {
        name.push_back(static_cast<wchar_t>(ch));
    }
    return name;
}

std::string FormatWin32Error(const char* op, std::string_view key, DWORD err) {
    return std::string("SharedMemorySegment::") + op + "(" + std::string(key) +
           ") failed with Win32 error " + std::to_string(static_cast<unsigned long>(err));
}
#else
std::string PosixShmName(std::string_view key) {
    std::string name;
    name.reserve(key.size() + 1);
    name.push_back('/');
    name.append(key.data(), key.size());
    return name;
}

std::string FormatErrnoError(const char* op, std::string_view key, int err) {
    return std::string("SharedMemorySegment::") + op + "(" + std::string(key) +
           ") failed: " + std::strerror(err);
}
#endif

} // namespace

bool SharedMemorySegment::IsValidKey(std::string_view key) noexcept {
    if (key.empty() || key.size() > kMaxShmKeyLen) return false;
    for (unsigned char ch : key) {
        const bool ok = std::isalnum(ch) || ch == '_' || ch == '-' || ch == '.';
        if (!ok) return false;
    }
    if (key == "." || key == "..") return false;
    return true;
}

SharedMemorySegment::~SharedMemorySegment() {
    Close();
}

SharedMemorySegment::SharedMemorySegment(SharedMemorySegment&& other) noexcept
    : key_(std::move(other.key_)),
      size_(other.size_),
      data_(other.data_),
#ifdef _WIN32
      handle_(other.handle_),
#else
      fd_(other.fd_),
#endif
      owner_(other.owner_),
      valid_(other.valid_) {
    other.size_ = 0;
    other.data_ = nullptr;
#ifdef _WIN32
    other.handle_ = nullptr;
#else
    other.fd_ = -1;
#endif
    other.owner_ = false;
    other.valid_ = false;
}

SharedMemorySegment& SharedMemorySegment::operator=(SharedMemorySegment&& other) noexcept {
    if (this == &other) return *this;
    Close();
    key_ = std::move(other.key_);
    size_ = other.size_;
    data_ = other.data_;
#ifdef _WIN32
    handle_ = other.handle_;
    other.handle_ = nullptr;
#else
    fd_ = other.fd_;
    other.fd_ = -1;
#endif
    owner_ = other.owner_;
    valid_ = other.valid_;
    other.size_ = 0;
    other.data_ = nullptr;
    other.owner_ = false;
    other.valid_ = false;
    return *this;
}

void SharedMemorySegment::Unmap() noexcept {
    if (!data_) return;
#ifdef _WIN32
    ::UnmapViewOfFile(data_);
#else
    ::munmap(data_, size_);
#endif
    data_ = nullptr;
}

void SharedMemorySegment::Close() noexcept {
    Unmap();
#ifdef _WIN32
    if (handle_) {
        ::CloseHandle(static_cast<HANDLE>(handle_));
        handle_ = nullptr;
    }
#else
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
    if (owner_ && !key_.empty()) {
        const std::string posixName = PosixShmName(key_);
        ::shm_unlink(posixName.c_str());
    }
#endif
    owner_ = false;
    valid_ = false;
    size_ = 0;
    key_.clear();
}

SharedMemorySegment SharedMemorySegment::Create(std::string key, size_t byteSize) {
    if (!IsValidKey(key)) {
        throw std::invalid_argument("Invalid shared memory key: " + key);
    }
    if (byteSize == 0) {
        throw std::invalid_argument("Shared memory size must be positive");
    }

    SharedMemorySegment seg;
    seg.key_ = std::move(key);
    seg.size_ = byteSize;
    seg.owner_ = true;

#ifdef _WIN32
    const uint64_t sz = static_cast<uint64_t>(byteSize);
    const DWORD hi = static_cast<DWORD>(sz >> 32u);
    const DWORD lo = static_cast<DWORD>(sz & 0xFFFFFFFFull);
    const std::wstring wname = Win32MappingName(seg.key_);
    HANDLE h = ::CreateFileMappingW(
        INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE, hi, lo, wname.c_str());
    const DWORD lastErr = ::GetLastError();
    if (!h) {
        throw std::runtime_error(FormatWin32Error("CreateFileMappingW", seg.key_, lastErr));
    }
    if (lastErr == ERROR_ALREADY_EXISTS) {
        ::CloseHandle(h);
        throw std::runtime_error("SharedMemorySegment::Create: key already exists: " + seg.key_);
    }
    seg.handle_ = h;
    seg.valid_ = true;
    void* ptr = ::MapViewOfFile(h, FILE_MAP_ALL_ACCESS, 0, 0, byteSize);
    if (!ptr) {
        const DWORD mapErr = ::GetLastError();
        seg.Close();
        throw std::runtime_error(FormatWin32Error("MapViewOfFile", seg.key_, mapErr));
    }
    seg.data_ = ptr;
#else
    const std::string posixName = PosixShmName(seg.key_);
    int fd = ::shm_open(posixName.c_str(), O_CREAT | O_EXCL | O_RDWR, 0600);
    if (fd < 0) {
        throw std::runtime_error(FormatErrnoError("shm_open", seg.key_, errno));
    }
    seg.fd_ = fd;
    seg.valid_ = true;
    if (::ftruncate(fd, static_cast<off_t>(byteSize)) != 0) {
        const int err = errno;
        seg.Close();
        throw std::runtime_error(FormatErrnoError("ftruncate", seg.key_, err));
    }
    void* ptr = ::mmap(nullptr, byteSize, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (ptr == MAP_FAILED) {
        const int err = errno;
        seg.Close();
        throw std::runtime_error(FormatErrnoError("mmap", seg.key_, err));
    }
    seg.data_ = ptr;
#endif
    return seg;
}

SharedMemorySegment SharedMemorySegment::OpenReadOnly(std::string key, size_t byteSize) {
    if (!IsValidKey(key)) {
        throw std::invalid_argument("Invalid shared memory key: " + key);
    }
    if (byteSize == 0) {
        throw std::invalid_argument("Shared memory size must be positive");
    }

    SharedMemorySegment seg;
    seg.key_ = std::move(key);
    seg.size_ = byteSize;
    seg.owner_ = false;

#ifdef _WIN32
    const std::wstring wname = Win32MappingName(seg.key_);
    HANDLE h = ::OpenFileMappingW(FILE_MAP_READ, FALSE, wname.c_str());
    if (!h) {
        throw std::runtime_error(FormatWin32Error("OpenFileMappingW", seg.key_, ::GetLastError()));
    }
    seg.handle_ = h;
    seg.valid_ = true;
    void* ptr = ::MapViewOfFile(h, FILE_MAP_READ, 0, 0, byteSize);
    if (!ptr) {
        const DWORD mapErr = ::GetLastError();
        seg.Close();
        throw std::runtime_error(FormatWin32Error("MapViewOfFile", seg.key_, mapErr));
    }
    seg.data_ = ptr;
#else
    const std::string posixName = PosixShmName(seg.key_);
    int fd = ::shm_open(posixName.c_str(), O_RDONLY, 0);
    if (fd < 0) {
        throw std::runtime_error(FormatErrnoError("shm_open", seg.key_, errno));
    }
    seg.fd_ = fd;
    seg.valid_ = true;
    struct stat st{};
    if (::fstat(fd, &st) != 0) {
        const int err = errno;
        seg.Close();
        throw std::runtime_error(FormatErrnoError("fstat", seg.key_, err));
    }
    if (st.st_size < 0 || static_cast<size_t>(st.st_size) < byteSize) {
        seg.Close();
        throw std::runtime_error("SharedMemorySegment::OpenReadOnly: segment smaller than expected");
    }
    void* ptr = ::mmap(nullptr, byteSize, PROT_READ, MAP_SHARED, fd, 0);
    if (ptr == MAP_FAILED) {
        const int err = errno;
        seg.Close();
        throw std::runtime_error(FormatErrnoError("mmap", seg.key_, err));
    }
    seg.data_ = ptr;
#endif
    return seg;
}

namespace {

class PrefaultPool final {
public:
    PrefaultPool() {
        const auto plan = ops::cpu::CpuCorePartitionInfo();
        const int partition_cores = plan.partitioned ? plan.count : plan.total;
        total_threads_ = static_cast<size_t>(std::max(1, std::min(6, partition_cores)));
        const size_t bg_workers = total_threads_ > 1 ? total_threads_ - 1 : 0;
        workers_.reserve(bg_workers);
        try {
            for (size_t idx = 0; idx < bg_workers; ++idx) {
                workers_.emplace_back([this, idx] { WorkerLoop(idx); });
            }
        } catch (...) {
            // Keep whichever workers started successfully; Prefault() adapts to workers_.size().
        }
        total_threads_ = workers_.size() + 1;
    }

    ~PrefaultPool() {
        {
            std::lock_guard<std::mutex> lock(job_mutex_);
            stopping_ = true;
        }
        work_cv_.notify_all();
        for (auto& worker : workers_) {
            if (worker.joinable()) {
                try { worker.join(); } catch (...) {}
            }
        }
    }

    PrefaultPool(const PrefaultPool&) = delete;
    PrefaultPool& operator=(const PrefaultPool&) = delete;

    void Prefault(volatile uint8_t* ptr, size_t page_count) noexcept {
        std::lock_guard<std::mutex> run_lock(run_mutex_);
        const size_t active_threads = std::min(total_threads_, std::max<size_t>(1, page_count));
        if (active_threads <= 1 || workers_.empty()) {
            TouchRange(ptr, 0, page_count);
            return;
        }
        const size_t pages_per_worker = (page_count + active_threads - 1) / active_threads;
        const size_t bg_count = active_threads - 1;
        {
            std::lock_guard<std::mutex> lock(job_mutex_);
            current_ptr_ = ptr;
            current_page_count_ = page_count;
            current_pages_per_worker_ = pages_per_worker;
            active_workers_ = bg_count;
            remaining_workers_ = bg_count;
            ++generation_;
        }
        work_cv_.notify_all();
        TouchRange(ptr, 0, std::min(page_count, pages_per_worker));
        {
            std::unique_lock<std::mutex> lock(job_mutex_);
            done_cv_.wait(lock, [this] { return remaining_workers_ == 0; });
            current_ptr_ = nullptr;
            current_page_count_ = 0;
            active_workers_ = 0;
        }
    }

private:
    static void TouchRange(volatile uint8_t* ptr, size_t page_begin, size_t page_end) noexcept {
        for (size_t p = page_begin; p < page_end; ++p) {
            ptr[p * 4096u] = 0;
        }
    }

    void WorkerLoop(size_t worker_idx) noexcept {
        uint64_t seen_gen = 0;
        for (;;) {
            volatile uint8_t* ptr = nullptr;
            size_t begin = 0;
            size_t end = 0;
            bool participated = false;
            {
                std::unique_lock<std::mutex> lock(job_mutex_);
                work_cv_.wait(lock, [this, seen_gen] { return stopping_ || generation_ != seen_gen; });
                if (stopping_) return;
                seen_gen = generation_;
                if (worker_idx < active_workers_) {
                    participated = true;
                    const size_t chunk_idx = worker_idx + 1;
                    begin = chunk_idx * current_pages_per_worker_;
                    if (begin < current_page_count_) {
                        end = std::min(current_page_count_, begin + current_pages_per_worker_);
                        ptr = current_ptr_;
                    }
                }
            }
            if (ptr && begin < end) {
                TouchRange(ptr, begin, end);
            }
            if (participated) {
                std::lock_guard<std::mutex> lock(job_mutex_);
                if (--remaining_workers_ == 0) {
                    done_cv_.notify_one();
                }
            }
        }
    }

    size_t total_threads_ = 1;
    std::mutex run_mutex_;
    std::mutex job_mutex_;
    std::condition_variable work_cv_;
    std::condition_variable done_cv_;
    std::vector<std::thread> workers_;
    volatile uint8_t* current_ptr_ = nullptr;
    size_t current_page_count_ = 0;
    size_t current_pages_per_worker_ = 0;
    size_t active_workers_ = 0;
    size_t remaining_workers_ = 0;
    uint64_t generation_ = 0;
    bool stopping_ = false;
};

PrefaultPool& GetPrefaultPool() {
    static PrefaultPool pool;
    return pool;
}

} // namespace

void SharedMemorySegment::PrefaultPages() noexcept {
    if (!owner_ || !data_ || size_ == 0) return;
    volatile uint8_t* ptr = static_cast<volatile uint8_t*>(data_);
    constexpr size_t kPageBytes = 4096u;
    constexpr size_t kParallelThresholdBytes = 16ull << 20;
    const size_t page_count = (size_ + kPageBytes - 1) / kPageBytes;
    if (size_ < kParallelThresholdBytes || page_count <= 1) {
        for (size_t p = 0; p < page_count; ++p) {
            ptr[p * kPageBytes] = 0;
        }
        ptr[size_ - 1] = 0;
        return;
    }
    try {
        GetPrefaultPool().Prefault(ptr, page_count);
    } catch (...) {
        for (size_t p = 0; p < page_count; ++p) {
            ptr[p * kPageBytes] = 0;
        }
    }
    ptr[size_ - 1] = 0;
}

SharedMemorySegment SharedMemorySegment::OpenReadOnlyFull(std::string key, size_t minByteSize) {
    if (!IsValidKey(key)) {
        throw std::invalid_argument("Invalid shared memory key: " + key);
    }
    if (minByteSize == 0) {
        throw std::invalid_argument("Shared memory minByteSize must be positive");
    }

    SharedMemorySegment seg;
    seg.key_ = std::move(key);
    seg.owner_ = false;

#ifdef _WIN32
    const std::wstring wname = Win32MappingName(seg.key_);
    HANDLE h = ::OpenFileMappingW(FILE_MAP_READ, FALSE, wname.c_str());
    if (!h) {
        throw std::runtime_error(FormatWin32Error("OpenFileMappingW", seg.key_, ::GetLastError()));
    }
    seg.handle_ = h;
    seg.valid_ = true;
    void* ptr = ::MapViewOfFile(h, FILE_MAP_READ, 0, 0, 0);
    if (!ptr) {
        const DWORD mapErr = ::GetLastError();
        seg.Close();
        throw std::runtime_error(FormatWin32Error("MapViewOfFile", seg.key_, mapErr));
    }
    MEMORY_BASIC_INFORMATION mbi{};
    if (::VirtualQuery(ptr, &mbi, sizeof(mbi)) == 0 || mbi.RegionSize < minByteSize) {
        ::UnmapViewOfFile(ptr);
        seg.Close();
        throw std::runtime_error("SharedMemorySegment::OpenReadOnlyFull: mapped region smaller than minByteSize");
    }
    seg.data_ = ptr;
    seg.size_ = mbi.RegionSize;
#else
    const std::string posixName = PosixShmName(seg.key_);
    int fd = ::shm_open(posixName.c_str(), O_RDONLY, 0);
    if (fd < 0) {
        throw std::runtime_error(FormatErrnoError("shm_open", seg.key_, errno));
    }
    seg.fd_ = fd;
    seg.valid_ = true;
    struct stat st{};
    if (::fstat(fd, &st) != 0) {
        const int err = errno;
        seg.Close();
        throw std::runtime_error(FormatErrnoError("fstat", seg.key_, err));
    }
    if (st.st_size < 0 || static_cast<size_t>(st.st_size) < minByteSize) {
        seg.Close();
        throw std::runtime_error("SharedMemorySegment::OpenReadOnlyFull: segment smaller than minByteSize");
    }
    const size_t fullSize = static_cast<size_t>(st.st_size);
    void* ptr = ::mmap(nullptr, fullSize, PROT_READ, MAP_SHARED, fd, 0);
    if (ptr == MAP_FAILED) {
        const int err = errno;
        seg.Close();
        throw std::runtime_error(FormatErrnoError("mmap", seg.key_, err));
    }
    seg.data_ = ptr;
    seg.size_ = fullSize;
#endif
    return seg;
}

} // namespace aila::ipc
