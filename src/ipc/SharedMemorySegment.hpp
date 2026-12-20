#pragma once

#include <cstddef>
#include <string>
#include <string_view>

namespace aila::ipc {

// Cross-process named shared memory segment for PD disaggregation KV/GDN state handoff.
// Windows uses pagefile-backed Local\<key> file mappings; POSIX uses shm_open(/<key>).
// Creator retains OS backing lifetime until Close() (or process exit) even after Unmap().
class SharedMemorySegment final {
public:
    SharedMemorySegment() = default;
    ~SharedMemorySegment();

    SharedMemorySegment(const SharedMemorySegment&) = delete;
    SharedMemorySegment& operator=(const SharedMemorySegment&) = delete;
    SharedMemorySegment(SharedMemorySegment&& other) noexcept;
    SharedMemorySegment& operator=(SharedMemorySegment&& other) noexcept;

    static bool IsValidKey(std::string_view key) noexcept;
    static SharedMemorySegment Create(std::string key, size_t byteSize);
    static SharedMemorySegment OpenReadOnly(std::string key, size_t byteSize);
    static SharedMemorySegment OpenReadOnlyFull(std::string key, size_t minByteSize);

    void PrefaultPages() noexcept;
    void Unmap() noexcept;
    void Close() noexcept;

    void* Data() noexcept { return data_; }
    const void* Data() const noexcept { return data_; }
    size_t Size() const noexcept { return size_; }
    const std::string& Key() const noexcept { return key_; }
    bool Valid() const noexcept { return valid_; }
    bool IsMapped() const noexcept { return data_ != nullptr; }

private:
    std::string key_;
    size_t size_ = 0;
    void* data_ = nullptr;
#ifdef _WIN32
    void* handle_ = nullptr;
#else
    int fd_ = -1;
#endif
    bool owner_ = false;
    bool valid_ = false;
};

} // namespace aila::ipc
