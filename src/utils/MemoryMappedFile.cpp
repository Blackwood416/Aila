// MemoryMappedFile.cpp
#include <stdexcept>            // 具体的实现逻辑需要用到的库在这里引入
#include "MemoryMappedFile.hpp" // 必须包含自己的头文件

#ifdef _WIN32
// 1. 实现构造函数 (注意这里的初始化列表)
MemoryMappedFile::MemoryMappedFile(const std::string& filepath) 
    : hFile(INVALID_HANDLE_VALUE), hMapping(NULL), mappedData(nullptr), fileSize(0) 
{
    hFile = CreateFileA(filepath.c_str(), GENERIC_READ, FILE_SHARE_READ, NULL, 
                        OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, NULL);
    if (hFile == INVALID_HANDLE_VALUE) {
        throw std::runtime_error("无法打开文件: " + filepath);
    }

    LARGE_INTEGER size;
    if (!GetFileSizeEx(hFile, &size)) {
        cleanup();
        throw std::runtime_error("无法获取文件大小");
    }
    fileSize = static_cast<size_t>(size.QuadPart);

    if (fileSize == 0) return;

    hMapping = CreateFileMappingA(hFile, NULL, PAGE_READONLY, 0, 0, NULL);
    if (hMapping == NULL) {
        cleanup();
        throw std::runtime_error("创建文件映射失败");
    }

    mappedData = MapViewOfFile(hMapping, FILE_MAP_READ, 0, 0, 0);
    if (mappedData == nullptr) {
        cleanup();
        throw std::runtime_error("映射文件视图失败");
    }
}

// 2. 实现析构函数
MemoryMappedFile::~MemoryMappedFile() {
    cleanup();
}

// 3. 实现移动构造函数
MemoryMappedFile::MemoryMappedFile(MemoryMappedFile&& other) noexcept 
    : hFile(other.hFile), hMapping(other.hMapping), mappedData(other.mappedData), fileSize(other.fileSize) 
{
    other.hFile = INVALID_HANDLE_VALUE;
    other.hMapping = NULL;
    other.mappedData = nullptr;
    other.fileSize = 0;
}

// 4. 实现私有清理方法
void MemoryMappedFile::cleanup() noexcept {
    if (mappedData != nullptr) {
        UnmapViewOfFile(mappedData);
        mappedData = nullptr;
    }
    if (hMapping != NULL) {
        CloseHandle(hMapping);
        hMapping = NULL;
    }
    if (hFile != INVALID_HANDLE_VALUE) {
        CloseHandle(hFile);
        hFile = INVALID_HANDLE_VALUE;
    }
}
#else
#include <cerrno>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <system_error>
#include <unistd.h>
#include <utility>

MemoryMappedFile::MemoryMappedFile(const std::string& path)
    : mappedData(nullptr), fileSize(0) {
    const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) throw std::system_error(errno, std::generic_category(), path);
    struct stat st{};
    if (fstat(fd, &st) < 0) {
        const int error = errno;
        close(fd);
        throw std::system_error(error, std::generic_category(), path);
    }
    fileSize = st.st_size;
    if (fileSize) {
        mappedData = mmap(nullptr, fileSize, PROT_READ, MAP_PRIVATE, fd, 0);
        if (mappedData != MAP_FAILED) {
            (void)madvise(const_cast<void*>(mappedData), fileSize, MADV_SEQUENTIAL);
        }
    }
    const int error = errno;
    close(fd);
    if (mappedData == MAP_FAILED) throw std::system_error(error, std::generic_category(), path);
}

MemoryMappedFile::MemoryMappedFile(MemoryMappedFile&& other) noexcept
    : mappedData(std::exchange(other.mappedData, nullptr)), fileSize(std::exchange(other.fileSize, 0)) {}

MemoryMappedFile::~MemoryMappedFile() {
    if (mappedData) munmap(const_cast<void*>(mappedData), fileSize);
}
#endif
