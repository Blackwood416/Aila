#include "server/ModelWeightPrefetcher.hpp"

#include <algorithm>
#include <chrono>
#include <fstream>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif defined(__linux__)
#include <fcntl.h>
#include <unistd.h>
#endif

namespace aila::server {
namespace {

uint64_t ElapsedSinceMs(std::chrono::steady_clock::time_point t0) noexcept {
    return static_cast<uint64_t>(std::max<int64_t>(
        0, std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::steady_clock::now() - t0).count()));
}

bool HasSafetensorsExtension(const std::filesystem::path& p) {
    std::string ext = p.extension().u8string();
    for (char& ch : ext) {
        if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
    }
    return ext == ".safetensors";
}

} // namespace

ModelWeightPrefetcher::~ModelWeightPrefetcher() {
    CancelAndJoin();
}

uint64_t ModelWeightPrefetcher::QueryAvailableHostRamBytes() noexcept {
#ifdef _WIN32
    MEMORYSTATUSEX st{};
    st.dwLength = sizeof(st);
    if (GlobalMemoryStatusEx(&st)) {
        return static_cast<uint64_t>(st.ullAvailPhys);
    }
    return 0;
#elif defined(__linux__)
    std::ifstream in("/proc/meminfo");
    std::string key;
    uint64_t kb = 0;
    std::string unit;
    while (in >> key >> kb >> unit) {
        if (key == "MemAvailable:") {
            return kb * 1024ULL;
        }
    }
    return 0;
#else
    return 0;
#endif
}

WeightPrefetchStatus ModelWeightPrefetcher::Start(const std::filesystem::path& modelDir,
                                                  const WeightPrefetchOptions& opts,
                                                  bool* alreadyRunningOut) {
    std::vector<std::filesystem::path> dirs;
    if (!modelDir.empty()) dirs.push_back(modelDir);
    return Start(std::move(dirs), opts, alreadyRunningOut);
}

WeightPrefetchStatus ModelWeightPrefetcher::Start(std::vector<std::filesystem::path> modelDirs,
                                                  const WeightPrefetchOptions& opts,
                                                  bool* alreadyRunningOut) {
    if (alreadyRunningOut) *alreadyRunningOut = false;
    std::thread staleThread;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (status_.state == WeightPrefetchState::Running) {
            if (alreadyRunningOut) *alreadyRunningOut = true;
            return status_;
        }
        if (worker_.joinable()) {
            staleThread = std::move(worker_);
        }
    }
    if (staleThread.joinable()) {
        staleThread.join();
    }

    std::lock_guard<std::mutex> lock(mutex_);
    if (status_.state == WeightPrefetchState::Running) {
        if (alreadyRunningOut) *alreadyRunningOut = true;
        return status_;
    }
    cancelRequested_.store(false, std::memory_order_release);
    status_ = WeightPrefetchStatus{};
    status_.state = WeightPrefetchState::Running;
    status_.availRamBytes = QueryAvailableHostRamBytes();
    worker_ = std::thread(&ModelWeightPrefetcher::RunWorker, this, std::move(modelDirs), opts);
    return status_;
}

void ModelWeightPrefetcher::Cancel() noexcept {
    cancelRequested_.store(true, std::memory_order_release);
}

void ModelWeightPrefetcher::CancelAndJoin() noexcept {
    cancelRequested_.store(true, std::memory_order_release);
    std::thread toJoin;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (worker_.joinable()) {
            toJoin = std::move(worker_);
        }
    }
    if (toJoin.joinable()) {
        toJoin.join();
    }
}

WeightPrefetchStatus ModelWeightPrefetcher::Snapshot() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return status_;
}

void ModelWeightPrefetcher::RunWorker(std::vector<std::filesystem::path> modelDirs, WeightPrefetchOptions opts) {
    const auto t0 = std::chrono::steady_clock::now();
#ifdef _WIN32
    // Lower thread priority so background page-cache warming never preempts active GPU tools (e.g. ComfyUI).
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
#endif

    auto finishWith = [&](WeightPrefetchState finalState, std::string err = {}) {
        std::lock_guard<std::mutex> lock(mutex_);
        status_.state = finalState;
        status_.elapsedMs = ElapsedSinceMs(t0);
        status_.availRamBytes = QueryAvailableHostRamBytes();
        if (!err.empty()) status_.lastError = std::move(err);
    };

    try {
        struct ShardFile {
            std::filesystem::path path;
            uint64_t size = 0;
        };
        std::vector<ShardFile> files;
        bool anyExistingDir = false;
        for (const auto& modelDir : modelDirs) {
            std::error_code ec;
            if (modelDir.empty() || !std::filesystem::exists(modelDir, ec)) continue;
            anyExistingDir = true;
            std::vector<ShardFile> dirFiles;
            if (std::filesystem::is_regular_file(modelDir, ec)) {
                if (HasSafetensorsExtension(modelDir)) {
                    const uint64_t sz = std::filesystem::file_size(modelDir, ec);
                    if (!ec && sz > 0) dirFiles.push_back({modelDir, sz});
                }
            } else if (std::filesystem::is_directory(modelDir, ec)) {
                for (const auto& entry : std::filesystem::directory_iterator(modelDir, ec)) {
                    if (ec) break;
                    if (opts.skipSymlinks && entry.is_symlink(ec)) continue;
                    if (!entry.is_regular_file(ec)) continue;
                    if (!HasSafetensorsExtension(entry.path())) continue;
                    const uint64_t sz = entry.file_size(ec);
                    if (!ec && sz > 0) {
                        dirFiles.push_back({entry.path(), sz});
                    }
                }
            }
            std::sort(dirFiles.begin(), dirFiles.end(), [](const ShardFile& a, const ShardFile& b) {
                return a.path.filename().u8string() < b.path.filename().u8string();
            });
            files.insert(files.end(), dirFiles.begin(), dirFiles.end());
        }
        if (!anyExistingDir) {
            finishWith(WeightPrefetchState::Failed, "Model directory does not exist");
            return;
        }

        uint64_t totalBytes = 0;
        for (const auto& f : files) totalBytes += f.size;
        if (opts.maxBytes > 0 && totalBytes > opts.maxBytes) {
            totalBytes = opts.maxBytes;
        }
        {
            std::lock_guard<std::mutex> lock(mutex_);
            status_.filesTotal = files.size();
            status_.bytesTotal = totalBytes;
            status_.elapsedMs = ElapsedSinceMs(t0);
        }

        if (files.empty()) {
            finishWith(WeightPrefetchState::Completed);
            return;
        }

        constexpr size_t kChunkBytes = 4ULL << 20;      // 4 MiB sequential read chunk
        constexpr uint64_t kRamCheckStride = 64ULL << 20; // check available RAM every 64 MiB

        auto checkRamHeadroom = [&]() -> bool {
            if (opts.minFreeRamBytes == 0) return true;
            const uint64_t avail = QueryAvailableHostRamBytes();
            if (avail > 0 && avail < opts.minFreeRamBytes) {
                std::lock_guard<std::mutex> lock(mutex_);
                status_.availRamBytes = avail;
                return false;
            }
            return true;
        };

        if (!checkRamHeadroom()) {
            finishWith(WeightPrefetchState::StoppedLowRam);
            return;
        }

        std::atomic<size_t> nextFileIdx{0};
        std::atomic<uint64_t> totalReadAtomic{0};
        std::atomic<uint64_t> filesDoneAtomic{0};
        std::atomic<bool> lowRamTriggered{false};
        const size_t numReaders = std::min<size_t>(2u, files.size());

        auto readerFn = [&]() {
#ifdef _WIN32
            SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
#endif
            std::vector<uint8_t> buf(kChunkBytes);
            uint64_t bytesSinceRamCheck = 0;
            while (!cancelRequested_.load(std::memory_order_acquire) &&
                   !lowRamTriggered.load(std::memory_order_acquire)) {
                const size_t idx = nextFileIdx.fetch_add(1, std::memory_order_relaxed);
                if (idx >= files.size()) break;
                const auto& f = files[idx];
                if (opts.maxBytes > 0 && totalReadAtomic.load(std::memory_order_relaxed) >= opts.maxBytes) {
                    break;
                }
                if (!checkRamHeadroom()) {
                    lowRamTriggered.store(true, std::memory_order_release);
                    break;
                }

#ifdef _WIN32
                const std::wstring wpath = f.path.wstring();
                HANDLE h = CreateFileW(
                    wpath.c_str(),
                    GENERIC_READ,
                    FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                    nullptr,
                    OPEN_EXISTING,
                    FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN,
                    nullptr);
                if (h == INVALID_HANDLE_VALUE) {
                    continue;
                }
                struct HandleGuard {
                    HANDLE h;
                    ~HandleGuard() { if (h != INVALID_HANDLE_VALUE) CloseHandle(h); }
                } hGuard{h};

                while (!cancelRequested_.load(std::memory_order_acquire) &&
                       !lowRamTriggered.load(std::memory_order_acquire)) {
                    size_t toRead = kChunkBytes;
                    if (opts.maxBytes > 0) {
                        const uint64_t cur = totalReadAtomic.load(std::memory_order_relaxed);
                        if (cur >= opts.maxBytes) break;
                        toRead = static_cast<size_t>(std::min<uint64_t>(toRead, opts.maxBytes - cur));
                    }
                    DWORD got = 0;
                    if (!ReadFile(h, buf.data(), static_cast<DWORD>(toRead), &got, nullptr) || got == 0) {
                        break;
                    }
                    const uint64_t curTotal = totalReadAtomic.fetch_add(got, std::memory_order_relaxed) + got;
                    bytesSinceRamCheck += got;
                    if (bytesSinceRamCheck >= kRamCheckStride) {
                        bytesSinceRamCheck = 0;
                        const uint64_t avail = QueryAvailableHostRamBytes();
                        {
                            std::lock_guard<std::mutex> lock(mutex_);
                            status_.bytesPrefetched = curTotal;
                            status_.filesDone = filesDoneAtomic.load(std::memory_order_relaxed);
                            status_.elapsedMs = ElapsedSinceMs(t0);
                            status_.availRamBytes = avail;
                        }
                        if (opts.minFreeRamBytes > 0 && avail > 0 && avail < opts.minFreeRamBytes) {
                            lowRamTriggered.store(true, std::memory_order_release);
                            break;
                        }
                    }
                }
#elif defined(__linux__)
                const int fd = ::open(f.path.c_str(), O_RDONLY | O_CLOEXEC);
                if (fd < 0) continue;
                struct FdGuard {
                    int fd;
                    ~FdGuard() { if (fd >= 0) ::close(fd); }
                } fdGuard{fd};
                (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);
                while (!cancelRequested_.load(std::memory_order_acquire) &&
                       !lowRamTriggered.load(std::memory_order_acquire)) {
                    size_t toRead = kChunkBytes;
                    if (opts.maxBytes > 0) {
                        const uint64_t cur = totalReadAtomic.load(std::memory_order_relaxed);
                        if (cur >= opts.maxBytes) break;
                        toRead = static_cast<size_t>(std::min<uint64_t>(toRead, opts.maxBytes - cur));
                    }
                    const ssize_t got = ::read(fd, buf.data(), toRead);
                    if (got <= 0) break;
                    const uint64_t curTotal = totalReadAtomic.fetch_add(static_cast<uint64_t>(got), std::memory_order_relaxed) + static_cast<uint64_t>(got);
                    bytesSinceRamCheck += static_cast<uint64_t>(got);
                    if (bytesSinceRamCheck >= kRamCheckStride) {
                        bytesSinceRamCheck = 0;
                        const uint64_t avail = QueryAvailableHostRamBytes();
                        {
                            std::lock_guard<std::mutex> lock(mutex_);
                            status_.bytesPrefetched = curTotal;
                            status_.filesDone = filesDoneAtomic.load(std::memory_order_relaxed);
                            status_.elapsedMs = ElapsedSinceMs(t0);
                            status_.availRamBytes = avail;
                        }
                        if (opts.minFreeRamBytes > 0 && avail > 0 && avail < opts.minFreeRamBytes) {
                            lowRamTriggered.store(true, std::memory_order_release);
                            break;
                        }
                    }
                }
#else
                std::ifstream in(f.path, std::ios::binary);
                while (in.good() && !cancelRequested_.load(std::memory_order_acquire)) {
                    in.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(kChunkBytes));
                    const auto got = static_cast<uint64_t>(in.gcount());
                    if (got == 0) break;
                    totalReadAtomic.fetch_add(got, std::memory_order_relaxed);
                }
#endif
                if (!cancelRequested_.load(std::memory_order_acquire) &&
                    !lowRamTriggered.load(std::memory_order_acquire)) {
                    const uint64_t doneNow = filesDoneAtomic.fetch_add(1, std::memory_order_relaxed) + 1;
                    const uint64_t totalNow = totalReadAtomic.load(std::memory_order_relaxed);
                    std::lock_guard<std::mutex> lock(mutex_);
                    status_.filesDone = doneNow;
                    status_.bytesPrefetched = totalNow;
                    status_.elapsedMs = ElapsedSinceMs(t0);
                }
            }
        };

        std::vector<std::thread> readers;
        readers.reserve(numReaders > 1 ? numReaders - 1 : 0);
        for (size_t i = 1; i < numReaders; ++i) {
            readers.emplace_back(readerFn);
        }
        readerFn();
        for (auto& th : readers) th.join();

        {
            std::lock_guard<std::mutex> lock(mutex_);
            status_.filesDone = filesDoneAtomic.load(std::memory_order_relaxed);
            status_.bytesPrefetched = totalReadAtomic.load(std::memory_order_relaxed);
        }
        if (cancelRequested_.load(std::memory_order_acquire)) {
            finishWith(WeightPrefetchState::Cancelled);
        } else if (lowRamTriggered.load(std::memory_order_acquire)) {
            finishWith(WeightPrefetchState::StoppedLowRam);
        } else {
            finishWith(WeightPrefetchState::Completed);
        }
    } catch (const std::exception& ex) {
        finishWith(WeightPrefetchState::Failed, ex.what());
    } catch (...) {
        finishWith(WeightPrefetchState::Failed, "Unexpected weight prefetch error");
    }
}

} // namespace aila::server
