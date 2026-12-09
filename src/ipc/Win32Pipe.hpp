#pragma once

#include "ipc/IpcProtocol.hpp"

#include <cstddef>
#include <string>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#define AILA_IPC_UNDEFINE_WIN32_LEAN_AND_MEAN
#endif

#ifndef NOMINMAX
#define NOMINMAX
#define AILA_IPC_UNDEFINE_NOMINMAX
#endif

#include <Windows.h>

#ifdef AILA_IPC_UNDEFINE_NOMINMAX
#undef NOMINMAX
#undef AILA_IPC_UNDEFINE_NOMINMAX
#endif

#ifdef AILA_IPC_UNDEFINE_WIN32_LEAN_AND_MEAN
#undef WIN32_LEAN_AND_MEAN
#undef AILA_IPC_UNDEFINE_WIN32_LEAN_AND_MEAN
#endif
#endif // _WIN32

namespace aila::ipc {

#ifdef _WIN32
using PipeHandle = HANDLE;
#else
// POSIX pipe file descriptor.
using PipeHandle = int;

// Blocking read/write on a POSIX pipe is interrupted by delivering
// pipe_cancel_signal() to the thread that performs it. install_pipe_cancel_handler
// installs a handler without SA_RESTART; after the signal arrives on a thread,
// that thread's read_exact/write_all calls fail instead of retrying.
int pipe_cancel_signal() noexcept; // SIGRTMIN + 2
void install_pipe_cancel_handler();
bool pipe_io_cancelled() noexcept;
#endif

bool write_frame(PipeHandle handle, const Frame& frame, std::string& error);
bool read_frame(PipeHandle handle, Frame& frame, std::string& error);
bool write_all(PipeHandle handle, const void* data, size_t size, std::string& error);
bool read_exact(PipeHandle handle, void* data, size_t size, std::string& error);

} // namespace aila::ipc
